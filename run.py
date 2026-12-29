"""Single CLI entrypoint for Toxic Combination Hunter.

Usage:
  python run.py all        # generate, load, detect, fix, evaluate, export
  python run.py generate   # generate synthetic CSV dataset + DFS ground truth
  python run.py load       # load CSVs into DuckDB (never loads ground_truth)
  python run.py detect     # run Tarjan SCC + bitmask detection
  python run.py fix        # trace paths, rank fixes, verify, export CSV & DuckDB views
  python run.py evaluate   # compute metrics.json against ground_truth.csv
  python run.py ui         # launch Streamlit review screen
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import pandas as pd

from src.engine import DetectionEngine
from src.evaluate import evaluate_against_ground_truth
from src.exports import (
    build_enriched_results,
    export_metrics_json,
    export_sample_data,
    export_violations_csv,
    save_precomputed_to_duckdb,
    write_dataset_summary_md,
)
from src.generator import (
    DEFAULT_SEED,
    REFERENCE_DATE,
    compute_graph_stats,
    generate_dataset,
    print_actual_vs_minimum,
)
from src.loader import load_csvs_to_duckdb


def _compute_existing_dataset_stats(data_dir: Path, rules_path: Path) -> Dict[str, int | float]:
    import yaml

    users = pd.read_csv(data_dir / "users.csv", usecols=["user_id", "department"])
    ents = pd.read_csv(data_dir / "entitlements.csv", usecols=["entitlement_id", "app_id"])
    apps = pd.read_csv(data_dir / "applications.csv", usecols=["app_id"])
    roles = pd.read_csv(data_dir / "roles.csv", usecols=["role_id"])
    rc = pd.read_csv(data_dir / "role_children.csv", usecols=["parent_role_id"])
    re_df = pd.read_csv(data_dir / "role_entitlements.csv", usecols=["role_id"])
    ur = pd.read_csv(data_dir / "user_roles.csv", usecols=["user_id"])
    ue = pd.read_csv(data_dir / "user_entitlements.csv", usecols=["user_id"])
    hr = pd.read_csv(data_dir / "hr_events.csv", usecols=["user_id", "event_type"])
    ex = pd.read_csv(data_dir / "exceptions.csv", usecols=["exception_id"])
    gt_path = data_dir / "ground_truth.csv"
    gt = pd.read_csv(gt_path) if gt_path.exists() else pd.DataFrame()

    with open(rules_path, "r", encoding="utf-8") as f:
        rules = list(yaml.safe_load(f)["rules"])
    ent_to_app = dict(zip(ents["entitlement_id"], ents["app_id"]))
    cross_app = sum(1 for r in rules if len({ent_to_app.get(e) for e in r["entitlements"]}) > 1)
    three_way = sum(1 for r in rules if len(r["entitlements"]) == 3)
    moved = len(hr[hr["event_type"] == "move"]["user_id"].unique())

    return {
        "users": len(users),
        "entitlements": len(ents),
        "applications": len(apps),
        "roles": len(roles),
        "role_children": len(rc),
        "role_entitlements": len(re_df),
        "user_roles": len(ur),
        "user_entitlements": len(ue),
        "total_assignments": len(ur) + len(ue),
        "departments": users["department"].nunique(),
        "sod_rules": len(rules),
        "cross_app_rules": cross_app,
        "three_way_rules": three_way,
        "planted_violations": int(gt["is_planted"].sum()) if "is_planted" in gt.columns else 0,
        "ground_truth_violations": len(gt),
        "hr_events": len(hr),
        "hr_moved_ratio_pct": round(100.0 * moved / max(1, len(users)), 2),
        "exceptions": len(ex),
        "near_misses_planted": 160,
    }


def run_all(
    data_dir: Path,
    rules_path: Path,
    out_dir: Path,
    seed: int,
    skip_generate: bool = False,
) -> int:
    timings: Dict[str, float] = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "hunter.duckdb"

    # 1. Generate
    t0 = time.perf_counter()
    if not skip_generate:
        print(f"[1/5] Generating synthetic dataset (seed={seed}) into {data_dir} ...")
        stats = generate_dataset(data_dir, rules_path, seed=seed)
    else:
        print(f"[1/5] Using existing dataset in {data_dir} ...")
        stats = _compute_existing_dataset_stats(data_dir, rules_path)
    gstats = compute_graph_stats(data_dir)
    timings["generate"] = time.perf_counter() - t0
    ok_mins = print_actual_vs_minimum(stats, gstats)
    export_sample_data(data_dir, data_dir / "sample", n_rows=50)
    write_dataset_summary_md(stats, gstats, Path("dataset_summary.md"))

    # 2. Load into DuckDB (never loads ground_truth.csv)
    t0 = time.perf_counter()
    print(f"\n[2/5] Loading engine CSVs into DuckDB ({db_path}) ...")
    counts = load_csvs_to_duckdb(data_dir, db_path)
    timings["load"] = time.perf_counter() - t0
    print(f"      Loaded {len(counts)} tables in {timings['load']:.2f}s.")

    # 3. Detect (Tarjan SCC + bitmask)
    t0 = time.perf_counter()
    print("\n[3/5] Running Tarjan SCC condensation + bitmask SoD detection ...")
    engine = DetectionEngine.from_data_dir(data_dir, rules_path)
    raw_hits = engine.detect_all()
    timings["detect"] = time.perf_counter() - t0
    print(
        f"      Found {len(raw_hits)} raw toxic combinations "
        f"({len(engine.sccs)} SCCs, {len(engine.cycle_roles)} cyclic roles) "
        f"in {timings['detect']:.2f}s."
    )

    # 4. Paths, exceptions, fixes & precomputed DuckDB views
    t0 = time.perf_counter()
    print("\n[4/5] Tracing paths, classifying exceptions, ranking & verifying fixes ...")
    violations_df, active_exc_df, toxic_roles_df, fix_verified_count = build_enriched_results(
        engine=engine,
        data_dir=data_dir,
        raw_hits=raw_hits,
        reference_date=REFERENCE_DATE.isoformat(),
    )
    save_precomputed_to_duckdb(db_path, violations_df, active_exc_df, toxic_roles_df)
    export_violations_csv(violations_df, out_dir / "violations.csv")
    timings["fix"] = time.perf_counter() - t0
    print(
        f"      Actionable violations: {len(violations_df)} | "
        f"Suppressed (active exceptions): {len(active_exc_df)} | "
        f"Toxic shared roles: {len(toxic_roles_df)} | "
        f"Fixes verified: {fix_verified_count}/{len(raw_hits)} "
        f"in {timings['fix']:.2f}s."
    )

    # 5. Evaluate against ground truth (ONLY here)
    t0 = time.perf_counter()
    gt_path = data_dir / "ground_truth.csv"
    if gt_path.exists():
        print("\n[5/5] Evaluating against independent DFS ground_truth.csv ...")
        raw_pairs = {(h.user_id, h.rule_id) for h in raw_hits}
        act_pairs = (
            set(zip(violations_df["user_id"], violations_df["rule_id"]))
            if not violations_df.empty
            else set()
        )
        sup_pairs = (
            set(zip(active_exc_df["user_id"], active_exc_df["rule_id"]))
            if not active_exc_df.empty
            else set()
        )
        timings["evaluate"] = 0.0
        metrics = evaluate_against_ground_truth(
            data_dir=data_dir,
            raw_detected_pairs=raw_pairs,
            active_violation_pairs=act_pairs,
            suppressed_exception_pairs=sup_pairs,
            fix_verified_count=fix_verified_count,
            fix_total_count=len(raw_hits),
            stage_timings_sec=timings,
            toxic_shared_role_count=len(toxic_roles_df),
        )
        timings["evaluate"] = time.perf_counter() - t0
        metrics["runtime_seconds"]["evaluate"] = round(timings["evaluate"], 4)
        metrics["runtime_seconds"]["total"] = round(sum(timings.values()), 4)
        export_metrics_json(metrics, out_dir / "metrics.json")

        rd = metrics["raw_detection"]
        print(
            f"      Precision={rd['precision']:.4f}  Recall={rd['recall']:.4f}  F1={rd['f1']:.4f} "
            f"(TP={rd['true_positives']}, FP={rd['false_positives']}, FN={rd['false_negatives']})"
        )
        print(f"      Exported {out_dir / 'violations.csv'}, {out_dir / 'metrics.json'}, dataset_summary.md")
    else:
        print("\n[5/5] No ground_truth.csv present — skipping evaluation (custom dataset mode).")

    return 0 if ok_mins else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Toxic Combination Hunter CLI")
    parser.add_argument(
        "command",
        nargs="?",
        default="all",
        choices=["all", "generate", "load", "detect", "fix", "evaluate", "stretch", "ui"],
        help="Pipeline stage to execute (defaults to 'all')",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--rules", type=Path, default=Path("rules.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-generate", action="store_true")
    args = parser.parse_args()

    if args.command == "all":
        return run_all(args.data_dir, args.rules, args.out_dir, args.seed, args.skip_generate)

    if args.command == "generate":
        stats = generate_dataset(args.data_dir, args.rules, seed=args.seed)
        gstats = compute_graph_stats(args.data_dir)
        ok = print_actual_vs_minimum(stats, gstats)
        export_sample_data(args.data_dir, args.data_dir / "sample", n_rows=50)
        write_dataset_summary_md(stats, gstats, Path("dataset_summary.md"))
        return 0 if ok else 1

    if args.command == "load":
        counts = load_csvs_to_duckdb(args.data_dir, args.out_dir / "hunter.duckdb")
        print(f"Loaded {len(counts)} tables into {args.out_dir / 'hunter.duckdb'}")
        return 0

    if args.command == "detect":
        engine = DetectionEngine.from_data_dir(args.data_dir, args.rules)
        hits = engine.detect_all()
        print(f"Detected {len(hits)} raw toxic combinations.")
        return 0

    if args.command in ("fix", "evaluate"):
        return run_all(args.data_dir, args.rules, args.out_dir, args.seed, skip_generate=True)

    if args.command == "ui":
        ui_path = Path("src") / "ui.py"
        if not ui_path.exists():
            print("UI not yet created (Phase 5).")
            return 1
        cmd = [sys.executable, "-m", "streamlit", "run", str(ui_path)]
        return subprocess.call(cmd)

    if args.command == "stretch":
        from src.stretch import detect_privilege_creep, mine_candidate_roles, save_stretch_to_duckdb

        engine = DetectionEngine.from_data_dir(args.data_dir, args.rules)
        mined_df = mine_candidate_roles(args.data_dir, engine, min_support=0.03)
        creep_df = detect_privilege_creep(args.data_dir, engine)
        save_stretch_to_duckdb(args.out_dir / "hunter.duckdb", mined_df, creep_df)
        r_cnt = int((creep_df["item_type"] == "role").sum()) if not creep_df.empty else 0
        e_cnt = int((creep_df["item_type"] == "entitlement").sum()) if not creep_df.empty else 0
        print(
            f"Stretch analysis complete: {len(mined_df)} mined entitlement-role candidates, "
            f"{len(creep_df)} privilege creep findings ({r_cnt} retained roles, {e_cnt} retained direct entitlements) saved to DuckDB."
        )
        return 0

    return 0


def _running_inside_streamlit() -> bool:
    """Return True when run.py is executed as a Streamlit Cloud entrypoint."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _running_inside_streamlit():
        from src.ui import main as ui_main

        ui_main()
    else:
        raise SystemExit(main())
