"""Export helpers: violations.csv, metrics.json, dataset_summary.md, data/sample/, and DuckDB precomputed views."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import pandas as pd

from src.engine import DetectionEngine, RawDetection
from src.exceptions import ExceptionRecord, load_exceptions
from src.fixer import (
    FixCandidate,
    PeerStatsIndex,
    ToxicSharedRole,
    detect_toxic_shared_roles,
    recommend_fixes_for_violation,
    verify_fix_removes_violation,
)
from src.paths import classify_violation_types, trace_entitlement_for_user
from src.rules import RISK_ORDER
from src.schema import MINIMUM_COUNTS, TABLE_SCHEMAS


def build_enriched_results(
    engine: DetectionEngine,
    data_dir: Path,
    raw_hits: List[RawDetection],
    reference_date: str = "2026-12-29",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Trace paths, classify exceptions, recommend & verify fixes, and flag toxic shared roles.

    Returns (active_violations_df, active_exceptions_df, toxic_roles_df, fix_verified_count).
    """
    users_df = pd.read_csv(
        data_dir / "users.csv",
        usecols=["user_id", "full_name", "department", "title"],
    )
    ents_df = pd.read_csv(
        data_dir / "entitlements.csv",
        usecols=["entitlement_id", "entitlement_name", "app_id"],
    )
    roles_df = pd.read_csv(data_dir / "roles.csv", usecols=["role_id", "role_name"])
    ur_df = pd.read_csv(data_dir / "user_roles.csv")
    ue_df = pd.read_csv(data_dir / "user_entitlements.csv")
    ex_df = pd.read_csv(data_dir / "exceptions.csv")

    user_names = dict(zip(users_df["user_id"], users_df["full_name"]))
    user_depts = dict(zip(users_df["user_id"], users_df["department"]))
    user_titles = dict(zip(users_df["user_id"], users_df["title"]))
    ent_names = dict(zip(ents_df["entitlement_id"], ents_df["entitlement_name"]))
    role_names = dict(zip(roles_df["role_id"], roles_df["role_name"]))

    # Keep lookup metadata small by filtering user_entitlements to rule-relevant entitlements
    ur_meta: Dict[Tuple[str, str], Tuple[str, str]] = {
        (str(r.user_id), str(r.role_id)): (str(r.grant_method), str(r.granted_date))
        for r in ur_df.itertuples(index=False)
    }
    ue_rel = ue_df[ue_df["entitlement_id"].isin(engine.relevant_ents)]
    ue_meta: Dict[Tuple[str, str], Tuple[str, str]] = {
        (str(r.user_id), str(r.entitlement_id)): (str(r.grant_method), str(r.granted_date))
        for r in ue_rel.itertuples(index=False)
    }

    exc_map: Dict[Tuple[str, str], ExceptionRecord] = load_exceptions(
        ex_df, reference_date=reference_date
    )
    peer_index = PeerStatsIndex(users_df, engine)

    hits_by_user: Dict[str, List[RawDetection]] = defaultdict(list)
    for h in raw_hits:
        hits_by_user[h.user_id].append(h)

    violation_rows: List[dict] = []
    suppressed_rows: List[dict] = []
    fix_verified_count = 0

    for h in raw_hits:
        u_id = h.user_id
        u_name = user_names.get(u_id, u_id)
        dept = user_depts.get(u_id, "")
        title = user_titles.get(u_id, "")

        exc_rec = exc_map.get((u_id, h.rule_id))
        exc_status = exc_rec.status if exc_rec else "none"

        traces = [
            trace_entitlement_for_user(
                engine, u_id, u_name, e, ent_names, role_names, ur_meta, ue_meta
            )
            for e in h.conflicting_entitlements
        ]
        v_types = classify_violation_types(
            traces, h.is_cross_app, h.is_three_way, exception_status=exc_status
        )
        apps = sorted({tr.app_id for tr in traces if tr.app_id})

        access_paths_str = " || ".join(tr.shortest_chain for tr in traces)
        explanation_str = " ".join(tr.plain_english for tr in traces)
        path_nodes_json = json.dumps(
            [
                {
                    "entitlement_id": tr.entitlement_id,
                    "entitlement_name": tr.entitlement_name,
                    "app_id": tr.app_id,
                    "shortest_chain": tr.shortest_chain,
                    "shortest_path_nodes": tr.shortest_path_nodes,
                    "plain_english": tr.plain_english,
                    "hits_cycle": tr.hits_cycle,
                    "all_sources": [
                        {
                            "assignment_type": s.assignment_type,
                            "assignment_id": s.assignment_id,
                            "grant_method": s.grant_method,
                            "granted_date": s.granted_date,
                            "path_nodes": list(s.path_nodes),
                            "hits_cycle": s.hits_cycle,
                        }
                        for s in tr.all_sources
                    ],
                }
                for tr in traces
            ]
        )

        fixes: List[FixCandidate] = recommend_fixes_for_violation(
            engine,
            u_id,
            h.rule_id,
            traces,
            hits_by_user[u_id],
            peer_index,
            ent_names,
            role_names,
        )
        best = fixes[0]
        if verify_fix_removes_violation(engine, u_id, h.rule_id, best):
            fix_verified_count += 1

        rec_fix_str = "; ".join(f"{a.assignment_type}:{a.assignment_id}" for a in best.removals)
        fixes_json = json.dumps(
            [
                {
                    "target_entitlement": fc.target_entitlement,
                    "target_entitlement_name": fc.target_entitlement_name,
                    "removals": [
                        {
                            "assignment_type": a.assignment_type,
                            "assignment_id": a.assignment_id,
                            "display_name": a.display_name,
                        }
                        for a in fc.removals
                    ],
                    "peer_share": fc.peer_share,
                    "peer_group_label": fc.peer_group_label,
                    "unique_ents_lost": fc.unique_ents_lost,
                    "lost_apps": fc.lost_apps,
                    "other_violations_resolved": fc.other_violations_resolved,
                    "reason": fc.reason,
                }
                for fc in fixes
            ]
        )

        row_dict = {
            "user_id": u_id,
            "user_name": u_name,
            "department": dept,
            "title": title,
            "rule_id": h.rule_id,
            "rule_name": h.rule_name,
            "risk": h.risk,
            "risk_rank": RISK_ORDER.get(h.risk, 9),
            "conflicting_entitlements": "|".join(h.conflicting_entitlements),
            "applications": "|".join(apps),
            "violation_types": "|".join(v_types),
            "access_path": access_paths_str,
            "explanation": explanation_str,
            "exception_status": exc_status,
            "exception_owner": exc_rec.owner if exc_rec else "",
            "exception_reason": exc_rec.reason if exc_rec else "",
            "exception_expiry": exc_rec.expiry_date if exc_rec else "",
            "recommended_fix": rec_fix_str,
            "fix_peer_share": best.peer_share,
            "fix_ents_lost": best.unique_ents_lost,
            "fix_apps_lost": "|".join(best.lost_apps),
            "fix_other_resolved": best.other_violations_resolved,
            "fix_reason": best.reason,
            "paths_json": path_nodes_json,
            "fixes_json": fixes_json,
        }

        if exc_status == "active":
            suppressed_rows.append(row_dict)
        else:
            violation_rows.append(row_dict)

    violations_df = pd.DataFrame(violation_rows)
    if not violations_df.empty:
        violations_df = violations_df.sort_values(
            ["risk_rank", "rule_id", "user_id"]
        ).reset_index(drop=True)

    active_exc_df = pd.DataFrame(suppressed_rows)
    if not active_exc_df.empty:
        active_exc_df = active_exc_df.sort_values(
            ["risk_rank", "rule_id", "user_id"]
        ).reset_index(drop=True)

    toxic_roles: List[ToxicSharedRole] = detect_toxic_shared_roles(
        engine, role_names, min_users=2
    )
    toxic_roles_df = pd.DataFrame(
        [
            {
                "role_id": t.role_id,
                "role_name": t.role_name,
                "rule_id": t.rule_id,
                "rule_name": t.rule_name,
                "risk": t.risk,
                "affected_users": t.affected_users,
            }
            for t in toxic_roles
        ]
    )

    return violations_df, active_exc_df, toxic_roles_df, fix_verified_count


def save_precomputed_to_duckdb(
    db_path: Path,
    violations_df: pd.DataFrame,
    active_exc_df: pd.DataFrame,
    toxic_roles_df: pd.DataFrame,
) -> None:
    """Persist precomputed UI views inside DuckDB for fast Streamlit load times."""
    con = duckdb.connect(str(db_path))
    try:
        con.register("_v_df", violations_df)
        con.execute("CREATE OR REPLACE TABLE violations_view AS SELECT * FROM _v_df")
        con.unregister("_v_df")

        if not active_exc_df.empty:
            con.register("_ae_df", active_exc_df)
            con.execute("CREATE OR REPLACE TABLE active_exceptions_view AS SELECT * FROM _ae_df")
            con.unregister("_ae_df")
        else:
            con.execute("CREATE OR REPLACE TABLE active_exceptions_view AS SELECT * FROM violations_view WHERE 1=0")

        if not toxic_roles_df.empty:
            con.register("_tr_df", toxic_roles_df)
            con.execute("CREATE OR REPLACE TABLE toxic_roles_view AS SELECT * FROM _tr_df")
            con.unregister("_tr_df")
        else:
            con.execute(
                """
                CREATE OR REPLACE TABLE toxic_roles_view (
                    role_id VARCHAR, role_name VARCHAR, rule_id VARCHAR,
                    rule_name VARCHAR, risk VARCHAR, affected_users INTEGER
                )
                """
            )
    finally:
        con.close()


def export_violations_csv(violations_df: pd.DataFrame, out_path: Path) -> None:
    """Export human-readable violations.csv (compact columns without JSON blobs)."""
    cols = [
        "user_id",
        "user_name",
        "department",
        "title",
        "rule_id",
        "rule_name",
        "risk",
        "conflicting_entitlements",
        "applications",
        "violation_types",
        "access_path",
        "explanation",
        "exception_status",
        "exception_expiry",
        "recommended_fix",
        "fix_peer_share",
        "fix_ents_lost",
        "fix_apps_lost",
        "fix_other_resolved",
        "fix_reason",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if violations_df.empty:
        pd.DataFrame(columns=cols).to_csv(out_path, index=False)
    else:
        violations_df[cols].to_csv(out_path, index=False)


def export_metrics_json(metrics: Dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def export_sample_data(data_dir: Path, sample_dir: Path, n_rows: int = 50) -> None:
    """Save a small inspectable sample of each CSV table under data/sample/."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    for table in TABLE_SCHEMAS:
        src = data_dir / f"{table}.csv"
        if src.exists():
            df = pd.read_csv(src, nrows=n_rows)
            df.to_csv(sample_dir / f"{table}.csv", index=False)


def write_dataset_summary_md(
    stats: Dict[str, int | float],
    graph_stats: Dict[str, int],
    out_path: Path,
) -> None:
    """Write dataset_summary.md with real Actual vs Minimum counts."""
    m = {**stats, **graph_stats}
    rows = [
        ("Users", m["users"], MINIMUM_COUNTS["users"]),
        ("Entitlements", m["entitlements"], MINIMUM_COUNTS["entitlements"]),
        ("Applications", m["applications"], MINIMUM_COUNTS["applications"]),
        ("Roles", m["roles"], MINIMUM_COUNTS["roles"]),
        ("Role max nesting depth", m["role_max_depth"], MINIMUM_COUNTS["role_max_depth"]),
        ("Role cycles", m["role_cycles"], MINIMUM_COUNTS["role_cycles"]),
        ("Total assignments (user_roles + user_entitlements)", m["total_assignments"], MINIMUM_COUNTS["total_assignments"]),
        ("Departments", m["departments"], MINIMUM_COUNTS["departments"]),
        ("Manager hierarchy depth", m["manager_depth"], MINIMUM_COUNTS["manager_depth"]),
        ("SoD rules", m["sod_rules"], MINIMUM_COUNTS["sod_rules"]),
        ("Cross-application rules", m["cross_app_rules"], MINIMUM_COUNTS["cross_app_rules"]),
        ("Three-way rules", m["three_way_rules"], MINIMUM_COUNTS["three_way_rules"]),
        ("Planted violations", m["planted_violations"], MINIMUM_COUNTS["planted_violations"]),
        ("HR moved users (%)", m["hr_moved_ratio_pct"], MINIMUM_COUNTS["hr_moved_ratio_pct"]),
    ]

    lines = [
        "# Dataset Summary (`dataset_summary.md`)",
        "",
        "Generated automatically from the real dataset run (`seed=42`, reference date `2026-12-29`).",
        "",
        "| Metric | Actual | Minimum | Status |",
        "|---|---:|---:|:---:|",
    ]
    for label, actual, minimum in rows:
        status = "PASS" if actual >= minimum else "FAIL"
        lines.append(f"| {label} | {actual} | {minimum} | {status} |")

    lines.extend(
        [
            "",
            "## Additional Counts",
            f"- **user_roles.csv rows:** {m.get('user_roles', 'N/A')}",
            f"- **user_entitlements.csv rows:** {m.get('user_entitlements', 'N/A')}",
            f"- **role_children.csv rows:** {m.get('role_children', 'N/A')}",
            f"- **role_entitlements.csv rows:** {m.get('role_entitlements', 'N/A')}",
            f"- **hr_events.csv rows:** {m.get('hr_events', 'N/A')}",
            f"- **exceptions.csv rows:** {m.get('exceptions', 'N/A')}",
            f"- **Ground-truth true violations (independent plain DFS):** {m.get('ground_truth_violations', 'N/A')}",
            f"- **Near misses planted (must NOT be flagged):** {m.get('near_misses_planted', 'N/A')}",
            "",
            "A compact sample of each table is available in `data/sample/`.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
