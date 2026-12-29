"""Phase 2 tests: rule validation, Tarjan SCC, cycles, deep nesting, 3-way, near misses, and DuckDB loader."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest
import yaml

from src.engine import DetectionEngine, tarjan_scc_iterative
from src.loader import load_csvs_to_duckdb
from src.rules import SoDRule, load_rules

DATA_DIR = Path("data")
RULES_PATH = Path("rules.yaml")


def _make_rule(rid: str, ents: list[str], risk: str = "high") -> SoDRule:
    return SoDRule(
        id=rid,
        name=f"Rule {rid}",
        entitlements=tuple(ents),
        risk=risk,
        description="Test rule",
        is_three_way=(len(ents) == 3),
    )


def test_rules_yaml_valid_and_complete() -> None:
    ents = pd.read_csv(DATA_DIR / "entitlements.csv", usecols=["entitlement_id", "app_id"])
    ent_to_app = dict(zip(ents["entitlement_id"], ents["app_id"]))
    rules = load_rules(RULES_PATH, known_entitlements=ent_to_app.keys(), entitlement_to_app=ent_to_app)
    assert len(rules) >= 25
    assert sum(1 for r in rules if r.is_cross_app) >= 5
    assert sum(1 for r in rules if r.is_three_way) >= 3


@pytest.mark.parametrize(
    "bad_rule",
    [
        {"id": "R1", "name": "Bad risk", "entitlements": ["A", "B"], "risk": "extreme", "description": "x"},
        {"id": "R1", "name": "Too few", "entitlements": ["A"], "risk": "high", "description": "x"},
        {"id": "R1", "name": "Too many", "entitlements": ["A", "B", "C", "D"], "risk": "high", "description": "x"},
        {"id": "R1", "name": "Dup ent", "entitlements": ["A", "A"], "risk": "high", "description": "x"},
        {"id": "R1", "name": "No desc", "entitlements": ["A", "B"], "risk": "high", "description": ""},
    ],
)
def test_rule_validation_rejects_bad_rules(tmp_path: Path, bad_rule: dict) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump({"rules": [bad_rule]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rules(p)


def test_deep_nesting_no_recursion_error() -> None:
    # Chain of 2,000 roles (exceeds Python default recursion limit of 1000)
    depth = 2000
    role_children = {f"R{i}": [f"R{i+1}"] for i in range(depth)}
    role_ents = {f"R{depth}": {"ENT_B"}}
    engine = DetectionEngine(
        rules=[_make_rule("T1", ["ENT_A", "ENT_B"])],
        role_children=role_children,
        role_entitlements=role_ents,
        user_roles={"U1": ["R0"]},
        user_entitlements={"U1": {"ENT_A"}},
        entitlement_to_app={"ENT_A": "APP1", "ENT_B": "APP2"},
    )
    hits = engine.detect_all()
    assert len(hits) == 1
    assert hits[0].user_id == "U1" and hits[0].rule_id == "T1"
    assert "ENT_B" in engine.expand_user_full("U1")


def test_cycles_handled_cleanly() -> None:
    # Cycle: A -> B -> C -> A, where C grants ENT_1 and B grants ENT_2
    role_children = {"A": ["B"], "B": ["C"], "C": ["A"]}
    role_ents = {"C": {"ENT_1"}, "B": {"ENT_2"}}
    engine = DetectionEngine(
        rules=[_make_rule("CYC", ["ENT_1", "ENT_2"])],
        role_children=role_children,
        role_entitlements=role_ents,
        user_roles={"U_CYC": ["A"], "U_SAFE": []},
        user_entitlements={"U_SAFE": {"ENT_1"}},
        entitlement_to_app={"ENT_1": "APP1", "ENT_2": "APP1"},
    )
    assert {"A", "B", "C"}.issubset(engine.cycle_roles)
    hits = engine.detect_all()
    assert [(h.user_id, h.rule_id) for h in hits] == [("U_CYC", "CYC")]


def test_three_way_and_near_misses() -> None:
    rules = [
        _make_rule("TWO_WAY", ["A", "B"]),
        _make_rule("THREE_WAY", ["X", "Y", "Z"]),
    ]
    engine = DetectionEngine(
        rules=rules,
        role_children={},
        role_entitlements={},
        user_roles={},
        user_entitlements={
            "U_NM_2": {"A"},
            "U_HIT_2": {"A", "B"},
            "U_NM_3": {"X", "Y"},
            "U_HIT_3": {"X", "Y", "Z"},
        },
        entitlement_to_app={k: "APP1" for k in "ABXYZ"},
    )
    hits = {(h.user_id, h.rule_id) for h in engine.detect_all()}
    assert hits == {("U_HIT_2", "TWO_WAY"), ("U_HIT_3", "THREE_WAY")}


def test_full_dataset_matches_independent_ground_truth() -> None:
    engine = DetectionEngine.from_data_dir(DATA_DIR, RULES_PATH)
    raw_hits = engine.detect_all()
    engine_pairs = {(h.user_id, h.rule_id) for h in raw_hits}

    gt = pd.read_csv(DATA_DIR / "ground_truth.csv")
    gt_pairs = set(zip(gt["user_id"], gt["rule_id"]))

    assert engine_pairs == gt_pairs, (
        f"Mismatch! FP={len(engine_pairs - gt_pairs)}, FN={len(gt_pairs - engine_pairs)}"
    )


def test_lazy_full_expansion_includes_background() -> None:
    engine = DetectionEngine.from_data_dir(DATA_DIR, RULES_PATH)
    hits = engine.detect_all()
    sample_user = hits[0].user_id
    full_ents = engine.expand_user_full(sample_user)
    for e in hits[0].conflicting_entitlements:
        assert e in full_ents
    assert len(full_ents) > len(hits[0].conflicting_entitlements)


def test_duckdb_loader_excludes_ground_truth(tmp_path: Path) -> None:
    db_path = tmp_path / "test_hunter.duckdb"
    counts = load_csvs_to_duckdb(DATA_DIR, db_path)
    assert "ground_truth" not in counts
    assert counts["users"] >= 10_000
    assert counts["user_roles"] + counts["user_entitlements"] >= 1_000_000
    con = duckdb.connect(str(db_path))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert "ground_truth" not in tables
        assert "audit_log" in tables
        assert "revoked_assignments" in tables
    finally:
        con.close()
