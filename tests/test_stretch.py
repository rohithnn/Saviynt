"""Phase 6 tests: entitlement-level FP-Growth role mining and HR-move privilege creep (roles + direct entitlements)."""

from pathlib import Path

import duckdb

from src.engine import DetectionEngine
from src.stretch import detect_privilege_creep, mine_candidate_roles, save_stretch_to_duckdb

DATA_DIR = Path("data")
RULES_PATH = Path("rules.yaml")
DB_PATH = Path("output/hunter.duckdb")


def test_role_mining_and_privilege_creep() -> None:
    engine = DetectionEngine.from_data_dir(DATA_DIR, RULES_PATH)
    mined_df = mine_candidate_roles(DATA_DIR, engine, min_support=0.03)
    creep_df = detect_privilege_creep(DATA_DIR, engine, max_new_peer_share=0.10)

    assert len(mined_df) > 0, "Expected at least one mined role candidate"
    for col in [
        "mapped_department",
        "mapped_title",
        "entitlements",
        "members",
        "coverage_share",
        "violation_delta",
    ]:
        assert col in mined_df.columns
    assert (mined_df["coverage_share"] > 0).all()

    assert len(creep_df) > 100, "Expected privilege creep findings"
    assert (creep_df["old_department"] != creep_df["new_department"]).all()
    assert (creep_df["new_dept_peer_share"] <= 0.10).all()
    item_types = set(creep_df["item_type"].unique())
    assert "role" in item_types
    assert "entitlement" in item_types

    save_stretch_to_duckdb(DB_PATH, mined_df, creep_df)
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert "mined_roles_view" in tables
        assert "privilege_creep_view" in tables
    finally:
        con.close()
