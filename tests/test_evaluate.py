"""Phase 4 tests: end-to-end evaluation metrics, exports, and DuckDB precomputed views."""

import json
from pathlib import Path

import duckdb
import pandas as pd


def test_exports_and_metrics_exist_and_accurate() -> None:
    metrics_path = Path("output/metrics.json")
    violations_path = Path("output/violations.csv")
    summary_path = Path("dataset_summary.md")
    sample_dir = Path("data/sample")
    db_path = Path("output/hunter.duckdb")

    assert metrics_path.exists(), "output/metrics.json missing"
    assert violations_path.exists(), "output/violations.csv missing"
    assert summary_path.exists(), "dataset_summary.md missing"
    assert (sample_dir / "users.csv").exists(), "data/sample/users.csv missing"
    assert db_path.exists(), "output/hunter.duckdb missing"

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rd = metrics["raw_detection"]
    assert rd["precision"] == 1.0
    assert rd["recall"] == 1.0
    assert rd["false_positives"] == 0
    assert rd["false_negatives"] == 0

    fv = metrics["fix_verification"]
    assert fv["verification_rate"] == 1.0
    assert fv["total_violations_with_fix"] >= 500

    assert "machine_specs" in metrics and metrics["machine_specs"]["cpu_count"] >= 1
    assert "runtime_seconds" in metrics and metrics["runtime_seconds"]["total"] > 0

    v_df = pd.read_csv(violations_path)
    assert len(v_df) > 0
    for col in [
        "user_id",
        "rule_id",
        "conflicting_entitlements",
        "access_path",
        "risk",
        "recommended_fix",
    ]:
        assert col in v_df.columns
    assert (v_df["exception_status"] != "active").all()

    # Check DuckDB precomputed views
    con = duckdb.connect(str(db_path))
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        assert "violations_view" in tables
        assert "active_exceptions_view" in tables
        assert "toxic_roles_view" in tables
        assert "ground_truth" not in tables
        db_v_cnt = con.execute("SELECT COUNT(*) FROM violations_view").fetchone()[0]
        audit_cnt = con.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        if audit_cnt == 0:
            assert db_v_cnt == len(v_df)
        else:
            # Allow fewer active violations after reviewer actions persisted in DuckDB
            assert 0 <= db_v_cnt <= len(v_df)
    finally:
        con.close()
