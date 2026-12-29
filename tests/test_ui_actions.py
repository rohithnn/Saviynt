"""Phase 5 tests: DuckDB revoke & exception actions, audit log, single-user recompute, and UI import check."""

import json
import py_compile
import shutil
from pathlib import Path

import duckdb
import pytest

from src.actions import apply_exception_and_recompute, apply_revoke_and_recompute

SRC_DB = Path("output/hunter.duckdb")
RULES_PATH = Path("rules.yaml")


def test_ui_module_syntax_valid() -> None:
    py_compile.compile("src/ui.py", doraise=True)


def test_revoke_and_recompute_on_temp_db(tmp_path: Path) -> None:
    tmp_db = tmp_path / "hunter.duckdb"
    shutil.copy2(SRC_DB, tmp_db)

    con = duckdb.connect(str(tmp_db), read_only=True)
    row = con.execute(
        "SELECT user_id, rule_id, fixes_json FROM violations_view LIMIT 1"
    ).fetchone()
    con.close()
    assert row is not None
    user_id, rule_id, fixes_json = row
    best_fix = json.loads(fixes_json)[0]

    src_ur_mtime = Path("data/user_roles.csv").stat().st_mtime
    rem_v, _ = apply_revoke_and_recompute(
        db_path=tmp_db,
        rules_path=RULES_PATH,
        user_id=user_id,
        rule_id=rule_id,
        removals=best_fix["removals"],
    )
    assert Path("data/user_roles.csv").stat().st_mtime == src_ur_mtime

    con = duckdb.connect(str(tmp_db), read_only=True)
    still_there = con.execute(
        "SELECT COUNT(*) FROM violations_view WHERE user_id = ? AND rule_id = ?",
        [user_id, rule_id],
    ).fetchone()[0]
    audit_cnt = con.execute(
        "SELECT COUNT(*) FROM audit_log WHERE user_id = ? AND action = 'revoke'",
        [user_id],
    ).fetchone()[0]
    con.close()

    assert still_there == 0
    assert audit_cnt >= 1
    assert rem_v >= 0


def test_record_exception_and_recompute_on_temp_db(tmp_path: Path) -> None:
    tmp_db = tmp_path / "hunter.duckdb"
    shutil.copy2(SRC_DB, tmp_db)

    con = duckdb.connect(str(tmp_db), read_only=True)
    user_id, rule_id = con.execute(
        "SELECT user_id, rule_id FROM violations_view LIMIT 1"
    ).fetchone()
    con.close()

    with pytest.raises(ValueError):
        apply_exception_and_recompute(
            db_path=tmp_db,
            rules_path=RULES_PATH,
            user_id=user_id,
            rule_id=rule_id,
            owner="",
            reason="Missing owner",
            expiry_date="2027-06-01",
        )

    apply_exception_and_recompute(
        db_path=tmp_db,
        rules_path=RULES_PATH,
        user_id=user_id,
        rule_id=rule_id,
        owner="USR_000001",
        reason="Approved mitigating control for audit window",
        expiry_date="2027-06-01",
    )

    con = duckdb.connect(str(tmp_db), read_only=True)
    in_viol = con.execute(
        "SELECT COUNT(*) FROM violations_view WHERE user_id = ? AND rule_id = ?",
        [user_id, rule_id],
    ).fetchone()[0]
    in_exc = con.execute(
        "SELECT COUNT(*) FROM active_exceptions_view WHERE user_id = ? AND rule_id = ?",
        [user_id, rule_id],
    ).fetchone()[0]
    audit_cnt = con.execute(
        "SELECT COUNT(*) FROM audit_log WHERE user_id = ? AND action = 'record_exception'",
        [user_id],
    ).fetchone()[0]
    con.close()

    assert in_viol == 0
    assert in_exc == 1
    assert audit_cnt == 1
