"""Exception classification and DuckDB-backed exception recording."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import pandas as pd


@dataclass(frozen=True)
class ExceptionRecord:
    """Risk-accepted exception keyed by (user_id, rule_id)."""

    exception_id: str
    user_id: str
    rule_id: str
    owner: str
    reason: str
    created_date: str
    expiry_date: str
    status: str  # "active" or "expired"


def load_exceptions(
    exceptions_df: pd.DataFrame,
    reference_date: Optional[str] = None,
) -> Dict[Tuple[str, str], ExceptionRecord]:
    """Classify exceptions as active (expiry >= ref) or expired (expiry < ref).

    If multiple exceptions exist for the same (user_id, rule_id), the one with
    the latest expiry_date wins.
    """
    ref_dt = date.fromisoformat(reference_date) if reference_date else date(2026, 12, 29)
    result: Dict[Tuple[str, str], ExceptionRecord] = {}
    if exceptions_df.empty:
        return result

    for row in exceptions_df.itertuples(index=False):
        key = (str(row.user_id), str(row.rule_id))
        exp_str = str(row.expiry_date)[:10]
        created_str = str(row.created_date)[:10]
        exp_dt = date.fromisoformat(exp_str)
        status = "active" if exp_dt >= ref_dt else "expired"
        rec = ExceptionRecord(
            exception_id=str(row.exception_id),
            user_id=key[0],
            rule_id=key[1],
            owner=str(row.owner),
            reason=str(row.reason),
            created_date=created_str,
            expiry_date=exp_str,
            status=status,
        )
        existing = result.get(key)
        if existing is None or rec.expiry_date > existing.expiry_date:
            result[key] = rec

    return result


def record_exception_in_duckdb(
    db_path: Path,
    user_id: str,
    rule_id: str,
    owner: str,
    reason: str,
    expiry_date: str,
    actor: str = "reviewer",
) -> ExceptionRecord:
    """Persist a new exception in DuckDB and append to audit_log. Never edits CSVs."""
    owner_s = owner.strip()
    reason_s = reason.strip()
    expiry_s = expiry_date.strip()
    if not owner_s or not reason_s or not expiry_s:
        raise ValueError("owner, reason, and expiry_date are all required")
    # Validate ISO date format
    date.fromisoformat(expiry_s)

    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    today_str = date.today().isoformat()

    con = duckdb.connect(str(db_path))
    try:
        cnt = con.execute("SELECT COUNT(*) FROM exceptions").fetchone()[0]
        exc_id = f"EXC_UI_{int(cnt) + 1:05d}"
        con.execute(
            """
            INSERT INTO exceptions (exception_id, user_id, rule_id, owner, reason, created_date, expiry_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [exc_id, user_id, rule_id, owner_s, reason_s, today_str, expiry_s],
        )
        log_cnt = con.execute("SELECT COALESCE(MAX(log_id), 0) + 1 FROM audit_log").fetchone()[0]
        con.execute(
            """
            INSERT INTO audit_log (log_id, timestamp, action, user_id, rule_id, actor, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                int(log_cnt),
                now_iso,
                "record_exception",
                user_id,
                rule_id,
                actor,
                f"id={exc_id}; owner={owner_s}; expiry={expiry_s}; reason={reason_s}",
            ],
        )
    finally:
        con.close()

    return ExceptionRecord(
        exception_id=exc_id,
        user_id=user_id,
        rule_id=rule_id,
        owner=owner_s,
        reason=reason_s,
        created_date=today_str,
        expiry_date=expiry_s,
        status="active",
    )
