"""DuckDB loader for any CSV dataset matching the canonical schema.

Source CSVs are never modified. ground_truth.csv is NEVER loaded into engine tables.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import duckdb

from src.schema import ENGINE_TABLES, validate_data_dir


def load_csvs_to_duckdb(data_dir: Path, db_path: Path) -> Dict[str, int]:
    """Validate and load all engine CSV tables into DuckDB. Returns row counts."""
    ok, errors = validate_data_dir(data_dir, include_ground_truth=False)
    if not ok:
        raise ValueError(f"Invalid dataset directory '{data_dir}':\n" + "\n".join(errors))

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    row_counts: Dict[str, int] = {}

    try:
        for table in ENGINE_TABLES:
            csv_file = (data_dir / f"{table}.csv").resolve().as_posix()
            con.execute(
                f"CREATE OR REPLACE TABLE {table} AS "
                f"SELECT * FROM read_csv_auto('{csv_file}', header=True, sample_size=-1)"
            )
            cnt = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            row_counts[table] = int(cnt)

        # Initialize append-only audit log and UI state tables if not present
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                log_id INTEGER,
                timestamp VARCHAR,
                action VARCHAR,
                user_id VARCHAR,
                rule_id VARCHAR,
                actor VARCHAR,
                details VARCHAR
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS revoked_assignments (
                user_id VARCHAR,
                assignment_type VARCHAR,
                assignment_id VARCHAR,
                revoked_at VARCHAR,
                reason VARCHAR
            )
            """
        )
    finally:
        con.close()

    return row_counts
