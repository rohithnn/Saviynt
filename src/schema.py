"""Canonical CSV schema definitions and lightweight validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

# Table name -> required columns in canonical order
TABLE_SCHEMAS: Dict[str, List[str]] = {
    "users": [
        "user_id",
        "username",
        "full_name",
        "email",
        "department",
        "title",
        "manager_id",
        "status",
        "hire_date",
        "termination_date",
    ],
    "applications": [
        "app_id",
        "app_name",
        "owner_id",
        "sensitivity",
        "category",
    ],
    "entitlements": [
        "entitlement_id",
        "app_id",
        "entitlement_name",
        "description",
        "risk_level",
        "is_privileged",
    ],
    "roles": [
        "role_id",
        "role_name",
        "department",
        "title_affinity",
        "role_type",
        "description",
    ],
    "role_children": [
        "parent_role_id",
        "child_role_id",
    ],
    "role_entitlements": [
        "role_id",
        "entitlement_id",
    ],
    "user_roles": [
        "user_id",
        "role_id",
        "grant_method",
        "granted_date",
    ],
    "user_entitlements": [
        "user_id",
        "entitlement_id",
        "grant_method",
        "granted_date",
    ],
    "hr_events": [
        "event_id",
        "user_id",
        "event_type",
        "event_date",
        "old_department",
        "new_department",
        "old_title",
        "new_title",
        "old_manager_id",
        "new_manager_id",
    ],
    "exceptions": [
        "exception_id",
        "user_id",
        "rule_id",
        "owner",
        "reason",
        "created_date",
        "expiry_date",
    ],
    "ground_truth": [
        "user_id",
        "rule_id",
        "conflicting_entitlements",
        "violation_types",
        "has_active_exception",
        "has_expired_exception",
        "is_planted",
    ],
}

MINIMUM_COUNTS: Dict[str, int] = {
    "users": 10_000,
    "entitlements": 100_000,
    "applications": 20,
    "roles": 2_000,
    "role_max_depth": 5,
    "role_cycles": 1,
    "total_assignments": 1_000_000,
    "departments": 15,
    "manager_depth": 4,
    "sod_rules": 25,
    "cross_app_rules": 5,
    "three_way_rules": 3,
    "planted_violations": 500,
    "hr_moved_ratio_pct": 10,
}

# Tables required by the detection engine (ground_truth is intentionally excluded)
ENGINE_TABLES: List[str] = [t for t in TABLE_SCHEMAS if t != "ground_truth"]

VALID_GRANT_METHODS = {"role", "request", "direct"}
VALID_RISK_LEVELS = {"critical", "high", "medium", "low"}
VALID_SENSITIVITIES = {"critical", "high", "medium", "low"}


def validate_dataframe_schema(name: str, df: pd.DataFrame) -> None:
    """Validate that a DataFrame contains all required columns for a table."""
    if name not in TABLE_SCHEMAS:
        raise ValueError(f"Unknown table name: {name}")
    required = TABLE_SCHEMAS[name]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Table '{name}' missing required columns: {missing}")


def validate_data_dir(data_dir: Path, include_ground_truth: bool = False) -> Tuple[bool, List[str]]:
    """Check that required CSV files exist and have valid header columns."""
    tables = list(TABLE_SCHEMAS.keys()) if include_ground_truth else ENGINE_TABLES
    errors: List[str] = []
    for table in tables:
        path = data_dir / f"{table}.csv"
        if not path.exists():
            errors.append(f"Missing CSV file: {path}")
            continue
        header_df = pd.read_csv(path, nrows=0)
        required = TABLE_SCHEMAS[table]
        missing = [c for c in required if c not in header_df.columns]
        if missing:
            errors.append(f"{path.name} missing columns: {missing}")
    return (len(errors) == 0, errors)
