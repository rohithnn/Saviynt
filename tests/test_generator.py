"""Phase 1 tests: schema validity, minimum dataset counts, and ground-truth integrity."""

from pathlib import Path

import pandas as pd
import pytest

from src.generator import compute_graph_stats, generate_dataset
from src.schema import ENGINE_TABLES, MINIMUM_COUNTS, validate_data_dir

DATA_DIR = Path("data")
RULES_PATH = Path("rules.yaml")


@pytest.fixture(scope="module")
def dataset_dir() -> Path:
    if not (DATA_DIR / "users.csv").exists() or not (DATA_DIR / "ground_truth.csv").exists():
        generate_dataset(DATA_DIR, RULES_PATH, seed=42)
    return DATA_DIR


def test_all_csv_schemas_valid(dataset_dir: Path) -> None:
    ok, errors = validate_data_dir(dataset_dir, include_ground_truth=True)
    assert ok, f"Schema validation errors: {errors}"


def test_minimum_dataset_counts(dataset_dir: Path) -> None:
    users = pd.read_csv(dataset_dir / "users.csv", usecols=["user_id", "department"])
    ents = pd.read_csv(dataset_dir / "entitlements.csv", usecols=["entitlement_id", "app_id"])
    apps = pd.read_csv(dataset_dir / "applications.csv", usecols=["app_id", "owner_id", "sensitivity"])
    roles = pd.read_csv(dataset_dir / "roles.csv", usecols=["role_id"])
    ur = pd.read_csv(dataset_dir / "user_roles.csv", usecols=["user_id", "grant_method", "granted_date"])
    ue = pd.read_csv(dataset_dir / "user_entitlements.csv", usecols=["user_id", "grant_method", "granted_date"])
    hr = pd.read_csv(dataset_dir / "hr_events.csv", usecols=["user_id", "event_type"])
    gt = pd.read_csv(dataset_dir / "ground_truth.csv")

    assert len(users) >= MINIMUM_COUNTS["users"]
    assert users["department"].nunique() >= MINIMUM_COUNTS["departments"]
    assert len(ents) >= MINIMUM_COUNTS["entitlements"]
    assert len(apps) >= MINIMUM_COUNTS["applications"]
    assert apps["owner_id"].notna().all() and apps["sensitivity"].notna().all()
    assert len(roles) >= MINIMUM_COUNTS["roles"]
    assert (len(ur) + len(ue)) >= MINIMUM_COUNTS["total_assignments"]
    assert set(ur["grant_method"].unique()).issubset({"role", "request", "direct"})
    assert set(ue["grant_method"].unique()).issubset({"role", "request", "direct"})
    assert ur["granted_date"].notna().all() and ue["granted_date"].notna().all()

    moved_pct = 100.0 * hr[hr["event_type"] == "move"]["user_id"].nunique() / len(users)
    assert moved_pct >= MINIMUM_COUNTS["hr_moved_ratio_pct"]

    planted_count = int(gt["is_planted"].sum())
    assert planted_count >= MINIMUM_COUNTS["planted_violations"]

    gstats = compute_graph_stats(dataset_dir)
    assert gstats["manager_depth"] >= MINIMUM_COUNTS["manager_depth"]
    assert gstats["role_max_depth"] >= MINIMUM_COUNTS["role_max_depth"]
    assert gstats["role_cycles"] >= MINIMUM_COUNTS["role_cycles"]


def test_ground_truth_has_all_violation_types(dataset_dir: Path) -> None:
    gt = pd.read_csv(dataset_dir / "ground_truth.csv")
    all_types = set()
    for s in gt["violation_types"].dropna():
        all_types.update(str(s).split("|"))
    for expected in ["direct", "role", "nested", "cycle", "cross_app", "three_way", "expired_exception"]:
        assert expected in all_types, f"Missing violation type in ground_truth: {expected}"
    assert gt["has_active_exception"].any(), "Expected at least one active exception in ground_truth"
    assert gt["has_expired_exception"].any(), "Expected at least one expired exception in ground_truth"


def test_reproducible_small_seed(tmp_path: Path) -> None:
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    s1 = generate_dataset(d1, RULES_PATH, seed=123, n_users=500, n_entitlements=1000, n_roles=250, n_planted_target=40)
    s2 = generate_dataset(d2, RULES_PATH, seed=123, n_users=500, n_entitlements=1000, n_roles=250, n_planted_target=40)
    assert s1 == s2
    gt1 = pd.read_csv(d1 / "ground_truth.csv")
    gt2 = pd.read_csv(d2 / "ground_truth.csv")
    pd.testing.assert_frame_equal(gt1, gt2)
