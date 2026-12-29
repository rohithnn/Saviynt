"""Phase 3 tests: cycle-safe paths, exceptions, cut-all-paths fixes, ranking, and toxic shared roles."""

from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.engine import DetectionEngine
from src.exceptions import load_exceptions
from src.fixer import (
    PeerStatsIndex,
    detect_toxic_shared_roles,
    recommend_fixes_for_violation,
    verify_fix_removes_violation,
)
from src.paths import classify_violation_types, trace_entitlement_for_user
from src.rules import SoDRule

DATA_DIR = Path("data")
RULES_PATH = Path("rules.yaml")


def test_cycle_safe_path_has_no_repeated_nodes() -> None:
    role_children = {"A": ["B"], "B": ["C"], "C": ["A"]}
    role_ents = {"C": {"E1"}, "B": {"E2"}}
    engine = DetectionEngine(
        rules=[SoDRule("R1", "Cycle Rule", ("E1", "E2"), "critical", "desc", False)],
        role_children=role_children,
        role_entitlements=role_ents,
        user_roles={"U1": ["A"]},
        user_entitlements={},
        entitlement_to_app={"E1": "APP1", "E2": "APP1"},
    )
    tr = trace_entitlement_for_user(
        engine=engine,
        user_id="U1",
        user_name="Priya Sharma",
        ent_id="E1",
        ent_names={"E1": "Approve Payment"},
        role_names={"A": "Role A", "B": "Role B", "C": "Role C"},
        ur_meta={("U1", "A"): ("request", "2025-06-15")},
        ue_meta={},
    )
    assert len(tr.shortest_path_nodes) == len(set(tr.shortest_path_nodes))
    assert tr.hits_cycle is True
    assert "Priya Sharma" in tr.shortest_chain
    assert "Approve Payment" in tr.shortest_chain
    assert "request" in tr.plain_english
    assert "2025-06-15" in tr.plain_english


def test_dual_path_fix_cuts_all_paths_and_verifies() -> None:
    # U1 gets E1 via BOTH direct entitlement AND role R_E1, and E2 via role R_E2
    engine = DetectionEngine(
        rules=[SoDRule("R1", "Dual Path", ("E1", "E2"), "critical", "desc", False)],
        role_children={},
        role_entitlements={"R_E1": {"E1", "BG1"}, "R_E2": {"E2"}},
        user_roles={"U1": ["R_E1", "R_E2"], "U2": ["R_E2"], "U3": ["R_E2"]},
        user_entitlements={"U1": {"E1"}},
        entitlement_to_app={"E1": "APP1", "E2": "APP2", "BG1": "APP3"},
    )
    users_df = pd.DataFrame(
        [
            {"user_id": "U1", "title": "Clerk", "department": "Finance"},
            {"user_id": "U2", "title": "Clerk", "department": "Finance"},
            {"user_id": "U3", "title": "Clerk", "department": "Finance"},
        ]
    )
    peer_idx = PeerStatsIndex(users_df, engine)
    tr1 = trace_entitlement_for_user(
        engine, "U1", "Priya", "E1", {"E1": "E1"}, {"R_E1": "R_E1"},
        {("U1", "R_E1"): ("role", "2025-01-01")}, {("U1", "E1"): ("direct", "2025-02-01")}
    )
    tr2 = trace_entitlement_for_user(
        engine, "U1", "Priya", "E2", {"E2": "E2"}, {"R_E2": "R_E2"},
        {("U1", "R_E2"): ("role", "2025-01-02")}, {}
    )
    assert len(tr1.all_sources) == 2

    hits = engine.detect_user("U1")
    fixes = recommend_fixes_for_violation(
        engine, "U1", "R1", [tr1, tr2], hits, peer_idx,
        {"E1": "E1", "E2": "E2"}, {"R_E1": "R_E1", "R_E2": "R_E2"}
    )
    # E1 candidate must remove BOTH direct E1 and role R_E1!
    e1_fix = [f for f in fixes if f.target_entitlement == "E1"][0]
    assert len(e1_fix.removals) == 2
    assert e1_fix.unique_ents_lost == 1  # BG1 lost
    assert e1_fix.lost_apps == ["APP3"]

    # Peer share favors removing E1 (0% of peers hold R_E1/E1) over E2 (100% of peers hold R_E2)
    assert fixes[0].target_entitlement == "E1"
    for f in fixes:
        assert verify_fix_removes_violation(engine, "U1", "R1", f) is True


def test_exceptions_active_vs_expired() -> None:
    df = pd.DataFrame(
        [
            {
                "exception_id": "E1",
                "user_id": "U1",
                "rule_id": "R1",
                "owner": "MGR1",
                "reason": "temp",
                "created_date": "2026-01-01",
                "expiry_date": "2027-06-01",
            },
            {
                "exception_id": "E2",
                "user_id": "U2",
                "rule_id": "R2",
                "owner": "MGR1",
                "reason": "old",
                "created_date": "2025-01-01",
                "expiry_date": "2026-01-01",
            },
        ]
    )
    ex_map = load_exceptions(df, reference_date="2026-12-29")
    assert ex_map[("U1", "R1")].status == "active"
    assert ex_map[("U2", "R2")].status == "expired"


def test_full_dataset_all_recommended_fixes_eliminate_violations() -> None:
    engine = DetectionEngine.from_data_dir(DATA_DIR, RULES_PATH)
    users_df = pd.read_csv(DATA_DIR / "users.csv", usecols=["user_id", "full_name", "title", "department"])
    ents_df = pd.read_csv(DATA_DIR / "entitlements.csv", usecols=["entitlement_id", "entitlement_name"])
    roles_df = pd.read_csv(DATA_DIR / "roles.csv", usecols=["role_id", "role_name"])
    ur_df = pd.read_csv(DATA_DIR / "user_roles.csv")
    ue_df = pd.read_csv(DATA_DIR / "user_entitlements.csv")

    user_names = dict(zip(users_df["user_id"], users_df["full_name"]))
    ent_names = dict(zip(ents_df["entitlement_id"], ents_df["entitlement_name"]))
    role_names = dict(zip(roles_df["role_id"], roles_df["role_name"]))
    ur_meta = {(r.user_id, r.role_id): (r.grant_method, r.granted_date) for r in ur_df.itertuples(index=False)}
    ue_meta = {
        (r.user_id, r.entitlement_id): (r.grant_method, r.granted_date)
        for r in ue_df[ue_df["entitlement_id"].isin(engine.relevant_ents)].itertuples(index=False)
    }

    peer_idx = PeerStatsIndex(users_df, engine)
    all_hits = engine.detect_all()
    hits_by_user = defaultdict(list)
    for h in all_hits:
        hits_by_user[h.user_id].append(h)

    assert len(all_hits) >= 500
    for h in all_hits:
        u_name = user_names.get(h.user_id, h.user_id)
        traces = [
            trace_entitlement_for_user(
                engine, h.user_id, u_name, e, ent_names, role_names, ur_meta, ue_meta
            )
            for e in h.conflicting_entitlements
        ]
        fixes = recommend_fixes_for_violation(
            engine, h.user_id, h.rule_id, traces, hits_by_user[h.user_id], peer_idx, ent_names, role_names
        )
        assert len(fixes) >= 1, f"No fix found for {(h.user_id, h.rule_id)}"
        assert verify_fix_removes_violation(engine, h.user_id, h.rule_id, fixes[0]) is True


def test_toxic_shared_roles_detected() -> None:
    engine = DetectionEngine.from_data_dir(DATA_DIR, RULES_PATH)
    roles_df = pd.read_csv(DATA_DIR / "roles.csv", usecols=["role_id", "role_name"])
    role_names = dict(zip(roles_df["role_id"], roles_df["role_name"]))
    toxic_roles = detect_toxic_shared_roles(engine, role_names, min_users=5)
    assert len(toxic_roles) >= 3
    assert all(tr.affected_users >= 20 for tr in toxic_roles[:3])
