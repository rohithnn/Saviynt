"""Stretch goals: entitlement-level FP-Growth role mining (mlxtend) and HR-move privilege creep."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import duckdb
import pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from src.engine import DetectionEngine


def mine_candidate_roles(
    data_dir: Path,
    engine: DetectionEngine,
    min_support: float = 0.03,
    max_candidates: int = 40,
    top_k_ents_per_group: int = 35,
) -> pd.DataFrame:
    """Mine candidate business roles from entitlement assignments per (department, title).

    Prunes rare entitlements before running mlxtend FP-Growth for CPU efficiency.
    Reports: mapped_department, mapped_title, entitlements, entitlement_names,
    bundle_size, members, group_size, coverage_share, and violation_delta.
    """
    users_df = pd.read_csv(
        data_dir / "users.csv",
        usecols=["user_id", "department", "title", "status"],
    )
    active_users = users_df[users_df["status"] == "active"]

    ents_df = pd.read_csv(
        data_dir / "entitlements.csv",
        usecols=["entitlement_id", "entitlement_name"],
    )
    ent_names = dict(zip(ents_df["entitlement_id"], ents_df["entitlement_name"]))

    # Load direct user_entitlements per active user
    ue_df = pd.read_csv(
        data_dir / "user_entitlements.csv",
        usecols=["user_id", "entitlement_id"],
    )
    user_direct_ents: Dict[str, List[str]] = defaultdict(list)
    for u_id, e_id in zip(ue_df["user_id"], ue_df["entitlement_id"]):
        user_direct_ents[str(u_id)].append(str(e_id))

    groups = active_users.groupby(["department", "title"])["user_id"].apply(list)
    candidates: List[dict] = []

    for (dept, title), u_list in groups.items():
        group_size = len(u_list)
        if group_size < 15:
            continue

        # Count entitlement frequencies inside this (department, title) group and prune rare ones
        e_counts: Dict[str, int] = defaultdict(int)
        for u in u_list:
            for e in set(user_direct_ents.get(u, ())):
                e_counts[e] += 1

        min_count = max(2, int(min_support * group_size))
        frequent_pool = [
            (e, c) for e, c in e_counts.items() if c >= min_count
        ]
        if not frequent_pool:
            continue

        frequent_pool.sort(key=lambda x: -x[1])
        kept_ents = {e for e, _ in frequent_pool[:top_k_ents_per_group]}

        txns = [
            [e for e in set(user_direct_ents.get(u, ())) if e in kept_ents]
            for u in u_list
        ]
        if not any(txns):
            continue

        te = TransactionEncoder()
        arr = te.fit(txns).transform(txns)
        df_bin = pd.DataFrame(arr, columns=te.columns_)

        freq = fpgrowth(df_bin, min_support=min_support, use_colnames=True, max_len=4)
        if freq.empty:
            continue

        # Prefer multi-entitlement bundles (>= 2) when available
        multi = freq[freq["itemsets"].apply(len) >= 2]
        pick = multi if not multi.empty else freq
        pick = pick.sort_values(
            ["support"], ascending=[False]
        ).head(3)

        for row in pick.itertuples(index=False):
            bundle = sorted(list(row.itemsets))
            support = float(row.support)
            members = int(round(support * group_size))

            # Compute SoD violation_delta if this entitlement bundle were granted to all users in group
            bundle_mask = 0
            for eid in bundle:
                bundle_mask |= engine.ent_to_bit.get(eid, 0)

            violation_delta = 0
            if bundle_mask:
                for u in u_list:
                    before_m = engine.user_relevant_mask(u)
                    after_m = before_m | bundle_mask
                    for rule in engine.rules:
                        had = (before_m & rule.mask) == rule.mask
                        has = (after_m & rule.mask) == rule.mask
                        if has and not had:
                            violation_delta += 1

            candidates.append(
                {
                    "mapped_department": dept,
                    "mapped_title": title,
                    "entitlements": "|".join(bundle),
                    "entitlement_names": " + ".join(ent_names.get(e, e) for e in bundle),
                    "bundle_size": len(bundle),
                    "members": members,
                    "group_size": group_size,
                    "coverage_share": round(support, 4),
                    "violation_delta": violation_delta,
                }
            )

    res_df = pd.DataFrame(candidates)
    if not res_df.empty:
        res_df = (
            res_df.sort_values(
                ["bundle_size", "coverage_share", "members"],
                ascending=[False, False, False],
            )
            .head(max_candidates)
            .reset_index(drop=True)
        )
    return res_df


def detect_privilege_creep(
    data_dir: Path,
    engine: DetectionEngine,
    max_new_peer_share: float = 0.10,
) -> pd.DataFrame:
    """Detect retained old-department roles AND retained pre-move direct entitlements.

    Flags moved users who still hold:
      1. Roles belonging to their old_department held by <= max_new_peer_share of new-dept peers.
      2. Direct entitlements granted strictly BEFORE their move_date held by
         <= max_new_peer_share of new-dept peers.
    """
    users_df = pd.read_csv(
        data_dir / "users.csv",
        usecols=["user_id", "full_name", "department", "title", "status"],
    )
    roles_df = pd.read_csv(data_dir / "roles.csv", usecols=["role_id", "role_name", "department"])
    ents_df = pd.read_csv(data_dir / "entitlements.csv", usecols=["entitlement_id", "entitlement_name"])
    hr_df = pd.read_csv(data_dir / "hr_events.csv")
    ue_df = pd.read_csv(
        data_dir / "user_entitlements.csv",
        usecols=["user_id", "entitlement_id", "granted_date"],
    )

    moves = hr_df[hr_df["event_type"] == "move"].sort_values("event_date")
    if moves.empty:
        return pd.DataFrame()

    latest_moves = moves.drop_duplicates(subset=["user_id"], keep="last")
    moved_user_ids: Set[str] = set(latest_moves["user_id"].astype(str))

    role_dept: Dict[str, str] = dict(zip(roles_df["role_id"], roles_df["department"]))
    role_names: Dict[str, str] = dict(zip(roles_df["role_id"], roles_df["role_name"]))
    ent_names: Dict[str, str] = dict(zip(ents_df["entitlement_id"], ents_df["entitlement_name"]))
    user_names: Dict[str, str] = dict(zip(users_df["user_id"], users_df["full_name"]))
    user_dept: Dict[str, str] = dict(zip(users_df["user_id"], users_df["department"]))

    # Department sizes and role holder counts
    dept_sizes: Dict[str, int] = defaultdict(int)
    dept_role_holders: Dict[Tuple[str, str], int] = defaultdict(int)
    for row in users_df.itertuples(index=False):
        d = str(row.department)
        dept_sizes[d] += 1
        for rid in set(engine.user_roles.get(str(row.user_id), ())):
            dept_role_holders[(d, rid)] += 1

    # Vectorized department-level direct entitlement holder counts
    ue_with_dept = ue_df.merge(users_df[["user_id", "department"]], on="user_id", how="inner")
    dept_ent_counts_s = ue_with_dept.groupby(["department", "entitlement_id"]).size()
    dept_ent_holders: Dict[Tuple[str, str], int] = dept_ent_counts_s.to_dict()

    # Collect pre-move direct entitlements only for moved users (fast!)
    ue_moved = ue_df[ue_df["user_id"].isin(moved_user_ids)]
    moved_direct_ents: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for row in ue_moved.itertuples(index=False):
        moved_direct_ents[str(row.user_id)].append((str(row.entitlement_id), str(row.granted_date)[:10]))

    creep_rows: List[dict] = []
    for mv in latest_moves.itertuples(index=False):
        uid = str(mv.user_id)
        old_d = str(mv.old_department)
        new_d = user_dept.get(uid, str(mv.new_department))
        move_dt = str(mv.event_date)[:10]
        if not old_d or old_d == new_d:
            continue

        new_size = max(1, dept_sizes.get(new_d, 1) - 1)

        # 1. Retained old-department roles
        for rid in set(engine.user_roles.get(uid, ())):
            if role_dept.get(rid, "") != old_d:
                continue
            holders_in_new = max(0, dept_role_holders.get((new_d, rid), 0) - 1)
            new_peer_share = holders_in_new / new_size
            if new_peer_share <= max_new_peer_share:
                creep_rows.append(
                    {
                        "user_id": uid,
                        "user_name": user_names.get(uid, uid),
                        "old_department": old_d,
                        "new_department": new_d,
                        "move_date": move_dt,
                        "item_type": "role",
                        "item_id": rid,
                        "item_name": role_names.get(rid, rid),
                        "granted_date": "",
                        "new_dept_peer_share": round(new_peer_share, 4),
                    }
                )

        # 2. Retained pre-move direct entitlements rarely held by new-dept peers
        for eid, g_dt in moved_direct_ents.get(uid, ()):
            if g_dt >= move_dt:
                continue
            holders_in_new = max(0, dept_ent_holders.get((new_d, eid), 0) - 1)
            new_peer_share = holders_in_new / new_size
            if new_peer_share <= max_new_peer_share:
                creep_rows.append(
                    {
                        "user_id": uid,
                        "user_name": user_names.get(uid, uid),
                        "old_department": old_d,
                        "new_department": new_d,
                        "move_date": move_dt,
                        "item_type": "entitlement",
                        "item_id": eid,
                        "item_name": ent_names.get(eid, eid),
                        "granted_date": g_dt,
                        "new_dept_peer_share": round(new_peer_share, 4),
                    }
                )

    res_df = pd.DataFrame(creep_rows)
    if not res_df.empty:
        res_df = res_df.sort_values(
            ["item_type", "new_dept_peer_share", "move_date", "user_id"]
        ).reset_index(drop=True)
    return res_df


def save_stretch_to_duckdb(
    db_path: Path,
    mined_roles_df: pd.DataFrame,
    creep_df: pd.DataFrame,
) -> None:
    """Persist stretch views to DuckDB so the Streamlit UI auto-displays their tabs."""
    con = duckdb.connect(str(db_path))
    try:
        if not mined_roles_df.empty:
            con.register("_mr", mined_roles_df)
            con.execute("CREATE OR REPLACE TABLE mined_roles_view AS SELECT * FROM _mr")
            con.unregister("_mr")
        else:
            con.execute(
                """
                CREATE OR REPLACE TABLE mined_roles_view (
                    mapped_department VARCHAR, mapped_title VARCHAR, entitlements VARCHAR,
                    entitlement_names VARCHAR, bundle_size INTEGER, members INTEGER,
                    group_size INTEGER, coverage_share DOUBLE, violation_delta INTEGER
                )
                """
            )

        if not creep_df.empty:
            con.register("_pc", creep_df)
            con.execute("CREATE OR REPLACE TABLE privilege_creep_view AS SELECT * FROM _pc")
            con.unregister("_pc")
        else:
            con.execute(
                """
                CREATE OR REPLACE TABLE privilege_creep_view (
                    user_id VARCHAR, user_name VARCHAR, old_department VARCHAR,
                    new_department VARCHAR, move_date VARCHAR, item_type VARCHAR,
                    item_id VARCHAR, item_name VARCHAR, granted_date VARCHAR,
                    new_dept_peer_share DOUBLE
                )
                """
            )
    finally:
        con.close()
