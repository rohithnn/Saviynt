"""Independent brute-force DFS ground-truth verifier.

Deliberately shares NO code with src/engine.py (no Tarjan SCC, no topological
sort, no bitmasks). Reads raw CSVs and rules.yaml, performs plain DFS with a
per-start visited set to expand roles, and identifies every true SoD violation
including any accidental ones created during generation.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import yaml


def _load_rules_raw(rules_path: Path) -> List[dict]:
    with open(rules_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data.get("rules", []))


def _dfs_role_closure(
    start_role: str,
    role_children: Dict[str, List[str]],
    role_ents: Dict[str, Set[str]],
    relevant_ents: Set[str],
) -> Set[str]:
    """Plain iterative DFS from a single role with a visited set."""
    visited: Set[str] = set()
    stack: List[str] = [start_role]
    found: Set[str] = set()
    while stack:
        curr = stack.pop()
        if curr in visited:
            continue
        visited.add(curr)
        ents = role_ents.get(curr)
        if ents:
            found.update(ents & relevant_ents)
        for child in role_children.get(curr, ()):
            if child not in visited:
                stack.append(child)
    return found


def _dfs_role_paths_to_ent(
    start_role: str,
    target_ent: str,
    role_children: Dict[str, List[str]],
    role_ents: Dict[str, Set[str]],
    role_in_cycle: Set[str],
) -> Tuple[bool, int, bool]:
    """Plain BFS/DFS returning (reachable, min_depth_from_start_role, hits_cycle)."""
    if target_ent in role_ents.get(start_role, ()):
        return True, 1, start_role in role_in_cycle
    visited: Set[str] = {start_role}
    frontier: List[Tuple[str, int, bool]] = [(start_role, 1, start_role in role_in_cycle)]
    while frontier:
        next_frontier: List[Tuple[str, int, bool]] = []
        for curr, depth, saw_cycle in frontier:
            for child in role_children.get(curr, ()):
                if child in visited:
                    continue
                visited.add(child)
                c_cycle = saw_cycle or (child in role_in_cycle)
                if target_ent in role_ents.get(child, ()):
                    return True, depth + 1, c_cycle
                next_frontier.append((child, depth + 1, c_cycle))
        frontier = next_frontier
    return False, 0, False


def _detect_cycle_roles_brute(role_children: Dict[str, List[str]]) -> Set[str]:
    """Simple cycle detection by checking if any role can reach itself."""
    in_cycle: Set[str] = set()
    for start in role_children:
        stack = list(role_children[start])
        seen: Set[str] = set()
        while stack:
            node = stack.pop()
            if node == start:
                in_cycle.add(start)
                break
            if node in seen:
                continue
            seen.add(node)
            for nxt in role_children.get(node, ()):
                if nxt not in seen:
                    stack.append(nxt)
    return in_cycle


def verify_ground_truth(
    data_dir: Path,
    rules_path: Path,
    reference_date: Optional[str] = None,
    planted_pairs: Optional[Set[Tuple[str, str]]] = None,
    write_csv: bool = True,
) -> pd.DataFrame:
    """Compute true violations via independent DFS and optionally write ground_truth.csv."""
    ref_dt = date.fromisoformat(reference_date) if reference_date else date(2026, 12, 29)
    rules = _load_rules_raw(rules_path)
    planted_pairs = planted_pairs or set()

    ent_df = pd.read_csv(data_dir / "entitlements.csv", usecols=["entitlement_id", "app_id"])
    ent_to_app: Dict[str, str] = dict(zip(ent_df["entitlement_id"], ent_df["app_id"]))

    relevant_ents: Set[str] = set()
    for r in rules:
        relevant_ents.update(r["entitlements"])

    # Load role graph
    rc_df = pd.read_csv(data_dir / "role_children.csv")
    role_children: Dict[str, List[str]] = defaultdict(list)
    for p, c in zip(rc_df["parent_role_id"], rc_df["child_role_id"]):
        role_children[p].append(c)

    # Load only rule-relevant role entitlements for speed while staying pure DFS
    re_df = pd.read_csv(data_dir / "role_entitlements.csv")
    re_rel = re_df[re_df["entitlement_id"].isin(relevant_ents)]
    role_ents: Dict[str, Set[str]] = defaultdict(set)
    for r_id, e_id in zip(re_rel["role_id"], re_rel["entitlement_id"]):
        role_ents[r_id].add(e_id)

    # Memoize plain-DFS closure per role that can actually reach something relevant
    all_roles = set(role_children.keys()) | set(role_ents.keys())
    role_closure: Dict[str, Set[str]] = {}
    for role_id in all_roles:
        closure = _dfs_role_closure(role_id, role_children, role_ents, relevant_ents)
        if closure:
            role_closure[role_id] = closure

    # Detect roles involved in cycles (independent brute check)
    cycle_roles = _detect_cycle_roles_brute(role_children)

    # Load user assignments filtered to rule-relevant roles / entitlements
    ur_df = pd.read_csv(data_dir / "user_roles.csv", usecols=["user_id", "role_id"])
    ur_rel = ur_df[ur_df["role_id"].isin(role_closure.keys())]
    user_rel_roles: Dict[str, List[str]] = defaultdict(list)
    for u_id, r_id in zip(ur_rel["user_id"], ur_rel["role_id"]):
        user_rel_roles[u_id].append(r_id)

    ue_df = pd.read_csv(data_dir / "user_entitlements.csv", usecols=["user_id", "entitlement_id"])
    ue_rel = ue_df[ue_df["entitlement_id"].isin(relevant_ents)]
    user_direct_ents: Dict[str, Set[str]] = defaultdict(set)
    for u_id, e_id in zip(ue_rel["user_id"], ue_rel["entitlement_id"]):
        user_direct_ents[u_id].add(e_id)

    # Load exceptions keyed by (user_id, rule_id)
    ex_df = pd.read_csv(data_dir / "exceptions.csv")
    active_exceptions: Set[Tuple[str, str]] = set()
    expired_exceptions: Set[Tuple[str, str]] = set()
    for row in ex_df.itertuples(index=False):
        exp_dt = date.fromisoformat(str(row.expiry_date))
        key = (str(row.user_id), str(row.rule_id))
        if exp_dt >= ref_dt:
            active_exceptions.add(key)
        else:
            expired_exceptions.add(key)

    # Evaluate every candidate user with plain set checks
    candidate_users = sorted(set(user_rel_roles.keys()) | set(user_direct_ents.keys()))
    rows: List[dict] = []

    for u_id in candidate_users:
        direct_e = user_direct_ents.get(u_id, set())
        roles_u = user_rel_roles.get(u_id, [])
        eff_e: Set[str] = set(direct_e)
        for r_id in roles_u:
            eff_e.update(role_closure.get(r_id, ()))

        for rule in rules:
            req_ents = list(rule["entitlements"])
            if not all(e in eff_e for e in req_ents):
                continue

            v_types: Set[str] = set()
            apps = {ent_to_app.get(e, "") for e in req_ents}
            if len(apps) > 1:
                v_types.add("cross_app")
            if len(req_ents) == 3:
                v_types.add("three_way")

            for e in req_ents:
                if e in direct_e:
                    v_types.add("direct")
                for r_id in roles_u:
                    if e in role_closure.get(r_id, ()):
                        ok, depth, hit_cycle = _dfs_role_paths_to_ent(
                            r_id, e, role_children, role_ents, cycle_roles
                        )
                        if ok:
                            v_types.add("role")
                            if depth >= 3:
                                v_types.add("nested")
                            if hit_cycle:
                                v_types.add("cycle")

            key = (u_id, rule["id"])
            has_active = key in active_exceptions
            has_expired = key in expired_exceptions and not has_active
            if has_expired:
                v_types.add("expired_exception")

            rows.append(
                {
                    "user_id": u_id,
                    "rule_id": rule["id"],
                    "conflicting_entitlements": "|".join(req_ents),
                    "violation_types": "|".join(sorted(v_types)),
                    "has_active_exception": bool(has_active),
                    "has_expired_exception": bool(has_expired),
                    "is_planted": key in planted_pairs,
                }
            )

    gt_df = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "rule_id",
            "conflicting_entitlements",
            "violation_types",
            "has_active_exception",
            "has_expired_exception",
            "is_planted",
        ],
    )
    if write_csv:
        gt_df.to_csv(data_dir / "ground_truth.csv", index=False)
    return gt_df
