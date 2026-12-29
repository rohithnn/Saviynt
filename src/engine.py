"""High-speed SoD Detection Engine using iterative Tarjan SCC + bitmasks.

Properties:
- Zero recursion (iterative Tarjan's SCC algorithm handles arbitrary nesting depth and cycles).
- Reverse topological propagation on the condensed SCC DAG.
- Bitmask detection over rule-relevant entitlements only for O(1) rule checks per user.
- Lazy full entitlement expansion computed strictly on demand for violating users.
- Zero hardcoded IDs; never reads ground_truth.csv.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.rules import SoDRule, load_rules


def tarjan_scc_iterative(
    nodes: Set[str], adj: Dict[str, List[str]]
) -> Tuple[List[List[str]], Dict[str, int]]:
    """Iterative Tarjan's strongly connected components algorithm.

    Returns (sccs, node_to_scc_id). Never hits Python recursion limits.
    """
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    tarjan_stack: List[str] = []
    sccs: List[List[str]] = []
    node_to_scc: Dict[str, int] = {}

    for start in sorted(nodes):
        if start in indices:
            continue

        # Call stack frames: [node, next_neighbor_index]
        call_stack: List[Tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, ni = call_stack[-1]
            neighbors = adj.get(v, ())
            if ni < len(neighbors):
                call_stack[-1] = (v, ni + 1)
                w = neighbors[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]

                if lowlink[v] == indices[v]:
                    scc_id = len(sccs)
                    comp: List[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        node_to_scc[w] = scc_id
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(comp)

    return sccs, node_to_scc


def build_condensed_dag(
    sccs: List[List[str]],
    node_to_scc: Dict[str, int],
    adj: Dict[str, List[str]],
) -> Tuple[Dict[int, Set[int]], List[int]]:
    """Build condensed SCC DAG and return (dag_children, reverse_topo_order).

    In reverse_topo_order, every child SCC appears before its parent SCC.
    """
    n_sccs = len(sccs)
    dag_children: Dict[int, Set[int]] = {i: set() for i in range(n_sccs)}
    dag_parents: Dict[int, Set[int]] = {i: set() for i in range(n_sccs)}
    out_deg = [0] * n_sccs

    for u, nbrs in adj.items():
        su = node_to_scc[u]
        for v in nbrs:
            sv = node_to_scc[v]
            if su != sv and sv not in dag_children[su]:
                dag_children[su].add(sv)
                dag_parents[sv].add(su)
                out_deg[su] += 1

    # Kahn's algorithm from sink SCCs upward -> reverse topological order
    q: deque[int] = deque(i for i in range(n_sccs) if out_deg[i] == 0)
    rev_topo: List[int] = []
    while q:
        s = q.popleft()
        rev_topo.append(s)
        for p in dag_parents[s]:
            out_deg[p] -= 1
            if out_deg[p] == 0:
                q.append(p)

    return dag_children, rev_topo


@dataclass
class RawDetection:
    """Raw rule hit before exception filtering and fix generation."""

    user_id: str
    rule_id: str
    rule_name: str
    risk: str
    conflicting_entitlements: Tuple[str, ...]
    is_three_way: bool
    is_cross_app: bool


class DetectionEngine:
    """Reusable detection engine holding condensed role bitmasks and access tables."""

    def __init__(
        self,
        rules: List[SoDRule],
        role_children: Dict[str, List[str]],
        role_entitlements: Dict[str, Set[str]],
        user_roles: Dict[str, List[str]],
        user_entitlements: Dict[str, Set[str]],
        entitlement_to_app: Dict[str, str],
    ) -> None:
        self.role_children = role_children
        self.role_entitlements = role_entitlements
        self.user_roles = user_roles
        self.user_entitlements = user_entitlements
        self.entitlement_to_app = entitlement_to_app

        # Assign bit positions to rule-relevant entitlements only
        rel_ents: List[str] = []
        seen_rel: Set[str] = set()
        for r in rules:
            for e in r.entitlements:
                if e not in seen_rel:
                    seen_rel.add(e)
                    rel_ents.append(e)

        self.ent_to_bit: Dict[str, int] = {e: (1 << i) for i, e in enumerate(rel_ents)}
        self.relevant_ents: Set[str] = seen_rel

        # Populate bitmasks & cross-app flag on rules
        compiled_rules: List[SoDRule] = []
        for r in rules:
            mask = 0
            for e in r.entitlements:
                mask |= self.ent_to_bit[e]
            apps = {self.entitlement_to_app.get(e, "") for e in r.entitlements}
            compiled_rules.append(
                replace(r, mask=mask, is_cross_app=(len(apps) > 1))
            )
        self.rules: List[SoDRule] = compiled_rules
        self.rules_by_id: Dict[str, SoDRule] = {r.id: r for r in self.rules}

        # Collect all roles appearing anywhere in graph or assignments
        all_roles: Set[str] = set(role_children.keys()) | set(role_entitlements.keys())
        for nbrs in role_children.values():
            all_roles.update(nbrs)

        # Condense role graph with iterative Tarjan SCC + reverse topo propagation
        self.sccs, self.role_to_scc = tarjan_scc_iterative(all_roles, role_children)
        self.dag_children, self.rev_topo = build_condensed_dag(
            self.sccs, self.role_to_scc, role_children
        )
        self.cycle_roles: Set[str] = {
            r for comp in self.sccs if len(comp) > 1 for r in comp
        }

        # Propagate rule-relevant bitmasks bottom-up in reverse topological order
        self.scc_rel_mask: List[int] = [0] * len(self.sccs)
        for s_id, comp in enumerate(self.sccs):
            m = 0
            for role_id in comp:
                for eid in role_entitlements.get(role_id, ()):
                    bit = self.ent_to_bit.get(eid)
                    if bit:
                        m |= bit
            self.scc_rel_mask[s_id] = m

        for s_id in self.rev_topo:
            m = self.scc_rel_mask[s_id]
            for child_scc in self.dag_children[s_id]:
                m |= self.scc_rel_mask[child_scc]
            self.scc_rel_mask[s_id] = m

        # Precompute role_id -> effective rule-relevant bitmask
        self.role_rel_mask: Dict[str, int] = {}
        for role_id, s_id in self.role_to_scc.items():
            m = self.scc_rel_mask[s_id]
            if m:
                self.role_rel_mask[role_id] = m

        # Lazy cache for full role entitlement expansion (computed only if needed)
        self._full_scc_cache: Dict[int, Set[str]] = {}

    @classmethod
    def from_data_dir(cls, data_dir: Path, rules_path: Path) -> "DetectionEngine":
        """Construct engine directly from canonical CSV files (never reads ground_truth)."""
        ent_df = pd.read_csv(data_dir / "entitlements.csv", usecols=["entitlement_id", "app_id"])
        ent_to_app = dict(zip(ent_df["entitlement_id"], ent_df["app_id"]))

        rules = load_rules(
            rules_path,
            known_entitlements=ent_to_app.keys(),
            entitlement_to_app=ent_to_app,
        )

        rc_df = pd.read_csv(data_dir / "role_children.csv")
        role_children: Dict[str, List[str]] = defaultdict(list)
        for p, c in zip(rc_df["parent_role_id"], rc_df["child_role_id"]):
            role_children[p].append(c)

        re_df = pd.read_csv(data_dir / "role_entitlements.csv")
        role_ents: Dict[str, Set[str]] = defaultdict(set)
        for r_id, e_id in zip(re_df["role_id"], re_df["entitlement_id"]):
            role_ents[r_id].add(e_id)

        ur_df = pd.read_csv(data_dir / "user_roles.csv", usecols=["user_id", "role_id"])
        user_roles: Dict[str, List[str]] = defaultdict(list)
        for u_id, r_id in zip(ur_df["user_id"], ur_df["role_id"]):
            user_roles[u_id].append(r_id)

        ue_df = pd.read_csv(data_dir / "user_entitlements.csv", usecols=["user_id", "entitlement_id"])
        user_ents: Dict[str, Set[str]] = defaultdict(set)
        for u_id, e_id in zip(ue_df["user_id"], ue_df["entitlement_id"]):
            user_ents[u_id].add(e_id)

        return cls(
            rules=rules,
            role_children=role_children,
            role_entitlements=role_ents,
            user_roles=user_roles,
            user_entitlements=user_ents,
            entitlement_to_app=ent_to_app,
        )

    def user_relevant_mask(self, user_id: str) -> int:
        """Compute OR-ed rule-relevant bitmask for one user."""
        m = 0
        for e_id in self.user_entitlements.get(user_id, ()):
            bit = self.ent_to_bit.get(e_id)
            if bit:
                m |= bit
        for r_id in self.user_roles.get(user_id, ()):
            rm = self.role_rel_mask.get(r_id)
            if rm:
                m |= rm
        return m

    def detect_user(self, user_id: str) -> List[RawDetection]:
        """Run fast bitmask detection for a single user."""
        u_mask = self.user_relevant_mask(user_id)
        if not u_mask:
            return []
        hits: List[RawDetection] = []
        for r in self.rules:
            if (u_mask & r.mask) == r.mask:
                hits.append(
                    RawDetection(
                        user_id=user_id,
                        rule_id=r.id,
                        rule_name=r.name,
                        risk=r.risk,
                        conflicting_entitlements=r.entitlements,
                        is_three_way=r.is_three_way,
                        is_cross_app=r.is_cross_app,
                    )
                )
        return hits

    def detect_all(self) -> List[RawDetection]:
        """Run bitmask detection across all users who hold any rule-relevant access."""
        # Build candidate user masks incrementally using only relevant assignments
        user_masks: Dict[str, int] = {}

        for u_id, e_set in self.user_entitlements.items():
            rel = e_set & self.relevant_ents
            if rel:
                m = 0
                for e_id in rel:
                    m |= self.ent_to_bit[e_id]
                user_masks[u_id] = user_masks.get(u_id, 0) | m

        for u_id, r_list in self.user_roles.items():
            m = 0
            for r_id in r_list:
                rm = self.role_rel_mask.get(r_id)
                if rm:
                    m |= rm
            if m:
                user_masks[u_id] = user_masks.get(u_id, 0) | m

        hits: List[RawDetection] = []
        for u_id in sorted(user_masks.keys()):
            u_mask = user_masks[u_id]
            for r in self.rules:
                if (u_mask & r.mask) == r.mask:
                    hits.append(
                        RawDetection(
                            user_id=u_id,
                            rule_id=r.id,
                            rule_name=r.name,
                            risk=r.risk,
                            conflicting_entitlements=r.entitlements,
                            is_three_way=r.is_three_way,
                            is_cross_app=r.is_cross_app,
                        )
                    )
        return hits

    def expand_role_full(self, role_id: str) -> Set[str]:
        """Lazily expand ALL entitlements (including background) reachable from a role."""
        s_id = self.role_to_scc.get(role_id)
        if s_id is None:
            return set()
        if s_id in self._full_scc_cache:
            return self._full_scc_cache[s_id]

        # Iterative post-order over condensed DAG starting at s_id
        stack: List[Tuple[int, bool]] = [(s_id, False)]
        while stack:
            curr, expanded = stack.pop()
            if curr in self._full_scc_cache:
                continue
            if not expanded:
                stack.append((curr, True))
                for child_scc in self.dag_children.get(curr, ()):
                    if child_scc not in self._full_scc_cache:
                        stack.append((child_scc, False))
            else:
                ents: Set[str] = set()
                for r in self.sccs[curr]:
                    ents.update(self.role_entitlements.get(r, ()))
                for child_scc in self.dag_children.get(curr, ()):
                    ents.update(self._full_scc_cache.get(child_scc, ()))
                self._full_scc_cache[curr] = ents

        return self._full_scc_cache[s_id]

    def expand_user_full(self, user_id: str) -> Set[str]:
        """Lazily expand ALL effective entitlements for a single user."""
        eff: Set[str] = set(self.user_entitlements.get(user_id, ()))
        for r_id in self.user_roles.get(user_id, ()):
            eff.update(self.expand_role_full(r_id))
        return eff
