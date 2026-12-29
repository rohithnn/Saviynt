"""Access path tracing and plain-English explanation builder (cycle-safe)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.engine import DetectionEngine


@dataclass(frozen=True)
class DirectGrantSource:
    """One direct user assignment that leads to a target entitlement."""

    assignment_type: str  # "entitlement" or "role"
    assignment_id: str    # entitlement_id or role_id
    grant_method: str     # "role" | "request" | "direct"
    granted_date: str     # ISO date string
    path_nodes: Tuple[str, ...]  # e.g., (role_a, role_b, ent_id) or (ent_id,)
    hits_cycle: bool = False


@dataclass
class EntitlementTrace:
    """Full path explanation for one conflicting entitlement held by a user."""

    entitlement_id: str
    entitlement_name: str
    app_id: str
    shortest_chain: str                 # e.g. "Priya Sharma -> Finance Analyst -> AP Clerk -> Payment Approve"
    shortest_path_nodes: List[str]      # node IDs without repeating any node
    plain_english: str                  # sentence with grant method & date
    all_sources: List[DirectGrantSource] = field(default_factory=list)
    hits_cycle: bool = False
    max_depth: int = 0                  # role hops (0 = direct entitlement)


def _shortest_role_path_to_ent(
    start_role: str,
    target_ent: str,
    role_children: Dict[str, List[str]],
    role_ents: Dict[str, Set[str]],
    cycle_roles: Set[str],
) -> Optional[Tuple[List[str], bool]]:
    """Cycle-safe BFS returning shortest node list [start_role, ..., leaf_role] with no repeats."""
    if target_ent in role_ents.get(start_role, ()):
        return [start_role], (start_role in cycle_roles)

    visited: Set[str] = {start_role}
    q: deque[Tuple[List[str], bool]] = deque([([start_role], start_role in cycle_roles)])
    while q:
        path, saw_cycle = q.popleft()
        curr = path[-1]
        for child in role_children.get(curr, ()):
            if child in visited:
                continue
            visited.add(child)
            new_path = path + [child]
            new_cycle = saw_cycle or (child in cycle_roles)
            if target_ent in role_ents.get(child, ()):
                return new_path, new_cycle
            q.append((new_path, new_cycle))
    return None


def trace_entitlement_for_user(
    engine: DetectionEngine,
    user_id: str,
    user_name: str,
    ent_id: str,
    ent_names: Dict[str, str],
    role_names: Dict[str, str],
    ur_meta: Dict[Tuple[str, str], Tuple[str, str]],
    ue_meta: Dict[Tuple[str, str], Tuple[str, str]],
) -> EntitlementTrace:
    """Record shortest path and EVERY direct user assignment leading to ent_id."""
    ent_label = ent_names.get(ent_id, ent_id)
    app_id = engine.ent_to_app.get(ent_id, "") if hasattr(engine, "ent_to_app") else engine.entitlement_to_app.get(ent_id, "")
    sources: List[DirectGrantSource] = []

    # 1. Check direct user_entitlement grant
    if ent_id in engine.user_entitlements.get(user_id, ()):
        method, gdate = ue_meta.get((user_id, ent_id), ("direct", "unknown"))
        sources.append(
            DirectGrantSource(
                assignment_type="entitlement",
                assignment_id=ent_id,
                grant_method=method,
                granted_date=gdate,
                path_nodes=(ent_id,),
                hits_cycle=False,
            )
        )

    # 2. Check every assigned user_role that reaches ent_id
    target_bit = engine.ent_to_bit.get(ent_id, 0)
    for r_id in engine.user_roles.get(user_id, ()):
        r_mask = engine.role_rel_mask.get(r_id, 0)
        if target_bit and not (r_mask & target_bit):
            continue
        res = _shortest_role_path_to_ent(
            r_id, ent_id, engine.role_children, engine.role_entitlements, engine.cycle_roles
        )
        if res is not None:
            r_path, hit_cyc = res
            method, gdate = ur_meta.get((user_id, r_id), ("role", "unknown"))
            sources.append(
                DirectGrantSource(
                    assignment_type="role",
                    assignment_id=r_id,
                    grant_method=method,
                    granted_date=gdate,
                    path_nodes=tuple(r_path) + (ent_id,),
                    hits_cycle=hit_cyc,
                )
            )

    if not sources:
        return EntitlementTrace(
            entitlement_id=ent_id,
            entitlement_name=ent_label,
            app_id=app_id,
            shortest_chain=f"{user_name} -> (no path found)",
            shortest_path_nodes=[],
            plain_english=f"{user_name} does not currently hold '{ent_label}'.",
            all_sources=[],
        )

    # Choose shortest path (ties broken deterministically)
    sources.sort(key=lambda s: (len(s.path_nodes), s.assignment_type, s.assignment_id))
    best = sources[0]

    # Build readable chain without repeated nodes
    readable_nodes: List[str] = [user_name]
    seen_labels: Set[str] = {user_name}
    for node_id in best.path_nodes[:-1]:
        lbl = role_names.get(node_id, node_id)
        if lbl not in seen_labels:
            seen_labels.add(lbl)
            readable_nodes.append(lbl)
    readable_nodes.append(ent_label)
    chain = " -> ".join(readable_nodes)

    if best.assignment_type == "entitlement":
        sentence = (
            f"{user_name} holds '{ent_label}' directly "
            f"(granted via {best.grant_method} on {best.granted_date})."
        )
    else:
        top_role_name = role_names.get(best.assignment_id, best.assignment_id)
        hops = len(best.path_nodes) - 2
        if hops <= 0:
            sentence = (
                f"{user_name} holds '{ent_label}' through assigned role '{top_role_name}' "
                f"(granted via {best.grant_method} on {best.granted_date})."
            )
        else:
            inter = " -> ".join(role_names.get(r, r) for r in best.path_nodes[1:-1])
            cyc_note = " (passing through a role cycle)" if best.hits_cycle else ""
            sentence = (
                f"{user_name} holds '{ent_label}' via role '{top_role_name}' "
                f"(granted via {best.grant_method} on {best.granted_date}), "
                f"inherited through {inter}{cyc_note}."
            )

    if len(sources) > 1:
        sentence += f" Note: {len(sources)} separate direct assignments provide this entitlement."

    any_cycle = any(s.hits_cycle for s in sources)
    max_depth = max(len(s.path_nodes) - 1 for s in sources)
    return EntitlementTrace(
        entitlement_id=ent_id,
        entitlement_name=ent_label,
        app_id=app_id,
        shortest_chain=chain,
        shortest_path_nodes=list(best.path_nodes),
        plain_english=sentence,
        all_sources=sources,
        hits_cycle=any_cycle,
        max_depth=max_depth,
    )


def classify_violation_types(
    traces: List[EntitlementTrace],
    is_cross_app: bool,
    is_three_way: bool,
    exception_status: str = "none",
) -> List[str]:
    """Derive sorted violation type tags from traces and rule metadata."""
    tags: Set[str] = set()
    if is_cross_app:
        tags.add("cross_app")
    if is_three_way:
        tags.add("three_way")
    for tr in traces:
        for src in tr.all_sources:
            if src.assignment_type == "entitlement":
                tags.add("direct")
            else:
                tags.add("role")
                role_depth = len(src.path_nodes) - 1
                if role_depth >= 3:
                    tags.add("nested")
                if src.hits_cycle:
                    tags.add("cycle")
    if exception_status == "expired":
        tags.add("expired_exception")
    return sorted(tags)
