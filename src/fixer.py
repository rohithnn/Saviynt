"""Least-disruptive fix recommender and toxic shared-role detector.

Guarantees:
- Every candidate fix removes ALL direct assignments leading to at least one
  conflicting entitlement (cutting one of two paths is never proposed).
- Ranking order:
  1. Lowest average peer share (same title if >= 2 peers, else same department)
  2. Fewest unique other entitlements lost (no remaining assignment provides them)
  3. Fewest removals
  4. Most other violations also resolved by the same removal set
- Never edits a shared role to fix one user; reports toxic shared roles separately.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import pandas as pd

from src.engine import DetectionEngine, RawDetection
from src.paths import EntitlementTrace


@dataclass(frozen=True)
class RemovalAction:
    assignment_type: str  # "entitlement" or "role"
    assignment_id: str    # entitlement_id or role_id
    display_name: str


@dataclass
class FixCandidate:
    target_entitlement: str
    target_entitlement_name: str
    removals: List[RemovalAction]
    peer_share: float                  # avg share of peers holding these assignments
    peer_group_label: str              # e.g. "title 'AP Clerk' (n=142)"
    unique_ents_lost: int
    lost_entitlement_ids: List[str] = field(default_factory=list)
    lost_apps: List[str] = field(default_factory=list)
    other_violations_resolved: int = 0
    reason: str = ""


@dataclass
class ToxicSharedRole:
    role_id: str
    role_name: str
    rule_id: str
    rule_name: str
    risk: str
    affected_users: int


class PeerStatsIndex:
    """Fast peer-share lookup by (title) with fallback to (department)."""

    def __init__(
        self,
        users_df: pd.DataFrame,
        engine: DetectionEngine,
    ) -> None:
        self.user_title: Dict[str, str] = {}
        self.user_dept: Dict[str, str] = {}
        self.title_sizes: Dict[str, int] = defaultdict(int)
        self.dept_sizes: Dict[str, int] = defaultdict(int)

        self.title_role_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.dept_role_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.title_ent_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.dept_ent_counts: Dict[Tuple[str, str], int] = defaultdict(int)

        for row in users_df.itertuples(index=False):
            uid = str(row.user_id)
            title = str(row.title)
            dept = str(row.department)
            self.user_title[uid] = title
            self.user_dept[uid] = dept
            self.title_sizes[title] += 1
            self.dept_sizes[dept] += 1

            for rid in engine.user_roles.get(uid, ()):
                self.title_role_counts[(title, rid)] += 1
                self.dept_role_counts[(dept, rid)] += 1
            for eid in engine.user_entitlements.get(uid, ()):
                if eid in engine.relevant_ents:
                    self.title_ent_counts[(title, eid)] += 1
                    self.dept_ent_counts[(dept, eid)] += 1

    def peer_share_for_assignment(
        self, user_id: str, assignment_type: str, assignment_id: str
    ) -> Tuple[float, str]:
        title = self.user_title.get(user_id, "")
        dept = self.user_dept.get(user_id, "")
        t_size = self.title_sizes.get(title, 0)

        if t_size >= 2:
            denom = t_size - 1
            if assignment_type == "role":
                holders = max(0, self.title_role_counts.get((title, assignment_id), 0) - 1)
            else:
                holders = max(0, self.title_ent_counts.get((title, assignment_id), 0) - 1)
            return round(holders / denom, 4), f"same title '{title}' (n={t_size})"

        d_size = self.dept_sizes.get(dept, 1)
        denom = max(1, d_size - 1)
        if assignment_type == "role":
            holders = max(0, self.dept_role_counts.get((dept, assignment_id), 0) - 1)
        else:
            holders = max(0, self.dept_ent_counts.get((dept, assignment_id), 0) - 1)
        return round(holders / denom, 4), f"same department '{dept}' (n={d_size})"


def recommend_fixes_for_violation(
    engine: DetectionEngine,
    user_id: str,
    rule_id: str,
    traces: List[EntitlementTrace],
    user_all_raw_hits: List[RawDetection],
    peer_index: PeerStatsIndex,
    ent_names: Dict[str, str],
    role_names: Dict[str, str],
) -> List[FixCandidate]:
    """Generate and rank cut-ALL-paths fix candidates for one (user, rule) violation."""
    user_roles = list(engine.user_roles.get(user_id, ()))
    user_ents = set(engine.user_entitlements.get(user_id, ()))

    # Precompute full entitlement sets lazily for this user's assignments once
    full_before_by_role: Dict[str, Set[str]] = {
        r: engine.expand_role_full(r) for r in user_roles
    }

    candidates: List[FixCandidate] = []
    other_rules = [h.rule_id for h in user_all_raw_hits if h.rule_id != rule_id]

    for tr in traces:
        if not tr.all_sources:
            continue

        # Build complete cut-set: EVERY direct assignment of user leading to this entitlement
        dedup: Dict[Tuple[str, str], RemovalAction] = {}
        for src in tr.all_sources:
            key = (src.assignment_type, src.assignment_id)
            if key not in dedup:
                d_name = (
                    ent_names.get(src.assignment_id, src.assignment_id)
                    if src.assignment_type == "entitlement"
                    else role_names.get(src.assignment_id, src.assignment_id)
                )
                dedup[key] = RemovalAction(
                    assignment_type=src.assignment_type,
                    assignment_id=src.assignment_id,
                    display_name=d_name,
                )
        removals = sorted(dedup.values(), key=lambda a: (a.assignment_type, a.assignment_id))

        removed_roles = {a.assignment_id for a in removals if a.assignment_type == "role"}
        removed_ents = {a.assignment_id for a in removals if a.assignment_type == "entitlement"}

        # 1. Peer share (average across all removals in cut-set)
        shares: List[float] = []
        group_label = ""
        for a in removals:
            sh, gl = peer_index.peer_share_for_assignment(user_id, a.assignment_type, a.assignment_id)
            shares.append(sh)
            group_label = gl
        avg_peer_share = round(sum(shares) / len(shares), 4) if shares else 0.0

        # 2. Side effects: entitlements lost that NO remaining assignment provides
        full_before: Set[str] = set(user_ents)
        for r, eset in full_before_by_role.items():
            full_before.update(eset)

        full_after: Set[str] = set(user_ents - removed_ents)
        for r, eset in full_before_by_role.items():
            if r not in removed_roles:
                full_after.update(eset)

        lost_all = full_before - full_after
        lost_other = sorted(lost_all - {tr.entitlement_id})
        lost_apps = sorted(
            {engine.entitlement_to_app.get(e, "") for e in lost_other if engine.entitlement_to_app.get(e, "")}
        )

        # 4. How many OTHER violations are also resolved by removing this cut-set?
        rem_mask = 0
        for e in user_ents - removed_ents:
            b = engine.ent_to_bit.get(e)
            if b:
                rem_mask |= b
        for r in user_roles:
            if r not in removed_roles:
                rm = engine.role_rel_mask.get(r)
                if rm:
                    rem_mask |= rm

        other_resolved = 0
        for o_rid in other_rules:
            o_rule = engine.rules_by_id[o_rid]
            if (rem_mask & o_rule.mask) != o_rule.mask:
                other_resolved += 1

        rem_desc = ", ".join(f"{a.assignment_type}:{a.display_name}" for a in removals)
        reason = (
            f"Removes {len(removals)} assignment(s) [{rem_desc}] cutting ALL {len(tr.all_sources)} "
            f"path(s) to '{tr.entitlement_name}'. "
            f"Held by {avg_peer_share * 100:.1f}% of peers ({group_label}); "
            f"{len(lost_other)} other entitlement(s) lost across {len(lost_apps)} app(s); "
            f"also resolves {other_resolved} other violation(s)."
        )

        candidates.append(
            FixCandidate(
                target_entitlement=tr.entitlement_id,
                target_entitlement_name=tr.entitlement_name,
                removals=removals,
                peer_share=avg_peer_share,
                peer_group_label=group_label,
                unique_ents_lost=len(lost_other),
                lost_entitlement_ids=lost_other,
                lost_apps=lost_apps,
                other_violations_resolved=other_resolved,
                reason=reason,
            )
        )

    # Sort strictly by required priority:
    # (1) lowest peer share, (2) fewest unique other entitlements lost,
    # (3) fewest removals, (4) most other violations also resolved
    candidates.sort(
        key=lambda c: (
            c.peer_share,
            c.unique_ents_lost,
            len(c.removals),
            -c.other_violations_resolved,
            c.target_entitlement,
        )
    )
    return candidates


def verify_fix_removes_violation(
    engine: DetectionEngine,
    user_id: str,
    rule_id: str,
    fix: FixCandidate,
) -> bool:
    """Re-run bitmask rule detection for user_id with fix.removals excluded.

    Returns True iff the violation is completely eliminated.
    """
    removed_roles = {a.assignment_id for a in fix.removals if a.assignment_type == "role"}
    removed_ents = {a.assignment_id for a in fix.removals if a.assignment_type == "entitlement"}

    u_mask = 0
    for e_id in engine.user_entitlements.get(user_id, ()):
        if e_id in removed_ents:
            continue
        b = engine.ent_to_bit.get(e_id)
        if b:
            u_mask |= b
    for r_id in engine.user_roles.get(user_id, ()):
        if r_id in removed_roles:
            continue
        rm = engine.role_rel_mask.get(r_id)
        if rm:
            u_mask |= rm

    rule = engine.rules_by_id[rule_id]
    return (u_mask & rule.mask) != rule.mask


def detect_toxic_shared_roles(
    engine: DetectionEngine,
    role_names: Dict[str, str],
    min_users: int = 2,
) -> List[ToxicSharedRole]:
    """Identify roles that self-containedly grant ALL entitlements of an SoD rule to many users."""
    role_user_counts: Dict[str, int] = defaultdict(int)
    for _, r_list in engine.user_roles.items():
        for r_id in set(r_list):
            role_user_counts[r_id] += 1

    findings: List[ToxicSharedRole] = []
    for r_id, r_mask in engine.role_rel_mask.items():
        u_cnt = role_user_counts.get(r_id, 0)
        if u_cnt < min_users:
            continue
        for rule in engine.rules:
            if (r_mask & rule.mask) == rule.mask:
                findings.append(
                    ToxicSharedRole(
                        role_id=r_id,
                        role_name=role_names.get(r_id, r_id),
                        rule_id=rule.id,
                        rule_name=rule.name,
                        risk=rule.risk,
                        affected_users=u_cnt,
                    )
                )

    findings.sort(key=lambda f: (-f.affected_users, f.rule_id, f.role_id))
    return findings
