"""DuckDB-backed Revoke & Record Exception actions with immediate single-user recompute.

Source CSVs are NEVER modified. All state changes are persisted in DuckDB with
an append-only audit_log table.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import pandas as pd

from src.engine import DetectionEngine
from src.exceptions import load_exceptions, record_exception_in_duckdb
from src.fixer import PeerStatsIndex, recommend_fixes_for_violation
from src.generator import REFERENCE_DATE
from src.paths import classify_violation_types, trace_entitlement_for_user
from src.rules import RISK_ORDER, load_rules


def _build_single_user_engine(
    con: duckdb.DuckDBPyConnection,
    rules_path: Path,
    user_id: str,
) -> Tuple[DetectionEngine, Dict[str, str], Dict[str, str], Dict[str, str], Dict[Tuple[str, str], Tuple[str, str]], Dict[Tuple[str, str], Tuple[str, str]]]:
    """Load role graph & single user's current DuckDB assignments for instant recompute."""
    ents_df = con.execute("SELECT entitlement_id, entitlement_name, app_id FROM entitlements").df()
    ent_to_app = dict(zip(ents_df["entitlement_id"], ents_df["app_id"]))
    ent_names = dict(zip(ents_df["entitlement_id"], ents_df["entitlement_name"]))

    roles_df = con.execute("SELECT role_id, role_name FROM roles").df()
    role_names = dict(zip(roles_df["role_id"], roles_df["role_name"]))

    rc_df = con.execute("SELECT parent_role_id, child_role_id FROM role_children").df()
    role_children: Dict[str, List[str]] = defaultdict(list)
    for p, c in zip(rc_df["parent_role_id"], rc_df["child_role_id"]):
        role_children[p].append(c)

    re_df = con.execute("SELECT role_id, entitlement_id FROM role_entitlements").df()
    role_ents: Dict[str, set[str]] = defaultdict(set)
    for r_id, e_id in zip(re_df["role_id"], re_df["entitlement_id"]):
        role_ents[r_id].add(e_id)

    ur_df = con.execute(
        "SELECT user_id, role_id, grant_method, granted_date FROM user_roles WHERE user_id = ?",
        [user_id],
    ).df()
    ue_df = con.execute(
        "SELECT user_id, entitlement_id, grant_method, granted_date FROM user_entitlements WHERE user_id = ?",
        [user_id],
    ).df()

    user_roles = {user_id: list(ur_df["role_id"])} if not ur_df.empty else {}
    user_ents = {user_id: set(ue_df["entitlement_id"])} if not ue_df.empty else {}
    ur_meta = {
        (str(r.user_id), str(r.role_id)): (str(r.grant_method), str(r.granted_date))
        for r in ur_df.itertuples(index=False)
    }
    ue_meta = {
        (str(r.user_id), str(r.entitlement_id)): (str(r.grant_method), str(r.granted_date))
        for r in ue_df.itertuples(index=False)
    }

    rules = load_rules(rules_path, known_entitlements=ent_to_app.keys(), entitlement_to_app=ent_to_app)
    engine = DetectionEngine(
        rules=rules,
        role_children=role_children,
        role_entitlements=role_ents,
        user_roles=user_roles,
        user_entitlements=user_ents,
        entitlement_to_app=ent_to_app,
    )
    return engine, ent_names, role_names, ent_to_app, ur_meta, ue_meta


def recompute_user_in_duckdb(
    db_path: Path,
    rules_path: Path,
    user_id: str,
    reference_date: str = REFERENCE_DATE.isoformat(),
) -> Tuple[int, int]:
    """Recompute ONLY one user's violations & active exceptions inside DuckDB.

    Returns (remaining_actionable_violations, remaining_active_exceptions).
    """
    con = duckdb.connect(str(db_path))
    try:
        user_row = con.execute(
            "SELECT user_id, full_name, department, title FROM users WHERE user_id = ?",
            [user_id],
        ).fetchone()
        if not user_row:
            raise ValueError(f"Unknown user_id: {user_id}")
        _, u_name, dept, title = user_row

        engine, ent_names, role_names, _, ur_meta, ue_meta = _build_single_user_engine(
            con, rules_path, user_id
        )
        raw_hits = engine.detect_user(user_id)

        ex_df = con.execute("SELECT * FROM exceptions WHERE user_id = ?", [user_id]).df()
        exc_map = load_exceptions(ex_df, reference_date=reference_date)

        # Remove old rows for this user from precomputed views
        con.execute("DELETE FROM violations_view WHERE user_id = ?", [user_id])
        con.execute("DELETE FROM active_exceptions_view WHERE user_id = ?", [user_id])

        if not raw_hits:
            return 0, 0

        # Tiny peer index scoped to same title/dept for fast recompute
        peer_df = con.execute(
            "SELECT user_id, title, department FROM users WHERE title = ? OR department = ?",
            [title, dept],
        ).df()
        peer_index = PeerStatsIndex(peer_df, engine)

        v_rows: List[dict] = []
        ae_rows: List[dict] = []

        for h in raw_hits:
            exc_rec = exc_map.get((user_id, h.rule_id))
            exc_status = exc_rec.status if exc_rec else "none"
            traces = [
                trace_entitlement_for_user(
                    engine, user_id, u_name, e, ent_names, role_names, ur_meta, ue_meta
                )
                for e in h.conflicting_entitlements
            ]
            v_types = classify_violation_types(
                traces, h.is_cross_app, h.is_three_way, exception_status=exc_status
            )
            apps = sorted({tr.app_id for tr in traces if tr.app_id})
            fixes = recommend_fixes_for_violation(
                engine, user_id, h.rule_id, traces, raw_hits, peer_index, ent_names, role_names
            )
            best = fixes[0]
            row_dict = {
                "user_id": user_id,
                "user_name": u_name,
                "department": dept,
                "title": title,
                "rule_id": h.rule_id,
                "rule_name": h.rule_name,
                "risk": h.risk,
                "risk_rank": RISK_ORDER.get(h.risk, 9),
                "conflicting_entitlements": "|".join(h.conflicting_entitlements),
                "applications": "|".join(apps),
                "violation_types": "|".join(v_types),
                "access_path": " || ".join(tr.shortest_chain for tr in traces),
                "explanation": " ".join(tr.plain_english for tr in traces),
                "exception_status": exc_status,
                "exception_owner": exc_rec.owner if exc_rec else "",
                "exception_reason": exc_rec.reason if exc_rec else "",
                "exception_expiry": exc_rec.expiry_date if exc_rec else "",
                "recommended_fix": "; ".join(f"{a.assignment_type}:{a.assignment_id}" for a in best.removals),
                "fix_peer_share": best.peer_share,
                "fix_ents_lost": best.unique_ents_lost,
                "fix_apps_lost": "|".join(best.lost_apps),
                "fix_other_resolved": best.other_violations_resolved,
                "fix_reason": best.reason,
                "paths_json": json.dumps(
                    [
                        {
                            "entitlement_id": tr.entitlement_id,
                            "entitlement_name": tr.entitlement_name,
                            "app_id": tr.app_id,
                            "shortest_chain": tr.shortest_chain,
                            "shortest_path_nodes": tr.shortest_path_nodes,
                            "plain_english": tr.plain_english,
                            "hits_cycle": tr.hits_cycle,
                            "all_sources": [
                                {
                                    "assignment_type": s.assignment_type,
                                    "assignment_id": s.assignment_id,
                                    "grant_method": s.grant_method,
                                    "granted_date": s.granted_date,
                                    "path_nodes": list(s.path_nodes),
                                    "hits_cycle": s.hits_cycle,
                                }
                                for s in tr.all_sources
                            ],
                        }
                        for tr in traces
                    ]
                ),
                "fixes_json": json.dumps(
                    [
                        {
                            "target_entitlement": fc.target_entitlement,
                            "target_entitlement_name": fc.target_entitlement_name,
                            "removals": [
                                {
                                    "assignment_type": a.assignment_type,
                                    "assignment_id": a.assignment_id,
                                    "display_name": a.display_name,
                                }
                                for a in fc.removals
                            ],
                            "peer_share": fc.peer_share,
                            "peer_group_label": fc.peer_group_label,
                            "unique_ents_lost": fc.unique_ents_lost,
                            "lost_apps": fc.lost_apps,
                            "other_violations_resolved": fc.other_violations_resolved,
                            "reason": fc.reason,
                        }
                        for fc in fixes
                    ]
                ),
            }
            if exc_status == "active":
                ae_rows.append(row_dict)
            else:
                v_rows.append(row_dict)

        if v_rows:
            v_df = pd.DataFrame(v_rows)
            con.register("_u_v", v_df)
            con.execute("INSERT INTO violations_view SELECT * FROM _u_v")
            con.unregister("_u_v")
        if ae_rows:
            ae_df = pd.DataFrame(ae_rows)
            con.register("_u_ae", ae_df)
            con.execute("INSERT INTO active_exceptions_view SELECT * FROM _u_ae")
            con.unregister("_u_ae")

        return len(v_rows), len(ae_rows)
    finally:
        con.close()


def apply_revoke_and_recompute(
    db_path: Path,
    rules_path: Path,
    user_id: str,
    rule_id: str,
    removals: List[Dict[str, str]],
    actor: str = "reviewer",
    reason: str = "SoD remediation via review screen",
) -> Tuple[int, int]:
    """Revoke assignments in DuckDB only, log to audit_log, and recompute that user."""
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con = duckdb.connect(str(db_path))
    try:
        for rem in removals:
            a_type = rem["assignment_type"]
            a_id = rem["assignment_id"]
            if a_type == "role":
                con.execute(
                    "DELETE FROM user_roles WHERE user_id = ? AND role_id = ?",
                    [user_id, a_id],
                )
            elif a_type == "entitlement":
                con.execute(
                    "DELETE FROM user_entitlements WHERE user_id = ? AND entitlement_id = ?",
                    [user_id, a_id],
                )
            con.execute(
                """
                INSERT INTO revoked_assignments (user_id, assignment_type, assignment_id, revoked_at, reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                [user_id, a_type, a_id, now_iso, reason],
            )
            log_id = con.execute("SELECT COALESCE(MAX(log_id), 0) + 1 FROM audit_log").fetchone()[0]
            con.execute(
                """
                INSERT INTO audit_log (log_id, timestamp, action, user_id, rule_id, actor, details)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    int(log_id),
                    now_iso,
                    "revoke",
                    user_id,
                    rule_id,
                    actor,
                    f"Revoked {a_type}:{a_id} ({reason})",
                ],
            )
    finally:
        con.close()

    return recompute_user_in_duckdb(db_path, rules_path, user_id)


def apply_exception_and_recompute(
    db_path: Path,
    rules_path: Path,
    user_id: str,
    rule_id: str,
    owner: str,
    reason: str,
    expiry_date: str,
    actor: str = "reviewer",
) -> Tuple[int, int]:
    """Record an exception in DuckDB, log to audit_log, and recompute that user."""
    record_exception_in_duckdb(
        db_path=db_path,
        user_id=user_id,
        rule_id=rule_id,
        owner=owner,
        reason=reason,
        expiry_date=expiry_date,
        actor=actor,
    )
    return recompute_user_in_duckdb(db_path, rules_path, user_id)
