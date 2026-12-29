"""Streamlit review screen for Toxic Combination Hunter.

Reads precomputed tables from output/hunter.duckdb so initial load is fast.
Source CSVs are never modified; Revoke and Record Exception persist to DuckDB
with an append-only audit_log and immediately recompute that user.
"""

from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import List

import duckdb
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.actions import apply_exception_and_recompute, apply_revoke_and_recompute

DB_PATH = ROOT / "output" / "hunter.duckdb"
RULES_PATH = ROOT / "rules.yaml"


def _load_table(table_name: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if table_name not in tables:
            return pd.DataFrame()
        return con.execute(f"SELECT * FROM {table_name}").df()
    finally:
        con.close()


def _render_path_graph(user_label: str, paths_data: List[dict]) -> None:
    """Draw a compact NetworkX graph showing user -> roles -> conflicting entitlements."""
    G = nx.DiGraph()
    node_colors = {}

    G.add_node(user_label)
    node_colors[user_label] = "#2563eb"  # blue for user

    for p in paths_data:
        ent_lbl = f"{p['entitlement_name']}\n({p['app_id']})"
        chain = p.get("shortest_path_nodes", [])
        if not chain:
            continue
        prev = user_label
        for nid in chain[:-1]:
            if nid not in G:
                G.add_node(nid)
                node_colors[nid] = "#f59e0b" if p.get("hits_cycle") else "#64748b"
            G.add_edge(prev, nid)
            prev = nid
        if ent_lbl not in G:
            G.add_node(ent_lbl)
            node_colors[ent_lbl] = "#dc2626"  # red for conflicting entitlement
        G.add_edge(prev, ent_lbl)

    fig, ax = plt.subplots(figsize=(8.5, max(2.6, 0.9 * len(paths_data) + 1.2)))
    try:
        pos = nx.spring_layout(G, seed=42, k=1.4)
    except Exception:
        pos = nx.shell_layout(G)
    colors = [node_colors.get(n, "#64748b") for n in G.nodes()]
    nx.draw_networkx(
        G,
        pos=pos,
        ax=ax,
        with_labels=True,
        node_color=colors,
        node_size=1300,
        font_size=7.5,
        font_color="white",
        edge_color="#475569",
        arrows=True,
        arrowsize=14,
    )
    ax.axis("off")
    st.pyplot(fig)
    plt.close(fig)


def _table_exists(table_name: str) -> bool:
    if not DB_PATH.exists():
        return False
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        return table_name in tables
    finally:
        con.close()


@st.cache_resource(show_spinner="First-time setup: generating synthetic dataset & analyzing SoD violations (~20s)...")
def _ensure_database_ready() -> bool:
    """Build output/hunter.duckdb once on cold cloud starts (thread-safe via cache_resource)."""
    if _table_exists("violations_view"):
        return True
    from run import run_all
    from src.engine import DetectionEngine
    from src.stretch import detect_privilege_creep, mine_candidate_roles, save_stretch_to_duckdb

    data_dir = ROOT / "data"
    out_dir = ROOT / "output"
    skip_gen = (data_dir / "users.csv").exists()
    run_all(data_dir=data_dir, rules_path=RULES_PATH, out_dir=out_dir, seed=42, skip_generate=skip_gen)
    engine = DetectionEngine.from_data_dir(data_dir, RULES_PATH)
    mined_df = mine_candidate_roles(data_dir, engine, min_support=0.03)
    creep_df = detect_privilege_creep(data_dir, engine)
    save_stretch_to_duckdb(DB_PATH, mined_df, creep_df)
    return True


def main() -> None:
    st.set_page_config(page_title="Toxic Combination Hunter", layout="wide")
    st.title("Toxic Combination Hunter — SoD Review Screen")

    _ensure_database_ready()

    if not DB_PATH.exists():
        st.error(f"DuckDB database not found at `{DB_PATH}`. Run `python run.py all` first.")
        st.stop()

    violations_df = _load_table("violations_view")
    active_exc_df = _load_table("active_exceptions_view")
    toxic_roles_df = _load_table("toxic_roles_view")
    audit_df = _load_table("audit_log")

    # Summary KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    crit_cnt = int((violations_df["risk"] == "critical").sum()) if not violations_df.empty else 0
    high_cnt = int((violations_df["risk"] == "high").sum()) if not violations_df.empty else 0
    c1.metric("Actionable Violations", len(violations_df))
    c2.metric("Critical", crit_cnt)
    c3.metric("High", high_cnt)
    c4.metric("Active Exceptions", len(active_exc_df))
    c5.metric("Toxic Shared Roles", len(toxic_roles_df))

    tab_names = ["Violations", "Active Exceptions", "Toxic Shared Roles", "Audit Log"]
    has_mining = not _load_table("mined_roles_view").empty
    has_creep = not _load_table("privilege_creep_view").empty
    if has_mining:
        tab_names.append("Role Mining")
    if has_creep:
        tab_names.append("Privilege Creep")

    tabs = st.tabs(tab_names)

    # --- TAB 1: Active Violations ---
    with tabs[0]:
        if violations_df.empty:
            st.success("Zero actionable SoD violations remaining!")
        else:
            f1, f2, f3, f4 = st.columns(4)
            depts = ["All"] + sorted(violations_df["department"].dropna().unique().tolist())
            sel_dept = f1.selectbox("Department", depts)

            rules = ["All"] + sorted(violations_df["rule_id"].dropna().unique().tolist())
            sel_rule = f2.selectbox("Rule", rules)

            all_apps = sorted(
                {a for s in violations_df["applications"].dropna() for a in str(s).split("|") if a}
            )
            sel_app = f3.selectbox("Application", ["All"] + all_apps)

            exc_statuses = ["All"] + sorted(violations_df["exception_status"].dropna().unique().tolist())
            sel_exc = f4.selectbox("Exception Status", exc_statuses)

            filt = violations_df.copy()
            if sel_dept != "All":
                filt = filt[filt["department"] == sel_dept]
            if sel_rule != "All":
                filt = filt[filt["rule_id"] == sel_rule]
            if sel_app != "All":
                filt = filt[filt["applications"].fillna("").apply(lambda s: sel_app in s.split("|"))]
            if sel_exc != "All":
                filt = filt[filt["exception_status"] == sel_exc]

            filt = filt.sort_values(["risk_rank", "rule_id", "user_id"]).reset_index(drop=True)
            st.caption(f"Showing {len(filt)} of {len(violations_df)} actionable violations (sorted by risk)")

            display_cols = [
                "risk",
                "user_id",
                "user_name",
                "department",
                "rule_id",
                "rule_name",
                "applications",
                "exception_status",
                "recommended_fix",
            ]
            st.dataframe(filt[display_cols], use_container_width=True, height=260)

            if not filt.empty:
                st.divider()
                st.subheader("Violation Detail & Remediation")
                options = [
                    f"{i}: [{r.risk.upper()}] {r.user_name} ({r.user_id}) — {r.rule_id}: {r.rule_name}"
                    for i, r in enumerate(filt.itertuples(index=False))
                ]
                chosen = st.selectbox("Select a violation to inspect", options)
                sel_idx = int(chosen.split(":")[0])
                row = filt.iloc[sel_idx]

                col_l, col_r = st.columns([1.2, 1])
                with col_l:
                    st.markdown(f"**User:** {row['user_name']} (`{row['user_id']}`) — {row['title']} ({row['department']})")
                    st.markdown(f"**Rule:** `{row['rule_id']}` — {row['rule_name']} (`{row['risk']}`)")
                    st.markdown(f"**Violation Types:** `{row['violation_types']}`")
                    if row["exception_status"] == "expired":
                        st.warning(f"Expired exception (expired {row['exception_expiry']}; owner `{row['exception_owner']}`).")

                    st.markdown("**Plain-English Explanation:**")
                    st.info(row["explanation"])

                    paths_data = json.loads(row["paths_json"])
                    st.markdown("**Access Paths:**")
                    for pd_item in paths_data:
                        st.code(pd_item["shortest_chain"], language="text")

                    _render_path_graph(row["user_name"], paths_data)

                with col_r:
                    fixes_data = json.loads(row["fixes_json"])
                    best_fix = fixes_data[0]
                    st.markdown("### Recommended Fix (Least Disruptive)")
                    st.write(best_fix["reason"])
                    st.write(
                        f"- **Peer share:** {best_fix['peer_share']*100:.1f}% ({best_fix['peer_group_label']})\n"
                        f"- **Other entitlements lost:** {best_fix['unique_ents_lost']}\n"
                        f"- **Apps impacted:** {', '.join(best_fix['lost_apps']) if best_fix['lost_apps'] else 'None'}\n"
                        f"- **Other violations also resolved:** {best_fix['other_violations_resolved']}"
                    )

                    if st.button("Revoke Recommended Fix", type="primary", key=f"rev_{row['user_id']}_{row['rule_id']}"):
                        rem_v, rem_ae = apply_revoke_and_recompute(
                            db_path=DB_PATH,
                            rules_path=RULES_PATH,
                            user_id=row["user_id"],
                            rule_id=row["rule_id"],
                            removals=best_fix["removals"],
                        )
                        st.success(
                            f"Revoked in DuckDB & logged to audit_log. Recomputed {row['user_id']}: "
                            f"{rem_v} actionable violation(s), {rem_ae} active exception(s)."
                        )
                        st.rerun()

                    if len(fixes_data) > 1:
                        with st.expander("Alternative Fix Candidates"):
                            for alt_i, alt in enumerate(fixes_data[1:], start=2):
                                st.markdown(f"**Option {alt_i} — cut `{alt['target_entitlement_name']}`:** {alt['reason']}")

                    st.divider()
                    st.markdown("### Record Exception")
                    with st.form(key=f"exc_{row['user_id']}_{row['rule_id']}"):
                        owner = st.text_input("Approver / Owner (required)")
                        reason = st.text_area("Business Reason / Mitigating Control (required)")
                        expiry = st.date_input("Expiry Date (required)", value=date.today() + timedelta(days=90))
                        submitted = st.form_submit_button("Save Exception")
                        if submitted:
                            if not owner.strip() or not reason.strip():
                                st.error("Owner and reason are both required.")
                            else:
                                rem_v, rem_ae = apply_exception_and_recompute(
                                    db_path=DB_PATH,
                                    rules_path=RULES_PATH,
                                    user_id=row["user_id"],
                                    rule_id=row["rule_id"],
                                    owner=owner.strip(),
                                    reason=reason.strip(),
                                    expiry_date=expiry.isoformat(),
                                )
                                st.success(
                                    f"Exception recorded in DuckDB & recomputed {row['user_id']}: "
                                    f"{rem_v} actionable, {rem_ae} active exception(s)."
                                )
                                st.rerun()

    # --- TAB 2: Active Exceptions ---
    with tabs[1]:
        st.subheader("Active (Suppressed) Exceptions")
        if active_exc_df.empty:
            st.info("No active exceptions.")
        else:
            st.dataframe(
                active_exc_df[
                    [
                        "risk",
                        "user_id",
                        "user_name",
                        "department",
                        "rule_id",
                        "rule_name",
                        "exception_owner",
                        "exception_expiry",
                        "exception_reason",
                    ]
                ],
                use_container_width=True,
            )

    # --- TAB 3: Toxic Shared Roles ---
    with tabs[2]:
        st.subheader("Toxic Shared Role Design Problems")
        st.caption("Never edit a shared role to fix one user — redesign these roles at the IAM layer.")
        if toxic_roles_df.empty:
            st.info("No shared roles grant a full toxic combination.")
        else:
            st.dataframe(toxic_roles_df, use_container_width=True)

    # --- TAB 4: Audit Log ---
    with tabs[3]:
        st.subheader("Append-Only Audit Log (DuckDB)")
        if audit_df.empty:
            st.info("No remediation or exception actions recorded yet.")
        else:
            st.dataframe(audit_df.sort_values("log_id", ascending=False), use_container_width=True)

    # --- Optional Stretch Tabs ---
    t_idx = 4
    if has_mining:
        with tabs[t_idx]:
            st.subheader("Role Mining Candidates (Frequent Itemsets)")
            st.dataframe(_load_table("mined_roles_view"), use_container_width=True)
        t_idx += 1
    if has_creep:
        with tabs[t_idx]:
            st.subheader("Privilege Creep Findings (Post-Move Retained Access)")
            st.dataframe(_load_table("privilege_creep_view"), use_container_width=True)


if __name__ == "__main__":
    main()
