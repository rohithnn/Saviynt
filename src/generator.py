"""Seeded synthetic dataset generator for Toxic Combination Hunter.

Produces realistic enterprise IAM data at scale while keeping rule-relevant
entitlements strictly out of random background access. Ground truth is verified
independently by src/verifier.py (plain DFS, no shared engine code).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from src.schema import MINIMUM_COUNTS
from src.verifier import verify_ground_truth

DEFAULT_SEED = 42
REFERENCE_DATE = date(2026, 12, 29)

DEPARTMENTS: List[Tuple[str, List[str]]] = [
    ("Finance", ["AP Clerk", "AR Analyst", "GL Accountant", "Finance Analyst", "Finance Manager"]),
    ("Treasury", ["Treasury Analyst", "Cash Manager", "Treasury Specialist", "Treasury Director"]),
    ("Procurement", ["Buyer", "Senior Buyer", "Category Manager", "Procurement Analyst", "Procurement Lead"]),
    ("Payroll", ["Payroll Specialist", "Payroll Analyst", "Compensation Analyst", "Payroll Manager"]),
    ("HR", ["HR Coordinator", "Recruiter", "HRBP", "HR Operations Specialist", "HR Manager"]),
    ("Engineering", ["Software Engineer", "Senior Engineer", "Staff Engineer", "Tech Lead", "EM"]),
    ("DevOps", ["SRE", "Cloud Engineer", "Platform Engineer", "Release Engineer", "DevOps Lead"]),
    ("IAM_Security", ["IAM Analyst", "Security Engineer", "SOC Analyst", "PAM Admin", "Security Lead"]),
    ("IT_Ops", ["SysAdmin", "Network Engineer", "DBA", "Service Desk Analyst", "IT Manager"]),
    ("Sales", ["SDR", "Account Executive", "Deal Desk Analyst", "Sales Ops", "Sales Manager"]),
    ("Legal", ["Paralegal", "Contracts Specialist", "Corporate Counsel", "Compliance Officer", "Legal Lead"]),
    ("Warehouse", ["Inventory Clerk", "Warehouse Specialist", "Receiving Clerk", "Logistics Lead"]),
    ("Customer_Support", ["Support Rep", "Billing Support", "Escalations Lead", "Support Manager"]),
    ("Audit", ["Internal Auditor", "IT Auditor", "SOX Analyst", "Audit Manager"]),
    ("Product", ["Product Manager", "Business Analyst", "Data Analyst", "Product Lead"]),
    ("Risk", ["Risk Analyst", "Fraud Specialist", "Credit Analyst", "Risk Manager"]),
]

APPLICATIONS: List[Tuple[str, str, str, str]] = [
    ("APP_ERP_FIN", "Enterprise Finance ERP", "critical", "Finance"),
    ("APP_PROC", "Coupa Procurement", "high", "Procurement"),
    ("APP_TREAS", "Global Treasury Workstation", "critical", "Treasury"),
    ("APP_HRIS", "Workday HRIS", "critical", "HR"),
    ("APP_PAYROLL", "ADP Payroll Cloud", "critical", "Payroll"),
    ("APP_SCM", "GitHub Enterprise", "high", "Engineering"),
    ("APP_CICD", "Jenkins / ArgoCD Pipeline", "critical", "DevOps"),
    ("APP_IAM", "Okta / SailPoint IAM", "critical", "IAM_Security"),
    ("APP_IGA", "Access Governance Portal", "high", "IAM_Security"),
    ("APP_CRM", "Salesforce CRM", "high", "Sales"),
    ("APP_WMS", "SAP Warehouse Mgmt", "high", "Warehouse"),
    ("APP_EXP", "Concur Expenses", "medium", "Finance"),
    ("APP_OMS", "Order Management System", "high", "Customer_Support"),
    ("APP_SIEM", "Splunk SIEM", "critical", "IAM_Security"),
    ("APP_PAM", "CyberArk PAM", "critical", "IAM_Security"),
    ("APP_NET", "Palo Alto Firewall Manager", "critical", "IT_Ops"),
    ("APP_ITSM", "ServiceNow ITSM", "high", "IT_Ops"),
    ("APP_DB", "Oracle Production DB", "critical", "IT_Ops"),
    ("APP_BACKUP", "Veeam Backup Vault", "critical", "IT_Ops"),
    ("APP_CLM", "DocuSign CLM", "high", "Legal"),
    ("APP_SEC", "Snyk / Checkmarx Scanner", "high", "IAM_Security"),
    ("APP_WFM", "Kronos Timekeeping", "medium", "Payroll"),
    ("APP_VAULT", "HashiCorp Vault", "critical", "IAM_Security"),
    ("APP_CLOUD", "AWS Organization Console", "critical", "DevOps"),
]

# Explicit mapping from rule entitlement ID -> (app_id, friendly_name, risk_level)
RULE_ENTITLEMENT_META: Dict[str, Tuple[str, str, str]] = {
    "ENT_FIN_VENDOR_CREATE": ("APP_ERP_FIN", "Vendor Create", "critical"),
    "ENT_FIN_PAYMENT_APPROVE": ("APP_ERP_FIN", "Payment Approve", "critical"),
    "ENT_PROC_PO_CREATE": ("APP_PROC", "Purchase Order Create", "high"),
    "ENT_PROC_PO_APPROVE": ("APP_PROC", "Purchase Order Approve", "critical"),
    "ENT_TREAS_WIRE_INIT": ("APP_TREAS", "Wire Transfer Initiate", "critical"),
    "ENT_TREAS_WIRE_RELEASE": ("APP_TREAS", "Wire Transfer Release", "critical"),
    "ENT_HR_SALARY_BANK_EDIT": ("APP_HRIS", "Salary and Bank Edit", "critical"),
    "ENT_PAY_PAYROLL_APPROVE": ("APP_PAYROLL", "Payroll Approve", "critical"),
    "ENT_SCM_CODE_MERGE": ("APP_SCM", "Protected Branch Merge", "high"),
    "ENT_CICD_PROD_DEPLOY": ("APP_CICD", "Production Deploy", "critical"),
    "ENT_IAM_USER_CREATE": ("APP_IAM", "User Create", "high"),
    "ENT_IAM_ADMIN_ROLE_ASSIGN": ("APP_IAM", "Admin Role Assign", "critical"),
    "ENT_FIN_INVOICE_ENTER": ("APP_ERP_FIN", "Invoice Enter", "medium"),
    "ENT_TREAS_PAYMENT_RELEASE": ("APP_TREAS", "Treasury Payment Release", "critical"),
    "ENT_CRM_CUSTOMER_CREATE": ("APP_CRM", "Customer Create", "medium"),
    "ENT_FIN_CREDIT_LIMIT_APPROVE": ("APP_ERP_FIN", "Credit Limit Approve", "high"),
    "ENT_FIN_JOURNAL_POST": ("APP_ERP_FIN", "Journal Entry Post", "high"),
    "ENT_FIN_PERIOD_CLOSE": ("APP_ERP_FIN", "Accounting Period Close", "critical"),
    "ENT_FIN_ASSET_WRITEOFF": ("APP_ERP_FIN", "Asset Write-Off", "high"),
    "ENT_WMS_INVENTORY_ADJUST": ("APP_WMS", "Inventory Adjust", "high"),
    "ENT_EXP_REPORT_SUBMIT": ("APP_EXP", "Expense Report Submit", "low"),
    "ENT_EXP_REPORT_APPROVE": ("APP_EXP", "Expense Report Approve", "medium"),
    "ENT_OMS_REFUND_ISSUE": ("APP_OMS", "Refund Issue", "high"),
    "ENT_OMS_ORDER_CANCEL": ("APP_OMS", "Order Cancel", "medium"),
    "ENT_SIEM_LOG_DELETE": ("APP_SIEM", "Audit Log Delete", "critical"),
    "ENT_PAM_PRIV_EXEC": ("APP_PAM", "Privileged Execute", "critical"),
    "ENT_NET_FW_RULE_EDIT": ("APP_NET", "Firewall Rule Edit", "critical"),
    "ENT_ITSM_CHANGE_APPROVE": ("APP_ITSM", "Change Request Approve", "high"),
    "ENT_DB_SCHEMA_ALTER": ("APP_DB", "DB Schema Alter", "critical"),
    "ENT_BACKUP_DELETE": ("APP_BACKUP", "Backup Delete", "critical"),
    "ENT_IGA_REQ_APPROVE": ("APP_IGA", "Access Request Approve", "high"),
    "ENT_IAM_ENTITLEMENT_PROVISION": ("APP_IAM", "Entitlement Provision", "high"),
    "ENT_CLM_CONTRACT_DRAFT": ("APP_CLM", "Contract Draft", "medium"),
    "ENT_CLM_CONTRACT_SIGN": ("APP_CLM", "Contract Sign", "critical"),
    "ENT_SEC_SCAN_SUPPRESS": ("APP_SEC", "Security Scan Suppress", "high"),
    "ENT_CICD_RELEASE_APPROVE": ("APP_CICD", "Release Approve", "high"),
    "ENT_CRM_PRICE_OVERRIDE": ("APP_CRM", "Pricing Override", "high"),
    "ENT_CRM_DISCOUNT_APPROVE": ("APP_CRM", "Discount Approve", "medium"),
    "ENT_FIN_VENDOR_BANK_EDIT": ("APP_ERP_FIN", "Vendor Bank Edit", "critical"),
    "ENT_WFM_TIMECARD_EDIT": ("APP_WFM", "Timecard Edit", "medium"),
    "ENT_PAY_PAYROLL_RUN": ("APP_PAYROLL", "Payroll Run Execute", "high"),
    "ENT_VAULT_SECRET_READ": ("APP_VAULT", "Production Secret Read", "critical"),
    "ENT_VAULT_KEY_ROTATE": ("APP_VAULT", "Key Rotate", "critical"),
    "ENT_PROC_REQ_CREATE": ("APP_PROC", "Requisition Create", "medium"),
    "ENT_WMS_GOODS_RECEIPT": ("APP_WMS", "Goods Receipt Post", "high"),
    "ENT_FIN_AP_PAY": ("APP_ERP_FIN", "AP Payment Execute", "critical"),
    "ENT_SCM_COMMIT_WRITE": ("APP_SCM", "Repository Commit Write", "medium"),
    "ENT_SCM_PR_APPROVE": ("APP_SCM", "Pull Request Approve", "high"),
    "ENT_CICD_PROD_PUSH": ("APP_CICD", "Production Artifact Push", "critical"),
    "ENT_HR_HIRE_CREATE": ("APP_HRIS", "Employee Hire Create", "high"),
    "ENT_HR_COMP_SET": ("APP_HRIS", "Compensation Set", "critical"),
    "ENT_PAY_BANK_DISBURSE": ("APP_PAYROLL", "Bank Disburse Execute", "critical"),
    "ENT_CLOUD_VM_CREATE": ("APP_CLOUD", "Cloud VM Create", "medium"),
    "ENT_FIN_BUDGET_EDIT": ("APP_ERP_FIN", "Budget Edit", "high"),
    "ENT_FIN_VARIANCE_APPROVE": ("APP_ERP_FIN", "Variance Approve", "high"),
}

FIRST_NAMES = [
    "Priya", "Aarav", "Rohan", "Ananya", "Vikram", "Neha", "Karthik", "Sneha",
    "Arjun", "Divya", "Rahul", "Meera", "Siddharth", "Pooja", "Aditya", "Kavya",
    "Maya", "Daniel", "Sofia", "Liam", "Noah", "Emma", "Lucas", "Olivia",
    "Ethan", "Chloe", "Mason", "Aria", "Nikhil", "Isha", "Varun", "Tanvi",
]
LAST_NAMES = [
    "Sharma", "Patel", "Nair", "Iyer", "Reddy", "Gupta", "Mehta", "Rao",
    "Verma", "Joshi", "Kulkarni", "Desai", "Menon", "Bhat", "Shetty", "Kamath",
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Chen", "Kim", "Singh", "Kapoor", "Malhotra", "Bose", "Das", "Choudhary",
]


def _rand_date(rng: np.random.Generator, start: date, end: date) -> str:
    days = (end - start).days
    return (start + timedelta(days=int(rng.integers(0, max(1, days))))).isoformat()


def _rand_dates_vec(rng: np.random.Generator, n: int, start: date, end: date) -> np.ndarray:
    days = (end - start).days
    offsets = rng.integers(0, max(1, days), size=n)
    base_ord = start.toordinal()
    return np.array([date.fromordinal(base_ord + int(o)).isoformat() for o in offsets], dtype=object)


def generate_dataset(
    output_dir: Path,
    rules_path: Path,
    seed: int = DEFAULT_SEED,
    n_users: int = 10_000,
    n_entitlements: int = 100_000,
    n_roles: int = 2_200,
    n_planted_target: int = 620,
    run_verifier: bool = True,
) -> Dict[str, int | float]:
    """Generate all enterprise CSV tables and verify ground truth."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    with open(rules_path, "r", encoding="utf-8") as f:
        rules_data = yaml.safe_load(f)
    rules: List[dict] = list(rules_data["rules"])

    # 1. Users & Manager Hierarchy (depth >= 4 -> 5 tiers: CEO, VP, Director, Manager, IC)
    dept_names = [d[0] for d in DEPARTMENTS]
    dept_titles = {d[0]: d[1] for d in DEPARTMENTS}
    n_depts = len(dept_names)

    user_ids = [f"USR_{i:06d}" for i in range(n_users)]
    firsts = rng.choice(FIRST_NAMES, size=n_users)
    lasts = rng.choice(LAST_NAMES, size=n_users)
    full_names = [f"{f} {l}" for f, l in zip(firsts, lasts)]
    usernames = [f"{f.lower()}.{l.lower()}{i}" for i, (f, l) in enumerate(zip(firsts, lasts))]
    emails = [f"{u}@acme-corp.example" for u in usernames]

    # Assign departments (slightly uneven sizes like real companies)
    dept_weights = rng.uniform(0.7, 1.4, size=n_depts)
    dept_weights /= dept_weights.sum()
    user_depts = rng.choice(dept_names, size=n_users, p=dept_weights)

    # Build 5-level manager tree per department
    # Tier 0: CEO (USR_000000)
    # Tier 1: 16 VPs (one per dept)
    # Tier 2: 3 Directors per dept
    # Tier 3: 8 Managers per dept
    # Tier 4: remaining ICs
    manager_ids = [""] * n_users
    user_titles = [""] * n_users
    user_status = ["active"] * n_users
    hire_start = REFERENCE_DATE - timedelta(days=365 * 6)
    hire_end = REFERENCE_DATE - timedelta(days=30)
    hire_dates = _rand_dates_vec(rng, n_users, hire_start, hire_end)
    term_dates = [""] * n_users

    # Pick CEO
    manager_ids[0] = ""
    user_titles[0] = "CEO"
    dept_to_indices: Dict[str, List[int]] = defaultdict(list)
    for idx in range(1, n_users):
        dept_to_indices[user_depts[idx]].append(idx)

    for d_name in dept_names:
        idxs = dept_to_indices[d_name]
        if not idxs:
            continue
        titles_pool = dept_titles[d_name]
        vp = idxs[0]
        manager_ids[vp] = user_ids[0]
        user_titles[vp] = f"{d_name} VP"

        dirs = idxs[1:4]
        for di in dirs:
            manager_ids[di] = user_ids[vp]
            user_titles[di] = f"{d_name} Director"

        mgrs = idxs[4:12]
        for mi_pos, mi in enumerate(mgrs):
            parent = dirs[mi_pos % len(dirs)] if dirs else vp
            manager_ids[mi] = user_ids[parent]
            user_titles[mi] = titles_pool[-1]

        ics = idxs[12:]
        ic_titles = titles_pool[:-1] if len(titles_pool) > 1 else titles_pool
        ic_title_picks = rng.choice(ic_titles, size=len(ics))
        for ic_pos, ic in enumerate(ics):
            parent = mgrs[ic_pos % len(mgrs)] if mgrs else vp
            manager_ids[ic] = user_ids[parent]
            user_titles[ic] = str(ic_title_picks[ic_pos])

    # Mark ~3% of non-exec users as terminated
    term_candidates = np.arange(200, n_users)
    n_term = max(1, int(n_users * 0.03))
    term_idxs = rng.choice(term_candidates, size=n_term, replace=False)
    for ti in term_idxs:
        user_status[ti] = "terminated"
        h_dt = date.fromisoformat(str(hire_dates[ti]))
        t_start = max(h_dt + timedelta(days=30), REFERENCE_DATE - timedelta(days=365 * 3))
        if t_start < REFERENCE_DATE:
            term_dates[ti] = _rand_date(rng, t_start, REFERENCE_DATE)
        else:
            term_dates[ti] = REFERENCE_DATE.isoformat()

    users_df = pd.DataFrame(
        {
            "user_id": user_ids,
            "username": usernames,
            "full_name": full_names,
            "email": emails,
            "department": user_depts,
            "title": user_titles,
            "manager_id": manager_ids,
            "status": user_status,
            "hire_date": hire_dates,
            "termination_date": term_dates,
        }
    )
    users_df.to_csv(output_dir / "users.csv", index=False)

    # 2. Applications (24 apps >= 20)
    app_rows = []
    for i, (app_id, app_name, sensitivity, dept_owner) in enumerate(APPLICATIONS):
        owners = dept_to_indices.get(dept_owner, [0])
        owner_uid = user_ids[owners[0]]
        app_rows.append(
            {
                "app_id": app_id,
                "app_name": app_name,
                "owner_id": owner_uid,
                "sensitivity": sensitivity,
                "category": dept_owner,
            }
        )
    apps_df = pd.DataFrame(app_rows)
    apps_df.to_csv(output_dir / "applications.csv", index=False)
    app_ids = [a[0] for a in APPLICATIONS]

    # 3. Entitlements (100,000 total; rule-relevant ones explicitly isolated)
    rule_ent_ids: List[str] = []
    ent_rows: List[dict] = []
    for r in rules:
        for eid in r["entitlements"]:
            if eid not in rule_ent_ids:
                rule_ent_ids.append(eid)
    rule_ent_set: Set[str] = set(rule_ent_ids)

    for eid in rule_ent_ids:
        app_id, ename, risk = RULE_ENTITLEMENT_META.get(
            eid, (app_ids[0], eid, "high")
        )
        ent_rows.append(
            {
                "entitlement_id": eid,
                "app_id": app_id,
                "entitlement_name": ename,
                "description": f"SoD-sensitive permission: {ename}",
                "risk_level": risk,
                "is_privileged": risk in {"critical", "high"},
            }
        )

    n_bg_ents = n_entitlements - len(rule_ent_ids)
    bg_ent_ids = [f"ENT_BG_{i:06d}" for i in range(n_bg_ents)]
    bg_app_picks = rng.choice(app_ids, size=n_bg_ents)
    bg_risks = rng.choice(
        ["low", "medium", "high", "critical"],
        size=n_bg_ents,
        p=[0.55, 0.30, 0.12, 0.03],
    )
    bg_ent_df = pd.DataFrame(
        {
            "entitlement_id": bg_ent_ids,
            "app_id": bg_app_picks,
            "entitlement_name": [f"Resource Access {i}" for i in range(n_bg_ents)],
            "description": "Standard business application entitlement",
            "risk_level": bg_risks,
            "is_privileged": bg_risks == "critical",
        }
    )
    ents_df = pd.concat([pd.DataFrame(ent_rows), bg_ent_df], ignore_index=True)
    ents_df.to_csv(output_dir / "entitlements.csv", index=False)

    # 4. Roles (2,200 roles >= 2,000), nested >= 5 deep, with cycles
    role_rows: List[dict] = []
    role_children_rows: List[Tuple[str, str]] = []
    role_ent_rows: List[Tuple[str, str]] = []

    # Create background roles spread across departments (2,000 bg roles)
    n_bg_roles = n_roles - 200  # Reserve 200 roles for dedicated nested/cycle/SoD structures
    bg_role_ids = [f"ROLE_BG_{i:04d}" for i in range(n_bg_roles)]
    dept_bg_roles: Dict[str, List[str]] = defaultdict(list)

    for i, rid in enumerate(bg_role_ids):
        d_name = dept_names[i % n_depts]
        t_pool = dept_titles[d_name]
        t_aff = t_pool[i % len(t_pool)]
        dept_bg_roles[d_name].append(rid)
        role_rows.append(
            {
                "role_id": rid,
                "role_name": f"{d_name} {t_aff} Role {i}",
                "department": d_name,
                "title_affinity": t_aff,
                "role_type": "business",
                "description": f"Standard job role for {t_aff} in {d_name}",
            }
        )

    # Build department nesting trees (depth 5–6) using background roles
    for d_name, r_list in dept_bg_roles.items():
        # Chain first 6 roles to guarantee depth 5+ inside every department
        for k in range(min(6, len(r_list) - 1)):
            role_children_rows.append((r_list[k], r_list[k + 1]))
        # Wire remaining roles into a realistic DAG hierarchy
        for k in range(6, len(r_list)):
            parent_idx = int(rng.integers(0, k))
            role_children_rows.append((r_list[parent_idx], r_list[k]))
            if rng.random() < 0.25 and parent_idx + 1 < k:
                role_children_rows.append((r_list[parent_idx + 1], r_list[k]))

    # Assign background entitlements (strictly NO rule-relevant entitlements!) to background roles
    # Zipf-like popularity distribution over background entitlements
    zipf_ranks = np.arange(1, n_bg_ents + 1, dtype=np.float64)
    zipf_probs = 1.0 / np.power(zipf_ranks, 0.85)
    zipf_probs /= zipf_probs.sum()

    # Sample background entitlement bundles per role (~6–10 entitlements per bg role)
    for rid in bg_role_ids:
        k = int(rng.integers(5, 11))
        picked = rng.choice(n_bg_ents, size=k, replace=False, p=zipf_probs)
        for p_idx in picked:
            role_ent_rows.append((rid, bg_ent_ids[p_idx]))

    # Build 6 explicit background cycles among background roles
    for c_idx in range(6):
        base = c_idx * 4
        if base + 2 < len(bg_role_ids):
            a, b, c = bg_role_ids[base], bg_role_ids[base + 1], bg_role_ids[base + 2]
            role_children_rows.append((a, b))
            role_children_rows.append((b, c))
            role_children_rows.append((c, a))

    # Create 200 dedicated SoD / structural test roles (kept separate from bg roles)
    sod_roles_created: List[str] = []

    def _add_role(rid: str, rname: str, dept: str, rtype: str = "sod_bundle") -> str:
        role_rows.append(
            {
                "role_id": rid,
                "role_name": rname,
                "department": dept,
                "title_affinity": "Specialist",
                "role_type": rtype,
                "description": rname,
            }
        )
        sod_roles_created.append(rid)
        return rid

    # Per-entitlement single leaf role + 5-level nested chain + cycle chain
    ent_leaf_role: Dict[str, str] = {}
    ent_nested_top_role: Dict[str, str] = {}
    ent_cycle_entry_role: Dict[str, str] = {}

    for i, eid in enumerate(rule_ent_ids):
        dept = dept_names[i % n_depts]
        leaf = _add_role(f"ROLE_LEAF_{i:03d}", f"Leaf Grant {eid}", dept, "it_role")
        role_ent_rows.append((leaf, eid))
        ent_leaf_role[eid] = leaf

    # Nested 5-level chains for first 20 rule entitlements (so depth 3..6 is richly tested)
    for i, eid in enumerate(rule_ent_ids[:20]):
        dept = dept_names[i % n_depts]
        prev = ent_leaf_role[eid]
        for lvl in range(1, 5):
            r_lvl = _add_role(
                f"ROLE_NEST_{i:02d}_L{lvl}",
                f"Nested L{lvl} {eid}",
                dept,
                "composite",
            )
            role_children_rows.append((r_lvl, prev))
            prev = r_lvl
        ent_nested_top_role[eid] = prev

    # Cycle chains for 12 rule entitlements (a -> b -> c -> a, c holds entitlement)
    for i, eid in enumerate(rule_ent_ids[20:32]):
        dept = dept_names[i % n_depts]
        ca = _add_role(f"ROLE_CYC_{i:02d}_A", f"Cycle A {eid}", dept, "composite")
        cb = _add_role(f"ROLE_CYC_{i:02d}_B", f"Cycle B {eid}", dept, "composite")
        cc = _add_role(f"ROLE_CYC_{i:02d}_C", f"Cycle C {eid}", dept, "composite")
        role_children_rows.append((ca, cb))
        role_children_rows.append((cb, cc))
        role_children_rows.append((cc, ca))
        role_ent_rows.append((cc, eid))
        ent_cycle_entry_role[eid] = ca

    # 3 intentional toxic shared roles (each grants a toxic pair to many users -> design defect report)
    toxic_shared_roles: List[Tuple[str, dict]] = []
    for t_idx in range(3):
        rule = rules[t_idx]
        tr = _add_role(
            f"ROLE_TOXIC_SHARED_{t_idx:02d}",
            f"Legacy Combined {rule['name']}",
            dept_names[t_idx],
            "legacy_combined",
        )
        for eid in rule["entitlements"]:
            role_ent_rows.append((tr, eid))
        # Also bundle 4 harmless bg entitlements so side-effect display is realistic
        for p_idx in rng.choice(n_bg_ents, size=4, replace=False):
            role_ent_rows.append((tr, bg_ent_ids[p_idx]))
        toxic_shared_roles.append((tr, rule))

    # Top up to exact n_roles if under
    while len(role_rows) < n_roles:
        idx = len(role_rows)
        d_name = dept_names[idx % n_depts]
        rid = f"ROLE_EXTRA_{idx:04d}"
        _add_role(rid, f"Auxiliary {d_name} Role {idx}", d_name, "business")
        p_idx = int(rng.choice(n_bg_ents, p=zipf_probs))
        role_ent_rows.append((rid, bg_ent_ids[p_idx]))

    roles_df = pd.DataFrame(role_rows)
    roles_df.to_csv(output_dir / "roles.csv", index=False)

    rc_df = pd.DataFrame(role_children_rows, columns=["parent_role_id", "child_role_id"]).drop_duplicates()
    rc_df.to_csv(output_dir / "role_children.csv", index=False)

    re_df = pd.DataFrame(role_ent_rows, columns=["role_id", "entitlement_id"]).drop_duplicates()
    re_df.to_csv(output_dir / "role_entitlements.csv", index=False)

    # 5. HR Events (3 years of join/move/leave; >= 10% moved once -> 15%)
    hr_start = REFERENCE_DATE - timedelta(days=365 * 3)
    hr_rows: List[dict] = []
    ev_counter = 0

    # Join events for users hired in last 3 years
    for idx in range(n_users):
        h_dt = str(hire_dates[idx])
        if h_dt >= hr_start.isoformat():
            ev_counter += 1
            hr_rows.append(
                {
                    "event_id": f"HR_{ev_counter:07d}",
                    "user_id": user_ids[idx],
                    "event_type": "join",
                    "event_date": h_dt,
                    "old_department": "",
                    "new_department": user_depts[idx],
                    "old_title": "",
                    "new_title": user_titles[idx],
                    "old_manager_id": "",
                    "new_manager_id": manager_ids[idx],
                }
            )

    # Move events for 15% of active non-exec users
    active_non_exec = [i for i in range(200, n_users) if user_status[i] == "active"]
    n_moved = int(n_users * 0.15)
    moved_idxs = rng.choice(active_non_exec, size=min(n_moved, len(active_non_exec)), replace=False)
    moved_old_dept: Dict[int, str] = {}
    for idx in moved_idxs:
        old_d = dept_names[int(rng.integers(0, n_depts))]
        while old_d == user_depts[idx]:
            old_d = dept_names[int(rng.integers(0, n_depts))]
        old_t = dept_titles[old_d][int(rng.integers(0, len(dept_titles[old_d])))]
        moved_old_dept[int(idx)] = old_d
        h_dt = date.fromisoformat(str(hire_dates[idx]))
        m_start = max(hr_start, h_dt + timedelta(days=30))
        if m_start >= REFERENCE_DATE:
            m_start = REFERENCE_DATE - timedelta(days=10)
        ev_counter += 1
        hr_rows.append(
            {
                "event_id": f"HR_{ev_counter:07d}",
                "user_id": user_ids[idx],
                "event_type": "move",
                "event_date": _rand_date(rng, m_start, REFERENCE_DATE),
                "old_department": old_d,
                "new_department": user_depts[idx],
                "old_title": old_t,
                "new_title": user_titles[idx],
                "old_manager_id": manager_ids[idx],
                "new_manager_id": manager_ids[idx],
            }
        )

    # Leave events for terminated users
    for ti in term_idxs:
        ev_counter += 1
        hr_rows.append(
            {
                "event_id": f"HR_{ev_counter:07d}",
                "user_id": user_ids[ti],
                "event_type": "leave",
                "event_date": term_dates[ti],
                "old_department": user_depts[ti],
                "new_department": "",
                "old_title": user_titles[ti],
                "new_title": "",
                "old_manager_id": manager_ids[ti],
                "new_manager_id": "",
            }
        )

    hr_df = pd.DataFrame(hr_rows)
    hr_df.to_csv(output_dir / "hr_events.csv", index=False)

    # 6. Background user assignments (target >= 1,050,000 total assignments, ~105/user)
    # Mix: ~6 user_roles/user (mostly department-aligned) + ~99 user_entitlements/user (Zipf-like)
    ur_u_list: List[np.ndarray] = []
    ur_r_list: List[np.ndarray] = []
    ur_m_list: List[np.ndarray] = []
    ur_d_list: List[np.ndarray] = []

    dept_role_arr = {d: np.array(dept_bg_roles[d], dtype=object) for d in dept_names}
    all_bg_role_arr = np.array(bg_role_ids, dtype=object)

    for idx in range(n_users):
        u = user_ids[idx]
        d = user_depts[idx]
        d_roles = dept_role_arr[d]
        n_d = min(5, len(d_roles))
        chosen_d = rng.choice(d_roles, size=n_d, replace=False)
        # 1 cross-dept / one-off role
        chosen_x = rng.choice(all_bg_role_arr, size=1, replace=False)
        roles_u = np.concatenate([chosen_d, chosen_x])
        # Moved users keep 1 old-department role (creates realistic privilege creep!)
        if idx in moved_old_dept:
            old_roles = dept_role_arr[moved_old_dept[idx]]
            extra_old = rng.choice(old_roles, size=1, replace=False)
            roles_u = np.concatenate([roles_u, extra_old])
        m = len(roles_u)
        ur_u_list.append(np.full(m, u, dtype=object))
        ur_r_list.append(roles_u)
        ur_m_list.append(rng.choice(["role", "request", "direct"], size=m, p=[0.78, 0.17, 0.05]))
        ur_d_list.append(_rand_dates_vec(rng, m, hr_start, REFERENCE_DATE))

    # Background user_entitlements: vectorized Zipf sampling (~108 drawn -> ~100 unique/user -> >1M total)
    n_bg_ue_per_user = 108
    n_bg_ue_total = n_users * n_bg_ue_per_user
    ue_user_idx = np.repeat(np.arange(n_users), n_bg_ue_per_user)
    ue_users_arr = np.array(user_ids, dtype=object)[ue_user_idx]

    # Fast Zipf-like sampling using top 50,000 entitlements with power-law skew
    zipf_ent_indices = rng.choice(n_bg_ents, size=n_bg_ue_total, replace=True, p=zipf_probs)
    ue_ents_arr = np.array(bg_ent_ids, dtype=object)[zipf_ent_indices]
    ue_methods_arr = rng.choice(["role", "request", "direct"], size=n_bg_ue_total, p=[0.60, 0.28, 0.12])
    ue_dates_arr = _rand_dates_vec(rng, n_bg_ue_total, hr_start, REFERENCE_DATE)

    # 7. Deliberate SoD Violation Planting + Exceptions + Near Misses
    # Use a disjoint pool of users so planted scenarios don't collide unintentionally
    plant_users = list(rng.choice(user_ids[200:], size=min(1200, n_users - 200), replace=False))
    p_cursor = 0

    planted_ur_rows: List[Tuple[str, str, str, str]] = []
    planted_ue_rows: List[Tuple[str, str, str, str]] = []
    exception_rows: List[dict] = []
    planted_pairs: Set[Tuple[str, str]] = set()
    exc_counter = 0

    # 7a. Toxic shared roles -> ~25 users each (~75 violations showing shared role design defect)
    for tr_id, rule in toxic_shared_roles:
        for _ in range(25):
            if p_cursor >= len(plant_users):
                break
            u = plant_users[p_cursor]
            p_cursor += 1
            planted_ur_rows.append((u, tr_id, "role", _rand_date(rng, hr_start, REFERENCE_DATE)))
            planted_pairs.add((u, rule["id"]))

    # 7b. Plant diverse violations across all rules (direct, role, nested, cycle, cross-app, 3-way)
    nested_rules = [r for r in rules if any(e in ent_nested_top_role for e in r["entitlements"])]
    cycle_rules = [r for r in rules if any(e in ent_cycle_entry_role for e in r["entitlements"])]
    three_way_rules = [r for r in rules if len(r["entitlements"]) == 3]
    modes = ["direct", "role", "nested", "cycle", "mixed"]

    while p_cursor < len(plant_users) and len(planted_pairs) < n_planted_target:
        u = plant_users[p_cursor]
        p_cursor += 1
        mode = modes[p_cursor % len(modes)]
        if mode == "nested" and nested_rules:
            rule = nested_rules[p_cursor % len(nested_rules)]
        elif mode == "cycle" and cycle_rules:
            rule = cycle_rules[p_cursor % len(cycle_rules)]
        elif p_cursor % 7 == 0 and three_way_rules:
            rule = three_way_rules[p_cursor % len(three_way_rules)]
        else:
            rule = rules[p_cursor % len(rules)]

        planted_pairs.add((u, rule["id"]))
        for e_pos, eid in enumerate(rule["entitlements"]):
            g_date = _rand_date(rng, hr_start, REFERENCE_DATE)
            if mode == "direct":
                planted_ue_rows.append((u, eid, "direct", g_date))
            elif mode == "role":
                planted_ur_rows.append((u, ent_leaf_role[eid], "request", g_date))
            elif mode == "nested" and eid in ent_nested_top_role:
                planted_ur_rows.append((u, ent_nested_top_role[eid], "role", g_date))
            elif mode == "cycle" and eid in ent_cycle_entry_role:
                planted_ur_rows.append((u, ent_cycle_entry_role[eid], "role", g_date))
            elif mode == "mixed" and e_pos == 0:
                # Dual-path assignment for testing cut-ALL-paths fix logic!
                planted_ue_rows.append((u, eid, "direct", g_date))
                planted_ur_rows.append((u, ent_leaf_role[eid], "role", g_date))
            else:
                planted_ur_rows.append((u, ent_leaf_role[eid], "request", g_date))

        # Add active or expired exceptions to a slice of planted violations
        if len(planted_pairs) % 14 == 0:
            exc_counter += 1
            created = _rand_date(rng, REFERENCE_DATE - timedelta(days=180), REFERENCE_DATE - timedelta(days=10))
            expiry = _rand_date(rng, REFERENCE_DATE + timedelta(days=15), REFERENCE_DATE + timedelta(days=180))
            exception_rows.append(
                {
                    "exception_id": f"EXC_{exc_counter:05d}",
                    "user_id": u,
                    "rule_id": rule["id"],
                    "owner": user_ids[int(rng.integers(1, 20))],
                    "reason": "Approved temporary mitigating control with manager sign-off",
                    "created_date": created,
                    "expiry_date": expiry,
                }
            )
        elif len(planted_pairs) % 19 == 0:
            exc_counter += 1
            created = _rand_date(rng, REFERENCE_DATE - timedelta(days=400), REFERENCE_DATE - timedelta(days=150))
            expiry = _rand_date(rng, REFERENCE_DATE - timedelta(days=120), REFERENCE_DATE - timedelta(days=2))
            exception_rows.append(
                {
                    "exception_id": f"EXC_{exc_counter:05d}",
                    "user_id": u,
                    "rule_id": rule["id"],
                    "owner": user_ids[int(rng.integers(1, 20))],
                    "reason": "Temporary quarter-end exception (now expired)",
                    "created_date": created,
                    "expiry_date": expiry,
                }
            )

    # 7c. Near misses (1 of 2 entitlements, or 2 of 3 entitlements) — MUST NOT be flagged
    near_miss_count = 0
    while p_cursor < len(plant_users) and near_miss_count < 160:
        u = plant_users[p_cursor]
        p_cursor += 1
        rule = rules[near_miss_count % len(rules)]
        subset = rule["entitlements"][:-1]  # Strictly missing one entitlement
        for eid in subset:
            g_date = _rand_date(rng, hr_start, REFERENCE_DATE)
            if near_miss_count % 2 == 0:
                planted_ue_rows.append((u, eid, "request", g_date))
            else:
                planted_ur_rows.append((u, ent_leaf_role[eid], "role", g_date))
        near_miss_count += 1

    # Combine and save user_roles & user_entitlements
    bg_ur_df = pd.DataFrame(
        {
            "user_id": np.concatenate(ur_u_list),
            "role_id": np.concatenate(ur_r_list),
            "grant_method": np.concatenate(ur_m_list),
            "granted_date": np.concatenate(ur_d_list),
        }
    )
    pl_ur_df = pd.DataFrame(planted_ur_rows, columns=["user_id", "role_id", "grant_method", "granted_date"])
    user_roles_df = pd.concat([bg_ur_df, pl_ur_df], ignore_index=True)
    user_roles_df = user_roles_df.drop_duplicates(subset=["user_id", "role_id"], keep="last")
    user_roles_df.to_csv(output_dir / "user_roles.csv", index=False)

    bg_ue_df = pd.DataFrame(
        {
            "user_id": ue_users_arr,
            "entitlement_id": ue_ents_arr,
            "grant_method": ue_methods_arr,
            "granted_date": ue_dates_arr,
        }
    )
    pl_ue_df = pd.DataFrame(planted_ue_rows, columns=["user_id", "entitlement_id", "grant_method", "granted_date"])
    user_ents_df = pd.concat([bg_ue_df, pl_ue_df], ignore_index=True)
    user_ents_df = user_ents_df.drop_duplicates(subset=["user_id", "entitlement_id"], keep="last")
    user_ents_df.to_csv(output_dir / "user_entitlements.csv", index=False)

    exceptions_df = pd.DataFrame(
        exception_rows,
        columns=[
            "exception_id",
            "user_id",
            "rule_id",
            "owner",
            "reason",
            "created_date",
            "expiry_date",
        ],
    )
    exceptions_df.to_csv(output_dir / "exceptions.csv", index=False)

    # 8. Independent Brute-Force DFS Ground Truth Verification
    gt_count = 0
    if run_verifier:
        gt_df = verify_ground_truth(
            data_dir=output_dir,
            rules_path=rules_path,
            reference_date=REFERENCE_DATE.isoformat(),
            planted_pairs=planted_pairs,
            write_csv=True,
        )
        gt_count = len(gt_df)

    # Return summary stats
    ent_to_app = dict(zip(ents_df["entitlement_id"], ents_df["app_id"]))
    cross_app_rules = sum(1 for r in rules if len({ent_to_app.get(e) for e in r["entitlements"]}) > 1)
    three_way_count = sum(1 for r in rules if len(r["entitlements"]) == 3)
    moved_users = len(hr_df[hr_df["event_type"] == "move"]["user_id"].unique())

    stats: Dict[str, int | float] = {
        "users": len(users_df),
        "entitlements": len(ents_df),
        "applications": len(apps_df),
        "roles": len(roles_df),
        "role_children": len(rc_df),
        "role_entitlements": len(re_df),
        "user_roles": len(user_roles_df),
        "user_entitlements": len(user_ents_df),
        "total_assignments": len(user_roles_df) + len(user_ents_df),
        "departments": users_df["department"].nunique(),
        "sod_rules": len(rules),
        "cross_app_rules": cross_app_rules,
        "three_way_rules": three_way_count,
        "planted_violations": len(planted_pairs),
        "ground_truth_violations": gt_count,
        "hr_events": len(hr_df),
        "hr_moved_ratio_pct": round(100.0 * moved_users / max(1, len(users_df)), 2),
        "near_misses_planted": near_miss_count,
        "exceptions": len(exceptions_df),
    }
    return stats


def compute_graph_stats(data_dir: Path) -> Dict[str, int]:
    """Compute manager depth, max acyclic role depth, and role cycle count."""
    users_df = pd.read_csv(data_dir / "users.csv", usecols=["user_id", "manager_id"])
    mgr_map = dict(zip(users_df["user_id"], users_df["manager_id"].fillna("")))
    max_mgr_depth = 0
    memo_m: Dict[str, int] = {}
    for uid in mgr_map:
        d = 0
        curr = uid
        seen = set()
        while curr and curr not in seen:
            if curr in memo_m:
                d += memo_m[curr]
                break
            seen.add(curr)
            p = mgr_map.get(curr, "")
            if not p:
                break
            d += 1
            curr = p
        memo_m[uid] = d
        if d > max_mgr_depth:
            max_mgr_depth = d

    import networkx as nx

    rc_df = pd.read_csv(data_dir / "role_children.csv")
    G = nx.DiGraph()
    G.add_edges_from(zip(rc_df["parent_role_id"], rc_df["child_role_id"]))
    sccs = list(nx.strongly_connected_components(G))
    cycle_count = sum(1 for c in sccs if len(c) > 1)
    cond = nx.condensation(G, sccs)
    max_role_depth = nx.dag_longest_path_length(cond) + 1 if len(cond) > 0 else 0
    return {
        "manager_depth": max_mgr_depth,
        "role_max_depth": int(max_role_depth),
        "role_cycles": int(cycle_count),
    }


def print_actual_vs_minimum(stats: Dict[str, int | float], graph_stats: Dict[str, int]) -> bool:
    """Print actual vs minimum table and return True if all minimums pass."""
    merged = {**stats, **graph_stats}
    checks = [
        ("Users", merged["users"], MINIMUM_COUNTS["users"]),
        ("Entitlements", merged["entitlements"], MINIMUM_COUNTS["entitlements"]),
        ("Applications", merged["applications"], MINIMUM_COUNTS["applications"]),
        ("Roles", merged["roles"], MINIMUM_COUNTS["roles"]),
        ("Role max nesting depth", merged["role_max_depth"], MINIMUM_COUNTS["role_max_depth"]),
        ("Role cycles", merged["role_cycles"], MINIMUM_COUNTS["role_cycles"]),
        ("Total assignments (UR+UE)", merged["total_assignments"], MINIMUM_COUNTS["total_assignments"]),
        ("Departments", merged["departments"], MINIMUM_COUNTS["departments"]),
        ("Manager hierarchy depth", merged["manager_depth"], MINIMUM_COUNTS["manager_depth"]),
        ("SoD rules", merged["sod_rules"], MINIMUM_COUNTS["sod_rules"]),
        ("Cross-application rules", merged["cross_app_rules"], MINIMUM_COUNTS["cross_app_rules"]),
        ("Three-way rules", merged["three_way_rules"], MINIMUM_COUNTS["three_way_rules"]),
        ("Planted violations", merged["planted_violations"], MINIMUM_COUNTS["planted_violations"]),
        ("HR moved users (%)", merged["hr_moved_ratio_pct"], MINIMUM_COUNTS["hr_moved_ratio_pct"]),
    ]
    print("\n=== Dataset Minimums Check (Actual vs Minimum) ===")
    print(f"{'Metric':<30} {'Actual':>12} {'Minimum':>12} {'Status':>8}")
    print("-" * 66)
    all_ok = True
    for label, actual, minimum in checks:
        ok = actual >= minimum
        if not ok:
            all_ok = False
        print(f"{label:<30} {str(actual):>12} {str(minimum):>12} {'PASS' if ok else 'FAIL':>8}")
    print("-" * 66)
    print(f"Ground-truth true violations (verified by plain DFS): {stats.get('ground_truth_violations', 0)}")
    print(f"Near misses planted (must NOT be flagged):            {stats.get('near_misses_planted', 0)}")
    print(f"Exceptions planted (active + expired):                {stats.get('exceptions', 0)}")
    return all_ok
