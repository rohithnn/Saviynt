# Synthetic Dataset Design (`DATA.md`)

## Overview
Toxic Combination Hunter generates a reproducible enterprise IAM dataset (fixed NumPy seed `42`, reference date `2026-12-29`) designed to resemble a mid-to-large company while supporting rigorous, leak-free Separation-of-Duties (SoD) evaluation.

## Canonical CSV Schema (`data/`)
All tables are stored as flat CSV files with immutable source semantics:

| Table | Purpose | Key Columns |
|---|---|---|
| `users.csv` | Workforce directory & reporting tree | `user_id`, `username`, `full_name`, `email`, `department`, `title`, `manager_id`, `status`, `hire_date`, `termination_date` |
| `applications.csv` | Enterprise application catalog | `app_id`, `app_name`, `owner_id`, `sensitivity`, `category` |
| `entitlements.csv` | Fine-grained permissions across apps | `entitlement_id`, `app_id`, `entitlement_name`, `description`, `risk_level`, `is_privileged` |
| `roles.csv` | Business, composite, IT, and legacy roles | `role_id`, `role_name`, `department`, `title_affinity`, `role_type`, `description` |
| `role_children.csv` | Directed role-nesting edges (with cycles) | `parent_role_id`, `child_role_id` |
| `role_entitlements.csv` | Role-to-entitlement mappings | `role_id`, `entitlement_id` |
| `user_roles.csv` | Direct user-to-role assignments | `user_id`, `role_id`, `grant_method`, `granted_date` |
| `user_entitlements.csv` | Direct user-to-entitlement assignments | `user_id`, `entitlement_id`, `grant_method`, `granted_date` |
| `hr_events.csv` | 3 years of join / move / leave events | `event_id`, `user_id`, `event_type`, `event_date`, `old_department`, `new_department`, `old_title`, `new_title`, `old_manager_id`, `new_manager_id` |
| `exceptions.csv` | Risk-accepted user/rule exceptions | `exception_id`, `user_id`, `rule_id`, `owner`, `reason`, `created_date`, `expiry_date` |
| `ground_truth.csv` | Independent DFS-verified true violations | `user_id`, `rule_id`, `conflicting_entitlements`, `violation_types`, `has_active_exception`, `has_expired_exception`, `is_planted` |

Every assignment in `user_roles.csv` and `user_entitlements.csv` records both `grant_method` (`role`, `request`, or `direct`) and `granted_date`.

## Why It Resembles a Real Company
1. **Organizational structure**: 16 departments with realistic titles and a 5-level reporting hierarchy (`CEO -> VP -> Director -> Manager -> Individual Contributor`).
2. **Department-driven access + one-off drift**: Most role assignments come from the user's current department, plus a small cross-department/one-off share. Users who changed departments (`move` event) retain one role from their previous department, modeling real-world privilege creep.
3. **Zipf-like entitlement popularity**: Background entitlements follow a power-law distribution ($P(\text{rank}) \propto \text{rank}^{-0.85}$), so common permissions (collaboration, read-only ERP views) are held widely while rare permissions sit in the long tail.
4. **Messy role graphs**: Roles are nested at least 5 levels deep and intentionally contain cycles (mutual/3-node loops) reflecting accumulated organic IAM growth.
5. **Legacy toxic shared roles**: 3 legacy combined roles bundle conflicting entitlements for ~25 users each, modeling bad role design that should be flagged separately rather than edited per user.
6. **Three-year HR lifecycle**: Join, internal move (~15% of workforce), and termination (~3% of workforce) events span 3 years.

## Why Rule-Relevant Entitlements Are Isolated from Random Background
At 100,000 entitlements and 1,000,000+ assignments, random sampling of rule-relevant entitlements would create thousands of accidental violations and make precision/recall comparisons noisy. Therefore:
- Background roles and background `user_entitlements` draw exclusively from `ENT_BG_*` entitlements.
- All rule-relevant entitlements (`rules.yaml`) are placed only in deliberate scenarios:
  - **Planted violations (600+)**: direct, via role, nested (depth 3–5+), cycle, mixed dual-path, cross-application, and three-way conflicts.
  - **Exceptions**: active (future expiry, suppressed in UI but visible in a separate tab) and expired (past expiry, still flagged as violations).
  - **Near misses (160)**: 1 of 2 entitlements or 2 of 3 entitlements held, which must **never** be flagged.
- **Independent Ground-Truth Verification**: After generation, `src/verifier.py` runs a completely separate, brute-force plain-DFS checker (no Tarjan SCC, no bitmasks, no shared engine code) to emit `ground_truth.csv` listing every true violation—including any created accidentally.
