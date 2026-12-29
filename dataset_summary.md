# Dataset Summary (`dataset_summary.md`)

Generated automatically from the real dataset run (`seed=42`, reference date `2026-12-29`).

| Metric | Actual | Minimum | Status |
|---|---:|---:|:---:|
| Users | 10000 | 10000 | PASS |
| Entitlements | 100000 | 100000 | PASS |
| Applications | 24 | 20 | PASS |
| Roles | 2200 | 2000 | PASS |
| Role max nesting depth | 17 | 5 | PASS |
| Role cycles | 18 | 1 | PASS |
| Total assignments (user_roles + user_entitlements) | 1071747 | 1000000 | PASS |
| Departments | 16 | 15 | PASS |
| Manager hierarchy depth | 4 | 4 | PASS |
| SoD rules | 26 | 25 | PASS |
| Cross-application rules | 16 | 5 | PASS |
| Three-way rules | 4 | 3 | PASS |
| Planted violations | 620 | 500 | PASS |
| HR moved users (%) | 15.0 | 10 | PASS |

## Additional Counts
- **user_roles.csv rows:** 62582
- **user_entitlements.csv rows:** 1009165
- **role_children.csv rows:** 2621
- **role_entitlements.csv rows:** 15015
- **hr_events.csv rows:** 6715
- **exceptions.csv rows:** 66
- **Ground-truth true violations (independent plain DFS):** 620
- **Near misses planted (must NOT be flagged):** 160

A compact sample of each table is available in `data/sample/`.
