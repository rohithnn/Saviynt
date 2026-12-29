# Toxic Combination Hunter

Separation-of-Duties (SoD) analysis at enterprise scale — proof of concept for the Saviynt problem statement (NITK Systems and Software Security Bootcamp).

Runs entirely on a laptop CPU with **no GPU, no paid API, and no LLM in any keep/revoke decision**.

## Quickstart (One Command)
```bash
pip install -r requirements.txt
python run.py all
```

Optional stretch goals (FP-Growth role mining + HR-move privilege creep):
```bash
python run.py stretch
```

Launch the Streamlit review screen:
```bash
python run.py ui
```

Run the full test suite:
```bash
python -m pytest -v
```

## CLI Subcommands
| Command | Purpose |
|---|---|
| `python run.py all` | Generate synthetic data, load into DuckDB, detect violations, trace paths & verify fixes, evaluate against independent DFS ground truth |
| `python run.py generate` | Generate seeded (`seed=42`) CSV dataset + independent DFS `ground_truth.csv` |
| `python run.py load` | Validate & load engine CSVs into DuckDB (`ground_truth.csv` is never loaded) |
| `python run.py detect` | Run iterative Tarjan SCC condensation + bitmask SoD detection |
| `python run.py fix` | Trace paths, classify exceptions, rank & verify fixes, export `output/violations.csv` and DuckDB views |
| `python run.py evaluate` | Evaluate against `ground_truth.csv` and write `output/metrics.json` |
| `python run.py stretch` | Run `mlxtend` FP-Growth role mining and HR-move privilege creep detection |
| `python run.py ui` | Start the Streamlit review screen (`output/hunter.duckdb`) |

To run on **any** custom dataset that follows the documented CSV schema (`DATA.md`):
```bash
python run.py fix --data-dir path/to/your_csvs --rules path/to/rules.yaml --out-dir path/to/out
```

## Key Outputs
- `output/violations.csv` — actionable SoD violations with access paths, plain-English explanations, recommended least-disruptive fixes, side effects, and ranking reasons.
- `output/metrics.json` — precision, recall, F1, per-type breakdown, exception handling, fix verification rate, stage timings, and machine specs.
- `output/hunter.duckdb` — DuckDB database with precomputed UI views, `audit_log`, and `revoked_assignments`.
- `dataset_summary.md` — actual vs minimum counts from the real run.
- `data/sample/` — compact inspectable CSV sample of every table.
- `DATA.md` — synthetic dataset generator design and realism explanation.
- `REPORT.md` — architecture, algorithms, complexity, real results, and honest limitations.
- `PRESENTATION.md` — 10-minute presentation outline and live demo script.
