# `bio_material/` — Gate Figure B.1 (BRCA, `256×32`)

This folder keeps the gate figure and tables for Figure B.1 in `main.pdf`. The consensus, Cohen's *d*, and Enrichr analyses are not in the thesis.

- `figures_v2/fig5_4_gate_v2.png` — gate figure.
- `results_v2/token_oscar_report_assets/` — `token_gate_summary.csv`, `token_gate_samples.csv`, `label_audit.csv`.
- `results_v2/sweep_v2_t256_m32_report.json` — BRCA report at 89.93% macro-F1.

```bash
.venv/bin/python -m analysis.token_oscar_retrain_save
.venv/bin/python -m analysis.token_oscar_gate_fig
```
