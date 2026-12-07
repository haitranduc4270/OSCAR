# Order-aware Self-Cross Attention Representation Learning for Multi-omic Cancer Subtype Classification

- Proposes OSCAR for order-aware multi-omic cancer subtype classification.
- Models CNV–mRNA–RPPA relationships using ordered cross-attention.
- Integrates omic representations through gated fusion and self-attention.
- **TokenOSCAR** keeps each omic as a `256 × 32` token sequence through ordered cross-attention (`256 × 256`), gated fusion, and self-attention fusion. Under the matched 5-fold protocol it reaches **89.93%** macro-F1 on BRCA, **97.34%** on LUNG, and **89.26%** on COADREAD (three-cohort average **92.18%**).

## Setup

Prerequisites: Python **3.10**, [`uv`](https://docs.astral.sh/uv/).

```bash
uv python install 3.10
uv sync
```

## Dataset

Download the OSCAR dataset from Kaggle: [oscar-dataset](https://www.kaggle.com/datasets/hitrnc/oscar-dataset).

Extract so pre-split folds live under the repo root:

```text
OSCAR/csv/processed/
  BRCA/5-fold/fold_1/ ...
  COADREAD/5-fold/fold_1/ ...
  LUNG/5-fold/fold_1/ ...
```

Update `data.*_path` and `data.y_path` in each config if your CSVs are elsewhere. The matched runners below ignore those fields and read the pre-split folds `csv/processed/{COHORT}/5-fold/fold_{1..5}` directly.

## Training (original OSCAR pipeline)

```bash
uv run python -m train --config configs/config_self_attn_cross_attn_brca.yaml
uv run python -m train --config configs/config_self_attn_cross_attn_crc.yaml
uv run python -m train --config configs/config_self_attn_cross_attn_lung.yaml
```

Checkpoints and k-fold reports are written under `lightning_logs/` (`{log_name}_fold_{k}/checkpoints/`, `{log_name}_k5_report.json`).

Reproducibility: each fold re-seeds with `seed + fold_index`; set `train.num_workers: 0` to avoid DataLoader worker randomness.

| Cohort   | Config | Classes |
|----------|--------|---------|
| BRCA     | `config_self_attn_cross_attn_brca.yaml` | 4 |
| COADREAD | `config_self_attn_cross_attn_crc.yaml`   | 4 |
| LUNG     | `config_self_attn_cross_attn_lung.yaml`  | 2 |

## Matched 5-fold protocol

All numbers in the results table use the same protocol, implemented in `train/token_oscar_matched.py` and `train/baselines_matched.py`:

1. Outer folds: the pre-split `csv/processed/{COHORT}/5-fold/fold_{1..5}`. Each fold's validation file is the held-out test set.
2. Inner split: 20% stratified from the fold's training file (`inner_split(..., seed=42)`).
3. Scaling: `StandardScaler` fit on the training part only, separately for each stage.
4. Epoch selection: train up to 120 epochs, keep the first epoch with the maximum inner-validation macro-F1.
5. Retrain: reinitialize with seed 42, train on the full fold training file for the chosen number of epochs, then evaluate once on the held-out fold.
6. Report: mean ± std of macro-F1 and accuracy over the 5 folds.

Transductive graph baselines (MoGCN, DeepMoIC, MOGONET) build patient graphs on training plus evaluation samples, but their labels and loss use only the training samples.

## Reproduce: proposed method (256×32)

```bash
# TokenOSCAR, all 3 cohorts -> lightning_logs/token_oscar_matched/{report.json,table.md}
uv run python -m train.token_oscar_matched --cohort all
```

## Reproduce: baselines (MoXGATE, DeepMoIC, MoGCN, MOGONET, moBRCA-net)

```bash
# all cohorts, all models -> lightning_logs/baselines_matched/{cohort}_report.json
uv run python -m train.baselines_matched --cohort all --models all

# a single cohort / subset of models
uv run python -m train.baselines_matched --cohort BRCA --models moxgate,mobrca
```

Known limitations:
- The baseline hyperparameters were not tuned per cohort. Some runs (e.g. MoGCN on BRCA, moBRCA-net on COADREAD) have large fold-to-fold variance.

## Results (matched 5-fold, mean ± std, %)

| Method | BRCA F1 / Acc | LUNG F1 / Acc | COADREAD F1 / Acc |
|--------|---------------|---------------|-------------------|
| **Proposed method (256×32)** | **89.93±2.15 / 91.39±2.18** | **97.34±1.30 / 97.36±1.28** | 89.26±2.55 / 91.00±2.45 |
| MoXGATE | 87.32±3.21 / 90.01±2.29 | 95.29±1.44 / 95.31±1.43 | 85.27±6.07 / 88.32±4.27 |
| MoGCN | 81.29±2.08 / 85.33±1.34 | 94.10±2.47 / 94.14±2.45 | 84.39±3.32 / 86.95±2.13 |
| MOGONET | 74.55±2.71 / 82.39±0.62 | 93.45±2.61 / 93.55±2.53 | **91.37±2.70 / 92.33±1.16** |
| moBRCA-net | 83.05±3.20 / 85.91±1.58 | 95.43±1.58 / 95.46±1.56 | 80.60±5.73 / 83.30±4.02 |
| DeepMoIC | 81.17±2.09 / 85.13±1.43 | 92.92±2.61 / 92.97±2.59 | 80.96±10.01 / 86.08±5.65 |

The five baseline rows come from `train/baselines_matched.py` (`lightning_logs/baselines_matched/`). Numbers match Table 5.1 of `main.pdf`.

## Gate figure

Figure B.1 is regenerated from the five BRCA checkpoints:

```bash
uv run python -m analysis.token_oscar_retrain_save
uv run python -m analysis.token_oscar_gate_fig
```
