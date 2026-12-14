# Pathway branch ablation (Cross+Gate NoSA)

Base: `pw_bn_pathformer_res_all3` stack with Cross+Gate, no self-attention, Bio order.
Ablate one bottleneck branch of concat `[pathway, unmapped-residual]`.

Suite full (pathway+residual) NoSA Bio reference: **92.30%** F1 / **93.28%** Acc.

## Macro-F1 (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs full |
|---|---|---|---|---:|---:|
| Full pathway+residual (suite ref) | 89.58 | 96.16 | 91.16 | 92.30 | 0.00 |
| NoSA Cross+Gate, pathway-only (cut residual) | 86.49±3.01 | 95.43±1.70 | 87.10±2.54 | 89.67 | -2.63 |
| NoSA Cross+Gate, residual-only (cut pathway) | 79.30±2.99 | 95.43±1.70 | 85.84±5.99 | 86.85 | -5.45 |

## Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs full |
|---|---|---|---|---:|---:|
| Full pathway+residual (suite ref) | 91.78 | 96.19 | 91.88 | 93.28 | 0.00 |
| NoSA Cross+Gate, pathway-only (cut residual) | 89.04±2.01 | 95.46±1.69 | 89.19±1.65 | 91.23 | -2.05 |
| NoSA Cross+Gate, residual-only (cut pathway) | 84.74±2.72 | 95.46±1.69 | 86.97±4.67 | 89.06 | -4.22 |
