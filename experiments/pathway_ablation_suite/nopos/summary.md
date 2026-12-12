# Pathway Full without pos_embed

Same as suite `full` (pathway scalar bottleneck, cross+gate+self+self-gate, Bio order) but `use_pos_embed=False`.

| Cohort | NoPos F1 | Suite Full F1 | Δ F1 | NoPos Acc | Suite Full Acc |
|---|---:|---:|---:|---:|---:|
| BRCA | 88.48±2.35 | 88.95 | -0.47 | 90.80±1.84 | 91.00 |
| LUNG | 96.46±1.18 | 95.88 | +0.58 | 96.48±1.17 | 95.89 |
| COADREAD | 87.34±4.10 | 89.75 | -2.41 | 88.76±3.44 | 91.45 |
| **Avg** | **90.76** | **91.52** | **-0.76** | **92.01** | **92.78** |

Params BRCA: 27,663,938 (suite Full 27,680,866; pos_embed ~ seq_len×32).
