# No token-wise gate on the proposed NoSA stack

Pathformer 1,497 + residual, tokens 256/256/16, Bio two-edge cross-attention,
`use_self_attention=False`, `use_gated_fusion=False`.
Matched nested 5-fold, seed 42.

Proposed learned-gate reference: **92.30%** F1 / **93.28%** Acc.

## Macro-F1 (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed learned gate | 89.58 | 96.16 | 91.16 | 92.30 | 0.00 |
| No token-wise gate | 86.05±3.48 | 95.88±1.89 | 90.09±4.13 | 90.67 | -1.63 |

## Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed learned gate | 91.78 | 96.19 | 91.88 | 93.28 | 0.00 |
| No token-wise gate | 89.43±2.43 | 95.90±1.88 | 91.01±3.40 | 92.11 | -1.17 |

