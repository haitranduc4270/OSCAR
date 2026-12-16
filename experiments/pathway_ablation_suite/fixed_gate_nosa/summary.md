# Fixed gate α ≡ 0.5 on the proposed NoSA stack

Pathformer 1,497 + residual, tokens 256/256/16, Bio two-edge cross-attention,
`use_self_attention=False`, every gating coefficient fixed at 0.5.
Matched nested 5-fold, seed 42.

Proposed learned-gate reference: **92.30%** F1 / **93.28%** Acc.

## Macro-F1 (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed learned gate | 89.58 | 96.16 | 91.16 | 92.30 | 0.00 |
| Fixed α ≡ 0.5 | 87.18±3.21 | 95.73±2.20 | 90.72±4.13 | 91.21 | -1.09 |

## Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed learned gate | 91.78 | 96.19 | 91.88 | 93.28 | 0.00 |
| Fixed α ≡ 0.5 | 89.83±2.64 | 95.75±2.18 | 91.00±3.70 | 92.19 | -1.09 |

