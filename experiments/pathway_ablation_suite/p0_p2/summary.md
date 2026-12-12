# Pathway P0 + P2 Follow-up

Protocol: matched nested 5-fold, seed=42, `pw_bn_pathformer_res_all3`.
P0 = single-omic pathway (no dense). P2 = reverse / chained on Cross+Gate NoSA.

Suite NoSA Bio reference Avg F1 = **92.30%** / Acc = **93.28%**.

## Macro-F1 (%, mean ± std)

| Variant | Group | BRCA | LUNG | COADREAD | Avg F1 | Δ vs suite NoSA Bio |
|---|---|---|---|---|---:|---:|
| Pathway mRNA-only (no attn) | P0 | 88.71±1.22 | 95.73±1.76 | 88.44±8.56 | 90.96 | -1.34 |
| Pathway CNV-only (no attn) | P0 | 54.03±5.08 | 76.49±1.22 | 38.04±6.01 | 56.18 | -36.12 |
| Pathway RPPA-only (no attn) | P0 | 80.69±5.08 | 90.16±3.49 | 62.03±7.54 | 77.62 | -14.68 |
| NoSA Bio (CNV → mRNA → Proteomics) | P2 | — | — | — | — | — |
| NoSA Reverse (Proteomics → mRNA → CNV) | P2 | 90.00±1.83 | 96.16±1.51 | 88.61±2.63 | 91.59 | -0.71 |
| NoSA Bio + chained_FT (F_T → Prot) | P2 | 89.89±3.21 | 96.17±1.27 | 90.44±1.74 | 92.17 | -0.13 |
| NoSA Reverse + chained_FT | P2 | 89.37±0.96 | 96.16±1.27 | 89.52±3.43 | 91.68 | -0.62 |

## Accuracy (%, mean ± std)

| Variant | Group | BRCA | LUNG | COADREAD | Avg Acc | Δ vs suite NoSA Bio |
|---|---|---|---|---|---:|---:|
| Pathway mRNA-only (no attn) | P0 | 90.61±1.60 | 95.75±1.75 | 90.58±5.48 | 92.31 | -0.97 |
| Pathway CNV-only (no attn) | P0 | 62.04±4.26 | 77.13±1.26 | 46.42±4.63 | 61.87 | -31.41 |
| Pathway RPPA-only (no attn) | P0 | 83.75±3.23 | 90.18±3.48 | 62.66±7.04 | 78.86 | -14.42 |
| NoSA Bio (CNV → mRNA → Proteomics) | P2 | — | — | — | — | — |
| NoSA Reverse (Proteomics → mRNA → CNV) | P2 | 91.98±0.96 | 96.19±1.49 | 90.09±1.09 | 92.75 | -0.53 |
| NoSA Bio + chained_FT (F_T → Prot) | P2 | 91.78±2.01 | 96.19±1.26 | 91.43±0.95 | 93.14 | -0.14 |
| NoSA Reverse + chained_FT | P2 | 91.59±0.47 | 96.19±1.26 | 90.98±2.52 | 92.92 | -0.36 |

## Fusion additivity (P0)

- Pathway mRNA-only Avg F1: **90.96%**
- Pathway Cross+Gate NoSA Bio Avg F1: **92.30%**
- Δ (fusion − mRNA-only): **+1.34** F1

- Pathway cnv_only Avg F1: 56.18% (Δ vs NoSA Bio: +36.12)
- Pathway rppa_only Avg F1: 77.62% (Δ vs NoSA Bio: +14.68)

## Order / chaining on NoSA (P2)

- NoSA Reverse Avg F1: **91.59%** (Δ vs NoSA Bio: -0.71)
- NoSA chained_FT Avg F1: **92.17%** (Δ vs NoSA Bio: -0.13)
- NoSA Reverse+chained Avg F1: **91.68%** (Δ vs NoSA Bio: -0.62)
