# Order / Star Ablation (OmicToTokens 256×32)

Protocol: matched nested 5-fold, seed=42, cross+gate.
NoSA = no self-attention / self-gate / pos_embed. SA = full self-attention + self-gate + pos_embed.

## Macro-F1 (%, mean ± std)

| Variant | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 | Δ vs nosa_bio |
|---|---|---|---|---:|---:|
| NoSA Bio (CNV → mRNA → Proteomics) | 88.71±1.83 | 95.72±1.58 | 87.96±3.96 | 90.80 | +0.00 |
| NoSA Reverse (Proteomics → mRNA → CNV) | 89.08±3.06 | 95.87±1.78 | 88.73±4.32 | 91.23 | +0.43 |
| NoSA Mixed (mRNA → CNV → Proteomics) | 86.78±3.72 | 96.02±1.72 | 88.91±3.85 | 90.57 | -0.23 |
| NoSA CNV → Proteomics → mRNA | 83.71±1.33 | 96.02±1.72 | 87.11±6.86 | 88.95 | -1.85 |
| NoSA mRNA → Proteomics → CNV | 89.02±2.77 | 95.72±1.71 | 88.27±4.97 | 91.01 | +0.21 |
| NoSA Proteomics → CNV → mRNA | 88.54±1.77 | 95.43±1.88 | 85.92±7.72 | 89.96 | -0.83 |
| NoSA mRNA-out star (mRNA→CNV, mRNA→Proteomics) | 88.89±3.06 | 96.02±1.59 | 88.66±5.24 | 91.19 | +0.39 |
| NoSA mRNA-in star (CNV→mRNA, Proteomics→mRNA) | 89.95±2.63 | 96.01±1.59 | 87.50±4.07 | 91.15 | +0.36 |
| SA mRNA-out star (mRNA→CNV, mRNA→Proteomics) | 88.40±2.06 | 95.87±1.91 | 88.78±5.78 | 91.02 | +0.22 |
| SA mRNA-in star (CNV→mRNA, Proteomics→mRNA) | 89.19±2.40 | 96.91±0.86 | 81.48±9.61 | 89.19 | -1.61 |

## Accuracy (%, mean ± std)

| Variant | BRCA Acc | LUNG Acc | COADREAD Acc | Avg Acc | Δ vs nosa_bio |
|---|---|---|---|---:|---:|
| NoSA Bio (CNV → mRNA → Proteomics) | 90.22±1.64 | 95.75±1.56 | 88.73±2.53 | 91.56 | +0.00 |
| NoSA Reverse (Proteomics → mRNA → CNV) | 90.21±1.76 | 95.90±1.77 | 89.62±3.42 | 91.91 | +0.34 |
| NoSA Mixed (mRNA → CNV → Proteomics) | 89.04±2.80 | 96.04±1.70 | 89.18±2.67 | 91.42 | -0.14 |
| NoSA CNV → Proteomics → mRNA | 87.09±1.13 | 96.04±1.70 | 87.85±5.76 | 90.33 | -1.24 |
| NoSA mRNA → Proteomics → CNV | 90.61±2.12 | 95.75±1.69 | 88.73±3.24 | 91.69 | +0.13 |
| NoSA Proteomics → CNV → mRNA | 90.02±1.16 | 95.46±1.87 | 87.41±5.71 | 90.96 | -0.60 |
| NoSA mRNA-out star (mRNA→CNV, mRNA→Proteomics) | 90.41±2.27 | 96.04±1.58 | 89.17±3.39 | 91.88 | +0.31 |
| NoSA mRNA-in star (CNV→mRNA, Proteomics→mRNA) | 90.80±1.59 | 96.04±1.58 | 88.73±3.24 | 91.86 | +0.29 |
| SA mRNA-out star (mRNA→CNV, mRNA→Proteomics) | 90.22±2.06 | 95.89±1.90 | 90.08±3.97 | 92.06 | +0.50 |
| SA mRNA-in star (CNV→mRNA, Proteomics→mRNA) | 91.00±1.30 | 96.92±0.86 | 86.91±3.10 | 91.61 | +0.05 |

## Notes

- Star variants use `cross_edges` + `fixed_edge_weights=[1,1]` so parallel edges into the same destination accumulate.
- Full Bio+SA Table 5.3 reference (REPORT.md): BRCA 89.93/91.39, LUNG 97.34/97.36, COADREAD 89.26/91.00 (F1/Acc).
