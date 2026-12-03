# Pathway `sym_direct_128` Follow-Up Report (Table 5.2 + 3-Seed Nadeau-Bengio)

## Part A: Table 5.2 on Symmetric `Pathway sym_direct_128` (seed=42, matched 5-fold)

### Macro-F1 (%, mean ± std)
| Variant | BRCA | LUNG | COADREAD | Avg F1 |
|---|---|---|---|---|
| Concatenation | 87.73±1.95 | 96.46±1.27 | 88.95±4.39 | 91.05 |
| Without self-attention (cross + gate) | 89.05±2.62 | 95.87±1.95 | 88.69±4.11 | 91.20 |
| Without cross-attention (self + gate + pos) | 89.82±2.12 | 95.15±2.96 | 85.26±10.15 | 90.08 |
| Without both gates (+ pos) | 89.23±3.93 | 96.60±1.30 | 87.66±5.14 | 91.17 |
| Without cross gate (self gate + pos) | 89.79±2.72 | 96.90±1.44 | 88.37±1.71 | 91.69 |
| Without self gate (cross gate + pos) | 88.44±2.90 | 96.03±1.35 | 89.07±2.21 | 91.18 |
| Pathway sym_direct_128 (Full, 4/4) | 89.99±1.77 | 95.88±0.76 | 88.86±3.53 | 91.58 |

### Accuracy (%, mean ± std)
| Variant | BRCA | LUNG | COADREAD | Avg Acc |
|---|---|---|---|---|
| Concatenation | 90.22±1.74 | 96.48±1.26 | 90.07±3.10 | 92.26 |
| Without self-attention (cross + gate) | 91.39±1.69 | 95.90±1.94 | 90.54±2.25 | 92.61 |
| Without cross-attention (self + gate + pos) | 91.58±2.12 | 95.16±2.96 | 90.08±3.41 | 92.27 |
| Without both gates (+ pos) | 90.99±2.74 | 96.63±1.28 | 89.64±3.70 | 92.42 |
| Without cross gate (self gate + pos) | 91.39±2.19 | 96.92±1.43 | 90.55±0.83 | 92.95 |
| Without self gate (cross gate + pos) | 90.41±1.80 | 96.04±1.35 | 91.00±1.36 | 92.48 |
| Pathway sym_direct_128 (Full, 4/4) | 91.39±1.69 | 95.89±0.75 | 90.08±2.35 | 92.45 |

## Part B: 3-Seed Stability (seeds 42, 123, 2024 × 5 folds = 15 folds/cohort)

### Pooled Macro-F1 (%, mean ± std over 15 folds)
| Variant | BRCA | LUNG | COADREAD | Avg F1 |
|---|---|---|---|---|
| `Pathway_Full_Bio` | 89.12±2.60 | 96.47±0.94 | 89.35±3.29 | 91.65 |
| `Pathway_Concat` | 87.92±2.54 | 96.51±1.19 | 87.30±7.94 | 90.58 |
| `Pathway_CrossGate_NoSA` | 88.60±2.88 | 96.12±1.60 | 88.21±4.88 | 90.98 |
| `Pathway_Reverse` | 88.18±3.03 | 96.66±1.45 | 88.93±4.57 | 91.26 |

### Nadeau-Bengio Paired t-tests (Δ Macro-F1 %, 95% CI, p-value; 15 pairs)
| Comparison | BRCA | LUNG | COADREAD |
|---|---|---|---|
| `Pathway_Full_vs_Concat` | +1.20 [-2.33, +4.72], p=0.478 | -0.05 [-1.08, +0.99], p=0.925 | +2.05 [-9.60, +13.71], p=0.711 |
| `Pathway_Full_vs_CrossGateNoSA` | +0.52 [-1.95, +3.00], p=0.656 | +0.35 [-1.11, +1.80], p=0.619 | +1.14 [-7.06, +9.33], p=0.770 |
| `Pathway_Full_vs_Reverse` | +0.94 [-3.51, +5.38], p=0.658 | -0.20 [-1.85, +1.46], p=0.802 | +0.42 [-5.53, +6.36], p=0.883 |
| `Pathway_CrossGateNoSA_vs_Concat` | +0.67 [-2.80, +4.14], p=0.684 | -0.39 [-1.45, +0.66], p=0.438 | +0.92 [-5.04, +6.87], p=0.746 |
| `Pathway_Full_vs_Omic_TokenOSCAR` | -0.72 [-4.06, +2.62], p=0.651 | -0.19 [-2.08, +1.70], p=0.831 | +0.35 [-6.48, +7.18], p=0.915 |
| `Pathway_CrossGateNoSA_vs_Omic_TokenOSCAR` | -1.24 [-3.26, +0.77], p=0.207 | -0.54 [-2.68, +1.60], p=0.599 | -0.79 [-10.30, +8.71], p=0.861 |
| `Pathway_Full_vs_Omic_Concat` | +2.11 [-0.58, +4.80], p=0.115 | +0.74 [-0.87, +2.35], p=0.340 | +0.42 [-7.14, +7.97], p=0.908 |
| `Pathway_CrossGateNoSA_vs_Omic_Concat` | +1.59 [-2.27, +5.44], p=0.393 | +0.39 [-1.34, +2.13], p=0.634 | -0.72 [-5.83, +4.39], p=0.767 |
| `Pathway_Full_vs_Omic_mRNA_only` | +0.34 [-3.50, +4.19], p=0.850 | +0.79 [-0.65, +2.22], p=0.260 | +2.58 [-6.96, +12.11], p=0.571 |
| `Pathway_CrossGateNoSA_vs_Omic_mRNA_only` | -0.18 [-2.82, +2.46], p=0.885 | +0.44 [-1.54, +2.42], p=0.640 | +1.44 [-4.11, +6.99], p=0.586 |
