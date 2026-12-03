# Defense Follow-Up Experiments — Unified Summary

Reference: **TokenOSCAR (256x32)** — BRCA `89.93 ± 2.15%`, LUNG `97.34 ± 1.30%`, COADREAD `89.26 ± 2.55%`, Avg F1 `92.18%`.

## Exp 1: Single-Omic, Classical Linear & BRCA PAM50-Removed (Q6)
| Model | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 |
|---|---|---|---|---|
| `mRNA_only_mlp` | 88.65 ± 2.95% | 95.43 ± 1.63% | 88.31 ± 4.98% | 90.80% |
| `mRNA_only_transformer` | 89.10 ± 2.03% | 95.87 ± 1.00% | 89.20 ± 4.53% | 91.39% |
| `CNV_only_mlp` | 55.22 ± 5.27% | 76.37 ± 2.82% | 33.90 ± 5.32% | 55.17% |
| `Proteomics_only_mlp` | 79.31 ± 5.12% | 89.40 ± 2.23% | 60.36 ± 5.43% | 76.36% |
| `logreg_mRNA_only` | 87.95 ± 3.29% | 96.02 ± 1.37% | 90.44 ± 2.48% | 91.47% |
| `logreg_concat_3omics` | 85.28 ± 3.45% | 96.17 ± 1.27% | 89.90 ± 1.79% | 90.45% |
| `linearsvc_mRNA_only` | 83.60 ± 2.96% | 96.31 ± 0.95% | 87.27 ± 3.68% | 89.06% |
| `linearsvc_concat_3omics` | 80.67 ± 1.70% | 96.61 ± 1.11% | 87.20 ± 4.70% | 88.16% |

**BRCA PAM50-removed (50 genes removed from mRNA):**
- `mRNA_only_mlp`: F1 = 87.57 ± 1.76%, Acc = 89.24 ± 1.52%
- `TokenOSCAR_3omics`: F1 = 88.02 ± 3.84%, Acc = 90.03 ± 2.62%

## Exp 2a & Exp 3: Fixed Gate Controls & Architectural Wiring (Q3, Q4, Q15)
| Variant | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 |
|---|---|---|---|---|
| `fixed_gate_0.5` | 88.70 ± 2.20% | 96.61 ± 1.00% | 87.31 ± 5.89% | 90.87% |
| `fixed_gate_1.0` | 89.72 ± 2.63% | 95.44 ± 1.41% | 89.31 ± 5.85% | 91.49% |
| `chained_FT` | 89.67 ± 3.20% | 96.62 ± 1.00% | 87.81 ± 3.91% | 91.36% |
| `unrestricted_all2all` | 90.42 ± 2.58% | 96.91 ± 1.27% | 86.78 ± 4.65% | 91.37% |

## Exp 2b: BRCA Gate Distribution & Variance Audit (Q3)
- **Proteomics**: mean=0.5209, within-patient coord std=0.0705, IQR=0.0924, range=[0.329, 0.760], frac>0.5=60.24%, Kruskal-Wallis p=1.11e-68
- **mRNA**: mean=0.5022, within-patient coord std=0.0418, IQR=0.0567, range=[0.365, 0.650], frac>0.5=50.30%, Kruskal-Wallis p=1.19e-23
- **self**: mean=0.7711, within-patient coord std=0.1206, IQR=0.1665, range=[0.389, 0.978], frac>0.5=96.26%, Kruskal-Wallis p=4.31e-23

## Exp 4: 5-Fold OOF Confusion Matrices (Q16)
- **BRCA** (N=511): Fold F1=89.93 ± 2.15%, OOF F1=89.88%, OOF Acc=91.39% — `exp4_confusion_matrices/cm_brca.png`
- **LUNG** (N=682): Fold F1=97.34 ± 1.30%, OOF F1=97.35%, OOF Acc=97.36% — `exp4_confusion_matrices/cm_lung.png`
- **COADREAD** (N=222): Fold F1=89.26 ± 2.55%, OOF F1=89.52%, OOF Acc=90.99% — `exp4_confusion_matrices/cm_coadread.png`

## Exp 5: 3-Seed Stability (Seeds 42, 123, 2024) & Nadeau-Bengio Tests (Q8)
| Variant | BRCA (15 folds) | LUNG (15 folds) | COADREAD (15 folds) | 3-Cohort Avg |
|---|---|---|---|---|
| `TokenOSCAR` | 89.84 ± 2.95% | 96.66 ± 1.52% | 89.00 ± 4.13% | 91.83% |
| `Concat` | 87.01 ± 2.89% | 95.73 ± 1.59% | 88.93 ± 4.46% | 90.56% |
| `Reverse` | 89.62 ± 3.24% | 96.32 ± 1.32% | 89.37 ± 4.03% | 91.77% |
| `mRNA_only` | 88.78 ± 2.51% | 95.68 ± 1.51% | 86.77 ± 5.29% | 90.41% |

**Nadeau-Bengio corrected paired t-tests (TokenOSCAR vs reference, 15 paired folds):**
- BRCA `TokenOSCAR_vs_Concat`: delta=+2.83%, t=1.51, p=0.1539 (95% CI [-1.20%, +6.86%])
- BRCA `TokenOSCAR_vs_Reverse`: delta=+0.22%, t=0.15, p=0.8808 (95% CI [-2.85%, +3.29%])
- BRCA `TokenOSCAR_vs_mRNA_only`: delta=+1.06%, t=1.06, p=0.3075 (95% CI [-1.09%, +3.22%])
- LUNG `TokenOSCAR_vs_Concat`: delta=+0.93%, t=1.01, p=0.3298 (95% CI [-1.05%, +2.91%])
- LUNG `TokenOSCAR_vs_Reverse`: delta=+0.34%, t=0.36, p=0.7218 (95% CI [-1.68%, +2.36%])
- LUNG `TokenOSCAR_vs_mRNA_only`: delta=+0.98%, t=0.92, p=0.3717 (95% CI [-1.30%, +3.25%])
- COADREAD `TokenOSCAR_vs_Concat`: delta=+0.07%, t=0.02, p=0.9814 (95% CI [-6.20%, +6.34%])
- COADREAD `TokenOSCAR_vs_Reverse`: delta=-0.37%, t=-0.19, p=0.8498 (95% CI [-4.47%, +3.73%])
- COADREAD `TokenOSCAR_vs_mRNA_only`: delta=+2.23%, t=0.59, p=0.5627 (95% CI [-5.84%, +10.30%])

## Exp 6: BRCA XAI Comparison, Adebayo Check & Signed LumA Hallmarks (Q10, Q12)
- **CNV**: Spearman(Van, IG)=0.425, Spearman(IxG, IG)=0.998, Top20-Overlap(IxG, IG)=95.0%
- **Proteomics**: Spearman(Van, IG)=0.742, Spearman(IxG, IG)=0.945, Top20-Overlap(IxG, IG)=85.8%
- **mRNA**: Spearman(Van, IG)=0.764, Spearman(IxG, IG)=0.999, Top20-Overlap(IxG, IG)=96.2%
- **LumA down-regulated top-IG MSigDB Hallmarks (FDR < 0.05):** 3 terms — HALLMARK_E2F_TARGETS (q=1.50e-13), HALLMARK_G2M_CHECKPOINT (q=1.29e-08), HALLMARK_MITOTIC_SPINDLE (q=2.55e-05)
