# Baseline single-assay (their encoders)

Protocol: matched nested 5-fold, seed 42, max 120 epochs.
Each baseline sees one assay. MoGCN / DeepMoIC use the single-view affinity graph (SNF kernel, k=20) because cross-view SNF is undefined for one view.
3-omic numbers are the previously reported matched runs. Pathway rows are P0 (`pw_bn_pathformer_res_all3`).

## Macro-F1 (%, mean ± std)

| Method | Assay | BRCA | LUNG | COADREAD | Avg F1 | Their 3-omic Avg | Δ vs their 3-omic | Our pathway same assay |
|---|---|---|---|---|---:|---:|---:|---:|
| Pathway (ours) | mRNA | 88.71 | 95.73 | 88.44 | 90.96 | — | — | 90.96 |
| MoXGATE | mRNA | 89.15±3.28 | 95.43±1.09 | 91.58±1.85 | 92.05 | 89.29 | +2.76 | 90.96 |
| moBRCA-net | mRNA | 80.05±2.84 | 94.39±0.61 | 77.11±3.40 | 83.85 | 86.36 | -2.51 | 90.96 |
| MoGCN | mRNA | 58.79±15.04 | 89.09±4.49 | 60.14±17.71 | 69.34 | 86.59 | -17.25 | 90.96 |
| DeepMoIC | mRNA | 60.98±22.56 | 91.01±4.75 | 62.98±17.80 | 71.66 | 85.02 | -13.36 | 90.96 |
| MOGONET | mRNA | 19.98±0.64 | 93.48±1.73 | 31.48±1.54 | 48.31 | 86.46 | -38.15 | 90.96 |
| | | | | | | | | |
| Pathway (ours) | CNV | 54.03 | 76.49 | 38.04 | 56.18 | — | — | 56.18 |
| MoXGATE | CNV | 56.91±3.45 | 75.02±4.51 | 35.74±5.48 | 55.89 | 89.29 | -33.40 | 56.18 |
| moBRCA-net | CNV | 45.94±2.84 | 67.35±5.94 | 26.88±3.99 | 46.72 | 86.36 | -39.64 | 56.18 |
| MoGCN | CNV | 39.77±2.56 | 64.75±6.24 | 25.49±7.41 | 43.34 | 86.59 | -43.25 | 56.18 |
| DeepMoIC | CNV | 41.20±5.63 | 63.56±7.92 | 25.90±6.69 | 43.55 | 85.02 | -41.47 | 56.18 |
| MOGONET | CNV | 16.34±0.10 | 32.14±0.13 | 16.74±4.05 | 21.74 | 86.46 | -64.72 | 56.18 |
| | | | | | | | | |
| Pathway (ours) | RPPA | 80.69 | 90.16 | 62.03 | 77.62 | — | — | 77.62 |
| MoXGATE | RPPA | 78.04±4.24 | 87.01±2.96 | 59.05±4.45 | 74.70 | 89.29 | -14.59 | 77.62 |
| moBRCA-net | RPPA | 77.31±3.51 | 90.54±2.03 | 53.08±3.65 | 73.64 | 86.36 | -12.72 | 77.62 |
| MoGCN | RPPA | 78.46±4.91 | 73.82±5.65 | 58.51±6.42 | 70.26 | 86.59 | -16.33 | 77.62 |
| DeepMoIC | RPPA | 79.13±5.04 | 78.94±5.70 | 55.76±9.57 | 71.28 | 85.02 | -13.74 | 77.62 |
| MOGONET | RPPA | 38.75±0.81 | 83.67±4.90 | 26.04±2.62 | 49.48 | 86.46 | -36.98 | 77.62 |
| | | | | | | | | |

## Accuracy (%, mean ± std)

| Method | Assay | BRCA | LUNG | COADREAD | Avg Acc |
|---|---|---|---|---|---:|
| MoXGATE | mRNA | 90.99±2.67 | 95.46±1.07 | 92.80±2.63 | 93.08 |
| moBRCA-net | mRNA | 83.37±2.22 | 94.43±0.59 | 81.54±2.57 | 86.44 |
| MoGCN | mRNA | 67.88±18.56 | 89.16±4.45 | 73.89±11.43 | 76.98 |
| DeepMoIC | mRNA | 73.17±12.45 | 91.06±4.70 | 75.25±11.62 | 79.83 |
| MOGONET | mRNA | 48.53±0.44 | 93.55±1.68 | 49.57±2.73 | 63.88 |
| MoXGATE | CNV | 65.76±2.88 | 75.65±4.54 | 41.88±3.76 | 61.10 |
| moBRCA-net | CNV | 58.52±3.54 | 68.91±5.01 | 42.31±7.48 | 56.58 |
| MoGCN | CNV | 61.06±2.41 | 66.57±5.55 | 42.80±3.78 | 56.81 |
| DeepMoIC | CNV | 60.28±4.69 | 65.54±6.48 | 42.35±2.34 | 56.06 |
| MOGONET | CNV | 48.53±0.44 | 47.36±0.28 | 32.85±5.96 | 42.91 |
| MoXGATE | RPPA | 82.19±3.15 | 87.09±2.95 | 60.83±5.61 | 76.70 |
| moBRCA-net | RPPA | 80.82±2.54 | 90.61±2.01 | 54.97±3.86 | 75.47 |
| MoGCN | RPPA | 81.02±4.00 | 74.20±5.78 | 61.72±6.56 | 72.31 |
| DeepMoIC | RPPA | 82.19±4.00 | 79.33±5.36 | 61.28±8.02 | 74.27 |
| MOGONET | RPPA | 67.13±1.21 | 83.71±4.88 | 44.13±4.46 | 64.99 |

Proposed pathway 3-omic Avg F1 (reference): **92.30%**.

