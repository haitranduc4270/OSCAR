# Foreign-style cross baselines (same pathway tokenizer)

Tokenizer fixed: `pw_bn_pathformer_res_all3`. Protocol: matched nested 5-fold, seed=42.

## Macro-F1 (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed Bio 2-edge Cross+Gate | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | 92.30 | +0.00 |
| ViLBERT-style co-attn (bidir Bio pairs, 4 edges) | 88.75±3.03 | 95.58±1.80 | 87.25±4.32 | 90.53 | -1.77 |
| Flamingo/ED-style: mRNA queries concat(CNV, Prot) | 87.34±3.53 | 95.73±2.00 | 88.32±2.37 | 90.46 | -1.84 |
| Pathway+residual → MoXGATE joint MHA (Q=K=V on 3 pools) | 87.00±3.40 | 96.17±1.27 | 82.64±7.85 | 88.60 | -3.70 |
| Concat (no cross) [suite ref] | 86.08±1.18 | 96.46±1.27 | 87.98±3.27 | 90.17 | -2.13 |
| Internal all2all 6-edge [suite ref] | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | -1.17 |

## Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed Bio 2-edge Cross+Gate | 91.78±2.20 | 96.19±1.42 | 91.88±1.84 | 93.28 | +0.00 |
| ViLBERT-style co-attn (bidir Bio pairs, 4 edges) | 90.80±2.02 | 95.60±1.79 | 89.63±1.88 | 92.01 | -1.27 |
| Flamingo/ED-style: mRNA queries concat(CNV, Prot) | 90.22±2.22 | 95.75±1.98 | 89.65±2.26 | 91.87 | -1.41 |
| Pathway+residual → MoXGATE joint MHA (Q=K=V on 3 pools) | 89.43±2.65 | 96.19±1.26 | 85.17±6.33 | 90.27 | -3.02 |
| Concat (no cross) [suite ref] | 89.43±1.42 | 96.48±1.26 | 89.63±2.35 | 91.85 | -1.43 |
| Internal all2all 6-edge [suite ref] | 90.22±1.07 | 95.60±1.90 | 91.88±2.33 | 92.57 | -0.72 |

## Combined (F1 / Acc per cohort)

| Variant | BRCA F1 | BRCA Acc | LUNG F1 | LUNG Acc | COADREAD F1 | COADREAD Acc | Avg F1 | Avg Acc |
|---|---|---|---|---|---|---|---:|---:|
| Proposed Bio 2-edge Cross+Gate | 89.58±3.12 | 91.78±2.20 | 96.16±1.44 | 96.19±1.42 | 91.16±3.01 | 91.88±1.84 | 92.30 | 93.28 |
| ViLBERT-style co-attn (bidir Bio pairs, 4 edges) | 88.75±3.03 | 90.80±2.02 | 95.58±1.80 | 95.60±1.79 | 87.25±4.32 | 89.63±1.88 | 90.53 | 92.01 |
| Flamingo/ED-style: mRNA queries concat(CNV, Prot) | 87.34±3.53 | 90.22±2.22 | 95.73±2.00 | 95.75±1.98 | 88.32±2.37 | 89.65±2.26 | 90.46 | 91.87 |
| Pathway+residual → MoXGATE joint MHA (Q=K=V on 3 pools) | 87.00±3.40 | 89.43±2.65 | 96.17±1.27 | 96.19±1.26 | 82.64±7.85 | 85.17±6.33 | 88.60 | 90.27 |
| Concat (no cross) [suite ref] | 86.08±1.18 | 89.43±1.42 | 96.46±1.27 | 96.48±1.26 | 87.98±3.27 | 89.63±2.35 | 90.17 | 91.85 |
| Internal all2all 6-edge [suite ref] | 87.58±1.58 | 90.22±1.07 | 95.58±1.92 | 95.60±1.90 | 90.22±4.60 | 91.88±2.33 | 91.13 | 92.57 |
