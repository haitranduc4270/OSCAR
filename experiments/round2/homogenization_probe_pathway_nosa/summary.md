# Homogenization probe — Pathway residual NoSA (BRCA)

Tokenizer: `pw_bn_pathformer_res_all3` (Pathformer + unmapped residual).
Stack: Cross+Gate, **no self-attention**, Bio order / all2all wiring.
Tokens: `T=256/256/16`, `M=32`.

## Macro-F1 (test)

| chain | chain_norm | all2all |
|---|---|---|
| 89.6±3.1 | 88.7±3.2 | 87.6±1.6 |

## Homogenization markers on $F$

| Metric | chain | chain_norm | all2all |
|---|---:|---:|---:|
| $F$ mRNA off-diag cos | 0.96±0.00 | 0.94±0.00 | 0.96±0.01 |
| $F$ mRNA erank (centered) | 31.14±0.04 | 30.44±0.09 | 30.08±0.05 |
| $F$ mRNA erank (uncentered) | 11.81±0.30 | 12.97±0.38 | 11.32±1.42 |
| $\|F-Z\|/\|Z\|$ mRNA | 0.49±0.02 | 0.66±0.01 | 1.43±0.04 |
| CKA flat mRNA–CNV on $F$ | 0.47±0.07 | 0.50±0.03 | 0.87±0.02 |
| CKA flat CNV–Prot on $F$ | 0.42±0.10 | 0.38±0.06 | 0.89±0.04 |
| Probe flat $F$ mRNA | 90.9±3.3 | 88.3±2.4 | 89.3±3.2 |
| Probe flat $F$ Proteomics | 87.7±2.4 | 90.3±3.5 | 86.4±2.9 |

## Comparative Δ(F − Z): does 2-edge also flatten?

Looking only at absolute $F$ can mislead (e.g. off-diag cos already ~0.95 for all models). Compare **within-model Stage-2 change** Δ = mean($F$) − mean($Z$):

| Metric | chain Δ(F−Z) | chain_norm Δ(F−Z) | all2all Δ(F−Z) |
|---|---:|---:|---:|
| mRNA off-diag cos | +0.037 | +0.067 | **+0.132** |
| mRNA erank (centered) | −0.13 | −0.45 | **−1.10** |
| mRNA erank (uncentered) | −3.33 | −4.62 | **−8.53** |
| CKA flat mRNA–CNV | +0.025 | +0.099 | **+0.443** |
| Probe flat mRNA | +0.016 | −0.022 | +0.001 |

**Reading:** 2-edge **does** homogenize mildly after Stage 2, but **much less** than all2all. The clearest gap is cross-omic CKA (+0.03 vs +0.44). Caveat: $Z$ baselines differ across independently trained models (chain $Z$ offcos≈0.92 vs all2all≈0.82), so a freeze-encoder follow-up isolates wiring under the **same** $Z$.

Raw: `experiments/round2/homogenization_probe_pathway_nosa/results.json`

