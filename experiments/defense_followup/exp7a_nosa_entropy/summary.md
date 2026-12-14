# Exp 7a remaster — NoSA cross-attention entropy (BRCA)

Stack: `OmicToTokens 256×32`, ordered cross+gate, `use_self_attention=False` / `use_self_gate=False` / `use_pos_embed=False`.

Retrain to ablation `no_self_attn` chosen epochs: `[14, 14, 26, 10, 14]`.

Retrain F1: **88.23 ± 2.20%** (ablation reference 88.71 ± 1.83%).

## Cross-attention normalized entropy ($H(A)/\log 256$)

| Edge | NoSA (this run) | SA Exp7a | Δ (NoSA − SA) |
|---|---:|---:|---:|
| CNV → mRNA | **0.9871 ± 0.0022** | 0.9802 | +0.0069 |
| mRNA → Proteomics | **0.9935 ± 0.0008** | 0.9854 | +0.0081 |

Raw JSON: `experiments/defense_followup/exp7a_nosa_entropy/exp7a_nosa_token_entropy.json`
Checkpoints: `experiments/defense_followup/exp7a_nosa_entropy/ckpts`

