# Hallmark tokens and ViT chunks on the proposed NoSA stack

Fusion locked to proposed: Bio two-edge cross-attention, token-wise gating,
`use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`.
Tokenizer geometry matches the Table 5.9 source runs (Exp 10 `pw_tok_hallmark`,
Exp 7 `feature_chunk_64x32`), including RPPA as `OmicToTokens` T=50 for Hallmark.
Protocol: matched nested 5-fold, seed 42.

Proposed NoSA Bio reference: **92.30%** F1 / **93.28%** Acc.

## Macro-F1 (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed | PDF Avg F1 (with SA) |
|---|---|---|---|---:|---:|---:|
| Proposed NoSA Bio (suite ref) | 89.58 | 96.16 | 91.16 | 92.30 | 0.00 | — |
| Hallmark tokens (P=50, NoSA) | 84.00±4.21 | 98.38±0.73 | 78.41±4.58 | 86.93 | -5.37 | 88.06 |
| ViT-style chunks 64×32 (NoSA) | 77.62±3.77 | 93.67±1.90 | 82.96±3.76 | 84.75 | -7.55 | 84.63 |

## Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---:|---:|
| Proposed NoSA Bio (suite ref) | 91.78 | 96.19 | 91.88 | 93.28 | 0.00 |
| Hallmark tokens (P=50, NoSA) | 86.89±2.95 | 98.39±0.72 | 82.43±3.27 | 89.24 | -4.04 |
| ViT-style chunks 64×32 (NoSA) | 83.77±3.23 | 93.70±1.89 | 84.23±3.81 | 87.23 | -6.05 |
