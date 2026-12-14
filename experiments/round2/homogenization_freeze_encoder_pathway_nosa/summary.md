# Encoder-freeze wiring probe — Pathway NoSA (BRCA)

Encoders frozen from Pathway NoSA Bio **chain** ckpts; Stage-2 + classifier
retrained per wiring (`chain` / `chain_norm` / `all2all`). Same $Z$ across wirings.
Nested budget: `60` epochs, seed=42.

## Macro-F1 (test)

| chain | chain_norm | all2all |
|---|---|---|
| 86.8±3.2 | 72.8±1.8 | 76.7±3.3 |

## Homogenization on $F$ (shared Z)

| Metric | chain | chain_norm | all2all |
|---|---:|---:|---:|
| $F$ mRNA off-diag cos | 0.93±0.00 | 0.94±0.00 | 0.95±0.00 |
| $F$ mRNA erank (centered) | 31.23±0.03 | 31.08±0.01 | 30.78±0.02 |
| $\|F-Z\|/\|Z\|$ mRNA | 0.21±0.01 | 0.41±0.01 | 0.61±0.03 |
| CKA flat mRNA–CNV on $F$ | 0.45±0.08 | 0.47±0.08 | 0.77±0.07 |
| CKA flat CNV–Prot on $F$ | 0.40±0.10 | 0.41±0.10 | 0.77±0.07 |
| Probe flat $F$ mRNA | 89.9±2.3 | 90.7±3.6 | 89.6±3.4 |

## Δ(F − Z) under frozen chain encoders (same Z)

| Metric | chain Δ | chain_norm Δ | all2all Δ |
|---|---:|---:|---:|
| mRNA off-diag cos | +0.0141 | +0.0235 | +0.0301 |
| mRNA erank (centered) | -0.0464 | -0.1885 | -0.4906 |
| mRNA erank (uncentered) | -1.0646 | -1.9379 | -2.7411 |
| CKA flat mRNA–CNV | +0.0129 | +0.0330 | +0.3259 |
| Probe flat mRNA | +0.0052 | +0.0133 | +0.0025 |

**Verdict:** dưới **cùng $Z$**, 2 cạnh vẫn homogenize **rất nhẹ** (CKA Δ +0.013,
erank Δ −0.05), còn all2all homogenize **mạnh hơn rõ** (CKA Δ **+0.326**, erank Δ
**−0.49**, $F$-CKA 0.77 vs 0.45). Topology (không phải encoder co-adapt) giải thích
phần lớn khoảng cách “cào phẳng”. Probe mRNA gần như không tụt ở cả hai → không
ủng hộ pha loãng mRNA.

Raw: `experiments/round2/homogenization_freeze_encoder_pathway_nosa/results.json`

