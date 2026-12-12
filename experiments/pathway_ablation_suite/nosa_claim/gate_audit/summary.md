# NoSA Bio — BRCA Gate Audit

Protocol: `pw_bn_pathformer_res_all3`, order Bio `CNV → mRNA → Proteomics`,  
`use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`, seed=42.  
Retrain each fold to suite `chosen_epoch`; F1 = **89.58%** (khớp suite `no_self_attn`).

## Cross-gate values (patient-level means, N=511)

| Gate | mean | within-patient IQR | range (mean min–max) | frac > 0.5 | KW p (subtype) |
|---|---:|---:|---|---:|---:|
| **mRNA** (`CNV→mRNA`) | **0.675** | 0.238 | [0.212, 0.934] | **83.5%** | 8.86e-67 |
| **Proteomics** (`mRNA→Prot`) | **0.611** | 0.193 | [0.266, 0.913] | **78.2%** | 3.85e-06 |

Subtype means (mRNA): LumA 0.700, LumB 0.683, Basal 0.649, HER2 0.598.

## vs Full dense exp2b (reference only — khác stack)

| Gate | NoSA Bio pathway | Full dense (exp2b) |
|---|---:|---:|
| mRNA mean | 0.675 | 0.502 |
| Proteomics mean | 0.611 | 0.521 |
| mRNA frac>0.5 | 83.5% | 50.3% |

**Kết luận:** trên NoSA Bio, cross-gate **không kẹt ~0.5** — thiên về mở tín hiệu cross (~0.61–0.68), phân tán theo tọa độ rõ (IQR ~0.19–0.24).

Files: `gate_audit_summary.json`, `brca_gate_coord_stats.csv`, `ckpts/fold_*.pt`.
