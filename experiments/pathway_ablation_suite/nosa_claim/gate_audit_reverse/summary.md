# NoSA Reverse — BRCA Gate Audit

Protocol: `pw_bn_pathformer_res_all3`, order Reverse `Proteomics → mRNA → CNV`,  
`use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`,  
`use_original_for_proteomics=True`, seed=42.  
Retrain each fold to p0_p2 `chosen_epoch`; F1 = **90.00%** (khớp suite `nosa_reverse`).

`out = g · enhanced + (1 − g) · original`. `g > 0.5` là trọng số trên token đã qua cross-attention.  
Cạnh sau (`mRNA → CNV`) đọc mRNA gốc, không đọc mRNA đã qua gate.

## Cross-gate values (patient-level means, N=511)

| Gate | mean | within-patient IQR | range (mean min–max) | frac > 0.5 | KW p (subtype) |
|---|---:|---:|---|---:|---:|
| **mRNA** (`Proteomics→mRNA`) | **0.726** | 0.241 | [0.232, 0.957] | **85.4%** | 9.69e-65 |
| **CNV** (`mRNA→CNV`) | **0.763** | 0.169 | [0.246, 0.963] | **92.4%** | 1.06e-02 |

Subtype means (`Proteomics→mRNA`): LumA 0.772, LumB 0.736, Basal 0.658, HER2 0.640.  
Subtype means (`mRNA→CNV`): LumB 0.782, LumA 0.760, Basal 0.756, HER2 0.754.

## vs NoSA Bio (cùng stack, khác thứ tự)

| Gate | NoSA Reverse | NoSA Bio |
|---|---:|---:|
| Hop 1 mean | 0.726 (`Prot→mRNA`) | 0.675 (`CNV→mRNA`) |
| Hop 2 mean | 0.763 (`mRNA→CNV`) | 0.611 (`mRNA→Prot`) |
| Hop 1 frac>0.5 | 85.4% | 83.5% |
| Hop 2 frac>0.5 | 92.4% | 78.2% |

**Kết luận:** trên NoSA Reverse, cả hai cross-gate thiên về mở tín hiệu cross (~0.73–0.76), mạnh hơn NoSA Bio (~0.61–0.68). Cạnh vào CNV mở đều giữa subtype; cạnh vào mRNA tách Luminal (0.74–0.77) khỏi Basal/HER2 (0.64–0.66), nhưng cả bốn subtype vẫn trên 0.5.

Files: `gate_audit_summary.json`, `brca_gate_coord_stats.csv`, `ckpts/fold_*.pt`.
