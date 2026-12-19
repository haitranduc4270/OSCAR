# Pathway NoSA Claim Suite

Protocol: `pw_bn_pathformer_res_all3`, matched nested 5-fold, seed=42.  
NoSA = Cross+Gate, `use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`.

## Table 1 — NoSA orders / all2all / learned / star (Macro-F1 %)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc | Source |
|---|---|---|---|---:|---:|---|
| **NoSA Bio** | 89.58 | 96.16 | 91.16 | **92.30** | **93.28** | imported (suite `no_self_attn`) |
| NoSA Reverse | 90.00 | 96.16 | 88.61 | 91.59 | 92.75 | imported (p0_p2) |
| NoSA Mixed | 88.47±3.02 | 96.16±1.44 | 90.60±3.17 | 91.74 | 92.87 | trained |
| NoSA mRNA → Prot → CNV | 88.58±3.35 | 96.61±1.29 | 89.57±2.81 | 91.59 | 92.87 | trained |
| NoSA mRNA-out star | 89.37±3.08 | 95.58±2.08 | 89.91±3.67 | 91.62 | 92.52 | trained |
| NoSA learned_budget2_dag | 89.18±3.40 | 95.73±1.88 | 89.47±4.03 | 91.46 | 92.49 | trained |
| NoSA Prot → CNV → mRNA | 87.89±1.86 | 96.02±1.28 | 89.41±2.31 | 91.11 | 92.46 | trained |
| NoSA all2all (6 edges) | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | 92.57 | trained |
| NoSA all2all_norm_fixed | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | 92.57 | trained |
| NoSA all2all, Proposed convex gate *(matched rule)* | 87.66±2.22 | 96.31±1.32 | 88.88±3.17 | 90.95 | 92.13 | trained |
| NoSA Bio via convex_mean path *(code-path control)* | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | 92.30 | 93.28 | trained |
| NoSA CNV → Prot → mRNA | 87.43±4.39 | 96.46±1.43 | 89.01±3.40 | 90.97 | 92.42 | trained |
| NoSA learned_edge_free | 87.79±2.09 | 95.58±2.03 | 88.56±4.00 | 90.64 | 92.03 | trained |

## Table 2 — 2-edge claim (NoSA Avg F1)

- Best 2-edge = **NoSA Bio 92.30**
- Reverse = 91.59; mRNA-out star = 91.62
- all2all = **91.13** → Δ (Bio − all2all) = **+1.17**
- learned_free / budget2 = 90.64 / 91.46 → Bio vẫn hơn (+1.66 / +0.84)

- all2all **cùng update rule với Proposed** (gate lồi, mean qua cạnh vào) = **90.95** → Δ (Bio − all2all matched) = **+1.35** F1 / +1.15 Acc; fold-level Bio thắng 8 / thua 2 / hòa 5. Chi tiết: [`docs/ablation_study/ALL2ALL_MATCHED_UPDATE_RULE.md`](../../../docs/ablation_study/ALL2ALL_MATCHED_UPDATE_RULE.md).

**Kết luận:** đồ thị **2 cạnh Bio (hoặc Reverse)** tốt hơn **6 cạnh all-to-all** và tốt hơn learned-edge trên stack pathway NoSA.

### Cơ chế (homogenization follow-up)

Pathway NoSA BRCA probe + encoder-freeze ([`docs/ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md`](../../../docs/ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md)):

- All2all **cào phẳng xuyên omic** mạnh hơn 2 cạnh (CKA mRNA–CNV trên $F$: ~0.87 vs ~0.47 end-to-end; Δ(F−Z) CKA +0.33 vs +0.01 khi khóa encoder / cùng $Z$).
- **Không** ủng hộ pha loãng probe mRNA; Softmax entropy phẳng **không** giải thích lợi thế 2 cạnh.
- Cách nói: *đồ thị thưa 2 cạnh hạn chế homogenization so với 6 cạnh*, đi cùng F1 cao hơn — không khẳng định mọi thứ tự Bio đều tối ưu tuyệt đối.

## Table 3 — Full vs NoSA (drop-self)

| Pair | NoSA Avg F1 | Full Avg F1 | Δ (NoSA−Full) |
|---|---:|---:|---:|
| Bio | 92.30 | 91.52 | **+0.78** |
| Reverse | 91.59 | 91.94 | −0.35 |
| all2all | 91.13 | 90.03 | +1.10 |
| learned_free | 90.64 | 90.49 | +0.16 |
| learned_budget2 | 91.46 | 91.34 | +0.12 |

## Gate direction (BRCA, seed 42)

`g > 0.5` lấy token đã qua cross-attention. Cả Bio và Reverse đều mở về phía cross.

| Order | Hop 1 | Hop 2 | BRCA F1 |
|---|---|---|---:|
| Bio `CNV → mRNA → Prot` | mRNA **0.675** (83.5% > 0.5) | Prot **0.611** (78.2% > 0.5) | 89.58 |
| Reverse `Prot → mRNA → CNV` | mRNA **0.726** (85.4% > 0.5) | CNV **0.763** (92.4% > 0.5) | 90.00 |

Reverse mở mạnh hơn Bio. Cạnh `Proteomics→mRNA` tách subtype (LumA 0.772, LumB 0.736, Basal 0.658, HER2 0.640); cạnh `mRNA→CNV` nằm sát nhau (0.754–0.782). Chi tiết: [`gate_audit/summary.md`](gate_audit/summary.md), [`gate_audit_reverse/summary.md`](gate_audit_reverse/summary.md).

## Recommendation

1. **Proposed pathway:** Cross+Gate, **không self-attention**, order **Bio** (`CNV → mRNA → Proteomics`).
2. **2-edge claim:** supported (Bio 92.30 vs all2all 91.13, +1.17; Reverse và mRNA-star cũng hơn all2all).
3. **Bỏ self khỏi proposed pathway:** yes — NoSA ≥ Full trên Bio / all2all / learned; chỉ Reverse Full nhỉnh nhẹ. Giữ Full làm ablation.
