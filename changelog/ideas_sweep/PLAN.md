# OSCAR-v2 ideas sweep — ~25 phương án

**Baseline:** OSCAR-v2 trunk `encode → modSA → joint MHA → modality weights → CE` (F1≈0.900).  
**Protocol:** BRCA matched 5-fold (giống ablation).  
**Mục tiêu:** tìm fusion / prior / pool / loss khác trunk mà **không** quay lại cascade+CLS overstack.

## Research anchors (tóm tắt)

| Nguồn | Ý lấy vào sweep |
|-------|-----------------|
| MoXGATE (arXiv:2506.06980) | modSA + joint + weights; Focal; modality balance |
| GMU (Arevalo 2017) | gate nhân theo sample giữa modalities |
| LMF (Liu 2018) | low-rank tensor / multiplicative fusion |
| CALT-GNN / MAEA (2025–26) | cross-attn có hướng (source→target mRNA); long-tail / experts |
| HFGPI / hierarchical fusion | gene→protein hierarchy → progressive fuse mềm |
| GONet gated fusion | adaptive gate giữa nhánh |
| Review multi-omics fusion | early/mid/late; tránh modality imbalance |

Không implement full GNN/pathway graph trong sweep này (cần graph build riêng) — để phase 2 nếu mid-fusion thắng.

## Registry (25)

### A. Pool / fusion thay joint+weights
1. `baseline` — trunk sạch  
2. `mean_pool` — joint rồi mean (bỏ learnable w)  
3. `attn_pool` — learnable query pool thay softmax-w  
4. `concat_mlp` — concat 3 latent → MLP (skip joint)  
5. `gmu` — Gated Multimodal Unit trên 3 latent  
6. `lmf_r4` — Low-rank Multimodal Fusion rank 4  
7. `lmf_r8` — LMF rank 8  
8. `bilinear` — tổng pairwise bilinear + linear  

### B. Cross / hierarchy mềm (không CLS stack)
9. `mrna_query` — mRNA Q, CNV+Prot KV (1 cross) rồi pool  
10. `progressive` — fuse(CNV,mRNA) rồi fuse(.,Prot)  
11. `ordered_bias` — attn bias bio (đã thử)  
12. `soft_gate` — α·ordered residual (đã thử)  
13. `dual_path` — 0.5·joint + 0.5·ordered_message → weights  

### C. Depth / vị trí modSA
14. `no_modsa` — bỏ modality SA  
15. `modsa_after` — joint trước, modSA sau (trên token)  
16. `joint_2layer` — 2 block joint  
17. `shared_modsa` — 1 SA dùng chung 3 omic  

### D. Weighting / regularization / loss
18. `sample_gates` — gate w phụ thuộc input (GMU-style pool)  
19. `entropy_w` — khuyến khích weights không collapse  
20. `balance_w` — push w → uniform (MoXGATE λ)  
21. `focal` — Focal γ=2  
22. `label_smooth` — CE label smoothing 0.1  

### E. Ensemble-ish / late
23. `moe_experts` — 3 expert head + gate  
24. `poe_logits` — product-of-experts trên logits 3 omic  
25. `skip_fuse` — concat[fused, mean(latents)] → classifier  

## Tiêu chí thắng
- Mean F1 > baseline và Δ ổn định (không chỉ 1 fold)  
- Ưu tiên đơn giản, không overstack  
- Soft order chỉ “thú vị” nếu ≥ baseline  

## Output
`lightning_logs/brca_v2_ideas/{progress.json,report.json,REPORT.md}`
