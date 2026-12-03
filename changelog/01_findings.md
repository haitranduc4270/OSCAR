# Findings → quyết định OSCAR-v2

Protocol: BRCA matched 5-fold (outer pre-split, inner 20% val, first-max val macro-F1, retrain, test 1 lần/fold).  
Thống kê chính: paired mean Δ + **95% CI** (n=5; CI chứa 0 → chưa claim outperform chắc). Chi tiết: `03_stats_note.md`, `archive/results/`.

## Baseline

| Model | F1 macro |
|-------|----------|
| OSCAR full (cascade+gate+CLS, CE) | 0.870 ± 0.034 |
| MoXGATE (Focal) | 0.893 ± 0.033 |
| Clean trunk / `moxgate_ce` / `modsa_symmetric` | **0.900 ± 0.036** |
| OSCAR-v2 (cùng trunk) | **0.900 ± 0.036** (trùng fold-wise) |

## Kết luận thiết kế

1. **Overstack**: cascade có hướng + CLS xếp nối tiếp dư trên BRCA. Bỏ một tầng → mean F1 ↑ ~+0.016; gắn cascade+CLS vào MoXGATE → tụt về ~OSCAR.
2. **Không phải Focal**: `oscar_focal` Δ≈+0.006; CE còn nhỉnh Focal một chút trên trunk sạch.
3. **Không đủ chỉ đổi joint** trên encoder OSCAR (`oscar_joint` ≈ oscar).
4. **Trunk sạch thắng mean**: `modSA → joint MHA → modality weights + CE`.
5. **Order mềm** (bias / soft gate) ≈ clean; **causal cứng** mean xấu hơn.

## OSCAR-v2 đã làm gì

- **Bỏ hẳn**: cascade, gated fusion, CLS Transformer.
- **Thêm cố định**: modality SA, joint MHA, learnable modality weights, CE.
- **Không** giữ flag bật/tắt cho các khối đã bỏ.
