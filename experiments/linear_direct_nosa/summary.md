# Direct single-Linear reduction (MoXGATE-style) on the proposed NoSA stack

Mỗi omic (mRNA, CNV, Proteomics) đi qua đúng một `nn.Linear(D, M)` thành 1 token rộng `M`
(`LinearToTokens`, `encoder_type="linear"`), không có tầng `d_mid`, không LayerNorm/GELU/Dropout.
Fusion giữ nguyên bản proposed NoSA: Bio two-edge cross-attention (`CNV → mRNA → Proteomics`) + gate,
`use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`,
`use_original_for_proteomics=True`.

Protocol: matched nested 5-fold, seed 42, tối đa 120 epoch, `std` với `ddof=0`.

**Code.** `experiments/run_linear_direct_nosa.py`. Raw: `experiments/linear_direct_nosa/results.json`.
Số tham chiếu là NoSA Bio đã báo cáo trong `experiments/pathway_ablation_suite/nosa_claim/summary.md`.

Đơn vị: **Macro-F1 / Accuracy (%, mean ± std)**. Params tính trên BRCA.

## Kết quả

| Variant | Params | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |
|---|---:|---|---|---|---:|---:|
| **Proposed NoSA Bio (pathway, `256×32`)** | 27.64M | **89.58±3.12 / 91.78±2.20** | **96.16±1.44 / 96.19±1.42** | **91.16±3.01 / 91.88±1.84** | **92.30** | **93.28** |
| Direct `Linear`, `1×128` | 5.65M | 86.89±4.02 / 89.43±2.52 | 95.87±1.37 / 95.90±1.36 | 87.46±3.43 / 89.19±2.62 | 90.07 | 91.51 |
| Direct `Linear`, `1×256` | 12.47M | 86.33±4.05 / 89.23±2.79 | 96.02±1.78 / 96.04±1.77 | 89.34±2.56 / 90.11±3.29 | 90.56 | 91.80 |

## Δ vs Proposed NoSA Bio (Macro-F1 / Accuracy)

| Variant | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |
|---|---|---|---|---:|---:|
| Direct `Linear`, `1×128` | −2.69 / −2.35 | −0.29 / −0.29 | −3.70 / −2.69 | −2.23 | −1.77 |
| Direct `Linear`, `1×256` | −3.25 / −2.55 | −0.14 / −0.15 | −1.82 / −1.77 | −1.74 | −1.48 |

## Đọc kết quả

- Proposed thắng cả hai bản direct `Linear` trên cả 3 cohort, cả F1 lẫn Acc. Chênh lớn ở BRCA và COADREAD; LUNG gần như bằng nhau (−0.14 đến −0.29 F1), cohort này đã bão hòa.
- `1×256` nhỉnh hơn `1×128` +0.49 Avg F1, hoàn toàn do COADREAD (+1.88); BRCA giảm nhẹ (−0.56). Chênh nhỏ, nằm trong nhiễu fold.
- Số tham số của direct `Linear` nhỏ hơn proposed (5.65M / 12.47M so với 27.64M), nên proposed không có lợi thế nhờ ít tham số hơn. Lớp `Linear` chiếm gần hết params vì `D ≈ 20k` cho mRNA/CNV.
- Chỉ 1 seed, chưa kiểm định Nadeau–Bengio; std fold ±1.4 đến ±4.1. Báo cáo như chênh lệch mô tả.

## Ghi chú

`results.json` còn một mục chạy dở `linear_1x512` chỉ có BRCA (F1 84.60±4.12, Acc 87.86±2.54), do đã dừng
`1×512` để chạy nhanh. Mục này không nằm trong bảng trên.
