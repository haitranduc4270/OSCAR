# all2all với cùng update rule như Proposed (đối chứng sạch cho “2 cạnh vs 6 cạnh”)

**Câu hỏi.** all2all dùng để kiểm tra **edge budget**: chỉ mở 2 cạnh có hướng (Bio) có tốt hơn mở đủ 6 cạnh không? Muốn trả lời sạch thì hai model chỉ được khác **tập cạnh**.

**Vấn đề với bản all2all cũ.** Bản cũ (`nosa_all2all`, 91.13 Avg F1) khác Proposed ở **hai** chỗ cùng lúc:

| | Proposed (Bio 2-edge) | all2all cũ (6 cạnh) |
|---|---|---|
| Tập cạnh | `CNV→mRNA`, `mRNA→Prot` | đủ 6 cạnh có hướng |
| Update rule | gate lồi: $g\cdot\text{enh} + (1-g)\cdot Z_{dst}$ | residual chuẩn hóa: $Z_{dst} + \sum g\cdot\text{LN}(\text{enh}-Z_{dst})$ |
| Trọng số cạnh | — | cố định $G=1$ (buffer, **không học**) |

all2all buộc phải dùng residual chuẩn hóa vì nhánh không trọng số ghi đè `tokens[dst]` (chỉ cạnh cuối mỗi đích sống). Vì vậy Δ = +1.17 trộn lẫn tác dụng của **số cạnh** và **update rule**.

---

## 1. Cách làm

Thêm `multi_edge_fusion="convex_mean"` vào `TokenOSCARModel` (`models/token_oscar.py`):

- Mỗi cạnh `src → dst`: cross-attention $Q=Z_{dst}$, $K,V=Z_{src}$ (đều đọc token gốc), rồi **đúng gate lồi của Proposed** (`TokenGatedFusion`, 1 gate / cạnh).
- Đích nhận nhiều cạnh: **lấy trung bình** các output đã gate (vẫn là tổ hợp lồi của $Z_{dst}$ và các enh).
- Không có trọng số cạnh học được; không LayerNorm trên delta.

Khi mỗi đích chỉ có 1 cạnh, công thức **thu về đúng Proposed**.

**Kiểm tra tương đương.**
- Copy state dict Proposed → `convex_mean` với 2 cạnh Bio: output khớp, max diff = **0.0**.
- Train lại 2 cạnh Bio qua path mới (`nosa_bio_convex`): F1 **khớp từng fold** với Proposed (92.30 / 93.28).

Protocol: `pw_bn_pathformer_res_all3` (Pathformer 1,497 + residual, tokens 256/256/16), NoSA, matched nested 5-fold, seed 42.

Script: `experiments/run_pathway_nosa_claim_suite.py --variants nosa_all2all_convex nosa_bio_convex`  
Raw: `experiments/pathway_ablation_suite/nosa_claim/results.json`

---

## 2. Kết quả

### Macro-F1 (%, mean ± std)

| Variant | Update rule | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |
|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge** | gate lồi | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | **92.30** | 0.00 |
| Bio 2-edge via `convex_mean` *(code-path control)* | gate lồi | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | 92.30 | 0.00 |
| **all2all 6-edge, matched** | gate lồi | 87.66±2.22 | 96.31±1.32 | 88.88±3.17 | **90.95** | **−1.35** |
| all2all 6-edge, cũ | residual chuẩn hóa | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | −1.17 |

### Accuracy (%, mean ± std)

| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge** | 91.78±2.20 | 96.19±1.42 | 91.88±1.84 | **93.28** | 0.00 |
| all2all 6-edge, matched | 90.41±1.57 | 96.34±1.31 | 89.66±2.98 | 92.13 | −1.15 |
| all2all 6-edge, cũ | 90.22±1.07 | 95.60±1.90 | 91.88±2.33 | 92.57 | −0.72 |

### Per-fold Macro-F1 (Proposed vs all2all matched)

| Cohort | Proposed | all2all matched | Thắng / thua / hòa (Proposed) |
|---|---|---|---|
| BRCA | 90.46, 93.62, 91.56, 87.49, 84.75 | 88.51, 91.26, 87.14, 86.87, 84.50 | 5 / 0 / 0 |
| LUNG | 94.85, 97.07, 98.53, 95.55, 94.82 | 94.85, 97.07, 98.53, 95.55, 95.56 | 0 / 1 / 4 |
| COADREAD | 89.35, 96.77, 89.52, 91.73, 88.44 | 85.58, 91.57, 85.46, 93.36, 88.44 | 3 / 1 / 1 |
| **Tổng** | | | **8 / 2 / 5** |

Params (BRCA): Proposed 27.64M, all2all matched 27.72M (+76K: 4 cross-attn + 4 gate).

---

## 3. Đọc kết quả

1. **Khi chỉ khác tập cạnh, 2 cạnh vẫn hơn 6 cạnh:** +1.35 Avg F1 / +1.15 Avg Acc — khoảng cách **lớn hơn** bản cũ (+1.17).
2. **Residual chuẩn hóa cũ có giúp all2all một chút** (91.13 vs 90.95 F1; 92.57 vs 92.13 Acc), nên bản cũ hơi ưu ái all2all — kết luận cũ là thận trọng, không thổi phồng.
3. **Tín hiệu tập trung ở BRCA** (thắng 5/5 fold) và COADREAD; LUNG ở trần (~96) nên gần như hòa.
4. **Hạn chế:** 1 seed, 15 fold, chưa có kiểm định paired → nói “nhất quán về hướng”, chưa nói “có ý nghĩa thống kê”.

**Cách dùng trong luận văn.** Lấy dòng *all2all matched* làm đối chứng chính cho câu hỏi edge budget; dòng all2all cũ giữ như biến thể update rule. Cơ chế (homogenization CKA) xem [`HOMOGENIZATION_2EDGE_VS_ALL2ALL.md`](HOMOGENIZATION_2EDGE_VS_ALL2ALL.md).
