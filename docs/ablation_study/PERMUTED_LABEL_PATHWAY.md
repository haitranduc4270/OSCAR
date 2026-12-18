# Kiểm tra rò rỉ bằng nhãn hoán vị trên proposed (pathway)

**Mục tiêu.** Kiểm tra nhãn hoán vị trước đây (`docs/REPORT.md` mục 7.3) chạy trên TokenOSCAR 256×32 có self-attention, không phải proposed hiện tại. Báo cáo này chạy lại đúng kiểm tra đó trên proposed: Pathformer 1.497 pathway cộng nhánh residual, token `256 / 256 / 16`, rộng 32, 4 head, hai cạnh `CNV → mRNA → RPPA`, gate theo token, không self-attention.

**Protocol.** Matched nested 5-fold, seed 42, tối đa 120 epoch, chọn epoch đầu tiên đạt inner-val macro-F1 cao nhất, retrain rồi chấm một lần trên test. `std` với `ddof=0`. Ở mỗi fold, nhãn train (`y_dev`) và nhãn test (`y_test`) bị hoán vị độc lập bằng `np.random.default_rng(42)`, giống job `perm` trong `experiments/round2/run_round2_train.py`. Mọi bước khác giữ nguyên.

**Code.** `experiments/round2/run_perm_pathway.py`, dựng model bằng biến thể `proposed` của `code_submission/experiments/run_suite.py`. Raw: `experiments/round2/results/perm_pathway_brca.json`. Thời gian chạy khoảng 5 phút trên RTX 5090.

Đơn vị: **Macro-F1 / Accuracy (%, mean ± std)**.

---

## 1. Kết quả BRCA

| Model | Nhãn | Macro-F1 | Accuracy |
|---|---|---|---|
| Proposed (pathway) | thật | 89.58 ± 3.12 | 91.78 ± 2.20 |
| Proposed (pathway) | hoán vị | **21.58 ± 3.22** | **36.02 ± 4.75** |
| TokenOSCAR 256×32 (mục 7.3 cũ) | hoán vị | 23.37 ± 4.88 | 33.29 ± 5.69 |

Từng fold (nhãn hoán vị):

| Fold | Epoch chọn | Macro-F1 | Accuracy |
|---|---:|---:|---:|
| 1 | 14 | 15.30 | 28.16 |
| 2 | 69 | 22.74 | 39.22 |
| 3 | 15 | 23.90 | 36.27 |
| 4 | 82 | 22.02 | 34.31 |
| 5 | 12 | 23.93 | 42.16 |

## 2. Mức ngẫu nhiên

Mỗi fold test BRCA có khoảng 50 / 20 / 22 / 11 mẫu theo lớp. Với tỉ lệ này, đoán đều 4 lớp cho macro-F1 khoảng 23%, luôn đoán lớp lớn nhất cho macro-F1 khoảng 16% và accuracy khoảng 49%. Proposed với nhãn hoán vị đạt 21.58% F1 và 36.02% Acc, nằm trong vùng ngẫu nhiên. Không fold nào vượt 24% F1.

## 3. Kết luận và giới hạn

- Không có dấu hiệu rò rỉ nhãn qua pipeline (scaler, inner split, chọn epoch, retrain) trên proposed.
- Chỉ chạy BRCA, một seed.
- Kiểm tra này chỉ loại trừ rò rỉ nhãn qua code. Nó không phát hiện được bệnh nhân trùng giữa train và test.

## 4. Lệnh tái lập

```bash
uv run python experiments/round2/run_perm_pathway.py --cohort BRCA
```
