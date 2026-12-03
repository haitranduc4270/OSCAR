# Dense Tokenizer (`OmicToTokens`) Controls — Summary Report

Giao thức: Matched nested 5-fold CV (`MATCHED_MAX_EPOCHS = 120`, `StandardScaler` fit chỉ trên train, retrain 100% outer-train), chạy dưới chế độ tất định `OSCAR_DETERMINISTIC=1` (`CUBLAS_WORKSPACE_CONFIG=:4096:8`).

Script & dữ liệu thô: `experiments/dense_tokenizer_checks/run_dense_checks.py`, `experiments/dense_tokenizer_checks/results.json`.

---

## 1. Đa seed (`3 seed × 5 fold = 45 fold`): `256×32` vs `1×128` & `1×128` Param-Matched

### Macro-F1 trung bình 3 seed (`42, 123, 2024`, %)

| Cấu hình | Params (BRCA) | BRCA | LUNG | COADREAD | Avg 3 cohort | Δ vs `256×32` |
|---|---|---|---|---|---|---|
| **`OmicToTokens 256×32`** | 16.42M | **89.84** | **96.66** | **89.00** | **91.83** | — |
| `1×128` (`d_mid = 256`) | 11.21M | 87.30 | 96.56 | 87.97 | **90.61** | **−1.22** |
| `1×128` param-matched | 16.42M | 88.36 | 96.41 | 87.91 | **90.89** | **−0.94** |

### Kiểm định Nadeau–Bengio (`256×32` trừ đối chứng; 15 cặp/cohort, 45 cặp gộp)

| So sánh | BRCA | LUNG | COADREAD | Gộp 45 cặp |
|---|---|---|---|---|
| `256×32 − 1×128` | +2.54 (`p = 0.191`) | +0.10 (`p = 0.900`) | +1.03 (`p = 0.753`) | **+1.22 (`p = 0.554`)** |
| `256×32 − 1×128 (param-matched)` | +1.48 (`p = 0.445`) | +0.24 (`p = 0.828`) | +1.09 (`p = 0.809`) | **+0.94 (`p = 0.720`)** |

**Nhận xét:** `256×32` thắng đều trên cả 3 cohort trước cả `1×128` gốc (`+1.22` F1) lẫn `1×128` khớp tham số (`+0.94` F1), nhưng không đạt ý nghĩa thống kê dưới kiểm định bảo thủ Nadeau–Bengio (`p > 0.19`). Cần báo cáo đúng bản chất là *consistent descriptive gain*.

---

## 2. Uniform Cross-Attention Control (`attn_type = "uniform"`, seed 42, 5 fold)

Thay trọng số softmax trong `TokenCrossAttention` bằng trọng số đều `1 / T_k` trên cùng kiến trúc `256×32` (`16.42M` params trên BRCA).

| Cohort | Softmax (`256×32`) | Uniform (`1/L`) | Δ (`Softmax − Uniform`) |
|---|---|---|---|
| BRCA | **89.93%** | 88.44% | **+1.49%** |
| LUNG | **97.34%** | 96.17% | **+1.17%** |
| COADREAD | **89.26%** | 88.99% | **+0.27%** |
| **Trung bình** | **92.18%** | **91.20%** | **+0.98%** |

**Nhận xét:** Thay softmax bằng trọng số đều làm giảm F1 trên cả 3 cohort (trung bình `−0.98%`, riêng BRCA `−1.49%` và LUNG `−1.17%`), cho thấy dù entropy attention gần `0.98`, trọng số softmax vẫn mang tín hiệu phân biệt thay vì suy biến thành mean-pooling.
