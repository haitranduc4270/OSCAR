# 3-Seed Stage-3 Causal Mask & Controls (`42, 123, 2024`)

- **Giao thức:** Matched nested 5-fold CV (`MATCHED_MAX_EPOCHS = 120`, `T = 256, M = 32, d_mid = 256, n_heads = 4`, `use_original_for_proteomics = True`, `use_self_gate = True`, `StandardScaler` fit chỉ trên train, retrain 100% outer-train), chạy dưới chế độ tất định `OSCAR_DETERMINISTIC=1` (`CUBLAS_WORKSPACE_CONFIG=:4096:8`).
- **Script & dữ liệu thô:**
  - Model: `models/token_oscar.py` (`stage3_causal_mask=True`)
  - Runner: `experiments/dense_tokenizer_checks/run_stage3_and_controls.py`
  - Kết quả mới: `experiments/dense_tokenizer_checks/stage3_and_controls_results.json`
  - Seed 42 gộp cho `Uniform`: `experiments/dense_tokenizer_checks/results.json` (`uniform_cross_256x32`)
  - Seed 42 gộp cho `Full −TS`: `lightning_logs/token_oscar_ablation/report.json` (`self_gate`)

---

## 1. Tổng hợp 3-seed (`3 seed × 5 fold = 15 fold / cohort`, 45 fold tổng)

### Macro-F1 (%, mean 3-seed; `std` trên 15 fold trong ngoặc)

| Biến thể | BRCA | LUNG | COADREAD | Avg 3 cohort | Δ vs Full Bio |
|---|---|---|---|---|---|
| **`Full Bio (256×32)`** *(tham chiếu 3-seed)* | **89.84** | **96.66** | 89.00 | **91.83** | `0.00` |
| `Rev + Stage3-masked` (`Prot→mRNA→CNV`) | 89.36 *(±3.30)* | 96.51 *(±1.36)* | 89.35 *(±2.42)* | **91.74** | `−0.09` |
| `Bio + Stage3-masked` (`CNV→mRNA→Prot`) | 89.49 *(±2.46)* | 96.26 *(±1.71)* | 89.16 *(±4.20)* | **91.64** | `−0.19` |
| `Full −TS` (`use_pos_embed=False`) | 88.60 *(±3.54)* | 95.87 *(±1.69)* | **90.04** *(±4.18)* | **91.50** | `−0.33` |
| `Uniform` (`attn_type="uniform"`) | 88.72 *(±1.96)* | 96.12 *(±1.41)* | 89.30 *(±4.11)* | **91.38** | `−0.45` |

### Accuracy (%, mean 3-seed; `std` trên 15 fold trong ngoặc)

| Biến thể | BRCA | LUNG | COADREAD | Avg 3 cohort |
|---|---|---|---|---|
| `Rev + Stage3-masked` (`Prot→mRNA→CNV`) | 90.67 *(±2.32)* | 96.53 *(±1.34)* | 90.99 *(±2.39)* | **92.73** |
| `Bio + Stage3-masked` (`CNV→mRNA→Prot`) | 90.86 *(±1.96)* | 96.29 *(±1.70)* | 90.69 *(±3.17)* | **92.61** |
| `Full −TS` (`use_pos_embed=False`) | 90.41 *(±2.52)* | 95.90 *(±1.68)* | 91.29 *(±3.51)* | **92.53** |
| `Uniform` (`attn_type="uniform"`) | 90.21 *(±1.79)* | 96.14 *(±1.40)* | 91.13 *(±3.23)* | **92.50** |

---

## 2. Chi tiết từng seed (`42 / 123 / 2024`, Macro-F1 %)

| Biến thể | BRCA (`42 / 123 / 2024`) | LUNG (`42 / 123 / 2024`) | COADREAD (`42 / 123 / 2024`) |
|---|---|---|---|
| `Bio + Stage3-masked` | `90.22 / 88.52 / 89.73` | `96.16 / 96.46 / 96.17` | `88.28 / 88.53 / 90.66` |
| `Rev + Stage3-masked` | `90.95 / 87.89 / 89.22` | `96.46 / 96.60 / 96.46` | `88.22 / 89.76 / 90.08` |
| `Uniform` (`attn_type="uniform"`) | `88.44 / 89.25 / 88.48` | `96.17 / 96.03 / 96.17` | `88.99 / 90.76 / 88.17` |
| `Full −TS` (`use_pos_embed=False`) | `89.80 / 87.30 / 88.70` | `96.31 / 95.44 / 95.87` | `90.68 / 91.55 / 87.88` |

---

## 3. Nhận xét chính

1. **Stage-3 causal block-mask (`Bio` vs `Reverse`):**
   - Ngay cả khi chặn hoàn toàn luồng ngược ở Stage 3 (chỉ cho attend cùng omic và omic thượng nguồn, `[CLS]` attend tất cả và omic không attend `[CLS]` để tránh rò rỉ qua layer 2), **`Bio + Stage3-masked` (`91.64%`) và `Rev + Stage3-masked` (`91.74%`) gần như ngang nhau** (`Δ = −0.10%` F1, `−0.12%` Acc).
   - So với `Full Bio` không mask (`91.83%`), việc áp mask nhân quả ở Stage 3 chỉ làm giảm nhẹ (`−0.19%` cho Bio, `−0.09%` cho Reverse).
2. **`Uniform` (3-seed):**
   - Trên 3 seed, `Uniform` đạt **91.38%** F1 (`−0.45%` so với `Full Bio 91.83%`), thấp hơn rõ rệt trên BRCA (`−1.12%`) và LUNG (`−0.54%`), nhỉnh nhẹ trên COADREAD (`+0.30%`).
3. **`Full −TS` (3-seed):**
   - Bỏ token-slot embedding (`use_pos_embed=False`) đạt **91.50%** F1 (`−0.33%` so với `Full Bio 91.83%`): giảm trên BRCA (`−1.24%`) và LUNG (`−0.79%`), nhưng tăng trên COADREAD (`+1.04%`), đồng thời có phương sai fold cao hơn trên BRCA (`±3.54%`) và COADREAD (`±4.18%`).
