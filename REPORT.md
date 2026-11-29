# TokenOSCAR — Báo cáo Thực nghiệm (Matched 5-Fold)

## 1. Động lực & Kiến trúc

Trong OSCAR gốc (`1×128`), mỗi omic (CNV, mRNA, Proteomics) bị nén thành **1 vector duy nhất** có chiều 128 trước khi đưa vào cross-attention. Khi độ dài chuỗi bằng 1, phép `softmax(QKᵀ/√d)` luôn bằng `1`, dẫn tới attention suy biến (gradient theo `Q`, `K` bằng 0 ở SDP attention; đầu ra chỉ phụ thuộc `V`).

**TokenOSCAR (`models/token_oscar.py`)** giữ mỗi omic dưới dạng chuỗi `T` token có chiều `M` (`T > 1, M > 1`) xuyên suốt toàn bộ quá trình hợp nhất:

1. **Omic-to-Tokens (`OmicToTokens`):** chiếu phân tách `(B, D) → Linear(D, 256) → LN → GELU → Dropout → Linear(256, T·M) → (B, T, M)`.
2. **Ordered Token Cross-Attention (`TokenCrossAttention`):** multi-head cross-attention thực sự (`T × T`, 4 heads, Pre-LN + FFN×4) theo thứ tự sinh học `CNV → mRNA → Proteomics`.
3. **Token-wise Gated Fusion (`TokenGatedFusion`):** kết hợp đặc trưng gốc và đặc trưng sau cross-attention tại từng token bằng cổng sigmoid.
4. **Multi-Omic Self-Attention Fusion:** cộng modality embedding + learnable token-slot embedding, ghép 3 chuỗi token với `[CLS]` (`3T + 1` token), đi qua Transformer Encoder 2 lớp có gated residual (`self_gate`), rồi phân loại trên `[CLS]`.

Cấu hình mặc định đã chốt: **`T = 256, M = 32`** (`d_mid = 256`, `n_heads = 4`, chuỗi fusion 769 token, ~16.42M tham số trên BRCA).

---

## 2. Giao thức Đánh giá (Matched 5-Fold Protocol)

Tất cả mô hình được đánh giá trên cùng một luồng (`train_token_oscar_matched.py`, `train_baselines_matched.py`):

1. **Outer folds:** 5 fold chia sẵn tại `csv/processed/{BRCA,LUNG,COADREAD}/5-fold/fold_{1..5}`. File `*_val.csv` của mỗi fold là tập test độc lập.
2. **Inner split:** tách 20% stratified từ tập train của fold (`seed=42`) làm inner-val.
3. **Chuẩn hóa:** `StandardScaler` chỉ fit trên phần train ở từng giai đoạn.
4. **Chọn epoch:** train tối đa 120 epoch, chọn **epoch đầu tiên** đạt inner-val macro-F1 cao nhất. Không tune thêm siêu tham số khác trong luồng đánh giá.
5. **Retrain & Test:** khởi tạo lại với `seed=42`, train trên 100% tập train của fold đúng số epoch đã chọn, chấm **1 lần duy nhất** trên tập test của fold.
6. **Báo cáo:** `mean ± std` của Macro-F1 và Accuracy (%) trên 5 fold.

*(Các baseline đồ thị transductive — MoGCN, DeepMoIC, MOGONET — xây đồ thị bệnh nhân trên train + eval nhưng nhãn và loss chỉ dùng phần train.)*

---

## 3. So sánh với Baselines

Đơn vị: **Macro-F1 / Accuracy (%, mean ± std)**.

| Method | BRCA (4 lớp) | LUNG (2 lớp) | COADREAD (4 lớp) | Avg F1 | Δ Avg F1 vs TokenOSCAR |
|---|---|---|---|---|---|
| **TokenOSCAR (256×32)** | **89.93±2.15 / 91.39±2.18** | **97.34±1.30 / 97.36±1.28** | 89.26±2.55 / 91.00±2.45 | **92.18** | — |
| OSCAR (1×128)\* | 87.01±3.41 / 88.85±2.58 | 95.72±1.70 / 95.75±1.69 | **93.43±2.96 / 94.13±3.09** | 92.05 | -0.13 |
| MOT | 89.28±3.19 / 90.80±2.11 | 95.87±1.52 / 95.90±1.51 | 87.27±2.13 / 90.11±2.19 | 90.81 | -1.37 |
| MoXGATE (paper) | 86.82±2.69 / 89.23±1.65 | 96.02±0.76 / 96.04±0.75 | 86.09±2.86 / 88.30±2.93 | 89.64 | -2.54 |
| MoGCN | 81.29±2.08 / 85.33±1.34 | 94.10±2.47 / 94.14±2.45 | 84.39±3.32 / 86.95±2.13 | 86.59 | -5.59 |
| MOGONET | 74.55±2.71 / 82.39±0.62 | 93.45±2.61 / 93.55±2.53 | 91.37±2.70 / 92.33±1.16 | 86.46 | -5.72 |
| moBRCA-net | 83.05±3.20 / 85.91±1.58 | 95.43±1.58 / 95.46±1.56 | 80.60±5.73 / 83.30±4.02 | 86.36 | -5.82 |
| DeepMoIC | 81.17±2.09 / 85.13±1.43 | 92.92±2.61 / 92.97±2.59 | 80.96±10.01 / 86.08±5.65 | 85.02 | -7.16 |

\* *TokenOSCAR (`256×32`) dùng đúng số liệu bản Full (`self_gate + token-slot pos_embed`, `lightning_logs/token_oscar_sweep_v2/t256_m32/`), đồng bộ 100% với `ablation_study/REPORT.md` (Table 5.2 & 5.3) và `DEFENSE_FOLLOWUP_REPORT.md`. OSCAR (`1×128`) lấy từ lần chạy `table51` trước đó (`lightning_logs/{brca,lung,coadread}_table51_matched/`). Sáu baseline còn lại chạy từ `train_baselines_matched.py` (`lightning_logs/baselines_matched/`).*

### Nhận xét chính
- **BRCA:** TokenOSCAR (`256×32`) đạt cao nhất cả F1 (**89.93%**) và Accuracy (**91.39%**), vượt OSCAR `1×128` (+2.92 F1) và ổn định hơn MOT (std 2.15 vs 3.19).
- **LUNG:** đạt cao nhất toàn bảng (**97.34%** F1 / **97.36%** Acc), vượt MoXGATE (+1.32 F1) và MOT (+1.47 F1).
- **COADREAD:** đạt **89.26%** F1 / **91.00%** Acc, vượt MOT (+1.99 F1) và MoXGATE (+3.17 F1), thấp hơn OSCAR `1×128` và MOGONET.
- **Tổng thể:** TokenOSCAR (`256×32`) đứng **#1 trung bình 3 cohort (`92.18%` Avg F1 / `93.25%` Avg Acc)**, vượt toàn bộ 6 baseline bên ngoài (**+1.37** đến **+7.16** Avg F1) và nhỉnh hơn OSCAR `1×128` (+0.13 Avg F1).

---

## 4. Khảo sát kích thước Token (`T × M`)

| Cấu hình (`T × M`) | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 | Params (BRCA) |
|---|---|---|---|---|---|
| `1 × 128` | 87.46±2.05 | 96.91±1.35 | 87.90±2.48 | 90.76 | 11.21M |
| `64 × 32` | 89.17±2.77 | 96.75±1.90 | 87.45±2.65 | 91.12 | 11.67M |
| `128 × 32` | **89.94±2.34** | 96.76±1.52 | **90.53±2.04** | **92.41** | 13.25M |
| `128 × 64` | 88.61±2.62 | 96.91±1.26 | 89.55±1.47 | 91.69 | 16.63M |
| **`256 × 32` (default)** | 89.93±2.15 | **97.34±1.30** | 89.26±2.55 | 92.18 | 16.42M |
| `256 × 64` | 89.62±2.64 | 96.75±1.01 | 90.17±3.34 | 92.18 | 22.97M |

---

## 5. Lệnh tái lập

```bash
# TokenOSCAR (mặc định 256x32) trên cả 3 cohort
uv run python train_token_oscar_matched.py --cohort all

# Tùy biến T, M
uv run python train_token_oscar_matched.py --cohort all --num-tokens 128 --token-dim 64 \
  --out-dir lightning_logs/token_oscar_sweep/t128_m64

# 6 baseline trên cả 3 cohort
uv run python train_baselines_matched.py --cohort all --models all
```

## 6. Giới hạn đã biết

- Các số OSCAR `1×128` lấy từ script `train_table51_matched.py` cũ (không còn trên nhánh này).
- Config MoXGATE cho LUNG (`configs/config_moxgate_lung.yaml`) và COADREAD (`configs/config_moxgate_crc.yaml`) được tái dựng từ config BRCA của paper (chỉ đổi đường dẫn, `num_classes` và `log_name`); kết quả chạy lại khớp chính xác số `table51` cũ.
- Các baseline không được tune siêu tham số riêng theo từng cohort; chỉ tune `chosen_epoch` trên inner-val giống nhau cho mọi mô hình.
- Phần Round 2 (mục 7) phần lớn chỉ có 1 seed (chọn T, weight decay, nhãn hoán vị, đối chứng pathway). Chỉ Concat và TokenOSCAR có 3 seed.
- Các cấu hình pathway có self-attention không tất định trên GPU này. Chênh lệch dưới ~2 F1 giữa các lần chạy không đáng tin.
- Thư mục `experiments/` nằm trong `.gitignore`, nên kết quả Round 2 chỉ có ở máy cục bộ, không có trong git.

---

## 7. Kiểm tra bổ sung (Round 2)

Nguồn: `experiments/round2/README.md`, `experiments/round2/results/`. Giao thức giống mục 2. Số liệu là macro-F1 (%).

### 7.1 Ổn định theo seed (TokenOSCAR và Concat)

| Cấu hình | seed 42 | seed 123 | seed 2024 | Trung bình 3 seed |
|---|---|---|---|---|
| TokenOSCAR 256×32 | 92.18 | 91.03 | 92.30 | **91.83** |
| Concat dmid 256 (không attention) | 91.44 | 89.59 | 90.63 | 90.56 |
| Concat khớp tham số (dmid 257) | 89.19 | 91.22 | 91.58 | 90.66 |

TokenOSCAR vượt Concat khớp tham số khoảng 1.17 điểm (trung bình 3 seed). Kiểm định Nadeau–Bengio (15 cặp fold mỗi cohort): BRCA p = 0.31, LUNG p = 0.34, COADREAD p = 0.73. Không cohort nào đạt p < 0.05. Các cặp không độc lập (3 seed chia cùng 5 partition) nên p thực tế còn lớn hơn.

Con số 91.44 của Concat là seed 42, seed thuận lợi nhất. Không nên dùng nó làm đại diện.

### 7.2 Chọn T bằng inner-validation

| Cohort | T = 256 cố định | T = 128 cố định | T lồng nhau (inner-val) |
|---|---|---|---|
| BRCA | 89.93 | 89.94 | 90.15 |
| LUNG | 97.34 | 96.76 | 96.91 |
| COADREAD | 89.26 | 90.53 | 90.26 |
| **Trung bình** | **92.18** | **92.41** | **92.44** |

Chọn T bằng inner-validation (T ∈ {128, 256}) không cải thiện đáng kể so với mặc định 256; chênh lệch 0.26 nằm trong nhiễu. Chỉ có hai ứng viên được so sánh. Kết quả seed 42, 1 lần chạy.

### 7.3 Kiểm tra rò rỉ bằng nhãn hoán vị (BRCA, seed 42)

Nhãn train và test đều bị hoán vị ngẫu nhiên, rồi chạy đúng pipeline. F1 = 23.37 ± 4.88 (Acc 33.29), gần mức ngẫu nhiên cho 4 lớp (khoảng 25). Với nhãn thật, F1 = 89.93 ± 2.15. Không có rò rỉ thông tin từ tập test hoặc inner split.

### 7.4 Weight decay (BRCA, seed 42, dropout 0.4)

| Weight decay | F1 (5 fold) |
|---|---|
| 1e-5 (mặc định) | 89.93 ± 2.15 |
| 1e-2 | 90.29 ± 1.84 |
| 1e-1 | 89.59 ± 1.95 |

Weight decay làm thay đổi epoch được chọn, nhưng F1 chỉ khác trong ±0.4, nhỏ hơn độ lệch chuẩn giữa các fold. Không có bằng chứng weight decay cải thiện mô hình. Kết luận cũ về weight decay trong Appendix B.9 (dựa trên wd 1e-4 và 1e-3, vốn gần như không có tác dụng với lr = 2e-4) nên được thay bằng bảng này.

### 7.5 Gate của TokenGatedFusion (BRCA, 5 checkpoint, 511 bệnh nhân)

- Trung bình gate theo subtype chỉ khác khoảng 1 điểm phần trăm quanh 0.5 (Proteomics: Basal 0.513, LumA 0.526). Khác biệt có ý nghĩa thống kê (Kruskal–Wallis trên trung bình theo bệnh nhân, p = 1.1e-68), nhưng nhỏ về độ lớn.
- Phân rã phương sai ở cấp tọa độ: khoảng 50–60% là mặt nạ cố định theo vị trí (cross vào mRNA 58.9%, vào Proteomics 48.7%). Phần còn lại (41–50%) là tương tác bệnh nhân × tọa độ. Hiệu ứng chính theo bệnh nhân gần bằng 0.
- Chỉ kiểm tra trên BRCA, chưa kiểm chứng trên LUNG và COADREAD.

### 7.6 Đối chứng pathway (khám phá, chưa đưa vào kết luận)

- Không self-attention: pathway đạt 91.33 so với OmicToTokens 89.92 (+1.42, p = 0.56, thắng ở cả 3 seed).
- Có self-attention: pathway 91.20 so với OmicToTokens 91.84 (−0.64, p = 0.71). Pathway không mang lại lợi ích khi có self-attention.
- Gom nhóm gen ngẫu nhiên giữ nguyên cấu trúc (2 lần hoán vị, seed 42): 91.36, so với 92.30 của gom nhóm sinh học (+0.94, không có ý nghĩa thống kê). Chưa đủ để kết luận phần lớn lợi ích đến từ cấu trúc thưa.
- Cấu hình có self-attention không tất định (cùng seed, F1 lệch đến ~4 điểm trên một fold). Cần cố định determinism rồi chạy lại trước khi dùng các số này trong báo cáo.
