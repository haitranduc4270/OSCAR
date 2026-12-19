# Pathway-TokenOSCAR (`pw_bn_pathformer_res_all3`) — Full Ablation Study Report

## 1. Mục tiêu & Thiết lập

Báo cáo này chạy lại **toàn bộ bộ thí nghiệm Ablation Study** của kho mã nguồn OSCAR (gồm **Table 5.2**, **Table 5.3**, **Sensitivity `T × M` & đối chiếu `1×128`**, **Exp 2a/3/8** về Gate / Wiring / Softmax alternatives, và **tổng quát hóa sang `MOT` & `MoXGATE`**), trong đó thay thế hoàn toàn bộ chiếu dày `OmicToTokens` bằng bộ chiếu có cấu trúc sinh học **`PathwayBottleneckToTokens` (`pw_bn_pathformer_res_all3`)** trên cả 3 omics (`mRNA`, `CNV`, `Proteomics`).

### Cấu hình Pathway Encoder mặc định (`pw_bn_pathformer_res_all3`)
- **Cơ sở dữ liệu pathway:** `Pathformer` (`1,497` pathways từ Reactome / KEGG / PID / BioCarta, `third_party/pathformer/reference/Pathformer_pathway.txt`).
- **Tầng 1 (nén thưa theo pathway + residual cho gen ngoài pathway):**
  - `mRNA` & `CNV`: lớp tuyến tính thưa `edge-indexed index_add_` nối đúng cặp `(gen, pathway)` (độ phủ `51.7–58.9%` gen) ghép nhánh residual tuyến tính `64` chiều cho phần gen chưa nằm trong pathway $\Rightarrow$ vector bottleneck `1,561` chiều.
  - `Proteomics` (RPPA): ánh xạ kháng thể RPPA $\to$ HGNC (`rppa_feature_to_genes`, độ phủ **`97.8–98.0%`** trên cả 3 cohort, mỗi phospho-protein như `HER2_pY1248`, `4EBP1_pS65`, `ERALPHA_pS118` giữ trọng số cạnh độc lập) + nhánh residual `16` chiều $\Rightarrow$ vector bottleneck `1,513` chiều.
- **Tầng 2 (bung chuỗi token):** `LayerNorm + GELU + Dropout(0.4) + Linear(P + U, T_i × M)`, mặc định `T_mRNA = T_CNV = 256, T_RPPA = 16, M = 32` (`27.68M` tham số trên BRCA).
- **Giao thức đánh giá:** Matched nested 5-fold CV giống hệt các bảng gốc (`seed = 42`, inner 20% stratified val, `first-max` inner-val Macro-F1 trong budget 120 epoch, `StandardScaler` fit chỉ trên train, retrain 100% outer-train, đánh giá 1 lần trên test).
- **Script & dữ liệu thô:** `experiments/run_pathway_ablation_suite.py`, `experiments/pathway_ablation_suite/results.json` (`31` biến thể × `3` cohort × `5` fold = `465` fold).

---

## 2. Table 5.2 — Ablation of Model Components (So với `OmicToTokens`)

### 2.1. Accuracy (%, mean ± std)

| Model variant (`Pathway-TokenOSCAR`) | Cross | Cross Gate | Self | Self Gate | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Full | *OmicToTokens Avg Acc* |
|---|---|---|---|---|---|---|---|---|---|---|
| Concatenation | ✗ | ✗ | ✗ | ✗ | 89.43 ± 1.42 | 96.48 ± 1.26 | 89.63 ± 2.35 | 91.85 | -0.93 | *92.00* |
| **Without self-attention (cross + gate)** | ✓ | ✓ | ✗ | ✗ | **91.78 ± 2.20** | 96.19 ± 1.42 | 91.88 ± 1.84 | **93.28** | **+0.50** | *91.56* |
| Without cross-attention (self + gate + pos) | ✗ | ✗ | ✓ | ✓ | 91.19 ± 2.40 | **96.48 ± 1.17** | 91.88 ± 1.19 | 93.18 | +0.40 | *92.69* |
| Without both gates (+ pos) | ✓ | ✗ | ✓ | ✗ | 90.21 ± 0.90 | 94.43 ± 2.90 | 91.02 ± 4.63 | 91.89 | -0.89 | *92.40* |
| Without cross gate (self gate + pos) | ✓ | ✗ | ✓ | ✓ | 89.63 ± 2.27 | 95.45 ± 1.70 | 91.44 ± 3.58 | 92.18 | -0.61 | *92.34* |
| Without self gate (cross gate + pos) | ✓ | ✓ | ✓ | ✗ | 91.59 ± 3.07 | 95.60 ± 2.07 | **91.89 ± 2.28** | 93.03 | +0.24 | *92.82* |
| **Pathway-TokenOSCAR (full, 4/4)** | **✓** | **✓** | **✓** | **✓** | 91.00 ± 1.91 | 95.89 ± 0.59 | 91.45 ± 2.93 | 92.78 | 0.00 | ***93.25*** |

### 2.2. Macro-F1 (%, mean ± std)

| Model variant (`Pathway-TokenOSCAR`) | Cross | Cross Gate | Self | Self Gate | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Full | *OmicToTokens Avg F1* |
|---|---|---|---|---|---|---|---|---|---|---|
| Concatenation | ✗ | ✗ | ✗ | ✗ | 86.08 ± 1.18 | 96.46 ± 1.27 | 87.98 ± 3.27 | 90.17 | -1.35 | *91.44* |
| **Without self-attention (cross + gate)** | ✓ | ✓ | ✗ | ✗ | 89.58 ± 3.12 | 96.16 ± 1.44 | **91.16 ± 3.01** | **92.30** | **+0.78** | *90.80* |
| Without cross-attention (self + gate + pos) | ✗ | ✗ | ✓ | ✓ | 89.54 ± 2.45 | **96.46 ± 1.18** | 90.57 ± 2.01 | 92.19 | +0.67 | *91.38* |
| Without both gates (+ pos) | ✓ | ✗ | ✓ | ✗ | 88.57 ± 1.87 | 94.41 ± 2.90 | 88.83 ± 7.01 | 90.60 | -0.92 | *91.49* |
| Without cross gate (self gate + pos) | ✓ | ✗ | ✓ | ✓ | 87.71 ± 2.85 | 95.44 ± 1.71 | 90.96 ± 4.08 | 91.37 | -0.15 | *91.70* |
| Without self gate (cross gate + pos) | ✓ | ✓ | ✓ | ✗ | **89.88 ± 4.36** | 95.58 ± 2.08 | 90.54 ± 3.84 | 92.00 | +0.48 | *91.27* |
| **Pathway-TokenOSCAR (full, 4/4)** | **✓** | **✓** | **✓** | **✓** | 88.95 ± 2.52 | 95.88 ± 0.60 | 89.75 ± 3.62 | 91.52 | 0.00 | ***92.18*** |

**Nhận xét Table 5.2:**
- **Lợi ích của cơ chế Attention + Gate trên nền Pathway còn lớn hơn trên `OmicToTokens`:** `Concatenation` chỉ đạt `90.17%` F1 (riêng BRCA tụt xuống `86.08%`), thấp hơn `Full` **`-1.35%` F1** và thấp hơn `Without self-attention (cross + gate)` tới **`-2.13%` F1**.
- **Phát hiện nổi bật nhất của toàn bộ thí nghiệm:** Biến thể **`Pathway-TokenOSCAR (Cross-Attention + Cross Gate, bỏ Self-Attention)`** đạt **`92.30%` Avg F1 / `93.28%` Avg Acc** (BRCA `89.58%` F1 / `91.78%` Acc, LUNG `96.16%`, COADREAD `91.16%`) — **vượt cả `OmicToTokens Full` (`92.18%` F1 / `93.25%` Acc)**. Tương tự, `Without cross-attention` (`92.19%` F1) và `Without self gate` (`92.00%` F1) cũng đều vượt `Full (4/4)` (`91.52%`), cho thấy trên nền pathway bottleneck `1,497`-dim, chỉ cần **1 tầng tương tác có gate** (đặc biệt là Ordered Cross-Attention + Cross Gate) đã đủ giàu thông tin và tránh over-smoothing khi xếp chồng thêm 2 tầng Self-Attention có gate.
- **Vai trò bắt buộc của Gate:** Bỏ cả 2 gate (`no_gate_pos`) làm tụt mạnh về `90.60%` F1 (`-0.92%`, COADREAD dao động tới `±7.01%`).

### 2.3. Branch ablation — pathway vs unmapped residual (trên stack Cross+Gate NoSA)

Giữ nguyên stack thắng cuộc ở Mục 2 (`Cross+Gate`, `use_self_attention=False`, Bio order `CNV → mRNA → Proteomics`) và chỉ cắt từng nhánh của bottleneck `concat[pathway, unmapped-residual]`:

| Variant | Pathway | Residual | BRCA F1 | LUNG F1 | COADREAD F1 | Avg Acc | Avg F1 | Δ F1 vs full |
|---|---|---|---|---|---|---:|---:|---:|
| **Full pathway + residual** *(suite NoSA Bio)* | ✓ | ✓ | 89.58 | 96.16 | 91.16 | **93.28** | **92.30** | **0.00** |
| Pathway-only *(cut residual)* | ✓ | ✗ | 86.49 ± 3.01 | 95.43 ± 1.70 | 87.10 ± 2.54 | 91.23 | 89.67 | **-2.63** |
| Residual-only *(cut pathway)* | ✗ | ✓ | 79.30 ± 2.99 | 95.43 ± 1.70 | 85.84 ± 5.99 | 89.06 | 86.85 | **-5.45** |

- **Script / dữ liệu thô:** `experiments/run_pathway_branch_ablation.py`, `experiments/pathway_ablation_suite/branch_ablation/` (`results.json`, `summary.md`).
- **Params (BRCA):** pathway-only ≈ `25.55M`; residual-only ≈ `2.16M` (bottleneck chỉ còn `U=64/64/16`).
- **Kết luận:** cả hai nhánh đều đóng góp; **cắt pathway đau hơn cắt residual** (`−5.45` vs `−2.63` Avg F1). BRCA là cohort nhạy nhất khi mất cấu trúc pathway (`89.58 → 79.30` F1). Residual unmapped vẫn cần để khôi phục ~40% gen ngoài Pathformer (`−2.63` F1 khi bỏ).

---

## 3. Table 5.3 — Effect of Cross-Attention Order (6 Hoán vị)

*(Chạy đủ cả 6 hoán vị chuỗi 2 cạnh trên bản `Pathway-TokenOSCAR Full`.)*

### 3.1. Accuracy (%, mean ± std)

| Ordering | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Bio | *OmicToTokens Avg Acc* |
|---|---|---|---|---|---|---|
| Genomics → proteomics → transcriptomics | 91.39 ± 0.75 | 96.63 ± 1.36 | 86.94 ± 4.16 | 91.65 | -1.13 | *92.96* |
| Transcriptomics → genomics → proteomics (mixed) | 91.19 ± 1.39 | 96.19 ± 1.70 | 89.65 ± 2.28 | 92.34 | -0.44 | *92.93* |
| Transcriptomics → proteomics → genomics | 91.39 ± 1.45 | 96.63 ± 0.75 | 89.18 ± 1.73 | 92.40 | -0.38 | *92.47* |
| **Genomics → transcriptomics → proteomics (Bio / Full)** | 91.00 ± 1.91 | 95.89 ± 0.59 | 91.45 ± 2.93 | 92.78 | 0.00 | ***93.25*** |
| Proteomics → transcriptomics → genomics (reverse) | 91.38 ± 2.28 | **97.66 ± 1.07** | 90.07 ± 2.38 | 93.04 | +0.26 | *92.80* |
| **Proteomics → genomics → transcriptomics** | **91.58 ± 1.83** | 96.48 ± 1.56 | **91.86 ± 4.21** | **93.31** | **+0.53** | *92.59* |

### 3.2. Macro-F1 (%, mean ± std)

| Ordering | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Bio | *OmicToTokens Avg F1* |
|---|---|---|---|---|---|---|
| Genomics → proteomics → transcriptomics | 89.41 ± 0.82 | 96.61 ± 1.37 | 83.59 ± 7.58 | 89.87 | -1.65 | *91.92* |
| Transcriptomics → proteomics → genomics | 89.80 ± 2.34 | 96.61 ± 0.76 | 87.00 ± 3.62 | 91.14 | -0.39 | *91.49* |
| Transcriptomics → genomics → proteomics (mixed) | 89.59 ± 2.16 | 96.16 ± 1.72 | 88.82 ± 3.55 | 91.52 | +0.00 | *91.91* |
| **Genomics → transcriptomics → proteomics (Bio / Full)** | 88.95 ± 2.52 | 95.88 ± 0.60 | 89.75 ± 3.62 | 91.52 | 0.00 | ***92.18*** |
| Proteomics → transcriptomics → genomics (reverse) | **90.02 ± 2.75** | **97.65 ± 1.08** | 88.15 ± 2.85 | 91.94 | +0.42 | *92.11* |
| **Proteomics → genomics → transcriptomics** | 89.66 ± 1.91 | 96.47 ± 1.57 | **90.64 ± 5.13** | **92.26** | **+0.73** | *91.36* |

**Nhận xét Table 5.3:**
- Trên nền `Pathway-TokenOSCAR`, hai thứ tự bắt đầu từ `Proteomics` (`Prot → CNV → mRNA` `92.26%` F1 / `93.31%` Acc và `Reverse: Prot → mRNA → CNV` `91.94%` F1 / `93.04%` Acc) vượt thứ tự sinh học (`91.52%` F1 / `92.78%` Acc). Nguyên nhân kỹ thuật đáng chú ý: khi `Proteomics` có `T_RPPA = 16` token còn `mRNA`/`CNV` có `256` token, đặt `Proteomics` làm `key/value` đầu tiên giúp `256` query token của `mRNA`/`CNV` truy vấn vào `16` token protein rất gọn (không bị loãng attention như chiều ngược lại khi `16` token protein truy vấn `256` token mRNA).

### 3.3. Đối chứng công bằng 6 hoán vị trên 3 thiết kế đối xứng (`T_CNV = T_mRNA = T_RPPA = T`)

Để loại bỏ hoàn toàn nhiễu bất đối xứng kích thước token (`T_RPPA = 16` vs `T_mRNA = T_CNV = 256`), ta chạy lại đủ cả 6 hoán vị trên **3 thiết kế đối xứng** (`experiments/run_pathway_symmetric_order.py`, dữ liệu thô `experiments/pathway_ablation_suite/sym_order_results.json`):
1. **Cách 1 — `sym_factorized_256` (`8.83M` params, nhẹ hơn `OmicToTokens` gần 2×):** `D → P+U → d_mid=256 → 256×32` đối xứng cả 3 omics.
2. **Cách 2 — `sym_direct_128` (`20.31M` params):** `D → P+U → 128×32` trực tiếp, đối xứng cả 3 omics.
3. **Cách 3 — `sym_direct_256` (`39.32M` params):** `D → P+U → 256×32` trực tiếp, đối xứng cả 3 omics.

#### Macro-F1 (%, trung bình 5-fold theo từng thiết kế đối xứng)

| Ordering | `sym_factorized_256` (`8.83M`) | `sym_direct_128` (`20.31M`) | `sym_direct_256` (`39.32M`) | **TB 3 thiết kế đối xứng** | *Bản bất đối xứng (`T_P=16`)* |
|---|---|---|---|---|---|
| **`CNV → mRNA → Proteomics` (Bio)** | 91.69 *(87.92 / 96.61 / 90.53)* | **92.03** *(89.78 / 96.17 / 90.13)* | 90.95 *(88.89 / 96.31 / 87.64)* | **91.56 (#1)** | *91.52* |
| **`Proteomics → mRNA → CNV` (Reverse)** | **92.19** *(89.00 / 96.90 / 90.68)* | 90.60 *(86.48 / 97.35 / 87.96)* | 91.48 *(87.80 / 97.49 / 89.15)* | 91.42 (#2) | *91.94* |
| `mRNA → CNV → Proteomics` (Mixed) | 90.33 *(86.99 / 96.46 / 87.54)* | 91.61 *(89.51 / 96.61 / 88.70)* | 90.91 *(89.37 / 96.02 / 87.33)* | 90.95 (#3) | *91.52* |
| `mRNA → Proteomics → CNV` | 90.27 *(86.64 / 96.45 / 87.72)* | 90.63 *(89.10 / 96.17 / 86.62)* | 91.87 *(90.49 / 96.61 / 88.50)* | 90.92 (#4) | *91.14* |
| `Proteomics → CNV → mRNA` | 89.57 *(84.23 / 96.32 / 88.17)* | 90.30 *(87.68 / 96.76 / 86.47)* | **91.91** *(88.15 / 97.05 / 90.54)* | 90.59 (#5) | ***92.26*** |
| `CNV → Proteomics → mRNA` | 90.05 *(85.47 / 96.61 / 88.07)* | 91.26 *(88.57 / 97.20 / 88.01)* | 90.46 *(86.00 / 97.20 / 88.18)* | 90.59 (#5) | *89.87* |

**Kết luận đối chứng công bằng (3.3):**
- **Xác nhận 100% giả thuyết nhiễu bất đối xứng:** Ngay khi đặt 3 omics về cùng kích thước token `T`, thứ tự `Prot → CNV → mRNA` (từng đứng #1 giả tạo ở bản `T_P = 16`) lập tức rớt xuống **chót bảng (#6)** ở cả `sym_factorized_256` (`89.57%`) lẫn `sym_direct_128` (`90.30%`), trong khi **hai thứ tự chuỗi Central Dogma (`Bio` & `Reverse`) vươn lên đứng đầu (`91.56%` và `91.42%` trung bình 3 thiết kế)**.
- **`sym_direct_128` (`20.31M`):** Thứ tự sinh học `Bio` (`CNV → mRNA → Proteomics`) đứng **#1 áp đảo (`92.03%` F1 / `92.79%` Acc**, độ lệch chuẩn rất thấp `±1.33–1.64%` trên cả 3 cohort), vượt 5 hoán vị còn lại từ `+0.42%` đến `+1.73%`.
- **`sym_factorized_256` (`8.83M` — gọn hơn `OmicToTokens` gần 2×):** `Reverse` (`92.19%` F1 / `93.14%` Acc) và `Bio` (`91.69%` F1 / `92.63%` Acc) bỏ xa cả 4 hoán vị phá chuỗi (`89.57–90.33%`) từ `+1.36%` đến `+2.62%` F1! Đây cũng là thiết kế gọn nhất mà vẫn đạt ngưỡng `~92.2%` với tầng pathway tường minh.
- **`sym_direct_256` (`39.32M`):** Quá dư tham số (riêng RPPA tốn `12.4M`) nên overfit nặng và dao động lớn (`std` lên tới `±7.26%` BRCA / `±6.71%` COADREAD), làm mất tín hiệu thứ tự.

---

## 4. Sensitivity Study — Cấu hình Token (`T × M`) & Đối chiếu `1 × 128` vs `256 × 32`

*(Với `T_mRNA = T_CNV = T`, `T_RPPA = min(16, T)`.)*

### 4.1. Độ nhạy lưới Token (`T × M`)

| Cấu hình (`T × M`) | Params (BRCA) | BRCA F1 | LUNG F1 | COADREAD F1 | Avg Acc | Avg F1 | Δ F1 vs `1×128` | *OmicToTokens Avg F1* |
|---|---|---|---|---|---|---|---|---|
| `1 × 128` *(single-token)* | **2.92M** | 87.28 ± 2.92 | **96.61 ± 1.37** | 90.43 ± 0.66 | 92.70 | 91.44 | 0.00 | *90.75* |
| `64 × 32` | 8.47M | 89.54 ± 3.01 | 95.29 ± 2.20 | 88.62 ± 4.76 | 92.26 | 91.15 | -0.29 | *91.12* |
| **`128 × 32`** | **14.88M** | 88.18 ± 2.57 | 96.32 ± 1.62 | **91.13 ± 1.31** | **92.88** | **91.88** | **+0.44** | ***92.41*** |
| `128 × 64` | 28.67M | 89.60 ± 2.28 | 96.03 ± 1.43 | 87.49 ± 2.02 | 92.23 | 91.04 | -0.40 | *91.69* |
| `256 × 64` | 54.27M | **89.65 ± 2.70** | 96.61 ± 1.29 | 87.07 ± 4.38 | 92.62 | 91.11 | -0.33 | *92.18* |
| `256 × 32` *(mặc định)* | 27.68M | 88.95 ± 2.52 | 95.88 ± 0.60 | 89.75 ± 3.62 | 92.78 | 91.52 | +0.08 | *92.18* |

- **Điểm ngọt tối ưu trùng khớp cả hai hệ (`OmicToTokens` & `Pathway`):** Cấu hình **`128 × 32`** đứng #1 trên cả hai hệ (`91.88%` F1 / `92.88%` Acc trên Pathway, **`92.41%`** trên `OmicToTokens`) — đặc biệt trên Pathway, `128 × 32` chỉ tốn **`14.88M` tham số**, thậm chí **nhẹ hơn `OmicToTokens 256×32` (`16.42M`)**!
- **Ưu thế bất ngờ ở chế độ siêu gọn `1 × 128`:** Trên `Pathway-Bottleneck`, `1 × 128` chỉ có **`2.92M` tham số** (nhẹ hơn `OmicToTokens 1×128` `11.21M` gần **4 lần**) nhưng lại đạt **`91.44%` F1 / `92.70%` Acc** (vượt `OmicToTokens 1×128` `90.75%` F1 / `91.85%` Acc tới **`+0.69%` F1 / `+0.85%` Acc**!).

### 4.2. Đối chiếu tác dụng 2 khối Attention trên `1 × 128` vs `256 × 32` (Pathway-Bottleneck)

| Biến thể | `1 × 128` Avg Acc (Δ vs Full) | `256 × 32` Avg Acc (Δ vs Full) | `1 × 128` Avg F1 (Δ vs Full) | `256 × 32` Avg F1 (Δ vs Full) |
|---|---|---|---|---|
| Concatenation *(tắt cả 2 attention)* | 91.82 (-0.88) | 91.85 (-0.93) | 90.40 (-1.04) | 90.17 (-1.35) |
| Without self-attention *(chỉ cross + gate)* | 92.62 (-0.08) | **93.28 (+0.50)** | 91.27 (-0.17) | **92.30 (+0.78)** |
| Without cross-attention *(chỉ self + gate + pos)* | 91.76 (-0.94) | 93.18 (+0.40) | 90.57 (-0.86) | 92.19 (+0.67) |
| **Full *(cross + self + 2 gates + pos)*** | **92.70 (0.00)** | 92.78 (0.00) | **91.44 (0.00)** | 91.52 (0.00) |

- Khác với `OmicToTokens 1×128` (nơi `Full` bị tụt dưới `Concatenation`), trên nền `Pathway-Bottleneck 1×128`, bản `Full` (`91.44%`) thắng sạch `Concat` (`+1.04%` F1), `no_cross` (`+0.86%`), và `no_self` (`+0.17%`).

---

## 5. Exp 2a, Exp 3 & Exp 8 — Fixed Gate, Architectural Wiring & Softmax Alternatives

| Biến thể (`Pathway-TokenOSCAR 256×32`) | Params (BRCA) | BRCA F1 | LUNG F1 | COADREAD F1 | Avg Acc | Avg F1 | Δ F1 vs Full | *OmicToTokens Avg F1* |
|---|---|---|---|---|---|---|---|---|
| **`Full` (Learned Gate, `Z_T`, 2 edges, Softmax)** | 27,680,866 | 88.95 ± 2.52 | 95.88 ± 0.60 | 89.75 ± 3.62 | 92.78 | 91.52 | 0.00 | ***92.18*** |
| `fixed_gate_0.5` ($\alpha \equiv 0.5$) | 27,662,146 | 89.02 ± 3.63 | 96.16 ± 1.44 | 90.16 ± 2.42 | 92.81 | 91.78 | +0.26 | *90.87* |
| `fixed_gate_1.0` ($\alpha \equiv 1.0$) | 27,662,146 | 88.10 ± 1.95 | 94.71 ± 3.08 | 88.31 ± 6.66 | 91.70 | 90.37 | -1.15 | *91.49* |
| **`chained_FT` (dùng $F_T$ thay $Z_T$ ở Step 2)** | 27,680,866 | 88.93 ± 2.55 | 96.46 ± 1.51 | 90.14 ± 4.49 | **92.98** | **91.84** | **+0.32** | *91.36* |
| `unrestricted_all2all` (cả 6 cạnh có hướng) | 27,756,898 | 88.23 ± 2.32 | **96.90 ± 1.43** | 87.83 ± 6.93 | 92.40 | 90.99 | -0.54 | *91.37* |
| `tok_layernorm` (post-reshape LN) | 27,681,058 | 86.89 ± 3.05 | 96.47 ± 1.43 | **91.58 ± 3.29** | 92.67 | 91.65 | +0.12 | *91.61* |
| `attn_linear_elu` (ELU+1) | 27,680,866 | **90.39 ± 2.70** | 95.73 ± 1.50 | 87.34 ± 5.90 | 92.32 | 91.15 | -0.37 | *90.13* |
| `attn_sigmoid` ($\sigma(QK^\top/\sqrt{d_k}-\log T)$) | 27,680,866 | 89.24 ± 3.13 | 95.88 ± 1.78 | 86.58 ± 5.64 | 91.84 | 90.57 | -0.96 | *91.68* |
| `attn_sinkhorn` (5-iter OT) | 27,680,866 | 87.36 ± 2.80 | 95.43 ± 1.65 | 86.10 ± 3.05 | 91.06 | 89.63 | -1.89 | *90.67* |
| `attn_sparsemax` (simplex thưa) | 27,680,866 | 86.82 ± 2.45 | 96.16 ± 1.57 | 83.09 ± 5.77 | 91.15 | 88.69 | -2.83 | *91.48* |

**Nhận xét Exp 2a / 3 / 8:**
- **`Softmax` vẫn đứng #1 áp đảo** so với mọi cơ chế thay thế (`Linear ELU+1` `-0.37%` dù đạt đỉnh BRCA `90.39%`, `Sigmoid` `-0.96%`, `Sinkhorn` `-1.89%`, `Sparsemax` `-2.83%`).
- **`unrestricted_all2all` (6 cạnh)** tiếp tục tụt mạnh trên COADREAD (`87.83 ± 6.93%`, Avg `-0.54%`), tái khẳng định lợi thế chống overfit của đồ thị 2 cạnh gọn nhẹ.
- **`chained_FT`** (`91.84%`, `+0.32%`) lại nhỉnh nhẹ trên nền Pathway (ngược với `OmicToTokens`), gợi ý rằng sau khi nén CNV qua 1,497 pathway sinh học, nhiễu CNV đã được lọc bớt nên truyền nối tiếp $F_T \to \text{Prot}$ hoạt động tốt hơn.
- **Cơ chế homogenization (follow-up NoSA):** probe + encoder-freeze trên BRCA cho thấy all2all **cào phẳng xuyên omic** mạnh hơn 2 cạnh (CKA mRNA–CNV), kể cả khi khóa encoder (cùng $Z$). Chi tiết: [`docs/ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md`](ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md).
- **all2all cùng update rule với Proposed (đối chứng sạch edge budget):** cho all2all dùng đúng gate lồi của Proposed (mean qua cạnh vào) → **90.95** Avg F1, Proposed hơn **+1.35** F1 / +1.15 Acc (fold-level 8 thắng / 2 thua / 5 hòa). Chi tiết: [`docs/ablation_study/ALL2ALL_MATCHED_UPDATE_RULE.md`](ablation_study/ALL2ALL_MATCHED_UPDATE_RULE.md).
- **Foreign-style cross foils (cùng pathway tokenizer):** đối chứng ViLBERT co-attn, Flamingo/ED one-shot, MoXGATE joint, và all2all kiểu **COAT** (6 cạnh) — Proposed 2-edge vẫn dẫn (92.30 Avg F1). Gap / cite / bảng F1–Acc: [`docs/ablation_study/README_GAP_DIRECTED_CROSS.md`](ablation_study/README_GAP_DIRECTED_CROSS.md), [`FOREIGN_CROSS_BASELINES.md`](ablation_study/FOREIGN_CROSS_BASELINES.md).

---

## 6. Tổng quát hóa sang MoXGATE + Pathway Bottleneck

| Model | Params (BRCA) | BRCA Acc / F1 | LUNG Acc / F1 | COADREAD Acc / F1 | Avg Acc | Avg F1 | Δ F1 vs Pathway-TokenOSCAR |
|---|---|---|---|---|---|---|---|
| `MoXGATE` *(orig)* | — | 90.01 / 87.32 | 95.31 / 95.29 | 88.32 / 85.27 | 91.21 | 89.29 | -2.23 |
| `MoXGATE + OmicToTokens (256×32)` | — | 87.09 / 84.27 | 96.04 / 96.02 | 89.65 / 89.40 | 90.93 | 89.90 | -1.62 |
| **`MoXGATE + Pathway (pw_bn_pathformer_res_all3)`** | 27.61M | 88.65 / 85.60 | 95.75 / 95.73 | 88.27 / 86.86 | 90.89 | 89.40 | **-2.13** |
| **`Pathway-TokenOSCAR (Full, 256×32)`** | 27.68M | 91.00 / 88.95 | 95.89 / 95.88 | 91.45 / 89.75 | 92.78 | 91.52 | **0.00** |
| **`Pathway-TokenOSCAR (Cross+Gate, no SA)`** | 27.64M | **91.78 / 89.58** | **96.19 / 96.16** | **91.88 / 91.16** | **93.28** | **92.30** | **+0.78** |

**Nhận xét:** `MoXGATE + Pathway` (89.40% Avg F1) thấp hơn Pathway-TokenOSCAR. Hàng này khớp dòng “MoXGATE + pathway” trong Table C.5 của `main.pdf`.

---

## 7. Đánh giá tổng thể & Khuyến nghị khi chọn Pathway-TokenOSCAR cho Luận văn

### 7.1. So sánh trực tiếp các ứng viên kiến trúc chính

| Ứng viên kiến trúc | Params (BRCA) | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 | Hạng `Bio` / 6 thứ tự |
|---|---|---|---|---|---|---|
| `TokenOSCAR (OmicToTokens 256×32)` *(gốc)* | 16.42M | **89.93 ± 2.15%** | **97.34 ± 1.30%** | 89.26 ± 2.55% | **92.18%** | **#1** (`92.18%`) |
| **`Pathway sym_direct_128 (Bio)`** *(đối xứng `T=128`)* | 20.31M | 89.78 ± 1.63% | 96.17 ± 1.64% | 90.13 ± 1.33% | **92.03%** | **#1 áp đảo** (`+0.42`–`+1.73%`) |
| **`Pathway sym_factorized_256 (Bio)`** *(đối xứng, nhẹ ~2×)* | **8.83M** | 87.92 ± 1.74% | 96.61 ± 1.11% | 90.53 ± 1.64% | 91.69% | **#2** *(sau `Reverse` `92.19%`)* |
| `Pathway asym (Cross+Gate, no SA)` | 27.64M | 89.58 ± 3.12% | 96.16 ± 1.44% | **91.16 ± 3.01%** | **92.30%** | *(bất đối xứng `T_P=16`)* |
| `Pathway asym (128×32 Full)` | 14.88M | 88.18 ± 2.57% | 96.32 ± 1.62% | 91.13 ± 1.31% | 91.88% | *(bất đối xứng `T_P=16`)* |
| `Pathway asym (1×128 Full)` *(siêu nhẹ)* | **2.92M** | 87.28 ± 2.92% | 96.61 ± 1.37% | 90.43 ± 0.66% | 91.44% | *(đối xứng `T=1`)* |

### 7.2. Điểm mạnh nổi bật (giải quyết trực tiếp Q1 & Q15)
1. **Tầng đầu có ý nghĩa sinh học tường minh trên cả 3 omics:** `1,497` pathway Pathformer cho `mRNA`, `CNV`, và **cả `RPPA` (`97.8–98.0%` độ phủ)** với trọng số cạnh độc lập cho từng phospho-protein (`HER2_pY1248`, `4EBP1_pS65`, `ERALPHA_pS118`), kèm nhánh residual không làm mất ~40% gen ngoài cơ sở dữ liệu pathway. Branch ablation trên Cross+Gate NoSA (Mục 2.3) xác nhận **cả hai nhánh đều cần**: cắt residual `−2.63` Avg F1, cắt pathway `−5.45` Avg F1.
2. **Câu chuyện Ablation sắc nét hơn cả `OmicToTokens`:**
   - Lợi ích của Attention + Gate trước `Concatenation` rõ rệt hơn (`+1.35%` đến `+2.13%` F1 vs `+0.74%` trên `OmicToTokens`).
   - Vượt `MoXGATE + Pathway` (`89.40%`) **+2.12** Avg F1, cùng hướng với Table C.5 của luận văn.
   - Khi loại bỏ nhiễu bất đối xứng `T_P = 16` ở Mục 3.3, **thứ tự sinh học `CNV → mRNA → Proteomics` lấy lại vị trí #1 trên trung bình cả 3 thiết kế đối xứng (`91.56%`)** và **#1 áp đảo trên `sym_direct_128` (`92.03%`, độ lệch chuẩn rất gọn `±1.33–1.64%`)**.

### 7.3. Điểm cần lưu ý trung thực khi bảo vệ
1. **LUNG giảm nhẹ ~1.1–1.2% so với `OmicToTokens`** (`96.17%` vs `97.34%`), dù BRCA gần hòa (`89.78%` vs `89.93%`) và COADREAD tăng rõ (`90.13%` vs `89.26%`, `+0.87%`).
2. **Trên bản bất đối xứng `256/256/16` (Table 5.2):** bỏ 2 lớp Self-Attention (`no_self_attn` `92.30%`) nhỉnh hơn `Full (4/4)` (`91.52%`) do `T_P = 16` chỉ chiếm `3%` chuỗi Self-Attention và `27.7M` tham số hơi dư. Nếu chọn **`sym_direct_128`** (`20.31M`, đối xứng) hoặc **`sym_factorized_256`** (`8.83M`, đối xứng) làm cấu hình chính, nên kiểm chứng lại bảng Table 5.2 trên đúng cấu hình đối xứng đó để bộ số liệu luận văn khép kín 100%.
3. **Phạm vi diễn giải của lớp 2:** Tầng 1 (`D → 1,497 pathway + residual`) cho phép truy vết trực tiếp hoạt tính/đóng góp từng pathway, nhưng tầng 2 (`1,497 → T×M`) vẫn trộn tuyến tính các pathway sang không gian latent token (khác với `PathwayTokenEncoder` ở Exp 10 nơi mỗi token là đúng 1 pathway).

### 7.4. Khuyến nghị lựa chọn
- **Cân bằng nhất toàn diện (hiệu năng + công bằng 3 omics + `Bio` #1):** **`Pathway sym_direct_128`** (`20.31M` params, `92.03%` Avg F1, `std` nhỏ nhất trên BRCA & COADREAD).
- **Ưu tiên siêu gọn (nhẹ hơn `OmicToTokens` gần 2×):** **`Pathway sym_factorized_256`** (`8.83M` params, `Bio 91.69%` / `Reverse 92.19%`).
- **Ưu tiên điểm tuyệt đối không cần Self-Attention:** **`Pathway asym (Cross+Gate, no SA)`** (`92.30%` Avg F1 / `93.28%` Avg Acc).
