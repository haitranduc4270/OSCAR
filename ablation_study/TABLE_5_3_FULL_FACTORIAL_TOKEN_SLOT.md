# Table 5.3 (Mở rộng 15/15 tổ hợp) — Ablation đầy đủ kể cả Token-Slot Embedding (`pos_embed`)

- **Giao thức:** Matched nested 5-fold CV (`seed = 42`, `max_epochs = 120`, `inner_val = 20%`, `StandardScaler` fit chỉ trên train, `use_original_for_proteomics = True`, `T = 256, M = 32, d_mid = 256, n_heads = 4`).
- **Dữ liệu nguồn:** `lightning_logs/token_oscar_ablation/report.json` (14 biến thể đã chạy trước + 1 biến thể mới chạy bổ sung `no_cross_attn_pos` để hoàn tất đủ **15/15** tổ hợp hợp lệ của 5 cờ `(Cross, Cross Gate, Self, Self Gate, Token-Slot)`).
- **Quy ước viết tắt:** `CA` = Ordered Cross-Attention, `CG` = Cross Gate, `SA` = 2-layer Transformer Self-Attention, `SG` = Self Gate, `TS` = Learnable Token-Slot Embedding (`pos_embed`).

---

## 1. Bảng đầy đủ 15/15 biến thể (Seed 42, 5-fold `mean ± std`, %)

### Panel A: Accuracy (%)

| Model variant | CA/CG | SA/SG | TS | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Full |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Concatenation | –/– | –/– | – | 90.02 ± 1.30 | 95.90 ± 1.43 | 90.08 ± 3.70 | 92.00 | −1.25 |
| Cross-attn only (no gate, no self) | ✓/– | –/– | – | 90.80 ± 1.35 | 95.90 ± 1.77 | 85.17 ± 4.50 | 90.62 | −2.63 |
| Without self-attention (cross + gate) | ✓/✓ | –/– | – | 90.22 ± 1.64 | 95.75 ± 1.56 | 88.73 ± 2.53 | 91.56 | −1.69 |
| Without cross-attn (self only, −TS) | –/– | ✓/– | – | 91.00 ± 1.69 | 96.77 ± 1.51 | 91.45 ± 4.31 | 93.08 | −0.17 |
| Without cross-attn (self only + TS) | –/– | ✓/– | ✓ | **91.39 ± 1.91** | 95.60 ± 1.53 | 89.66 ± 3.01 | 92.22 | −1.03 |
| Without cross-attn (self + gate, −TS) | –/– | ✓/✓ | – | 91.19 ± 1.97 | 97.21 ± 0.72 | 90.99 ± 2.01 | 93.13 | −0.12 |
| Without cross-attn (self + gate + TS) | –/– | ✓/✓ | ✓ | 90.60 ± 1.61 | 96.49 ± 1.87 | 90.97 ± 2.10 | 92.69 | −0.56 |
| Without both gates (−TS) | ✓/– | ✓/– | – | 91.19 ± 2.25 | 95.75 ± 1.94 | 89.66 ± 2.98 | 92.20 | −1.05 |
| Without both gates (+ TS) | ✓/– | ✓/– | ✓ | 91.19 ± 1.65 | 95.46 ± 1.41 | 90.55 ± 3.89 | 92.40 | −0.85 |
| Without cross gate (self gate, −TS) | ✓/– | ✓/✓ | – | 90.21 ± 1.66 | 96.04 ± 1.64 | 89.19 ± 2.94 | 91.82 | −1.43 |
| Without cross gate (self gate + TS) | ✓/– | ✓/✓ | ✓ | 89.43 ± 0.99 | 96.19 ± 1.17 | 91.41 ± 3.35 | 92.34 | −0.91 |
| Without self gate (cross gate, −TS) | ✓/✓ | ✓/– | – | 91.00 ± 1.69 | 94.73 ± 3.73 | **92.33 ± 2.73** | 92.69 | −0.56 |
| Without self gate (cross gate + TS) | ✓/✓ | ✓/– | ✓ | 91.00 ± 2.44 | 96.48 ± 1.57 | 90.98 ± 3.82 | 92.82 | −0.43 |
| Full (cross gate + self gate, −TS) | ✓/✓ | ✓/✓ | – | 91.19 ± 2.07 | 96.34 ± 1.67 | 91.89 ± 3.06 | 93.14 | −0.11 |
| **Full (cross gate + self gate + TS)** | **✓/✓** | **✓/✓** | **✓** | **91.39 ± 2.18** | **97.36 ± 1.28** | 91.00 ± 2.45 | **93.25** | **0.00** |

### Panel B: Macro-F1 (%)

| Model variant | CA/CG | SA/SG | TS | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Full |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Concatenation | –/– | –/– | – | 88.85 ± 2.08 | 95.87 ± 1.44 | 89.61 ± 4.79 | 91.44 | −0.74 |
| Cross-attn only (no gate, no self) | ✓/– | –/– | – | 89.90 ± 2.58 | 95.87 ± 1.79 | 83.04 ± 5.79 | 89.60 | −2.58 |
| Without self-attention (cross + gate) | ✓/✓ | –/– | – | 88.71 ± 1.83 | 95.72 ± 1.58 | 87.96 ± 3.96 | 90.80 | −1.38 |
| Without cross-attn (self only, −TS) | –/– | ✓/– | – | 89.56 ± 2.27 | 96.76 ± 1.52 | 88.81 ± 6.31 | 91.71 | −0.47 |
| Without cross-attn (self only + TS) | –/– | ✓/– | ✓ | **90.19 ± 2.12** | 95.59 ± 1.53 | 87.96 ± 3.76 | 91.25 | −0.93 |
| Without cross-attn (self + gate, −TS) | –/– | ✓/✓ | – | 90.02 ± 1.96 | 97.20 ± 0.73 | 88.88 ± 1.10 | 92.03 | −0.15 |
| Without cross-attn (self + gate + TS) | –/– | ✓/✓ | ✓ | 88.48 ± 2.54 | 96.46 ± 1.89 | 89.21 ± 3.41 | 91.38 | −0.80 |
| Without both gates (−TS) | ✓/– | ✓/– | – | 89.59 ± 2.75 | 95.73 ± 1.94 | 87.11 ± 3.94 | 90.81 | −1.37 |
| Without both gates (+ TS) | ✓/– | ✓/– | ✓ | 89.72 ± 2.63 | 95.44 ± 1.41 | 89.31 ± 5.85 | 91.49 | −0.69 |
| Without cross gate (self gate, −TS) | ✓/– | ✓/✓ | – | 88.00 ± 2.55 | 96.02 ± 1.65 | 86.63 ± 3.63 | 90.22 | −1.96 |
| Without cross gate (self gate + TS) | ✓/– | ✓/✓ | ✓ | 88.22 ± 1.43 | 96.17 ± 1.18 | 90.70 ± 4.12 | 91.70 | −0.48 |
| Without self gate (cross gate, −TS) | ✓/✓ | ✓/– | – | 89.31 ± 2.17 | 94.70 ± 3.76 | **91.34 ± 2.55** | 91.78 | −0.39 |
| Without self gate (cross gate + TS) | ✓/✓ | ✓/– | ✓ | 89.02 ± 3.63 | 96.46 ± 1.59 | 88.34 ± 5.31 | 91.27 | −0.91 |
| Full (cross gate + self gate, −TS) | ✓/✓ | ✓/✓ | – | 89.80 ± 2.86 | 96.31 ± 1.69 | 90.68 ± 3.77 | **92.26** | **+0.08** |
| **Full (cross gate + self gate + TS)** | **✓/✓** | **✓/✓** | **✓** | 89.93 ± 2.15 | **97.34 ± 1.30** | 89.26 ± 2.55 | 92.18 | 0.00 |

---

## 2. Đối chiếu trực tiếp 6 cặp `+token-slot` vs `−token-slot`

*(Hiệu số `Δ = (+token-slot) − (−token-slot)` trên đúng cùng 4 cờ còn lại)*

| Cấu hình nền (cố định `CA/CG/SA/SG`) | Δ Avg Acc | Δ Avg F1 | Δ F1 BRCA | Δ F1 LUNG | Δ F1 COADREAD |
|---|:-:|:-:|:-:|:-:|:-:|
| Without cross-attn (`self only`) | −0.86 | −0.46 | +0.63 | −1.16 | −0.84 |
| Without cross-attn (`self + gate`) | −0.45 | −0.65 | −1.54 | −0.74 | +0.33 |
| Without both gates (`CA + SA`) | +0.20 | +0.68 | +0.12 | −0.29 | +2.20 |
| Without cross gate (`CA + SA + SG`) | +0.53 | +1.48 | +0.22 | +0.15 | +4.07 |
| Without self gate (`CA + CG + SA`) | +0.13 | −0.51 | −0.30 | +1.76 | −2.99 |
| **Full (`CA + CG + SA + SG`)** | **+0.11** | **−0.08** | **+0.13** | **+1.03** | **−1.42** |
| **Trung bình 6 cặp** | **−0.06** | **+0.07** | **−0.12** | **+0.12** | **+0.22** |

---

## 3. Kết luận về mức độ quan trọng của Token-Slot Embedding (`pos_embed`)

1. **Hiệu ứng trung bình gần như bằng 0 (không phải thành phần quyết định):** Trung bình trên cả 6 cặp đối chứng, `+token-slot` chỉ lệch **−0.06% Acc** (thắng 4/6 cặp) và **+0.07% F1** (thắng 2/6 cặp). Riêng trên bản **Full**, `+token-slot` vs `−token-slot` gần như hòa nhau (**93.25% vs 93.14% Acc**; **92.18% vs 92.26% F1**).
2. **Phụ thuộc mạnh vào cấu hình nền (interaction effect):**
   - Khi **có Cross-Attention nhưng bỏ Cross Gate** (`CA=1, CG=0`), `token-slot` giúp rõ rệt (**+0.68%** và **+1.48% F1**, chủ yếu cứu COADREAD `+2.20%` đến `+4.07%` F1).
   - Khi **không có Cross-Attention** (`CA=0`), `token-slot` lại **làm giảm nhẹ** cả 2 cấu hình (**−0.46%** và **−0.65% F1**).
   - Khi **có đầy đủ Cross Gate + Self Gate** (`Full`), `token-slot` tăng nhẹ trên BRCA (`+0.13%`) và LUNG (`+1.03%`, giảm std ở cả 3 cohort: BRCA `±2.86 → ±2.15`, LUNG `±1.69 → ±1.30`, COADREAD `±3.77 → ±2.55`), nhưng giảm trên COADREAD (`−1.42%`).
3. **So sánh độ quan trọng với các khối khác:**
   - **Self-Attention** là khối quan trọng nhất (bỏ `SA` tụt **−1.38% đến −2.58% F1**).
   - **Cross Gate** quan trọng thứ hai khi có `CA` (bỏ `CG` tụt **−0.48% đến −1.96% F1**).
   - **Token-Slot Embedding** chỉ đóng vai trò **ổn định phụ trợ** (giảm phương sai fold trên bản Full, ~24.6K tham số = 0.15% tổng mô hình), **không** tạo ra bước nhảy điểm trung bình độc lập.
