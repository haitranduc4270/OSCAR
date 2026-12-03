# Trả lời lại các câu hỏi trong thread (theo paired Δ + 95% CI)

Cách đọc dùng trong file này (xem thêm `STATS_NOTE.md`):

- Báo cáo **mean Δ** và **95% CI** trên 5 fold bắt cặp.
- Mean Δ > 0: quan sát cao hơn trên các fold này.
- **CI chứa 0**: chưa establish outperform / chưa chứng minh khác biệt chắc.
- p chỉ là phụ.

Baseline OSCAR full: F1 **0.870 ± 0.034**.

---

## 1. Tình hình / kết quả thực nghiệm đang sao?

Đã chạy matched BRCA 5-fold cho ~18 variant (swap, overstack, order-clean).  
Điểm mean ổn định: trunk sạch / MoXGATE-like ~0.89–0.90; OSCAR full 0.87.  
Theo CI: **mọi contrast chính vs OSCAR đều CI cắt 0** → hướng điểm có, chứng minh chắc thì chưa.

## 2. MoXGATE khác OSCAR chỗ nào khiến nó cao hơn?

Khác thật sự (architecture):

- OSCAR: cascade có hướng + CLS (2 tầng).
- MoXGATE: modality SA + joint MHA + weight pool (1 path).

Không phải Focal: `oscar_focal` vs oscar Δ=+0.006, CI [−0.034, +0.046] (cắt 0).  
`moxgate_ce` còn nhỉnh `moxgate` một chút nhưng CI vs oscar cũng cắt 0.

## 3. MoXGATE có thật sự outperform OSCAR không?

Quan sát: `moxgate` ΔF1=**+0.023**, CI95 **[−0.012, +0.057]** (cắt 0).  
`moxgate_ce` Δ=**+0.030**, CI95 **[−0.031, +0.091]** (cắt 0).

**Trả lời:** Có, mean cao hơn; **chưa**, chưa đủ để chứng minh outperform chắc theo 95% CI.

## 4. OSCAR overstack 2 bước — có đúng không?

Hướng effect ủng hộ overstack, nhưng CI chưa “chốt”:

| Contrast | ΔF1 | 95% CI | Cắt 0? |
|----------|-----|--------|--------|
| `oscar_no_cross` (bỏ cascade) | +0.016 | [−0.026, +0.057] | có |
| `oscar_cascade_mean` (bỏ CLS TF) | +0.016 | [−0.041, +0.072] | có |
| `oscar_cls_1layer` | −0.002 | [−0.040, +0.037] | có |
| `cascade_stopgrad_cls` | −0.003 | [−0.042, +0.036] | có |
| `cascade_reverse` | +0.008 | [−0.022, +0.039] | có |
| `moxgate_cascade` vs `moxgate` | −0.021 | [−0.050, +0.007] | có |

**Trả lời:** Design insight vẫn đứng (bỏ 1 tầng / gắn cascade vào MoXGATE làm điểm xấu đi về mean).  
Theo CI: **chưa chứng minh chắc** từng Δ riêng; stopgrad/n_layers gần 0 → không ủng hộ “gradient phá cascade” hay “CLS hơi sâu”.

## 5. Đã tìm ra “cái đặc biệt” làm MoXGATE cao chưa?

Gần nhất với câu trả lời tích cực:

- `oscar_no_cross_modsa` vs oscar: Δ=+0.023, CI [−0.004, +0.049] (cắt 0, sát hơn các contrast khác).
- `oscar_no_cross_modsa` vs moxgate: Δ≈0.000, CI [−0.014, +0.015] → **tương đương quan sát với MoXGATE**.
- `modsa_symmetric` cùng mức ~0.900 mean.

**Trả lời:** Đặc biệt thực dụng = **bỏ cascade+CLS + (modality SA / joint sạch)** — không phải Focal hay order cứng.  
CI vs oscar vẫn cắt 0 → claim “đặc biệt đã chứng minh outperform” thì **chưa**.

## 6. Fusion sạch + tận dụng order được không?

| Contrast | Δ vs clean | 95% CI | Đọc |
|----------|------------|--------|-----|
| `ordered_bias` | −0.002 | [−0.018, +0.014] | ≈ clean |
| `soft_gate` | −0.003 | [−0.062, +0.057] | ≈ clean |
| `causal` | −0.019 | [−0.072, +0.034] | mean xấu hơn; CI cắt 0 |

**Trả lời:** Order mềm **đi cùng được** (không đổi điểm rõ). Order cứng **không giúp** (mean tụt). Không variant order nào có CI hoàn toàn khác 0 so với clean.

## 7. Chỉ đổi loss / chỉ đổi joint trên OSCAR có đủ không?

- Focal: CI cắt 0, Δ nhỏ.  
- `oscar_joint`: Δ≈−0.002, CI [−0.020, +0.016] → **không** phải nút thắt.

## 8. p=0.14 / “chưa đủ chứng minh” — nói lại bằng CI

Cùng một thông điệp với CI cắt 0:

> MoXGATE **quan sát cao hơn** OSCAR, nhưng khoảng bất định vẫn gồm “không khác” → **chưa chứng minh chắc** là outperform thật sự.

---

## Tóm tắt một câu cho cả thread

Trên BRCA matched 5-fold, hướng kết quả nhất quán (fusion sạch / bỏ overstack OSCAR tốt hơn full OSCAR về mean), nhưng **mọi claim outperform chính đều có 95% CI(Δ) chứa 0** — kể cả MoXGATE vs OSCAR — nên chỉ kết luận được mức **design evidence**, chưa phải **proven statistical outperform**.
