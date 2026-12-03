# Kết luận chi tiết — BRCA matched 5-fold + paired Δ 95% CI (+ t/p phụ)

Protocol: outer 5-fold pre-split, inner 20% val, first-max val macro-F1, retrain, test 1 lần/fold.

**Cách đọc thống kê (chính):** paired mean Δ và **95% CI** (Student-t, df=4).  
Nếu CI(Δ) **chứa 0** → chưa establish outperform, dù mean Δ dương.  
p-value chỉ là chỉ số phụ / exploratory. Chi tiết: [`STATS_NOTE.md`](STATS_NOTE.md).

Baseline OSCAR full: **F1 = 0.870 ± 0.034**, Acc = 0.889 ± 0.026.

---

## 1. Nhìn tổng thể: ai hơn OSCAR, và “hơn” có đáng tin không?

Xếp theo **ΔF1 vs oscar** (effect size), kèm p:

| Hạng | Variant | F1 | ΔF1 | p | Đọc nhanh |
|------|---------|-----|-----|---|-----------|
| 1–2 | `moxgate_ce` / `modsa_symmetric` | 0.900 | **+0.030** | 0.24 | Điểm cao nhất; p chưa &lt;0.05 |
| 3 | `ordered_bias` | 0.898 | +0.028 | 0.21 | Clean + prior mềm ≈ clean |
| 4 | `soft_gate` | 0.897 | +0.027 | 0.13 | Tương tự; p thấp hơn một chút |
| 5–6 | `oscar_no_cross_modsa` / `moxgate` | 0.893 | +0.023 | **0.074** / 0.14 | Gần ngưỡng nhất (modSA+CLS) |
| 7–9 | bỏ 1 tầng OSCAR / cascade+joint | ~0.886 | +0.016 | 0.29–0.48 | Hướng overstack; chưa significant |
| … | focal / reverse / encode_mean / causal | 0.876–0.881 | +0.006…+0.011 | ≫0.05 | Ín hoặc lời ít |
| đáy | joint-only / CLS-1L / stopgrad / moxgate_cascade | ≤0.871 | ≈0 hoặc âm | ≫0.05 | Không cứu OSCAR |

**Ý chính:**  
Hướng điểm số rất nhất quán (trunk sạch / MoXGATE-like &gt; OSCAR full), nhưng với **chỉ 5 folds**, hầu hết khác biệt **không đạt p&lt;0.05**.  
Không được viết “significantly better”; chỉ được viết “consistent positive Δ, underpowered n=5”.

Gần significant nhất: **`oscar_no_cross_modsa`** (ΔF1 +0.023, p=0.074; Acc p=0.060) — đúng biến thể “bỏ cascade + thêm modality SA”.

---

## 2. Giả thuyết overstack của OSCAR — nói kỹ

OSCAR = **tầng 1 cascade có hướng** + **tầng 2 self-attn+CLS**.

| Thử nghiệm | Ý nghĩa cơ chế | Kết quả |
|------------|----------------|---------|
| `oscar_no_cross` | Bỏ tầng 1, giữ CLS | +0.016 F1, p=0.35 |
| `oscar_cascade_mean` | Giữ tầng 1, bỏ CLS Transformer | +0.016 F1, p=0.48 |
| `oscar_cascade_joint` | Tầng 1 + pool kiểu MoXGATE | +0.017 F1, p=0.29 |
| `oscar_cls_1layer` | Chỉ làm nông CLS (2→1 layer) | Δ≈0, p=0.91 |
| `cascade_stopgrad_cls` | Chặn grad tầng 2→1 (+aux) | Δ≈0, p=0.84 |
| `cascade_reverse` | Đảo chiều prior | +0.008, p=0.50 |
| `moxgate_cascade` | Nhét cascade+CLS vào MoXGATE | về gần OSCAR (0.871), vs moxgate Δ=−0.022 p=0.10 |

**Kết luận cơ chế (effect-size, không phải p&lt;0.05):**

1. **Hai tầng xếp nối tiếp đang dư.** Bỏ *một trong hai* đều +~1.6 điểm F1 — cùng hướng, lặp lại qua các lần chạy trước.  
2. **Không phải “CLS backprop phá cascade”.** Stopgrad không đổi điểm → lỗi nằm ở *cấu trúc thông tin / inductive bias chồng*, không phải gradient.  
3. **Không phải “CLS hơi sâu”.** Giảm n_layers không giúp; phải **bỏ hẳn** kiểu CLS-on-cascade hoặc bỏ cascade.  
4. **Prior chiều sinh học không phải báu vật trên BRCA.** Đảo chiều chỉ +0.008; bỏ cascade còn hơn.  
5. Khi gắn lại cascade+CLS lên backbone MoXGATE, điểm **tụt về OSCAR** — bằng chứng độc lập rằng stack đó hại, không phụ thuộc encoder OSCAR.

Về thống kê: các Δ overstack (~+0.016) **ổn định về dấu** nhưng p cao vì variance giữa folds lớn và n=5. Khoa học đủ để **định hướng thiết kế**; chưa đủ để **claim significance**.

---

## 3. Loss (Focal) và “chỉ đổi fusion” — nói kỹ

| So sánh | ΔF1 | p | Đọc |
|---------|-----|---|-----|
| `oscar_focal` vs oscar | +0.006 | 0.70 | Focal **không** giải thích gap |
| `moxgate_ce` vs `moxgate` | +0.007 | 0.61 | CE còn nhỉnh Focal một chút (không sig.) |
| `oscar_joint` vs oscar | −0.002 | 0.81 | Chỉ thay joint+weights trên encoder OSCAR **không** bắt kịp MoXGATE |

**Kết luận:** Gap OSCAR↔MoXGATE **không** đến từ Focal loss. Cũng không đủ khi chỉ thay khối attention cuối trên encoder OSCAR thuần. Cần **cả stack sạch** (đặc biệt modality SA + một lần fusion), không phải “đổi loss / đổi đúng một module”.

---

## 4. Fusion sạch + order mềm/cứng — nói kỹ

Trunk sạch: `modSA → joint MHA → modality weights` (`modsa_symmetric` / `moxgate_ce`) = **F1 0.900**, hạng cao nhất.

| Gắn order lên trunk sạch | Δ vs clean | p | Đọc |
|--------------------------|------------|---|-----|
| `ordered_bias` (attn bias mềm) | −0.002 | 0.75 | Trung tính |
| `soft_gate` (α·ordered residual) | −0.003 | 0.91 | Trung tính |
| `causal` (mask cứng) | −0.019 | 0.38 | Hại về điểm; chưa sig. |

**Kết luận thiết kế:**

- **Hiệu năng** lấy từ fusion 1 path sạch, không từ order.  
- Order **mềm** có thể giữ cho narrative paper mà **không đổi F1**.  
- Order **cứng** (causal / cascade) cùng họ với overstack OSCAR: làm nghèo mixing → điểm xuống.  
- Trên BRCA subtype, inductive bias CNV→mRNA→RPPA **không mang thêm tín hiệu phân loại** khi trunk đã đủ tốt.

---

## 5. “Cái đặc biệt” của MoXGATE là gì sau toàn bộ ablation?

Ghép các mảnh:

1. Bỏ cascade OSCAR → +~0.016 (hướng).  
2. Thêm modality SA + CLS (`oscar_no_cross_modsa`) → +0.023, **p gần 0.07**, và **≈ moxgate** (Δ vs moxgate ≈ 0, p=0.99).  
3. `modsa_symmetric` / `moxgate_ce` (joint + weights, CE) → +0.030 vs oscar.  
4. Focal / order cứng / cascade-on-MoXGATE → không phải nguồn thắng.

Vậy lợi thế thực dụng là:

> **Encoder + per-omic modality SA + đúng một lớp fusion đối xứng (joint + weight pool), loss CE ổn; không stack cascade+CLS; không phụ thuộc Focal hay causal order.**

MoXGATE “thắng” chủ yếu vì **tránh overstack và có modality SA**, không vì một trick loss hay biology-order cứng.

---

## 6. Giới hạn thống kê (bắt buộc nêu khi viết paper/report)

- **n=5** → CI rộng; Δ ~0.02–0.03 thường vẫn **overlap 0**.  
- CI chứa 0 / p≥0.05 ≠ “không khác”; chỉ là **chưa chứng minh chắc**.  
- Ví dụ `moxgate` vs `oscar`: mean ΔF1 dương nhưng 95% CI vẫn cắt 0 (cùng thông điệp với p≈0.14).  
- Nhiều so sánh cùng lúc → claim formal cần contrast pre-register hoặc chỉnh multiplicity.  
- Muốn CI hẹp hơn: multi-seed trên 5 fold, thêm cohort, hoặc tăng repeats.

---

## 7. Tóm tắt một đoạn (dùng được trong báo cáo)

Trên BRCA matched 5-fold, OSCAR full (cascade+CLS) đạt F1 0.870. Các biến thể fusion sạch kiểu MoXGATE (`modsa_symmetric` / `moxgate_ce`) đạt ~0.900 (+3 điểm); bỏ một tầng OSCAR hoặc thêm modality SA sau khi bỏ cascade cũng cải thiện ~1.6–2.3 điểm và cho hiệu ứng nhất quán. Paired t-test n=5 **không** cho p&lt;0.05 so với oscar (gần nhất `oscar_no_cross_modsa`, p≈0.07). Focal loss và joint-only trên encoder OSCAR không giải thích gap. Order sinh học dạng cứng (cascade/causal) không giúp hoặc làm hại điểm; order mềm trung tính. Kết luận thiết kế: ưu tiên **một đường fusion sạch + modality SA**, coi cascade+CLS là overstack; mọi claim “significant” cần thêm repeats vì n=5 underpowered.
