# Round 2 — thí nghiệm bổ sung cho phản biện (phần AI/ML)

Phạm vi: các câu hỏi phản biện về kiến trúc, thống kê và huấn luyện. Các câu thiên về sinh học (ý nghĩa gen, Enrichr, TBC1D31, double-dipping trên biomarker) được bỏ qua theo yêu cầu.

Giao thức: giống hệt matched nested 5-fold của luận văn (`train_token_oscar_matched.py`, `oscar_utils.run_oscar_fold`): inner 20% stratified, chọn epoch đầu tiên đạt inner-val macro-F1 cực đại, retrain trên 100% fold train, test một lần trên fold test. Seed 42 nếu không ghi khác. Std là độ lệch chuẩn quần thể (ddof = 0), như trong luận văn.

Môi trường: `.venv` (torch 2.14, CUDA, RTX 5090). Mọi số dưới đây đều lấy từ `experiments/round2/results/*.json`.

---

## 0. Kiểm tra tái lập trước khi chạy (quan trọng)

| Kiểm tra | Kết quả |
|---|---|
| Số tham số TokenOSCAR 256×32 hiện tại (BRCA) | 16,420,996 — khớp luận văn |
| Số tham số TokenOSCAR 128×32 hiện tại (BRCA) | 13,250,692 — khớp luận văn (13.25M) |
| Nguồn gốc số 89.31 / 94.70 / 91.34 trong `REPORT.md` và README | Là sweep `lightning_logs/token_oscar_sweep/t256_m32` có 16,390,148 tham số = kiến trúc hiện tại **nhưng tắt self-gate và positional embedding** (`use_self_gate=False, use_pos_embed=False`). Đây là phiên bản cũ, không phải mô hình trong luận văn. |
| Biến thể Concat khớp tham số (exp11) chạy trên code hiện tại | Code hiện tại báo lỗi `use_self_gate requires use_self_attention=True` với cấu hình Concat của exp11, nên exp11 có vẻ được chạy bằng phiên bản code cũ. Với `use_self_gate=False, use_pos_embed=False` số tham số khớp exp11 ở cả 3 cohort (16,398,385 / 18,045,497 / 18,038,816) và seed 42 tái lập đúng F1 của exp11 (87.06 / 95.73 / 84.77). |

---

## 1. Lựa chọn T (token count) lồng nhau — không cần huấn luyện thêm nhưng dùng dữ liệu từng fold

Câu hỏi: nếu chọn T bằng inner-validation thay vì mặc định 256, kết quả test có khác không? Hai ứng viên: T = 256 (exp5, seed 42) và T = 128 (chạy mới, `t128_seed42.json`), M = 32.

| Cohort | Cố định T=256 | Cố định T=128 | Lựa chọn lồng nhau (inner-val) | Oracle (dùng test, chỉ để tham chiếu) | Số fold chọn T=256 / 128 |
|---|---|---|---|---|---|
| BRCA | 89.93 ± 2.15 | 89.94 ± 2.34 | **90.15 ± 2.09** | 90.33 | 2 / 3 |
| LUNG | 97.34 ± 1.30 | 96.76 ± 1.52 | **96.91 ± 1.43** | 97.34 | 3 / 2 |
| COADREAD | 89.26 ± 2.55 | 90.53 ± 2.04 | **90.26 ± 2.03** | 91.26 | 3 / 2 |
| Trung bình 3 cohort | 92.18 | 92.41 | **92.44** | — | — |

Đọc kết quả: lựa chọn T bằng inner-validation không làm thay đổi đáng kể so với cố định 256 (92.44 so với 92.18). Vì vậy việc chọn 256 làm mặc định không tạo thiên vị lớn. Tuy nhiên, chỉ có hai ứng viên, và chênh lệch nhỏ hơn độ lệch chuẩn fold.

Kết quả T=128 khớp với bảng luận văn: Acc 91.19 / 96.77 / 91.44 và Avg F1 92.41. Đây là cùng kiến trúc hiện tại.

---

## 2. Concat khớp tham số: 3 seed, và độ ổn định của con số 91.44

Câu hỏi: con số Concat 91.44 (dmid 256, seed 42) có ổn định không? Concat khớp tham số (dmid 257) có vượt baseline không?

Avg macro-F1 (3 cohort) theo seed:

| Seed | TokenOSCAR 256×32 | Concat dmid 256 (không attn) | Concat khớp tham số (dmid 257) |
|---|---|---|---|
| 42 | 92.18 | 91.44 | 89.19 |
| 123 | 91.03 | 89.59 | 91.22 |
| 2024 | 92.30 | 90.63 | 91.58 |
| **Trung bình 3 seed** | **91.83** | **90.56** | **90.66** |

Nhận xét:
- Seed 42 là seed thuận lợi nhất cho Concat dmid 256 (91.44, so với trung bình 90.56). Số 91.44 không đại diện cho Concat.
- Concat khớp tham số có trung bình 3 seed 90.66, vẫn cao hơn MoXGATE (89.64) khoảng 1 điểm. Vậy khẳng định "Concat đã vượt baseline" vẫn đúng ở mức trung bình, nhưng biên độ chỉ khoảng 1 điểm, không phải 2 điểm.
- Khoảng cách TokenOSCAR − Concat khớp tham số ở mức trung bình 3 seed là **1.17 điểm**.

Kiểm định Nadeau–Bengio, TokenOSCAR − Concat khớp tham số (15 fold mỗi cohort):

| Cohort | Chênh lệch F1 | t | p | 95% CI |
|---|---|---|---|---|
| BRCA | +1.55 | 1.05 | 0.314 | [−1.63, +4.72] |
| LUNG | +0.83 | 0.99 | 0.340 | [−0.98, +2.64] |
| COADREAD | +1.14 | 0.36 | 0.726 | [−5.70, +7.98] |

Không cohort nào đạt p < 0.05. Chưa kể: 15 cặp không độc lập (3 seed chia cùng 5 partition), nên p thực tế còn lớn hơn.

Kết luận cho phản biện: mức đóng góp của cross/self-attention so với Concat khớp tham số là khoảng 1 điểm F1 (trung bình 3 seed), không có ý nghĩa thống kê ở từng cohort. Đây là kết quả mô tả.

---

## 3. Weight decay thật sự có tác dụng không? (BRCA, seed 42)

| Cấu hình (dropout 0.4) | F1 (5 fold) | chosen_epoch |
|---|---|---|
| wd = 1e-5 (mặc định) | 89.93 ± 2.15 | 42, 57, 28, 24, 27 |
| wd = 1e-2 | 90.29 ± 1.84 | 22, 51, 38, 50, 31 |
| wd = 1e-1 | 89.59 ± 1.95 | 43, 58, 25, 26, 27 |

Đọc kết quả:
- Ở wd = 1e-2 và 1e-1, `chosen_epoch` có thay đổi, nên weight decay có tác động lên quá trình huấn luyện.
- Nhưng tác động lên F1 test chỉ trong khoảng ±0.4, nhỏ hơn độ lệch chuẩn fold. Không có bằng chứng rằng weight decay cải thiện mô hình.
- Trước đây luận văn (Appendix B.9) kết luận dựa trên wd = 1e-4 và 1e-3. Với AdamW ở lr = 2e-4, wd = 1e-4 làm mọi fold giống hệt mặc định (đã kiểm tra), tức là gần như không có tác động. Kết luận cũ về weight decay không đáng tin, nên thay bằng bảng trên.

---

## 4. Kiểm tra rò rỉ bằng nhãn hoán vị (BRCA, seed 42)

Nhãn của cả train và test được hoán vị ngẫu nhiên, sau đó chạy đúng pipeline. Nếu pipeline không rò rỉ, F1 phải về mức ngẫu nhiên.

| | Macro-F1 | Accuracy |
|---|---|---|
| Nhãn thật | 89.93 ± 2.15 | 91.39 |
| **Nhãn hoán vị** | **23.37 ± 4.88** | **33.29** |

23.37 gần với mức ngẫu nhiên cho 4 lớp (khoảng 25). Accuracy 33 cao hơn 25 một chút do phân bố lớp không đều sau hoán vị. Không có rò rỉ thông tin từ test hay từ inner split sang nhãn.

---

## 5. Gate của TokenGatedFusion: có phụ thuộc đầu vào không?

Dùng checkpoint BRCA mặc định đã lưu (`lightning_logs/token_oscar_biomarker/fold_1..5.pt`), đánh giá trên fold test (511 bệnh nhân, mỗi bệnh nhân đúng một lần).

### 5a. Kiểm định Kruskal–Wallis ở cấp bệnh nhân (sửa nhận định trước đó)

Trước đây mình nói p = 1e-68 là pseudo-replication vì tính trên tọa độ. **Nhận định đó sai.** Kiểm tra lại cho thấy audit gốc (`exp2b`) đã tính KW trên giá trị trung bình của từng bệnh nhân (n = 511). Tính lại độc lập từ `brca_gate_coord_stats.csv` cho ra đúng cùng p-value.

| Gate | Trung bình theo bệnh nhân | SD giữa bệnh nhân | KW H | p (4 subtype) | eta²_H |
|---|---|---|---|---|---|
| mRNA (CNV→mRNA) | 0.5022 | 0.0022 | 109.8 | 1.19e-23 | 0.21 |
| Proteomics (mRNA→Prot) | 0.5209 | 0.0077 | 318.3 | 1.11e-68 | 0.62 |
| Self gate | 0.7711 | 0.0493 | 107.2 | 4.31e-23 | 0.21 |

Trung bình gate theo subtype (Proteomics): Basal 0.513, HER2 0.517, LumA 0.526, LumB 0.518.

Đọc kết quả: khác biệt giữa subtype là có ý nghĩa thống kê, nhưng về độ lớn chỉ khoảng 1 điểm phần trăm quanh 0.5. Ở cấp bệnh nhân, gate gần như hằng số.

### 5b. Phân rã phương sai ở cấp tọa độ (mới)

Với mỗi gate, phương sai được chia thành: vị trí (cùng một tọa độ cho mọi bệnh nhân = "mặt nạ học được"), bệnh nhân (trung bình khác nhau giữa bệnh nhân), và tương tác bệnh nhân × tọa độ (phần phụ thuộc đầu vào). Số liệu là trung bình trên 5 mô hình fold.

| Gate | Vị trí (mặt nạ cố định) | Bệnh nhân | Tương tác bệnh nhân × tọa độ |
|---|---|---|---|
| Cross, vào mRNA | 58.9% | 0.2% | 41.0% |
| Cross, vào Proteomics | 48.7% | 0.9% | 50.4% |
| Self gate | 46.0% | 6.1% | 47.9% |

Đọc kết quả:
- Khoảng một nửa phương sai ở cấp tọa độ là một mẫu cố định theo vị trí mà mô hình học được.
- Nửa còn lại là tương tác bệnh nhân × tọa độ. Đây là phần phụ thuộc đầu vào, không phải nhiễu, vì gate được tính ở chế độ eval (không dropout).
- Hiệu ứng chính theo bệnh nhân gần như bằng 0 với gate cross, nên không có "mức gate của bệnh nhân" đáng kể. Phần phụ thuộc đầu vào nằm ở cách gate phân bổ giữa các tọa độ.

Gợi ý diễn đạt: thay vì "gate kẹt quanh 0.5" hay "gate phụ thuộc bệnh nhân", nên viết "gate có thành phần cố định theo vị trí (~50–60% phương sai) và thành phần tương tác phụ thuộc đầu vào (~40–50%); giá trị trung bình theo bệnh nhân quanh 0.50–0.53".

---

## 6. Tổng kết theo câu hỏi phản biện (phần AI)

| Câu hỏi | Trả lời ngắn từ kết quả |
|---|---|
| Có chọn T trên test không? | Không cần: chọn T bằng inner-val cho 92.44, cố định 256 cho 92.18 (chênh lệch trong nhiễu). |
| Concat 91.44 có đáng tin không? | Không. Seed 42 là seed thuận lợi; trung bình 3 seed là 90.56. |
| Concat khớp tham số có vượt baseline không? | Trung bình 3 seed là 90.66, vượt MoXGATE (89.64) khoảng 1 điểm. |
| Attention đóng góp bao nhiêu? | Khoảng 1.2 điểm (TokenOSCAR − Concat khớp tham số, trung bình 3 seed), không có ý nghĩa thống kê theo cohort. |
| Weight decay có tác dụng không? | Có thay đổi epoch chọn, nhưng F1 test chỉ thay đổi trong ±0.4. Không có bằng chứng cải thiện. |
| Có rò rỉ không? | Không. Nhãn hoán vị cho F1 23.4, gần ngẫu nhiên. |
| Gate có phụ thuộc đầu vào không? | Một phần: ~50–60% là mặt nạ cố định theo vị trí, ~40–50% là tương tác bệnh nhân × tọa độ. Hiệu ứng theo bệnh nhân rất nhỏ. |
| KW trên gate có pseudo-replication không? | Không. Kiểm định đã tính trên trung bình bệnh nhân (n = 511). Nhận định trước đây là sai. |

---

## 7. Hạn chế

- Mỗi cấu hình có 3 seed (Concat, TokenOSCAR) hoặc 1 seed (T, weight decay, nhãn hoán vị). Các chênh lệch dưới ~1 điểm không đủ để kết luận.
- Các kiểm định Nadeau–Bengio dùng 15 cặp không độc lập, p-value thực tế lớn hơn.
- Lựa chọn T chỉ so sánh hai ứng viên (128, 256). Chưa thử M khác.
- Không tune siêu tham số cho baseline. Đây là hạn chế chưa khắc phục.
- Phân rã gate dùng checkpoint đã lưu của BRCA, không kiểm chứng trên LUNG/COADREAD.

---

## 8. RQ3: pathway prior, 3 seed, và đối chứng gom nhóm ngẫu nhiên

Script: `run_round2_pathway.py` (jobs `pw3_nosa`, `pw3_full`, `pw3_concat`, `unc_nosa`, `rand_all3`, `rand_hallmark`), `compile_round2_pathway.py`. Kết quả tổng hợp: `results/round2_pathway_summary.json`. Log: `logs/pathway_*.log`.

Cấu hình pathway "không self-attention" được build với `use_self_attention=False, use_self_gate=False, use_pos_embed=False`. Số tham số khớp suite (27,640,290 / 28,120,297 / 28,118,332 cho BRCA / LUNG / COADREAD) và kết quả seed 42 khớp chính xác với `pathway_ablation_suite` (92.30 avg).

### 8.1 Kiểm tra tất định (phát hiện trong quá trình chạy)

Cùng seed 42, cùng fold 1 BRCA, chạy hai lần:

| Cấu hình | Lần 1 | Lần 2 | Tất định? |
|---|---|---|---|
| Pathway all-3, Cross+Gate, không SA | 90.4584 | 90.4584 | Có |
| OmicToTokens full (có SA) | 89.4024 | 89.4024 | Có |
| Pathway all-3, full (có SA) | 91.3344 | 92.1744 | **Không** (cùng epoch 30) |
| Hallmark pw_bn, full (có SA) | 86.3711 | 90.1312 | **Không** |

Hệ quả:
- Các cấu hình pathway **có self-attention** không tất định trên GPU này. Nguyên nhân chưa xác định (nghi ngờ `index_add_` trong bottleneck pathway hoặc kernel attention). Nhiễu run-to-run trên một fold lên tới ~4 F1.
- Số Hallmark chạy lại seed 42 là 89.60, còn exp10 ghi 88.83. Chênh lệch này là nhiễu, không phải lỗi code.
- Không nên diễn giải chênh lệch dưới ~2 F1 cho các cấu hình pathway có SA. Cấu hình pathway không SA và OmicToTokens full tất định trên các fold đã kiểm tra, nên các so sánh có chúng đáng tin hơn về mặt này.

### 8.2 Pathway vs unconstrained, 3 seed

Macro-F1 trung bình 3 cohort (%):

| Cấu hình | seed 42 | seed 123 | seed 2024 | Trung bình |
|---|---|---|---|---|
| Pathway, Cross+Gate, không SA | 92.30 | 91.27 | 90.42 | **91.33** |
| Pathway, full (có SA) ⚠ nhiễu | 91.52 | 90.76 | 91.31 | 91.20 |
| Pathway, concat | 90.17 | 90.78 | 88.70 | 89.88 |
| OmicToTokens, Cross+Gate, không SA | 90.80 | 89.16 | 89.79 | 89.92 |
| OmicToTokens, full | 92.18 | 91.03 | 92.30 | **91.84** |
| OmicToTokens, concat | 91.44 | 89.59 | 90.63 | 90.55 |

Kiểm định Nadeau–Bengio trên cặp fold (45 cặp; theo cohort 15 cặp):

| So sánh | Δ F1 | p (45 cặp) | Ghi chú |
|---|---|---|---|
| Pathway no-SA − OmicToTokens no-SA | +1.42 | 0.56 | Thắng ở cả 3 seed (+1.5, +2.1, +0.6). BRCA +1.79, LUNG +0.59, COADREAD +1.86 (đều p > 0.2) |
| Pathway full − OmicToTokens full | −0.64 | 0.71 | Không có lợi ích của pathway khi có SA |
| Pathway no-SA − pathway concat | +1.44 | 0.36 | Thay cho "+2.13" ở seed 42 |
| Hiệu ứng SA, pathway (full − no-SA) | −0.13 | 0.95 | |
| Hiệu ứng SA, OmicToTokens (full − no-SA) | +1.92 | 0.33 | |
| OmicToTokens full − concat | +1.28 | 0.52 | |

Đọc kết quả:
- Pathway prior có xu hướng nhỏ nhưng nhất quán theo seed khi bỏ self-attention (+1.4 F1). Tuy nhiên, không có ý nghĩa thống kê, và cấu hình này có 27.6M tham số so với 16.4M của OmicToTokens.
- Với self-attention, pathway không mang lại lợi ích (−0.6 F1 so với OmicToTokens full). Mô hình mặc định OmicToTokens full vẫn có trung bình cao nhất (91.84).
- Claim cũ "pathway khuếch đại gating +2.13 so với concat" chỉ còn +1.44 ở mức 3 seed, và không có ý nghĩa thống kê.

### 8.3 Đối chứng gom nhóm ngẫu nhiên (seed 42)

Phép kiểm tra: giữ nguyên kích thước pathway, số cạnh, độ phủ và bậc của từng gen, chỉ hoán vị ngẫu nhiên danh tính gen. Nghĩa là câu hỏi "gen có thật sự nằm cùng pathway không?" được tách khỏi "cấu trúc thưa có giúp không?".

(a) Cấu hình all-3, Cross+Gate không SA (tất định):

| Gom nhóm | BRCA | LUNG | COADREAD | Avg |
|---|---|---|---|---|
| Sinh học (Pathformer 1,497 pw) | 89.58 | 96.16 | 91.16 | **92.30** |
| Ngẫu nhiên, lần 1 | 90.12 | 96.31 | 88.85 | 91.76 |
| Ngẫu nhiên, lần 2 | 88.99 | 96.61 | 87.24 | 90.95 |
| Ngẫu nhiên, trung bình | | | | 91.36 |

Sinh học − ngẫu nhiên: +0.94 (lần 1: +0.54, p = 0.72; lần 2: +1.35, p = 0.28).

(b) Hallmark pw_bn, full (không tất định, nên chỉ mang tính tham khảo):

| Gom nhóm | Avg |
|---|---|
| Sinh học (chạy lại) | 89.60 |
| Ngẫu nhiên, 3 lần | 87.90 / 87.09 / 87.50 (trung bình 87.50) |

Sinh học − ngẫu nhiên: +2.1, p = 0.27 đến 0.58.

Đọc kết quả:
- Gom nhóm sinh học nhỉnh hơn ngẫu nhiên khoảng 1 F1 ở (a), và khoảng 2 F1 ở (b), nhưng không có ý nghĩa thống kê.
- Gom nhóm ngẫu nhiên với cùng cấu trúc đã đạt 91.36, cao hơn OmicToTokens no-SA seed 42 (90.80). Điều này gợi ý phần lớn lợi ích của pathway encoder đến từ **cấu trúc bottleneck thưa**, không phải từ nội dung sinh học. Kết luận này chỉ dựa trên seed 42 và 2 lần hoán vị.

### 8.4 Trả lời RQ3 (cập nhật)

- Pathway prior không cải thiện độ chính xác khi có self-attention. Khi bỏ self-attention, pathway nhỉnh hơn khoảng 1.4 F1 nhưng không có ý nghĩa thống kê, và tốn gần gấp đôi tham số.
- Gom nhóm sinh học nhỉnh hơn gom nhóm ngẫu nhiên khoảng 1 F1, không có ý nghĩa thống kê. Phần lớn lợi ích quan sát được có thể đến từ cấu trúc thưa.
- Đánh giá tổng: đây là kết quả null có chỗ nhỉnh, không đủ để khẳng định "pathway biology giúp" hay "pathway biology không giúp".

### 8.5 Hạn chế của mục này

- Đối chứng ngẫu nhiên chỉ có 2 lần hoán vị (all-3) và 3 lần (Hallmark), mỗi lần một seed huấn luyện.
- Cấu hình pathway có SA không tất định. Các số pathway full (91.52 seed 42, 91.20 trung bình) và Hallmark (88.83 trong `exp10_results.json`) có nhiễu chưa được định lượng đầy đủ.
- Cần chạy lại pathway full với `torch.use_deterministic_algorithms` (hoặc tìm nguồn nhiễu) trước khi đưa các số này vào bảo vệ.

---

## 9. Homogenization: 2-edge vs all2all (Pathway NoSA)

Báo cáo: [`docs/ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md`](../../docs/ablation_study/HOMOGENIZATION_2EDGE_VS_ALL2ALL.md).

```bash
.venv/bin/python -m experiments.round2.homogenization_probe_pathway_nosa
.venv/bin/python -m experiments.round2.homogenization_freeze_encoder_pathway_nosa
```

Kết quả: `experiments/round2/homogenization_probe_pathway_nosa/`, `experiments/round2/homogenization_freeze_encoder_pathway_nosa/`.

---

## 10. Tái lập

```bash
# Huấn luyện (mỗi job là một process; có thể chạy song song)
.venv/bin/python experiments/round2/run_round2_train.py --job t128
.venv/bin/python experiments/round2/run_round2_train.py --job wd
.venv/bin/python experiments/round2/run_round2_train.py --job perm
.venv/bin/python experiments/round2/run_round2_train.py --job concat_seeds

# Phân tích (không huấn luyện lại)
.venv/bin/python experiments/round2/analyze_nested_T.py
.venv/bin/python experiments/round2/analyze_gate_patient_level.py
.venv/bin/python experiments/round2/analyze_gate_coords.py
.venv/bin/python experiments/round2/compile_round2.py
```

Thời gian tham khảo trên RTX 5090: job `t128` khoảng 12 phút, `wd` khoảng 13 phút, `perm` khoảng 9 phút, `concat_seeds` khoảng 15 phút (chạy song song bốn job).

File kết quả: `experiments/round2/results/` (`t128_seed42.json`, `wd_brca.json`, `perm_brca.json`, `concat_matched_seeds.json`, `nested_T_selection.json`, `gate_patient_level.json`, `gate_coord_decomposition.json`, `round2_summary.json`). Log: `experiments/round2/logs/`.
