# Gợi ý sửa đổi (trạng thái cập nhật)

File này liệt kê những chỗ nên sửa trong luận văn (`main.pdf` và file LaTeX nguồn, không có trong repo), `DEFENSE_QA_BANK.md`, `REPORT.md`, README. Mỗi mục ghi: vị trí, nội dung hiện tại, đề xuất sửa, và căn cứ (file kết quả trong `experiments/round2/`). Phần sinh học được bỏ qua theo yêu cầu, chỉ ghi ở mục cuối để tham khảo.

Số liệu mới: xem `experiments/round2/README.md`.

## Trạng thái hiện tại

| Mục | Trạng thái | Ghi chú |
|---|---|---|
| A1 Concat 91.44 | Đã làm trong `REPORT.md` (mục 7.1, commit `c328898`). Chưa làm trong LaTeX | DEFENSE Q2 đã có số 3 seed |
| A2 Bảng B.11 concat 89.19 | Đã có bảng 3 seed trong `REPORT.md` (mục 7.1). Chưa làm trong LaTeX | |
| A3 Weight decay | Đã làm trong `REPORT.md` (mục 7.4). Chưa làm trong LaTeX | DEFENSE phần đầu đã có số wd (bảng số liệu) |
| A4 Early stopping | Chưa làm ở đâu | Số 90.62 lấy từ `ablation_study/EXP13_*`, chưa thêm vào `REPORT.md` |
| A5 Gate | Đã làm trong `REPORT.md` (mục 7.5). Chưa làm trong LaTeX | DEFENSE Q3 đã có phân rã phương sai |
| A6 Std ddof và Nadeau–Bengio | Chưa làm trong `REPORT.md`. DEFENSE Q8 đã có | Thiếu ghi chú ddof = 0 trong `REPORT.md` |
| A7 Chọn T, bỏ câu "cố định trước" | Đã làm trong `REPORT.md` (mục 7.2). Chưa làm trong LaTeX | DEFENSE Q5 đã bỏ câu "cố định trước" |
| B1 Headline 89.31 trong REPORT | Đã sửa (commit `c328898`) | |
| B2 Thư mục `token_oscar_matched` | Chưa làm | Cần ghi rõ đường dẫn kết quả T = 128 |
| B3 Exp11 thiếu `use_self_gate=False` | Chưa làm | Cần sửa code `run_exp11_param_matched_controls.py` |
| B4 Số bảng trong DEFENSE | Chưa làm trong phần body cũ | Phần cập nhật Round 2 ở đầu file đã dùng số bảng của PDF |
| B5 Các Q cần cập nhật | Phần cập nhật Round 2 ở đầu `DEFENSE_QA_BANK.md` đã có Q1–Q9 mới, thêm Q17 (pathway) | Phần body cũ vẫn còn, được ghi là bị thay thế khi mâu thuẫn |
| Pathway (RQ3) | Đã có trong `REPORT.md` (mục 7.6, khám phá), `DEFENSE_QA_BANK.md` (Q17) | Cần cố định determinism trước khi dùng số pathway có self-attention |

Ghi chú: các file trong `experiments/` nằm trong `.gitignore` nên không có trong git.

---

## A. Ưu tiên cao (ảnh hưởng trực tiếp đến kết luận)

### A1. Concat 91.44 và câu "phần lớn margin có trước attention"
- **Vị trí:** Mục 5.2 và đoạn sau Table 5.3 (khoảng dòng 1879 và 1963–1964 của bản text); Section 5.10 kết luận (khoảng dòng 2597 và 2681); Chương 6.
- **Hiện tại:** "flat Concat (91.44%) already exceeds all five baselines … much of the margin comes from the tokenized encoder".
- **Đề xuất sửa:** Nêu rõ 91.44 là seed 42. Thêm trung bình 3 seed: Concat dmid 256 = 90.56, Concat khớp tham số (dmid 257) = 90.66. Viết: "Concat khớp tham số vượt MoXGATE khoảng 1 điểm (trung bình 3 seed); TokenOSCAR vượt Concat khớp tham số 1.17 điểm F1 (trung bình 3 seed), không có ý nghĩa thống kê ở từng cohort (Nadeau–Bengio p = 0.31, 0.34, 0.73)."
- **Căn cứ:** `round2/README.md` mục 2, `round2/results/round2_summary.json`.

### A2. Bảng B.11, dòng concat_256x32_matched (89.19)
- **Hiện tại:** một dòng với seed 42, trông như kết quả cuối.
- **Đề xuất sửa:** Thêm cột hoặc dòng "trung bình 3 seed: 90.66 (seed 42: 89.19; 123: 91.22; 2024: 91.58)". Ghi rõ đây là seed 42. Nếu nói đến sự nhạy với dmid 256→257, đừng gọi đó là "variance" mà nêu đúng: seed 42 của Concat dao động lớn giữa các seed.
- **Căn cứ:** `round2/results/concat_matched_seeds.json`.

### A3. Weight decay (Appendix B.9, Table B.13, Figure B.1 panel phải)
- **Hiện tại:** "sweep over weight decay" với wd = 1e-4 và 1e-3; kết luận "dropout là yếu tố điều chuẩn chủ lực" dựa một phần vào đó.
- **Vấn đề:** wd = 1e-4 cho kết quả giống hệt mặc định trên mọi fold (đã kiểm tra). Với lr = 2e-4 thì lr × wd quá nhỏ để có tác dụng ở wd = 1e-4 và 1e-3.
- **Đề xuất sửa:** Thay bằng wd ∈ {1e-5, 1e-2, 1e-1}: F1 89.93 / 90.29 / 89.59, khác nhau trong ±0.4 (nhỏ hơn std). Ghi rõ: weight decay có làm thay đổi epoch chọn nhưng không cải thiện F1. Kết luận về dropout vẫn có thể giữ, nhưng nên dựa trên dropout = 0.0 so với 0.4 (88.70 so với 89.93), không dựa trên wd.
- **Căn cứ:** `round2/README.md` mục 3, `round2/results/wd_brca.json`.

### A4. Early stopping (Table B.13, dòng "No EarlyStop")
- **Hiện tại:** Chỉ nói std 2.70 so với 2.15, và đặt lợi ích ở "phương sai thấp hơn".
- **Vấn đề:** Không có early stopping, F1 trung bình trên test là 90.62, cao hơn 89.93.
- **Đề xuất sửa:** Nêu thẳng: "Early stopping không làm tăng F1 trung bình trên test (90.62 không có early stopping so với 89.93); lợi ích là giảm phương sai giữa các fold. Quy tắc này được giữ cố định cho mọi mô hình và không chọn theo test."

### A5. Gate (Section 5.x, Appendix B.4, Figure 5.4, Q3)
- **Hiện tại:** "gate phụ thuộc bệnh nhân", "tỷ lệ > 0.5 khác theo subtype" (57–65%).
- **Đề xuất sửa:**
  1. Thêm kết quả phân rã phương sai: ~50–60% là mặt nạ cố định theo vị trí, ~40–50% là tương tác bệnh nhân × tọa độ, hiệu ứng chính theo bệnh nhân gần bằng 0.
  2. Nêu độ lớn: trung bình gate theo subtype chỉ khác khoảng 1 điểm phần trăm quanh 0.5 (Proteomics: Basal 0.513, LumA 0.526). Khác biệt có ý nghĩa thống kê (KW p = 1.1e-68) nhưng nhỏ về độ lớn.
  3. Giữ nguyên p-value KW, vì nó đã được tính trên trung bình theo bệnh nhân (n = 511).
- **Căn cứ:** `round2/README.md` mục 5, `round2/results/gate_coord_decomposition.json`, `round2/results/gate_patient_level.json`.

### A6. Mục "Nadeau–Bengio" và chú thích về std
- **Đề xuất sửa:**
  1. Ghi rõ std là độ lệch chuẩn quần thể (ddof = 0). Với 5 fold, sample SD lớn hơn khoảng 12% (2.15 → 2.40). Hoặc đổi sang sample SD.
  2. Ghi rõ 15 cặp (3 seed × 5 fold) không độc lập vì các seed chia cùng 5 partition; p-value thực tế lớn hơn. Kết luận "không có ý nghĩa thống kê" vẫn đúng.

### A7. Lựa chọn T (Table 5.5, Q4, Q5)
- **Hiện tại:** "256×32 được cố định trước khi chạy Table 5.4" (trong `DEFENSE_QA_BANK.md`); Table 5.5 (T×M) được báo cáo như một sweep post-hoc.
- **Vấn đề:** Không thể chứng minh "cố định trước". Git cho thấy con số headline đã đổi từ 89.31 sang 89.93 sau các thí nghiệm bổ sung.
- **Đề xuất sửa:** Bỏ câu "cố định trước". Thay bằng: "Lựa chọn T bằng inner-validation (T ∈ {128, 256}) cho 92.44, cố định 256 cho 92.18; chênh lệch nằm trong nhiễu, nên mặc định 256 không tạo thiên vị đáng kể." Nếu Table 5.5 có thêm cột này, sẽ rất mạnh.
- **Căn cứ:** `round2/results/nested_T_selection.json`.

---

## B. Nhất quán số liệu (cần sửa để không mâu thuẫn)

### B1. `REPORT.md` và README: headline 89.31 / 94.70 / 91.34
- **Vấn đề:** Đây là sweep cũ (`lightning_logs/token_oscar_sweep/t256_m32`), có 16,390,148 tham số. Đó là kiến trúc hiện tại nhưng **tắt self-gate và positional embedding**, không phải mô hình trong luận văn (16,420,996 tham số).
- **Đề xuất sửa:** Đổi về 89.93 / 97.34 / 89.26 (Avg 92.18), hoặc ghi rõ đây là ablation "không self-gate, không pos-embed". Dòng OSCAR (1×128) trong bảng README/REPORT đến từ script không có trong repo, nên xoá hoặc ghi chú.
- **Căn cứ:** `round2/README.md` mục 0.

### B2. `lightning_logs/token_oscar_matched/table.md` và README lệnh tái lập
- **Vấn đề:** Lệnh `train_token_oscar_matched.py --cohort all` (mặc định T = 256) ghi vào thư mục này, nhưng file hiện có là kết quả T = 128 (13.2M tham số). Người đọc chạy lại sẽ không thấy số khớp luận văn.
- **Đề xuất sửa:** Ghi rõ trong README đường dẫn kết quả của từng cấu hình, hoặc đổi tên thư mục theo T.

### B3. Exp11 (`experiments/run_exp11_param_matched_controls.py`)
- **Vấn đề:** Biến thể Concat không đặt `use_self_gate=False, use_pos_embed=False`, nên không chạy được với code hiện tại.
- **Đề xuất sửa:** Thêm hai tham số đó vào `build_variant`. Đã kiểm tra: số tham số và F1 seed 42 khớp exp11 (xem `round2/README.md` mục 0).

### B4. `DEFENSE_QA_BANK.md`: số bảng
- **Vấn đề:** Q&A bank dùng số bảng cũ. Ví dụ "Table 5.2" là ablation (PDF là Table 5.3), "Table 5.4" là T×M (PDF là Table 5.5), "Table 5.6" là Enrichr (PDF là Table 5.14).
- **Đề xuất sửa:** Dùng số bảng của PDF khi trả lời.

### B5. `DEFENSE_QA_BANK.md`: các câu trả lời cần cập nhật
- **Q2:** thay "91.44 vượt baseline" bằng số trung bình 3 seed (xem A1).
- **Q4 và Q5:** thay "cố định trước" bằng kết quả lựa chọn lồng nhau (xem A7).
- **Q3:** thêm phân rã phương sai gate (xem A5).
- **Q8:** thêm ghi chú std ddof = 0 (xem A6).
- **Q9:** thêm kết quả early stopping không làm tăng F1 trung bình (xem A4).
- **Q1:** nếu có hỏi về 16.42M tham số, nêu kết quả weight decay và nhãn hoán vị (xem `round2/README.md`).

---

## C. Đã sửa nhận định sai trước đó (không cần sửa luận văn)

- **Pseudo-replication trong kiểm định gate:** Mình đã nói KW p = 1e-68 tính trên tọa độ. Điều này sai. Audit gốc đã tính trên trung bình theo bệnh nhân (n = 511), kiểm tra lại cho ra cùng p-value. Không cần sửa kiểm định, chỉ sửa cách diễn đạt (A5).

---

## D. Chưa xử lý (không thuộc phần AI, hoặc cần thông tin bên ngoài)

Theo yêu cầu, các mục sinh học được bỏ qua, gồm: ánh xạ nhãn CMS trên COADREAD (không có nguồn trong repo; đếm nhãn 86/69/34/33 khớp CSV, nhưng ánh xạ sang CMS là giả định), phân tích Hallmark có dấu (thêm sau khi kết quả không dùng được), ý nghĩa sinh học của TBC1D31, và các trích dẫn 2025–2026 (DoGMA, CrossAttOmics, Lupi et al.) chưa được xác minh.

Riêng về ánh xạ nhãn CMS: nếu hội đồng hỏi, nên có nguồn gốc của mã nhãn 0–3 trước khi bảo vệ.
