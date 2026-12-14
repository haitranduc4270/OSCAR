# README — Gap của directed 2-edge Cross+Gate (và vì sao không “app thẳng” các cross có sẵn)

Tài liệu trả lời dạng bảo vệ:

> *Đã có nhiều phương pháp cross-attention rồi, sao còn đề xuất cái mới? App thẳng không được à? Hay hơn chỗ nào — gap ở đâu?*

**Evidence chính:** cùng tokenizer `pw_bn_pathformer_res_all3`, chỉ đổi Stage-2 cross; protocol matched nested 5-fold, seed 42.  
Chi tiết số liệu / script: [`FOREIGN_CROSS_BASELINES.md`](FOREIGN_CROSS_BASELINES.md), `experiments/pathway_ablation_suite/foreign_cross/`.

---

## 1. Gap không phải “chưa ai làm cross”

Cross-attention **đã có** và đã vào multi-omics / multimodal. Gap trên bài này là chỗ khác:

> Sau khi có **token interface theo pathway (+ residual)** trên **3 omic matched, N nhỏ, scale lệch**, cần một operator trao đổi **có hướng + ngân sách cạnh thưa (2 cạnh) + gate**, chứ không mặc định lấy các mẫu cross phổ biến (hai chiều, one-shot query-all, joint `Q=K=V`, hoặc đủ 6 cạnh).

Nói ngắn: **không invent “cross”**; invent **công thức Stage-1 pathway + Stage-2 directed compact Cross+Gate** cho đúng setting.

Central Dogma chỉ là **prior chọn chiều mặc định**, không phải claim “Bio unique tuyệt đối” (reverse chỉ lệch nhẹ trên Avg F1).

---

## 2. Đặc trưng dữ liệu → vì sao cross “quen” ngôn ngữ / ảnh–video khó áp ổn

### 2.1. Dữ liệu bài toán này cần gì ở Stage-2

| Đặc trưng data | Hệ quả lên cách trộn |
|---|---|
| 3 lớp phân tử **cùng bệnh nhân** (CNV → mRNA → protein), tín hiệu **bổ sung nhưng lệch phủ / lệch chiều** | Cần trao đổi **có hướng + có kiểm soát**, tránh view nhiễu/ít mẫu rewrite lung tung view mạnh |
| **N nhỏ** (`≈ 222–682` / cohort) | Mỗi cạnh / mỗi chiều mở thêm là thêm chỗ overfit; **ngân sách cạnh nên thưa** |
| Sau Stage 1: **nhiều pathway token / omic** (chưa nén 1 số) | Cross phải chịu được chuỗi dài + structure trong omic; không mặc định “3 summary rồi joint là xong” |

### 2.2. Chuỗi ngôn ngữ / ảnh–video “nuôi” inductive bias thế nào

**Chuỗi ngôn ngữ (Transformer ED).**  
Token rời rạc, cú pháp/ngữ nghĩa lặp lại trên **corpus cực lớn**; hai phía (nguồn–đích) thường **cùng họ tín hiệu** (đều là chữ). Cross một chiều decoder←encoder học được vì có đủ mẫu để ước lượng “chữ nào hỏi chữ nào”.  
→ Trên omic N nhỏ: không có corpus tương đương; CNV/mRNA/RPPA **không đồng cấu trúc như hai câu cùng ngôn ngữ**, nên chỉ mang cơ chế `Q←K,V` thì được, nhưng **không** mặc định mở rộng thành mọi kiểu nối dày.

**Ảnh / video + text (ViLBERT, Flamingo).**  
Ảnh/video có cấu trúc không gian–thời gian dày đặc; text là chuỗi ký hiệu; cặp ảnh–câu thường đến từ **pretrain quy mô web**. Co-attn hai chiều hoặc LM hỏi visual tokens sống nhờ (i) lượng cặp khổng lồ, (ii) hai modality đã được encoder riêng rất mạnh, (iii) mục tiêu căn–sinh / VQA chịu được trao đổi đối xứng hoặc query-all vào visual memory.  
→ Trên TCGA matched: **không pretrain kiểu đó**; RPPA chỉ ~trăm feature trong khi mRNA/CNV ~chục nghìn; mở **hai chiều** hoặc **một phát hỏi concat mọi omic** dễ biến thành trộn quá mạnh khi N chỉ vài trăm.

**Omic nhưng đã nén + trộn dày (MoXGATE joint, COAT 6 cạnh).**  
Mỗi assay thường đã thành **1 (hoặc ít) vector** rồi mới `Q=K=V` hoặc đủ mọi cặp hướng — giả định “phần chi tiết trong omic đã gói xong”, Stage-2 chỉ cần hòa trộn mức modality.  
→ Bài mình **cố giữ chuỗi pathway token** đúng để Stage-2 còn chọn nhóm gen/pathway; vì vậy joint ngay trên 3 pool hoặc mở 6 cạnh là **đổi giả định dữ liệu** (bỏ độ phân giải / mở max exchange) chứ không chỉ đổi tên layer.

### 2.3. Map paper → impl đã chạy

| Nhóm | Paper (cite + link) | Inductive bias “hợp” với data gốc | Impl trên pathway tokenizer |
|---|---|---|---|
| **A. Directed** | Transformer ED — https://arxiv.org/abs/1706.03762 | Hai chuỗi cùng họ, data lớn | **Proposed:** giữ directed, **siết** thành 2 cạnh Bio + gate |
| | Flamingo — https://arxiv.org/abs/2204.14198 | Visual memory lớn + LM pretrained | **`decoder_primary`:** mRNA hỏi `concat(CNV,Prot)` |
| **B. Co-attn** | ViLBERT — https://arxiv.org/abs/1908.02265 | Ảnh–text, pretrain lớn, trao đổi 2 chiều | **`coattn_bidir`:** 4 cạnh hai chiều |
| **C. Joint** | MoXGATE — https://arxiv.org/abs/2506.06980 | Mỗi omic đã summary | **`moxgate_joint`:** 3 pool → `Q=K=V` |
| **D. 6 cạnh** | COAT — https://thesai.org/Publications/IJACSA | Đủ mọi cặp hướng ở mức modality | **`all2all`:** wiring 6 cạnh |
| **Off** | — | — | **Concat** |

---

## 3. Vì sao không chỉ “app thẳng”?

1. **Vì bias của họ gắn với cách data “sống”** (mục 2.2): corpus lớn + modality đồng cấu trúc (ngôn ngữ), hoặc ảnh–text + pretrain, hoặc omic đã nén / cho phép trộn max. Data luận văn **N nhỏ + lệch scale + còn pathway tokens** nên cùng một lớp cross sẽ mang theo giả định không khớp.
2. **Vẫn đo trên đúng data của mình.** Cấy analogue lên cùng pathway tokenizer → vẫn thua Proposed (mục 4): không dừng ở lập luận domain, mà **đổi cách nối trên chính TCGA pathway-token cũng không hơn**.
3. **Không phủ nhận paper kia.** Chỉ nói: trên fingerprint data này, **directed 2-edge + gate** khớp hơn các mẫu cross được “nuôi” bởi ngôn ngữ lớn / V&L / summary+dense.

---

## 4. Kết quả (F1 & Acc từng cohort)

Δ so với Proposed. Dòng Proposed / Concat / all2all lấy suite; các foil foreign từ `foreign_cross/`.

### Macro-F1 (%)

| Variant | Nhóm | BRCA | LUNG | COADREAD | Avg F1 | Δ |
|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge Cross+Gate** | A (2-edge) | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | **92.30** | 0 |
| ViLBERT-style co-attn bidir | B | 88.75±3.03 | 95.58±1.80 | 87.25±4.32 | 90.53 | −1.77 |
| Flamingo/ED one-shot | A (one-shot) | 87.34±3.53 | 95.73±2.00 | 88.32±2.37 | 90.46 | −1.84 |
| MoXGATE joint on pathway | C | 87.00±3.40 | 96.17±1.27 | 82.64±7.85 | 88.60 | −3.70 |
| COAT-style all2all 6-edge *[suite]* | D | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | −1.17 |
| Concat (no cross) *[suite]* | off | 86.08±1.18 | 96.46±1.27 | 87.98±3.27 | 90.17 | −2.13 |

### Accuracy (%)

| Variant | Nhóm | BRCA | LUNG | COADREAD | Avg Acc | Δ |
|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge Cross+Gate** | A (2-edge) | 91.78±2.20 | 96.19±1.42 | 91.88±1.84 | **93.28** | 0 |
| ViLBERT-style co-attn bidir | B | 90.80±2.02 | 95.60±1.79 | 89.63±1.88 | 92.01 | −1.27 |
| Flamingo/ED one-shot | A (one-shot) | 90.22±2.22 | 95.75±1.98 | 89.65±2.26 | 91.87 | −1.41 |
| MoXGATE joint on pathway | C | 89.43±2.65 | 96.19±1.26 | 85.17±6.33 | 90.27 | −3.02 |
| COAT-style all2all 6-edge *[suite]* | D | 90.22±1.07 | 95.60±1.90 | 91.88±2.33 | 92.57 | −0.72 |
| Concat (no cross) *[suite]* | off | 89.43±1.42 | 96.48±1.26 | 89.63±2.35 | 91.85 | −1.43 |

### Combined (F1 / Acc)

| Variant | BRCA F1 | BRCA Acc | LUNG F1 | LUNG Acc | COADREAD F1 | COADREAD Acc | Avg F1 | Avg Acc |
|---|---|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge** | 89.58±3.12 | 91.78±2.20 | 96.16±1.44 | 96.19±1.42 | 91.16±3.01 | 91.88±1.84 | **92.30** | **93.28** |
| ViLBERT co-attn bidir | 88.75±3.03 | 90.80±2.02 | 95.58±1.80 | 95.60±1.79 | 87.25±4.32 | 89.63±1.88 | 90.53 | 92.01 |
| Flamingo/ED one-shot | 87.34±3.53 | 90.22±2.22 | 95.73±2.00 | 95.75±1.98 | 88.32±2.37 | 89.65±2.26 | 90.46 | 91.87 |
| MoXGATE joint | 87.00±3.40 | 89.43±2.65 | 96.17±1.27 | 96.19±1.26 | 82.64±7.85 | 85.17±6.33 | 88.60 | 90.27 |
| COAT-style all2all | 87.58±1.58 | 90.22±1.07 | 95.58±1.92 | 95.60±1.90 | 90.22±4.60 | 91.88±2.33 | 91.13 | 92.57 |
| Concat | 86.08±1.18 | 89.43±1.42 | 96.46±1.27 | 96.48±1.26 | 87.98±3.27 | 89.63±2.35 | 90.17 | 91.85 |

---

## 5. Cái mới “hay hơn” map sang gap nào

| Gap cần trả lời | Foil | Proposed hơn (Avg F1) |
|---|---|---:|
| Một chiều vs hai chiều | ViLBERT-style bidir | **+1.77** |
| Directed chain 2 bước vs one-shot query-all | Flamingo/ED-style | **+1.84** |
| Directed thưa vs joint không hướng | MoXGATE joint | **+3.70** |
| 2 cạnh vs đủ 6 cạnh (COAT-style) | all2all | **+1.17** |
| Có exchange có kiểm soát vs tắt cross | Concat | **+2.13** |

---

## 6. Đoạn nói miệng (~40s)

> Cross trong Transformer/Flamingo/ViLBERT được thiết kế quanh data có **corpus lớn** và modality **cùng họ hoặc ảnh–text đã pretrain** — đủ mẫu để học trao đổi dày hoặc hai chiều. Data em là **bảng omic N nhỏ, lệch chiều**, sau Stage 1 còn **pathway tokens**, nên mở co-attn hai chiều, query-all, joint trên 3 summary, hay đủ 6 cạnh là mang bias “data lớn / đã nén / trộn max” sang chỗ dễ overfit. Em vẫn cấy các analogue đó trên cùng tokenizer; chúng thua Bio 2-edge. Vì vậy đề xuất là **directed 2 cạnh + gate** khớp fingerprint data này, không phải invent cross từ đầu.

---

## 7. File liên quan

| File | Nội dung |
|---|---|
| [`FOREIGN_CROSS_BASELINES.md`](FOREIGN_CROSS_BASELINES.md) | Taxonomy + cite + bảng kết quả foreign run |
| `experiments/run_pathway_foreign_cross_baselines.py` | Script foil |
| `experiments/pathway_ablation_suite/foreign_cross/` | `results.json`, `summary.md` |
| [`HOMOGENIZATION_2EDGE_VS_ALL2ALL.md`](HOMOGENIZATION_2EDGE_VS_ALL2ALL.md) | Cơ chế hỗ trợ 2-edge vs 6-edge (CKA) |
