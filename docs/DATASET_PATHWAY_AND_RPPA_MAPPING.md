# Tài nguyên ngoài TCGA dùng trong proposed method

Tài liệu này mô tả **hai nguồn phụ trợ** mà proposed method (`pw_bn_pathformer_res_all3` + Bio 2-edge Cross+Gate) dùng ngoài bộ omics TCGA matched (CNV / mRNA / Proteomics–RPPA trên BRCA, LUNG, COADREAD). Mục đích: viết vào mục **Dataset / Biological priors** của báo cáo.

| # | Tài nguyên | Vai trò trong proposed |
|---|---|---|
| 1 | **Pathformer pathway database** (`1,497` pathway) | Định nghĩa membership gen → pathway cho lớp bottleneck thưa Stage-1 |
| 2 | **Ánh xạ RPPA antibody → HGNC** (curated) | Cho phép Proteomics (RPPA) dùng chung graph pathway với mRNA/CNV |

Không nằm trong proposed (chỉ ablation / đối chứng): MSigDB Hallmark (`50`), PathCNN KEGG (`146`), tự build MSigDB C2 CP.

---

## 1. Cơ sở dữ liệu pathway Pathformer

### 1.1. Nguồn & trích dẫn

- **Tên dùng trong code:** `source="pathformer"` (`models/pathway_tokenizer.py` → `PATHWAY_FILES["pathformer"]`).
- **File local:** `third_party/pathformer/reference/Pathformer_pathway.txt`
- **Xuất xứ:** bản pathway reference đi kèm Pathformer (Liu et al.; repo [lulab/Pathformer](https://github.com/lulab/Pathformer); file reference cũng nằm trên Zenodo record của nhóm Pathformer).
- **Cách dùng trong OSCAR:** chỉ lấy **danh sách pathway → tập gen HGNC**. Không dùng trọng số gene–pathway, ma trận crosstalk, hay mô hình Pathformer gốc.

### 1.2. Thành phần & thống kê file

File TSV, mỗi dòng một pathway:

| Cột chính | Ý nghĩa |
|---|---|
| `name` | Tên pathway (thường mang prefix nguồn: `REACTOME_…`, `KEGG_…`, `PID_…`, `BIOCARTA_…`) |
| `gene` | Danh sách gen HGNC, phân tách bằng dấu phẩy |
| `length` | Số gen trong pathway (theo bản Pathformer) |

Thống kê trên bản đang gắn trong repo:

| Đại lượng | Giá trị |
|---|---|
| Số pathway $P$ | **1,497** |
| Số gen HGNC duy nhất trong DB | **11,577** |
| Kích thước pathway (min / median / mean / max) | **15 / 35 / 57.9 / 1,375** |

Phân bố theo prefix tên (proxy cho nguồn gốc sinh học của từng entry):

| Nguồn (prefix) | Số pathway | Tỷ lệ |
|---|---:|---:|
| **Reactome** (`REACTOME_`) | 981 | 65.5% |
| **PID** (`PID_`) | 187 | 12.5% |
| **KEGG** (`KEGG_`) | 178 | 11.9% |
| **BioCarta** (`BIOCARTA_`) | 151 | 10.1% |
| **Tổng** | **1,497** | 100% |

> Ghi chú báo cáo: đây là **một bản gộp sẵn** của Pathformer (Reactome + KEGG + PID + BioCarta), không phải bốn file GMT riêng tự hợp nhất trong pipeline OSCAR.

### 1.3. Cách load trong code

`load_pathway_sets("pathformer")` đọc TSV, chuẩn hóa mọi symbol về **uppercase HGNC**, trả về `dict[pathway_name → set[gene]]` (đã sort theo tên pathway). Spec cạnh thưa cho từng omic được dựng bằng `build_pathway_spec(feature_names, pathway_dict, feature_mapper=…)`:

- Mỗi feature (gen / antibody) khớp được với ít nhất một gen trong một pathway → tạo cạnh `(feature_idx → pathway_idx)`.
- Feature không khớp pathway nào → vào tập `unmapped_idx` (nhánh residual của tokenizer).
- Khởi tạo trọng số cạnh fan-in $1/\sqrt{\deg_p}$ trong `PathwayBottleneckToTokens`.

### 1.4. Độ phủ trên đúng feature TCGA của proposed

Đo trên cột feature của fold train (matched folds), cùng hàm `build_pathway_spec` như lúc train:

| Cohort | Omic | # feature | # mapped | Coverage | # cạnh gen–pathway | # pathway active |
|---|---|---:|---:|---:|---:|---:|
| **BRCA** | mRNA | 19,580 | 11,407 | **58.26%** | 84,847 | 1,497 |
| | CNV | 19,273 | 11,345 | **58.86%** | 84,611 | 1,497 |
| | Proteomics (RPPA)* | 223 | 218 | **97.76%** | 8,459 | 1,055 |
| **LUNG** | mRNA | 20,530 | 10,615 | **51.70%** | 78,152 | 1,496 |
| | CNV | 24,776 | 10,877 | **43.90%** | 79,240 | 1,496 |
| | Proteomics (RPPA)* | 180 | 176 | **97.78%** | 7,174 | 993 |
| **COADREAD** | mRNA | 20,530 | 10,615 | **51.70%** | 78,152 | 1,496 |
| | CNV | 24,776 | 10,877 | **43.90%** | 79,240 | 1,496 |
| | Proteomics (RPPA)* | 153 | 150 | **98.04%** | 4,967 | 1,021 |

\*Proteomics dùng mapper mục 2 bên dưới trước khi khớp pathway.

**Hệ quả cho tokenizer proposed:**

- mRNA / CNV: bottleneck pathway **1,497-dim** + residual unmapped **`U = 64`** → concat **1,561-dim**, rồi bung token `(T=256, M=32)`.
- Proteomics: cùng **1,497** pathway + residual **`U = 16`** → **1,513-dim**, bung `(T=16, M=32)`.
- ~**40–56%** gen mRNA/CNV nằm ngoài Pathformer nên **nhánh residual là bắt buộc** nếu muốn không cắt mất marker ngoài curated pathways (branch ablation: cắt residual −2.63 Avg F1; cắt pathway −5.45 Avg F1).

### 1.5. Đoạn có thể dán vào mục Dataset

> Ngoài dữ liệu omics TCGA, phương pháp đề xuất sử dụng cơ sở pathway của Pathformer gồm **1,497** pathway gộp từ **Reactome, KEGG, PID và BioCarta** (file `Pathformer_pathway.txt`). Membership gen–pathway được dùng để xây lớp chiếu thưa gene→pathway; các gen không thuộc pathway nào được giữ qua nhánh residual. Trên ba cohort matched, độ phủ Pathformer khoảng **52–59%** với mRNA, **44–59%** với CNV, và **≈98%** với RPPA sau khi ánh xạ antibody→HGNC.

---

## 2. Ánh xạ RPPA (Proteomics) → HGNC

### 2.1. Vì sao cần mapper riêng

- Feature **mRNA / CNV** trong CSV đã là **ký hiệu gen HGNC** → khớp thẳng vào Pathformer.
- Feature **Proteomics** là **tên kháng thể / phospho-protein kiểu TCPA–RPPA**, không đồng nhất HGNC:
  - BRCA: dạng gọn (`4EBP1_pS65`, `HER2_pY1248`, `1433EPSILON`).
  - LUNG: kèm hậu tố validation TCPA (`4E-BP1_pS65-R-V`, `14-3-3_epsilon-M-C`).
  - COADREAD: phần lớn đã gần HGNC (`EIF4EBP1`, `YWHAE`), một số alias còn lại.

Không có bước này thì hầu hết RPPA sẽ rơi vào `unmapped` và **không** tham gia cấu trúc pathway chung với hai omic kia.

### 2.2. Vị trí trong code

| Thành phần | Vị trí |
|---|---|
| Bảng alias curated | `RPPA_ALIAS_TO_GENES` trong `models/pathway_tokenizer.py` (**113** khóa) |
| Hàm chuẩn hóa + tra cứu | `rppa_feature_to_genes(feature_name)` |
| Gắn vào pathway graph | `build_pathway_spec(..., feature_mapper=rppa_feature_to_genes)` khi build spec Proteomics |

### 2.3. Quy tắc chuẩn hóa tên feature (trước khi tra bảng)

Thứ tự trong `rppa_feature_to_genes`:

1. Giữ nguyên trường hợp đặc biệt **`NKX2-1`** (HGNC có dấu gạch ngang thật).
2. Gỡ hậu tố validation TCPA: `-[RMG]-[VCE]` (ví dụ `-R-V`, `-M-C`, `-G-C`).
3. Gỡ annotation phospho / cleaved / acetyl: `_pS65`, `_pT37T46`, `_pY1248`, `cleaved…`, `LYS…`.
4. Xóa `-` / `_`, đưa về **UPPERCASE** → khóa tra `RPPA_ALIAS_TO_GENES`.
5. Nếu **không** có trong bảng → fallback trả về chính chuỗi đã chuẩn hóa (coi như đã là HGNC), ví dụ nhiều cột COADREAD.

### 2.4. Nội dung bảng alias

- **113** ánh xạ curated kiểu `ALIAS → [HGNC, …]`.
- Đa số **1 antibody base → 1 gen** (`HER2 → ERBB2`, `P53 → TP53`, `4EBP1 → EIF4EBP1`).
- **11** khóa multi-isoform / pan-antibody (một feature nối nhiều paralog), ví dụ:
  - `AKT` → `AKT1, AKT2, AKT3`
  - `ACC` / `ACC1` → `ACACA` (và `ACACB` với pan-ACC)
  - `GSK3ALPHABETA` → `GSK3A, GSK3B`
  - `JNK` → `MAPK8, MAPK9, MAPK10`
  - `MAPK` → `MAPK1, MAPK3`

Mỗi **phospho-site / antibody** vẫn là **một feature riêng** trên đồ thị cạnh: `4EBP1`, `4EBP1_pS65`, `4EBP1_pT37T46` đều map về `EIF4EBP1` nhưng giữ **trọng số cạnh học độc lập** vào mọi pathway chứa gen đó.

### 2.5. Độ phủ sau mapping (trùng bảng mục 1.4)

| Cohort | # RPPA feature | Mapped vào ≥1 pathway | Coverage | Unmapped |
|---|---:|---:|---:|---:|
| BRCA | 223 | 218 | **97.76%** | 5 |
| LUNG | 180 | 176 | **97.78%** | 4 |
| COADREAD | 153 | 150 | **98.04%** | 3 |

So với Hallmark / KEGG ở ablation Exp 10b (~77–83% RPPA), Pathformer + mapper này gần như phủ kín panel protein matched.

### 2.6. Đoạn có thể dán vào mục Dataset

> Panel Proteomics (RPPA/TCPA) được ánh xạ về ký hiệu gen HGNC bằng bảng alias curated (`RPPA_ALIAS_TO_GENES`, 113 khóa) kèm chuẩn hóa tên kháng thể (gỡ hậu tố validation TCPA và annotation phospho-site). Mỗi phospho-protein vẫn là một nút feature độc lập trên đồ thị gen–pathway. Sau ánh xạ, khoảng **97.8–98.0%** feature RPPA trên ba cohort khớp được vào Pathformer, cho phép cùng một prior pathway trên cả CNV, mRNA và protein.

---

## 3. Liên kết code & tài liệu liên quan

| File | Nội dung |
|---|---|
| `models/pathway_tokenizer.py` | Load Pathformer, `RPPA_ALIAS_TO_GENES`, `rppa_feature_to_genes`, `build_pathway_spec`, `PathwayBottleneckToTokens` |
| `third_party/pathformer/reference/Pathformer_pathway.txt` | DB pathway 1,497 entry |
| `docs/PATHWAY_ablation study.md` | Cấu hình proposed `pw_bn_pathformer_res_all3` + ablation |
| `docs/ablation_study/EXP10_PATHWAY_TOKENIZER.md` | So sánh Pathformer vs Hallmark / KEGG (không phải proposed cuối) |
| `docs/ablation_study/README_GAP_DIRECTED_CROSS.md` | Proposed Stage-2 (Bio 2-edge Cross+Gate) trên cùng tokenizer |
