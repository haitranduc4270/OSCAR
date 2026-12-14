# Foreign-style cross-attention baselines on Pathway+residual

**Mục tiêu.** Giữ cố định tokenizer `pw_bn_pathformer_res_all3` (Pathformer 1,497 pathway + unmapped residual) và chỉ đổi **cách trộn cross-omic**, lấy các mẫu cross phổ biến ngoài / cạnh bài toán cancer subtype làm đối chứng cho **Proposed Bio 2-edge Cross+Gate** (directed, một chiều, ngân sách 2 cạnh).

**Protocol.** Matched nested 5-fold, seed 42, BRCA / LUNG / COADREAD. Script: `experiments/run_pathway_foreign_cross_baselines.py`. Raw: `experiments/pathway_ablation_suite/foreign_cross/`.

---

## 1. Phân nhóm cross-attention (taxonomy)

Các biến thể dưới đây map vào các họ cross thường gặp trong multimodal learning (không chỉ omics):

| Nhóm | Ý tưởng | `Q` / `K,V` | Hướng | Ví dụ paper |
|---|---|---|---|---|
| **A. Encoder–decoder / directed cross** | Một stream *hỏi*, stream kia *trả lời* | `Q` từ target, `K,V` từ source | Một chiều (có thể lặp theo chuỗi) | Transformer ED; Flamingo gated xattn |
| **B. Co-attention (hai chiều)** | Hai modality cùng trao đổi | Mỗi bên lần lượt làm `Q` với `K,V` của bên kia | Hai chiều trên từng cặp | ViLBERT |
| **C. Joint self-attn trên modality tokens** | Ghép token các view rồi `Q=K=V` | Cùng một chuỗi multimodal | Không cố định hướng omic | MoXGATE joint MHA |
| **D. Full directed digraph (6 cạnh) / concat** | Mọi cặp omic có hướng, hoặc tắt cross | 6 cạnh / không attn | Dense hoặc off | **COAT** (6 pairs); Concat |

Proposed thuộc **nhóm A** với thêm **edge budget = 2** và token-wise gate; chiều mặc định lấy prior Central Dogma (`CNV → mRNA → Proteomics`).

---

## 2. Paper nguồn và cách làm cross (để cite)

### 2.1. Directed / encoder–decoder family

**Attention Is All You Need** (Transformer) — định nghĩa cross-attn chuẩn: decoder queries encoder.

- Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.  
  https://arxiv.org/abs/1706.03762

**Flamingo** — vision–language: các lớp gated cross-attention xen vào LM; **text/query stream** attend vào visual keys/values (directed conditioning), không để vision rewrite lung tung toàn bộ LM.

- Alayrac et al., *Flamingo: a Visual Language Model for Few-Shot Learning*, NeurIPS 2022.  
  https://arxiv.org/abs/2204.14198  
  https://www.deepmind.com/publications/flamingo-a-visual-language-model-for-few-shot-learning

**Impl trong experiment (`decoder_primary`).** Sau pathway encode: **mRNA** làm `Q`, `K,V = concat(CNV tokens, Prot tokens)`; gate convex với mRNA gốc; readout mean-pool ba omic.  
→ Cùng họ **A**, nhưng **một phát query-all** thay vì chuỗi 2 cạnh có thứ tự.

**Proposed (đối chứng chính).** Hai cạnh directed có gate: mRNA ← CNV, rồi Proteomics ← mRNA (`Z_T`); readout mean-pool + concat.  
→ Họ **A** + compact budget.

### 2.2. Co-attention family

**ViLBERT** — vision–language co-attention: hai stream riêng; mỗi stream có co-attn layers để attend sang stream kia (**hai chiều**), giữ tower modality-specific.

- Lu et al., *ViLBERT: Pretraining Task-Agnostic Visiolinguistic Representations for Vision-and-Language Tasks*, NeurIPS 2019.  
  https://arxiv.org/abs/1908.02265  
  https://papers.nips.cc/paper/8297-vilbert-pretraining-task-agnostic-visiolinguistic-representations-for-vision-and-language-tasks

**Impl (`coattn_bidir`).** Trên cùng TokenOSCAR block, mở **4 cạnh** hai chiều trên các cặp kề Bio: `CNV ↔ mRNA`, `mRNA ↔ Proteomics` (cộng dồn residual, `G=1`), NoSA.  
→ Họ **B**: cùng “cross giữa omic”, nhưng **bỏ ràng buộc một chiều**.

### 2.3. Joint multimodal self-attention family

**MoXGATE** — multi-omic subtype: mỗi assay nén thành modality token, rồi **joint multi-head attention với `Q=K=V`** trên stack modality tokens (paper gọi joint cross; toán học là self-attn trên chuỗi 3 token), sau đó weighted sum.

- Dip, Shuvo, Mallick, Abir, Zhang, *MoXGATE: Modality-Aware Cross-Attention for Multi-Omics Cancer Subtype Classification*, arXiv:2506.06980, 2025.  
  https://arxiv.org/abs/2506.06980

**Impl (`moxgate_joint`).** Cùng pathway+residual Stage 1 → mean-pool mỗi omic thành 1 vector → stack `(B,3,32)` → `JointCrossAttention` (`Q=K=V`) → softmax modality weights → classifier. Train bằng CE / protocol OSCAR (không dùng focal + λ của paper gốc).  
→ Họ **C**: dense mix không hướng cố định trên 3 view.

### 2.4. Suite references (không train lại trong script này)

- **Concat:** tắt cross; mean-pool + concat (fusion off).  
- **all2all 6-edge (COAT-style):** đủ 6 cạnh hướng trong cùng block TokenOSCAR — analogue wiring kiểu **COAT** (El Atfa et al., IJACSA 2026; directed attention trên all six modality pairs). Không reproduce full COAT encoder/omics.

Trả lời dạng gap / “vì sao đề xuất mới”: [`README_GAP_DIRECTED_CROSS.md`](README_GAP_DIRECTED_CROSS.md).

---

## 3. Kết quả

Tokenizer và folds khớp Proposed NoSA Bio. Δ so với Proposed Avg.

### 3.1. Macro-F1 (%, mean ± std)

| Variant | Nhóm | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |
|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge Cross+Gate** | A (directed, 2-edge) | 89.58±3.12 | 96.16±1.44 | 91.16±3.01 | **92.30** | 0.00 |
| ViLBERT-style co-attn (bidir, 4 edges) | B | 88.75±3.03 | 95.58±1.80 | 87.25±4.32 | 90.53 | −1.77 |
| Flamingo/ED-style: mRNA ← concat(CNV, Prot) | A (one-shot) | 87.34±3.53 | 95.73±2.00 | 88.32±2.37 | 90.46 | −1.84 |
| Pathway → MoXGATE joint (`Q=K=V`) | C | 87.00±3.40 | 96.17±1.27 | 82.64±7.85 | 88.60 | −3.70 |
| Concat (no cross) *[suite]* | off | 86.08±1.18 | 96.46±1.27 | 87.98±3.27 | 90.17 | −2.13 |
| all2all 6-edge *[suite]* | D | 87.58±1.58 | 95.58±1.92 | 90.22±4.60 | 91.13 | −1.17 |

### 3.2. Accuracy (%, mean ± std)

| Variant | Nhóm | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |
|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge Cross+Gate** | A (directed, 2-edge) | 91.78±2.20 | 96.19±1.42 | 91.88±1.84 | **93.28** | 0.00 |
| ViLBERT-style co-attn (bidir, 4 edges) | B | 90.80±2.02 | 95.60±1.79 | 89.63±1.88 | 92.01 | −1.27 |
| Flamingo/ED-style: mRNA ← concat(CNV, Prot) | A (one-shot) | 90.22±2.22 | 95.75±1.98 | 89.65±2.26 | 91.87 | −1.41 |
| Pathway → MoXGATE joint (`Q=K=V`) | C | 89.43±2.65 | 96.19±1.26 | 85.17±6.33 | 90.27 | −3.02 |
| Concat (no cross) *[suite]* | off | 89.43±1.42 | 96.48±1.26 | 89.63±2.35 | 91.85 | −1.43 |
| all2all 6-edge *[suite]* | D | 90.22±1.07 | 95.60±1.90 | 91.88±2.33 | 92.57 | −0.72 |

### 3.3. Combined (F1 / Acc từng cohort)

| Variant | BRCA F1 | BRCA Acc | LUNG F1 | LUNG Acc | COADREAD F1 | COADREAD Acc | Avg F1 | Avg Acc |
|---|---|---|---|---|---|---|---:|---:|
| **Proposed Bio 2-edge** | 89.58±3.12 | 91.78±2.20 | 96.16±1.44 | 96.19±1.42 | 91.16±3.01 | 91.88±1.84 | **92.30** | **93.28** |
| ViLBERT co-attn bidir | 88.75±3.03 | 90.80±2.02 | 95.58±1.80 | 95.60±1.79 | 87.25±4.32 | 89.63±1.88 | 90.53 | 92.01 |
| Flamingo/ED one-shot | 87.34±3.53 | 90.22±2.22 | 95.73±2.00 | 95.75±1.98 | 88.32±2.37 | 89.65±2.26 | 90.46 | 91.87 |
| MoXGATE joint on pathway | 87.00±3.40 | 89.43±2.65 | 96.17±1.27 | 96.19±1.26 | 82.64±7.85 | 85.17±6.33 | 88.60 | 90.27 |
| Concat *[suite]* | 86.08±1.18 | 89.43±1.42 | 96.46±1.27 | 96.48±1.26 | 87.98±3.27 | 89.63±2.35 | 90.17 | 91.85 |
| all2all 6-edge *[suite]* | 87.58±1.58 | 90.22±1.07 | 95.58±1.92 | 95.60±1.90 | 90.22±4.60 | 91.88±2.33 | 91.13 | 92.57 |

---

## 4. Đọc kết quả (dùng khi viết / bảo vệ)

1. **Cùng Stage 1 pathway**, đổi sang cross kiểu paper ngoài **không** vượt Proposed trên Avg F1/Acc.
2. **Foil sạch nhất cho “một chiều”:** ViLBERT-style co-attn (−1.77 F1 / −1.27 Acc) — cùng họ cross omic↔omic, chỉ mở hai chiều.
3. **Foil cho “directed nhưng cần chain 2 cạnh”:** Flamingo/ED one-shot (−1.84 F1) — đúng họ A nhưng gộp CNV+Prot thành một KV.
4. **Foil cho “dense joint không hướng”:** MoXGATE joint (−3.70 F1 / −3.02 Acc), COADREAD tụt mạnh — khớp narrative kiểm soát luồng trên N nhỏ.
5. all2all nội bộ (−1.17 F1) vẫn hữu ích như ablation **edge budget**, nhưng không thay các foil paper ngoài khi dẫn chuyện.

**Lưu ý.** Các impl là *analogues* trên cùng pathway token interface (để tách Stage 2), không phải reproduce full training recipe / pretrained weights của ViLBERT hay Flamingo.
