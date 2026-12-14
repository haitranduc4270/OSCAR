# Homogenization: 2-edge vs all-to-all (Pathway NoSA)

**Mục tiêu:** giải thích *vì sao* đồ thị cross-attention **2 cạnh** tốt hơn **6 cạnh all-to-all**, ngoài bảng F1.

**Stack:** `pw_bn_pathformer_res_all3` (Pathformer 1,497 pathway + unmapped residual), Cross+Gate, **không self-attention**, BRCA, seed 42, matched 5-fold.

**Không dùng để giải thích:** Softmax “quá phẳng” (entropy ~0.98–0.99 trên cả SA và NoSA dense) — thay Softmax không giúp, và entropy không phân biệt 2 cạnh vs 6 cạnh.

---

## 1. Bối cảnh hiệu năng (đã có)

Pathway NoSA claim ([`nosa_claim/summary.md`](../../experiments/pathway_ablation_suite/nosa_claim/summary.md)):

| Variant | Avg F1 (3 cohort) |
|---|---:|
| **NoSA Bio 2-edge** | **92.30** |
| NoSA all2all (6 edges) | 91.13 |
| Δ (Bio − all2all) | **+1.17** |

Luận điểm hiệu năng: đồ thị thưa 2 cạnh > all-to-all (và > learned-edge). Phần dưới kiểm tra giả thuyết **cơ chế**.

---

## 2. Hai giả thuyết cơ chế

1. **Cào phẳng (homogenization):** all-to-all làm token / omic giống nhau hơn sau Stage 2 → mất đa dạng biểu diễn.
2. **Pha loãng mRNA:** all-to-all làm $F_{\text{mRNA}}$ kém tách lớp hơn (linear probe).

Đối chứng wiring:

| Model | Topology | Update rule |
|---|---|---|
| `chain` | Bio 2-edge (CNV→mRNA, mRNA→Prot) | gated interpolative (named modules) |
| `chain_norm` | cùng 2 cạnh | normalized residual (nhánh all2all) |
| `all2all` | 6 cạnh | normalized residual |

`chain_norm` tách **topology** vs **cách trộn residual**.

---

## 3. Probe chuẩn (train end-to-end)

Script: [`experiments/round2/homogenization_probe_pathway_nosa.py`](../../experiments/round2/homogenization_probe_pathway_nosa.py)  
Kết quả: [`experiments/round2/homogenization_probe_pathway_nosa/`](../../experiments/round2/homogenization_probe_pathway_nosa/)

### Macro-F1 (BRCA test)

| chain | chain_norm | all2all |
|---|---|---|
| 89.6±3.1 | 88.7±3.2 | 87.6±1.6 |

### So sánh Δ(F − Z) — không chỉ nhìn mức $F$ tuyệt đối

| Metric | chain Δ(F−Z) | all2all Δ(F−Z) |
|---|---:|---:|
| mRNA off-diag cos | +0.037 | **+0.132** |
| mRNA erank (centered) | −0.13 | **−1.10** |
| CKA flat mRNA–CNV | +0.025 | **+0.443** |
| Probe flat mRNA | +0.016 | ~0 |

**Đọc:**

- **Cào phẳng:** ủng hộ — all2all homogenize mạnh hơn 2 cạnh; tín hiệu rõ nhất là **CKA xuyên omic** (0.47 → 0.87 trên $F$).
- **Pha loãng mRNA:** không ủng hộ — probe $F_{\text{mRNA}}$ gần như không tụt.
- Off-diag cos trên $F$ cả hai ~0.96 (pathway token vốn đã gần đồng nhất) → **không** dùng làm metric chính.
- `chain_norm` kéo F1 xuống gần all2all → một phần khoảng cách đến từ **update-mix**, không chỉ số cạnh.

**Hạn chế:** $Z$ baseline khác nhau giữa model độc lập (encoder train chung với wiring).

---

## 4. Encoder-freeze probe (cùng $Z$)

Script: [`experiments/round2/homogenization_freeze_encoder_pathway_nosa.py`](../../experiments/round2/homogenization_freeze_encoder_pathway_nosa.py)  
Kết quả: [`experiments/round2/homogenization_freeze_encoder_pathway_nosa/`](../../experiments/round2/homogenization_freeze_encoder_pathway_nosa/)

Encoders lấy từ ckpt **chain** NoSA Bio, **đóng băng**; chỉ train Stage-2 + classifier cho từng wiring (nested budget 60 epoch).

### Δ(F − Z) dưới cùng $Z$

| Metric | chain Δ | all2all Δ |
|---|---:|---:|
| CKA flat mRNA–CNV | +0.013 | **+0.326** |
| mRNA erank (centered) | −0.05 | **−0.49** |
| mRNA off-diag cos | +0.014 | +0.030 |
| $F$-CKA mRNA–CNV (tuyệt đối) | 0.45 | **0.77** |

**Đọc:** dưới identical $Z$, all2all vẫn homogenize mạnh hơn → **topology** (không phải encoder co-adaptation) giải thích phần lớn khoảng cách cào phẳng. Probe mRNA gần như không đổi ở cả hai.

*Lưu ý:* F1 tuyệt đối của all2all/chain_norm khi freeze encoder thấp hơn end-to-end (Stage-2 không còn khớp encoder) — bảng F1 chính vẫn là §3 / claim suite; freeze chỉ để tách cơ chế.

---

## 5. Kết luận dùng cho báo cáo / phản biện

**Cách nói an toàn:**

> Đồ thị cross-attention **2 cạnh** hạn chế homogenization xuyên omic sau Stage 2 so với **all-to-all 6 cạnh**. Điều này quan sát được cả khi train end-to-end và khi khóa encoder (cùng $Z$), và đi cùng Macro-F1 cao hơn trên pathway NoSA. Không khẳng định Softmax chọn token sắc; không khẳng định mọi thứ tự 2 cạnh đều tối ưu — luận điểm vững hơn là **đồ thị thưa 2 cạnh > 6 cạnh dày**.

**Không nên nói:**

- Softmax quá phẳng nên 2 cạnh tốt hơn (đã bác bằng Exp 7a/8 + entropy NoSA).
- 2 cạnh Bio là duy nhất đúng sinh học (Reverse/star có lúc bám sát trên F1).

---

## 6. File liên quan

| File | Nội dung |
|---|---|
| `experiments/round2/homogenization_probe.py` | Probe gốc (dense SA, phục hồi) |
| `experiments/round2/homogenization_probe_pathway_nosa.py` | Probe pathway NoSA end-to-end |
| `experiments/round2/homogenization_freeze_encoder_pathway_nosa.py` | Freeze-encoder wiring probe |
| `experiments/run_exp7a_nosa_entropy.py` | Entropy Softmax trên dense NoSA |
| `experiments/defense_followup/exp7a_nosa_entropy/` | Entropy JSON + summary |
| `experiments/pathway_ablation_suite/nosa_claim/summary.md` | Claim F1 2-edge vs all2all |
