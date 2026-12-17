# Single-assay của các baseline ngoài (encoder của họ)

**Mục tiêu.** Pathway P0 đã có mRNA-only, CNV-only và RPPA-only trên encoder của mình. Năm baseline trong bảng luận văn (MoXGATE, moBRCA-net, MoGCN, DeepMoIC, MOGONET) trước đó chỉ có bản 3-omic. Báo cáo này chạy từng assay một trên đúng encoder và protocol của họ, để sàn từng assay không chỉ tồn tại ở mô hình mình.

**Protocol.** Matched nested 5-fold, seed 42, tối đa 120 epoch, chọn epoch đầu tiên đạt inner-val macro-F1 cao nhất, retrain rồi chấm một lần trên test. `std` với `ddof=0`. Không tune lại hyperparameter.

**Code.** `experiments/run_baseline_single_omic.py`. Raw: `experiments/baseline_single_omic/results.json`.

Mỗi run chỉ nhận một assay. MoXGATE và moBRCA-net giữ đúng optimizer / top-k của `train/baselines_matched.py` (moBRCA-net: top 1000 feature theo variance cho mRNA và CNV). MoGCN và DeepMoIC vẫn là AE + GCN; đồ thị bệnh nhân là affinity k=20 của đúng assay đó. Vòng SNF nhiều view không định nghĩa được khi chỉ còn một view (số hạng “view còn lại” bằng 0, đồ thị sụp). MOGONET giữ cosine k-NN, k=10; VCDN nhận một vector xác suất lớp.

Số 3-omic là lần matched đã báo cáo trong `docs/REPORT.md`, không train lại ở đây. Số pathway là P0 `pw_bn_pathformer_res_all3` (`experiments/pathway_ablation_suite/p0_p2/`). Proposed là Cross+Gate NoSA Bio đã báo cáo: BRCA 89.58±3.12 / 91.78±2.20, LUNG 96.16±1.44 / 96.19±1.42, COADREAD 91.16±3.01 / 91.88±1.84, Avg F1 **92.30**, Avg Acc **93.28**.

Đơn vị: **Macro-F1 / Accuracy (%, mean ± std)**.

---

## 1. mRNA only

| Method | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |
|---|---|---|---|---:|---:|
| Pathway (ours) | 88.71±1.22 / 90.61±1.60 | 95.73±1.76 / 95.75±1.75 | 88.44±8.56 / 90.58±5.48 | 90.96 | 92.31 |
| MoXGATE | 89.15±3.28 / 90.99±2.67 | 95.43±1.09 / 95.46±1.07 | 91.58±1.85 / 92.80±2.63 | 92.05 | 93.08 |
| moBRCA-net | 80.05±2.84 / 83.37±2.22 | 94.39±0.61 / 94.43±0.59 | 77.11±3.40 / 81.54±2.57 | 83.85 | 86.44 |
| DeepMoIC | 60.98±22.56 / 73.17±12.45 | 91.01±4.75 / 91.06±4.70 | 62.98±17.80 / 75.25±11.62 | 71.66 | 79.83 |
| MoGCN | 58.79±15.04 / 67.88±18.56 | 89.09±4.49 / 89.16±4.45 | 60.14±17.71 / 73.89±11.43 | 69.34 | 76.98 |
| MOGONET | 19.98±0.64 / 48.53±0.44 | 93.48±1.73 / 93.55±1.68 | 31.48±1.54 / 49.57±2.73 | 48.31 | 63.88 |

Δ F1 của mRNA-only so với 3-omic của chính method đó:

| Method | BRCA | LUNG | COADREAD | Avg |
|---|---:|---:|---:|---:|
| MoXGATE | +1.83 | +0.14 | +6.31 | +2.76 |
| moBRCA-net | −3.00 | −1.04 | −3.49 | −2.51 |
| DeepMoIC | −20.19 | −1.91 | −17.98 | −13.36 |
| MoGCN | −22.50 | −5.01 | −24.25 | −17.25 |
| MOGONET | −54.57 | +0.03 | −59.89 | −38.15 |

---

## 2. CNV only

| Method | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |
|---|---|---|---|---:|---:|
| Pathway (ours) | 54.03±5.08 / 62.04±4.26 | 76.49±1.22 / 77.13±1.26 | 38.04±6.01 / 46.42±4.63 | 56.18 | 61.87 |
| MoXGATE | 56.91±3.45 / 65.76±2.88 | 75.02±4.51 / 75.65±4.54 | 35.74±5.48 / 41.88±3.76 | 55.89 | 61.10 |
| moBRCA-net | 45.94±2.84 / 58.52±3.54 | 67.35±5.94 / 68.91±5.01 | 26.88±3.99 / 42.31±7.48 | 46.72 | 56.58 |
| DeepMoIC | 41.20±5.63 / 60.28±4.69 | 63.56±7.92 / 65.54±6.48 | 25.90±6.69 / 42.35±2.34 | 43.55 | 56.06 |
| MoGCN | 39.77±2.56 / 61.06±2.41 | 64.75±6.24 / 66.57±5.55 | 25.49±7.41 / 42.80±3.78 | 43.34 | 56.81 |
| MOGONET | 16.34±0.10 / 48.53±0.44 | 32.14±0.13 / 47.36±0.28 | 16.74±4.05 / 32.85±5.96 | 21.74 | 42.91 |

CNV-only thấp hơn 3-omic của chính method trên cả 3 cohort. Avg F1 tụt 33.40 (MoXGATE) đến 64.72 (MOGONET).

---

## 3. RPPA only

| Method | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |
|---|---|---|---|---:|---:|
| Pathway (ours) | 80.69±5.08 / 83.75±3.23 | 90.16±3.49 / 90.18±3.48 | 62.03±7.54 / 62.66±7.04 | 77.62 | 78.86 |
| MoXGATE | 78.04±4.24 / 82.19±3.15 | 87.01±2.96 / 87.09±2.95 | 59.05±4.45 / 60.83±5.61 | 74.70 | 76.70 |
| moBRCA-net | 77.31±3.51 / 80.82±2.54 | 90.54±2.03 / 90.61±2.01 | 53.08±3.65 / 54.97±3.86 | 73.64 | 75.47 |
| DeepMoIC | 79.13±5.04 / 82.19±4.00 | 78.94±5.70 / 79.33±5.36 | 55.76±9.57 / 61.28±8.02 | 71.28 | 74.27 |
| MoGCN | 78.46±4.91 / 81.02±4.00 | 73.82±5.65 / 74.20±5.78 | 58.51±6.42 / 61.72±6.56 | 70.26 | 72.31 |
| MOGONET | 38.75±0.81 / 67.13±1.21 | 83.67±4.90 / 83.71±4.88 | 26.04±2.62 / 44.13±4.46 | 49.48 | 64.99 |

RPPA-only cũng thấp hơn 3-omic của chính method trên cả 3 cohort. Avg F1 tụt 12.72 (moBRCA-net) đến 36.98 (MOGONET).

---

## 4. Bản 3-omic đã báo cáo (để đối chiếu, không train lại)

| Method | BRCA | LUNG | COADREAD | Avg F1 |
|---|---|---|---|---:|
| MoXGATE | 87.32±3.21 / 90.01±2.29 | 95.29±1.44 / 95.31±1.43 | 85.27±6.07 / 88.32±4.27 | 89.29 |
| moBRCA-net | 83.05±3.20 / 85.91±1.58 | 95.43±1.58 / 95.46±1.56 | 80.60±5.73 / 83.30±4.02 | 86.36 |
| MoGCN | 81.29±2.08 / 85.33±1.34 | 94.10±2.47 / 94.14±2.45 | 84.39±3.32 / 86.95±2.13 | 86.59 |
| MOGONET | 74.55±2.71 / 82.39±0.62 | 93.45±2.61 / 93.55±2.53 | 91.37±2.70 / 92.33±1.16 | 86.46 |
| DeepMoIC | 81.17±2.09 / 85.13±1.43 | 92.92±2.61 / 92.97±2.59 | 80.96±10.01 / 86.08±5.65 | 85.02 |

---

## 5. Đọc số

1. **Bốn baseline còn lại hạ khi bỏ bớt assay.** moBRCA-net, MoGCN, DeepMoIC và MOGONET ở mRNA-only đã thấp hơn bản 3-omic của chính chúng, và thấp hơn pathway mRNA-only (90.96). CNV-only và RPPA-only hạ tiếp trên cả 3 cohort. MOGONET một assay trên BRCA và COADREAD gần như kẹt lớp đông nhất (BRCA mRNA accuracy 48.53±0.44). Trên LUNG hai lớp, cùng công thức vẫn đạt mRNA 93.48, nên runner có học được.

2. **Avg của MoXGATE mRNA-only bị COADREAD kéo lên.** BRCA 89.15 và LUNG 95.43 nằm sát pathway mRNA-only (88.71 / 95.73) và thấp hơn Proposed (89.58 / 96.16). COADREAD 91.58±1.85 là ô cao bất thường: cao hơn pathway mRNA-only cùng cohort (88.44), cao hơn Proposed (91.16), và cao hơn hẳn bốn baseline kia trên COADREAD mRNA (77.11 / 62.98 / 60.14 / 31.48). Một ô này đưa Avg F1 của MoXGATE mRNA-only lên **92.05**, sát Proposed **92.30** (+0.25 về phía Proposed nếu lấy trung bình 3 cohort).

3. **Ghép thêm CNV và RPPA làm MoXGATE giảm.** So only-mRNA với bản 3-omic của chính MoXGATE:

   | | BRCA | LUNG | COADREAD |
   |---|---:|---:|---:|
   | F1, mRNA-only − 3-omic | +1.83 | +0.14 | +6.31 |
   | Acc, mRNA-only − 3-omic | +0.98 | +0.15 | +4.48 |

   Cả F1 và Acc, cả 3 cohort, bản chỉ mRNA cao hơn bản đã ghép 3 assay. Mức giảm lớn nhất nằm ở COADREAD (F1 91.58 → 85.27, Acc 92.80 → 88.32).

4. **Pathway vẫn cao hơn họ trên CNV và RPPA.** CNV-only của mình 56.18 Avg F1, sát MoXGATE 55.89 và cao hơn phần còn lại. RPPA-only của mình 77.62, cao hơn MoXGATE 74.70. Ngoại lệ từng ô, không đổi Avg: MoXGATE CNV trên BRCA (56.91 so với 54.03) và moBRCA-net RPPA trên LUNG (90.54 so với 90.16).

---

## 6. Chạy lại

```bash
.venv/bin/python experiments/run_baseline_single_omic.py --cohort all --models all --omics all
```

Ô đã có `summary` trong `results.json` được bỏ qua. Muốn chạy một ô: `--cohort COADREAD --models moxgate --omics mRNA`.
