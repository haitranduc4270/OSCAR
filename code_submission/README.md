# Pathway gated cross-attention

Code để chạy lại các số trong luận văn. Cấu hình đề xuất: Pathformer 1.497 pathway cộng nhánh residual, token `256 / 256 / 16`, rộng 32, 4 head, hai cạnh `CNV → mRNA → RPPA`, gate theo token. Protocol là nested 5-fold, seed 42. Số đã báo cáo: BRCA 89.58±3.12, LUNG 96.16±1.44, COADREAD 91.16±3.01, Avg F1 **92.30**, Avg Acc **93.28**.

## Cài đặt

Python 3.10. PyTorch trong `pyproject.toml` lấy từ index CUDA 13.0.

```bash
cd code_submission
uv python install 3.10
uv sync
```

Dữ liệu không kèm theo. Đặt các fold đã chia sẵn tại:

```text
csv/processed/{BRCA,LUNG,COADREAD}/5-fold/fold_{1..5}/
```

Mỗi fold có bốn TSV: `{COHORT}_mRNA`, `{COHORT}_CNV_1_channel`, `{COHORT}_proteomics`, `{COHORT}_label_num`. File validation của fold là tập test giữ ngoài. Bên trong, 20% train được tách stratified với seed 42 để chọn epoch.

Mọi lệnh chạy từ thư mục `code_submission`.

## Protocol

1. Năm outer fold có sẵn.
2. Inner split 20%, stratified, seed 42. `StandardScaler` chỉ fit trên phần train.
3. Tối đa 120 epoch. Chọn epoch đầu tiên đạt macro-F1 cao nhất trên inner validation.
4. Khởi tạo lại từ seed 42, train đúng số epoch đó trên toàn bộ train của fold, đánh giá một lần trên test.
5. Mean ± std trên 5 fold, `std` với `ddof=0`.

## Lệnh theo bảng

| Bảng | Lệnh | Khóa kết quả |
|---|---|---|
| Đề xuất, 5.8–5.15 và B.2 | `uv run python experiments/run_proposed.py` | `proposed` |
| 5.8 baseline ngoài | `uv run python -m train.baselines_matched --cohort all --models moxgate,deepmoic,mogcn,mobrca` | `moxgate`, `deepmoic`, `mogcn`, `mobrca` |
| 5.9 Hallmark, ViT | `uv run python experiments/run_tokenizer.py` | `hallmark_tokens`, `vit_chunk_64` |
| Hallmark thay Pathformer, giữ nguyên kiến trúc | `uv run python experiments/run_proposed.py --pathway-db hallmark` | `proposed` trong `experiments/results/proposed_hallmark/results.json` |
| 5.9, 5.12, 5.15, B.1, B.3 Concat | `uv run python experiments/run_suite.py --section concat` | `concat` |
| 5.10 cắt nhánh | `uv run python experiments/run_branches.py` | `no_residual`, `no_pathway` |
| B.1, B.3 từng assay | `uv run python experiments/run_single_omic.py` | `mrna_only`, `cnv_only`, `rppa_only` |
| 5.11 reverse, all-to-all; B.3 star và learned edge | `uv run python experiments/run_wiring.py` | `reverse`, `all2all`, `mrna_out_star`, `learned_edge_free`, `learned_budget2` |
| 5.12 foil | `uv run python experiments/run_foreign_cross.py` | `coattn_bidir`, `decoder_primary`, `moxgate_joint` |
| 5.13, 5.15 bỏ gate | `uv run python experiments/run_no_gate.py` | trong `experiments/results/no_gate/results.json` |
| 5.13 α ≡ 0.5 | `uv run python experiments/run_fixed_gate.py` | trong `experiments/results/fixed_gate/results.json` |
| 5.14, B.1 audit BRCA | `uv run python experiments/run_gate_audit.py` | đọc epoch từ kết quả `proposed` |
| B.1 audit reverse | `uv run python experiments/run_reverse_gate_audit.py` | đọc epoch từ khóa `reverse` |
| B.3 một vector / omic | `uv run python experiments/run_suite.py --section one_vector` | `one_vector` |
| B.3 MoXGATE + pathway | `uv run python experiments/run_suite.py --section moxgate_pathway` | `moxgate_pathway` |

Per-class F1 của Bảng B.2 nằm trong `summary.f1_per_class_mean` của `experiments/results/proposed/results.json`.

Audit BRCA chạy sau `run_proposed.py`. Audit reverse chạy sau `run_wiring.py --variants reverse`.

## Hallmark thay Pathformer (chỉ đổi database)

`hallmark_tokens` ở Bảng 5.9 đổi cùng lúc ba thứ: database (Pathformer → Hallmark), bỏ nhánh residual, và mỗi pathway thành một token. Vì vậy không tách được ảnh hưởng của riêng database. Lần chạy này giữ nguyên cấu hình đề xuất (bottleneck pathway, nhánh residual `64 / 64 / 16`, token `256 / 256 / 16`, hai cạnh cross-attention, gate theo token) và chỉ đổi `--pathway-db pathformer` thành `hallmark` (MSigDB Hallmark, 50 pathway). Cùng protocol, nested 5-fold, seed 42.

| Cohort | Đề xuất (Pathformer) F1 / Acc | Hallmark F1 / Acc | Δ F1 |
|---|---|---|---|
| BRCA | 89.58 / 91.78 | 80.53±4.81 / 84.55 | −9.05 |
| LUNG | 96.16 / 96.19 | 95.57±1.54 / 95.60 | −0.59 |
| COADREAD | 91.16 / 91.88 | 87.72±4.47 / 89.19 | −3.44 |
| Avg | 92.30 / 93.28 | 87.94 / 89.78 | −4.36 |

Cùng kiến trúc, chỉ thay bộ pathway 1.497 của Pathformer bằng 50 pathway Hallmark thì Avg F1 giảm 4.36 điểm, giảm nhiều nhất ở BRCA. Không phải bộ pathway nào cũng cho kết quả như nhau: bộ phủ rộng và chi tiết hơn là thành phần quan trọng.
