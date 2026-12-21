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

trong `code_submission` hoặc thư mục cha (hoặc truyền `--data-root`). Mỗi fold có bốn TSV: `{COHORT}_mRNA`, `{COHORT}_CNV_1_channel`, `{COHORT}_proteomics`, `{COHORT}_label_num`. File validation của fold là tập test giữ ngoài. Bên trong, 20% train được tách stratified với seed 42 để chọn epoch.

Mọi lệnh chạy từ thư mục `code_submission`.

## Đọc code

- `models/proposed.py`: phương pháp đề xuất, đọc file này trước.
- `models/variants/*.py`: mỗi ablation / đối chứng là một file, viết lại từ `proposed.py` và chỉ đổi đúng phần được ablate. Docstring đầu file ghi rõ đổi gì so với proposed.
- `experiments/run_*.py`: mỗi script chỉ là danh sách biến thể → model. Phần nạp dữ liệu, vòng fold, lưu kết quả nằm chung trong `experiments/common.py`; vòng train nằm trong `oscar_utils.py`.



## Protocol

1. Năm outer fold có sẵn.
2. Inner split 20%, stratified, seed 42. `StandardScaler` chỉ fit trên phần train.
3. Tối đa 120 epoch. Chọn epoch đầu tiên đạt macro-F1 cao nhất trên inner validation.
4. Khởi tạo lại từ seed 42, train đúng số epoch đó trên toàn bộ train của fold, đánh giá một lần trên test.
5. Mean ± std trên 5 fold, `std` với `ddof=0`.



## Lệnh theo bảng

Paste từng khối vào terminal, đứng trong `code_submission`. Mỗi lệnh train lại từ đầu trên BRCA và ghi ra `/tmp/demo/...`, khoảng 1 phút mỗi biến thể trên GPU. Mỗi fold in một dòng `F1 / Acc / epoch`, cuối cùng in bảng so với proposed; bảng cũng nằm trong `<out-dir>/summary.md`. Bỏ `--cohorts BRCA` để chạy đủ 3 cohort.

Kết quả đầy đủ đã chạy nằm trong `experiments/results/`. Nếu bỏ `--out-dir`, script thấy biến thể đã có kết quả ở đó sẽ in `[SKIP]` và in lại bảng, không train.

```bash
# Phương pháp đề xuất (Bảng 5.8 đến 5.15, B.2). BRCA ra 89.58±3.12
uv run python experiments/run_proposed.py --cohorts BRCA --out-dir /tmp/demo/proposed
```

```bash
# Bảng 5.8: baseline ngoài (MoXGATE, DeepMoIC, MoGCN, moBRCA-net), ghi vào lightning_logs/baselines_matched/brca_report.json
uv run python -m train.baselines_matched --cohort BRCA --models moxgate,deepmoic,mogcn,mobrca
```

```bash
# Bảng 5.9: Hallmark (proposed, chỉ đổi từ điển Pathformer → 50 pathway Hallmark), BRCA ra 80.53±4.81
# (fold 5 train hơn 100 epoch nên có thể lệch nhẹ: index_add_ trên GPU không tất định)
uv run python experiments/run_proposed.py --pathway-db hallmark --cohorts BRCA --out-dir /tmp/demo/proposed_hallmark
# Bảng 5.9: ViT chunk
uv run python experiments/run_tokenizer.py --cohorts BRCA --out-dir /tmp/demo/tokenizer
```

```bash
# Bảng 5.10: bỏ nhánh residual, bỏ nhánh pathway
uv run python experiments/run_branches.py --cohorts BRCA --out-dir /tmp/demo/branches
```

```bash
# Bảng 5.11 và B.1: tắt fusion (concat) và từng assay riêng
uv run python experiments/run_suite.py --variants concat --cohorts BRCA --out-dir /tmp/demo/suite
uv run python experiments/run_single_omic.py --cohorts BRCA --out-dir /tmp/demo/single_omic
```

```bash
# Bảng 5.12: đảo chiều, all-to-all
uv run python experiments/run_wiring.py --variants reverse all2all --cohorts BRCA --out-dir /tmp/demo/wiring
```

```bash
# Bảng 5.13: co-attention hai chiều, decoder-style, MoXGATE-style joint
uv run python experiments/run_foreign_cross.py --cohorts BRCA --out-dir /tmp/demo/foreign_cross
```

```bash
# Bảng 5.14: bỏ gate, gate cố định α = 0.5
uv run python experiments/run_no_gate.py --cohorts BRCA --out-dir /tmp/demo/no_gate
uv run python experiments/run_fixed_gate.py --cohorts BRCA --out-dir /tmp/demo/fixed_gate
```

```bash
# Bảng 5.15: phân tích giá trị gate trên BRCA (đọc epoch đã chọn trong experiments/results/proposed)
uv run python experiments/run_gate_audit.py
# Cùng phân tích cho bản đảo chiều (đọc epoch trong experiments/results/wiring)
uv run python experiments/run_gate_audit.py --variant reverse
```

```bash
# Bảng B.3: một vector mỗi omic, MoXGATE + pathway tokenizer
uv run python experiments/run_suite.py --variants linear_1x128 linear_1x256 moxgate_pathway --cohorts BRCA --out-dir /tmp/demo/suite
```

Per-class F1 của Bảng B.2 nằm trong `summary.f1_per_class_mean` của `results.json` sau khi chạy proposed.


| Bảng          | Script                                                      | Khóa kết quả                                           | Model                                                       |
| ------------- | ----------------------------------------------------------- | ------------------------------------------------------ | ----------------------------------------------------------- |
| 5.8–5.15, B.2 | `run_proposed.py`                                           | `proposed`                                             | `proposed.py`                                               |
| 5.8           | `train.baselines_matched`                                   | `moxgate`, `deepmoic`, `mogcn`, `mobrca`               | `baselines/`                                                |
| 5.9           | `run_proposed.py --pathway-db hallmark`, `run_tokenizer.py` | `proposed` (trong `proposed_hallmark`), `vit_chunk_64` | `proposed.py`, `vit_chunks.py`                              |
| 5.10          | `run_branches.py`                                           | `no_residual`, `no_pathway`                            | `no_residual.py`, `no_pathway.py`                           |
| 5.11, B.1     | `run_suite.py`, `run_single_omic.py`                        | `concat`, `mrna_only`, `cnv_only`, `rppa_only`         | `concat.py`, `single_omic.py`                               |
| 5.12          | `run_wiring.py`                                             | `reverse`, `all2all`                                   | `reverse_order.py`, `all_to_all.py`                         |
| 5.13          | `run_foreign_cross.py`                                      | `coattn_bidir`, `decoder_primary`, `moxgate_joint`     | `coattn_bidir.py`, `decoder_primary.py`, `moxgate_joint.py` |
| 5.14          | `run_no_gate.py`, `run_fixed_gate.py`                       | `nogate_bio`, `fixed_gate_0.5`                         | `no_gate.py`, `fixed_gate.py`                               |
| 5.15          | `run_gate_audit.py`                                         | đọc epoch từ `proposed` / `reverse`                    | `proposed.py`, `reverse_order.py`                           |
| B.3           | `run_suite.py`                                              | `linear_1x128`, `linear_1x256`, `moxgate_pathway`      | `linear_one_vector.py`, `moxgate_pathway.py`                |


