# Hallmark thay Pathformer (chỉ đổi database)

`hallmark_tokens` ở Bảng 5.9 đổi cùng lúc ba thứ: database (Pathformer → Hallmark), bỏ nhánh residual, và mỗi pathway thành một token. Vì vậy không tách được ảnh hưởng của riêng database.

Lần chạy này giữ nguyên cấu hình đề xuất (bottleneck pathway, nhánh residual `64 / 64 / 16`, token `256 / 256 / 16`, hai cạnh cross-attention, gate theo token) và chỉ đổi database từ Pathformer (1.497 pathway) sang MSigDB Hallmark (50 pathway). Cùng protocol: nested 5-fold, seed 42.

## Lệnh

```bash
cd code_submission
uv run python experiments/run_proposed.py --pathway-db hallmark
```

Kết quả: `experiments/results/proposed_hallmark/results.json`, khóa `proposed`.

## Kết quả

| Cohort | Đề xuất (Pathformer) F1 / Acc | Hallmark F1 / Acc | Δ F1 |
|---|---|---|---|
| BRCA | 89.58 / 91.78 | 80.53±4.81 / 84.55 | −9.05 |
| LUNG | 96.16 / 96.19 | 95.57±1.54 / 95.60 | −0.59 |
| COADREAD | 91.16 / 91.88 | 87.72±4.47 / 89.19 | −3.44 |
| Avg | 92.30 / 93.28 | 87.94 / 89.78 | −4.36 |

## Kết luận

Cùng kiến trúc, chỉ thay bộ pathway 1.497 của Pathformer bằng 50 pathway Hallmark thì Avg F1 giảm 4.36 điểm, giảm nhiều nhất ở BRCA. Không phải bộ pathway nào cũng cho kết quả như nhau: bộ phủ rộng và chi tiết hơn là thành phần quan trọng.
