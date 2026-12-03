# Changelog — ablation / thử nghiệm (local archive)

Folder này **bị gitignore**. Giữ report + code snapshot để theo dõi; không nằm trên repo.

## Đang giữ trên git (OSCAR-v2 sạch)

| File | Vai trò |
|------|---------|
| `models/self_attn_fusion_v2.py` | Trunk: encode → modSA → joint → weights → CE |
| `configs/config_oscar_v2_brca.yaml` | Config BRCA |
| `train_oscar_v2.py` | Matched 5-fold runner |
| `train.py` | Wire `self_attn_fusion_v2` |

## Report theo dõi

| Path | Nội dung |
|------|----------|
| `01_findings.md` | Kết luận ablation → quyết định v2 |
| `02_variants.md` | Registry ablation cũ |
| `03_stats_note.md` | Paired Δ + 95% CI |
| `ideas_sweep/` | 25 ý fusion (PLAN + REPORT + report.json) |
| `order_ab/` | Soft order bias/soft_gate vs none |
| `archive/` | Code ablation cũ + results full rerun |

## Đã hủy khỏi working tree (không commit)

- Soft order hooks trong `self_attn_fusion_v2.py` / runner / config
- `models/oscar_v2_ideas.py`, `train_oscar_v2_ideas.py`
