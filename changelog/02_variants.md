# Variant registry (ablation suite)

Source archived under `archive/models/` + `archive/scripts/`. Orchestrator: `train_ablation_full_rerun.py`.

## Swap (OSCAR ↔ MoXGATE)

| Name | Ý | File chính |
|------|---|------------|
| `oscar` | cascade+CLS, CE | gốc + `build_oscar` |
| `oscar_focal` | cascade+CLS, Focal | focal hook (đã revert khỏi tree) |
| `oscar_joint` | joint+weights trên encoder OSCAR | `ablation_swap.OscarJointModel` |
| `moxgate` / `moxgate_ce` | MoXGATE ± Focal | `models/moxgate.py` (vẫn trên repo) |
| `moxgate_cascade` | MoXGATE + cascade+CLS | `ablation_swap.MoXGATECascadeModel` |

## Overstack / stages

| Name | Ý | File |
|------|---|------|
| `oscar_no_cross` | bỏ cascade, giữ CLS | config flag / hypotheses |
| `oscar_cascade_mean` | cascade + mean pool | `ablation_swap` |
| `oscar_cascade_joint` | cascade + joint weights | `ablation_swap` |
| `oscar_cls_1layer` | CLS n_layers=1 | hypotheses |
| `cascade_stopgrad_cls` | stopgrad tầng 2→1 | `ablation_hypotheses` |
| `cascade_reverse` | đảo chiều prior | `ablation_hypotheses` |
| `encode_mean` | encode → mean | `ablation_hypotheses` |
| `oscar_no_cross_modsa` | bỏ cascade + thêm modSA + CLS | `ablation_hypotheses` |

## Clean + order

| Name | Ý | File |
|------|---|------|
| `modsa_symmetric` | clean trunk (= MoXGATE-CE path) | `ordered_clean_fusion` |
| `ordered_bias` | attn bias mềm theo thứ tự omic | `ordered_clean_fusion` |
| `soft_gate` | residual order có α | `ordered_clean_fusion` |
| `causal` | mask nhân quả cứng | `ordered_clean_fusion` |

## Scripts

- `train_ablation_swap.py` — swap loss/fusion
- `train_ablation_hypotheses.py` / `train_ablation_oscar_stages.py` — overstack
- `train_ablation_ordered_clean.py` — clean+order
- `train_ablation_full_rerun.py` — full registry + resume + tables
- `stats_folds.py` — paired Δ, CI, t/p
