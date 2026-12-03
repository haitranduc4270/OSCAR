"""Dense tokenizer (OmicToTokens) rigorous controls under OSCAR_DETERMINISTIC=1:
1. 1x128 (d_mid=256) across 3 seeds (42, 123, 2024) x 5 folds x 3 cohorts
2. 1x128 param-matched to 256x32 across 3 seeds (42, 123, 2024) x 5 folds x 3 cohorts
3. Uniform cross-attention control (attn_type='uniform') on 256x32, seed 42 x 5 folds x 3 cohorts
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["OSCAR_DETERMINISTIC"] = "1"

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = Path(__file__).resolve().parent
OUT_PATH = OUT_DIR / "results.json"


def build_oscar(
    oscar_cfg: dict,
    dims: dict,
    num_tokens: int,
    token_dim: int,
    d_mid: int = 256,
    attn_type: str = "softmax",
) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=num_tokens,
        token_dim=token_dim,
        d_mid=d_mid,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_self_attention=True,
        use_self_gate=True,
        use_pos_embed=True,
        use_original_for_proteomics=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        encoder_type="factorized",
        attn_type=attn_type,
    )


def find_param_matched_d_mid(oscar_cfg: dict, dims: dict) -> int:
    target = sum(p.numel() for p in build_oscar(oscar_cfg, dims, 256, 32, 256).parameters())
    lo, hi = 256, 2048
    while lo < hi:
        mid = (lo + hi) // 2
        n = sum(p.numel() for p in build_oscar(oscar_cfg, dims, 1, 128, mid).parameters())
        if n < target:
            lo = mid + 1
        else:
            hi = mid
    cand = [lo - 1, lo]
    best = min(
        cand,
        key=lambda d: abs(sum(p.numel() for p in build_oscar(oscar_cfg, dims, 1, 128, d).parameters()) - target),
    )
    return int(best)


def main() -> None:
    configure_runtime()
    print(f"deterministic_algorithms={torch.are_deterministic_algorithms_enabled()}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    jobs = [
        ("t1_m128", (42, 123, 2024)),
        ("t1_m128_pm", (42, 123, 2024)),
        ("uniform_cross_256x32", (42,)),
    ]

    for cohort_name in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort_name]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{fid}", ref_cols, spec["prefix"]) for fid in range(1, 6)]
        dims = {k: int(folds[0]["dev"][k].shape[1]) for k in ("mRNA", "CNV", "Proteomics")}
        pm_d_mid = find_param_matched_d_mid(oscar_cfg, dims)

        for job_name, seeds in jobs:
            j_res = results.setdefault(job_name, {}).setdefault(cohort_name, {})
            for seed in seeds:
                sk = str(seed)
                if sk in j_res:
                    s = j_res[sk]["summary"]
                    print(f"[SKIP] {job_name} | {cohort_name} | seed={seed} | F1={s['f1_macro_mean']*100:.2f}%", flush=True)
                    continue

                cfg_run = yaml.safe_load(open(ROOT / spec["oscar"]))
                cfg_run["train"]["seed"] = seed

                if job_name == "t1_m128":
                    fn = lambda c=cfg_run, d=dims: build_oscar(c, d, 1, 128, 256, "softmax")
                elif job_name == "t1_m128_pm":
                    fn = lambda c=cfg_run, d=dims, dm=pm_d_mid: build_oscar(c, d, 1, 128, dm, "softmax")
                else:
                    fn = lambda c=cfg_run, d=dims: build_oscar(c, d, 256, 32, 256, "uniform")

                t0 = time.time()
                probe = fn()
                n_params = int(sum(p.numel() for p in probe.parameters()))
                del probe

                rows = []
                for fid, fold in enumerate(folds, start=1):
                    row = run_oscar_fold(cfg_run, dims, fold, device, MATCHED_MAX_EPOCHS, build=fn)
                    row["fold"] = fid
                    rows.append(row)
                s = summarize(rows)
                dt = time.time() - t0
                j_res[sk] = {
                    "seed": seed,
                    "params_total": n_params,
                    "d_mid": pm_d_mid if job_name == "t1_m128_pm" else 256,
                    "elapsed_sec": round(dt, 1),
                    "summary": s,
                    "folds": rows,
                }
                OUT_PATH.write_text(json.dumps(results, indent=2, default=float))
                print(
                    f"[DONE] {job_name} | {cohort_name} | seed={seed} | params={n_params:,} | "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}% ({dt:.0f}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
