"""3-seed (42, 123, 2024) deterministic controls & Stage-3 masked variants:
1. bio_stage3_masked: Full Bio (CNV -> mRNA -> Prot) + Stage 3 causal block-mask (seeds 42, 123, 2024)
2. rev_stage3_masked: Full Reverse (Prot -> mRNA -> CNV) + Stage 3 causal block-mask (seeds 42, 123, 2024)
3. uniform_cross_256x32: Full Bio with attn_type="uniform" (seeds 123, 2024; seed 42 loaded from results.json)
4. full_no_ts: Full Bio with use_pos_embed=False (seeds 123, 2024; seed 42 loaded from ablation report.json)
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
OUT_PATH = OUT_DIR / "stage3_and_controls_results.json"


def build_variant_model(
    oscar_cfg: dict,
    dims: dict[str, int],
    *,
    cross_order: tuple[str, str, str] = ("CNV", "mRNA", "Proteomics"),
    attn_type: str = "softmax",
    use_pos_embed: bool = True,
    stage3_causal_mask: bool = False,
) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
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
        use_pos_embed=use_pos_embed,
        use_original_for_proteomics=True,
        cross_order=cross_order,
        encoder_type="factorized",
        attn_type=attn_type,
        stage3_causal_mask=stage3_causal_mask,
    )


def main() -> None:
    configure_runtime()
    print(f"deterministic_algorithms={torch.are_deterministic_algorithms_enabled()}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    jobs = [
        (
            "bio_stage3_masked",
            (42, 123, 2024),
            {
                "cross_order": ("CNV", "mRNA", "Proteomics"),
                "attn_type": "softmax",
                "use_pos_embed": True,
                "stage3_causal_mask": True,
            },
        ),
        (
            "rev_stage3_masked",
            (42, 123, 2024),
            {
                "cross_order": ("Proteomics", "mRNA", "CNV"),
                "attn_type": "softmax",
                "use_pos_embed": True,
                "stage3_causal_mask": True,
            },
        ),
        (
            "uniform_cross_256x32",
            (123, 2024),
            {
                "cross_order": ("CNV", "mRNA", "Proteomics"),
                "attn_type": "uniform",
                "use_pos_embed": True,
                "stage3_causal_mask": False,
            },
        ),
        (
            "full_no_ts",
            (123, 2024),
            {
                "cross_order": ("CNV", "mRNA", "Proteomics"),
                "attn_type": "softmax",
                "use_pos_embed": False,
                "stage3_causal_mask": False,
            },
        ),
    ]

    for cohort_name in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort_name]
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{fid}", ref_cols, spec["prefix"]) for fid in range(1, 6)]
        dims = {k: int(folds[0]["dev"][k].shape[1]) for k in ("mRNA", "CNV", "Proteomics")}

        for job_name, seeds, kwargs in jobs:
            j_res = results.setdefault(job_name, {}).setdefault(cohort_name, {})
            for seed in seeds:
                sk = str(seed)
                if sk in j_res:
                    s = j_res[sk]["summary"]
                    print(
                        f"[SKIP] {job_name} | {cohort_name} | seed={seed} | "
                        f"F1={s['f1_macro_mean']*100:.2f}% | Acc={s['accuracy_mean']*100:.2f}%",
                        flush=True,
                    )
                    continue

                cfg_run = yaml.safe_load(open(ROOT / spec["oscar"]))
                cfg_run["train"]["seed"] = seed

                fn = lambda c=cfg_run, d=dims, kw=kwargs: build_variant_model(c, d, **kw)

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
                    "elapsed_sec": round(dt, 1),
                    "summary": s,
                    "folds": rows,
                }
                OUT_PATH.write_text(json.dumps(results, indent=2, default=float))
                print(
                    f"[DONE] {job_name} | {cohort_name} | seed={seed} | params={n_params:,} | "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% | "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}% | {dt:.1f}s",
                    flush=True,
                )

    print(f"\nAll done! Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
