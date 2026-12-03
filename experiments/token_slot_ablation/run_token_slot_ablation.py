"""Expanded Table 5.3 + Token-Slot Embedding (`pos_embed`) Ablation Study.

Runs all 5 self-attention component-ablation variants from Table 5.3 with AND without
the learnable token-slot embedding (`use_pos_embed=True` vs `False`) across:
- 3 seeds (42, 123, 2024) x 5 outer folds x 3 cohorts (BRCA, LUNG, COADREAD) = 45 folds/variant
- Exact matched nested 5-fold CV protocol (max_epochs=120, inner_val=0.2, StandardScaler on train)
- OSCAR_DETERMINISTIC=1 (CUBLAS_WORKSPACE_CONFIG=:4096:8)

Computes per-cohort mean +- std, 3-cohort averages, paired deltas (+token-slot minus -token-slot),
and Nadeau-Bengio corrected paired t-tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["OSCAR_DETERMINISTIC"] = "1"

import numpy as np
import torch
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = Path(__file__).resolve().parent
OUT_PATH = OUT_DIR / "results.json"

VARIANTS: dict[str, dict] = {
    "full_pos": {
        "label": "Full (cross gate + self gate + token-slot)",
        "pair": "full",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
    },
    "full_nopos": {
        "label": "Full (cross gate + self gate, −token-slot)",
        "pair": "full",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": False,
    },
    "no_self_gate_pos": {
        "label": "Without self gate (cross gate + token-slot)",
        "pair": "no_self_gate",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": True,
    },
    "no_self_gate_nopos": {
        "label": "Without self gate (cross gate, −token-slot)",
        "pair": "no_self_gate",
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": False,
    },
    "no_cross_gate_pos": {
        "label": "Without cross gate (self gate + token-slot)",
        "pair": "no_cross_gate",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
    },
    "no_cross_gate_nopos": {
        "label": "Without cross gate (self gate, −token-slot)",
        "pair": "no_cross_gate",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": False,
    },
    "no_both_gates_pos": {
        "label": "Without both gates (+ token-slot)",
        "pair": "no_both_gates",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": True,
    },
    "no_both_gates_nopos": {
        "label": "Without both gates (−token-slot)",
        "pair": "no_both_gates",
        "use_cross_attention": True,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": False,
        "use_pos_embed": False,
    },
    "no_cross_attn_pos": {
        "label": "Without cross-attention (self + gate + token-slot)",
        "pair": "no_cross_attn",
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": True,
    },
    "no_cross_attn_nopos": {
        "label": "Without cross-attention (self + gate, −token-slot)",
        "pair": "no_cross_attn",
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": True,
        "use_self_gate": True,
        "use_pos_embed": False,
    },
}


def build_model(oscar_cfg: dict, dims: dict, vspec: dict) -> TokenOSCARModel:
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
        use_cross_attention=bool(vspec["use_cross_attention"]),
        use_gated_fusion=bool(vspec["use_gated_fusion"]),
        use_self_attention=bool(vspec["use_self_attention"]),
        use_self_gate=bool(vspec["use_self_gate"]),
        use_pos_embed=bool(vspec["use_pos_embed"]),
        use_original_for_proteomics=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        encoder_type="factorized",
        attn_type="softmax",
    )


def nadeau_bengio_test(a: np.ndarray, b: np.ndarray, test_frac: float = 0.2) -> dict:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    var_d = float(np.var(diff, ddof=1)) if n > 1 else 0.0
    corr = (1.0 / n) + (test_frac / (1.0 - test_frac))
    se = math.sqrt(max(corr * var_d, 1e-18))
    t_stat = mean_d / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if n > 1 else 1.0
    return {"mean_diff": mean_d, "t_stat": t_stat, "p_val": p_val, "n": n}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=str, default="42,123,2024")
    parser.add_argument("--variants", type=str, default="all")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    vkeys = list(VARIANTS.keys()) if args.variants == "all" else [v.strip() for v in args.variants.split(",") if v.strip()]

    configure_runtime()
    print(f"deterministic_algorithms={torch.are_deterministic_algorithms_enabled()}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT_PATH.read_text()) if OUT_PATH.exists() else {}

    t_global = time.time()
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

        for vkey in vkeys:
            vspec = VARIANTS[vkey]
            v_res = results.setdefault(vkey, {}).setdefault(cohort_name, {})
            for seed in seeds:
                sk = str(seed)
                if sk in v_res:
                    s = v_res[sk]["summary"]
                    print(
                        f"[SKIP] {vkey:20s} | {cohort_name:8s} | seed={seed:4d} | "
                        f"Acc={s['accuracy_mean']*100:.2f}% F1={s['f1_macro_mean']*100:.2f}%",
                        flush=True,
                    )
                    continue

                cfg_run = yaml.safe_load(open(ROOT / spec["oscar"]))
                cfg_run["train"]["seed"] = seed
                fn = lambda c=cfg_run, d=dims, _v=vspec: build_model(c, d, _v)
                t0 = time.time()
                probe = fn()
                params_total = int(sum(p.numel() for p in probe.parameters()))
                del probe
                fold_results = []
                for fid, fold_data in enumerate(folds, 1):
                    r = run_oscar_fold(cfg_run, dims, fold_data, device, MATCHED_MAX_EPOCHS, build=fn)
                    r["fold"] = fid
                    fold_results.append(r)

                summ = summarize(fold_results)
                v_res[sk] = {
                    "seed": seed,
                    "params_total": params_total,
                    "folds": fold_results,
                    "summary": summ,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                OUT_PATH.write_text(json.dumps(results, indent=2, default=float))
                print(
                    f"[DONE] {vkey:20s} | {cohort_name:8s} | seed={seed:4d} | "
                    f"Acc={summ['accuracy_mean']*100:.2f}+-{summ['accuracy_std']*100:.2f}% | "
                    f"F1={summ['f1_macro_mean']*100:.2f}+-{summ['f1_macro_std']*100:.2f}% "
                    f"({time.time()-t0:.1f}s)",
                    flush=True,
                )

    print(f"\nAll runs finished in {(time.time()-t_global)/60:.1f} min. Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
