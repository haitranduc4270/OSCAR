"""Exp 5: 3-seed stability (seeds 42, 123, 2024) for TokenOSCAR, Concatenation,
Reverse order, and mRNA-only, plus Nadeau-Bengio (2003) corrected resampled t-tests.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp5_multiseed_stats"
SEEDS = [42, 123, 2024]


def nadeau_bengio_ttest(a: np.ndarray, b: np.ndarray, k: int = 5) -> dict:
    """Nadeau & Bengio (2003) corrected resampled paired t-test for k-fold CV (or repeated k-fold)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    mean_d = float(diff.mean())
    var_d = float(diff.var(ddof=1)) if n > 1 else 0.0
    # n_test / n_train = 1 / (k - 1) = 0.25 for 5-fold CV
    corr_var = (1.0 / n + 1.0 / (k - 1)) * var_d
    se = float(np.sqrt(max(corr_var, 1e-12)))
    t_stat = mean_d / se
    df = n - 1
    p_val = float(2.0 * student_t.sf(abs(t_stat), df))
    t_crit = float(student_t.ppf(0.975, df))
    return {
        "n_pairs": n,
        "mean_diff": mean_d,
        "se_corrected": se,
        "t_stat": float(t_stat),
        "df": df,
        "p_value": p_val,
        "ci95_low": mean_d - t_crit * se,
        "ci95_high": mean_d + t_crit * se,
    }


def build_variant(oscar_cfg: dict, dims: dict[str, int], vname: str) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    common = dict(
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(model_cfg["n_layers"]),
        fusion_hidden=int(model_cfg["fusion_hidden"]),
        dropout=float(model_cfg["dropout"]),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    if vname == "TokenOSCAR":
        return TokenOSCARModel(
            input_dims=dims,
            use_cross_attention=True,
            use_gated_fusion=True,
            use_original_for_proteomics=True,
            use_self_attention=True,
            cross_order=("CNV", "mRNA", "Proteomics"),
            **common,
        )
    if vname == "Concat":
        return TokenOSCARModel(
            input_dims=dims,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
            **common,
        )
    if vname == "Reverse":
        return TokenOSCARModel(
            input_dims=dims,
            use_cross_attention=True,
            use_gated_fusion=True,
            use_original_for_proteomics=True,
            use_self_attention=True,
            cross_order=("Proteomics", "mRNA", "CNV"),
            **common,
        )
    if vname == "mRNA_only":
        return TokenOSCARModel(
            input_dims={"mRNA": dims["mRNA"]},
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
            **common,
        )
    raise ValueError(f"Unknown variant {vname}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = ["TokenOSCAR", "Concat", "Reverse", "mRNA_only"]
    results: dict[str, dict] = {}
    stats: dict[str, dict] = {}

    for cohort in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort]
        base_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
        dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}

        results[cohort] = {}
        f1_all_seeds: dict[str, list[float]] = {v: [] for v in variants}

        for vname in variants:
            results[cohort][vname] = {"seeds": {}}
            for seed in SEEDS:
                cfg = copy.deepcopy(base_cfg)
                cfg["train"]["seed"] = seed
                rows = []
                for fid, fold in enumerate(folds, start=1):
                    row = run_oscar_fold(
                        cfg,
                        dims,
                        fold,
                        device,
                        MATCHED_MAX_EPOCHS,
                        build=lambda vn=vname: build_variant(cfg, dims, vn),
                    )
                    row["fold"] = fid
                    rows.append(row)
                s = summarize(rows)
                results[cohort][vname]["seeds"][str(seed)] = {"summary": s, "folds": rows}
                f1_all_seeds[vname].extend([r["test"]["f1_macro"] for r in rows])
            arr = np.array(f1_all_seeds[vname])
            results[cohort][vname]["pooled_3seed_mean"] = float(arr.mean())
            results[cohort][vname]["pooled_3seed_std"] = float(arr.std())
            print(
                f"[Exp5 {cohort} {vname}] 3-seed (15 folds) F1={arr.mean()*100:.2f}±{arr.std()*100:.2f}%",
                flush=True,
            )

        # Nadeau-Bengio corrected t-tests on 15 paired runs (3 seeds x 5 folds)
        stats[cohort] = {}
        for other in ("Concat", "Reverse", "mRNA_only"):
            st = nadeau_bengio_ttest(f1_all_seeds["TokenOSCAR"], f1_all_seeds[other], k=5)
            stats[cohort][f"TokenOSCAR_vs_{other}"] = st
            print(
                f"[Exp5 Stats {cohort}] TokenOSCAR vs {other}: "
                f"delta={st['mean_diff']*100:+.2f}%, t={st['t_stat']:.2f}, p={st['p_value']:.4f}",
                flush=True,
            )

    (out_dir / "multiseed_results.json").write_text(json.dumps({"results": results, "stats": stats}, indent=2))
    print(f"[Exp5] Saved results to {out_dir / 'multiseed_results.json'}", flush=True)


if __name__ == "__main__":
    main()
