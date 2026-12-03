"""Round-2 defense experiments (AI-focused), same matched nested 5-fold protocol as exp5/exp11.

Jobs (run one per process, they can run in parallel on one GPU):
  t128         TokenOSCAR with T=128, M=32 (current architecture), seed 42, all 3 cohorts.
               Used with exp5 TokenOSCAR (T=256, seed 42) for nested selection of T.
  wd           BRCA, default T=256 with weight decay in {1e-2, 1e-1} (dropout 0.4).
  perm         BRCA, default model trained on randomly permuted labels (leakage / chance sanity check).
  concat_seeds Concat matched to TokenOSCAR parameter count (d_mid from exp11), seeds 123 and 2024,
               all 3 cohorts (seed 42 already exists in exp11).

Usage:
  .venv/bin/python experiments/round2/run_round2_train.py --job t128
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/round2/results"
EXP11_PATH = ROOT / "experiments/defense_followup/exp11_param_matched/param_matched_results.json"


def build_concat_matched(oscar_cfg: dict, dims: dict, d_mid: int) -> TokenOSCARModel:
    """Concat (no cross/self attention) with widened d_mid, as exp11 'concat_256x32_matched'.

    exp11 was run before TokenOSCARModel defaulted use_self_gate/use_pos_embed to True, so the
    no-self-attention variant must disable them explicitly (they have no parameters without self-attn).
    """
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=d_mid,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=False,
        use_gated_fusion=False,
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
    )


def get_folds(cohort: str):
    spec = COHORTS[cohort]
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    return folds, dims


def build_tokenoscar(oscar_cfg: dict, dims: dict, num_tokens: int = 256) -> TokenOSCARModel:
    """Same construction as exp5 'TokenOSCAR' variant, with configurable T."""
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=num_tokens,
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
        use_original_for_proteomics=True,
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
    )


def run_cv(cfg_base: dict, folds: list, dims: dict, device, build, seed: int, permute: bool = False):
    cfg = copy.deepcopy(cfg_base)
    cfg["train"]["seed"] = seed
    rng = np.random.default_rng(seed)
    rows = []
    for fid, fold in enumerate(folds, start=1):
        f = fold
        if permute:
            f = {**fold, "y_dev": rng.permutation(fold["y_dev"]), "y_test": rng.permutation(fold["y_test"])}
        row = run_oscar_fold(cfg, dims, f, device, MATCHED_MAX_EPOCHS, build=lambda: build(cfg, dims))
        row["fold"] = fid
        rows.append(row)
    return {"seed": seed, "summary": summarize(rows), "folds": rows}


def report(tag: str, res: dict) -> None:
    s = res["summary"]
    print(
        f"[{tag}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
        f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}% "
        f"chosen_epoch={[r['chosen_epoch'] for r in res['folds']]}",
        flush=True,
    )


def job_t128(device):
    out = {}
    for cohort in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort]
        cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds, dims = get_folds(cohort)
        n_params = sum(p.numel() for p in build_tokenoscar(cfg, dims, 128).parameters())
        print(f"[t128 {cohort}] params={n_params:,}", flush=True)
        t0 = time.time()
        res = run_cv(cfg, folds, dims, device, lambda c, d: build_tokenoscar(c, d, 128), seed=42)
        res["elapsed_sec"] = round(time.time() - t0, 1)
        res["params_total"] = n_params
        out[cohort] = res
        report(f"t128 {cohort}", res)
    return out


def job_wd(device):
    cohort = "BRCA"
    spec = COHORTS[cohort]
    base = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds, dims = get_folds(cohort)
    out = {}
    for wd in (1e-2, 1e-1):
        cfg = copy.deepcopy(base)
        cfg["train"]["weight_decay"] = wd
        res = run_cv(cfg, folds, dims, device, lambda c, d: build_tokenoscar(c, d, 256), seed=42)
        res["weight_decay"] = wd
        out[f"wd_{wd:g}"] = res
        report(f"wd={wd:g} BRCA", res)
    return out


def job_perm(device):
    cohort = "BRCA"
    spec = COHORTS[cohort]
    base = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds, dims = get_folds(cohort)
    res = run_cv(base, folds, dims, device, lambda c, d: build_tokenoscar(c, d, 256), seed=42, permute=True)
    report("PERMUTED-LABEL BRCA", res)
    return {"permuted_labels": res}


def job_concat_seeds(device):
    exp11 = json.loads(EXP11_PATH.read_text())
    out = {}
    for cohort in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort]
        base = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds, dims = get_folds(cohort)
        d_mid = int(exp11[cohort]["concat_256x32_matched"]["d_mid"])
        n_params = sum(p.numel() for p in build_concat_matched(base, dims, d_mid).parameters())
        exp11_params = int(exp11[cohort]["concat_256x32_matched"]["params_total"])
        print(f"[concat {cohort}] d_mid={d_mid} params={n_params:,} (exp11 recorded {exp11_params:,})", flush=True)
        out[cohort] = {"d_mid": d_mid, "params_total": n_params, "exp11_params_total": exp11_params}
        for seed in (42, 123, 2024):
            res = run_cv(
                base,
                folds,
                dims,
                device,
                lambda c, d, dm=d_mid: build_concat_matched(c, d, dm),
                seed=seed,
            )
            out[cohort][str(seed)] = res
            report(f"concat_matched d_mid={d_mid} {cohort} seed={seed}", res)
    return out


JOBS = {
    "t128": (job_t128, "t128_seed42.json"),
    "wd": (job_wd, "wd_brca.json"),
    "perm": (job_perm, "perm_brca.json"),
    "concat_seeds": (job_concat_seeds, "concat_matched_seeds.json"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True, choices=list(JOBS))
    args = parser.parse_args()

    configure_runtime()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fn, fname = JOBS[args.job]
    t0 = time.time()
    result = fn(device)
    result["_elapsed_total_sec"] = round(time.time() - t0, 1)
    (OUT_DIR / fname).write_text(json.dumps(result, indent=2))
    print(f"[{args.job}] saved {OUT_DIR / fname} ({result['_elapsed_total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
