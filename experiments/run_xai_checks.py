"""Exp 6: BRCA XAI attribution comparison (Vanilla |grad| vs InputxGrad vs Integrated Gradients),
Adebayo parameter randomization sanity check, and signed MSigDB Hallmark enrichment for LumA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import fisher_exact, spearmanr
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oscar_utils import _read_split_matrix, configure_runtime, set_seed
from train_token_oscar_matched import COHORTS, _stems, build_token_oscar, load_fold

CKPT_DIR = ROOT / "lightning_logs/token_oscar_biomarker"
GMT_PATH = ROOT / "resources/msigdb/h.all.v7.4.symbols.gmt"
OUT_DIR = ROOT / "experiments/defense_followup/exp6_xai_checks"
CLASS_NAMES = ["LumA", "LumB", "Basal", "HER2"]


def load_gmt(path: Path) -> dict[str, set[str]]:
    sets = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            sets[parts[0]] = set(parts[2:])
    return sets


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def compute_attributions(
    model: torch.nn.Module,
    x_dict: dict[str, torch.Tensor],
    y_np: np.ndarray,
    ig_steps: int = 32,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-class mean attributions for Vanilla |grad|, InputxGrad, and Integrated Gradients."""
    model.eval()
    omics = ("mRNA", "CNV", "Proteomics")
    n_classes = len(CLASS_NAMES)
    n_samples = len(y_np)

    # Accumulate per sample then average per class
    van_abs = {o: np.zeros((n_samples, x_dict[o].shape[1]), dtype=np.float32) for o in omics}
    ixg_signed = {o: np.zeros((n_samples, x_dict[o].shape[1]), dtype=np.float32) for o in omics}
    ig_signed = {o: np.zeros((n_samples, x_dict[o].shape[1]), dtype=np.float32) for o in omics}

    bs = 32
    for start in range(0, n_samples, bs):
        end = min(start + bs, n_samples)
        y_b = torch.from_numpy(y_np[start:end]).to(x_dict["mRNA"].device)

        # 1. Vanilla grad & Input x Grad
        inp = {o: x_dict[o][start:end].detach().clone().requires_grad_(True) for o in omics}
        logits = model(inp)
        target = logits.gather(1, y_b.unsqueeze(1)).sum()
        grads = torch.autograd.grad(target, [inp[o] for o in omics])
        for o, g in zip(omics, grads):
            van_abs[o][start:end] = g.detach().abs().cpu().numpy()
            ixg_signed[o][start:end] = (g * inp[o]).detach().cpu().numpy()

        # 2. Integrated Gradients (zero baseline)
        acc_g = {o: torch.zeros_like(x_dict[o][start:end]) for o in omics}
        alphas = torch.linspace(1.0 / ig_steps, 1.0, ig_steps, device=x_dict["mRNA"].device)
        for alpha in alphas:
            scaled_inp = {
                o: (x_dict[o][start:end] * alpha).detach().requires_grad_(True) for o in omics
            }
            logits_a = model(scaled_inp)
            target_a = logits_a.gather(1, y_b.unsqueeze(1)).sum()
            grads_a = torch.autograd.grad(target_a, [scaled_inp[o] for o in omics])
            for o, g in zip(omics, grads_a):
                acc_g[o] += g.detach()
        for o in omics:
            ig_val = (acc_g[o] / ig_steps) * x_dict[o][start:end]
            ig_signed[o][start:end] = ig_val.detach().cpu().numpy()

    res = {"vanilla_abs": {}, "input_x_grad_signed": {}, "input_x_grad_abs": {}, "ig_signed": {}, "ig_abs": {}}
    for o in omics:
        for c in range(n_classes):
            mask = y_np == c
            cname = CLASS_NAMES[c]
            res["vanilla_abs"].setdefault(o, {})[cname] = van_abs[o][mask].mean(axis=0)
            res["input_x_grad_signed"].setdefault(o, {})[cname] = ixg_signed[o][mask].mean(axis=0)
            res["input_x_grad_abs"].setdefault(o, {})[cname] = np.abs(ixg_signed[o][mask]).mean(axis=0)
            res["ig_signed"].setdefault(o, {})[cname] = ig_signed[o][mask].mean(axis=0)
            res["ig_abs"].setdefault(o, {})[cname] = np.abs(ig_signed[o][mask]).mean(axis=0)
    return res


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int = 20) -> float:
    ta = set(np.argsort(-np.abs(a))[:k].tolist())
    tb = set(np.argsort(-np.abs(b))[:k].tolist())
    return len(ta & tb) / float(k)


def run_ora(query: set[str], universe: set[str], gene_sets: dict[str, set[str]]) -> list[dict]:
    rows = []
    q = query & universe
    n_u = len(universe)
    n_q = len(q)
    for name, gs in gene_sets.items():
        g = gs & universe
        if len(g) < 5:
            continue
        ov = q & g
        a = len(ov)
        b = n_q - a
        c = len(g) - a
        d = n_u - a - b - c
        _, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
        rows.append(
            {
                "term": name,
                "overlap": a,
                "term_size": len(g),
                "query_size": n_q,
                "pval": float(pval),
                "genes": sorted(ov)[:15],
            }
        )
    pvals = np.array([r["pval"] for r in rows], dtype=float)
    qvals = bh_fdr(pvals)
    for r, qv in zip(rows, qvals):
        r["fdr_q"] = float(qv)
    rows.sort(key=lambda r: r["pval"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    ckpt_dir = args.ckpt_dir
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec = COHORTS["BRCA"]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    omics = ("mRNA", "CNV", "Proteomics")

    # Accumulate fold-averaged attributions and per-fold correlations
    corr_rows = []
    adebayo_rows = []
    luma_ig_signed_folds = []
    luma_ixg_signed_folds = []

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {name: fold["dev"][name].shape[1] for name in omics}
        x_test = {}
        for name in omics:
            scaler = StandardScaler().fit(fold["dev"][name])
            x_test[name] = torch.from_numpy(
                scaler.transform(fold["test"][name]).astype(np.float32)
            ).to(device)
        y_test = fold["y_test"]

        model = build_token_oscar(oscar_cfg, dims, 256, 32, 256, 4).to(device)
        ckpt = torch.load(ckpt_dir / f"fold_{fold_id}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])

        attrs = compute_attributions(model, x_test, y_test, ig_steps=32)
        luma_ig_signed_folds.append(attrs["ig_signed"]["mRNA"]["LumA"])
        luma_ixg_signed_folds.append(attrs["input_x_grad_signed"]["mRNA"]["LumA"])

        for o in omics:
            for cname in CLASS_NAMES:
                v = attrs["vanilla_abs"][o][cname]
                ixg = attrs["input_x_grad_abs"][o][cname]
                ig = attrs["ig_abs"][o][cname]
                corr_rows.append(
                    {
                        "fold": fold_id,
                        "omic": o,
                        "subtype": cname,
                        "spearman_van_vs_ixg": float(spearmanr(v, ixg).statistic),
                        "spearman_van_vs_ig": float(spearmanr(v, ig).statistic),
                        "spearman_ixg_vs_ig": float(spearmanr(ixg, ig).statistic),
                        "top20_overlap_van_vs_ixg": topk_overlap(v, ixg, 20),
                        "top20_overlap_van_vs_ig": topk_overlap(v, ig, 20),
                        "top20_overlap_ixg_vs_ig": topk_overlap(ixg, ig, 20),
                    }
                )

        # Adebayo parameter randomization sanity check (randomize Linear layers in classifier + fusion)
        set_seed(1000 + fold_id)
        for mod in (model.classifier, model.fusion):
            for sub in mod.modules():
                if isinstance(sub, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(sub.weight)
                    if sub.bias is not None:
                        torch.nn.init.zeros_(sub.bias)
        rand_attrs = compute_attributions(model, x_test, y_test, ig_steps=8)
        for o in omics:
            for cname in CLASS_NAMES:
                adebayo_rows.append(
                    {
                        "fold": fold_id,
                        "omic": o,
                        "subtype": cname,
                        "spearman_van_trained_vs_rand": float(
                            spearmanr(attrs["vanilla_abs"][o][cname], rand_attrs["vanilla_abs"][o][cname]).statistic
                        ),
                        "spearman_ig_trained_vs_rand": float(
                            spearmanr(attrs["ig_abs"][o][cname], rand_attrs["ig_abs"][o][cname]).statistic
                        ),
                        "top20_overlap_van_rand": topk_overlap(
                            attrs["vanilla_abs"][o][cname], rand_attrs["vanilla_abs"][o][cname], 20
                        ),
                        "top20_overlap_ig_rand": topk_overlap(
                            attrs["ig_abs"][o][cname], rand_attrs["ig_abs"][o][cname], 20
                        ),
                    }
                )
        print(f"[Exp6] Finished BRCA fold {fold_id}/5", flush=True)

    df_corr = pd.DataFrame(corr_rows)
    df_adeb = pd.DataFrame(adebayo_rows)
    df_corr.to_csv(out_dir / "attribution_comparison.csv", index=False)
    df_adeb.to_csv(out_dir / "adebayo_sanity_check.csv", index=False)

    # Signed MSigDB Hallmark ORA on LumA mRNA:
    # Take top-200 by |IG| and split by mean LumA expression sign (up vs down in LumA)
    mrna_genes = [str(g).split("|")[0] for g in ref_cols["mRNA"]]
    universe = set(mrna_genes)
    hallmarks = load_gmt(GMT_PATH)

    # Compute mean LumA z-score across all 5 test folds
    luma_x_means = []
    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        scaler = StandardScaler().fit(fold["dev"]["mRNA"])
        x_te = scaler.transform(fold["test"]["mRNA"])
        luma_x_means.append(x_te[fold["y_test"] == 0].mean(axis=0))
    mean_luma_expr = np.mean(luma_x_means, axis=0)

    mean_luma_ig_abs = np.mean(np.abs(luma_ig_signed_folds), axis=0)
    top200_idx = np.argsort(-mean_luma_ig_abs)[:200]
    pos_genes = {mrna_genes[i] for i in top200_idx if mean_luma_expr[i] > 0}
    neg_genes = {mrna_genes[i] for i in top200_idx if mean_luma_expr[i] < 0}

    ora_pos = run_ora(pos_genes, universe, hallmarks)
    ora_neg = run_ora(neg_genes, universe, hallmarks)
    pd.DataFrame(ora_pos).to_csv(out_dir / "luma_hallmark_ora_ig_up.csv", index=False)
    pd.DataFrame(ora_neg).to_csv(out_dir / "luma_hallmark_ora_ig_down.csv", index=False)

    summary = {
        "attribution_comparison_by_omic": df_corr.groupby("omic")[
            [
                "spearman_van_vs_ixg",
                "spearman_van_vs_ig",
                "spearman_ixg_vs_ig",
                "top20_overlap_van_vs_ixg",
                "top20_overlap_van_vs_ig",
                "top20_overlap_ixg_vs_ig",
            ]
        ]
        .mean()
        .to_dict(orient="index"),
        "adebayo_sanity_check_by_omic": df_adeb.groupby("omic")[
            [
                "spearman_van_trained_vs_rand",
                "spearman_ig_trained_vs_rand",
                "top20_overlap_van_rand",
                "top20_overlap_ig_rand",
            ]
        ]
        .mean()
        .to_dict(orient="index"),
        "luma_signed_hallmark_ig_pos100_sig": [r for r in ora_pos if r["fdr_q"] < 0.05][:10],
        "luma_signed_hallmark_ig_neg100_sig": [r for r in ora_neg if r["fdr_q"] < 0.05][:10],
    }
    (out_dir / "xai_summary.json").write_text(json.dumps(summary, indent=2))
    print("[Exp6] Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
