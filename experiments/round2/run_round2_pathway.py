"""Round-2 RQ3 experiments: is biological pathway grouping better than random grouping, and
how does pathway-TokenOSCAR compare with unconstrained OmicToTokens at 3 seeds?

Jobs (one per process; they can run in parallel on one GPU):
  pw3_nosa       Pathway all-3-omics (Pathformer 1,497 pw + unmapped residual), Cross+Gate, NO self-attention.
                 Seeds 42 (reproduction of pathway_ablation_suite t52:no_self_attn), 123, 2024.
  pw3_full       Same pathway encoder, full model (cross+gate+self-attn+self gate+pos). Seeds 123, 2024.
  pw3_concat     Same pathway encoder, flat concatenation (no cross/self attention). Seeds 123, 2024.
  unc_nosa       Unconstrained OmicToTokens 256x32, Cross+Gate, NO self-attention. Seeds 42, 123, 2024.
  rand_all3      Random-grouping control for pw3_nosa: gene identities randomly relabelled per omic
                 (pathway sizes, overlaps, coverage and feature degrees preserved). 2 draws, seed 42.
  rand_hallmark  Hallmark pw_bn (mRNA+CNV pathway bottleneck, Proteomics OmicToTokens, as exp10) at seed 42
                 (real) and 3 random-grouping draws at seed 42.

"No self-attention" is built with use_self_attention=False, use_self_gate=False, use_pos_embed=False.
The suite (run_pathway_ablation_suite.py) built these variants before the explicit validation existed;
the parameter counts below are checked against the recorded suite values.

Usage:
  .venv/bin/python experiments/round2/run_round2_pathway.py --job pw3_nosa
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, summarize
from run_round2_train import run_cv, report
from train_token_oscar_matched import COHORTS, _stems, load_fold

OUT_DIR = HERE / "results"
UNMAPPED_ALL3 = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_NAMES = ("BRCA", "LUNG", "COADREAD")


# ----------------------------------------------------------------------------- data
def load_cohort(cohort: str):
    spec = COHORTS[cohort]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    return oscar_cfg, folds, dims, ref_cols


def specs_all3(ref_cols: dict, source: str, db: dict) -> dict:
    """Pathway specs for mRNA, CNV (gene symbols) and Proteomics (curated RPPA->HGNC mapping)."""
    return {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), db[source]),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), db[source]),
        "Proteomics": build_pathway_spec(
            list(ref_cols["Proteomics"]), db[source], feature_mapper=rppa_feature_to_genes
        ),
    }


def specs_mrna_cnv(ref_cols: dict, source: str, db: dict) -> dict:
    return {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), db[source]),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), db[source]),
    }


def randomize_spec(spec: dict, rng: np.random.Generator) -> dict:
    """Random bijective relabelling of features. Pathway sizes, overlaps, coverage and per-feature
    degrees are preserved; only which genes belong together changes."""
    n_features = int(spec["coverage"]["n_features"])
    perm = rng.permutation(n_features)
    gene_idx = perm[np.asarray(spec["gene_idx"], dtype=np.int64)]
    mapped = set(int(i) for i in np.unique(gene_idx))
    unmapped = [i for i in range(n_features) if i not in mapped]
    new = dict(spec)
    new["gene_idx"] = gene_idx.tolist()
    new["unmapped_idx"] = unmapped
    new["coverage"] = dict(spec["coverage"], n_mapped=len(mapped), n_unmapped=len(unmapped))
    return new


# ----------------------------------------------------------------------------- models
def _common(oscar_cfg: dict, dims: dict, num_tokens: int) -> dict:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return dict(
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
        cross_order=("CNV", "mRNA", "Proteomics"),
    )


def build_pw_all3(oscar_cfg, dims, specs, kind: str) -> TokenOSCARModel:
    """Pathway-TokenOSCAR, all three omics pathway-grouped (suite configuration).
    kind: full | nosa | concat"""
    base = _common(oscar_cfg, dims, num_tokens=256)
    flags = {
        "full": dict(use_cross_attention=True, use_gated_fusion=True, use_self_attention=True),
        "nosa": dict(
            use_cross_attention=True, use_gated_fusion=True, use_self_attention=False,
            use_self_gate=False, use_pos_embed=False,
        ),
        "concat": dict(
            use_cross_attention=False, use_gated_fusion=False, use_self_attention=False,
            use_self_gate=False, use_pos_embed=False,
        ),
    }[kind]
    return TokenOSCARModel(
        **base,
        **flags,
        use_original_for_proteomics=True,
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=specs,
        pathway_unmapped_dim_per_omic=UNMAPPED_ALL3,
    )


def build_unc_nosa(oscar_cfg, dims) -> TokenOSCARModel:
    """Unconstrained OmicToTokens 256x32 with cross+gate and no self-attention."""
    base = _common(oscar_cfg, dims, num_tokens=256)
    return TokenOSCARModel(
        **base,
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
    )


def build_hallmark_bn(oscar_cfg, dims, specs) -> TokenOSCARModel:
    """exp10 'pw_bn_hallmark': pathway bottleneck on mRNA/CNV only, Proteomics OmicToTokens, full model."""
    base = _common(oscar_cfg, dims, num_tokens=256)
    return TokenOSCARModel(
        **base,
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        encoder_type="pathway_bottleneck",
        pathway_specs=specs,
        pathway_unmapped_dim_per_omic={"mRNA": 0, "CNV": 0},
    )


# ----------------------------------------------------------------------------- jobs
def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _pw_all3_cohort_runs(kind: str, seeds, device, randomize_draws=None, rand_tag_base=2000,
                         include_real: bool = True):
    """Run one pathway-all3 configuration on all cohorts. If randomize_draws is given, adds
    random-grouping draws (same seeds). include_real=False skips the real grouping (already in
    pw3_nosa for seed 42)."""
    out = {}
    db = {"pathformer": load_pathway_sets("pathformer")}
    for cohort in COHORT_NAMES:
        oscar_cfg, folds, dims, ref_cols = load_cohort(cohort)
        real = specs_all3(ref_cols, "pathformer", db)
        cohort_out = {}
        variants = [("real", real)] if include_real else []
        if randomize_draws:
            for d in randomize_draws:
                rng = np.random.default_rng(rand_tag_base + d)
                variants.append((f"draw{d}", {o: randomize_spec(real[o], rng) for o in real}))
        for tag, specs in variants:
            tag_out = {"params_total": n_params(build_pw_all3(oscar_cfg, dims, specs, kind))}
            for seed in seeds:
                res = run_cv(
                    oscar_cfg, folds, dims, device,
                    lambda c, d, sp=specs: build_pw_all3(c, d, sp, kind),
                    seed=seed,
                )
                tag_out[str(seed)] = res
                report(f"{kind} {tag} {cohort} seed={seed}", res)
            cohort_out[tag] = tag_out
        out[cohort] = cohort_out
    return out


def job_pw3_nosa(device):
    return _pw_all3_cohort_runs("nosa", seeds=(42, 123, 2024), device=device)


def job_pw3_full(device):
    return _pw_all3_cohort_runs("full", seeds=(123, 2024), device=device)


def job_pw3_concat(device):
    return _pw_all3_cohort_runs("concat", seeds=(123, 2024), device=device)


def job_rand_all3(device):
    return _pw_all3_cohort_runs(
        "nosa", seeds=(42,), device=device, randomize_draws=(1, 2), include_real=False
    )


def job_unc_nosa(device):
    out = {}
    for cohort in COHORT_NAMES:
        oscar_cfg, folds, dims, _ = load_cohort(cohort)
        cohort_out = {"params_total": n_params(build_unc_nosa(oscar_cfg, dims))}
        for seed in (42, 123, 2024):
            res = run_cv(oscar_cfg, folds, dims, device, lambda c, d: build_unc_nosa(c, d), seed=seed)
            cohort_out[str(seed)] = res
            report(f"unc_nosa {cohort} seed={seed}", res)
        out[cohort] = cohort_out
    return out


def job_rand_hallmark(device):
    db = {"hallmark": load_pathway_sets("hallmark")}
    out = {}
    for cohort in COHORT_NAMES:
        oscar_cfg, folds, dims, ref_cols = load_cohort(cohort)
        real = specs_mrna_cnv(ref_cols, "hallmark", db)
        cohort_out = {}
        variants = [("real", real)]
        for d in (1, 2, 3):
            rng = np.random.default_rng(3000 + d)
            variants.append((f"draw{d}", {o: randomize_spec(real[o], rng) for o in real}))
        for tag, specs in variants:
            tag_out = {"params_total": n_params(build_hallmark_bn(oscar_cfg, dims, specs))}
            res = run_cv(
                oscar_cfg, folds, dims, device,
                lambda c, d, sp=specs: build_hallmark_bn(c, d, sp),
                seed=42,
            )
            tag_out["42"] = res
            report(f"hallmark_bn {tag} {cohort} seed=42", res)
            cohort_out[tag] = tag_out
        out[cohort] = cohort_out
    return out


JOBS = {
    "pw3_nosa": (job_pw3_nosa, "pathway_nosa_seeds.json"),
    "pw3_full": (job_pw3_full, "pathway_full_seeds.json"),
    "pw3_concat": (job_pw3_concat, "pathway_concat_seeds.json"),
    "unc_nosa": (job_unc_nosa, "unconstrained_nosa_seeds.json"),
    "rand_all3": (job_rand_all3, "random_all3_nosa.json"),
    "rand_hallmark": (job_rand_hallmark, "random_hallmark_bn.json"),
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
