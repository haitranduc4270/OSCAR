"""Homogenization probe on Pathway residual NoSA (pw_bn_pathformer_res_all3).

Tokenizer: PathwayBottleneckToTokens (Pathformer 1,497 pathways + unmapped residual
64/64/16), T=256/256/16, M=32. Stack: cross+gate, no self-attention / self-gate / pos.

Models (BRCA, seed 42, 5 folds):
  chain        Bio 2-edge named modules (suite ``no_self_attn`` epochs)
  chain_norm   same 2 edges via normalized-residual weighted branch (nested select)
  all2all      6 edges NoSA (claim ``nosa_all2all`` epochs)

Usage:
  .venv/bin/python -m experiments.round2.homogenization_probe_pathway_nosa
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.round2.homogenization_probe import (  # noqa: E402
    MODELS,
    OMICS,
    VARIANT_WEIGHTS,
    extract,
    linear_cka,
    ms,
    probe,
    retrain_fixed,
    scale_fold,
)
from experiments.run_pathway_ablation_suite import (  # noqa: E402
    UNMAPPED_DIMS,
    _default_oscar_cfg,
    build_variant,
)
from models.pathway_tokenizer import (  # noqa: E402
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from models.token_oscar import ALL_DIRECTED_EDGES
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    make_loader,
    run_oscar_fold,
)
from train.token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

COHORT = "BRCA"
SUITE_JSON = ROOT / "experiments/pathway_ablation_suite/results.json"
CLAIM_JSON = ROOT / "experiments/pathway_ablation_suite/nosa_claim/results.json"
CKPT_DIR = ROOT / "lightning_logs/homogenization_probe_pathway_nosa"
OUT_DIR = ROOT / "experiments/round2/homogenization_probe_pathway_nosa"

NOSA_CHAIN = _default_oscar_cfg(
    use_cross_attention=True,
    use_gated_fusion=True,
    use_self_attention=False,
    use_self_gate=False,
    use_pos_embed=False,
    cross_order=("CNV", "mRNA", "Proteomics"),
    cross_edges=None,
    fixed_edge_weights=None,
)

NOSA_WEIGHTED_BASE = _default_oscar_cfg(
    use_cross_attention=True,
    use_gated_fusion=True,
    use_self_attention=False,
    use_self_gate=False,
    use_pos_embed=False,
    cross_order=("CNV", "mRNA", "Proteomics"),
    cross_edges=list(ALL_DIRECTED_EDGES),
)


def _epochs_from(path: Path, variant: str) -> list[int]:
    payload = json.loads(path.read_text())
    folds = payload["BRCA"][variant]["folds"]
    by_fold = {int(row["fold"]): int(row["chosen_epoch"]) for row in folds}
    return [by_fold[i] for i in range(1, 6)]


def _ref_f1_from(path: Path, variant: str) -> list[float]:
    payload = json.loads(path.read_text())
    folds = payload["BRCA"][variant]["folds"]
    by_fold = {int(row["fold"]): float(row["test"]["f1_macro"]) for row in folds}
    return [by_fold[i] for i in range(1, 6)]


def weighted_cfg(weights: list[float]) -> dict:
    cfg = dict(NOSA_WEIGHTED_BASE)
    cfg["fixed_edge_weights"] = list(weights)
    return cfg


def get_model(name, fold_id, oscar_cfg, dims, fold, scaled, device, pw_specs, epochs, refs):
    path = CKPT_DIR / name / f"fold_{fold_id}.pt"

    if name == "chain":
        vcfg = NOSA_CHAIN
        build = lambda: build_variant(COHORT, oscar_cfg, dims, vcfg, pw_specs)  # noqa: E731
        epoch, ref = epochs["chain"][fold_id - 1], refs["chain"][fold_id - 1]
    elif name == "all2all":
        vcfg = weighted_cfg(VARIANT_WEIGHTS["all2all"])
        build = lambda: build_variant(COHORT, oscar_cfg, dims, vcfg, pw_specs)  # noqa: E731
        epoch, ref = epochs["all2all"][fold_id - 1], refs["all2all"][fold_id - 1]
    else:
        vcfg = weighted_cfg(VARIANT_WEIGHTS["chain_norm"])
        build = lambda: build_variant(COHORT, oscar_cfg, dims, vcfg, pw_specs)  # noqa: E731
        epoch, ref = None, None

    if path.exists():
        model = build().to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        return model, {"chosen_epoch": ck["chosen_epoch"], "ref_f1": ck["ref_f1"]}

    if name == "chain_norm":
        print(f"[pathway-NoSA chain_norm fold {fold_id}] nested select + retrain ...", flush=True)
        row = run_oscar_fold(oscar_cfg, dims, fold, device, MATCHED_MAX_EPOCHS, build=build)
        epoch, ref = int(row["chosen_epoch"]), float(row["test"]["f1_macro"])
    else:
        print(
            f"[pathway-NoSA {name} fold {fold_id}] retrain epoch={epoch} (ref F1={100*ref:.2f}%) ...",
            flush=True,
        )

    model = retrain_fixed(oscar_cfg, build, scaled, fold["y_dev"], int(epoch), device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dims": dims,
            "chosen_epoch": int(epoch),
            "ref_f1": float(ref),
            "variant": name,
            "tokenizer": "pw_bn_pathformer_res_all3",
            "use_self_attention": False,
        },
        path,
    )
    return model, {"chosen_epoch": int(epoch), "ref_f1": float(ref)}


def write_summary_md(out: dict, path: Path) -> None:
    s = out["summary"]

    def cell(model: str, key: str, pct: bool = False) -> str:
        block = s[model].get(key)
        if not block:
            return "—"
        m, sd = block["mean"], block["std"]
        if pct:
            return f"{100 * m:.1f}±{100 * sd:.1f}"
        return f"{m:.2f}±{sd:.2f}"

    lines = [
        "# Homogenization probe — Pathway residual NoSA (BRCA)",
        "",
        "Tokenizer: `pw_bn_pathformer_res_all3` (Pathformer + unmapped residual).",
        "Stack: Cross+Gate, **no self-attention**, Bio order / all2all wiring.",
        "Tokens: `T=256/256/16`, `M=32`.",
        "",
        "## Macro-F1 (test)",
        "",
        "| chain | chain_norm | all2all |",
        "|---|---|---|",
        f"| {cell('chain', 'test_f1', True)} | {cell('chain_norm', 'test_f1', True)} | {cell('all2all', 'test_f1', True)} |",
        "",
        "## Homogenization markers on $F$",
        "",
        "| Metric | chain | chain_norm | all2all |",
        "|---|---:|---:|---:|",
        f"| $F$ mRNA off-diag cos | {cell('chain', 'F_offcos_mRNA')} | {cell('chain_norm', 'F_offcos_mRNA')} | {cell('all2all', 'F_offcos_mRNA')} |",
        f"| $F$ mRNA erank (centered) | {cell('chain', 'F_erank_c_mRNA')} | {cell('chain_norm', 'F_erank_c_mRNA')} | {cell('all2all', 'F_erank_c_mRNA')} |",
        f"| $F$ mRNA erank (uncentered) | {cell('chain', 'F_erank_u_mRNA')} | {cell('chain_norm', 'F_erank_u_mRNA')} | {cell('all2all', 'F_erank_u_mRNA')} |",
        f"| $\\|F-Z\\|/\\|Z\\|$ mRNA | {cell('chain', 'upd_mRNA')} | {cell('chain_norm', 'upd_mRNA')} | {cell('all2all', 'upd_mRNA')} |",
        f"| CKA flat mRNA–CNV on $F$ | {cell('chain', 'F_cka_flat_mRNA_CNV')} | {cell('chain_norm', 'F_cka_flat_mRNA_CNV')} | {cell('all2all', 'F_cka_flat_mRNA_CNV')} |",
        f"| CKA flat CNV–Prot on $F$ | {cell('chain', 'F_cka_flat_CNV_Proteomics')} | {cell('chain_norm', 'F_cka_flat_CNV_Proteomics')} | {cell('all2all', 'F_cka_flat_CNV_Proteomics')} |",
        f"| Probe flat $F$ mRNA | {cell('chain', 'F_probe_flat_mRNA', True)} | {cell('chain_norm', 'F_probe_flat_mRNA', True)} | {cell('all2all', 'F_probe_flat_mRNA', True)} |",
        f"| Probe flat $F$ Proteomics | {cell('chain', 'F_probe_flat_Proteomics', True)} | {cell('chain_norm', 'F_probe_flat_Proteomics', True)} | {cell('all2all', 'F_probe_flat_Proteomics', True)} |",
        "",
        "Raw: `experiments/round2/homogenization_probe_pathway_nosa/results.json`",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[pathway-NoSA homogen] device={device}", flush=True)

    epochs = {
        "chain": _epochs_from(SUITE_JSON, "no_self_attn"),
        "all2all": _epochs_from(CLAIM_JSON, "nosa_all2all"),
    }
    refs = {
        "chain": _ref_f1_from(SUITE_JSON, "no_self_attn"),
        "all2all": _ref_f1_from(CLAIM_JSON, "nosa_all2all"),
    }
    print(f"[pathway-NoSA homogen] chain epochs={epochs['chain']}", flush=True)
    print(f"[pathway-NoSA homogen] all2all epochs={epochs['all2all']}", flush=True)

    spec = COHORTS[COHORT]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    seed = int(oscar_cfg["train"]["seed"])
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in OMICS}

    pf_db = load_pathway_sets("pathformer")
    pw_specs = {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
        "Proteomics": build_pathway_spec(
            list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
        ),
    }
    print(
        f"[pathway-NoSA homogen] pathways "
        f"mRNA={pw_specs['mRNA']['num_pathways']} "
        f"CNV={pw_specs['CNV']['num_pathways']} "
        f"Prot={pw_specs['Proteomics']['num_pathways']} "
        f"unmapped={UNMAPPED_DIMS}",
        flush=True,
    )

    fold_metrics = {m: {} for m in MODELS}
    patient_metrics = {m: {} for m in MODELS}
    model_info = {m: [] for m in MODELS}

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {n: fold["dev"][n].shape[1] for n in OMICS}
        scaled = scale_fold(fold)
        xs_tr = {n: scaled[n]["train"] for n in OMICS}
        xs_te = {n: scaled[n]["test"] for n in OMICS}
        for m in MODELS:
            model, info = get_model(
                m, fold_id, oscar_cfg, dims, fold, scaled, device, pw_specs, epochs, refs
            )
            loader = make_loader(*(xs_te[n] for n in OMICS), fold["y_test"], 64, False, seed)
            info["test_f1"] = evaluate(model, loader, device)["f1_macro"]
            pp_te, fe_te, err = extract(model, xs_te, fold["y_test"], device, check=False)
            _pp_tr, fe_tr, _ = extract(model, xs_tr, fold["y_dev"], device)
            info["stage2_recon_max_abs_err"] = err
            model_info[m].append(info)
            print(
                f"[fold {fold_id} {m}] epoch {info['chosen_epoch']} "
                f"test F1 {info['test_f1']:.4f} (ref {info['ref_f1']:.4f})",
                flush=True,
            )

            for k, v in pp_te.items():
                fold_metrics[m].setdefault(k, []).append(float(v.mean()))
                patient_metrics[m].setdefault(k, []).append(v)
            for k in ("Z", "F"):
                for a, b in (("mRNA", "CNV"), ("mRNA", "Proteomics"), ("CNV", "Proteomics")):
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_cka_{p}_{a}_{b}", []).append(
                            linear_cka(fe_te[f"{k}_{a}_{p}"], fe_te[f"{k}_{b}_{p}"])
                        )
                for n in OMICS:
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_probe_{p}_{n}", []).append(
                            probe(
                                fe_tr[f"{k}_{n}_{p}"],
                                fold["y_dev"],
                                fe_te[f"{k}_{n}_{p}"],
                                fold["y_test"],
                                p == "flat",
                                seed,
                            )
                        )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {m: {k: ms(v) for k, v in fold_metrics[m].items()} for m in MODELS}
    for m in MODELS:
        summary[m]["test_f1"] = ms([i["test_f1"] for i in model_info[m]])

    tests = {}
    for a, b in (("all2all", "chain_norm"), ("all2all", "chain"), ("chain_norm", "chain")):
        tests[f"{a}_vs_{b}"] = {}
        for k in patient_metrics[a]:
            if k not in patient_metrics[b]:
                continue
            xa = np.concatenate(patient_metrics[a][k])
            xb = np.concatenate(patient_metrics[b][k])
            d = xa - xb
            p = float(wilcoxon(xa, xb).pvalue) if np.any(d != 0) else 1.0
            tests[f"{a}_vs_{b}"][k] = {
                "median_diff": float(np.median(d)),
                "mean_diff": float(d.mean()),
                "p": p,
            }
        for k in fold_metrics[a]:
            if "probe" in k or "cka" in k:
                d = np.array(fold_metrics[a][k]) - np.array(fold_metrics[b][k])
                tests[f"{a}_vs_{b}"][k] = {
                    "mean_diff": float(d.mean()),
                    "fold_diffs": d.tolist(),
                    "n_folds_positive": int((d > 0).sum()),
                }

    out = {
        "protocol": {
            "cohort": COHORT,
            "tokenizer": "pw_bn_pathformer_res_all3",
            "stack": "Pathway NoSA cross+gate",
            "use_self_attention": False,
            "num_tokens": "256/256/16",
            "unmapped_dims": UNMAPPED_DIMS,
            "chain_epochs_source": "pathway_ablation_suite/results.json :: no_self_attn",
            "all2all_epochs_source": "pathway_ablation_suite/nosa_claim/results.json :: nosa_all2all",
            "device": str(device),
        },
        "models": model_info,
        "summary": summary,
        "paired_tests": tests,
    }
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(out, indent=2))
    write_summary_md(out, OUT_DIR / "summary.md")
    print((OUT_DIR / "summary.md").read_text(), flush=True)
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
