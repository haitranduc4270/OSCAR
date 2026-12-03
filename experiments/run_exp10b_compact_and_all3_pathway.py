"""Exp 10b: Compact asymmetric RPPA (d_mid=64, T_P=16) and All-3-Omics Pathway
Grouping (mRNA + CNV + RPPA with curated antibody->HGNC mapping preserving
each phospho-protein as an independent edge weight).

Runs under the exact matched nested 5-fold protocol across BRCA, LUNG, COADREAD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.pathway_tokenizer import (
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp10_pathway_tokenizer"

VARIANTS = {
    # Part 1: Compact asymmetric RPPA (d_mid_rppa=64, T_P=16, ~47K params for RPPA)
    "pw_bn_hallmark_rppa64x16": {
        "encoder_type": "pathway_bottleneck",
        "source": "hallmark",
        "pathway_omics": ("mRNA", "CNV"),
        "num_tokens": 256,
        "rppa_tokens": 16,
        "rppa_d_mid": 64,
        "unmapped_dim_per_omic": {"mRNA": 0, "CNV": 0},
    },
    "pw_bn_pathformer_res_rppa64x16": {
        "encoder_type": "pathway_bottleneck",
        "source": "pathformer",
        "pathway_omics": ("mRNA", "CNV"),
        "num_tokens": 256,
        "rppa_tokens": 16,
        "rppa_d_mid": 64,
        "unmapped_dim_per_omic": {"mRNA": 64, "CNV": 64},
    },
    "pw_tok_hallmark_rppa64x16": {
        "encoder_type": "pathway_tokens",
        "source": "hallmark",
        "pathway_omics": ("mRNA", "CNV"),
        "num_tokens": 50,
        "rppa_tokens": 16,
        "rppa_d_mid": 64,
        "proj_per_pathway": 8,
    },
    "pw_tok_kegg_rppa64x16": {
        "encoder_type": "pathway_tokens",
        "source": "kegg",
        "pathway_omics": ("mRNA", "CNV"),
        "num_tokens": 146,
        "rppa_tokens": 16,
        "rppa_d_mid": 64,
        "proj_per_pathway": 8,
    },
    # Part 2: All-3-omics pathway grouping (mRNA + CNV + Proteomics all mapped to pathways)
    "pw_tok_hallmark_all3": {
        "encoder_type": "pathway_tokens",
        "source": "hallmark",
        "pathway_omics": ("mRNA", "CNV", "Proteomics"),
        "num_tokens": 50,
        "proj_per_pathway": 8,
    },
    "pw_tok_kegg_all3": {
        "encoder_type": "pathway_tokens",
        "source": "kegg",
        "pathway_omics": ("mRNA", "CNV", "Proteomics"),
        "num_tokens": 146,
        "proj_per_pathway": 8,
    },
    "pw_bn_pathformer_res_all3": {
        "encoder_type": "pathway_bottleneck",
        "source": "pathformer",
        "pathway_omics": ("mRNA", "CNV", "Proteomics"),
        "num_tokens": 256,
        "rppa_tokens": 16,
        "unmapped_dim_per_omic": {"mRNA": 64, "CNV": 64, "Proteomics": 16},
    },
}


def build_exp10b_variant(
    oscar_cfg: dict,
    dims: dict[str, int],
    vcfg: dict,
    all_specs: dict[str, dict],
) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    pw_specs = {o: all_specs[o] for o in vcfg["pathway_omics"]}
    num_tokens_per_omic = None
    d_mid_per_omic = None
    if "rppa_tokens" in vcfg:
        num_tokens_per_omic = {"Proteomics": int(vcfg["rppa_tokens"])}
    if "rppa_d_mid" in vcfg:
        d_mid_per_omic = {"Proteomics": int(vcfg["rppa_d_mid"])}

    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=int(vcfg["num_tokens"]),
        token_dim=32,
        d_mid=256,
        d_mid_per_omic=d_mid_per_omic,
        n_heads=4,
        n_layers=int(model_cfg["n_layers"]),
        fusion_hidden=int(model_cfg["fusion_hidden"]),
        dropout=float(model_cfg["dropout"]),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        num_tokens_per_omic=num_tokens_per_omic,
        encoder_type=str(vcfg["encoder_type"]),
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=vcfg.get("unmapped_dim_per_omic"),
        pathway_proj_per_pathway=int(vcfg.get("proj_per_pathway", 8)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp10b_results.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp10b] Running on device={device}", flush=True)

    pathway_dbs = {src: load_pathway_sets(src) for src in ("hallmark", "kegg", "pathformer")}
    results: dict[str, dict] = {}

    for cohort in ("BRCA", "LUNG", "COADREAD"):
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
        results[cohort] = {}

        cohort_specs = {}
        for src in ("hallmark", "kegg", "pathformer"):
            cohort_specs[src] = {
                "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pathway_dbs[src]),
                "CNV": build_pathway_spec(list(ref_cols["CNV"]), pathway_dbs[src]),
                "Proteomics": build_pathway_spec(
                    list(ref_cols["Proteomics"]),
                    pathway_dbs[src],
                    feature_mapper=rppa_feature_to_genes,
                ),
            }
            pcov = cohort_specs[src]["Proteomics"]["coverage"]
            print(
                f"[Exp10b {cohort} RPPA-{src}] mapped={pcov['n_mapped']}/{pcov['n_features']} "
                f"({pcov['coverage_pct']:.1f}%) edges={pcov['n_edges']} "
                f"active_pw={pcov['n_active_pathways']}/{pcov['num_pathways']}",
                flush=True,
            )

        for vname, vcfg in VARIANTS.items():
            all_specs = cohort_specs[vcfg["source"]]
            probe = build_exp10b_variant(oscar_cfg, dims, vcfg, all_specs)
            params = sum(p.numel() for p in probe.parameters())
            rppa_params = sum(p.numel() for p in probe.encoders["Proteomics"].parameters())
            del probe

            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg, sp=all_specs: build_exp10b_variant(oscar_cfg, dims, vc, sp),
                )
                row["fold"] = fid
                rows.append(row)

            s = summarize(rows)
            coverage = {o: all_specs[o]["coverage"] for o in vcfg["pathway_omics"]}
            results[cohort][vname] = {
                "params_total": params,
                "params_rppa_encoder": rppa_params,
                "coverage": coverage,
                "summary": s,
                "folds": rows,
            }
            out_path.write_text(json.dumps(results, indent=2))
            print(
                f"[Exp10b {cohort} {vname}] params={params:,} (rppa={rppa_params:,}) "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    print("\n=== Exp 10b Summary (3-Cohort Avg Macro-F1) ===", flush=True)
    for vname in VARIANTS:
        f1s = [results[c][vname]["summary"]["f1_macro_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        accs = [results[c][vname]["summary"]["accuracy_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        p_brca = results["BRCA"][vname]["params_total"]
        pr_brca = results["BRCA"][vname]["params_rppa_encoder"]
        print(
            f"{vname:30s} | BRCA_params={p_brca:10,d} (rppa={pr_brca:10,d}) | "
            f"BRCA={f1s[0]:.2f}% | LUNG={f1s[1]:.2f}% | COADREAD={f1s[2]:.2f}% | "
            f"AvgF1={sum(f1s)/3:.2f}% | AvgAcc={sum(accs)/3:.2f}%",
            flush=True,
        )
    print(f"[Exp10b] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
