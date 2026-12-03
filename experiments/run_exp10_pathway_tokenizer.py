"""Exp 10: Pathway-guided projection (PathwayBottleneckToTokens) and direct
pathway tokenization (PathwayTokenEncoder) replacing OmicToTokens for mRNA/CNV.

Evaluated across MSigDB Hallmark (50), PathCNN KEGG (146), and Pathformer (1,497)
under the exact matched nested 5-fold protocol on BRCA, LUNG, and COADREAD.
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

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp10_pathway_tokenizer"

VARIANTS = {
    "pw_bn_hallmark": {
        "encoder_type": "pathway_bottleneck",
        "source": "hallmark",
        "unmapped_dim": 0,
        "num_tokens": 256,
        "rppa_tokens": 256,
    },
    "pw_bn_kegg": {
        "encoder_type": "pathway_bottleneck",
        "source": "kegg",
        "unmapped_dim": 0,
        "num_tokens": 256,
        "rppa_tokens": 256,
    },
    "pw_bn_pathformer": {
        "encoder_type": "pathway_bottleneck",
        "source": "pathformer",
        "unmapped_dim": 0,
        "num_tokens": 256,
        "rppa_tokens": 256,
    },
    "pw_bn_pathformer_res": {
        "encoder_type": "pathway_bottleneck",
        "source": "pathformer",
        "unmapped_dim": 64,
        "num_tokens": 256,
        "rppa_tokens": 256,
    },
    "pw_tok_hallmark": {
        "encoder_type": "pathway_tokens",
        "source": "hallmark",
        "unmapped_dim": 0,
        "num_tokens": 50,
        "rppa_tokens": 50,
        "proj_per_pathway": 8,
    },
    "pw_tok_kegg": {
        "encoder_type": "pathway_tokens",
        "source": "kegg",
        "unmapped_dim": 0,
        "num_tokens": 146,
        "rppa_tokens": 146,
        "proj_per_pathway": 8,
    },
}


def build_exp10_variant(
    oscar_cfg: dict,
    dims: dict[str, int],
    vcfg: dict,
    pathway_specs: dict[str, dict],
) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    num_tokens_per_omic = {"Proteomics": int(vcfg["rppa_tokens"])}
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=int(vcfg["num_tokens"]),
        token_dim=32,
        d_mid=256,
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
        pathway_specs=pathway_specs,
        pathway_unmapped_dim=int(vcfg.get("unmapped_dim", 0)),
        pathway_proj_per_pathway=int(vcfg.get("proj_per_pathway", 8)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp10_results.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp10] Running on device={device}", flush=True)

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

        cohort_specs = {
            src: {
                omic: build_pathway_spec(list(ref_cols[omic]), pathway_dbs[src])
                for omic in ("mRNA", "CNV")
            }
            for src in ("hallmark", "kegg", "pathformer")
        }

        for vname, vcfg in VARIANTS.items():
            pw_specs = cohort_specs[vcfg["source"]]
            probe = build_exp10_variant(oscar_cfg, dims, vcfg, pw_specs)
            params = sum(p.numel() for p in probe.parameters())
            del probe

            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg, ps=pw_specs: build_exp10_variant(oscar_cfg, dims, vc, ps),
                )
                row["fold"] = fid
                rows.append(row)

            s = summarize(rows)
            coverage = {omic: pw_specs[omic]["coverage"] for omic in ("mRNA", "CNV")}
            results[cohort][vname] = {
                "params_total": params,
                "coverage": coverage,
                "summary": s,
                "folds": rows,
            }
            out_path.write_text(json.dumps(results, indent=2))
            print(
                f"[Exp10 {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    print("\n=== Exp 10 Summary (3-Cohort Avg Macro-F1) ===", flush=True)
    for vname in VARIANTS:
        f1s = [results[c][vname]["summary"]["f1_macro_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        accs = [results[c][vname]["summary"]["accuracy_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        p_brca = results["BRCA"][vname]["params_total"]
        print(
            f"{vname:22s} | BRCA_params={p_brca:10,d} | "
            f"BRCA={f1s[0]:.2f}% | LUNG={f1s[1]:.2f}% | COADREAD={f1s[2]:.2f}% | "
            f"AvgF1={sum(f1s)/3:.2f}% | AvgAcc={sum(accs)/3:.2f}%",
            flush=True,
        )
    print(f"[Exp10] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
