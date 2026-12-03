"""Fair 6-Permutation Cross-Attention Order Comparison on 3 Symmetric Pathway Designs
(T_CNV = T_mRNA = T_RPPA = T) across BRCA, LUNG, and COADREAD (matched 5-fold CV).

Three symmetric Pathway-Bottleneck designs (all 3 omics use Pathformer 1,497 + residual):
  1. sym_factorized_256 : D -> P+U -> d_mid=256 -> 256x32 (~8.9M params, 2x smaller than OmicToTokens)
  2. sym_direct_128     : D -> P+U -> 128x32 (~20.5M params)
  3. sym_direct_256     : D -> P+U -> 256x32 (~39.3M params)

Each design is evaluated on all 6 cross-attention orderings so every omic has
identical token count T (eliminating T_RPPA=16 vs T_mRNA=256 asymmetry).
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

OUT_DIR = ROOT / "experiments/pathway_ablation_suite"
UNMAPPED_DIMS = {"mRNA": 64, "CNV": 64, "Proteomics": 16}

DESIGNS = {
    "sym_factorized_256": {"num_tokens": 256, "token_dim": 32, "pathway_mid_dim": 256},
    "sym_direct_128": {"num_tokens": 128, "token_dim": 32, "pathway_mid_dim": None},
    "sym_direct_256": {"num_tokens": 256, "token_dim": 32, "pathway_mid_dim": None},
}

ORDERS: dict[str, tuple[str, str, str]] = {
    "bio": ("CNV", "mRNA", "Proteomics"),
    "reverse": ("Proteomics", "mRNA", "CNV"),
    "mixed": ("mRNA", "CNV", "Proteomics"),
    "cnv_prot_mrna": ("CNV", "Proteomics", "mRNA"),
    "mrna_prot_cnv": ("mRNA", "Proteomics", "CNV"),
    "prot_cnv_mrna": ("Proteomics", "CNV", "mRNA"),
}


def build_model(
    oscar_cfg: dict,
    dims: dict[str, int],
    pw_specs: dict[str, dict],
    dcfg: dict,
    cross_order: tuple[str, str, str],
) -> TokenOSCARModel:
    mcfg = oscar_cfg["model"]
    tcfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(mcfg["num_classes"]),
        num_tokens=int(dcfg["num_tokens"]),
        token_dim=int(dcfg["token_dim"]),
        d_mid=256,
        n_heads=4,
        n_layers=int(mcfg["n_layers"]),
        fusion_hidden=int(mcfg["fusion_hidden"]),
        dropout=float(mcfg["dropout"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        cross_order=cross_order,
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED_DIMS,
        pathway_mid_dim=dcfg["pathway_mid_dim"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "sym_order_results.json"
    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SymPathwayOrder] device={device}", flush=True)

    pf_db = load_pathway_sets("pathformer")
    cohorts = ("BRCA", "LUNG", "COADREAD")
    cohort_data = {}
    for cohort in cohorts:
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
        pw_specs = {
            "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
            "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
            "Proteomics": build_pathway_spec(
                list(ref_cols["Proteomics"]),
                pf_db,
                feature_mapper=rppa_feature_to_genes,
            ),
        }
        cohort_data[cohort] = (oscar_cfg, dims, folds, pw_specs)

    for dname, dcfg in DESIGNS.items():
        results.setdefault(dname, {})
        for oname, cross_order in ORDERS.items():
            results[dname].setdefault(oname, {})
            for cohort in cohorts:
                if cohort in results[dname][oname]:
                    s = results[dname][oname][cohort]["summary"]
                    print(
                        f"[SKIP {dname}:{oname} {cohort}] "
                        f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                        f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                        flush=True,
                    )
                    continue
                oscar_cfg, dims, folds, pw_specs = cohort_data[cohort]
                probe = build_model(oscar_cfg, dims, pw_specs, dcfg, cross_order)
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
                        build=lambda: build_model(oscar_cfg, dims, pw_specs, dcfg, cross_order),
                    )
                    row["fold"] = fid
                    rows.append(row)
                s = summarize(rows)
                results[dname][oname][cohort] = {
                    "params_total": params,
                    "summary": s,
                    "folds": rows,
                }
                out_path.write_text(json.dumps(results, indent=2))
                print(
                    f"[DONE {dname}:{oname} {cohort}] params={params:,} "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                    flush=True,
                )

    print("\n=== Summary: 3 Symmetric Pathway Designs x 6 Orders ===", flush=True)
    for dname in DESIGNS:
        p = results[dname]["bio"]["BRCA"]["params_total"]
        print(f"\n--- {dname} (BRCA params={p:,}) ---", flush=True)
        for oname in ORDERS:
            f1s = [results[dname][oname][c]["summary"]["f1_macro_mean"] * 100 for c in cohorts]
            accs = [results[dname][oname][c]["summary"]["accuracy_mean"] * 100 for c in cohorts]
            print(
                f"  {oname:14s} | BRCA={f1s[0]:.2f}% LUNG={f1s[1]:.2f}% COADREAD={f1s[2]:.2f}% | "
                f"AvgF1={sum(f1s)/3:.2f}% | AvgAcc={sum(accs)/3:.2f}%",
                flush=True,
            )
    print(f"\n[SymPathwayOrder] ALL DONE! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
