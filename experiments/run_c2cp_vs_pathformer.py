"""Pathway-source check: self-built MSigDB C2 CP v7.4 (c2cp) vs released Pathformer pathways.

Same architecture / hyperparameters / nested 5-fold protocol as Exp 10b
`pw_bn_pathformer_res_all3`; only the pathway database changes.
  - pw_bn_pathformer_res_all3 : control, re-run here (deterministic seeds)
  - pw_bn_c2cp_res_all3       : pathways from resources/msigdb/c2.cp.v7.4.symbols.gmt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes  # noqa: E402
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize  # noqa: E402
from run_exp10b_compact_and_all3_pathway import VARIANTS as EXP10B_VARIANTS, build_exp10b_variant  # noqa: E402
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold  # noqa: E402

OUT_DIR = ROOT / "experiments/defense_followup/c2cp_vs_pathformer"

BASE = EXP10B_VARIANTS["pw_bn_pathformer_res_all3"]
VARIANTS = {
    "pw_bn_pathformer_res_all3": dict(BASE, source="pathformer"),
    "pw_bn_c2cp_res_all3": dict(BASE, source="c2cp"),
}
SOURCES = ("pathformer", "c2cp")


def main() -> None:
    configure_runtime()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "results.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[c2cp-check] device={device}", flush=True)

    pathway_dbs = {src: load_pathway_sets(src) for src in SOURCES}
    for src, db in pathway_dbs.items():
        print(f"[c2cp-check] source={src} n_pathways={len(db)}", flush=True)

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
        for src in SOURCES:
            cohort_specs[src] = {
                "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pathway_dbs[src]),
                "CNV": build_pathway_spec(list(ref_cols["CNV"]), pathway_dbs[src]),
                "Proteomics": build_pathway_spec(
                    list(ref_cols["Proteomics"]),
                    pathway_dbs[src],
                    feature_mapper=rppa_feature_to_genes,
                ),
            }
            for o in ("mRNA", "CNV", "Proteomics"):
                cov = cohort_specs[src][o]["coverage"]
                print(
                    f"[c2cp-check {cohort} {src} {o}] mapped={cov['n_mapped']}/{cov['n_features']} "
                    f"({cov['coverage_pct']:.1f}%) edges={cov['n_edges']} "
                    f"active_pw={cov['n_active_pathways']}/{cov['num_pathways']}",
                    flush=True,
                )

        for vname, vcfg in VARIANTS.items():
            all_specs = cohort_specs[vcfg["source"]]
            probe = build_exp10b_variant(oscar_cfg, dims, vcfg, all_specs)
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
                    build=lambda vc=vcfg, sp=all_specs: build_exp10b_variant(oscar_cfg, dims, vc, sp),
                )
                row["fold"] = fid
                rows.append(row)
                print(f"[c2cp-check {cohort} {vname} fold {fid}] F1={row['test']['f1_macro']*100:.2f}", flush=True)

            s = summarize(rows)
            results[cohort][vname] = {
                "source": vcfg["source"],
                "n_pathways": len(pathway_dbs[vcfg["source"]]),
                "params_total": params,
                "coverage": {o: all_specs[o]["coverage"] for o in vcfg["pathway_omics"]},
                "summary": s,
                "folds": rows,
            }
            out_path.write_text(json.dumps(results, indent=2))
            print(
                f"[c2cp-check {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    print("\n=== c2cp vs Pathformer (3-cohort) ===", flush=True)
    for vname in VARIANTS:
        f1s = [results[c][vname]["summary"]["f1_macro_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        accs = [results[c][vname]["summary"]["accuracy_mean"] * 100.0 for c in ("BRCA", "LUNG", "COADREAD")]
        print(
            f"{vname:28s} | BRCA={f1s[0]:.2f}% | LUNG={f1s[1]:.2f}% | COADREAD={f1s[2]:.2f}% | "
            f"AvgF1={sum(f1s)/3:.2f}% | AvgAcc={sum(accs)/3:.2f}%",
            flush=True,
        )
    print(f"[c2cp-check] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
