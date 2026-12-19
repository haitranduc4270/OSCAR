"""Train the proposed method only.

Thesis configuration (Table 5.8, and the Proposed row of Tables 5.9–5.15):

  Pathformer 1,497 pathways + residual branch
  tokens 256 / 256 / 16, width 32, 4 heads
  two edges CNV → mRNA → RPPA
  token-wise gate
  matched nested 5-fold, seed 42, budget 120 epochs

The configuration object is ``proposed`` in ``experiments/run_suite.py``.

Usage (from the code_submission directory):
  python experiments/run_proposed.py
  python experiments/run_proposed.py --cohort BRCA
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

from experiments.run_suite import (  # noqa: E402
    SECTIONS,
    build_variant,
    run_variant_folds,
)
from models.pathway_tokenizer import (  # noqa: E402
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from oscar_utils import _read_split_matrix, configure_runtime, summarize  # noqa: E402
from train_token_oscar_matched import COHORTS, _stems, load_fold  # noqa: E402

VARIANT = "proposed"
OUT_DIR = ROOT / "experiments/results/proposed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="all", help="all, or BRCA / LUNG / COADREAD")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--pathway-db",
        default="pathformer",
        choices=["pathformer", "hallmark"],
        help="pathway database; everything else stays the proposed configuration",
    )
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = OUT_DIR if args.pathway_db == "pathformer" else OUT_DIR.with_name(
            f"proposed_{args.pathway_db}"
        )

    vcfg = SECTIONS["proposed"][VARIANT]
    if not vcfg["use_gated_fusion"] or not vcfg["use_cross_attention"]:
        raise RuntimeError("suite variant proposed no longer matches the proposed method")

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    results: dict = json.loads(out_path.read_text()) if out_path.is_file() else {}

    cohorts = ["BRCA", "LUNG", "COADREAD"] if args.cohort == "all" else [args.cohort.strip().upper()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Proposed] device={device} cohorts={cohorts} variant={VARIANT} pathway_db={args.pathway_db}",
        flush=True,
    )

    pf_db = load_pathway_sets(args.pathway_db)
    for cohort in cohorts:
        if VARIANT in results.get(cohort, {}):
            s = results[cohort][VARIANT]["summary"]
            print(
                f"[SKIP {cohort}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                flush=True,
            )
            continue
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
                list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
            ),
        }
        probe = build_variant(cohort, oscar_cfg, dims, vcfg, pw_specs)
        assert probe.num_tokens_map == {"mRNA": 256, "CNV": 256, "Proteomics": 16}
        params = int(sum(p.numel() for p in probe.parameters()))
        del probe
        rows = run_variant_folds(cohort, oscar_cfg, dims, folds, vcfg, pw_specs, device)
        summary = summarize(rows)
        results.setdefault(cohort, {})
        results[cohort][VARIANT] = {
            "pathway_db": args.pathway_db,
            "num_pathways": {name: int(s["num_pathways"]) for name, s in pw_specs.items()},
            "params_total": params,
            "summary": summary,
            "folds": rows,
        }
        out_path.write_text(json.dumps(results, indent=2))
        print(
            f"[DONE {cohort}] params={params:,} "
            f"F1={summary['f1_macro_mean']*100:.2f}±{summary['f1_macro_std']*100:.2f}% "
            f"Acc={summary['accuracy_mean']*100:.2f}±{summary['accuracy_std']*100:.2f}%",
            flush=True,
        )

    print(f"\n[Proposed] saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
