"""Permuted-label sanity check for the current proposed method (pathway gated cross-attention).

Same permutation scheme as job `perm` in run_round2_train.py (train and test labels permuted
independently per fold, rng seed 42), but the model is the `proposed` variant of
code_submission/experiments/run_suite.py.

Usage:
  .venv/bin/python experiments/round2/run_perm_pathway.py --cohort BRCA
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

SUB = Path(__file__).resolve().parents[2] / "code_submission"
sys.path.insert(0, str(SUB))

from experiments.run_suite import SECTIONS, build_variant  # noqa: E402
from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes  # noqa: E402
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize  # noqa: E402
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="BRCA")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = args.cohort.strip().upper()
    vcfg = SECTIONS["proposed"]["proposed"]

    spec = COHORTS[cohort]
    oscar_cfg = yaml.safe_load(open(SUB / spec["oscar"]))
    oscar_cfg["train"]["seed"] = args.seed
    folds_dir = SUB.parent / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    pf_db = load_pathway_sets("pathformer")
    pw_specs = {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
        "Proteomics": build_pathway_spec(
            list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
        ),
    }

    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.time()
    for fid, fold in enumerate(folds, start=1):
        f = {**fold, "y_dev": rng.permutation(fold["y_dev"]), "y_test": rng.permutation(fold["y_test"])}
        row = run_oscar_fold(
            oscar_cfg, dims, f, device, MATCHED_MAX_EPOCHS,
            build=lambda: build_variant(cohort, oscar_cfg, dims, vcfg, pw_specs),
        )
        row["fold"] = fid
        rows.append(row)
        print(
            f"[perm {cohort} fold {fid}] epoch={row['chosen_epoch']} "
            f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}%",
            flush=True,
        )

    summary = summarize(rows)
    out = {
        "model": "proposed (pathway gated cross-attention)",
        "cohort": cohort,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": summary,
        "folds": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"perm_pathway_{cohort.lower()}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(
        f"[PERMUTED-LABEL {cohort} pathway] F1={summary['f1_macro_mean']*100:.2f}±{summary['f1_macro_std']*100:.2f}% "
        f"Acc={summary['accuracy_mean']*100:.2f}±{summary['accuracy_std']*100:.2f}% "
        f"chosen_epoch={[r['chosen_epoch'] for r in rows]} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
