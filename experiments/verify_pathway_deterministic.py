"""Verify: re-run Exp10 pw_bn_hallmark on BRCA 5-fold under deterministic flags.

Must be launched with:
  OSCAR_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python experiments/verify_pathway_deterministic.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.run_exp10_pathway_tokenizer import VARIANTS, build_exp10_variant
from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Verify] device={device}", flush=True)

    cohort = "BRCA"
    vname = "pw_bn_hallmark"
    vcfg = VARIANTS[vname]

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

    pathway_dbs = {src: load_pathway_sets(src) for src in ("hallmark",)}
    cohort_specs = {
        src: {omic: build_pathway_spec(list(ref_cols[omic]), pathway_dbs[src]) for omic in ("mRNA", "CNV")}
        for src in ("hallmark",)
    }
    pw_specs = cohort_specs[vcfg["source"]]

    probe = build_exp10_variant(oscar_cfg, dims, vcfg, pw_specs)
    params = sum(p.numel() for p in probe.parameters())
    del probe

    rows = []
    for fid, fold in enumerate(folds, start=1):
        row = run_oscar_fold(
            oscar_cfg, dims, fold, device, MATCHED_MAX_EPOCHS,
            build=lambda vc=vcfg, ps=pw_specs: build_exp10_variant(oscar_cfg, dims, vc, ps),
        )
        row["fold"] = fid
        rows.append(row)
        print(f"[Verify {cohort} {vname}] fold {fid}: epoch {row['chosen_epoch']} "
              f"test F1 {row['test']['f1_macro']:.4f} acc {row['test']['accuracy']:.4f}", flush=True)

    s = summarize(rows)
    out = {
        "cohort": cohort,
        "variant": vname,
        "params_total": params,
        "deterministic": True,
        "summary": s,
        "folds": rows,
    }
    out_dir = ROOT / "experiments/defense_followup/exp10_pathway_tokenizer"
    (out_dir / "verify_pw_bn_hallmark_deterministic.json").write_text(json.dumps(out, indent=2))
    print(f"[Verify] F1={s['f1_macro_mean']*100:.2f}+/-{s['f1_macro_std']*100:.2f}% "
          f"Acc={s['accuracy_mean']*100:.2f}+/-{s['accuracy_std']*100:.2f}%", flush=True)
    print(f"[Verify] Saved to {out_dir / 'verify_pw_bn_hallmark_deterministic.json'}", flush=True)


if __name__ == "__main__":
    main()
