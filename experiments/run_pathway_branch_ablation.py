"""Branch ablation on Pathway residual + Cross+Gate NoSA (pw_bn_pathformer_res_all3).

Cuts one branch of the bottleneck concat [pathway, unmapped-residual]:
  no_residual  — pathway-only (unmapped_dim=0), same Cross+Gate NoSA stack
  no_pathway   — residual-only (use_pathway=False), same Cross+Gate NoSA stack

Reference: suite NoSA Bio (full pathway + residual) Avg F1 92.30 / Acc 93.28.

Protocol: matched nested 5-fold, seed=42.

Usage:
  .venv/bin/python experiments/run_pathway_branch_ablation.py
  .venv/bin/python experiments/run_pathway_branch_ablation.py --variants no_residual
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/branch_ablation"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

SUITE_NOSA_REF = {
    "BRCA": {"f1": 89.58, "acc": 91.78},
    "LUNG": {"f1": 96.16, "acc": 96.19},
    "COADREAD": {"f1": 91.16, "acc": 91.88},
    "avg_f1": 92.30,
    "avg_acc": 93.28,
}

_NOSA = dict(
    use_cross_attention=True,
    use_gated_fusion=True,
    use_self_attention=False,
    use_self_gate=False,
    use_pos_embed=False,
    use_original_for_proteomics=True,
    cross_order=("CNV", "mRNA", "Proteomics"),
)

VARIANTS: dict[str, dict] = {
    "no_residual": {
        "label": "NoSA Cross+Gate, pathway-only (cut residual)",
        "use_pathway": True,
        "unmapped": {"mRNA": 0, "CNV": 0, "Proteomics": 0},
        **_NOSA,
    },
    "no_pathway": {
        "label": "NoSA Cross+Gate, residual-only (cut pathway)",
        "use_pathway": False,
        "unmapped": dict(UNMAPPED),
        **_NOSA,
    },
}


def build_variant(
    oscar_cfg: dict,
    dims: dict[str, int],
    pw_specs: dict[str, dict],
    vcfg: dict,
) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=bool(vcfg["use_cross_attention"]),
        use_gated_fusion=bool(vcfg["use_gated_fusion"]),
        use_original_for_proteomics=bool(vcfg["use_original_for_proteomics"]),
        use_self_attention=bool(vcfg["use_self_attention"]),
        use_self_gate=bool(vcfg["use_self_gate"]),
        use_pos_embed=bool(vcfg["use_pos_embed"]),
        cross_order=tuple(vcfg["cross_order"]),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=dict(vcfg["unmapped"]),
        pathway_use_pathway=bool(vcfg["use_pathway"]),
    )


def _avg(results: dict, vkey: str, metric: str) -> float | None:
    vals = []
    for cohort in COHORT_KEYS:
        block = results.get(cohort, {}).get(vkey)
        if not block:
            return None
        vals.append(100.0 * block["summary"][f"{metric}_mean"])
    return float(sum(vals) / len(vals))


def _cell(results: dict, vkey: str, cohort: str, metric: str) -> str:
    block = results.get(cohort, {}).get(vkey)
    if not block:
        return "—"
    s = block["summary"]
    return f"{100.0 * s[f'{metric}_mean']:.2f}±{100.0 * s[f'{metric}_std']:.2f}"


def format_markdown(results: dict) -> str:
    lines = [
        "# Pathway branch ablation (Cross+Gate NoSA)",
        "",
        "Base: `pw_bn_pathformer_res_all3` stack with Cross+Gate, no self-attention, Bio order.",
        "Ablate one bottleneck branch of concat `[pathway, unmapped-residual]`.",
        "",
        f"Suite full (pathway+residual) NoSA Bio reference: "
        f"**{SUITE_NOSA_REF['avg_f1']:.2f}%** F1 / **{SUITE_NOSA_REF['avg_acc']:.2f}%** Acc.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs full |",
        "|---|---|---|---|---:|---:|",
        f"| Full pathway+residual (suite ref) | "
        f"{SUITE_NOSA_REF['BRCA']['f1']:.2f} | {SUITE_NOSA_REF['LUNG']['f1']:.2f} | "
        f"{SUITE_NOSA_REF['COADREAD']['f1']:.2f} | {SUITE_NOSA_REF['avg_f1']:.2f} | 0.00 |",
    ]
    ref = SUITE_NOSA_REF["avg_f1"]
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "f1_macro")
        d = "—" if avg is None else f"{avg - ref:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{avg_s} | {d} |"
        )

    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs full |",
        "|---|---|---|---|---:|---:|",
        f"| Full pathway+residual (suite ref) | "
        f"{SUITE_NOSA_REF['BRCA']['acc']:.2f} | {SUITE_NOSA_REF['LUNG']['acc']:.2f} | "
        f"{SUITE_NOSA_REF['COADREAD']['acc']:.2f} | {SUITE_NOSA_REF['avg_acc']:.2f} | 0.00 |",
    ]
    ref_a = SUITE_NOSA_REF["avg_acc"]
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "accuracy")
        d = "—" if avg is None else f"{avg - ref_a:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'accuracy')} | "
            f"{_cell(results, vkey, 'LUNG', 'accuracy')} | {_cell(results, vkey, 'COADREAD', 'accuracy')} | "
            f"{avg_s} | {d} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--cohorts", nargs="*", default=None)
    args = parser.parse_args()

    selected = list(args.variants) if args.variants else list(VARIANTS)
    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS
    unknown = [v for v in selected if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}. Choose from: {list(VARIANTS)}")

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[BranchAbl] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    pf_db = load_pathway_sets("pathformer")
    t0 = time.time()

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
                list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
            ),
        }
        results.setdefault(cohort, {})

        for vname in selected:
            if vname in results[cohort]:
                s = results[cohort][vname]["summary"]
                print(
                    f"[SKIP {cohort} {vname}] "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                    flush=True,
                )
                continue

            vcfg = VARIANTS[vname]
            probe = build_variant(oscar_cfg, dims, pw_specs, vcfg)
            params = int(sum(p.numel() for p in probe.parameters()))
            enc = probe.encoders["mRNA"]
            print(
                f"[PROBE {cohort} {vname}] params={params:,} "
                f"use_pathway={enc.use_pathway} use_unmapped={enc.use_unmapped} "
                f"bn_in={enc.expand[0].normalized_shape[0]}",
                flush=True,
            )
            del probe

            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg: build_variant(oscar_cfg, dims, pw_specs, vc),
                )
                row["fold"] = fid
                rows.append(row)
                print(
                    f"[BranchAbl {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']}",
                    flush=True,
                )

            s = summarize(rows)
            results[cohort][vname] = {
                "label": vcfg["label"],
                "use_pathway": bool(vcfg["use_pathway"]),
                "unmapped": dict(vcfg["unmapped"]),
                "params_total": params,
                "summary": s,
                "folds": rows,
            }
            out_path.write_text(json.dumps(results, indent=2))
            summary_path.write_text(format_markdown(results))
            print(
                f"[DONE {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    summary_path.write_text(format_markdown(results))
    elapsed = time.time() - t0
    print(f"\n[BranchAbl] ALL DONE in {elapsed:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
