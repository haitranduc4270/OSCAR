"""P0 + P2 follow-ups on Pathway-TokenOSCAR (pw_bn_pathformer_res_all3).

P0 — single-omic pathway baselines (no dense tokenizer):
  mrna_only / cnv_only / rppa_only
  → answers “does fusion add anything?” on the same pathway encoder.

P2 — reverse (+ chained) on the exact Cross+Gate / no_self_attn stack:
  nosa_bio          (reference; should match suite no_self_attn)
  nosa_reverse      Proteomics → mRNA → CNV
  nosa_chained      Bio order, use_original_for_proteomics=False
  nosa_reverse_chained  (optional combo)

Protocol: matched nested 5-fold, seed=42, same as pathway_ablation_suite.
NoSA builds set use_self_gate=False, use_pos_embed=False.

Usage:
  .venv/bin/python experiments/run_pathway_p0_p2.py
  .venv/bin/python experiments/run_pathway_p0_p2.py --variants mrna_only nosa_reverse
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

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/p0_p2"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

# Suite reference (seed 42) for Δ vs Cross+Gate Bio.
SUITE_NOSA_REF = {
    "BRCA": {"f1": 89.58, "acc": 91.78},
    "LUNG": {"f1": 96.16, "acc": 96.19},
    "COADREAD": {"f1": 91.16, "acc": 91.88},
    "avg_f1": 92.30,
    "avg_acc": 93.28,
}

_NOSA = {
    "use_cross_attention": True,
    "use_gated_fusion": True,
    "use_self_attention": False,
    "use_self_gate": False,
    "use_pos_embed": False,
    "use_original_for_proteomics": True,
    "cross_order": ("CNV", "mRNA", "Proteomics"),
    "omics": ("mRNA", "CNV", "Proteomics"),
}

VARIANTS: dict[str, dict] = {
    # ----- P0: single-omic pathway (no attention / no fusion) -----
    "mrna_only": {
        "group": "P0",
        "label": "Pathway mRNA-only (no attn)",
        "omics": ("mRNA",),
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": False,
        "use_self_gate": False,
        "use_pos_embed": False,
        "use_original_for_proteomics": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "cnv_only": {
        "group": "P0",
        "label": "Pathway CNV-only (no attn)",
        "omics": ("CNV",),
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": False,
        "use_self_gate": False,
        "use_pos_embed": False,
        "use_original_for_proteomics": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    "rppa_only": {
        "group": "P0",
        "label": "Pathway RPPA-only (no attn)",
        "omics": ("Proteomics",),
        "use_cross_attention": False,
        "use_gated_fusion": False,
        "use_self_attention": False,
        "use_self_gate": False,
        "use_pos_embed": False,
        "use_original_for_proteomics": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
    },
    # ----- P2: Cross+Gate / NoSA order + chaining -----
    "nosa_bio": {
        "group": "P2",
        "label": "NoSA Bio (CNV → mRNA → Proteomics)",
        **_NOSA,
    },
    "nosa_reverse": {
        "group": "P2",
        "label": "NoSA Reverse (Proteomics → mRNA → CNV)",
        **{**_NOSA, "cross_order": ("Proteomics", "mRNA", "CNV")},
    },
    "nosa_chained": {
        "group": "P2",
        "label": "NoSA Bio + chained_FT (F_T → Prot)",
        **{**_NOSA, "use_original_for_proteomics": False},
    },
    "nosa_reverse_chained": {
        "group": "P2",
        "label": "NoSA Reverse + chained_FT",
        **{
            **_NOSA,
            "cross_order": ("Proteomics", "mRNA", "CNV"),
            "use_original_for_proteomics": False,
        },
    },
}


def build_variant(
    oscar_cfg: dict,
    dims: dict[str, int],
    pw_specs: dict[str, dict],
    vcfg: dict,
) -> TokenOSCARModel:
    omics = tuple(vcfg["omics"])
    input_dims = {name: dims[name] for name in omics}
    specs = {name: pw_specs[name] for name in omics}
    unmapped = {name: UNMAPPED[name] for name in omics}
    num_tokens_per_omic = {}
    if "Proteomics" in omics:
        num_tokens_per_omic["Proteomics"] = 16

    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=input_dims,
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
        num_tokens_per_omic=num_tokens_per_omic or None,
        encoder_type="pathway_bottleneck",
        pathway_specs=specs,
        pathway_unmapped_dim_per_omic=unmapped,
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
        "# Pathway P0 + P2 Follow-up",
        "",
        "Protocol: matched nested 5-fold, seed=42, `pw_bn_pathformer_res_all3`.",
        "P0 = single-omic pathway (no dense). P2 = reverse / chained on Cross+Gate NoSA.",
        "",
        f"Suite NoSA Bio reference Avg F1 = **{SUITE_NOSA_REF['avg_f1']:.2f}%** "
        f"/ Acc = **{SUITE_NOSA_REF['avg_acc']:.2f}%**.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | Group | BRCA | LUNG | COADREAD | Avg F1 | Δ vs suite NoSA Bio |",
        "|---|---|---|---|---|---:|---:|",
    ]
    ref = SUITE_NOSA_REF["avg_f1"]
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "f1_macro")
        d = "—" if avg is None else f"{avg - ref:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {vcfg['group']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{avg_s} | {d} |"
        )

    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | Group | BRCA | LUNG | COADREAD | Avg Acc | Δ vs suite NoSA Bio |",
        "|---|---|---|---|---|---:|---:|",
    ]
    ref_a = SUITE_NOSA_REF["avg_acc"]
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "accuracy")
        d = "—" if avg is None else f"{avg - ref_a:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {vcfg['group']} | {_cell(results, vkey, 'BRCA', 'accuracy')} | "
            f"{_cell(results, vkey, 'LUNG', 'accuracy')} | {_cell(results, vkey, 'COADREAD', 'accuracy')} | "
            f"{avg_s} | {d} |"
        )

    # Fusion additivity table (P0 vs NoSA Bio)
    mrna_avg = _avg(results, "mrna_only", "f1_macro")
    nosa_avg = _avg(results, "nosa_bio", "f1_macro")
    if mrna_avg is None:
        nosa_avg = nosa_avg or ref
        lines += [
            "",
            "## Fusion additivity (P0)",
            "",
            f"- Pathway mRNA-only Avg F1: pending",
            f"- Pathway Cross+Gate NoSA Bio Avg F1: {nosa_avg:.2f}",
            "",
        ]
    else:
        fusion_ref = nosa_avg if nosa_avg is not None else ref
        lines += [
            "",
            "## Fusion additivity (P0)",
            "",
            f"- Pathway mRNA-only Avg F1: **{mrna_avg:.2f}%**",
            f"- Pathway Cross+Gate NoSA Bio Avg F1: **{fusion_ref:.2f}%**",
            f"- Δ (fusion − mRNA-only): **{fusion_ref - mrna_avg:+.2f}** F1",
            "",
        ]
        for only in ("cnv_only", "rppa_only"):
            a = _avg(results, only, "f1_macro")
            if a is not None:
                lines.append(f"- Pathway {only} Avg F1: {a:.2f}% (Δ vs NoSA Bio: {fusion_ref - a:+.2f})")
        lines.append("")

    rev = _avg(results, "nosa_reverse", "f1_macro")
    ch = _avg(results, "nosa_chained", "f1_macro")
    if rev is not None or ch is not None:
        lines += ["## Order / chaining on NoSA (P2)", ""]
        bio = nosa_avg if nosa_avg is not None else ref
        if rev is not None:
            lines.append(f"- NoSA Reverse Avg F1: **{rev:.2f}%** (Δ vs NoSA Bio: {rev - bio:+.2f})")
        if ch is not None:
            lines.append(f"- NoSA chained_FT Avg F1: **{ch:.2f}%** (Δ vs NoSA Bio: {ch - bio:+.2f})")
        rc = _avg(results, "nosa_reverse_chained", "f1_macro")
        if rc is not None:
            lines.append(f"- NoSA Reverse+chained Avg F1: **{rc:.2f}%** (Δ vs NoSA Bio: {rc - bio:+.2f})")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Subset to run (default: all). Merged into existing JSON.",
    )
    parser.add_argument(
        "--cohorts",
        nargs="*",
        default=None,
        help="Subset of cohorts (default: BRCA LUNG COADREAD)",
    )
    parser.add_argument(
        "--skip-nosa-bio",
        action="store_true",
        help="Skip nosa_bio (use suite reference only for Δ).",
    )
    args = parser.parse_args()

    selected = list(args.variants) if args.variants else list(VARIANTS)
    if args.skip_nosa_bio and "nosa_bio" in selected and args.variants is None:
        selected = [v for v in selected if v != "nosa_bio"]
    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS

    unknown = [v for v in selected if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}. Choose from: {list(VARIANTS)}")

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P0P2] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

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
                    f"[P0P2 {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']}",
                    flush=True,
                )

            s = summarize(rows)
            results[cohort][vname] = {
                "group": vcfg["group"],
                "label": vcfg["label"],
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
    print(f"\n[P0P2] ALL DONE in {elapsed:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
