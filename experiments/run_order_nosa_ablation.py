"""Table 5.3-style cross-attention order / star-graph ablation (OmicToTokens 256x32).

Matched nested 5-fold, seed=42:
  - 6 chain permutations via `cross_order` (cross + gate, no SA)
  - 2 hard-fixed mRNA-star graphs, NoSA and Full SA (+ self-gate + pos):
      * mrna_out: mRNA -> CNV, mRNA -> Proteomics
      * mrna_in:  CNV -> mRNA, Proteomics -> mRNA

Usage:
  uv run python experiments/run_order_nosa_ablation.py
  uv run python experiments/run_order_nosa_ablation.py --variants sa_mrna_out sa_mrna_in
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

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/order_nosa_ablation"
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

# Table 5.3 Full+SA reference (docs/ablation_study/REPORT.md) for Δ when dropping SA.
FULL_SA_REF: dict[str, dict[str, float]] = {
    "nosa_bio": {"avg_acc": 93.25, "avg_f1": 92.18},
    "nosa_reverse": {"avg_acc": 92.80, "avg_f1": 92.11},
    "nosa_mixed": {"avg_acc": 92.93, "avg_f1": 91.91},
    "nosa_cnv_prot_mrna": {"avg_acc": 92.96, "avg_f1": 91.92},
    "nosa_mrna_prot_cnv": {"avg_acc": 92.47, "avg_f1": 91.49},
    "nosa_prot_cnv_mrna": {"avg_acc": 92.59, "avg_f1": 91.36},
}

_NOSA = {"use_self_attention": False, "use_self_gate": False, "use_pos_embed": False}
_FULL_SA = {"use_self_attention": True, "use_self_gate": True, "use_pos_embed": True}

VARIANTS: dict[str, dict] = {
    "nosa_bio": {
        "label": "NoSA Bio (CNV → mRNA → Proteomics)",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_reverse": {
        "label": "NoSA Reverse (Proteomics → mRNA → CNV)",
        "cross_order": ("Proteomics", "mRNA", "CNV"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_mixed": {
        "label": "NoSA Mixed (mRNA → CNV → Proteomics)",
        "cross_order": ("mRNA", "CNV", "Proteomics"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_cnv_prot_mrna": {
        "label": "NoSA CNV → Proteomics → mRNA",
        "cross_order": ("CNV", "Proteomics", "mRNA"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_mrna_prot_cnv": {
        "label": "NoSA mRNA → Proteomics → CNV",
        "cross_order": ("mRNA", "Proteomics", "CNV"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_prot_cnv_mrna": {
        "label": "NoSA Proteomics → CNV → mRNA",
        "cross_order": ("Proteomics", "CNV", "mRNA"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        **_NOSA,
    },
    "nosa_mrna_out": {
        "label": "NoSA mRNA-out star (mRNA→CNV, mRNA→Proteomics)",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("mRNA", "CNV"), ("mRNA", "Proteomics")],
        "fixed_edge_weights": [1.0, 1.0],
        **_NOSA,
    },
    "nosa_mrna_in": {
        "label": "NoSA mRNA-in star (CNV→mRNA, Proteomics→mRNA)",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("CNV", "mRNA"), ("Proteomics", "mRNA")],
        "fixed_edge_weights": [1.0, 1.0],
        **_NOSA,
    },
    "sa_mrna_out": {
        "label": "SA mRNA-out star (mRNA→CNV, mRNA→Proteomics)",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("mRNA", "CNV"), ("mRNA", "Proteomics")],
        "fixed_edge_weights": [1.0, 1.0],
        **_FULL_SA,
    },
    "sa_mrna_in": {
        "label": "SA mRNA-in star (CNV→mRNA, Proteomics→mRNA)",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("CNV", "mRNA"), ("Proteomics", "mRNA")],
        "fixed_edge_weights": [1.0, 1.0],
        **_FULL_SA,
    },
}


def build_variant(oscar_cfg: dict, dims: dict[str, int], vcfg: dict) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=256,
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
        use_self_attention=bool(vcfg["use_self_attention"]),
        use_self_gate=bool(vcfg["use_self_gate"]),
        use_pos_embed=bool(vcfg["use_pos_embed"]),
        cross_order=tuple(vcfg["cross_order"]),
        cross_edges=vcfg["cross_edges"],
        fixed_edge_weights=vcfg.get("fixed_edge_weights"),
    )


def _cell(results: dict, vkey: str, cohort: str, metric: str) -> str:
    block = results.get(cohort, {}).get(vkey)
    if not block:
        return "—"
    s = block["summary"]
    m = 100.0 * s[f"{metric}_mean"]
    sd = 100.0 * s[f"{metric}_std"]
    return f"{m:.2f}±{sd:.2f}"


def _avg(results: dict, vkey: str, metric: str) -> float | None:
    vals = []
    for cohort in COHORT_KEYS:
        block = results.get(cohort, {}).get(vkey)
        if not block:
            return None
        vals.append(100.0 * block["summary"][f"{metric}_mean"])
    return float(sum(vals) / len(vals))


def format_markdown(results: dict) -> str:
    lines = [
        "# Order / Star Ablation (OmicToTokens 256×32)",
        "",
        "Protocol: matched nested 5-fold, seed=42, cross+gate.",
        "NoSA = no self-attention / self-gate / pos_embed. SA = full self-attention + self-gate + pos_embed.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA F1 | LUNG F1 | COADREAD F1 | Avg F1 | Δ vs nosa_bio |",
        "|---|---|---|---|---:|---:|",
    ]
    bio_f1 = _avg(results, "nosa_bio", "f1_macro")
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "f1_macro")
        d_bio = "—" if avg is None or bio_f1 is None else f"{avg - bio_f1:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{avg_s} | {d_bio} |"
        )

    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | BRCA Acc | LUNG Acc | COADREAD Acc | Avg Acc | Δ vs nosa_bio |",
        "|---|---|---|---|---:|---:|",
    ]
    bio_acc = _avg(results, "nosa_bio", "accuracy")
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "accuracy")
        d_bio = "—" if avg is None or bio_acc is None else f"{avg - bio_acc:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'accuracy')} | "
            f"{_cell(results, vkey, 'LUNG', 'accuracy')} | {_cell(results, vkey, 'COADREAD', 'accuracy')} | "
            f"{avg_s} | {d_bio} |"
        )

    lines += [
        "",
        "## Notes",
        "",
        "- Star variants use `cross_edges` + `fixed_edge_weights=[1,1]` so parallel edges into the same destination accumulate.",
        "- Full Bio+SA Table 5.3 reference (REPORT.md): BRCA 89.93/91.39, LUNG 97.34/97.36, COADREAD 89.26/91.00 (F1/Acc).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Subset of variants to (re)run; merged into existing JSON",
    )
    parser.add_argument(
        "--cohorts",
        nargs="*",
        default=None,
        help="Subset of cohorts (default: BRCA LUNG COADREAD)",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_path = out_dir / "order_nosa_results.json"
    summary_path = out_dir / "summary.md"
    selected = list(args.variants) if args.variants else list(VARIANTS)
    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS

    unknown = [v for v in selected if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}. Choose from: {list(VARIANTS)}")

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[OrderNoSA] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.exists() else {}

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
        results.setdefault(cohort, {})

        for vname in selected:
            vcfg = VARIANTS[vname]
            # Smoke-build once so misconfigured edges fail before burning folds.
            _ = build_variant(oscar_cfg, dims, vcfg)
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg: build_variant(oscar_cfg, dims, vc),
                )
                row["fold"] = fid
                rows.append(row)
                print(
                    f"[OrderNoSA {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']}",
                    flush=True,
                )
            s = summarize(rows)
            results[cohort][vname] = {"summary": s, "folds": rows, "label": vcfg["label"]}
            print(
                f"[OrderNoSA {cohort} {vname}] "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )
            out_path.write_text(json.dumps(results, indent=2))

    summary_path.write_text(format_markdown(results))
    print(f"[OrderNoSA] Saved results to {out_path}", flush=True)
    print(f"[OrderNoSA] Saved summary to {summary_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
