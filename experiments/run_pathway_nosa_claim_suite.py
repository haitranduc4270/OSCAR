"""Pathway NoSA remaster for the 2-edge vs all-to-all / learned-edge claim.

Stack: pw_bn_pathformer_res_all3, Cross+Gate, use_self_attention=False
       (use_self_gate=False, use_pos_embed=False), seed=42, matched 5-fold.

Trains missing variants; imports NoSA Bio / Reverse from suite + p0_p2 into the summary.

Variants:
  Orders (NoSA): nosa_mixed, nosa_cnv_prot_mrna, nosa_mrna_prot_cnv, nosa_prot_cnv_mrna
  Wiring (NoSA): nosa_all2all
  Learned (NoSA): nosa_all2all_norm_fixed, nosa_learned_edge_free, nosa_learned_edge_budget2_dag
  Learned (Full paired): full_learned_edge_free, full_learned_edge_budget2_dag

Usage:
  .venv/bin/python experiments/run_pathway_nosa_claim_suite.py
  .venv/bin/python experiments/run_pathway_nosa_claim_suite.py --variants nosa_all2all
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

from experiments.run_exp9_learned_order import (  # noqa: E402
    EDGE_NAMES,
    run_fold_learned_edge,
)
from models.pathway_tokenizer import (  # noqa: E402
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from models.token_oscar import ALL_DIRECTED_EDGES, TokenOSCARModel  # noqa: E402
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize  # noqa: E402
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold  # noqa: E402

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/nosa_claim"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
SEED = 42

# Imported references (not retrained).
IMPORTED = {
    "nosa_bio": {
        "source": "pathway_ablation_suite/results.json :: no_self_attn",
        "f1": {"BRCA": 89.58, "LUNG": 96.16, "COADREAD": 91.16},
        "acc": {"BRCA": 91.78, "LUNG": 96.19, "COADREAD": 91.88},
        "avg_f1": 92.30,
        "avg_acc": 93.28,
    },
    "nosa_reverse": {
        "source": "pathway_ablation_suite/p0_p2 :: nosa_reverse",
        "f1": {"BRCA": 90.00, "LUNG": 96.16, "COADREAD": 88.61},
        "acc": {"BRCA": 91.98, "LUNG": 96.19, "COADREAD": 90.09},
        "avg_f1": 91.59,
        "avg_acc": 92.75,
    },
    "full_bio": {
        "source": "pathway_ablation_suite/results.json :: full",
        "f1": {"BRCA": 88.95, "LUNG": 95.88, "COADREAD": 89.75},
        "acc": {"BRCA": 91.00, "LUNG": 95.89, "COADREAD": 91.45},
        "avg_f1": 91.52,
        "avg_acc": 92.78,
    },
    "full_reverse": {
        "source": "pathway_ablation_suite/results.json :: order_reverse",
        "f1": {"BRCA": 90.02, "LUNG": 97.65, "COADREAD": 88.15},
        "acc": {"BRCA": 91.38, "LUNG": 97.66, "COADREAD": 90.07},
        "avg_f1": 91.94,
        "avg_acc": 93.04,
    },
    "full_all2all": {
        "source": "pathway_ablation_suite/results.json :: unrestricted_all2all",
        "f1": {"BRCA": 87.74, "LUNG": 96.17, "COADREAD": 86.17},
        "acc": {"BRCA": 89.43, "LUNG": 96.19, "COADREAD": 88.75},
        "avg_f1": 90.03,
        "avg_acc": 91.46,
    },
}

_NOSA = {
    "use_self_attention": False,
    "use_self_gate": False,
    "use_pos_embed": False,
}
_FULL = {
    "use_self_attention": True,
    "use_self_gate": True,
    "use_pos_embed": True,
}

# kind: order | all2all | learned
VARIANTS: dict[str, dict] = {
    "nosa_mixed": {
        "label": "NoSA Mixed (mRNA → CNV → Proteomics)",
        "kind": "order",
        "cross_order": ("mRNA", "CNV", "Proteomics"),
        **_NOSA,
    },
    "nosa_cnv_prot_mrna": {
        "label": "NoSA CNV → Proteomics → mRNA",
        "kind": "order",
        "cross_order": ("CNV", "Proteomics", "mRNA"),
        **_NOSA,
    },
    "nosa_mrna_prot_cnv": {
        "label": "NoSA mRNA → Proteomics → CNV",
        "kind": "order",
        "cross_order": ("mRNA", "Proteomics", "CNV"),
        **_NOSA,
    },
    "nosa_prot_cnv_mrna": {
        "label": "NoSA Proteomics → CNV → mRNA",
        "kind": "order",
        "cross_order": ("Proteomics", "CNV", "mRNA"),
        **_NOSA,
    },
    "nosa_all2all": {
        "label": "NoSA unrestricted all2all (6 edges G=1)",
        "kind": "all2all",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": list(ALL_DIRECTED_EDGES),
        "fixed_edge_weights": [1.0] * len(ALL_DIRECTED_EDGES),
        "learnable_edges": False,
        **_NOSA,
    },
    "nosa_all2all_convex": {
        "label": "NoSA all2all 6 edges, Proposed convex gate (mean over incoming)",
        "kind": "convex",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": list(ALL_DIRECTED_EDGES),
        **_NOSA,
    },
    "nosa_bio_convex": {
        "label": "NoSA Bio 2 edges via convex_mean path (code-path control)",
        "kind": "convex",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("CNV", "mRNA"), ("mRNA", "Proteomics")],
        **_NOSA,
    },
    "nosa_all2all_norm_fixed": {
        "label": "NoSA all2all_norm_fixed (Exp9-style weighted residual)",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": False,
        "fixed_edge_weights": [1.0] * 6,
        "reg_mode": "none",
        "lam1": 0.0,
        "lam2": 0.0,
        "lam_bin": 0.0,
        **_NOSA,
    },
    "nosa_learned_edge_free": {
        "label": "NoSA learned_edge_free",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "none",
        "lam1": 0.0,
        "lam2": 0.0,
        "lam_bin": 0.0,
        "edge_lr": 0.05,
        **_NOSA,
    },
    "nosa_learned_edge_budget2_dag": {
        "label": "NoSA learned_edge_budget2_dag",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "budget_dag",
        "lam1": 0.10,
        "lam2": 0.25,
        "lam_bin": 0.05,
        "edge_lr": 0.05,
        **_NOSA,
    },
    "full_learned_edge_free": {
        "label": "Full learned_edge_free",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "none",
        "lam1": 0.0,
        "lam2": 0.0,
        "lam_bin": 0.0,
        "edge_lr": 0.05,
        **_FULL,
    },
    "full_learned_edge_budget2_dag": {
        "label": "Full learned_edge_budget2_dag",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "budget_dag",
        "lam1": 0.10,
        "lam2": 0.25,
        "lam_bin": 0.05,
        "edge_lr": 0.05,
        **_FULL,
    },
}


def build_model(oscar_cfg: dict, dims: dict, pw_specs: dict, vcfg: dict) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    kwargs = dict(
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
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=bool(vcfg["use_self_attention"]),
        use_self_gate=bool(vcfg["use_self_gate"]),
        use_pos_embed=bool(vcfg["use_pos_embed"]),
        cross_order=tuple(vcfg["cross_order"]),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED,
    )
    kind = vcfg["kind"]
    if kind == "order":
        pass
    elif kind == "all2all":
        kwargs["cross_edges"] = vcfg["cross_edges"]
        kwargs["fixed_edge_weights"] = vcfg["fixed_edge_weights"]
    elif kind == "convex":
        kwargs["cross_edges"] = vcfg["cross_edges"]
        kwargs["multi_edge_fusion"] = "convex_mean"
    elif kind == "learned":
        kwargs["learnable_edges"] = bool(vcfg["learnable_edges"])
        kwargs["fixed_edge_weights"] = vcfg.get("fixed_edge_weights")
        # Weighted-edge path uses all 6 directed edges when learnable/fixed weights set.
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return TokenOSCARModel(**kwargs)


def _avg_from_results(results: dict, vkey: str, metric: str) -> float | None:
    vals = []
    for c in COHORT_KEYS:
        block = results.get(c, {}).get(vkey)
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
        "# Pathway NoSA Claim Suite",
        "",
        "Protocol: `pw_bn_pathformer_res_all3`, matched nested 5-fold, seed=42.",
        "NoSA = Cross+Gate, `use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`.",
        "",
        "## Table 1 — NoSA orders / all2all / learned (Macro-F1 %)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc | Source |",
        "|---|---|---|---|---:|---:|---|",
    ]

    # Imported rows first
    for key in ("nosa_bio", "nosa_reverse"):
        ref = IMPORTED[key]
        lines.append(
            f"| {key} | {ref['f1']['BRCA']:.2f} | {ref['f1']['LUNG']:.2f} | {ref['f1']['COADREAD']:.2f} | "
            f"{ref['avg_f1']:.2f} | {ref['avg_acc']:.2f} | imported ({ref['source']}) |"
        )

    train_order = [
        "nosa_mixed",
        "nosa_cnv_prot_mrna",
        "nosa_mrna_prot_cnv",
        "nosa_prot_cnv_mrna",
        "nosa_all2all",
        "nosa_all2all_convex",
        "nosa_bio_convex",
        "nosa_all2all_norm_fixed",
        "nosa_learned_edge_free",
        "nosa_learned_edge_budget2_dag",
    ]
    for vkey in train_order:
        if vkey not in VARIANTS:
            continue
        avg_f1 = _avg_from_results(results, vkey, "f1_macro")
        avg_acc = _avg_from_results(results, vkey, "accuracy")
        avg_f1_s = "—" if avg_f1 is None else f"{avg_f1:.2f}"
        avg_acc_s = "—" if avg_acc is None else f"{avg_acc:.2f}"
        lines.append(
            f"| {VARIANTS[vkey]['label']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{avg_f1_s} | {avg_acc_s} | trained |"
        )

    # Table 2: claim deltas
    bio_f1 = IMPORTED["nosa_bio"]["avg_f1"]
    rev_f1 = IMPORTED["nosa_reverse"]["avg_f1"]
    best_2 = max(bio_f1, rev_f1)
    all2 = _avg_from_results(results, "nosa_all2all", "f1_macro")
    all2n = _avg_from_results(results, "nosa_all2all_norm_fixed", "f1_macro")
    free = _avg_from_results(results, "nosa_learned_edge_free", "f1_macro")
    budg = _avg_from_results(results, "nosa_learned_edge_budget2_dag", "f1_macro")

    lines += [
        "",
        "## Table 2 — 2-edge claim (NoSA Avg F1)",
        "",
        f"- NoSA Bio: **{bio_f1:.2f}**",
        f"- NoSA Reverse: **{rev_f1:.2f}**",
        f"- Best 2-edge: **{best_2:.2f}**",
    ]
    if all2 is not None:
        lines.append(f"- NoSA all2all: **{all2:.2f}** (Δ best2−all2all: **{best_2 - all2:+.2f}**)")
    if all2n is not None:
        lines.append(f"- NoSA all2all_norm_fixed: **{all2n:.2f}** (Δ best2−norm: **{best_2 - all2n:+.2f}**)")
    if free is not None:
        lines.append(f"- NoSA learned_free: **{free:.2f}** (Δ best2−free: **{best_2 - free:+.2f}**)")
    if budg is not None:
        lines.append(f"- NoSA learned_budget2: **{budg:.2f}** (Δ best2−budget2: **{best_2 - budg:+.2f}**)")

    lines += [
        "",
        "## Table 3 — Full vs NoSA (drop-self decision)",
        "",
        "| Pair | NoSA Avg F1 | Full Avg F1 | Δ (NoSA−Full) |",
        "|---|---:|---:|---:|",
        f"| Bio | {IMPORTED['nosa_bio']['avg_f1']:.2f} | {IMPORTED['full_bio']['avg_f1']:.2f} | "
        f"{IMPORTED['nosa_bio']['avg_f1'] - IMPORTED['full_bio']['avg_f1']:+.2f} |",
        f"| Reverse | {IMPORTED['nosa_reverse']['avg_f1']:.2f} | {IMPORTED['full_reverse']['avg_f1']:.2f} | "
        f"{IMPORTED['nosa_reverse']['avg_f1'] - IMPORTED['full_reverse']['avg_f1']:+.2f} |",
    ]
    if all2 is not None:
        lines.append(
            f"| all2all | {all2:.2f} | {IMPORTED['full_all2all']['avg_f1']:.2f} | "
            f"{all2 - IMPORTED['full_all2all']['avg_f1']:+.2f} |"
        )
    full_free = _avg_from_results(results, "full_learned_edge_free", "f1_macro")
    full_budg = _avg_from_results(results, "full_learned_edge_budget2_dag", "f1_macro")
    if free is not None and full_free is not None:
        lines.append(f"| learned_free | {free:.2f} | {full_free:.2f} | {free - full_free:+.2f} |")
    if budg is not None and full_budg is not None:
        lines.append(f"| learned_budget2 | {budg:.2f} | {full_budg:.2f} | {budg - full_budg:+.2f} |")

    # Recommendation stub
    lines += ["", "## Recommendation", ""]
    claim_2edge_ok = all2 is not None and (best_2 - all2) >= 0.5
    nosa_wins_bio = IMPORTED["nosa_bio"]["avg_f1"] >= IMPORTED["full_bio"]["avg_f1"]
    if claim_2edge_ok:
        lines.append(
            f"- **2-edge claim:** supported (best 2-edge {best_2:.2f} vs all2all {all2:.2f}, "
            f"Δ={best_2 - all2:+.2f})."
        )
    elif all2 is not None:
        lines.append(
            f"- **2-edge claim:** weak/unsupported (best 2-edge {best_2:.2f} vs all2all {all2:.2f}, "
            f"Δ={best_2 - all2:+.2f})."
        )
    else:
        lines.append("- **2-edge claim:** pending `nosa_all2all`.")

    if nosa_wins_bio:
        lines.append(
            f"- **Drop self (pathway proposed):** leaning yes on Bio "
            f"(NoSA {IMPORTED['nosa_bio']['avg_f1']:.2f} ≥ Full {IMPORTED['full_bio']['avg_f1']:.2f}); "
            "confirm with all2all/learned pairs in Table 3."
        )
    lines.append("")
    return "\n".join(lines)


def load_cohort(cohort: str):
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
    return oscar_cfg, folds, dims, ref_cols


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
        raise SystemExit(f"Unknown variants: {unknown}. Choose from {list(VARIANTS)}")

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary_auto.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NoSAClaim] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

    results: dict = json.loads(out_path.read_text()) if out_path.is_file() else {}
    pf_db = load_pathway_sets("pathformer")
    t0 = time.time()

    for cohort in cohorts:
        oscar_cfg, folds, dims, ref_cols = load_cohort(cohort)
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
            probe = build_model(oscar_cfg, dims, pw_specs, vcfg)
            params = int(sum(p.numel() for p in probe.parameters()))
            del probe

            rows = []
            for fid, fold in enumerate(folds, start=1):
                if vcfg["kind"] == "learned":
                    row = run_fold_learned_edge(
                        oscar_cfg,
                        fold,
                        device,
                        max_epochs=MATCHED_MAX_EPOCHS,
                        build=lambda vc=vcfg: build_model(oscar_cfg, dims, pw_specs, vc),
                        seed=SEED,
                        reg_mode=str(vcfg["reg_mode"]),
                        lam1=float(vcfg["lam1"]),
                        lam2=float(vcfg["lam2"]),
                        lam_bin=float(vcfg["lam_bin"]),
                        edge_lr=float(vcfg.get("edge_lr", 0.05)),
                    )
                else:
                    # Override seed in cfg copy for consistency
                    cfg = dict(oscar_cfg)
                    cfg["train"] = dict(oscar_cfg["train"])
                    cfg["train"]["seed"] = SEED
                    row = run_oscar_fold(
                        cfg,
                        dims,
                        fold,
                        device,
                        MATCHED_MAX_EPOCHS,
                        build=lambda vc=vcfg: build_model(oscar_cfg, dims, pw_specs, vc),
                    )
                row["fold"] = fid
                rows.append(row)
                eg = ""
                if row.get("edge_gates"):
                    top = sorted(row["edge_gates"].items(), key=lambda kv: -kv[1])[:2]
                    eg = " edges=" + ",".join(f"{k}:{v:.2f}" for k, v in top)
                print(
                    f"[NoSAClaim {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']}{eg}",
                    flush=True,
                )

            s = summarize(rows)
            entry = {
                "label": vcfg["label"],
                "kind": vcfg["kind"],
                "params_total": params,
                "summary": s,
                "folds": rows,
            }
            # Aggregate mean edge gates across folds when present
            if any(r.get("edge_gates") for r in rows):
                means = {name: 0.0 for name in EDGE_NAMES}
                n = 0
                for r in rows:
                    if not r.get("edge_gates"):
                        continue
                    n += 1
                    for name in EDGE_NAMES:
                        means[name] += float(r["edge_gates"][name])
                if n:
                    entry["edge_gates_mean"] = {k: v / n for k, v in means.items()}

            results[cohort][vname] = entry
            out_path.write_text(json.dumps(results, indent=2))
            summary_path.write_text(format_markdown(results))
            print(
                f"[DONE {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    summary_path.write_text(format_markdown(results))
    print(f"\n[NoSAClaim] ALL DONE in {time.time() - t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
