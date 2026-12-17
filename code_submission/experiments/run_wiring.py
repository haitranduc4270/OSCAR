"""Wiring controls on the proposed pathway stack.

  reverse            Proteomics → mRNA → CNV
  all2all            all six directed edges, weight 1
  mrna_out_star      mRNA → CNV and mRNA → Proteomics
  learned_edge_free  six learnable edges, cross-entropy only
  learned_budget2    six learnable edges, 2-edge budget and DAG penalty

Usage:
  python experiments/run_wiring.py
  python experiments/run_wiring.py --variants reverse all2all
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

from experiments.learned_edges import (  # noqa: E402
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

OUT_DIR = ROOT / "experiments/results/wiring"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
SEED = 42

VARIANTS: dict[str, dict] = {
    "reverse": {
        "label": "Reverse (Proteomics → mRNA → CNV)",
        "kind": "order",
        "cross_order": ("Proteomics", "mRNA", "CNV"),
    },
    "all2all": {
        "label": "Unrestricted all-to-all (6 edges, weight 1)",
        "kind": "all2all",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": list(ALL_DIRECTED_EDGES),
        "fixed_edge_weights": [1.0] * len(ALL_DIRECTED_EDGES),
        "learnable_edges": False,
    },
    "mrna_out_star": {
        "label": "mRNA-out star (mRNA → CNV, mRNA → Proteomics)",
        "kind": "edges",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": [("mRNA", "CNV"), ("mRNA", "Proteomics")],
    },
    "learned_edge_free": {
        "label": "Learned edges, no penalty",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "none",
        "lam1": 0.0,
        "lam2": 0.0,
        "lam_bin": 0.0,
        "edge_lr": 0.05,
    },
    "learned_budget2": {
        "label": "Learned edges, 2-edge budget and DAG penalty",
        "kind": "learned",
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "learnable_edges": True,
        "fixed_edge_weights": None,
        "reg_mode": "budget_dag",
        "lam1": 0.10,
        "lam2": 0.25,
        "lam_bin": 0.05,
        "edge_lr": 0.05,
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
    elif kind == "edges":
        kwargs["cross_edges"] = vcfg["cross_edges"]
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
        "# Wiring",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Avg Acc |",
        "|---|---|---|---|---:|---:|",
    ]
    for vkey, vcfg in VARIANTS.items():
        avg_f1 = _avg_from_results(results, vkey, "f1_macro")
        avg_acc = _avg_from_results(results, vkey, "accuracy")
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{'—' if avg_f1 is None else f'{avg_f1:.2f}'} | "
            f"{'—' if avg_acc is None else f'{avg_acc:.2f}'} |"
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
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wiring] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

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
                    f"[Wiring {cohort} {vname} fold{fid}] "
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
    print(f"\n[Wiring] ALL DONE in {time.time() - t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
