"""Pathway-TokenOSCAR Full but without learned positional / token-slot embedding.

Main pathway flow (pw_bn_pathformer_res_all3 scalar bottleneck):
  cross + gate + self-attn + self-gate, Bio order, use_pos_embed=False.

Compare to suite `full` (same but use_pos_embed=True, Avg F1 91.52).

Usage:
  .venv/bin/python experiments/run_pathway_nopos.py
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

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/nopos"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
SUITE_FULL = {
    "BRCA": {"f1": 88.95, "acc": 91.00},
    "LUNG": {"f1": 95.88, "acc": 95.89},
    "COADREAD": {"f1": 89.75, "acc": 91.45},
    "avg_f1": 91.52,
    "avg_acc": 92.78,
}


def build_model(oscar_cfg, dims, pw_specs) -> TokenOSCARModel:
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
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        use_self_gate=True,
        use_pos_embed=False,
        cross_order=("CNV", "mRNA", "Proteomics"),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cohorts", nargs="*", default=None)
    args = parser.parse_args()
    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PathNoPos] device={device} cohorts={list(cohorts)}", flush=True)

    results: dict = json.loads(out_path.read_text()) if out_path.is_file() else {}
    pf_db = load_pathway_sets("pathformer")
    t0 = time.time()
    vname = "full_nopos"

    for cohort in cohorts:
        if cohort in results and vname in results[cohort]:
            s = results[cohort][vname]["summary"]
            print(f"[SKIP {cohort}] F1={s['f1_macro_mean']*100:.2f}", flush=True)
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

        probe = build_model(oscar_cfg, dims, pw_specs)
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
                build=lambda: build_model(oscar_cfg, dims, pw_specs),
            )
            row["fold"] = fid
            rows.append(row)
            print(
                f"[PathNoPos {cohort} fold{fid}] "
                f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                f"epoch={row['chosen_epoch']}",
                flush=True,
            )

        s = summarize(rows)
        results.setdefault(cohort, {})
        results[cohort][vname] = {
            "label": "Pathway Full − pos_embed",
            "params_total": params,
            "summary": s,
            "folds": rows,
        }
        out_path.write_text(json.dumps(results, indent=2))
        print(
            f"[DONE {cohort}] params={params:,} "
            f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
            f"(suite Full={SUITE_FULL[cohort]['f1']:.2f})",
            flush=True,
        )

    # summary
    lines = [
        "# Pathway Full without pos_embed",
        "",
        "Same as suite `full` (pathway scalar bottleneck, cross+gate+self+self-gate, Bio order) "
        "but `use_pos_embed=False`.",
        "",
        "| Cohort | NoPos F1 | Suite Full F1 | Δ F1 | NoPos Acc | Suite Full Acc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    f1s, accs = [], []
    for c in COHORT_KEYS:
        if c not in results or vname not in results[c]:
            lines.append(f"| {c} | — | {SUITE_FULL[c]['f1']:.2f} | — | — | {SUITE_FULL[c]['acc']:.2f} |")
            continue
        s = results[c][vname]["summary"]
        f1 = s["f1_macro_mean"] * 100
        acc = s["accuracy_mean"] * 100
        f1s.append(f1)
        accs.append(acc)
        lines.append(
            f"| {c} | {f1:.2f}±{s['f1_macro_std']*100:.2f} | {SUITE_FULL[c]['f1']:.2f} | "
            f"{f1 - SUITE_FULL[c]['f1']:+.2f} | {acc:.2f}±{s['accuracy_std']*100:.2f} | "
            f"{SUITE_FULL[c]['acc']:.2f} |"
        )
    if f1s:
        avg_f1 = sum(f1s) / len(f1s)
        avg_acc = sum(accs) / len(accs)
        lines += [
            f"| **Avg** | **{avg_f1:.2f}** | **{SUITE_FULL['avg_f1']:.2f}** | "
            f"**{avg_f1 - SUITE_FULL['avg_f1']:+.2f}** | **{avg_acc:.2f}** | "
            f"**{SUITE_FULL['avg_acc']:.2f}** |",
            "",
        ]
        if "BRCA" in results and vname in results["BRCA"]:
            lines.append(f"Params BRCA: {results['BRCA'][vname]['params_total']:,} "
                         f"(suite Full 27,680,866; pos_embed ~ seq_len×32).")
    summary_path.write_text("\n".join(lines) + "\n")
    print(f"\n[PathNoPos] DONE in {time.time()-t0:.1f}s", flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
