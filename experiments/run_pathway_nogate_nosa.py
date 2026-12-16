"""Drop token-wise gating on the proposed NoSA stack.

Table 5.13 "Without token-wise gating" was no_gate_pos: cross on, gates off,
self-attention on. This run keeps Pathformer 1,497 + residual, tokens
256/256/16, Bio two-edge cross-attention, use_self_attention=False, and
turns the token-wise gate off (enhanced tokens replace the original).

Protocol: matched nested 5-fold, seed 42.

Usage:
  .venv/bin/python experiments/run_pathway_nogate_nosa.py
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

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets, rppa_feature_to_genes
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/nogate_nosa"
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
REF_F1 = {"BRCA": 89.58, "LUNG": 96.16, "COADREAD": 91.16, "avg": 92.30}
REF_ACC = {"BRCA": 91.78, "LUNG": 96.19, "COADREAD": 91.88, "avg": 93.28}


def build_model(oscar_cfg: dict, dims: dict[str, int], pw_specs: dict[str, dict]) -> TokenOSCARModel:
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
        use_gated_fusion=False,
        use_original_for_proteomics=True,
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
        cross_order=("CNV", "mRNA", "Proteomics"),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=dict(UNMAPPED),
        pathway_use_pathway=True,
    )


def _fmt(summary: dict, metric: str) -> str:
    return f"{100.0 * summary[f'{metric}_mean']:.2f}±{100.0 * summary[f'{metric}_std']:.2f}"


def format_markdown(results: dict) -> str:
    lines = [
        "# No token-wise gate on the proposed NoSA stack",
        "",
        "Pathformer 1,497 + residual, tokens 256/256/16, Bio two-edge cross-attention,",
        "`use_self_attention=False`, `use_gated_fusion=False`.",
        "Matched nested 5-fold, seed 42.",
        "",
        "Proposed learned-gate reference: **92.30%** F1 / **93.28%** Acc.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |",
        "|---|---|---|---|---:|---:|",
        f"| Proposed learned gate | {REF_F1['BRCA']:.2f} | {REF_F1['LUNG']:.2f} | "
        f"{REF_F1['COADREAD']:.2f} | {REF_F1['avg']:.2f} | 0.00 |",
    ]
    complete = all(results.get(c, {}).get("nogate_bio") for c in COHORT_KEYS)
    if complete:
        cells_f, cells_a, f1s, accs = {}, {}, [], []
        for c in COHORT_KEYS:
            s = results[c]["nogate_bio"]["summary"]
            cells_f[c] = _fmt(s, "f1_macro")
            cells_a[c] = _fmt(s, "accuracy")
            f1s.append(100.0 * s["f1_macro_mean"])
            accs.append(100.0 * s["accuracy_mean"])
        avg_f, avg_a = sum(f1s) / 3, sum(accs) / 3
        lines.append(
            f"| No token-wise gate | {cells_f['BRCA']} | {cells_f['LUNG']} | {cells_f['COADREAD']} | "
            f"{avg_f:.2f} | {avg_f - REF_F1['avg']:+.2f} |"
        )
        lines += [
            "",
            "## Accuracy (%, mean ± std)",
            "",
            "| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |",
            "|---|---|---|---|---:|---:|",
            f"| Proposed learned gate | {REF_ACC['BRCA']:.2f} | {REF_ACC['LUNG']:.2f} | "
            f"{REF_ACC['COADREAD']:.2f} | {REF_ACC['avg']:.2f} | 0.00 |",
            f"| No token-wise gate | {cells_a['BRCA']} | {cells_a['LUNG']} | {cells_a['COADREAD']} | "
            f"{avg_a:.2f} | {avg_a - REF_ACC['avg']:+.2f} |",
            "",
        ]
    lines.append("")
    return "\n".join(lines)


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
    print(f"[NoGate] device={device} cohorts={list(cohorts)}", flush=True)

    results: dict = json.loads(out_path.read_text()) if out_path.is_file() else {}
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
        n_pw = len(pw_specs["mRNA"]["pathway_names"])
        if n_pw != 1497:
            raise RuntimeError(f"expected 1497 Pathformer pathways, got {n_pw}")
        results.setdefault(cohort, {})
        if "nogate_bio" in results[cohort]:
            s = results[cohort]["nogate_bio"]["summary"]
            print(
                f"[SKIP {cohort}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                flush=True,
            )
            continue

        probe = build_model(oscar_cfg, dims, pw_specs)
        params = int(sum(p.numel() for p in probe.parameters()))
        assert probe.use_gated_fusion is False
        assert probe.use_self_attention is False
        assert not hasattr(probe, "gate_mrna")
        assert probe.num_tokens_map == {"mRNA": 256, "CNV": 256, "Proteomics": 16}
        tokens = dict(probe.num_tokens_map)
        print(
            f"[PROBE {cohort}] params={params:,} tokens={tokens} "
            f"order={probe.cross_order} pathways={n_pw}",
            flush=True,
        )
        del probe

        rows = []
        for fid, fold in enumerate(folds, start=1):
            t_fold = time.time()
            row = run_oscar_fold(
                oscar_cfg,
                dims,
                fold,
                device,
                MATCHED_MAX_EPOCHS,
                build=lambda oc=oscar_cfg, d=dims, ps=pw_specs: build_model(oc, d, ps),
            )
            row["fold"] = fid
            rows.append(row)
            print(
                f"[NoGate {cohort} fold{fid}] "
                f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                f"epoch={row['chosen_epoch']} ({time.time() - t_fold:.1f}s)",
                flush=True,
            )

        s = summarize(rows)
        results[cohort]["nogate_bio"] = {
            "params_total": params,
            "tokens": tokens,
            "use_gated_fusion": False,
            "use_self_attention": False,
            "cross_order": ["CNV", "mRNA", "Proteomics"],
            "summary": s,
            "folds": rows,
        }
        out_path.write_text(json.dumps(results, indent=2))
        summary_path.write_text(format_markdown(results))
        print(
            f"[DONE {cohort}] params={params:,} "
            f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
            f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
            flush=True,
        )

    summary_path.write_text(format_markdown(results))
    print(f"\n[NoGate] ALL DONE in {time.time() - t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
