"""Hallmark tokens and ViT-style chunks on the proposed NoSA stack.

The thesis Table 5.9 rows were trained inside TokenOSCAR with self-attention.
This rerun keeps those tokenizer geometries and swaps only the fusion stack to
the reported configuration: two-edge Bio cross-attention, token-wise gating,
no self-attention, no self-gate, no positional embedding.

Tokenizer geometry matches the cited runs:
  hallmark_tokens — PathwayTokenEncoder on mRNA and CNV (MSigDB Hallmark,
                    P=50, no residual). RPPA stays OmicToTokens with T=50,
                    as in experiments/run_exp10_pathway_tokenizer.py.
  vit_chunk_64    — FeatureChunkToTokens, T=64, M=32 on all three assays,
                    as in experiments/run_exp7_omictotokens.py.

Protocol: matched nested 5-fold, seed 42, first-max inner macro-F1, 120 epochs.

Usage:
  .venv/bin/python experiments/run_pathway_tokenizer_nosa.py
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

from models.pathway_tokenizer import build_pathway_spec, load_pathway_sets
from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/tokenizer_nosa"
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

SUITE_NOSA_REF = {
    "BRCA": {"f1": 89.58, "acc": 91.78},
    "LUNG": {"f1": 96.16, "acc": 96.19},
    "COADREAD": {"f1": 91.16, "acc": 91.88},
    "avg_f1": 92.30,
    "avg_acc": 93.28,
}

PDF_ROWS = {
    "hallmark_tokens": {"f1": 88.06, "note": "Table 5.9 Hallmark, TokenOSCAR + self-attention"},
    "vit_chunk_64": {"f1": 84.63, "note": "Table 5.9 ViT 64×32, TokenOSCAR + self-attention"},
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


def build_variant(
    oscar_cfg: dict,
    dims: dict[str, int],
    pw_specs: dict[str, dict] | None,
    vname: str,
) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    common = dict(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        **_NOSA,
    )
    if vname == "hallmark_tokens":
        return TokenOSCARModel(
            **common,
            num_tokens=50,
            num_tokens_per_omic={"Proteomics": 50},
            encoder_type="pathway_tokens",
            pathway_specs=pw_specs,
            pathway_proj_per_pathway=8,
        )
    if vname == "vit_chunk_64":
        return TokenOSCARModel(
            **common,
            num_tokens=64,
            encoder_type="chunk",
        )
    raise ValueError(vname)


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
        "# Hallmark tokens and ViT chunks on the proposed NoSA stack",
        "",
        "Fusion locked to proposed: Bio two-edge cross-attention, token-wise gating,",
        "`use_self_attention=False`, `use_self_gate=False`, `use_pos_embed=False`.",
        "Tokenizer geometry matches the Table 5.9 source runs (Exp 10 `pw_tok_hallmark`,",
        "Exp 7 `feature_chunk_64x32`), including RPPA as `OmicToTokens` T=50 for Hallmark.",
        "Protocol: matched nested 5-fold, seed 42.",
        "",
        f"Proposed NoSA Bio reference: **{SUITE_NOSA_REF['avg_f1']:.2f}%** F1 / "
        f"**{SUITE_NOSA_REF['avg_acc']:.2f}%** Acc.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed | PDF Avg F1 (with SA) |",
        "|---|---|---|---|---:|---:|---:|",
        f"| Proposed NoSA Bio (suite ref) | {SUITE_NOSA_REF['BRCA']['f1']:.2f} | "
        f"{SUITE_NOSA_REF['LUNG']['f1']:.2f} | {SUITE_NOSA_REF['COADREAD']['f1']:.2f} | "
        f"{SUITE_NOSA_REF['avg_f1']:.2f} | 0.00 | — |",
    ]
    labels = {
        "hallmark_tokens": "Hallmark tokens (P=50, NoSA)",
        "vit_chunk_64": "ViT-style chunks 64×32 (NoSA)",
    }
    ref = SUITE_NOSA_REF["avg_f1"]
    for vkey, label in labels.items():
        avg = _avg(results, vkey, "f1_macro")
        d = "—" if avg is None else f"{avg - ref:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        pdf = PDF_ROWS[vkey]["f1"]
        lines.append(
            f"| {label} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | "
            f"{_cell(results, vkey, 'COADREAD', 'f1_macro')} | {avg_s} | {d} | {pdf:.2f} |"
        )
    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |",
        "|---|---|---|---|---:|---:|",
        f"| Proposed NoSA Bio (suite ref) | {SUITE_NOSA_REF['BRCA']['acc']:.2f} | "
        f"{SUITE_NOSA_REF['LUNG']['acc']:.2f} | {SUITE_NOSA_REF['COADREAD']['acc']:.2f} | "
        f"{SUITE_NOSA_REF['avg_acc']:.2f} | 0.00 |",
    ]
    ref_a = SUITE_NOSA_REF["avg_acc"]
    for vkey, label in labels.items():
        avg = _avg(results, vkey, "accuracy")
        d = "—" if avg is None else f"{avg - ref_a:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {label} | {_cell(results, vkey, 'BRCA', 'accuracy')} | "
            f"{_cell(results, vkey, 'LUNG', 'accuracy')} | "
            f"{_cell(results, vkey, 'COADREAD', 'accuracy')} | {avg_s} | {d} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--variants", nargs="*", default=["hallmark_tokens", "vit_chunk_64"])
    parser.add_argument("--cohorts", nargs="*", default=None)
    args = parser.parse_args()

    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS
    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TokNoSA] device={device} variants={args.variants} cohorts={list(cohorts)}", flush=True)

    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.is_file() else {}
    hm_db = load_pathway_sets("hallmark")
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
            "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), hm_db),
            "CNV": build_pathway_spec(list(ref_cols["CNV"]), hm_db),
        }
        results.setdefault(cohort, {})

        for vname in args.variants:
            if vname in results[cohort]:
                s = results[cohort][vname]["summary"]
                print(
                    f"[SKIP {cohort} {vname}] "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                    flush=True,
                )
                continue

            specs = pw_specs if vname == "hallmark_tokens" else None
            probe = build_variant(oscar_cfg, dims, specs, vname)
            params = int(sum(p.numel() for p in probe.parameters()))
            tokens = dict(probe.num_tokens_map)
            print(f"[PROBE {cohort} {vname}] params={params:,} tokens={tokens}", flush=True)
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
                    build=lambda vn=vname, ps=specs: build_variant(oscar_cfg, dims, ps, vn),
                )
                row["fold"] = fid
                rows.append(row)
                print(
                    f"[TokNoSA {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']} ({time.time() - t_fold:.1f}s)",
                    flush=True,
                )

            s = summarize(rows)
            results[cohort][vname] = {
                "stack": "NoSA Bio cross+gate",
                "params_total": params,
                "tokens": tokens,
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
    print(f"\n[TokNoSA] ALL DONE in {time.time() - t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
