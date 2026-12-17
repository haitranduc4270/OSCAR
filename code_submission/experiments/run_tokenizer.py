"""Tokenizer controls on the proposed pathway stack (Table 5.9).

  hallmark_tokens — MSigDB Hallmark, P=50, no residual. RPPA uses OmicToTokens, T=50.
  vit_chunk_64    — contiguous feature chunks, T=64, M=32, on all three assays.

Fusion stays the proposed two-edge gated cross-attention.
Protocol: matched nested 5-fold, seed 42.

Usage:
  python experiments/run_tokenizer.py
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

OUT_DIR = ROOT / "experiments/results/tokenizer"
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

PROPOSED_REF = {
    "BRCA": {"f1": 89.58, "acc": 91.78},
    "LUNG": {"f1": 96.16, "acc": 96.19},
    "COADREAD": {"f1": 91.16, "acc": 91.88},
    "avg_f1": 92.30,
    "avg_acc": 93.28,
}

_STACK = dict(
    use_cross_attention=True,
    use_gated_fusion=True,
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
        **_STACK,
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
        "# Tokenizer controls",
        "",
        f"Proposed reference Avg F1 = **{PROPOSED_REF['avg_f1']:.2f}%** / "
        f"Acc = **{PROPOSED_REF['avg_acc']:.2f}%**.",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs Proposed |",
        "|---|---|---|---|---:|---:|",
        f"| Proposed | {PROPOSED_REF['BRCA']['f1']:.2f} | "
        f"{PROPOSED_REF['LUNG']['f1']:.2f} | {PROPOSED_REF['COADREAD']['f1']:.2f} | "
        f"{PROPOSED_REF['avg_f1']:.2f} | 0.00 |",
    ]
    labels = {
        "hallmark_tokens": "Hallmark tokens (P=50)",
        "vit_chunk_64": "ViT-style chunks 64×32",
    }
    ref = PROPOSED_REF["avg_f1"]
    for vkey, label in labels.items():
        avg = _avg(results, vkey, "f1_macro")
        d = "—" if avg is None else f"{avg - ref:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {label} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | "
            f"{_cell(results, vkey, 'COADREAD', 'f1_macro')} | {avg_s} | {d} |"
        )
    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg Acc | Δ vs Proposed |",
        "|---|---|---|---|---:|---:|",
        f"| Proposed | {PROPOSED_REF['BRCA']['acc']:.2f} | "
        f"{PROPOSED_REF['LUNG']['acc']:.2f} | {PROPOSED_REF['COADREAD']['acc']:.2f} | "
        f"{PROPOSED_REF['avg_acc']:.2f} | 0.00 |",
    ]
    ref_a = PROPOSED_REF["avg_acc"]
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
    print(f"[Tokenizer] device={device} variants={args.variants} cohorts={list(cohorts)}", flush=True)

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
                    f"[Tokenizer {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']} ({time.time() - t_fold:.1f}s)",
                    flush=True,
                )

            s = summarize(rows)
            results[cohort][vname] = {
                "stack": "proposed gated cross-attention",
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
    print(f"\n[Tokenizer] ALL DONE in {time.time() - t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
