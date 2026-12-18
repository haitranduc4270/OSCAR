"""Direct single-Linear reduction (MoXGATE-style, no d_mid) on the proposed NoSA stack.

Each omic: x (B, D) -> nn.Linear(D, M) -> 1 token of width M. Fusion identical to
the NoSA ablation: Bio two-edge cross-attention + gate, no self-attention,
no self-gate, no pos-embed. Protocol: matched nested 5-fold, seed 42, 120 epochs.

Usage:
  OSCAR_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    .venv/bin/python experiments/run_linear_direct_nosa.py --dims 128,256,512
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

OUT_DIR = ROOT / "experiments/linear_direct_nosa"


def build(oscar_cfg: dict, dims: dict[str, int], m: int) -> TokenOSCARModel:
    mc, tc = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(mc["num_classes"]),
        num_tokens=1,
        token_dim=m,
        n_heads=4,
        n_layers=int(mc["n_layers"]),
        fusion_hidden=int(mc["fusion_hidden"]),
        dropout=float(mc["dropout"]),
        lr=float(tc["lr"]),
        weight_decay=float(tc["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=bool(mc["use_original_for_proteomics"]),
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
        cross_order=("CNV", "mRNA", "Proteomics"),
        encoder_type="linear",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", default="128,256,512")
    ap.add_argument("--cohort", default="all")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ms = [int(x) for x in args.dims.split(",")]
    cohorts = ["BRCA", "LUNG", "COADREAD"] if args.cohort == "all" else [c.strip().upper() for c in args.cohort.split(",")]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    results = json.loads(out_path.read_text()) if out_path.is_file() else {}

    for cohort in cohorts:
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in ("mRNA", "CNV", "Proteomics")}
        folds = [load_fold(folds_dir / f"fold_{i}", ref, spec["prefix"]) for i in range(1, 6)]
        dims = {n: folds[0]["dev"][n].shape[1] for n in ("mRNA", "CNV", "Proteomics")}
        results.setdefault(cohort, {})
        for m in ms:
            key = f"linear_1x{m}"
            if key in results[cohort]:
                print(f"[SKIP {key} {cohort}]", flush=True)
                continue
            probe = build(oscar_cfg, dims, m)
            params = sum(p.numel() for p in probe.parameters())
            del probe
            print(f"\n=== {key} {cohort} params={params:,} dims={dims} ===", flush=True)
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg, dims, fold, device, MATCHED_MAX_EPOCHS,
                    build=lambda: build(oscar_cfg, dims, m),
                )
                row["fold"] = fid
                rows.append(row)
                print(f"  fold {fid}: ep={row['chosen_epoch']} F1={100*row['test']['f1_macro']:.2f} "
                      f"acc={100*row['test']['accuracy']:.2f}", flush=True)
            s = summarize(rows)
            results[cohort][key] = {"params_total": params, "summary": s, "folds": rows}
            out_path.write_text(json.dumps(results, indent=2))
            print(f"[DONE {key} {cohort}] params={params:,} F1={100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f} "
                  f"Acc={100*s['accuracy_mean']:.2f}±{100*s['accuracy_std']:.2f}", flush=True)


if __name__ == "__main__":
    main()
