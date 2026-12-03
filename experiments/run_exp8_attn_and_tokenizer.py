"""Exp 8: Softmax alternatives (Sigmoid, Sparsemax, Linear ELU+1, Sinkhorn) in
TokenCrossAttention and OmicToTokens refinements (post-reshape LayerNorm, d_mid=512).
All run under the exact matched nested 5-fold protocol across BRCA, LUNG, COADREAD.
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

OUT_DIR = ROOT / "experiments/defense_followup/exp8_attn_tokenizer"

VARIANTS = {
    "attn_sigmoid": {"attn_type": "sigmoid", "d_mid": 256, "token_layernorm": False},
    "attn_sparsemax": {"attn_type": "sparsemax", "d_mid": 256, "token_layernorm": False},
    "attn_linear_elu": {"attn_type": "linear_elu", "d_mid": 256, "token_layernorm": False},
    "attn_sinkhorn": {"attn_type": "sinkhorn", "d_mid": 256, "token_layernorm": False},
    "tok_layernorm": {"attn_type": "softmax", "d_mid": 256, "token_layernorm": True},
    "tok_dmid512": {"attn_type": "softmax", "d_mid": 512, "token_layernorm": False},
}


def build_exp8_variant(oscar_cfg: dict, dims: dict[str, int], vcfg: dict) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=int(vcfg["d_mid"]),
        n_heads=4,
        n_layers=int(model_cfg["n_layers"]),
        fusion_hidden=int(model_cfg["fusion_hidden"]),
        dropout=float(model_cfg["dropout"]),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        attn_type=str(vcfg["attn_type"]),
        token_layernorm=bool(vcfg["token_layernorm"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, dict] = {}
    for cohort in ("BRCA", "LUNG", "COADREAD"):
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
        results[cohort] = {}

        for vname, vcfg in VARIANTS.items():
            probe = build_exp8_variant(oscar_cfg, dims, vcfg)
            params = sum(p.numel() for p in probe.parameters())
            del probe
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg: build_exp8_variant(oscar_cfg, dims, vc),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            results[cohort][vname] = {"params_total": params, "summary": s, "folds": rows}
            print(
                f"[Exp8 {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    (out_dir / "exp8_results.json").write_text(json.dumps(results, indent=2))
    print(f"[Exp8] Saved results to {out_dir / 'exp8_results.json'}", flush=True)


if __name__ == "__main__":
    main()
