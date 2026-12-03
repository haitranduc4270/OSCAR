"""Exp 8 (1x128): Softmax alternatives (Sigmoid, Sparsemax, Sinkhorn, Linear ELU+1)
on single-token TokenOSCAR (OmicToTokens, num_tokens=1, token_dim=128).

Verifies mathematical degeneracy at T_q = T_k = 1 (where softmax, sparsemax,
sinkhorn, and linear_elu collapse to constant weight 1.0, while sigmoid remains
a data-dependent scalar gate in (0, 1) per head) and evaluates all 5 variants
under the exact matched nested 5-fold CV protocol across BRCA, LUNG, COADREAD.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenCrossAttention, TokenOSCARModel, _sinkhorn, _sparsemax
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp8_1x128_softmax"
RESULTS_PATH = OUT_DIR / "results.json"

VARIANTS = {
    "attn_softmax": {"attn_type": "softmax"},
    "attn_sigmoid": {"attn_type": "sigmoid"},
    "attn_sparsemax": {"attn_type": "sparsemax"},
    "attn_sinkhorn": {"attn_type": "sinkhorn"},
    "attn_linear_elu": {"attn_type": "linear_elu"},
}


def run_t1_degeneracy_sanity_check() -> dict[str, dict]:
    """Verify mathematically and empirically which attn_types degenerate at T=1."""
    torch.manual_seed(0)
    B, T, M, H = 8, 1, 128, 4
    D = M // H
    q1 = torch.randn(B, T, M)
    q2 = torch.randn(B, T, M)  # different query, same key_value
    kv = torch.randn(B, T, M)

    report: dict[str, dict] = {}
    for vname, vcfg in VARIANTS.items():
        atype = vcfg["attn_type"]
        mod = TokenCrossAttention(embed_dim=M, num_heads=H, dropout=0.0, attn_type=atype)
        mod.eval()
        with torch.no_grad():
            qn1 = mod.norm_q(q1)
            qn2 = mod.norm_q(q2)
            kvn = mod.norm_kv(kv)
            if atype == "softmax":
                out1, w1 = mod.attn(qn1, kvn, kvn, need_weights=True, average_attn_weights=False)
                out2, _ = mod.attn(qn2, kvn, kvn, need_weights=True, average_attn_weights=False)
                w_min, w_max = float(w1.min()), float(w1.max())
            else:
                out1 = mod._custom_attn(qn1, kvn)
                out2 = mod._custom_attn(qn2, kvn)
                qh = mod.q_proj(qn1).view(B, T, H, D).transpose(1, 2)
                kh = mod.k_proj(kvn).view(B, T, H, D).transpose(1, 2)
                if atype == "linear_elu":
                    qf = F.elu(qh) + 1.0
                    kf = F.elu(kh) + 1.0
                    eff_w = (qf * kf).sum(dim=-1, keepdim=True) / (qf * kf).sum(dim=-1, keepdim=True).clamp_min(1e-6)
                else:
                    scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(D)
                    if atype == "sigmoid":
                        eff_w = torch.sigmoid(scores - math.log(float(T)))
                    elif atype == "sparsemax":
                        eff_w = _sparsemax(scores, dim=-1)
                    elif atype == "sinkhorn":
                        eff_w = _sinkhorn(scores, n_iters=5)
                w_min, w_max = float(eff_w.min()), float(eff_w.max())

            max_q_diff = float((out1 - out2).abs().max())
            degenerate = max_q_diff < 1e-5
            report[vname] = {
                "weight_min": w_min,
                "weight_max": w_max,
                "max_output_diff_when_q_changes": max_q_diff,
                "degenerate_at_T1": degenerate,
            }
            print(
                f"[Sanity T=1 | {vname:15s}] weight=[{w_min:.4f}, {w_max:.4f}] "
                f"max|out(q1)-out(q2)|={max_q_diff:.2e} degenerate={degenerate}",
                flush=True,
            )
    return report


def build_1x128_variant(oscar_cfg: dict, dims: dict[str, int], vcfg: dict) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=1,
        token_dim=128,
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
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        attn_type=str(vcfg["attn_type"]),
        token_layernorm=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir
    results_path = out_dir / "results.json"

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sanity = run_t1_degeneracy_sanity_check()

    if results_path.exists():
        results = json.loads(results_path.read_text())
    else:
        results = {}
    results["_sanity_check_T1"] = sanity
    results_path.write_text(json.dumps(results, indent=2))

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
        results.setdefault(cohort, {})

        for vname, vcfg in VARIANTS.items():
            if vname in results[cohort] and len(results[cohort][vname].get("folds", [])) == 5:
                s = results[cohort][vname]["summary"]
                print(
                    f"[Exp8-1x128 {cohort} {vname}] CACHED "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                    flush=True,
                )
                continue

            probe = build_1x128_variant(oscar_cfg, dims, vcfg)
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
                    build=lambda vc=vcfg: build_1x128_variant(oscar_cfg, dims, vc),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            results[cohort][vname] = {"params_total": params, "summary": s, "folds": rows}
            results_path.write_text(json.dumps(results, indent=2))
            print(
                f"[Exp8-1x128 {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    print(f"[Exp8-1x128] Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
