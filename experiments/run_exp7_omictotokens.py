"""Exp 7: OmicToTokens Deep-Dive (Addressing Q1).
  7a: Token diversity (pairwise cosine similarity, effective rank) and cross-attention
      entropy audit on the 5 saved BRCA checkpoints (zero retraining).
  7b: Asymmetric RPPA token counts (T_P in {16, 32, 64}, T_G = T_T = 256) across 3 cohorts.
  7c: OmicToTokens (factorized bottleneck) vs FeatureChunkToTokens (ViT-style) across 3 cohorts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, build_token_oscar, load_fold

CKPT_DIR = ROOT / "lightning_logs/token_oscar_biomarker"
OUT_DIR = ROOT / "experiments/defense_followup/exp7_omictotokens"


def effective_rank(mat: np.ndarray) -> float:
    """Roy & Vetterli (2007) effective rank = exp(Shannon entropy of normalized singular values)."""
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


@torch.no_grad()
def run_7a(ckpt_dir: Path = CKPT_DIR, out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = COHORTS["BRCA"]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    omics = ("mRNA", "CNV", "Proteomics")

    token_stats = {o: {"cos_mean": [], "cos_abs_mean": [], "eff_rank": []} for o in omics}
    attn_stats = {
        "CNV_to_mRNA": {"norm_entropy": [], "max_weight": [], "inter_patient_std": []},
        "mRNA_to_Prot": {"norm_entropy": [], "max_weight": [], "inter_patient_std": []},
    }

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {name: fold["dev"][name].shape[1] for name in omics}
        x_test = {}
        for name in omics:
            scaler = StandardScaler().fit(fold["dev"][name])
            x_test[name] = torch.from_numpy(
                scaler.transform(fold["test"][name]).astype(np.float32)
            ).to(device)

        model = build_token_oscar(oscar_cfg, dims, 256, 32, 256, 4).to(device)
        ckpt = torch.load(ckpt_dir / f"fold_{fold_id}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # 1. Token diversity & effective rank
        tokens = {o: model.encoders[o](x_test[o]) for o in omics}  # (B, 256, 32)
        for o in omics:
            z = tokens[o]
            z_norm = F.normalize(z, p=2, dim=-1)
            sim = torch.bmm(z_norm, z_norm.transpose(1, 2))  # (B, 256, 256)
            T = sim.shape[1]
            mask = ~torch.eye(T, dtype=torch.bool, device=device)
            off_diag = sim[:, mask]
            token_stats[o]["cos_mean"].append(float(off_diag.mean().item()))
            token_stats[o]["cos_abs_mean"].append(float(off_diag.abs().mean().item()))
            # Effective rank of (256, 32) averaged over patients (bounded by min(256, 32)=32)
            z_np = z.cpu().numpy()
            eranks = [effective_rank(z_np[i]) for i in range(z_np.shape[0])]
            token_stats[o]["eff_rank"].append(float(np.mean(eranks)))

        # 2. Cross-attention entropy (per head, averaged)
        max_ent = math.log(256.0)
        edge_to_layer = {edge: model.cross_layers[i] for i, edge in enumerate(model.cross_edges)}
        for key, layer, q_tok, kv_tok in [
            ("CNV_to_mRNA", edge_to_layer[("CNV", "mRNA")], tokens["mRNA"], tokens["CNV"]),
            ("mRNA_to_Prot", edge_to_layer[("mRNA", "Proteomics")], tokens["Proteomics"], tokens["mRNA"]),
        ]:
            q = layer.norm_q(q_tok)
            kv = layer.norm_kv(kv_tok)
            _, weights = layer.attn(q, kv, kv, need_weights=True, average_attn_weights=False)
            # weights: (B, n_heads, T_q, T_kv)
            w = weights.clamp_min(1e-12)
            ent = -(w * w.log()).sum(dim=-1) / max_ent  # normalized in [0, 1]
            attn_stats[key]["norm_entropy"].append(float(ent.mean().item()))
            attn_stats[key]["max_weight"].append(float(w.max(dim=-1).values.mean().item()))
            attn_stats[key]["inter_patient_std"].append(float(w.std(dim=0).mean().item()))

    summary = {
        "token_diversity_by_omic": {
            o: {
                "off_diag_cos_mean": float(np.mean(v["cos_mean"])),
                "off_diag_abs_cos_mean": float(np.mean(v["cos_abs_mean"])),
                "effective_rank_mean_of_32": float(np.mean(v["eff_rank"])),
            }
            for o, v in token_stats.items()
        },
        "cross_attention_entropy": {
            k: {
                "normalized_entropy_mean": float(np.mean(v["norm_entropy"])),
                "normalized_entropy_std": float(np.std(v["norm_entropy"])),
                "max_attn_weight_mean": float(np.mean(v["max_weight"])),
                "uniform_baseline_weight": 1.0 / 256.0,
                "inter_patient_weight_std": float(np.mean(v["inter_patient_std"])),
            }
            for k, v in attn_stats.items()
        },
    }
    (out_dir / "exp7a_token_entropy.json").write_text(json.dumps(summary, indent=2))
    print("[Exp7a]", json.dumps(summary, indent=2), flush=True)
    return summary


def build_exp7_variant(oscar_cfg: dict, dims: dict[str, int], vcfg: dict) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        num_tokens=int(vcfg.get("num_tokens", 256)),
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
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        num_tokens_per_omic=vcfg.get("num_tokens_per_omic"),
        encoder_type=vcfg.get("encoder_type", "factorized"),
    )


def run_7bc(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = {
        "asym_RPPA_16": {
            "num_tokens": 256,
            "num_tokens_per_omic": {"CNV": 256, "mRNA": 256, "Proteomics": 16},
            "encoder_type": "factorized",
        },
        "asym_RPPA_32": {
            "num_tokens": 256,
            "num_tokens_per_omic": {"CNV": 256, "mRNA": 256, "Proteomics": 32},
            "encoder_type": "factorized",
        },
        "asym_RPPA_64": {
            "num_tokens": 256,
            "num_tokens_per_omic": {"CNV": 256, "mRNA": 256, "Proteomics": 64},
            "encoder_type": "factorized",
        },
        "feature_chunk_256x32": {
            "num_tokens": 256,
            "num_tokens_per_omic": None,
            "encoder_type": "chunk",
        },
        "feature_chunk_64x32": {
            "num_tokens": 64,
            "num_tokens_per_omic": None,
            "encoder_type": "chunk",
        },
    }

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

        for vname, vcfg in variants.items():
            probe = build_exp7_variant(oscar_cfg, dims, vcfg)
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
                    build=lambda vc=vcfg: build_exp7_variant(oscar_cfg, dims, vc),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            results[cohort][vname] = {"params_total": params, "summary": s, "folds": rows}
            print(
                f"[Exp7 {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    (out_dir / "exp7bc_results.json").write_text(json.dumps(results, indent=2))
    print(f"[Exp7bc] Saved results to {out_dir / 'exp7bc_results.json'}", flush=True)
    return results


def main() -> None:
    configure_runtime()
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("7a", "7bc", "all"), default="all")
    parser.add_argument("--ckpt-dir", type=Path, default=CKPT_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.part in ("7a", "all"):
        run_7a(ckpt_dir=args.ckpt_dir, out_dir=args.out_dir)
    if args.part in ("7bc", "all"):
        run_7bc(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
