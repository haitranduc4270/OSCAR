"""Exp 7a remaster on NoSA (cross + gate, no self-attention).

Retrain BRCA 5 folds of dense TokenOSCAR ``no_self_attn`` to the chosen epochs
from ``docs/ablation_study/results.json``, save checkpoints, then audit token
diversity + cross-attention entropy (same metrics as Exp 7a on SA).

Usage:
  uv run python experiments/run_exp7a_nosa_entropy.py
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
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    make_loader,
    run_epoch,
    set_seed,
)
from train.token_oscar_ablation import VARIANTS, build_variant
from train_token_oscar_matched import COHORTS, _stems, load_fold

ABLATION_RESULTS = ROOT / "docs/ablation_study/results.json"
SA_ENTROPY = ROOT / "experiments/defense_followup/exp7_omictotokens/exp7a_token_entropy.json"
OUT_DIR = ROOT / "experiments/defense_followup/exp7a_nosa_entropy"
CKPT_DIR = OUT_DIR / "ckpts"
VARIANT_KEY = "no_self_attn"


def effective_rank(mat: np.ndarray) -> float:
    s = np.linalg.svd(mat, compute_uv=False)
    s = s[s > 1e-12]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def _chosen_epochs() -> list[int]:
    payload = json.loads(ABLATION_RESULTS.read_text())
    folds = payload["variants"][VARIANT_KEY]["BRCA"]["folds"]
    by_fold = {int(row["fold"]): int(row["chosen_epoch"]) for row in folds}
    return [by_fold[i] for i in range(1, 6)]


def retrain_fold(
    oscar_cfg: dict,
    dims: dict[str, int],
    fold: dict,
    device: torch.device,
    chosen_epoch: int,
    vspec: dict,
) -> tuple[TokenOSCARModel, dict]:
    seed = int(oscar_cfg["train"]["seed"])
    batch_size = int(oscar_cfg["train"]["batch_size"])
    lr = float(oscar_cfg["train"]["lr"])
    weight_decay = float(oscar_cfg["train"]["weight_decay"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]

    set_seed(seed)
    scaled: dict[str, dict[str, np.ndarray]] = {}
    for name in ("mRNA", "CNV", "Proteomics"):
        scaler = StandardScaler().fit(fold["dev"][name])
        scaled[name] = {
            "train": scaler.transform(fold["dev"][name]).astype(np.float32),
            "test": scaler.transform(fold["test"][name]).astype(np.float32),
        }
    train_loader = make_loader(
        scaled["mRNA"]["train"],
        scaled["CNV"]["train"],
        scaled["Proteomics"]["train"],
        y_dev,
        batch_size,
        True,
        seed,
    )
    test_loader = make_loader(
        scaled["mRNA"]["test"],
        scaled["CNV"]["test"],
        scaled["Proteomics"]["test"],
        y_test,
        batch_size,
        False,
        seed,
    )

    model = build_variant(oscar_cfg, dims, vspec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(chosen_epoch):
        run_epoch(model, train_loader, optimizer, device)
    test_metrics = evaluate(model, test_loader, device)
    return model, test_metrics


@torch.no_grad()
def audit_fold(model: TokenOSCARModel, x_test: dict[str, torch.Tensor], device: torch.device) -> dict:
    omics = ("mRNA", "CNV", "Proteomics")
    tokens = {o: model.encoders[o](x_test[o]) for o in omics}

    token_div = {}
    for o in omics:
        z = tokens[o]
        z_norm = F.normalize(z, p=2, dim=-1)
        sim = torch.bmm(z_norm, z_norm.transpose(1, 2))
        T = sim.shape[1]
        mask = ~torch.eye(T, dtype=torch.bool, device=device)
        off_diag = sim[:, mask]
        z_np = z.cpu().numpy()
        eranks = [effective_rank(z_np[i]) for i in range(z_np.shape[0])]
        token_div[o] = {
            "off_diag_cos_mean": float(off_diag.mean().item()),
            "off_diag_abs_cos_mean": float(off_diag.abs().mean().item()),
            "effective_rank_mean_of_32": float(np.mean(eranks)),
        }

    max_ent = math.log(256.0)
    # Bio default (cross_edges=None) uses named modules; explicit cross_edges uses ModuleList.
    if model.cross_edges is not None:
        edge_to_layer = {edge: model.cross_layers[i] for i, edge in enumerate(model.cross_edges)}
    else:
        edge_to_layer = {
            ("CNV", "mRNA"): model.cross_cnv_to_mrna,
            ("mRNA", "Proteomics"): model.cross_mrna_to_prot,
        }
    attn = {}
    for key, edge, q_tok, kv_tok in [
        ("CNV_to_mRNA", ("CNV", "mRNA"), tokens["mRNA"], tokens["CNV"]),
        ("mRNA_to_Prot", ("mRNA", "Proteomics"), tokens["Proteomics"], tokens["mRNA"]),
    ]:
        layer = edge_to_layer[edge]
        q = layer.norm_q(q_tok)
        kv = layer.norm_kv(kv_tok)
        if layer.attn_type != "softmax":
            raise RuntimeError(f"Expected softmax MultiheadAttention, got {layer.attn_type}")
        _, weights = layer.attn(q, kv, kv, need_weights=True, average_attn_weights=False)
        w = weights.clamp_min(1e-12)
        ent = -(w * w.log()).sum(dim=-1) / max_ent
        attn[key] = {
            "normalized_entropy": float(ent.mean().item()),
            "max_attn_weight": float(w.max(dim=-1).values.mean().item()),
            "inter_patient_weight_std": float(w.std(dim=0).mean().item()),
        }
    return {"token_diversity": token_div, "cross_attention": attn}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing ckpts only (fail if missing)")
    parser.add_argument("--force-retrain", action="store_true", help="Ignore existing ckpts and retrain")
    args = parser.parse_args()
    out_dir = args.out_dir
    ckpt_dir = out_dir / "ckpts"

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp7a-NoSA] device={device}", flush=True)

    spec = COHORTS["BRCA"]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    vspec = VARIANTS[VARIANT_KEY]
    epochs = _chosen_epochs()
    print(f"[Exp7a-NoSA] chosen_epochs={epochs}", flush=True)

    fold_rows = []
    token_acc = {o: {"cos": [], "abs": [], "erank": []} for o in ("mRNA", "CNV", "Proteomics")}
    attn_acc = {
        "CNV_to_mRNA": {"ent": [], "maxw": [], "std": []},
        "mRNA_to_Prot": {"ent": [], "maxw": [], "std": []},
    }

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {name: fold["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
        ckpt_path = ckpt_dir / f"fold_{fold_id}.pt"
        chosen = epochs[fold_id - 1]

        reuse = ckpt_path.exists() and not args.force_retrain
        if args.skip_train and not ckpt_path.exists():
            raise FileNotFoundError(f"Missing ckpt for --skip-train: {ckpt_path}")
        if reuse:
            # Resume: reuse fold ckpts already on disk (CPU runs are long).
            model = build_variant(oscar_cfg, dims, vspec).to(device)
            blob = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(blob["state_dict"])
            test_metrics = blob.get("test", {})
            print(
                f"[Exp7a-NoSA fold {fold_id}] loaded ckpt epoch={blob.get('chosen_epoch', chosen)} "
                f"F1={100 * float(test_metrics.get('f1_macro', float('nan'))):.2f}%",
                flush=True,
            )
        else:
            print(f"[Exp7a-NoSA fold {fold_id}] retrain epoch={chosen} ...", flush=True)
            model, test_metrics = retrain_fold(oscar_cfg, dims, fold, device, chosen, vspec)
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "chosen_epoch": chosen,
                    "test": test_metrics,
                    "variant": VARIANT_KEY,
                    "use_self_attention": False,
                },
                ckpt_path,
            )
            print(
                f"[Exp7a-NoSA fold {fold_id}] F1={100 * test_metrics['f1_macro']:.2f}% "
                f"Acc={100 * test_metrics['accuracy']:.2f}% -> {ckpt_path}",
                flush=True,
            )

        model.eval()
        x_test = {}
        for name in ("mRNA", "CNV", "Proteomics"):
            scaler = StandardScaler().fit(fold["dev"][name])
            x_test[name] = torch.from_numpy(
                scaler.transform(fold["test"][name]).astype(np.float32)
            ).to(device)
        stats = audit_fold(model, x_test, device)

        for o, td in stats["token_diversity"].items():
            token_acc[o]["cos"].append(td["off_diag_cos_mean"])
            token_acc[o]["abs"].append(td["off_diag_abs_cos_mean"])
            token_acc[o]["erank"].append(td["effective_rank_mean_of_32"])
        for key, ad in stats["cross_attention"].items():
            attn_acc[key]["ent"].append(ad["normalized_entropy"])
            attn_acc[key]["maxw"].append(ad["max_attn_weight"])
            attn_acc[key]["std"].append(ad["inter_patient_weight_std"])

        fold_rows.append(
            {
                "fold": fold_id,
                "chosen_epoch": chosen,
                "test": test_metrics,
                "audit": stats,
            }
        )

    summary = {
        "protocol": {
            "cohort": "BRCA",
            "variant": VARIANT_KEY,
            "stack": "OmicToTokens 256x32, cross+gate, use_self_attention=False",
            "chosen_epochs_source": str(ABLATION_RESULTS.relative_to(ROOT)),
            "chosen_epochs": epochs,
            "device": str(device),
        },
        "retrain_summary": {
            "f1_macro_mean": float(np.mean([r["test"]["f1_macro"] for r in fold_rows])),
            "f1_macro_std": float(np.std([r["test"]["f1_macro"] for r in fold_rows])),
            "accuracy_mean": float(np.mean([r["test"]["accuracy"] for r in fold_rows])),
            "accuracy_std": float(np.std([r["test"]["accuracy"] for r in fold_rows])),
        },
        "token_diversity_by_omic": {
            o: {
                "off_diag_cos_mean": float(np.mean(v["cos"])),
                "off_diag_abs_cos_mean": float(np.mean(v["abs"])),
                "effective_rank_mean_of_32": float(np.mean(v["erank"])),
            }
            for o, v in token_acc.items()
        },
        "cross_attention_entropy": {
            k: {
                "normalized_entropy_mean": float(np.mean(v["ent"])),
                "normalized_entropy_std": float(np.std(v["ent"])),
                "max_attn_weight_mean": float(np.mean(v["maxw"])),
                "uniform_baseline_weight": 1.0 / 256.0,
                "inter_patient_weight_std": float(np.mean(v["std"])),
            }
            for k, v in attn_acc.items()
        },
        "folds": fold_rows,
    }

    if SA_ENTROPY.exists():
        sa = json.loads(SA_ENTROPY.read_text())
        summary["vs_sa_exp7a"] = {
            "sa_source": str(SA_ENTROPY.relative_to(ROOT)),
            "note": "SA Exp7a used token_oscar_biomarker ckpts (full self-attn).",
            "delta_normalized_entropy": {
                k: float(
                    summary["cross_attention_entropy"][k]["normalized_entropy_mean"]
                    - sa["cross_attention_entropy"][k]["normalized_entropy_mean"]
                )
                for k in ("CNV_to_mRNA", "mRNA_to_Prot")
            },
            "sa_cross_attention_entropy": sa["cross_attention_entropy"],
        }

    out_json = out_dir / "exp7a_nosa_token_entropy.json"
    out_json.write_text(json.dumps(summary, indent=2))

    md_lines = [
        "# Exp 7a remaster — NoSA cross-attention entropy (BRCA)",
        "",
        "Stack: `OmicToTokens 256×32`, ordered cross+gate, "
        "`use_self_attention=False` / `use_self_gate=False` / `use_pos_embed=False`.",
        "",
        f"Retrain to ablation `no_self_attn` chosen epochs: `{epochs}`.",
        "",
        f"Retrain F1: **{100 * summary['retrain_summary']['f1_macro_mean']:.2f} ± "
        f"{100 * summary['retrain_summary']['f1_macro_std']:.2f}%** "
        f"(ablation reference 88.71 ± 1.83%).",
        "",
        "## Cross-attention normalized entropy ($H(A)/\\log 256$)",
        "",
        "| Edge | NoSA (this run) | SA Exp7a | Δ (NoSA − SA) |",
        "|---|---:|---:|---:|",
    ]
    sa_block = summary.get("vs_sa_exp7a", {}).get("sa_cross_attention_entropy", {})
    for key, label in [("CNV_to_mRNA", "CNV → mRNA"), ("mRNA_to_Prot", "mRNA → Proteomics")]:
        nosa = summary["cross_attention_entropy"][key]
        sa_val = sa_block.get(key, {}).get("normalized_entropy_mean")
        delta = summary.get("vs_sa_exp7a", {}).get("delta_normalized_entropy", {}).get(key)
        sa_cell = f"{sa_val:.4f}" if sa_val is not None else "—"
        delta_cell = f"{delta:+.4f}" if delta is not None else "—"
        md_lines.append(
            f"| {label} | **{nosa['normalized_entropy_mean']:.4f} ± "
            f"{nosa['normalized_entropy_std']:.4f}** | {sa_cell} | {delta_cell} |"
        )
    md_lines.extend(
        [
            "",
            f"Raw JSON: `{out_json.relative_to(ROOT)}`",
            f"Checkpoints: `{ckpt_dir.relative_to(ROOT)}`",
            "",
        ]
    )
    out_md = out_dir / "summary.md"
    out_md.write_text("\n".join(md_lines) + "\n")
    print(out_md.read_text(), flush=True)
    print(f"[Exp7a-NoSA] wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
