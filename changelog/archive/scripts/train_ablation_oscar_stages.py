"""BRCA matched 5-fold: ablate OSCAR's two stages vs MoXGATE pooling.

Variants
--------
oscar                 stage1 cascade + stage2 CLS (baseline)
oscar_no_cross        no stage1; encoders → CLS self-attn only
oscar_cascade_mean    stage1 cascade → mean pool (no CLS Transformer)
oscar_cascade_joint   stage1 cascade → joint MHA + modality weights
oscar_joint           no stage1; encoders → joint MHA + modality weights
moxgate               MoXGATE full (joint + modality weights, Focal)
moxgate_cls           MoXGATE encode/joint but CLS Transformer pool (Focal)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
import yaml

from models.ablation_swap import (
    MoXGATEClsPoolModel,
    OscarCascadeJointModel,
    OscarCascadeMeanModel,
    OscarJointModel,
)
from models.moxgate import MoXGATEModel
from pathway_data import _read_split_matrix
from train_ablation_swap import run_fold
from train_five_fold import FOLDS, load_fold, summarize
from train_oscar_matched import build_oscar
from train_pathway_tokens import configure_runtime

VARIANT_ORDER = [
    "oscar",
    "oscar_no_cross",
    "oscar_cascade_mean",
    "oscar_cascade_joint",
    "oscar_joint",
    "moxgate",
    "moxgate_cls",
]

VARIANT_META = {
    "oscar": ("cascade+CLS", "CE", "full OSCAR"),
    "oscar_no_cross": ("CLS only", "CE", "drop stage1"),
    "oscar_cascade_mean": ("cascade+mean", "CE", "drop stage2 Transformer"),
    "oscar_cascade_joint": ("cascade+joint+w", "CE", "stage1 + MoXGATE pool"),
    "oscar_joint": ("joint+weights", "CE", "drop stage1; MoXGATE pool"),
    "moxgate": ("joint+weights", "Focal", "MoXGATE baseline"),
    "moxgate_cls": ("joint+CLS", "Focal", "MoXGATE but CLS pool"),
}


def build_variant(name: str, oscar_cfg: dict, moxgate_cfg: dict, dims: dict):
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    mox_model = moxgate_cfg["model"]
    mox_train = moxgate_cfg["train"]

    if name == "oscar":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_no_cross":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_cross_attention"] = False
        cfg["model"]["use_gated_fusion"] = False
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_cascade_mean":
        def factory():
            return OscarCascadeMeanModel(
                input_dims=dims,
                num_classes=int(model_cfg["num_classes"]),
                latent_dim=int(model_cfg["latent_dim"]),
                encoder_hidden_dim=int(model_cfg["hidden_dim"]),
                fusion_hidden=int(model_cfg["fusion_hidden"]),
                dropout=float(model_cfg["dropout"]),
                lr=float(train_cfg["lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
                cross_attn_hidden=int(model_cfg["cross_attn_hidden"]),
                gated_fusion_hidden=int(model_cfg["gated_fusion_hidden"]),
                use_original_for_proteomics=bool(model_cfg["use_original_for_proteomics"]),
                use_focal_loss=False,
            )
        return factory

    if name == "oscar_cascade_joint":
        def factory():
            return OscarCascadeJointModel(
                input_dims=dims,
                num_classes=int(model_cfg["num_classes"]),
                latent_dim=int(model_cfg["latent_dim"]),
                encoder_hidden_dim=int(model_cfg["hidden_dim"]),
                fusion_hidden=int(model_cfg["fusion_hidden"]),
                dropout=float(model_cfg["dropout"]),
                lr=float(train_cfg["lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
                joint_n_heads=int(mox_model["joint_n_heads"]),
                cross_attn_hidden=int(model_cfg["cross_attn_hidden"]),
                gated_fusion_hidden=int(model_cfg["gated_fusion_hidden"]),
                use_original_for_proteomics=bool(model_cfg["use_original_for_proteomics"]),
                use_focal_loss=False,
            )
        return factory

    if name == "oscar_joint":
        def factory():
            return OscarJointModel(
                input_dims=dims,
                num_classes=int(model_cfg["num_classes"]),
                latent_dim=int(model_cfg["latent_dim"]),
                encoder_hidden_dim=int(model_cfg["hidden_dim"]),
                fusion_hidden=int(model_cfg["fusion_hidden"]),
                dropout=float(model_cfg["dropout"]),
                lr=float(train_cfg["lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
                joint_n_heads=int(mox_model["joint_n_heads"]),
                use_focal_loss=False,
            )
        return factory

    if name == "moxgate":
        cfg = copy.deepcopy(moxgate_cfg)
        cfg["model"]["use_focal_loss"] = True

        def factory():
            return MoXGATEModel(
                input_dims=dims,
                num_classes=int(mox_model["num_classes"]),
                latent_dim=int(mox_model["latent_dim"]),
                encoder_hidden_dim=int(mox_model["hidden_dim"]),
                fusion_hidden=int(mox_model["fusion_hidden"]),
                dropout=float(mox_model["dropout"]),
                lr=float(mox_train["lr"]),
                weight_decay=float(mox_train["weight_decay"]),
                n_heads=int(mox_model["n_heads"]),
                joint_n_heads=int(mox_model["joint_n_heads"]),
                use_focal_loss=True,
                focal_gamma=float(mox_model["focal_gamma"]),
                modality_balance_weight=float(mox_model["modality_balance_weight"]),
            )

        return factory

    if name == "moxgate_cls":
        def factory():
            return MoXGATEClsPoolModel(
                input_dims=dims,
                num_classes=int(mox_model["num_classes"]),
                latent_dim=int(mox_model["latent_dim"]),
                encoder_hidden_dim=int(mox_model["hidden_dim"]),
                fusion_hidden=int(mox_model["fusion_hidden"]),
                dropout=float(mox_model["dropout"]),
                lr=float(mox_train["lr"]),
                weight_decay=float(mox_train["weight_decay"]),
                n_heads=int(mox_model["n_heads"]),
                joint_n_heads=int(mox_model["joint_n_heads"]),
                n_layers=int(model_cfg["n_layers"]),
                use_focal_loss=True,
                focal_gamma=float(mox_model["focal_gamma"]),
            )
        return factory

    raise ValueError(f"Unknown variant {name}")


def format_table(results: dict) -> str:
    oscar_f1 = results["oscar"]["summary"]["f1_macro_mean"]
    lines = [
        "| Variant | Stages | Loss | Acc (mean ± std) | F1 macro (mean ± std) | ΔF1 vs oscar | Note |",
        "|---------|--------|------|------------------|------------------------|--------------|------|",
    ]
    for name in VARIANT_ORDER:
        summary = results[name]["summary"]
        stages, loss, note = VARIANT_META[name]
        acc = f"{summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}"
        f1 = f"{summary['f1_macro_mean']:.4f} ± {summary['f1_macro_std']:.4f}"
        delta = summary["f1_macro_mean"] - oscar_f1
        lines.append(
            f"| `{name}` | {stages} | {loss} | {acc} | {f1} | {delta:+.4f} | {note} |"
        )
    return "\n".join(lines)


def main() -> None:
    oscar_cfg = yaml.safe_load(open("configs/config_self_attn_cross_attn_brca.yaml"))
    moxgate_cfg = yaml.safe_load(open("configs/config_moxgate_brca.yaml"))
    pathway_cfg = yaml.safe_load(open("configs/config_pathway_tokens_brca.yaml"))
    configure_runtime()

    reference = _read_split_matrix(FOLDS / "fold_1", "BRCA_mRNA")
    reference_columns = {
        "mRNA": reference.index,
        "CNV": _read_split_matrix(FOLDS / "fold_1", "BRCA_CNV_1_channel").index,
        "Proteomics": _read_split_matrix(FOLDS / "fold_1", "BRCA_proteomics").index,
    }
    folds = [load_fold(FOLDS / f"fold_{i}", reference_columns) for i in range(1, 6)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = int(pathway_cfg["train"]["max_epochs"])
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    print(f"device={device} dims={dims} max_epochs={max_epochs}", flush=True)

    results = {}
    for name in VARIANT_ORDER:
        build = build_variant(name, oscar_cfg, moxgate_cfg, dims)
        cfg = moxgate_cfg if name.startswith("moxgate") else oscar_cfg
        rows = []
        for fold_id, fold in enumerate(folds, start=1):
            row = run_fold(cfg, dims, fold, device, max_epochs, build)
            row["fold"] = fold_id
            rows.append(row)
            print(
                f"{name} fold {fold_id}: epoch {row['chosen_epoch']} "
                f"test macro-F1 {row['test']['f1_macro']:.4f} "
                f"acc {row['test']['accuracy']:.4f}",
                flush=True,
            )
        results[name] = {"folds": rows, "summary": summarize(rows)}
        summary = results[name]["summary"]
        print(
            f"{name} mean macro-F1 {summary['f1_macro_mean']:.4f} "
            f"+/- {summary['f1_macro_std']:.4f} "
            f"acc {summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}",
            flush=True,
        )

    table = format_table(results)
    report = {
        "protocol": {
            "outer_folds": "csv/processed/BRCA/5-fold",
            "held_out": "each fold validation file",
            "inner_val_fraction": 0.2,
            "inner_seed": 42,
            "max_epochs": max_epochs,
            "selection": "first maximum of inner validation macro-F1",
            "retrain": "all samples in the fold training file",
            "variants": VARIANT_ORDER,
        },
        "models": results,
        "table_markdown": table,
    }
    out_dir = Path("lightning_logs/brca_ablation_oscar_stages")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(out_dir / "table.md", "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    print(f"Saved report to {report_path}", flush=True)
    print(table, flush=True)


if __name__ == "__main__":
    main()
