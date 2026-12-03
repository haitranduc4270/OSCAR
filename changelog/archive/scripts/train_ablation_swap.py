"""BRCA matched 5-fold ablation: swap loss and fusion between OSCAR and MoXGATE.

Variants
--------
oscar            cascade+CLS, CE
oscar_focal      cascade+CLS, Focal γ=2
oscar_joint      joint MHA + modality weights, CE
moxgate          joint MHA + modality weights, Focal γ=2
moxgate_ce       joint MHA + modality weights, CE
moxgate_cascade  cascade+CLS (MoXGATE encoders+mod-SA), Focal γ=2
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from models.ablation_swap import MoXGATECascadeModel, OscarJointModel
from models.moxgate import MoXGATEModel
from pathway_data import _read_split_matrix
from train_five_fold import FOLDS, load_fold, summarize
from train_oscar_matched import build_oscar, evaluate as evaluate_model
from train_pathway_tokens import configure_runtime, make_loader, set_seed

VARIANT_ORDER = [
    "oscar",
    "oscar_focal",
    "oscar_joint",
    "moxgate",
    "moxgate_ce",
    "moxgate_cascade",
]


def run_fold(cfg, dims, fold, device, max_epochs: int, build) -> dict:
    seed = int(cfg["train"]["seed"])
    batch_size = int(cfg["train"]["batch_size"])
    lr = float(cfg["train"]["lr"])
    weight_decay = float(cfg["train"]["weight_decay"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]
    from train_five_fold import inner_split

    train_idx, val_idx = inner_split(y_dev, seed)

    def transform_all(fit_idx, parts):
        from sklearn.preprocessing import StandardScaler

        scaled = {}
        for name in ("mRNA", "CNV", "Proteomics"):
            scaler = StandardScaler().fit(fold["dev"][name][fit_idx])
            scaled[name] = {}
            for part, idx in parts.items():
                source = fold["test"][name] if part == "test" else fold["dev"][name][idx]
                scaled[name][part] = scaler.transform(source).astype(np.float32)
        return scaled

    def train_epoch(model, loader, optimizer):
        model.train()
        total = 0.0
        seen = 0
        for mrna, cnv, protein, y in loader:
            batch = {
                "mRNA": mrna.to(device),
                "CNV": cnv.to(device),
                "Proteomics": protein.to(device),
            }
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model._compute_loss(model(batch), y)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * y.shape[0]
            seen += y.shape[0]
        return total / seen

    set_seed(seed)
    scaled = transform_all(train_idx, {"train": train_idx, "val": val_idx})
    train_loader = make_loader(
        scaled["mRNA"]["train"],
        scaled["CNV"]["train"],
        scaled["Proteomics"]["train"],
        y_dev[train_idx],
        batch_size,
        True,
        seed,
    )
    val_loader = make_loader(
        scaled["mRNA"]["val"],
        scaled["CNV"]["val"],
        scaled["Proteomics"]["val"],
        y_dev[val_idx],
        batch_size,
        False,
        seed,
    )
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_epoch, best_f1 = 1, -1.0
    for epoch in range(1, max_epochs + 1):
        train_epoch(model, train_loader, optimizer)
        score = evaluate_model(model, val_loader, device)["f1_macro"]
        if score > best_f1:
            best_f1 = score
            best_epoch = epoch

    set_seed(seed)
    dev_idx = np.arange(len(y_dev))
    scaled = transform_all(dev_idx, {"train": dev_idx, "test": None})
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
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(best_epoch):
        train_epoch(model, train_loader, optimizer)
    return {
        "n_inner_train": int(len(train_idx)),
        "n_inner_val": int(len(val_idx)),
        "n_retrain": int(len(y_dev)),
        "n_test": int(len(y_test)),
        "chosen_epoch": best_epoch,
        "inner_val_f1_macro": best_f1,
        "test": evaluate_model(model, test_loader, device),
    }


def build_variant(name: str, oscar_cfg: dict, moxgate_cfg: dict, dims: dict):
    if name == "oscar":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_focal":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = True
        cfg["model"]["focal_gamma"] = 2.0
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_joint":
        model_cfg = oscar_cfg["model"]
        train_cfg = oscar_cfg["train"]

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
                joint_n_heads=int(moxgate_cfg["model"]["joint_n_heads"]),
                use_focal_loss=False,
                focal_gamma=2.0,
            )

        return factory

    if name == "moxgate":
        cfg = copy.deepcopy(moxgate_cfg)
        cfg["model"]["use_focal_loss"] = True
        return lambda: _build_moxgate(cfg, dims)

    if name == "moxgate_ce":
        cfg = copy.deepcopy(moxgate_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: _build_moxgate(cfg, dims)

    if name == "moxgate_cascade":
        model_cfg = moxgate_cfg["model"]
        train_cfg = moxgate_cfg["train"]
        oscar_model = oscar_cfg["model"]

        def factory():
            return MoXGATECascadeModel(
                input_dims=dims,
                num_classes=int(model_cfg["num_classes"]),
                latent_dim=int(model_cfg["latent_dim"]),
                encoder_hidden_dim=int(model_cfg["hidden_dim"]),
                fusion_hidden=int(model_cfg["fusion_hidden"]),
                dropout=float(model_cfg["dropout"]),
                lr=float(train_cfg["lr"]),
                weight_decay=float(train_cfg["weight_decay"]),
                n_heads=int(model_cfg["n_heads"]),
                n_layers=int(oscar_model["n_layers"]),
                cross_attn_hidden=int(oscar_model["cross_attn_hidden"]),
                gated_fusion_hidden=int(oscar_model["gated_fusion_hidden"]),
                use_original_for_proteomics=bool(oscar_model["use_original_for_proteomics"]),
                use_focal_loss=True,
                focal_gamma=float(model_cfg["focal_gamma"]),
            )

        return factory

    raise ValueError(f"Unknown variant {name}")


def _build_moxgate(cfg: dict, dims: dict) -> MoXGATEModel:
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    return MoXGATEModel(
        input_dims=dims,
        num_classes=int(model_cfg["num_classes"]),
        latent_dim=int(model_cfg["latent_dim"]),
        encoder_hidden_dim=int(model_cfg["hidden_dim"]),
        fusion_hidden=int(model_cfg["fusion_hidden"]),
        dropout=float(model_cfg["dropout"]),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
        n_heads=int(model_cfg["n_heads"]),
        joint_n_heads=int(model_cfg["joint_n_heads"]),
        use_focal_loss=bool(model_cfg["use_focal_loss"]),
        focal_gamma=float(model_cfg["focal_gamma"]),
        modality_balance_weight=float(model_cfg["modality_balance_weight"]),
    )


def format_table(results: dict) -> str:
    oscar_f1 = results["oscar"]["summary"]["f1_macro_mean"]
    lines = [
        "| Variant | Fusion | Loss | Acc (mean ± std) | F1 macro (mean ± std) | ΔF1 vs oscar |",
        "|---------|--------|------|------------------|------------------------|--------------|",
    ]
    meta = {
        "oscar": ("cascade+CLS", "CE"),
        "oscar_focal": ("cascade+CLS", "Focal γ=2"),
        "oscar_joint": ("joint+weights", "CE"),
        "moxgate": ("joint+weights", "Focal γ=2"),
        "moxgate_ce": ("joint+weights", "CE"),
        "moxgate_cascade": ("cascade+CLS", "Focal γ=2"),
    }
    for name in VARIANT_ORDER:
        summary = results[name]["summary"]
        fusion, loss = meta[name]
        acc = f"{summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f}"
        f1 = f"{summary['f1_macro_mean']:.4f} ± {summary['f1_macro_std']:.4f}"
        delta = summary["f1_macro_mean"] - oscar_f1
        lines.append(
            f"| `{name}` | {fusion} | {loss} | {acc} | {f1} | {delta:+.4f} |"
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
        # Hypers / seed / batch from the "home" config of each architecture family.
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
    out_dir = Path("lightning_logs/brca_ablation_swap")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    table_path = out_dir / "table.md"
    with open(table_path, "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    print(f"Saved report to {report_path}", flush=True)
    print(table, flush=True)


if __name__ == "__main__":
    main()
