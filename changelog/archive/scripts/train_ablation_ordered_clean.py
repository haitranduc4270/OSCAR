"""BRCA matched 5-fold: clean fusion + soft biological order.

Baselines: oscar, modsa_symmetric (= MoXGATE trunk w/ CE), moxgate
Order variants: ordered_bias, soft_gate, causal
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from models.moxgate import MoXGATEModel
from models.ordered_clean_fusion import OrderedCleanFusionModel
from pathway_data import _read_split_matrix
from train_ablation_swap import run_fold
from train_five_fold import FOLDS, load_fold, summarize
from train_oscar_matched import build_oscar
from train_pathway_tokens import configure_runtime

VARIANT_ORDER = [
    "oscar",
    "modsa_symmetric",
    "ordered_bias",
    "soft_gate",
    "causal",
    "moxgate",
]

VARIANT_META = {
    "oscar": ("cascade+CLS", "CE", "old OSCAR"),
    "modsa_symmetric": ("modSA+joint+w", "CE", "clean baseline"),
    "ordered_bias": ("modSA+joint+ordered bias", "CE", "soft prior in attn"),
    "soft_gate": ("modSA+α·ordered residual+joint", "CE", "learnable α"),
    "causal": ("modSA+causal joint+w", "CE", "hard bio mask"),
    "moxgate": ("modSA+joint+w", "Focal", "MoXGATE ceiling"),
}


def build_variant(name: str, oscar_cfg: dict, moxgate_cfg: dict, dims: dict):
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    mm = moxgate_cfg["model"]
    mt = moxgate_cfg["train"]

    clean_kwargs = dict(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        latent_dim=int(m["latent_dim"]),
        encoder_hidden_dim=int(m["hidden_dim"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        n_heads=int(m["n_heads"]),
        joint_n_heads=int(mm["joint_n_heads"]),
        use_focal_loss=False,
    )

    if name == "oscar":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "modsa_symmetric":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="symmetric")

    if name == "ordered_bias":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="ordered_bias")

    if name == "soft_gate":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="soft_gate")

    if name == "causal":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="causal")

    if name == "moxgate":
        return lambda: MoXGATEModel(
            input_dims=dims,
            num_classes=int(mm["num_classes"]),
            latent_dim=int(mm["latent_dim"]),
            encoder_hidden_dim=int(mm["hidden_dim"]),
            fusion_hidden=int(mm["fusion_hidden"]),
            dropout=float(mm["dropout"]),
            lr=float(mt["lr"]),
            weight_decay=float(mt["weight_decay"]),
            n_heads=int(mm["n_heads"]),
            joint_n_heads=int(mm["joint_n_heads"]),
            use_focal_loss=True,
            focal_gamma=float(mm["focal_gamma"]),
            modality_balance_weight=float(mm["modality_balance_weight"]),
        )

    raise ValueError(name)


def run_fold_with_alpha(cfg, dims, fold, device, max_epochs, build) -> dict:
    """Same as run_fold, but also returns soft-gate alpha from the retrained model."""
    seed = int(cfg["train"]["seed"])
    batch_size = int(cfg["train"]["batch_size"])
    lr = float(cfg["train"]["lr"])
    weight_decay = float(cfg["train"]["weight_decay"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]
    from train_five_fold import inner_split
    from train_oscar_matched import evaluate as evaluate_model
    from train_pathway_tokens import make_loader, set_seed
    from sklearn.preprocessing import StandardScaler

    train_idx, val_idx = inner_split(y_dev, seed)

    def transform_all(fit_idx, parts):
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
        scaled["mRNA"]["train"], scaled["CNV"]["train"], scaled["Proteomics"]["train"],
        y_dev[train_idx], batch_size, True, seed,
    )
    val_loader = make_loader(
        scaled["mRNA"]["val"], scaled["CNV"]["val"], scaled["Proteomics"]["val"],
        y_dev[val_idx], batch_size, False, seed,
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
        scaled["mRNA"]["train"], scaled["CNV"]["train"], scaled["Proteomics"]["train"],
        y_dev, batch_size, True, seed,
    )
    test_loader = make_loader(
        scaled["mRNA"]["test"], scaled["CNV"]["test"], scaled["Proteomics"]["test"],
        y_test, batch_size, False, seed,
    )
    model = build().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(best_epoch):
        train_epoch(model, train_loader, optimizer)
    row = {
        "n_inner_train": int(len(train_idx)),
        "n_inner_val": int(len(val_idx)),
        "n_retrain": int(len(y_dev)),
        "n_test": int(len(y_test)),
        "chosen_epoch": best_epoch,
        "inner_val_f1_macro": best_f1,
        "test": evaluate_model(model, test_loader, device),
    }
    if hasattr(model, "order_alpha"):
        alpha = model.order_alpha()
        if alpha is not None:
            row["order_alpha"] = alpha
    if hasattr(model, "fusion") and hasattr(model.fusion, "attn_bias"):
        row["attn_bias"] = model.fusion.attn_bias.detach().cpu().tolist()
    return row


def format_table(results: dict) -> str:
    base = results["modsa_symmetric"]["summary"]["f1_macro_mean"]
    oscar_f1 = results["oscar"]["summary"]["f1_macro_mean"]
    lines = [
        "| Variant | Design | Acc | F1 macro | ΔF1 vs clean | ΔF1 vs oscar | note |",
        "|---------|--------|-----|----------|--------------|--------------|------|",
    ]
    for name in VARIANT_ORDER:
        s = results[name]["summary"]
        design, loss, note = VARIANT_META[name]
        extra = ""
        if "order_alpha_mean" in s:
            extra = f"; α={s['order_alpha_mean']:.3f}"
        acc = f"{s['accuracy_mean']:.4f}±{s['accuracy_std']:.4f}"
        f1 = f"{s['f1_macro_mean']:.4f}±{s['f1_macro_std']:.4f}"
        d_clean = s["f1_macro_mean"] - base
        d_oscar = s["f1_macro_mean"] - oscar_f1
        lines.append(
            f"| `{name}` | {design} ({loss}) | {acc} | {f1} | {d_clean:+.4f} | {d_oscar:+.4f} | {note}{extra} |"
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
    # Keep a stable modality key order for bio-index mapping.
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    print(f"device={device} dims={dims} max_epochs={max_epochs}", flush=True)

    results = {}
    for name in VARIANT_ORDER:
        build = build_variant(name, oscar_cfg, moxgate_cfg, dims)
        cfg = moxgate_cfg if name == "moxgate" else oscar_cfg
        rows = []
        for fold_id, fold in enumerate(folds, start=1):
            row = run_fold_with_alpha(cfg, dims, fold, device, max_epochs, build)
            row["fold"] = fold_id
            rows.append(row)
            alpha = row.get("order_alpha")
            alpha_txt = f" α={alpha:.3f}" if alpha is not None else ""
            print(
                f"{name} fold {fold_id}: epoch {row['chosen_epoch']} "
                f"testF1 {row['test']['f1_macro']:.4f} "
                f"acc {row['test']['accuracy']:.4f}{alpha_txt}",
                flush=True,
            )
        summary = summarize(rows)
        alphas = [r["order_alpha"] for r in rows if "order_alpha" in r]
        if alphas:
            summary["order_alpha_mean"] = float(np.mean(alphas))
            summary["order_alpha_std"] = float(np.std(alphas))
        results[name] = {"folds": rows, "summary": summary}
        s = summary
        print(
            f"{name} mean F1 {s['f1_macro_mean']:.4f}±{s['f1_macro_std']:.4f}",
            flush=True,
        )

    table = format_table(results)
    clean = results["modsa_symmetric"]["summary"]["f1_macro_mean"]
    conclusions = []
    for name in ("ordered_bias", "soft_gate", "causal"):
        d = results[name]["summary"]["f1_macro_mean"] - clean
        if d >= 0.005:
            conclusions.append(f"`{name}` helps clean trunk ({d:+.4f} F1).")
        elif d <= -0.005:
            conclusions.append(f"`{name}` hurts vs clean trunk ({d:+.4f} F1).")
        else:
            conclusions.append(f"`{name}` ≈ clean trunk ({d:+.4f} F1).")
    if "order_alpha_mean" in results["soft_gate"]["summary"]:
        a = results["soft_gate"]["summary"]["order_alpha_mean"]
        conclusions.append(
            f"soft_gate mean α={a:.3f} "
            f"({'uses ordered residual' if a >= 0.4 else 'mostly ignores ordered residual'})."
        )

    out_dir = Path("lightning_logs/brca_ablation_ordered_clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": {
            "outer_folds": "csv/processed/BRCA/5-fold",
            "inner_val_fraction": 0.2,
            "max_epochs": max_epochs,
            "variants": VARIANT_ORDER,
        },
        "models": results,
        "table_markdown": table,
        "conclusions": conclusions,
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(out_dir / "table.md", "w", encoding="utf-8") as handle:
        handle.write(table + "\n\n## Conclusions\n\n")
        for line in conclusions:
            handle.write(f"- {line}\n")
    print(f"Saved {out_dir / 'report.json'}", flush=True)
    print(table, flush=True)
    print("\n".join(conclusions), flush=True)


if __name__ == "__main__":
    main()
