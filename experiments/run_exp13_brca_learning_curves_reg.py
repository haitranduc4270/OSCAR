"""Exp 13: Learning curves & regularization audit on BRCA (N=511, 16.42M params) (gỡ Điểm 7).

1. Logs epoch-by-epoch (1..120) inner-train loss, inner-val loss, inner-val Macro-F1,
   and inner-val accuracy for all 5 BRCA folds of TokenOSCAR 256x32.
2. Compares early-stopped (first-max inner-val Macro-F1) vs full-120-epoch training
   on the outer test set to isolate the contribution of inner-val early stopping.
3. Sweeps weight_decay in {1e-5, 1e-4, 1e-3} (at dropout=0.4) plus a dropout=0.0
   control (at wd=1e-5) under the exact matched nested 5-fold CV protocol on BRCA.
4. Generates a publication-ready figure: brca_learning_curves.png.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    inner_split,
    make_loader,
    run_epoch,
    set_seed,
    summarize,
)
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp13_brca_learning_curves"
RESULTS_PATH = OUT_DIR / "brca_learning_curves_reg.json"
PLOT_PATH = OUT_DIR / "brca_learning_curves.png"


def build_brca_model(
    oscar_cfg: dict,
    dims: dict[str, int],
    dropout: float,
    weight_decay: float,
) -> TokenOSCARModel:
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=dropout,
        lr=float(t["lr"]),
        weight_decay=weight_decay,
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
    )


def run_fold_with_curves(
    oscar_cfg: dict,
    dims: dict[str, int],
    fold: dict,
    device: torch.device,
    max_epochs: int,
    dropout: float,
    weight_decay: float,
    record_ep120_test: bool = False,
) -> dict:
    seed = int(oscar_cfg["train"]["seed"])
    batch_size = int(oscar_cfg["train"]["batch_size"])
    lr = float(oscar_cfg["train"]["lr"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]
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

    # Phase 1: inner train/val with full per-epoch logging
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
    model = build_brca_model(oscar_cfg, dims, dropout=dropout, weight_decay=weight_decay).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, val_losses, val_f1s, val_accs = [], [], [], []
    best_epoch, best_f1 = 1, -1.0
    for epoch in range(1, max_epochs + 1):
        tr_loss = run_epoch(model, train_loader, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)
        train_losses.append(float(tr_loss))
        val_losses.append(float(val_metrics["loss"]))
        val_f1s.append(float(val_metrics["f1_macro"]))
        val_accs.append(float(val_metrics["accuracy"]))
        if val_metrics["f1_macro"] > best_f1:
            best_f1 = float(val_metrics["f1_macro"])
            best_epoch = epoch

    # Phase 2: retrain on 100% outer-train for chosen best_epoch (and optionally continue to 120)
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
    model = build_brca_model(oscar_cfg, dims, dropout=dropout, weight_decay=weight_decay).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    test_metrics_chosen = None
    retrain_train_losses = []
    total_retrain_epochs = max_epochs if record_ep120_test else best_epoch
    for ep in range(1, total_retrain_epochs + 1):
        tr_l = run_epoch(model, train_loader, optimizer, device)
        retrain_train_losses.append(float(tr_l))
        if ep == best_epoch:
            test_metrics_chosen = evaluate(model, test_loader, device)

    out = {
        "n_inner_train": int(len(train_idx)),
        "n_inner_val": int(len(val_idx)),
        "n_retrain": int(len(y_dev)),
        "n_test": int(len(y_test)),
        "chosen_epoch": best_epoch,
        "inner_val_f1_macro": best_f1,
        "test": test_metrics_chosen,
        "curves": {
            "train_loss": train_losses,
            "val_loss": val_losses,
            "val_f1_macro": val_f1s,
            "val_acc": val_accs,
        },
    }
    if record_ep120_test:
        out["test_ep120"] = evaluate(model, test_loader, device)
    return out


def make_plot(results: dict, plot_path: Path = PLOT_PATH) -> None:
    default_folds = results["configs"]["wd_1e-5_drop_0.4"]["folds"]
    epochs = np.arange(1, MATCHED_MAX_EPOCHS + 1)

    tr_loss = np.array([f["curves"]["train_loss"] for f in default_folds])
    va_loss = np.array([f["curves"]["val_loss"] for f in default_folds])
    va_f1 = np.array([f["curves"]["val_f1_macro"] for f in default_folds]) * 100.0
    chosen_eps = np.array([f["chosen_epoch"] for f in default_folds])

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)

    # Panel A: Train vs Inner-Val Loss
    ax = axes[0]
    tr_m, tr_s = tr_loss.mean(axis=0), tr_loss.std(axis=0)
    va_m, va_s = va_loss.mean(axis=0), va_loss.std(axis=0)
    ax.plot(epochs, tr_m, color="#1f77b4", lw=2.0, label="Inner-Train Loss")
    ax.fill_between(epochs, tr_m - tr_s, tr_m + tr_s, color="#1f77b4", alpha=0.18)
    ax.plot(epochs, va_m, color="#d62728", lw=2.0, label="Inner-Val Loss")
    ax.fill_between(epochs, va_m - va_s, va_m + va_s, color="#d62728", alpha=0.18)
    ax.axvline(chosen_eps.mean(), color="#2ca02c", ls="--", lw=1.6,
               label=f"Mean early-stop (ep {chosen_eps.mean():.1f})")
    ax.set_title("BRCA (N=511, 16.4M params): Loss Curves", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_xlim(1, MATCHED_MAX_EPOCHS)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper right")

    # Panel B: Inner-Val Macro-F1 + fold early-stop points
    ax = axes[1]
    f1_m, f1_s = va_f1.mean(axis=0), va_f1.std(axis=0)
    for i in range(len(default_folds)):
        ax.plot(epochs, va_f1[i], color="#7f7f7f", alpha=0.28, lw=0.9)
        ep_i = chosen_eps[i]
        ax.scatter([ep_i], [va_f1[i, ep_i - 1]], color="#2ca02c", s=34, zorder=5,
                   edgecolors="black", linewidths=0.5,
                   label="Fold early-stop (first-max)" if i == 0 else None)
    ax.plot(epochs, f1_m, color="#1f77b4", lw=2.2, label="Mean Inner-Val Macro-F1")
    ax.fill_between(epochs, f1_m - f1_s, f1_m + f1_s, color="#1f77b4", alpha=0.18)
    ax.set_title("Inner-Val Macro-F1 & Early Stopping", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Inner-Val Macro-F1 (%)")
    ax.set_xlim(1, MATCHED_MAX_EPOCHS)
    ax.set_ylim(max(50, f1_m.min() - 5), 100)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel C: Regularization sweep bar chart (Test Macro-F1)
    ax = axes[2]
    bar_specs = [
        ("Default\n(wd=1e-5,\ndrop=0.4)", results["configs"]["wd_1e-5_drop_0.4"]["summary"]),
        ("wd=1e-4\n(drop=0.4)", results["configs"]["wd_1e-4_drop_0.4"]["summary"]),
        ("wd=1e-3\n(drop=0.4)", results["configs"]["wd_1e-3_drop_0.4"]["summary"]),
        ("No Dropout\n(wd=1e-5,\ndrop=0.0)", results["configs"]["wd_1e-5_drop_0.0"]["summary"]),
        ("No EarlyStop\n(ep=120,\nwd=1e-5)", results["default_no_early_stop_ep120_summary"]),
    ]
    labels = [b[0] for b in bar_specs]
    means = [b[1]["f1_macro_mean"] * 100.0 for b in bar_specs]
    stds = [b[1]["f1_macro_std"] * 100.0 for b in bar_specs]
    colors = ["#2ca02c", "#1f77b4", "#1f77b4", "#ff7f0e", "#d62728"]
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="black", linewidth=0.6)
    for bar, m_val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, m_val + 0.35, f"{m_val:.2f}%",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("BRCA 5-Fold Test Macro-F1 vs Regularization", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_ylim(min(means) - 5.5, max(means) + 4.5)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Exp13] Saved figure to {plot_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir
    results_path = out_dir / "brca_learning_curves_reg.json"
    plot_path = out_dir / "brca_learning_curves.png"

    configure_runtime()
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
    folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}

    configs = [
        ("wd_1e-5_drop_0.4", 1e-5, 0.4, True),
        ("wd_1e-4_drop_0.4", 1e-4, 0.4, False),
        ("wd_1e-3_drop_0.4", 1e-3, 0.4, False),
        ("wd_1e-5_drop_0.0", 1e-5, 0.0, False),
    ]

    results = {"cohort": "BRCA", "n_samples": 511, "max_epochs": MATCHED_MAX_EPOCHS, "configs": {}}
    for cname, wd, drop, rec120 in configs:
        t0 = time.time()
        rows = []
        for fid, fold in enumerate(folds, start=1):
            row = run_fold_with_curves(
                oscar_cfg, dims, fold, device, MATCHED_MAX_EPOCHS,
                dropout=drop, weight_decay=wd, record_ep120_test=rec120,
            )
            row["fold"] = fid
            rows.append(row)
        s = summarize(rows)
        chosen_eps = [r["chosen_epoch"] for r in rows]
        elapsed = round(time.time() - t0, 1)
        results["configs"][cname] = {
            "weight_decay": wd,
            "dropout": drop,
            "elapsed_sec": elapsed,
            "chosen_epochs": chosen_eps,
            "chosen_epoch_mean": float(np.mean(chosen_eps)),
            "chosen_epoch_std": float(np.std(chosen_eps)),
            "summary": s,
            "folds": rows,
        }
        print(
            f"[Exp13 BRCA {cname}] ({elapsed}s) chosen_ep={chosen_eps} (mean={np.mean(chosen_eps):.1f}) "
            f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
            f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
            flush=True,
        )
        if rec120:
            ep120_rows = [{"test": r["test_ep120"]} for r in rows]
            s120 = summarize(ep120_rows)
            results["default_no_early_stop_ep120_summary"] = s120
            print(
                f"[Exp13 BRCA default_ep120_no_ES] "
                f"F1={s120['f1_macro_mean']*100:.2f}±{s120['f1_macro_std']*100:.2f}% "
                f"Acc={s120['accuracy_mean']*100:.2f}±{s120['accuracy_std']*100:.2f}%",
                flush=True,
            )

    results_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp13] Saved results to {results_path}", flush=True)
    make_plot(results, plot_path=plot_path)


if __name__ == "__main__":
    main()
