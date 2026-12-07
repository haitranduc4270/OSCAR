"""Token-wise gated fusion summary for thesis Figure B.1 (BRCA test folds).

Each gate is (B, T, M) = (256, 32). Per sample we record the mean over all gate
entries and the fraction of entries above 0.5. Folds use the retrained weights
from token_oscar_retrain_save.py (chosen epochs in Appendix A.4).

Usage:
  .venv/bin/python -m analysis.token_oscar_gate_fig
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from train_token_oscar_matched import build_token_oscar

from .datamodule import build_datamodule
from .train import set_seed

CLASS_NAMES = {0: "LumA", 1: "LumB", 2: "Basal", 3: "HER2"}
DISPLAY_NAME = {
    "LumA": "Luminal A",
    "LumB": "Luminal B",
    "Basal": "Basal-like",
    "HER2": "HER2-enriched",
}
OMIC_COLORS = {"mRNA": "#3C5488", "Proteomics": "#00A087"}
CONFIG = "configs/config_self_attn_cross_attn_brca.yaml"
CKPT_DIR = Path("lightning_logs/token_oscar_biomarker")
ASSETS_DIR = Path("bio_material/results_v2/token_oscar_report_assets")
NUM_TOKENS, TOKEN_DIM, D_MID, N_HEADS = 256, 32, 256, 4


def load_token_oscar(cfg, dm, checkpoint_path, device):
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)
    dims = {k: int(v) for k, v in blob["dims"].items()}
    if {k: int(v) for k, v in dm.feature_dims.items()} != dims:
        raise ValueError(f"feature dims mismatch for {checkpoint_path}")
    model = build_token_oscar(cfg, dims, NUM_TOKENS, TOKEN_DIM, D_MID, N_HEADS).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model


def plot_gates(summary: pd.DataFrame, path: Path, ylim: tuple[float, float] = (0.45, 0.80)) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.linewidth": 0.7,
            "axes.labelsize": 9,
            "axes.titlesize": 11,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
        }
    )
    order = ["LumA", "LumB", "Basal", "HER2"]
    omics = ["mRNA", "Proteomics"]
    labels = [DISPLAY_NAME[n] for n in order]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharex=True)
    x = np.arange(len(order))
    offsets = {"mRNA": -0.12, "Proteomics": 0.12}
    panels = (
        (axes[0], "A", "mean_of_mean_gate", "std_mean_gate", "Mean gate"),
        (axes[1], "B", "mean_frac_gt_0_5", "std_frac_gt_0_5", "Fraction of dimensions $> 0.5$"),
    )
    for ax, letter, metric, err, ylabel in panels:
        ax.axhline(0.5, color="#B0B0B0", lw=0.7, ls="--", zorder=1)
        for omic in omics:
            sub = summary[summary["omic"] == omic].set_index("class_name").reindex(order)
            ax.errorbar(
                x + offsets[omic],
                sub[metric],
                yerr=sub[err],
                fmt="o",
                color=OMIC_COLORS[omic],
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.6,
                elinewidth=1.15,
                capsize=2.5,
                capthick=0.8,
                label=omic,
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(letter, loc="left", fontweight="bold", pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", color="#D5D5D5", linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def collect_gates(model, dataloader, device) -> list[dict]:
    captured: dict[str, torch.Tensor] = {}
    hooks = [
        model.gate_mrna.gate.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("mRNA", out.detach())
        ),
        model.gate_prot.gate.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("Proteomics", out.detach())
        ),
    ]
    rows = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["label"].to(device)
            batch_omics = {k: v.to(device) for k, v in batch.items() if k != "label"}
            captured.clear()
            model({**batch_omics, "label": labels})
            labels_np = labels.cpu().numpy()
            for omic, gate in captured.items():
                g = gate.reshape(gate.shape[0], -1)
                mean_g = g.mean(dim=1).cpu().numpy()
                frac_g = (g > 0.5).float().mean(dim=1).cpu().numpy()
                for i in range(len(labels_np)):
                    rows.append(
                        {
                            "class_idx": int(labels_np[i]),
                            "omic": omic,
                            "mean_gate": float(mean_g[i]),
                            "frac_gate_gt_0.5": float(frac_g[i]),
                        }
                    )
    for h in hooks:
        h.remove()
    return rows


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(yaml.safe_load(open(CONFIG)))
    cfg["train"]["num_workers"] = 0
    set_seed(cfg["train"].get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit_path = ASSETS_DIR / "label_audit.csv"
    names = dict(CLASS_NAMES)
    if audit_path.is_file():
        audit = pd.read_csv(audit_path)
        names = {int(r.class_idx): str(r.paper_name) for r in audit.itertuples()}

    rows_all = []
    for fold_idx in range(5):
        fold_num = fold_idx + 1
        ckpt = CKPT_DIR / f"fold_{fold_num}.pt"
        cfg["data"]["current_fold"] = fold_idx
        dm = build_datamodule(cfg)
        model = load_token_oscar(cfg, dm, ckpt, device)
        rows = collect_gates(model, dm.val_dataloader(), device)
        for r in rows:
            r["fold"] = fold_num
            r["class_name"] = names.get(r["class_idx"], str(r["class_idx"]))
        rows_all.extend(rows)
        print(f"fold {fold_num}: {len(rows)} gate rows", flush=True)

    samples = pd.DataFrame(rows_all)
    samples.to_csv(ASSETS_DIR / "token_gate_samples.csv", index=False)
    fold_means = samples.groupby(["fold", "class_name", "omic"], as_index=False).agg(
        mean_of_mean_gate=("mean_gate", "mean"),
        mean_frac_gt_0_5=("frac_gate_gt_0.5", "mean"),
    )
    summary = fold_means.groupby(["class_name", "omic"], as_index=False).agg(
        mean_of_mean_gate=("mean_of_mean_gate", "mean"),
        std_mean_gate=("mean_of_mean_gate", "std"),
        mean_frac_gt_0_5=("mean_frac_gt_0_5", "mean"),
        std_frac_gt_0_5=("mean_frac_gt_0_5", "std"),
        n_folds=("fold", "nunique"),
    )
    summary.to_csv(ASSETS_DIR / "token_gate_summary.csv", index=False)
    print(summary.to_string(index=False))
    plot_gates(summary, ASSETS_DIR / "token_gate_by_subtype.png")
    print(f"Wrote {ASSETS_DIR / 'token_gate_by_subtype.png'}")


if __name__ == "__main__":
    main()
