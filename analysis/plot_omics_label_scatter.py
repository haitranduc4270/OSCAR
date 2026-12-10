"""EDA scatter plots: omics feature space vs subtype labels.

Loads fold_1 train+val (full cohort) for BRCA / LUNG / COADREAD and writes:
  - per-omic PCA (2D) colored by label
  - concatenated-omics PCA
  - cross-omic PC1 scatter (mRNA vs CNV, mRNA vs Proteomics)
  - a short JSON summary (variance explained, silhouette on PC1–10)

Run:  uv run python -m analysis.plot_omics_label_scatter
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "material" / "eda_omics_vs_label"

CLASS_NAMES = {
    "BRCA": ["LumA", "LumB", "Basal", "HER2"],
    "LUNG": ["LUAD", "LUSC"],
    "COADREAD": ["CMS2", "CMS4", "CMS3", "CMS1"],
}

COHORTS = {
    "BRCA": {"prefix": "BRCA", "folds": ROOT / "csv/processed/BRCA/5-fold"},
    "LUNG": {"prefix": "LUNG", "folds": ROOT / "csv/processed/LUNG/5-fold"},
    "COADREAD": {"prefix": "COADREAD", "folds": ROOT / "csv/processed/COADREAD/5-fold"},
}

OMIC_STEMS = {
    "mRNA": "mRNA",
    "CNV": "CNV_1_channel",
    "Proteomics": "proteomics",
}

# Distinct categorical colors (avoid purple-default AI look).
PALETTE = [
    "#1b9e77",
    "#d95f02",
    "#7570b3",
    "#e7298a",
]


def load_cohort(name: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    spec = COHORTS[name]
    fold = spec["folds"] / "fold_1"
    prefix = spec["prefix"]
    X: dict[str, np.ndarray] = {}
    for omic, stem in OMIC_STEMS.items():
        tr = pd.read_csv(fold / f"{prefix}_{stem}_train.csv", index_col=0)
        va = pd.read_csv(fold / f"{prefix}_{stem}_val.csv", index_col=0)
        # genes x samples -> samples x genes
        mat = pd.concat([tr, va], axis=1).T
        X[omic] = mat.to_numpy(dtype=np.float64)
    y_tr = pd.read_csv(fold / f"{prefix}_label_num_train.csv").iloc[:, 0].to_numpy(dtype=np.int64)
    y_va = pd.read_csv(fold / f"{prefix}_label_num_val.csv").iloc[:, 0].to_numpy(dtype=np.int64)
    y = np.concatenate([y_tr, y_va])
    n = len(y)
    for omic, arr in X.items():
        if arr.shape[0] != n:
            raise ValueError(f"{name}/{omic}: n_samples {arr.shape[0]} != labels {n}")
    return X, y


def pca_2d(X: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, PCA, StandardScaler]:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    pca = PCA(n_components=n_components, random_state=42)
    Z = pca.fit_transform(Xs)
    return Z, pca, scaler


def scatter_by_label(
    ax: plt.Axes,
    Z: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    for i, name in enumerate(labels):
        mask = y == i
        ax.scatter(
            Z[mask, 0],
            Z[mask, 1],
            s=18,
            alpha=0.75,
            c=PALETTE[i % len(PALETTE)],
            edgecolors="none",
            label=f"{name} (n={int(mask.sum())})",
        )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8, loc="best", markerscale=1.2)


def plot_per_omic_pca(name: str, X: dict[str, np.ndarray], y: np.ndarray, out: Path) -> dict:
    labels = CLASS_NAMES[name]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    stats: dict = {}
    for ax, omic in zip(axes, ("mRNA", "CNV", "Proteomics")):
        Z, pca, _ = pca_2d(X[omic])
        ve = pca.explained_variance_ratio_
        scatter_by_label(
            ax,
            Z,
            y,
            labels,
            title=f"{name} — {omic} PCA",
            xlabel=f"PC1 ({100 * ve[0]:.1f}%)",
            ylabel=f"PC2 ({100 * ve[1]:.1f}%)",
        )
        # silhouette on first min(10, n_feat) PCs
        n_pc = min(10, X[omic].shape[1], X[omic].shape[0] - 1)
        Z10, pca10, _ = pca_2d(X[omic], n_components=n_pc)
        sil = float(silhouette_score(Z10, y)) if len(np.unique(y)) > 1 else float("nan")
        stats[omic] = {
            "n_features": int(X[omic].shape[1]),
            "pc1_var": float(ve[0]),
            "pc2_var": float(ve[1]),
            "silhouette_pc1_10": sil,
        }
    fig.suptitle(f"{name}: per-omic PCA colored by subtype", fontsize=12)
    path = out / f"{name.lower()}_pca_per_omic.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return {"figure": str(path.relative_to(ROOT)), "omics": stats}


def plot_concat_and_cross(name: str, X: dict[str, np.ndarray], y: np.ndarray, out: Path) -> dict:
    labels = CLASS_NAMES[name]
    # standardize each omic then concatenate
    parts = [StandardScaler().fit_transform(X[o]) for o in ("mRNA", "CNV", "Proteomics")]
    Xcat = np.concatenate(parts, axis=1)
    Zcat, pca_cat, _ = pca_2d(Xcat)
    ve = pca_cat.explained_variance_ratio_

    Z_m, pca_m, _ = pca_2d(X["mRNA"])
    Z_c, pca_c, _ = pca_2d(X["CNV"])
    Z_p, pca_p, _ = pca_2d(X["Proteomics"])

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    scatter_by_label(
        axes[0],
        Zcat,
        y,
        labels,
        title=f"{name} — concat omics PCA",
        xlabel=f"PC1 ({100 * ve[0]:.1f}%)",
        ylabel=f"PC2 ({100 * ve[1]:.1f}%)",
    )
    # Cross-omic: PC1 vs PC1
    for ax, Za, Zb, a_name, b_name, pca_a, pca_b in (
        (axes[1], Z_m, Z_c, "mRNA", "CNV", pca_m, pca_c),
        (axes[2], Z_m, Z_p, "mRNA", "Proteomics", pca_m, pca_p),
    ):
        Zpair = np.column_stack([Za[:, 0], Zb[:, 0]])
        scatter_by_label(
            ax,
            Zpair,
            y,
            labels,
            title=f"{name} — PC1 {a_name} vs PC1 {b_name}",
            xlabel=f"PC1 {a_name} ({100 * pca_a.explained_variance_ratio_[0]:.1f}%)",
            ylabel=f"PC1 {b_name} ({100 * pca_b.explained_variance_ratio_[0]:.1f}%)",
        )

    fig.suptitle(f"{name}: joint space and cross-omic PC1 relationships", fontsize=12)
    path = out / f"{name.lower()}_pca_concat_cross.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    n_pc = min(10, Xcat.shape[1], Xcat.shape[0] - 1)
    Z10, _, _ = pca_2d(Xcat, n_components=n_pc)
    sil = float(silhouette_score(Z10, y))

    # Pearson r between modality PC1s (overall + per class mean separation cue)
    r_mc = float(np.corrcoef(Z_m[:, 0], Z_c[:, 0])[0, 1])
    r_mp = float(np.corrcoef(Z_m[:, 0], Z_p[:, 0])[0, 1])

    return {
        "figure": str(path.relative_to(ROOT)),
        "concat": {
            "n_features": int(Xcat.shape[1]),
            "pc1_var": float(ve[0]),
            "pc2_var": float(ve[1]),
            "silhouette_pc1_10": sil,
        },
        "pc1_corr_mrna_cnv": r_mc,
        "pc1_corr_mrna_proteomics": r_mp,
    }


def plot_cohort_overview(summaries: dict, out: Path) -> Path:
    """Bar chart of silhouette (PC1–10) per omic and concat, all cohorts."""
    cohorts = list(COHORTS)
    omics = ["mRNA", "CNV", "Proteomics", "concat"]
    x = np.arange(len(omics))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.2, 4.0), constrained_layout=True)
    for i, cohort in enumerate(cohorts):
        vals = []
        for o in omics:
            if o == "concat":
                vals.append(summaries[cohort]["cross"]["concat"]["silhouette_pc1_10"])
            else:
                vals.append(summaries[cohort]["per_omic"]["omics"][o]["silhouette_pc1_10"])
        ax.bar(x + (i - 1) * width, vals, width=width, color=PALETTE[i], label=cohort)
    ax.set_xticks(x)
    ax.set_xticklabels(omics)
    ax.set_ylabel("Silhouette (PCA 1–10)")
    ax.set_title("Class separation in omics PCA space (higher = clearer subtype clusters)")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.legend(frameon=False)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    path = out / "overview_silhouette.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report: dict = {"n_samples": {}, "cohorts": {}}
    for name in COHORTS:
        print(f"Loading {name} ...", flush=True)
        X, y = load_cohort(name)
        report["n_samples"][name] = int(len(y))
        counts = {CLASS_NAMES[name][i]: int((y == i).sum()) for i in range(len(CLASS_NAMES[name]))}
        print(f"  N={len(y)}  {counts}", flush=True)
        per = plot_per_omic_pca(name, X, y, OUT)
        cross = plot_concat_and_cross(name, X, y, OUT)
        report["cohorts"][name] = {"class_counts": counts, "per_omic": per, "cross": cross}
        print(
            f"  silhouette concat={cross['concat']['silhouette_pc1_10']:.3f}  "
            f"r(PC1 mRNA,CNV)={cross['pc1_corr_mrna_cnv']:.3f}",
            flush=True,
        )

    overview = plot_cohort_overview(report["cohorts"], OUT)
    report["overview_figure"] = str(overview.relative_to(ROOT))
    (OUT / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # short markdown for thesis/defense scrapbook
    lines = [
        "# Omics vs label EDA (PCA scatter)",
        "",
        "Full cohort = fold_1 train+val. Features z-scored before PCA.",
        "",
        f"- Overview: `{report['overview_figure']}`",
        "",
    ]
    for name, block in report["cohorts"].items():
        lines.append(f"## {name} (N={report['n_samples'][name]})")
        lines.append(f"- Counts: {block['class_counts']}")
        lines.append(f"- Per-omic PCA: `{block['per_omic']['figure']}`")
        lines.append(f"- Concat + cross-omic PC1: `{block['cross']['figure']}`")
        sil = block["cross"]["concat"]["silhouette_pc1_10"]
        lines.append(
            f"- Concat silhouette (PC1–10): **{sil:.3f}**; "
            f"PC1 corr mRNA–CNV={block['cross']['pc1_corr_mrna_cnv']:.3f}, "
            f"mRNA–Proteomics={block['cross']['pc1_corr_mrna_proteomics']:.3f}"
        )
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote figures + summary under {OUT}", flush=True)


if __name__ == "__main__":
    main()
