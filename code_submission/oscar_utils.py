"""Shared data, runtime, training, and evaluation utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
OMIC_NAMES = ("mRNA", "CNV", "Proteomics")
MATCHED_MAX_EPOCHS = 120

COHORTS = {
    "BRCA": {"prefix": "BRCA", "folds": Path("csv/processed/BRCA/5-fold"), "oscar": "configs/brca.yaml"},
    "LUNG": {"prefix": "LUNG", "folds": Path("csv/processed/LUNG/5-fold"), "oscar": "configs/lung.yaml"},
    "COADREAD": {"prefix": "COADREAD", "folds": Path("csv/processed/COADREAD/5-fold"), "oscar": "configs/coadread.yaml"},
}


# =============================================================================
# Runtime
# =============================================================================

def set_seed(seed: int) -> None:
    """Fix every RNG (python, numpy, torch CPU/GPU, hash) so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def configure_runtime() -> None:
    """Make cuDNN / attention kernels deterministic (call once at startup)."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Opt-in (OSCAR_DETERMINISTIC=1): CUDA index_add_ (used by the pathway bottleneck) uses float atomics
    # and is not run-to-run reproducible. Needs CUBLAS_WORKSPACE_CONFIG set before CUDA init.
    if os.environ.get("OSCAR_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


# =============================================================================
# Data loading
# =============================================================================

def default_data_root() -> Path:
    """Directory holding ``csv/processed``: this folder, else its parent."""
    return ROOT if (ROOT / "csv").is_dir() else ROOT.parent


def _stems(prefix: str) -> dict[str, str]:
    """CSV file-name stems (without ``_train.csv`` / ``_val.csv``) of each omic and the label."""
    return {
        "mRNA": f"{prefix}_mRNA",
        "CNV": f"{prefix}_CNV_1_channel",
        "Proteomics": f"{prefix}_proteomics",
        "label": f"{prefix}_label_num",
    }


def read_pair(fold_dir: Path, stem: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genes-by-samples train and val matrices of one omic in one fold."""
    train = pd.read_csv(fold_dir / f"{stem}_train.csv", index_col=0)
    val = pd.read_csv(fold_dir / f"{stem}_val.csv", index_col=0)
    if not train.index.equals(val.index):
        raise ValueError(f"{stem} train and val gene order differ in {fold_dir.name}")
    return train, val


def feature_names(fold_dir: Path, prefix: str) -> dict[str, pd.Index]:
    """Feature (gene / antibody) names of each omic, read from one fold."""
    stems = _stems(prefix)
    return {name: read_pair(fold_dir, stems[name])[0].index for name in OMIC_NAMES}


def load_fold(fold_dir: Path, reference_columns: dict[str, pd.Index], prefix: str) -> dict:
    """One outer fold: ``dev`` (fold train) and ``test`` (fold val), samples by features."""
    stems = _stems(prefix)
    pairs = {name: read_pair(fold_dir, stems[name]) for name in OMIC_NAMES}
    columns = list(pairs["mRNA"][0].columns)
    # Sanity checks: all omics share the same sample order, and features match fold_1's reference.
    for name, (train, _val) in pairs.items():
        if list(train.columns) != columns:
            raise ValueError(f"{name} sample order differs in {fold_dir.name}")
        if not train.index.equals(reference_columns[name]):
            raise ValueError(f"{name} feature order differs in {fold_dir.name}")
    # Labels: first column of the label CSV, as int64 class ids.
    y_dev = pd.read_csv(fold_dir / f"{stems['label']}_train.csv").iloc[:, 0].to_numpy(dtype="int64")
    y_test = pd.read_csv(fold_dir / f"{stems['label']}_val.csv").iloc[:, 0].to_numpy(dtype="int64")
    if len(y_dev) != len(columns) or len(y_test) != pairs["mRNA"][1].shape[1]:
        raise ValueError(f"Label count does not match samples in {fold_dir.name}")
    # Transpose genes-by-samples -> samples-by-features (rows = patients) for sklearn / torch.
    dev = {name: train.T.to_numpy(dtype="float64") for name, (train, _) in pairs.items()}
    test = {name: val.T.to_numpy(dtype="float64") for name, (_, val) in pairs.items()}
    return {"dev": dev, "test": test, "y_dev": y_dev, "y_test": y_test}


# =============================================================================
# Fold preparation: inner split, scaling, loaders
# =============================================================================

def inner_split(y_dev: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 80/20 split of the dev set into inner-train / inner-val indices (for epoch selection)."""
    indices = np.arange(len(y_dev))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, stratify=y_dev, random_state=seed)
    return np.sort(train_idx), np.sort(val_idx)


def scale_fold(fold: dict, fit_idx: np.ndarray, parts: dict) -> dict:
    """StandardScaler per omic, fit on ``fold["dev"][fit_idx]`` only.

    ``parts`` maps a name to dev row indices; the name ``"test"`` takes the whole test set.
    Returns ``scaled[omic][part]`` as float32.
    """
    scaled = {}
    for name in OMIC_NAMES:
        scaler = StandardScaler().fit(fold["dev"][name][fit_idx])
        scaled[name] = {}
        for part, idx in parts.items():
            source = fold["test"][name] if part == "test" else fold["dev"][name][idx]
            scaled[name][part] = scaler.transform(source).astype(np.float32)
    return scaled


def make_loader(
    mrna: np.ndarray,
    cnv: np.ndarray,
    protein: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """DataLoader yielding ``(mRNA, CNV, protein, label)`` batches; seeded generator keeps shuffling reproducible."""
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(mrna)),
        torch.from_numpy(np.ascontiguousarray(cnv)),
        torch.from_numpy(np.ascontiguousarray(protein)),
        torch.from_numpy(np.ascontiguousarray(y.astype(np.int64))),
    )
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


# =============================================================================
# Training and evaluation
# =============================================================================

def run_epoch(model, loader, optimizer, device) -> None:
    """One training pass over ``loader`` with cross-entropy loss."""
    model.train()
    for mrna, cnv, protein, y in loader:
        batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": protein.to(device)}
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(batch), y.to(device)).backward()
        optimizer.step()


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    """Predict on ``loader`` (no grad); return accuracy, macro-F1 and per-class F1."""
    model.eval()
    logits, labels = [], []
    for mrna, cnv, protein, y in loader:
        batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": protein.to(device)}
        logits.append(model(batch).cpu())
        labels.append(y)
    all_logits = torch.cat(logits)
    y_true = torch.cat(labels).numpy()
    y_pred = all_logits.argmax(dim=1).numpy()
    label_ids = list(range(all_logits.shape[1]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=label_ids)),
        "f1_per_class": [float(v) for v in f1_score(y_true, y_pred, average=None, labels=label_ids)],
    }


def summarize(folds: list[dict]) -> dict:
    """Mean / std over outer folds of test macro-F1 and accuracy, plus mean per-class F1."""
    f1 = np.array([row["test"]["f1_macro"] for row in folds])
    acc = np.array([row["test"]["accuracy"] for row in folds])
    per_class = np.array([row["test"]["f1_per_class"] for row in folds])
    return {
        "f1_macro_mean": float(f1.mean()),
        "f1_macro_std": float(f1.std()),
        "accuracy_mean": float(acc.mean()),
        "accuracy_std": float(acc.std()),
        "f1_per_class_mean": per_class.mean(axis=0).tolist(),
    }


# =============================================================================
# Matched nested protocol for one outer fold
# =============================================================================

def run_oscar_fold(oscar_cfg, dims, fold, device, max_epochs: int, build) -> dict:
    """1) pick the epoch on an inner 20% split, 2) retrain on the whole fold train, 3) test once."""
    seed = int(oscar_cfg["train"]["seed"])
    batch_size = int(oscar_cfg["train"]["batch_size"])
    lr = float(oscar_cfg["train"]["lr"])
    weight_decay = float(oscar_cfg["train"]["weight_decay"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]

    # --- 1) choose the epoch on the inner split ---
    set_seed(seed)
    train_idx, val_idx = inner_split(y_dev, seed)
    scaled = scale_fold(fold, train_idx, {"train": train_idx, "val": val_idx})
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
        run_epoch(model, train_loader, optimizer, device)
        score = evaluate(model, val_loader, device)["f1_macro"]
        if score > best_f1:
            best_f1, best_epoch = score, epoch

    # --- 2) retrain from scratch on the whole fold train for best_epoch epochs ---
    set_seed(seed)
    # Lấy cái bộ train = train + val
    dev_idx = np.arange(len(y_dev))
    scaled = scale_fold(fold, dev_idx, {"train": dev_idx, "test": None})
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
        run_epoch(model, train_loader, optimizer, device)

    # --- 3) score once on the held-out test ---
    return {"chosen_epoch": best_epoch, "inner_val_f1_macro": best_f1, "test": evaluate(model, test_loader, device)}
