"""Loss curves of the proposed model under the matched nested protocol.

Repeats steps 1-2 of ``oscar_utils.run_oscar_fold`` with the same seeds, splits,
scalers and loaders, and records per epoch:
  step 1 (inner split): train loss, inner-val loss, inner-val macro-F1
  step 2 (retrain on the whole fold train): train loss
The test fold is scored once at the end, exactly as in ``run_oscar_fold``.
Logging does not touch any random generator, so ``chosen_epoch`` should match
``experiments/results/proposed/results.json``.

  python experiments/run_loss_curves.py
  python experiments/run_loss_curves.py --cohorts BRCA
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from common import COHORT_KEYS, ROOT, load_cohort
from sklearn.metrics import f1_score

from models.proposed import ProposedModel
from oscar_utils import (
    MATCHED_MAX_EPOCHS,
    OMIC_NAMES,
    configure_runtime,
    evaluate,
    inner_split,
    make_loader,
    scale_fold,
    set_seed,
)


def train_one_epoch(model, loader, optimizer, device) -> float:
    """Same updates as ``oscar_utils.run_epoch``; also returns the mean train loss."""
    model.train()
    total, n = 0.0, 0
    for mrna, cnv, protein, y in loader:
        batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": protein.to(device)}
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch), y.to(device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def val_loss_and_f1(model, loader, device) -> tuple[float, float]:
    model.eval()
    logits, labels = [], []
    for mrna, cnv, protein, y in loader:
        batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": protein.to(device)}
        logits.append(model(batch).cpu())
        labels.append(y)
    logits, labels = torch.cat(logits), torch.cat(labels)
    loss = float(F.cross_entropy(logits, labels))
    f1 = float(f1_score(labels.numpy(), logits.argmax(1).numpy(), average="macro",
                        labels=list(range(logits.shape[1]))))
    return loss, f1


def loaders(scaled, part_a, part_b, y_a, y_b, batch_size, seed):
    a = make_loader(*(scaled[n][part_a] for n in OMIC_NAMES), y_a, batch_size, True, seed)
    b = make_loader(*(scaled[n][part_b] for n in OMIC_NAMES), y_b, batch_size, False, seed)
    return a, b


def run_fold(cohort, fold, device) -> dict:
    t = cohort.cfg["train"]
    seed, batch_size = int(t["seed"]), int(t["batch_size"])
    lr, wd = float(t["lr"]), float(t["weight_decay"])
    y_dev, y_test = fold["y_dev"], fold["y_test"]
    build = lambda: ProposedModel(cohort.pathway_specs, **cohort.model_kwargs()).to(device)  # noqa: E731

    # --- step 1: inner split, log train / val loss and val F1 per epoch ---
    set_seed(seed)
    train_idx, val_idx = inner_split(y_dev, seed)
    scaled = scale_fold(fold, train_idx, {"train": train_idx, "val": val_idx})
    train_loader, val_loader = loaders(scaled, "train", "val", y_dev[train_idx], y_dev[val_idx], batch_size, seed)
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    curve = {"train_loss": [], "val_loss": [], "val_f1": []}
    best_epoch, best_f1 = 1, -1.0
    for epoch in range(1, MATCHED_MAX_EPOCHS + 1):
        curve["train_loss"].append(train_one_epoch(model, train_loader, optimizer, device))
        v_loss, v_f1 = val_loss_and_f1(model, val_loader, device)
        curve["val_loss"].append(v_loss)
        curve["val_f1"].append(v_f1)
        if v_f1 > best_f1:
            best_f1, best_epoch = v_f1, epoch

    # --- step 2: retrain on the whole fold train for best_epoch epochs ---
    set_seed(seed)
    dev_idx = np.arange(len(y_dev))
    scaled = scale_fold(fold, dev_idx, {"train": dev_idx, "test": None})
    train_loader, test_loader = loaders(scaled, "train", "test", y_dev, y_test, batch_size, seed)
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    retrain_loss = [train_one_epoch(model, train_loader, optimizer, device) for _ in range(best_epoch)]

    # --- step 3: test once ---
    return {"chosen_epoch": best_epoch, "inner_val_f1_macro": best_f1, "retrain_loss": retrain_loss,
            "test": evaluate(model, test_loader, device), **curve}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", nargs="*", default=list(COHORT_KEYS))
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / "experiments/results/loss_curves"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = ROOT / "experiments/results/proposed/results.json"
    ref = json.loads(ref_path.read_text()) if ref_path.is_file() else {}

    results = {}
    for name in [c.upper() for c in args.cohorts]:
        cohort = load_cohort(name, args.data_root)
        rows = []
        for fid, fold in enumerate(cohort.folds, start=1):
            row = run_fold(cohort, fold, device)
            row["fold"] = fid
            ref_epoch = ref.get(name, {}).get("proposed", {}).get("folds", [{}] * 5)[fid - 1].get("chosen_epoch")
            row["main_run_chosen_epoch"] = ref_epoch
            rows.append(row)
            print(f"[{name} fold{fid}] epoch={row['chosen_epoch']} (main run {ref_epoch}) "
                  f"F1={row['test']['f1_macro']*100:.2f}% final train loss={row['retrain_loss'][-1]:.4f}", flush=True)
        results[name] = rows
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
