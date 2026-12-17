"""Learned directed-edge training used by the wiring experiments.

Same matched nested 5-fold loop as the other runners, with the edge-gate
penalty and temperature schedule required for learned_edge_free and
learned_budget2.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from models.token_oscar import ALL_DIRECTED_EDGES, TokenOSCARModel
from oscar_utils import evaluate, inner_split, make_loader, set_seed

EDGE_NAMES = [f"{src}->{dst}" for src, dst in ALL_DIRECTED_EDGES]


def tau_schedule(epoch: int, max_epochs: int, tau_start: float = 1.0, tau_end: float = 0.25) -> float:
    frac = (epoch - 1) / max(1, max_epochs - 1)
    return float(tau_start * ((tau_end / tau_start) ** frac))


def penalty_ramp(epoch: int, warmup_epochs: int = 15) -> float:
    if warmup_epochs <= 0:
        return 1.0
    return float(min(1.0, epoch / warmup_epochs))


def make_optimizer(
    model: TokenOSCARModel,
    lr: float,
    weight_decay: float,
    edge_lr: float = 0.05,
) -> torch.optim.Optimizer:
    edge_params = []
    main_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name == "edge_logits":
            edge_params.append(param)
        else:
            main_params.append(param)
    groups = [{"params": main_params, "lr": lr, "weight_decay": weight_decay}]
    if edge_params:
        groups.append({"params": edge_params, "lr": edge_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def compute_edge_reg(
    model: TokenOSCARModel,
    reg_mode: str,
    lam1: float,
    lam2: float,
    lam_bin: float = 0.0,
    target_edges: float = 2.0,
) -> torch.Tensor:
    g = model.get_edge_gates()
    if reg_mode == "none":
        return g.new_tensor(0.0)
    acyc = model.edge_acyclicity_penalty()
    if reg_mode == "l1_dag":
        return lam1 * g.sum() + lam2 * acyc
    if reg_mode == "budget_dag":
        budget = (g.sum() - target_edges) ** 2
        bin_pen = (g * (1.0 - g)).sum()
        return lam1 * budget + lam2 * acyc + lam_bin * bin_pen
    raise ValueError(f"Unknown reg_mode: {reg_mode}")


def run_epoch_with_edge_reg(
    model: TokenOSCARModel,
    loader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_epochs: int,
    reg_mode: str = "none",
    lam1: float = 0.0,
    lam2: float = 0.0,
    lam_bin: float = 0.0,
    tau_start: float = 1.0,
    tau_end: float = 0.25,
    warmup_epochs: int = 15,
) -> float:
    model.train()
    if model.learnable_edges:
        model.set_edge_temperature(tau_schedule(epoch, max_epochs, tau_start, tau_end))
    ramp = penalty_ramp(epoch, warmup_epochs)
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
        logits = model(batch)
        loss = F.cross_entropy(logits, y)
        if model.learnable_edges and reg_mode != "none":
            reg = compute_edge_reg(model, reg_mode, lam1=lam1, lam2=lam2, lam_bin=lam_bin)
            loss = loss + ramp * reg
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * y.shape[0]
        seen += y.shape[0]
    return total / seen


def run_fold_learned_edge(
    oscar_cfg: dict,
    fold: dict,
    device: torch.device,
    max_epochs: int,
    build,
    seed: int,
    reg_mode: str = "none",
    lam1: float = 0.0,
    lam2: float = 0.0,
    lam_bin: float = 0.0,
    edge_lr: float = 0.05,
    tau_start: float = 1.0,
    tau_end: float = 0.25,
    warmup_epochs: int = 15,
    fixed_epochs: int | None = None,
) -> dict:
    batch_size = int(oscar_cfg["train"]["batch_size"])
    lr = float(oscar_cfg["train"]["lr"])
    weight_decay = float(oscar_cfg["train"]["weight_decay"])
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

    if fixed_epochs is None:
        # Phase 1: inner train/val to choose best_epoch (strictly no test leakage)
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
        optimizer = make_optimizer(model, lr=lr, weight_decay=weight_decay, edge_lr=edge_lr)
        best_epoch, best_f1 = 1, -1.0
        for epoch in range(1, max_epochs + 1):
            run_epoch_with_edge_reg(
                model, train_loader, optimizer, device, epoch, max_epochs,
                reg_mode=reg_mode, lam1=lam1, lam2=lam2, lam_bin=lam_bin,
                tau_start=tau_start, tau_end=tau_end, warmup_epochs=warmup_epochs,
            )
            score = evaluate(model, val_loader, device)["f1_macro"]
            if score > best_f1:
                best_f1 = score
                best_epoch = epoch
    else:
        best_epoch = fixed_epochs
        best_f1 = float("nan")

    # Phase 2: retrain on 100% outer-train for exact best_epoch with identical tau/ramp schedule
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
    optimizer = make_optimizer(model, lr=lr, weight_decay=weight_decay, edge_lr=edge_lr)
    for epoch in range(1, best_epoch + 1):
        run_epoch_with_edge_reg(
            model, train_loader, optimizer, device, epoch, max_epochs,
            reg_mode=reg_mode, lam1=lam1, lam2=lam2, lam_bin=lam_bin,
            tau_start=tau_start, tau_end=tau_end, warmup_epochs=warmup_epochs,
        )
    test_metrics = evaluate(model, test_loader, device)

    edge_gates = None
    edge_logits = None
    acyclicity = None
    if model.use_weighted_edges:
        with torch.no_grad():
            g = model.get_edge_gates().detach().cpu().tolist()
            edge_gates = {EDGE_NAMES[i]: float(g[i]) for i in range(len(EDGE_NAMES))}
            if model.learnable_edges:
                logits_v = model.edge_logits.detach().cpu().tolist()
                edge_logits = {EDGE_NAMES[i]: float(logits_v[i]) for i in range(len(EDGE_NAMES))}
            acyclicity = float(model.edge_acyclicity_penalty().detach().cpu().item())

    return {
        "seed": seed,
        "n_inner_train": int(len(train_idx)),
        "n_inner_val": int(len(val_idx)),
        "n_retrain": int(len(y_dev)),
        "n_test": int(len(y_test)),
        "chosen_epoch": best_epoch,
        "inner_val_f1_macro": None if math.isnan(best_f1) else best_f1,
        "test": test_metrics,
        "edge_gates": edge_gates,
        "edge_logits": edge_logits,
        "acyclicity": acyclicity,
    }


# ---------------------------------------------------------------------------
# Stage 1: Synthetic Positive Control (Nonlinear XOR Chain CNV -> mRNA -> Prot)
# ---------------------------------------------------------------------------
