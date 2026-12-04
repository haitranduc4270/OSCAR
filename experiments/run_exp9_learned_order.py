"""Exp 9: Learnable Directed Edge-Gated TokenOSCAR.

Stage 1 (--stage synthetic):
  Positive-control validation on synthetic 3-omic data with ground-truth
  nonlinear gating chain CNV -> mRNA -> Proteomics (0 -> 1 -> 2):
    - Single omics (CNV, mRNA, Proteomics) and linear concatenation all score ~25% (chance).
    - Resolving class factor `a` requires cross-omic interaction {CNV, mRNA}.
    - Resolving class factor `b` requires cross-omic interaction {mRNA, Proteomics}.
    - {CNV, Proteomics} has zero shared signal (pure noise edge).
  Tests:
    - S1 (Directed 2-step cascade, terminal readout on Proteomics, no self-attn):
      verifies exact directed recovery of (CNV->mRNA, mRNA->Proteomics) vs controls.
    - S2 (Symmetric 3-omic concat readout, 1-step, no self-attn):
      tests skeleton recovery ({CNV,mRNA} and {mRNA,Prot} vs {CNV,Prot}) & direction symmetry.
    - S3 (Full TokenOSCAR with 2-layer self-attention):
      compares L1+DAG (shows self-attention shortcut collapse to G=0) vs Budget2+DAG
      (unbiased 2-edge DAG constraint that prevents all-zero collapse).

Stage 2 (--stage tcga):
  Real multi-omic cohorts (BRCA, LUNG, COADREAD) under the exact matched nested
  5-fold protocol across 3 seeds (42, 123, 2024; 15 folds/cohort), comparing:
    - all2all_norm_fixed     (6 fixed edges G=1.0, matched normalized residual control)
    - learned_edge_free      (6 learnable edges, pure CE: no edge penalty)
    - learned_edge_budget2   (6 learnable edges, exact 2-edge budget + 3-node DAG + binarization)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import ALL_DIRECTED_EDGES, TokenOSCARModel
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    inner_split,
    make_loader,
    set_seed,
    summarize,
)
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp9_learned_order"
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

def generate_synthetic_xor_chain(
    n_samples: int = 800,
    d_cnv: int = 64,
    d_mrna: int = 64,
    d_prot: int = 48,
    seed: int = 42,
    signal_scale: float = 2.5,
    noise_std: float = 0.5,
) -> dict:
    """Synthetic 4-class 3-omic dataset with strict nonlinear chain CNV -> mRNA -> Proteomics:
    - Independent latent binary factors c, z1, m, z2 in {-1, +1}.
    - Class factors: a = c * z1 (requires CNV x mRNA), b = m * z2 (requires mRNA x Proteomics).
    - Label y = 2*(a > 0) + (b > 0) in {0, 1, 2, 3}.
    - CNV        observes c   only -> zero marginal info about a, b, or y (~25% F1).
    - mRNA       observes (z1, m)  -> zero marginal info about a, b, or y (~25% F1).
    - Proteomics observes z2  only -> zero marginal info about a, b, or y (~25% F1).
    - Linear concat of all 3 omics -> also ~25% F1 (pure XOR interaction).
    - {CNV, Proteomics} shares ZERO latent factors (edges CNV<->Prot carry pure noise).
    """
    rng = np.random.default_rng(seed)
    c = rng.choice([-1.0, 1.0], size=(n_samples, 1))
    z1 = rng.choice([-1.0, 1.0], size=(n_samples, 1))
    m = rng.choice([-1.0, 1.0], size=(n_samples, 1))
    z2 = rng.choice([-1.0, 1.0], size=(n_samples, 1))

    a = (c * z1).ravel()
    b = (m * z2).ravel()
    y = 2 * (a > 0).astype(np.int64) + (b > 0).astype(np.int64)

    def unit_vec(dim: int) -> np.ndarray:
        v = rng.normal(0.0, 1.0, size=(1, dim))
        return v / np.linalg.norm(v) * math.sqrt(dim / 8.0)

    w_c = unit_vec(d_cnv)
    w_z1 = unit_vec(d_mrna)
    w_m = unit_vec(d_mrna)
    # Make w_m orthogonal to w_z1
    w_m = w_m - (w_m @ w_z1.T) / (w_z1 @ w_z1.T) * w_z1
    w_m = w_m / np.linalg.norm(w_m) * math.sqrt(d_mrna / 8.0)
    w_z2 = unit_vec(d_prot)

    x_cnv = signal_scale * (c @ w_c) + rng.normal(0.0, noise_std, size=(n_samples, d_cnv))
    x_mrna = (
        signal_scale * (z1 @ w_z1)
        + signal_scale * (m @ w_m)
        + rng.normal(0.0, noise_std, size=(n_samples, d_mrna))
    )
    x_prot = signal_scale * (z2 @ w_z2) + rng.normal(0.0, noise_std, size=(n_samples, d_prot))

    n_dev = int(0.8 * n_samples)
    idx = rng.permutation(n_samples)
    dev_idx, test_idx = idx[:n_dev], idx[n_dev:]
    return {
        "dev": {"CNV": x_cnv[dev_idx], "mRNA": x_mrna[dev_idx], "Proteomics": x_prot[dev_idx]},
        "test": {"CNV": x_cnv[test_idx], "mRNA": x_mrna[test_idx], "Proteomics": x_prot[test_idx]},
        "y_dev": y[dev_idx],
        "y_test": y[test_idx],
    }


def run_synthetic_positive_control(device: torch.device) -> dict:
    print("\n" + "=" * 72, flush=True)
    print("STAGE 1: SYNTHETIC POSITIVE CONTROL (XOR Chain: CNV -> mRNA -> Prot)", flush=True)
    print("=" * 72, flush=True)

    synth_probe = generate_synthetic_xor_chain(seed=42)
    single_sanity = {}
    for omic in ("CNV", "mRNA", "Proteomics"):
        sc = StandardScaler().fit(synth_probe["dev"][omic])
        clf = LogisticRegression(max_iter=500).fit(sc.transform(synth_probe["dev"][omic]), synth_probe["y_dev"])
        pred = clf.predict(sc.transform(synth_probe["test"][omic]))
        single_sanity[omic] = float(f1_score(synth_probe["y_test"], pred, average="macro"))
    scalers = {o: StandardScaler().fit(synth_probe["dev"][o]) for o in ("CNV", "mRNA", "Proteomics")}
    x_tr_all = np.hstack([scalers[o].transform(synth_probe["dev"][o]) for o in ("CNV", "mRNA", "Proteomics")])
    x_te_all = np.hstack([scalers[o].transform(synth_probe["test"][o]) for o in ("CNV", "mRNA", "Proteomics")])
    clf_all = LogisticRegression(max_iter=500).fit(x_tr_all, synth_probe["y_dev"])
    single_sanity["Concat_3omics_LogReg"] = float(
        f1_score(synth_probe["y_test"], clf_all.predict(x_te_all), average="macro")
    )
    print(f"  [Sanity LogReg F1 %] { {k: round(v*100, 1) for k, v in single_sanity.items()} }", flush=True)

    synth_cfg = {"train": {"batch_size": 64, "lr": 1.5e-3, "weight_decay": 1e-5}}
    dims = {"mRNA": 64, "CNV": 64, "Proteomics": 48}
    synth_seeds = (42, 123, 2024, 7, 99)
    max_epochs = 70

    settings = {
        "S1_control_bio_2edge": {
            "desc": "Oracle fixed 2-edge (CNV->mRNA, mRNA->Prot), 2-step cascade, terminal readout",
            "use_self_attention": False,
            "edge_cascade_steps": 2,
            "readout_omic": "Proteomics",
            "fixed_edge_weights": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        },
        "S1_control_rev_2edge": {
            "desc": "Wrong fixed 2-edge (Prot->mRNA, mRNA->CNV), 2-step cascade, terminal readout",
            "use_self_attention": False,
            "edge_cascade_steps": 2,
            "readout_omic": "Proteomics",
            "fixed_edge_weights": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        },
        "S1_learned_l1_dag": {
            "desc": "Learnable 6 edges (L1+DAG), 2-step cascade, terminal readout on Proteomics",
            "use_self_attention": False,
            "edge_cascade_steps": 2,
            "readout_omic": "Proteomics",
            "reg_mode": "l1_dag",
            "lam1": 0.05,
            "lam2": 0.15,
            "edge_lr": 0.08,
        },
        "S1_learned_budget2_dag": {
            "desc": "Learnable 6 edges (Budget2+DAG), 2-step cascade, terminal readout on Proteomics",
            "use_self_attention": False,
            "edge_cascade_steps": 2,
            "readout_omic": "Proteomics",
            "reg_mode": "budget_dag",
            "lam1": 0.10,
            "lam2": 0.25,
            "lam_bin": 0.05,
            "edge_lr": 0.08,
        },
        "S2_symmetric_readout_budget2": {
            "desc": "Learnable 6 edges (Budget2+DAG), 1-step parallel, symmetric 3-omic concat readout",
            "use_self_attention": False,
            "edge_cascade_steps": 1,
            "readout_omic": None,
            "reg_mode": "budget_dag",
            "lam1": 0.10,
            "lam2": 0.25,
            "lam_bin": 0.05,
            "edge_lr": 0.08,
        },
        "S3_full_selfattn_l1_dag": {
            "desc": "Full TokenOSCAR (+2-layer self-attn) with L1+DAG (demonstrates shortcut collapse)",
            "use_self_attention": True,
            "edge_cascade_steps": 1,
            "readout_omic": None,
            "reg_mode": "l1_dag",
            "lam1": 0.05,
            "lam2": 0.15,
            "edge_lr": 0.08,
        },
        "S3_full_selfattn_budget2_dag": {
            "desc": "Full TokenOSCAR (+2-layer self-attn) with Budget2+DAG (prevents zero-collapse)",
            "use_self_attention": True,
            "edge_cascade_steps": 1,
            "readout_omic": None,
            "reg_mode": "budget_dag",
            "lam1": 0.10,
            "lam2": 0.25,
            "lam_bin": 0.05,
            "edge_lr": 0.08,
        },
    }

    synth_results = {"sanity_logreg_f1": single_sanity, "settings": {}}
    for sname, scfg in settings.items():
        t0 = time.time()
        rows = []
        for sd in synth_seeds:
            fold = generate_synthetic_xor_chain(seed=sd)
            fixed_w = scfg.get("fixed_edge_weights")
            learnable = fixed_w is None

            def build_fn(sc=scfg, fw=fixed_w, lrn=learnable):
                return TokenOSCARModel(
                    input_dims=dims,
                    num_classes=4,
                    num_tokens=16,
                    token_dim=32,
                    d_mid=64,
                    n_heads=4,
                    n_layers=2,
                    fusion_hidden=64,
                    dropout=0.1,
                    lr=1.5e-3,
                    weight_decay=1e-5,
                    use_cross_attention=True,
                    use_gated_fusion=True,
                    use_original_for_proteomics=True,
                    use_self_attention=sc["use_self_attention"],
                    learnable_edges=lrn,
                    fixed_edge_weights=fw,
                    edge_cascade_steps=sc["edge_cascade_steps"],
                    readout_omic=sc["readout_omic"],
                )

            row = run_fold_learned_edge(
                synth_cfg,
                fold,
                device,
                max_epochs=max_epochs,
                build=build_fn,
                seed=sd,
                reg_mode=str(scfg.get("reg_mode", "none")),
                lam1=float(scfg.get("lam1", 0.0)),
                lam2=float(scfg.get("lam2", 0.0)),
                lam_bin=float(scfg.get("lam_bin", 0.0)),
                edge_lr=float(scfg.get("edge_lr", 0.08)),
                tau_start=1.0,
                tau_end=0.25,
                warmup_epochs=10,
                fixed_epochs=max_epochs,
            )
            rows.append(row)

        summary = summarize(rows)
        gate_summary = {}
        for ename in EDGE_NAMES:
            vals = np.array([r["edge_gates"][ename] for r in rows])
            gate_summary[ename] = {
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "frac_gt_0.5": float((vals > 0.5).mean()),
                "values": [float(v) for v in vals],
            }

        exact_bio = 0
        top2_bio = 0
        exact_skeleton = 0
        for r in rows:
            g = r["edge_gates"]
            top2 = sorted(g.keys(), key=lambda k: g[k], reverse=True)[:2]
            if set(top2) == {"CNV->mRNA", "mRNA->Proteomics"}:
                top2_bio += 1
                if g["CNV->mRNA"] > 0.5 and g["mRNA->Proteomics"] > 0.5 and all(
                    g[k] < 0.5 for k in EDGE_NAMES if k not in ("CNV->mRNA", "mRNA->Proteomics")
                ):
                    exact_bio += 1
            # True undirected skeleton: one edge from {CNV,mRNA}, one from {mRNA,Prot}, none from {CNV,Prot}
            pair01 = max(g["CNV->mRNA"], g["mRNA->CNV"])
            pair12 = max(g["mRNA->Proteomics"], g["Proteomics->mRNA"])
            pair02 = max(g["CNV->Proteomics"], g["Proteomics->CNV"])
            if pair01 > 0.5 and pair12 > 0.5 and pair02 < 0.5:
                exact_skeleton += 1

        synth_results["settings"][sname] = {
            "desc": scfg["desc"],
            "summary": summary,
            "edge_gates_summary": gate_summary,
            "top2_bio_recovery_rate": top2_bio / len(rows),
            "exact_bio_recovery_rate": exact_bio / len(rows),
            "exact_skeleton_recovery_rate": exact_skeleton / len(rows),
            "elapsed_sec": round(time.time() - t0, 1),
            "folds": rows,
        }
        g_str = " | ".join(f"{e}:{gate_summary[e]['mean']:.2f}" for e in EDGE_NAMES)
        print(
            f"  [{sname}] ({time.time()-t0:.0f}s) "
            f"F1={summary['f1_macro_mean']*100:.2f}±{summary['f1_macro_std']*100:.2f}% "
            f"| exact_bio={exact_bio}/{len(rows)} skeleton={exact_skeleton}/{len(rows)}\n"
            f"     G: {g_str}",
            flush=True,
        )

    return synth_results


# ---------------------------------------------------------------------------
# Stage 2: Real TCGA Cohorts (BRCA, LUNG, COADREAD) x 3 seeds x 5 folds
# ---------------------------------------------------------------------------

def run_tcga_learned_edges(
    device: torch.device,
    cohorts: list[str],
    seeds: tuple[int, ...],
    out_path: Path | None = None,
    payload: dict | None = None,
) -> dict:
    print("\n" + "=" * 72, flush=True)
    print(f"STAGE 2: TCGA LEARNABLE DIRECTED EDGES | cohorts={cohorts} seeds={seeds}", flush=True)
    print("=" * 72, flush=True)

    variants = {
        "all2all_norm_fixed": {
            "desc": "All 6 directed edges fixed at G=1.0 (matched residual-normalized control)",
            "learnable_edges": False,
            "fixed_edge_weights": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "reg_mode": "none",
            "lam1": 0.0,
            "lam2": 0.0,
            "lam_bin": 0.0,
        },
        "fixed_hub_2edge": {
            "desc": "Fixed mRNA hub 2-edge (mRNA->CNV, mRNA->Proteomics) G=1 (weighted residual control)",
            "learnable_edges": False,
            "fixed_edge_weights": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            "reg_mode": "none",
            "lam1": 0.0,
            "lam2": 0.0,
            "lam_bin": 0.0,
        },
        "learned_edge_free": {
            "desc": "6 learnable directed edge gates, pure CE (no edge regularization)",
            "learnable_edges": True,
            "fixed_edge_weights": None,
            "reg_mode": "none",
            "lam1": 0.0,
            "lam2": 0.0,
            "lam_bin": 0.0,
            "edge_lr": 0.05,
        },
        "learned_edge_budget2_dag": {
            "desc": "6 learnable directed edge gates, unbiased 2-edge budget + exact 3-node DAG + binarization",
            "learnable_edges": True,
            "fixed_edge_weights": None,
            "reg_mode": "budget_dag",
            "lam1": 0.10,
            "lam2": 0.25,
            "lam_bin": 0.05,
            "edge_lr": 0.05,
        },
    }

    tcga_results: dict[str, dict] = dict((payload or {}).get("tcga", {}))
    for cohort in cohorts:
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
        dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
        tcga_results.setdefault(cohort, {})

        model_cfg = oscar_cfg["model"]
        train_cfg = oscar_cfg["train"]

        for vname, vcfg in variants.items():
            if vname in tcga_results[cohort]:
                print(f"  [SKIP] {cohort} | {vname} already saved", flush=True)
                continue
            t0 = time.time()
            all_rows = []
            per_seed_summaries = {}

            for sd in seeds:
                seed_rows = []
                for fid, fold in enumerate(folds, start=1):
                    def build_fn(vc=vcfg):
                        return TokenOSCARModel(
                            input_dims=dims,
                            num_classes=int(model_cfg["num_classes"]),
                            num_tokens=256,
                            token_dim=32,
                            d_mid=256,
                            n_heads=4,
                            n_layers=int(model_cfg["n_layers"]),
                            fusion_hidden=int(model_cfg["fusion_hidden"]),
                            dropout=float(model_cfg["dropout"]),
                            lr=float(train_cfg["lr"]),
                            weight_decay=float(train_cfg["weight_decay"]),
                            use_cross_attention=True,
                            use_gated_fusion=True,
                            use_original_for_proteomics=True,
                            use_self_attention=True,
                            learnable_edges=vc["learnable_edges"],
                            fixed_edge_weights=vc["fixed_edge_weights"],
                        )

                    row = run_fold_learned_edge(
                        oscar_cfg,
                        fold,
                        device,
                        max_epochs=MATCHED_MAX_EPOCHS,
                        build=build_fn,
                        seed=sd,
                        reg_mode=str(vcfg["reg_mode"]),
                        lam1=float(vcfg["lam1"]),
                        lam2=float(vcfg["lam2"]),
                        lam_bin=float(vcfg["lam_bin"]),
                        edge_lr=float(vcfg.get("edge_lr", 0.05)),
                        tau_start=1.0,
                        tau_end=0.25,
                        warmup_epochs=15,
                    )
                    row["fold"] = fid
                    seed_rows.append(row)
                    all_rows.append(row)
                per_seed_summaries[str(sd)] = summarize(seed_rows)

            pooled_summary = summarize(all_rows)
            gate_summary = {}
            top2_counts = {e: 0 for e in EDGE_NAMES}
            top1_counts = {e: 0 for e in EDGE_NAMES}
            for r in all_rows:
                g = r["edge_gates"]
                ranked = sorted(EDGE_NAMES, key=lambda k: g[k], reverse=True)
                top1_counts[ranked[0]] += 1
                top2_counts[ranked[0]] += 1
                top2_counts[ranked[1]] += 1

            for ename in EDGE_NAMES:
                vals = np.array([r["edge_gates"][ename] for r in all_rows])
                gate_summary[ename] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "frac_gt_0.5": float((vals > 0.5).mean()),
                    "top1_freq": top1_counts[ename] / len(all_rows),
                    "top2_freq": top2_counts[ename] / len(all_rows),
                }

            elapsed = time.time() - t0
            tcga_results[cohort][vname] = {
                "desc": vcfg["desc"],
                "pooled_summary": pooled_summary,
                "per_seed_summary": per_seed_summaries,
                "edge_gates_summary": gate_summary,
                "mean_acyclicity": float(np.mean([r["acyclicity"] for r in all_rows])),
                "elapsed_sec": round(elapsed, 1),
                "folds": all_rows,
            }
            g_str = " | ".join(
                f"{e}:{gate_summary[e]['mean']:.2f}({gate_summary[e]['frac_gt_0.5']*100:.0f}%)"
                for e in EDGE_NAMES
            )
            print(
                f"  [{cohort} | {vname}] ({elapsed:.0f}s) "
                f"15-fold F1={pooled_summary['f1_macro_mean']*100:.2f}±{pooled_summary['f1_macro_std']*100:.2f}% "
                f"Acc={pooled_summary['accuracy_mean']*100:.2f}±{pooled_summary['accuracy_std']*100:.2f}% "
                f"| seed42 F1={per_seed_summaries[str(seeds[0])]['f1_macro_mean']*100:.2f}%\n"
                f"     G(mean, >0.5%): {g_str}",
                flush=True,
            )
            if out_path is not None and payload is not None:
                payload["tcga"] = tcga_results
                out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return tcga_results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["synthetic", "tcga", "all"], default="all")
    parser.add_argument("--cohorts", default="BRCA,LUNG,COADREAD")
    parser.add_argument("--seeds", default="42,123,2024")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Exp9] device={device}", flush=True)

    out_path = args.out_dir / "exp9_learned_order_results.json"
    payload: dict = {}
    if out_path.exists():
        payload = json.loads(out_path.read_text(encoding="utf-8"))

    if args.stage in ("synthetic", "all"):
        payload["synthetic"] = run_synthetic_positive_control(device)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.stage in ("tcga", "all"):
        cohorts = [c.strip().upper() for c in args.cohorts.split(",") if c.strip()]
        seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
        payload["tcga"] = run_tcga_learned_edges(
            device, cohorts=cohorts, seeds=seeds, out_path=out_path, payload=payload
        )
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[Exp9] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
