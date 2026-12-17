"""Single-assay runs of the thesis baselines (their encoders, not ours).

The pathway model already has mrna_only / cnv_only / rppa_only. MoXGATE,
DeepMoIC, MoGCN, MOGONET and moBRCA-net were only reported as 3-omic models.
This script gives each of them exactly one assay under the same matched
nested 5-fold protocol (seed 42, max 120 epochs, same optimizers).

Graph note: Wang SNF needs at least two views (the update averages the other
views; with one view that term is 0 and the graph collapses). For one assay,
MoGCN / DeepMoIC keep the same local affinity and k=20 sparsification, then
skip the cross-view iteration. MOGONET keeps its cosine k-NN on that assay;
VCDN sees one class-probability vector.

Usage:
  .venv/bin/python experiments/run_baseline_single_omic.py
  .venv/bin/python experiments/run_baseline_single_omic.py --cohort BRCA --models moxgate --omics mRNA
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.models import (
    DeepMoICModel,
    MoBRCANetModel,
    MoGCNModel,
    MOGONETModel,
    MultiOmicAE,
    _affinity_matrix,
    _normalize_adj,
    cosine_knn_adj,
)
from models.moxgate import MoXGATEModel
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    inner_split,
    run_oscar_fold,
    set_seed,
    summarize,
)
from train.baselines_matched import MOXGATE_CONFIGS, _run_batch_model_fold
from train.token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/baseline_single_omic"
OMIC_KEYS = ("mRNA", "CNV", "Proteomics")
MODELS = ("moxgate", "mobrca", "mogcn", "deepmoic", "mogonet")
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")

# Previously reported 3-omic matched numbers (docs/REPORT.md). Not re-run here.
REF_3OMIC_F1 = {
    "moxgate": {"BRCA": 87.32, "LUNG": 95.29, "COADREAD": 85.27, "avg": 89.29},
    "mogcn": {"BRCA": 81.29, "LUNG": 94.10, "COADREAD": 84.39, "avg": 86.59},
    "mogonet": {"BRCA": 74.55, "LUNG": 93.45, "COADREAD": 91.37, "avg": 86.46},
    "mobrca": {"BRCA": 83.05, "LUNG": 95.43, "COADREAD": 80.60, "avg": 86.36},
    "deepmoic": {"BRCA": 81.17, "LUNG": 92.92, "COADREAD": 80.96, "avg": 85.02},
}
# Pathway P0, same protocol (experiments/pathway_ablation_suite/p0_p2/summary.md).
REF_OURS_F1 = {
    "mRNA": {"BRCA": 88.71, "LUNG": 95.73, "COADREAD": 88.44, "avg": 90.96},
    "CNV": {"BRCA": 54.03, "LUNG": 76.49, "COADREAD": 38.04, "avg": 56.18},
    "Proteomics": {"BRCA": 80.69, "LUNG": 90.16, "COADREAD": 62.03, "avg": 77.62},
}
REF_PROPOSED_AVG = 92.30

LABELS = {
    "moxgate": "MoXGATE",
    "deepmoic": "DeepMoIC",
    "mogcn": "MoGCN",
    "mogonet": "MOGONET",
    "mobrca": "moBRCA-net",
    "mRNA": "mRNA",
    "CNV": "CNV",
    "Proteomics": "RPPA",
}


def single_view_affinity_adj(x: np.ndarray, k: int = 20) -> torch.Tensor:
    """SNF local network of one view: same kernel and k-NN, no cross-view step."""
    w = _affinity_matrix(x, k=k)
    n = w.shape[0]
    k = min(k, max(1, n - 1))
    sparse = np.zeros_like(w)
    idx = np.argpartition(-w, kth=k - 1, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    sparse[rows, idx] = w[rows, idx]
    sparse = 0.5 * (sparse + sparse.T)
    return _normalize_adj(sparse)


def _metrics(logits: torch.Tensor, y: np.ndarray) -> dict:
    preds = logits.argmax(dim=-1).detach().cpu().numpy()
    label_ids = list(range(logits.shape[-1]))
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "f1_macro": float(f1_score(y, preds, average="macro", labels=label_ids)),
        "accuracy": float(accuracy_score(y, preds)),
        "f1_per_class": f1_score(y, preds, average=None, labels=label_ids).tolist(),
    }


def _scale_one(fold: dict, omic: str, fit_idx: np.ndarray, parts: dict) -> dict:
    scaler_src = fold["dev"][omic][fit_idx]
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(scaler_src)
    scaled = {}
    for part, idx in parts.items():
        src = fold["test"][omic] if part == "test" else fold["dev"][omic][idx]
        scaled[part] = scaler.transform(src).astype(np.float32)
    return scaled


def _run_moxgate_fold(fold, omic, dims, cohort, device) -> dict:
    cfg = yaml.safe_load(open(ROOT / MOXGATE_CONFIGS[cohort]))
    mcfg, tcfg = cfg["model"], cfg["train"]

    def build():
        return MoXGATEModel(
            input_dims={omic: dims[omic]},
            num_classes=int(mcfg["num_classes"]),
            latent_dim=int(mcfg["latent_dim"]),
            encoder_hidden_dim=int(mcfg["hidden_dim"]),
            dropout=float(mcfg["dropout"]),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
        )

    return run_oscar_fold(cfg, dims, fold, device, MATCHED_MAX_EPOCHS, build=build)


def _run_mobrca_fold(fold, omic, num_classes, device) -> dict:
    topk = {omic: 1000} if omic in ("mRNA", "CNV") else None
    return _run_batch_model_fold(
        fold,
        device,
        lambda d, o=omic: MoBRCANetModel({o: d[o]}, num_classes),
        lr=1e-3,
        weight_decay=1e-4,
        topk=topk,
    )


def _run_snf_fold(fold, omic, num_classes, device, deep: bool, seed: int = 42) -> dict:
    y_dev, y_test = fold["y_dev"], fold["y_test"]
    train_idx, val_idx = inner_split(y_dev, seed)

    def fit_ae_and_graph(sc, split_a: str, split_b: str):
        x_a = sc[split_a]
        x_all = np.concatenate([sc[split_a], sc[split_b]], axis=0)
        ae = MultiOmicAE({omic: x_a.shape[1]}, latent_dim=128).to(device)
        opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-4)
        tr_t = {omic: torch.from_numpy(x_a).to(device)}
        ae.train()
        for _ in range(40):
            opt.zero_grad(set_to_none=True)
            _, recons = ae(tr_t)
            loss = F.mse_loss(recons[omic], tr_t[omic])
            loss.backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            z_all = ae.encode({omic: torch.from_numpy(x_all).to(device)})
        adj = single_view_affinity_adj(x_all, k=20).to(device)
        return z_all, adj

    def make_gcn():
        model = DeepMoICModel(128, num_classes) if deep else MoGCNModel(128, num_classes)
        return model.to(device)

    set_seed(seed)
    sc = _scale_one(fold, omic, train_idx, {"train": train_idx, "val": val_idx})
    z_all, adj = fit_ae_and_graph(sc, "train", "val")
    n_tr = len(train_idx)
    y_tr_t = torch.from_numpy(y_dev[train_idx]).long().to(device)
    gcn = make_gcn()
    opt = torch.optim.Adam(gcn.parameters(), lr=1e-2, weight_decay=5e-4)
    best_epoch, best_f1 = 1, -1.0
    for ep in range(1, MATCHED_MAX_EPOCHS + 1):
        gcn.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(gcn(z_all, adj)[:n_tr], y_tr_t)
        loss.backward()
        opt.step()
        gcn.eval()
        with torch.no_grad():
            score = _metrics(gcn(z_all, adj)[n_tr:], y_dev[val_idx])["f1_macro"]
        if score > best_f1:
            best_f1, best_epoch = score, ep

    set_seed(seed)
    dev_idx = np.arange(len(y_dev))
    sc = _scale_one(fold, omic, dev_idx, {"train": dev_idx, "test": None})
    z_all, adj = fit_ae_and_graph(sc, "train", "test")
    n_dev = len(y_dev)
    y_dev_t = torch.from_numpy(y_dev).long().to(device)
    gcn = make_gcn()
    opt = torch.optim.Adam(gcn.parameters(), lr=1e-2, weight_decay=5e-4)
    for _ in range(best_epoch):
        gcn.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(gcn(z_all, adj)[:n_dev], y_dev_t)
        loss.backward()
        opt.step()
    gcn.eval()
    with torch.no_grad():
        test_m = _metrics(gcn(z_all, adj)[n_dev:], y_test)
    return {"chosen_epoch": best_epoch, "inner_val_f1_macro": best_f1, "test": test_m}


def _run_mogonet_fold(fold, omic, num_classes, device, seed: int = 42) -> dict:
    y_dev, y_test = fold["y_dev"], fold["y_test"]
    train_idx, val_idx = inner_split(y_dev, seed)

    def make_graph(sc, a: str, b: str):
        arr = np.concatenate([sc[a], sc[b]], axis=0)
        return torch.from_numpy(arr).to(device), cosine_knn_adj(arr, k=10).to(device)

    set_seed(seed)
    sc = _scale_one(fold, omic, train_idx, {"train": train_idx, "val": val_idx})
    x, adj = make_graph(sc, "train", "val")
    n_tr = len(train_idx)
    y_tr_t = torch.from_numpy(y_dev[train_idx]).long().to(device)
    model = MOGONETModel({omic: sc["train"].shape[1]}, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_epoch, best_f1 = 1, -1.0
    for ep in range(1, MATCHED_MAX_EPOCHS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        fused, per_omic = model({omic: x}, {omic: adj})
        loss = F.cross_entropy(fused[:n_tr], y_tr_t) + F.cross_entropy(per_omic[omic][:n_tr], y_tr_t)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            score = _metrics(model({omic: x}, {omic: adj})[0][n_tr:], y_dev[val_idx])["f1_macro"]
        if score > best_f1:
            best_f1, best_epoch = score, ep

    set_seed(seed)
    dev_idx = np.arange(len(y_dev))
    sc = _scale_one(fold, omic, dev_idx, {"train": dev_idx, "test": None})
    x, adj = make_graph(sc, "train", "test")
    n_dev = len(y_dev)
    y_dev_t = torch.from_numpy(y_dev).long().to(device)
    model = MOGONETModel({omic: sc["train"].shape[1]}, num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(best_epoch):
        model.train()
        opt.zero_grad(set_to_none=True)
        fused, per_omic = model({omic: x}, {omic: adj})
        loss = F.cross_entropy(fused[:n_dev], y_dev_t) + F.cross_entropy(per_omic[omic][:n_dev], y_dev_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        test_m = _metrics(model({omic: x}, {omic: adj})[0][n_dev:], y_test)
    return {"chosen_epoch": best_epoch, "inner_val_f1_macro": best_f1, "test": test_m}


def run_cell(model_name, omic, cohort, folds, dims, num_classes, device) -> dict:
    rows = []
    for fold_id, fold in enumerate(folds, start=1):
        if model_name == "moxgate":
            row = _run_moxgate_fold(fold, omic, dims, cohort, device)
        elif model_name == "mobrca":
            row = _run_mobrca_fold(fold, omic, num_classes, device)
        elif model_name == "mogcn":
            row = _run_snf_fold(fold, omic, num_classes, device, deep=False)
        elif model_name == "deepmoic":
            row = _run_snf_fold(fold, omic, num_classes, device, deep=True)
        elif model_name == "mogonet":
            row = _run_mogonet_fold(fold, omic, num_classes, device)
        else:
            raise ValueError(model_name)
        row["fold"] = fold_id
        rows.append(row)
        print(
            f"[{cohort}][{LABELS[model_name]} {LABELS[omic]}] fold {fold_id}: "
            f"ep {row['chosen_epoch']} F1 {row['test']['f1_macro']*100:.2f} "
            f"acc {row['test']['accuracy']*100:.2f}",
            flush=True,
        )
    return {"folds": rows, "summary": summarize(rows)}


def _cell(results, model, omic, cohort, metric) -> str:
    block = results.get(cohort, {}).get(omic, {}).get(model)
    if not block:
        return "—"
    s = block["summary"]
    return f"{100.0 * s[f'{metric}_mean']:.2f}±{100.0 * s[f'{metric}_std']:.2f}"


def _avg(results, model, omic, metric) -> float | None:
    vals = []
    for cohort in COHORT_KEYS:
        block = results.get(cohort, {}).get(omic, {}).get(model)
        if not block:
            return None
        vals.append(100.0 * block["summary"][f"{metric}_mean"])
    return float(sum(vals) / len(vals))


def format_markdown(results: dict) -> str:
    lines = [
        "# Baseline single-assay (their encoders)",
        "",
        "Protocol: matched nested 5-fold, seed 42, max 120 epochs.",
        "Each baseline sees one assay. MoGCN / DeepMoIC use the single-view affinity graph (SNF kernel, k=20) because cross-view SNF is undefined for one view.",
        "3-omic numbers are the previously reported matched runs. Pathway rows are P0 (`pw_bn_pathformer_res_all3`).",
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Method | Assay | BRCA | LUNG | COADREAD | Avg F1 | Their 3-omic Avg | Δ vs their 3-omic | Our pathway same assay |",
        "|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for omic in OMIC_KEYS:
        ours = REF_OURS_F1[omic]["avg"]
        lines.append(
            f"| Pathway (ours) | {LABELS[omic]} | "
            f"{REF_OURS_F1[omic]['BRCA']:.2f} | {REF_OURS_F1[omic]['LUNG']:.2f} | "
            f"{REF_OURS_F1[omic]['COADREAD']:.2f} | {ours:.2f} | — | — | {ours:.2f} |"
        )
        for model in MODELS:
            avg = _avg(results, model, omic, "f1_macro")
            ref = REF_3OMIC_F1[model]["avg"]
            if avg is None:
                lines.append(
                    f"| {LABELS[model]} | {LABELS[omic]} | {_cell(results, model, omic, 'BRCA', 'f1_macro')} | "
                    f"{_cell(results, model, omic, 'LUNG', 'f1_macro')} | "
                    f"{_cell(results, model, omic, 'COADREAD', 'f1_macro')} | — | {ref:.2f} | — | {ours:.2f} |"
                )
                continue
            lines.append(
                f"| {LABELS[model]} | {LABELS[omic]} | {_cell(results, model, omic, 'BRCA', 'f1_macro')} | "
                f"{_cell(results, model, omic, 'LUNG', 'f1_macro')} | "
                f"{_cell(results, model, omic, 'COADREAD', 'f1_macro')} | {avg:.2f} | {ref:.2f} | "
                f"{avg - ref:+.2f} | {ours:.2f} |"
            )
        lines.append("| | | | | | | | | |")

    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Method | Assay | BRCA | LUNG | COADREAD | Avg Acc |",
        "|---|---|---|---|---|---:|",
    ]
    for omic in OMIC_KEYS:
        for model in MODELS:
            avg = _avg(results, model, omic, "accuracy")
            avg_s = "—" if avg is None else f"{avg:.2f}"
            lines.append(
                f"| {LABELS[model]} | {LABELS[omic]} | {_cell(results, model, omic, 'BRCA', 'accuracy')} | "
                f"{_cell(results, model, omic, 'LUNG', 'accuracy')} | "
                f"{_cell(results, model, omic, 'COADREAD', 'accuracy')} | {avg_s} |"
            )
    lines += [
        "",
        f"Proposed pathway 3-omic Avg F1 (reference): **{REF_PROPOSED_AVG:.2f}%**.",
        "",
    ]
    return "\n".join(lines) + "\n"


def save(results: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT_DIR / "summary.md").write_text(format_markdown(results), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", default="all")
    parser.add_argument("--models", default="all")
    parser.add_argument("--omics", default="all", help="all or mRNA,CNV,Proteomics")
    args = parser.parse_args()

    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohorts = list(COHORT_KEYS) if args.cohort == "all" else [c.strip().upper() for c in args.cohort.split(",") if c.strip()]
    models = list(MODELS) if args.models == "all" else [m.strip().lower() for m in args.models.split(",") if m.strip()]
    omics = list(OMIC_KEYS) if args.omics == "all" else [o.strip() for o in args.omics.split(",") if o.strip()]
    alias = {"rppa": "Proteomics", "proteomics": "Proteomics", "mrna": "mRNA", "cnv": "CNV"}
    omics = [alias.get(o.lower(), o) if o not in OMIC_KEYS else o for o in omics]

    out_path = OUT_DIR / "results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    for cohort in cohorts:
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        num_classes = int(oscar_cfg["model"]["num_classes"])
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index for name in OMIC_KEYS}
        folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
        dims = {k: folds[0]["dev"][k].shape[1] for k in OMIC_KEYS}
        print(f"[{cohort}] n_dev={len(folds[0]['y_dev'])} n_test={len(folds[0]['y_test'])} dims={dims}", flush=True)
        results.setdefault(cohort, {})
        for omic in omics:
            results[cohort].setdefault(omic, {})
            for model in models:
                if "summary" in results[cohort][omic].get(model, {}):
                    s = results[cohort][omic][model]["summary"]
                    print(
                        f"[{cohort}][{LABELS[model]} {LABELS[omic]}] cached "
                        f"F1 {100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f}",
                        flush=True,
                    )
                    continue
                t0 = time.time()
                results[cohort][omic][model] = run_cell(model, omic, cohort, folds, dims, num_classes, device)
                s = results[cohort][omic][model]["summary"]
                print(
                    f"[{cohort}][{LABELS[model]} {LABELS[omic]}] mean F1 "
                    f"{100*s['f1_macro_mean']:.2f}±{100*s['f1_macro_std']:.2f} "
                    f"acc {100*s['accuracy_mean']:.2f}±{100*s['accuracy_std']:.2f} "
                    f"({time.time()-t0:.0f}s)",
                    flush=True,
                )
                save(results)
    save(results)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
