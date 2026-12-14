"""Homogenization / dilution probe: chain (2 edges) vs all-to-all (6 edges) on BRCA.

Three models, seed 42, same 5 outer folds, each test patient scored by its own fold model:
  chain        canonical gated chain CNV->mRNA->Proteomics (biomarker checkpoints, gate audit)
  chain_norm   same 2 edges routed through the normalized-residual branch used by all-to-all
  all2all      6 edges, normalized residual branch (exp2_3 unrestricted_all2all)

chain_norm vs all2all isolates topology; chain vs chain_norm isolates the update rule.

Per test patient and omic: Z (encoder tokens) and F (after cross-attention + gate, before
self-attention), each (256, 32). Metrics: effective rank (centered and uncentered), mean
off-diagonal token cosine, cross-omic cosine of token means, ||F-Z||/||Z||, attention entropy
per active edge. Per fold: linear CKA between omics and linear probes on Z/F (fit on fold
train patients, scored on the fold test patients).

Usage:
  .venv/bin/python -m experiments.round2.homogenization_probe
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import (
    _read_split_matrix, configure_runtime, evaluate, make_loader, run_epoch, run_oscar_fold, set_seed,
)
from train.token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, build_token_oscar, load_fold

OMICS = ("mRNA", "CNV", "Proteomics")
ALL_6_EDGES = [
    ("CNV", "mRNA"), ("CNV", "Proteomics"), ("mRNA", "CNV"),
    ("mRNA", "Proteomics"), ("Proteomics", "CNV"), ("Proteomics", "mRNA"),
]
VARIANT_WEIGHTS = {
    "all2all": [1.0] * 6,
    "chain_norm": [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
}
MODELS = ("chain", "chain_norm", "all2all")
CHAIN_CKPT = ROOT / "lightning_logs/token_oscar_biomarker"
WIRING_JSON = ROOT / "experiments/defense_followup/exp2_3_gate_and_wiring/gate_and_wiring_results.json"
CKPT_DIR = ROOT / "lightning_logs/homogenization_probe"
OUT_DIR = ROOT / "experiments/round2/homogenization_probe"
COHORT = "BRCA"


def build_weighted(cfg: dict, dims: dict[str, int], weights: list[float]) -> TokenOSCARModel:
    m, t = cfg["model"], cfg["train"]
    return TokenOSCARModel(
        input_dims=dims, num_classes=int(m["num_classes"]), num_tokens=256, token_dim=32, d_mid=256,
        n_heads=4, n_layers=int(m["n_layers"]), fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]), lr=float(t["lr"]), weight_decay=float(t["weight_decay"]),
        use_cross_attention=True, use_gated_fusion=True, use_original_for_proteomics=True,
        use_self_attention=True, cross_order=("CNV", "mRNA", "Proteomics"),
        cross_edges=ALL_6_EDGES, fixed_edge_weights=weights, fixed_gate_value=None,
    )


def scale_fold(fold: dict) -> dict:
    scaled = {}
    for name in OMICS:
        sc = StandardScaler().fit(fold["dev"][name])
        scaled[name] = {
            "train": sc.transform(fold["dev"][name]).astype(np.float32),
            "test": sc.transform(fold["test"][name]).astype(np.float32),
        }
    return scaled


def retrain_fixed(cfg, build, scaled, y_dev, epochs, device):
    seed, bs = int(cfg["train"]["seed"]), int(cfg["train"]["batch_size"])
    set_seed(seed)
    loader = make_loader(*(scaled[n]["train"] for n in OMICS), y_dev, bs, True, seed)
    model = build().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]),
                            weight_decay=float(cfg["train"]["weight_decay"]))
    for _ in range(epochs):
        run_epoch(model, loader, opt, device)
    return model


def get_model(name, fold_id, cfg, dims, fold, scaled, device, wiring):
    if name == "chain":
        model = build_token_oscar(cfg, dims, 256, 32, 256, 4).to(device)
        ck = torch.load(CHAIN_CKPT / f"fold_{fold_id}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        return model, {"chosen_epoch": int(ck["chosen_epoch"]), "ref_f1": float(ck["f1_macro"])}

    path = CKPT_DIR / name / f"fold_{fold_id}.pt"
    build = lambda: build_weighted(cfg, dims, VARIANT_WEIGHTS[name])  # noqa: E731
    if path.exists():
        model = build().to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        return model, {"chosen_epoch": ck["chosen_epoch"], "ref_f1": ck["ref_f1"]}

    if name == "all2all":
        row = wiring["BRCA"]["unrestricted_all2all"]["folds"][fold_id - 1]
        epoch, ref = int(row["chosen_epoch"]), float(row["test"]["f1_macro"])
    else:
        row = run_oscar_fold(cfg, dims, fold, device, MATCHED_MAX_EPOCHS, build=build)
        epoch, ref = int(row["chosen_epoch"]), float(row["test"]["f1_macro"])
    model = retrain_fixed(cfg, build, scaled, fold["y_dev"], epoch, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "dims": dims, "chosen_epoch": epoch, "ref_f1": ref}, path)
    return model, {"chosen_epoch": epoch, "ref_f1": ref}


def cross_with_attn(layer, query, kv):
    q, kvn = layer.norm_q(query), layer.norm_kv(kv)
    out, A = layer.attn(q, kvn, kvn, need_weights=True, average_attn_weights=False)
    h = query + out
    return h + layer.ffn(layer.norm_ffn(h)), A


@torch.no_grad()
def stage12(model, batch):
    """Returns Z, F (dicts of (B,T,M)) and per-edge attention (B,H,Tq,Tk) for active edges."""
    Z = {n: model.encoders[n](batch[n]) for n in OMICS}
    attn = {}
    if model.cross_edges is None:
        enh_m, attn["CNV->mRNA"] = cross_with_attn(model.cross_cnv_to_mrna, Z["mRNA"], Z["CNV"])
        enh_p, attn["mRNA->Proteomics"] = cross_with_attn(model.cross_mrna_to_prot, Z["Proteomics"], Z["mRNA"])
        Fd = {"mRNA": model.gate_mrna(Z["mRNA"], enh_m), "CNV": Z["CNV"],
              "Proteomics": model.gate_prot(Z["Proteomics"], enh_p)}
        return Z, Fd, attn
    g_edges = model.get_edge_gates()
    acc = {n: torch.zeros_like(Z[n]) for n in OMICS}
    for idx, (src, dst) in enumerate(model.cross_edges):
        if float(g_edges[idx]) == 0.0:
            continue
        enh, attn[f"{src}->{dst}"] = cross_with_attn(model.cross_layers[idx], Z[dst], Z[src])
        delta = model.edge_delta_norms[idx](enh - Z[dst])
        tok_gate = model.cross_gates[idx].gate(torch.cat([Z[dst], enh], dim=-1))
        acc[dst] = acc[dst] + g_edges[idx] * tok_gate * delta
    return Z, {n: Z[n] + acc[n] for n in OMICS}, attn


def effective_rank(X, center=True):  # (B,T,M)
    if center:
        X = X - X.mean(1, keepdim=True)
    s = torch.linalg.svdvals(X)
    p = s / s.sum(-1, keepdim=True).clamp_min(1e-12)
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1)
    return torch.exp(ent)


def mean_offdiag_cos(X):  # (B,T,M)
    T = X.shape[1]
    s = F.normalize(X, dim=-1).sum(1)
    return ((s * s).sum(-1) - T) / (T * (T - 1))


def attn_entropy(A):  # (B,H,Tq,Tk)
    H = -(A.clamp_min(1e-12).log() * A).sum(-1)
    return (H / np.log(A.shape[-1])).mean(dim=(1, 2))


def linear_cka(X, Y):  # (N,D) each
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    K, L = X @ X.T, Y @ Y.T
    return float((K * L).sum() / (np.linalg.norm(K) * np.linalg.norm(L)))


@torch.no_grad()
def extract(model, xs: dict, y: np.ndarray, device, check=False):
    """Per-patient metrics plus pooled/flat features for every omic."""
    model.eval()
    loader = make_loader(*(xs[n] for n in OMICS), y, 64, False, 0)
    per_patient: dict[str, list] = {}
    feats = {f"{k}_{n}_{p}": [] for k in ("Z", "F") for n in OMICS for p in ("mean", "flat")}
    max_err = 0.0
    captured = {}
    hook = None
    if check and model.use_self_attention:
        hook = model.fusion.register_forward_pre_hook(lambda _m, a: captured.__setitem__("seq", a[0]))

    def push(key, val):
        per_patient.setdefault(key, []).append(val.float().cpu().numpy())

    for mrna, cnv, prot, _y in loader:
        batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": prot.to(device)}
        Z, Fd, attn = stage12(model, batch)
        if check and model.use_self_attention:
            model(batch)
            seq = captured["seq"] - model.pos_embed
            T = Z["mRNA"].shape[1]
            for i, n in enumerate(OMICS):
                ref = seq[:, 1 + i * T: 1 + (i + 1) * T] - model.modality_embed[n]
                max_err = max(max_err, float((ref - Fd[n]).abs().max()))
        for n in OMICS:
            for k, X in (("Z", Z[n]), ("F", Fd[n])):
                push(f"{k}_erank_c_{n}", effective_rank(X, True))
                push(f"{k}_erank_u_{n}", effective_rank(X, False))
                push(f"{k}_offcos_{n}", mean_offdiag_cos(X))
                feats[f"{k}_{n}_mean"].append(X.mean(1).cpu().numpy())
                feats[f"{k}_{n}_flat"].append(X.flatten(1).cpu().numpy())
            push(f"upd_{n}", (Fd[n] - Z[n]).flatten(1).norm(dim=1) / Z[n].flatten(1).norm(dim=1))
        for k, D in (("Z", Z), ("F", Fd)):
            for a, b in (("mRNA", "CNV"), ("mRNA", "Proteomics"), ("CNV", "Proteomics")):
                push(f"{k}_xcos_{a}_{b}", F.cosine_similarity(D[a].mean(1), D[b].mean(1), dim=-1))
        for e, A in attn.items():
            push(f"attn_H_{e}", attn_entropy(A))
    if hook:
        hook.remove()
    pp = {k: np.concatenate(v) for k, v in per_patient.items()}
    fe = {k: np.concatenate(v) for k, v in feats.items()}
    return pp, fe, max_err


def probe(Xtr, ytr, Xte, yte, flat: bool, seed: int) -> float:
    steps = [StandardScaler()]
    if flat:
        steps.append(PCA(n_components=64, random_state=seed))
    steps.append(LogisticRegressionCV(
        Cs=[0.01, 0.1, 1.0, 10.0], cv=StratifiedKFold(5, shuffle=True, random_state=seed),
        scoring="f1_macro", max_iter=5000,
    ))
    clf = make_pipeline(*steps).fit(Xtr, ytr)
    return float(f1_score(yte, clf.predict(Xte), average="macro"))


def ms(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()), "folds": a.tolist()}


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spec = COHORTS[COHORT]
    cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    seed = int(cfg["train"]["seed"])
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in OMICS}
    wiring = json.loads(WIRING_JSON.read_text())

    fold_metrics = {m: {} for m in MODELS}
    patient_metrics = {m: {} for m in MODELS}
    model_info = {m: [] for m in MODELS}

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {n: fold["dev"][n].shape[1] for n in OMICS}
        scaled = scale_fold(fold)
        xs_tr = {n: scaled[n]["train"] for n in OMICS}
        xs_te = {n: scaled[n]["test"] for n in OMICS}
        for m in MODELS:
            model, info = get_model(m, fold_id, cfg, dims, fold, scaled, device, wiring)
            loader = make_loader(*(xs_te[n] for n in OMICS), fold["y_test"], 64, False, seed)
            info["test_f1"] = evaluate(model, loader, device)["f1_macro"]
            pp_te, fe_te, err = extract(model, xs_te, fold["y_test"], device, check=True)
            _pp_tr, fe_tr, _ = extract(model, xs_tr, fold["y_dev"], device)
            info["stage2_recon_max_abs_err"] = err
            model_info[m].append(info)
            print(f"[fold {fold_id} {m}] epoch {info['chosen_epoch']} test F1 {info['test_f1']:.4f} "
                  f"(ref {info['ref_f1']:.4f}) recon err {err:.2e}", flush=True)

            for k, v in pp_te.items():
                fold_metrics[m].setdefault(k, []).append(float(v.mean()))
                patient_metrics[m].setdefault(k, []).append(v)
            for k in ("Z", "F"):
                for a, b in (("mRNA", "CNV"), ("mRNA", "Proteomics"), ("CNV", "Proteomics")):
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_cka_{p}_{a}_{b}", []).append(
                            linear_cka(fe_te[f"{k}_{a}_{p}"], fe_te[f"{k}_{b}_{p}"]))
                for n in OMICS:
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_probe_{p}_{n}", []).append(probe(
                            fe_tr[f"{k}_{n}_{p}"], fold["y_dev"], fe_te[f"{k}_{n}_{p}"], fold["y_test"],
                            p == "flat", seed))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {m: {k: ms(v) for k, v in fold_metrics[m].items()} for m in MODELS}
    for m in MODELS:
        summary[m]["test_f1"] = ms([i["test_f1"] for i in model_info[m]])

    tests = {}
    for a, b in (("all2all", "chain_norm"), ("all2all", "chain"), ("chain_norm", "chain")):
        tests[f"{a}_vs_{b}"] = {}
        for k in patient_metrics[a]:
            if k not in patient_metrics[b]:
                continue
            xa = np.concatenate(patient_metrics[a][k])
            xb = np.concatenate(patient_metrics[b][k])
            d = xa - xb
            p = float(wilcoxon(xa, xb).pvalue) if np.any(d != 0) else 1.0
            tests[f"{a}_vs_{b}"][k] = {"median_diff": float(np.median(d)), "mean_diff": float(d.mean()), "p": p}
        for k in fold_metrics[a]:
            if "probe" in k or "cka" in k:
                d = np.array(fold_metrics[a][k]) - np.array(fold_metrics[b][k])
                tests[f"{a}_vs_{b}"][k] = {"mean_diff": float(d.mean()), "fold_diffs": d.tolist(),
                                           "n_folds_positive": int((d > 0).sum())}

    out = {"models": model_info, "summary": summary, "paired_tests": tests}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2))
    print(f"saved {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
