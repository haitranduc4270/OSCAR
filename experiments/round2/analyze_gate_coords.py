"""Is the TokenGatedFusion gate input-dependent, or a learned per-position constant?

Uses the saved BRCA default checkpoints (TokenOSCAR 256x32, seed 42; lightning_logs/token_oscar_biomarker)
and the outer test fold of each model (out-of-fold patients, 511 total, each patient seen once).

For each gate (cross gate into mRNA, cross gate into Proteomics, self gate) and each fold model:
  G[n, p] = gate value of patient n at position p (p = token t x channel m, or token t for self gate)
  Two-way decomposition of the total sum of squares:
    R2_position  : variance explained by the position alone (same for all patients)  -> learned mask
    R2_patient   : variance explained by the patient mean across positions           -> patient effect
    R2_residual  : patient x position interaction (+ noise)                           -> input-dependent part
  Also R2_token_index for the cross gates (only the token index t, averaged over m).

Output: experiments/round2/results/gate_coord_decomposition.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from oscar_utils import _read_split_matrix, configure_runtime, make_loader
from sklearn.preprocessing import StandardScaler
from train_token_oscar_matched import COHORTS, _stems, build_token_oscar, load_fold

CKPT_DIR = ROOT / "lightning_logs/token_oscar_biomarker"
OUT = ROOT / "experiments/round2/results/gate_coord_decomposition.json"


def decompose(G: np.ndarray, n_tokens: int | None = None, n_channels: int | None = None) -> dict:
    """G: (N, P) gate values. Returns fractions of total sum of squares."""
    N, P = G.shape
    mu = G.mean()
    ss_tot = float(((G - mu) ** 2).sum())
    pos_mean = G.mean(axis=0)
    pat_mean = G.mean(axis=1)
    ss_pos = float(N * ((pos_mean - mu) ** 2).sum())
    ss_pat = float(P * ((pat_mean - mu) ** 2).sum())
    out = {
        "mean": float(mu),
        "sd_total": float(G.std()),
        "R2_position": ss_pos / ss_tot,
        "R2_patient": ss_pat / ss_tot,
        "R2_residual_interaction": (ss_tot - ss_pos - ss_pat) / ss_tot,
        "patient_mean_sd": float(pat_mean.std()),
    }
    if n_tokens is not None and n_channels is not None:
        G3 = G.reshape(N, n_tokens, n_channels)
        tok_mean = G3.mean(axis=(0, 2))
        ss_tok = float(N * n_channels * ((tok_mean - mu) ** 2).sum())
        out["R2_token_index_only"] = ss_tok / ss_tot
    return out


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = "BRCA"
    spec = COHORTS[cohort]
    cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in ("mRNA", "CNV", "Proteomics")}
    seed = int(cfg["train"]["seed"])
    batch_size = int(cfg["train"]["batch_size"])

    per_fold = {}
    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {n: fold["dev"][n].shape[1] for n in ("mRNA", "CNV", "Proteomics")}
        scaled = {}
        for n in ("mRNA", "CNV", "Proteomics"):
            sc = StandardScaler().fit(fold["dev"][n])
            scaled[n] = sc.transform(fold["test"][n]).astype(np.float32)
        model = build_token_oscar(cfg, dims, 256, 32, 256, 4).to(device)
        ckpt = torch.load(CKPT_DIR / f"fold_{fold_id}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        # Default architecture (no custom cross_edges): CNV->mRNA gate is gate_mrna, mRNA->Proteomics gate is gate_prot.
        captured = {"cross_mRNA": [], "cross_Proteomics": [], "self": []}
        hooks = [
            model.gate_mrna.gate.register_forward_hook(
                lambda _m, _i, o: captured["cross_mRNA"].append(o.detach().cpu().numpy())),
            model.gate_prot.gate.register_forward_hook(
                lambda _m, _i, o: captured["cross_Proteomics"].append(o.detach().cpu().numpy())),
            model.self_gate.gate.register_forward_hook(
                lambda _m, _i, o: captured["self"].append(o.detach().cpu().numpy())),
        ]

        y_test = fold["y_test"]
        loader = make_loader(scaled["mRNA"], scaled["CNV"], scaled["Proteomics"], y_test, batch_size, False, seed)
        with torch.no_grad():
            for mrna, cnv, prot, _y in loader:
                model({"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": prot.to(device)})
        for h in hooks:
            h.remove()

        res = {}
        for key, arrs in captured.items():
            A = np.concatenate(arrs, axis=0)  # (N, T, M) or (N, 769, M)
            N = A.shape[0]
            if key.startswith("cross"):
                res[key] = decompose(A.reshape(N, -1), n_tokens=A.shape[1], n_channels=A.shape[2])
            else:
                res[key] = decompose(A.reshape(N, -1), n_tokens=A.shape[1], n_channels=A.shape[2])
            res[key]["n_patients"] = int(N)
            res[key]["shape_per_patient"] = list(A.shape[1:])
        per_fold[f"fold_{fold_id}"] = res
        print(f"[fold {fold_id}] " + " | ".join(
            f"{k}: pos={v['R2_position']:.3f} pat={v['R2_patient']:.3f} resid={v['R2_residual_interaction']:.3f}"
            for k, v in res.items()), flush=True)

    summary = {}
    for key in ("cross_mRNA", "cross_Proteomics", "self"):
        vals = [per_fold[f][key] for f in per_fold]
        summary[key] = {
            m: float(np.mean([v[m] for v in vals])) for m in
            ("R2_position", "R2_patient", "R2_residual_interaction", "mean")
        }
        summary[key]["R2_position_sd_over_folds"] = float(np.std([v["R2_position"] for v in vals]))
        if "R2_token_index_only" in vals[0]:
            summary[key]["R2_token_index_only"] = float(np.mean([v["R2_token_index_only"] for v in vals]))
    print("SUMMARY (mean over 5 fold models):", json.dumps(summary, indent=2), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"per_fold": per_fold, "summary": summary}, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
