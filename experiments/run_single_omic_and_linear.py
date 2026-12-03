"""Exp 1: Single-omic baselines (mRNA-only, CNV-only, Proteomics-only), classical linear
baselines (L2 Logistic Regression, LinearSVC), and BRCA PAM50-removed stress test.
All run under the exact matched nested 5-fold protocol.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    inner_split,
    run_oscar_fold,
    summarize,
)
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, build_token_oscar, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp1_single_omic_linear"

# Standard Parker et al. (2009) PAM50 gene symbols (including common aliases)
PAM50_GENES = {
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1",
    "CDC20", "CDC6", "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2",
    "ESR1", "EXO1", "FGFR4", "FOXA1", "FOXC1", "GPR160", "GRB7", "KIF2C",
    "KNTC2", "NDC80", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "ORC6L",
    "ORC6", "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B",
    "TYMS", "UBE2C", "UBE2T", "CDCA1", "NUF2",
}


def build_single_omic_model(
    oscar_cfg: dict,
    omic_name: str,
    dim: int,
    use_self_attention: bool = False,
) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims={omic_name: dim},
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
        use_cross_attention=False,
        use_gated_fusion=False,
        use_self_attention=use_self_attention,
    )


def run_linear_fold(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str,
    seed: int = 42,
) -> dict:
    train_idx, val_idx = inner_split(y_dev, seed)
    c_grid = [0.001, 0.01, 0.1, 1.0, 10.0]

    scaler_in = StandardScaler().fit(X_dev[train_idx])
    X_tr = scaler_in.transform(X_dev[train_idx])
    X_va = scaler_in.transform(X_dev[val_idx])

    best_c = c_grid[0]
    best_f1 = -1.0
    for c in c_grid:
        if model_type == "logreg":
            clf = LogisticRegression(C=c, max_iter=1000, random_state=seed)
        else:
            clf = LinearSVC(C=c, max_iter=5000, random_state=seed, dual="auto")
        clf.fit(X_tr, y_dev[train_idx])
        pred_va = clf.predict(X_va)
        f1 = float(f1_score(y_dev[val_idx], pred_va, average="macro"))
        if f1 > best_f1:
            best_f1 = f1
            best_c = c

    scaler_full = StandardScaler().fit(X_dev)
    X_dev_s = scaler_full.transform(X_dev)
    X_test_s = scaler_full.transform(X_test)
    if model_type == "logreg":
        clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    else:
        clf = LinearSVC(C=best_c, max_iter=5000, random_state=seed, dual="auto")
    clf.fit(X_dev_s, y_dev)
    y_pred = clf.predict(X_test_s)
    n_cls = int(max(y_dev.max(), y_test.max()) + 1)
    label_ids = list(range(n_cls))
    return {
        "chosen_C": best_c,
        "inner_val_f1_macro": best_f1,
        "test": {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_macro": float(f1_score(y_test, y_pred, average="macro", labels=label_ids)),
            "f1_per_class": [
                float(v) for v in f1_score(y_test, y_pred, average=None, labels=label_ids)
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, dict] = {}

    for cohort in ("BRCA", "LUNG", "COADREAD"):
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
        results[cohort] = {}

        # 1. Single-omic neural models
        neural_specs = [
            ("mRNA_only_mlp", "mRNA", False),
            ("mRNA_only_transformer", "mRNA", True),
            ("CNV_only_mlp", "CNV", False),
            ("Proteomics_only_mlp", "Proteomics", False),
        ]
        for key, omic, use_sa in neural_specs:
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda o=omic, sa=use_sa: build_single_omic_model(oscar_cfg, o, dims[o], sa),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            results[cohort][key] = {"summary": s, "folds": rows}
            print(
                f"[Exp1 {cohort} {key}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

        # 2. Classical linear baselines (mRNA-only and Concat 3-omics)
        for mtype in ("logreg", "linearsvc"):
            for feat_mode in ("mRNA_only", "concat_3omics"):
                key = f"{mtype}_{feat_mode}"
                rows = []
                for fid, fold in enumerate(folds, start=1):
                    if feat_mode == "mRNA_only":
                        X_dev = fold["dev"]["mRNA"]
                        X_test = fold["test"]["mRNA"]
                    else:
                        X_dev = np.concatenate(
                            [fold["dev"]["mRNA"], fold["dev"]["CNV"], fold["dev"]["Proteomics"]], axis=1
                        )
                        X_test = np.concatenate(
                            [fold["test"]["mRNA"], fold["test"]["CNV"], fold["test"]["Proteomics"]], axis=1
                        )
                    row = run_linear_fold(X_dev, fold["y_dev"], X_test, fold["y_test"], mtype, seed=42)
                    row["fold"] = fid
                    rows.append(row)
                s = summarize(rows)
                results[cohort][key] = {"summary": s, "folds": rows}
                print(
                    f"[Exp1 {cohort} {key}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                    flush=True,
                )

    # 3. BRCA PAM50-removed stress test
    spec = COHORTS["BRCA"]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {
        name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
        for name in ("mRNA", "CNV", "Proteomics")
    }
    mrna_symbols = [str(g).split("|")[0] for g in ref_cols["mRNA"]]
    keep_mask = np.array([g not in PAM50_GENES for g in mrna_symbols], dtype=bool)
    n_removed = int((~keep_mask).sum())
    print(f"[Exp1 BRCA PAM50-removed] Removing {n_removed} PAM50 genes from mRNA", flush=True)

    folds_nopam = []
    for i in range(1, 6):
        f = load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"])
        f["dev"]["mRNA"] = f["dev"]["mRNA"][:, keep_mask]
        f["test"]["mRNA"] = f["test"]["mRNA"][:, keep_mask]
        folds_nopam.append(f)
    dims_nopam = {name: folds_nopam[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}

    results["BRCA_no_PAM50"] = {"n_pam50_removed": n_removed}
    for key, builder in [
        ("mRNA_only_mlp", lambda: build_single_omic_model(oscar_cfg, "mRNA", dims_nopam["mRNA"], False)),
        ("TokenOSCAR_3omics", lambda: build_token_oscar(oscar_cfg, dims_nopam, 256, 32, 256, 4)),
    ]:
        rows = []
        for fid, fold in enumerate(folds_nopam, start=1):
            row = run_oscar_fold(oscar_cfg, dims_nopam, fold, device, MATCHED_MAX_EPOCHS, build=builder)
            row["fold"] = fid
            rows.append(row)
        s = summarize(rows)
        results["BRCA_no_PAM50"][key] = {"summary": s, "folds": rows}
        print(
            f"[Exp1 BRCA_no_PAM50 {key}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
            f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
            flush=True,
        )

    (out_dir / "single_omic_and_linear_results.json").write_text(json.dumps(results, indent=2))
    print(f"[Exp1] Saved results to {out_dir / 'single_omic_and_linear_results.json'}", flush=True)


if __name__ == "__main__":
    main()
