"""Exp 4 (5-fold OOF confusion matrices for BRCA, LUNG, COADREAD) and
Exp 2b (BRCA gate distribution & variance audit).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import f_oneway, kruskal
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    make_loader,
    run_epoch as run_oscar_epoch,
    set_seed,
)
from train_token_oscar_matched import COHORTS, _stems, build_token_oscar, load_fold

REPORT_PATH = ROOT / "bio_material/results_v2/sweep_v2_t256_m32_report.json"
BIOMARKER_CKPT_DIR = ROOT / "lightning_logs/token_oscar_biomarker"
OUT_CM = ROOT / "experiments/defense_followup/exp4_confusion_matrices"
OUT_GATE = ROOT / "experiments/defense_followup/exp2b_gate_audit"

CLASS_NAMES = {
    "BRCA": ["LumA", "LumB", "Basal", "HER2"],
    "LUNG": ["LUAD", "LUSC"],
    "COADREAD": ["CMS2", "CMS4", "CMS3", "CMS1"],
}


def plot_cm(cm: np.ndarray, labels: list[str], title: str, out_path: Path) -> None:
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("True", fontsize=11)
    ax.set_title(title, fontsize=11)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            txt = f"{cm[i, j]}\n({val*100:.1f}%)"
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_all() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--ckpt-dir", type=Path, default=BIOMARKER_CKPT_DIR)
    parser.add_argument("--out-cm", type=Path, default=OUT_CM)
    parser.add_argument("--out-gate", type=Path, default=OUT_GATE)
    args = parser.parse_args()

    out_cm = args.out_cm
    out_gate = args.out_gate
    ckpt_dir = args.ckpt_dir

    configure_runtime()
    out_cm.mkdir(parents=True, exist_ok=True)
    out_gate.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    report = json.loads(args.report.read_text())

    cm_summary = {}
    gate_records = []

    for cohort in ("BRCA", "LUNG", "COADREAD"):
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        seed = int(oscar_cfg["train"]["seed"])
        batch_size = int(oscar_cfg["train"]["batch_size"])
        lr = float(oscar_cfg["train"]["lr"])
        wd = float(oscar_cfg["train"]["weight_decay"])

        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds_report = report["cohorts"][cohort]["folds"]

        all_y_true = []
        all_y_pred = []
        fold_f1s = []
        fold_accs = []

        for fold_id in range(1, 6):
            fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
            dims = {name: fold["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
            chosen_epoch = int(folds_report[fold_id - 1]["chosen_epoch"])
            y_dev, y_test = fold["y_dev"], fold["y_test"]

            scaled = {}
            for name in ("mRNA", "CNV", "Proteomics"):
                scaler = StandardScaler().fit(fold["dev"][name])
                scaled[name] = {
                    "train": scaler.transform(fold["dev"][name]).astype(np.float32),
                    "test": scaler.transform(fold["test"][name]).astype(np.float32),
                }

            set_seed(seed)
            test_loader = make_loader(
                scaled["mRNA"]["test"],
                scaled["CNV"]["test"],
                scaled["Proteomics"]["test"],
                y_test,
                batch_size,
                False,
                seed,
            )
            model = build_token_oscar(oscar_cfg, dims, 256, 32, 256, 4).to(device)

            ckpt_path = ckpt_dir / f"fold_{fold_id}.pt"
            if cohort == "BRCA" and ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["state_dict"])
            else:
                train_loader = make_loader(
                    scaled["mRNA"]["train"],
                    scaled["CNV"]["train"],
                    scaled["Proteomics"]["train"],
                    y_dev,
                    batch_size,
                    True,
                    seed,
                )
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
                for _ in range(chosen_epoch):
                    run_oscar_epoch(model, train_loader, optimizer, device)

            model.eval()
            # Hook cross-attention gates for BRCA Exp 2b
            captured = {"mRNA": [], "Proteomics": []}
            hooks = []
            if cohort == "BRCA":
                def _make_hook(key):
                    def _hook(_mod, _inp, out):
                        captured[key].append(out.detach().cpu().numpy())
                    return _hook
                for idx, (_src, dst) in enumerate(model.cross_edges):
                    if dst in captured and model.cross_gates[idx].gate is not None:
                        hooks.append(model.cross_gates[idx].gate.register_forward_hook(_make_hook(dst)))

            preds = []
            with torch.no_grad():
                for mrna, cnv, prot, _y in test_loader:
                    batch = {
                        "mRNA": mrna.to(device),
                        "CNV": cnv.to(device),
                        "Proteomics": prot.to(device),
                    }
                    logits = model(batch)
                    preds.append(logits.argmax(dim=1).cpu().numpy())

            for h in hooks:
                h.remove()

            y_pred = np.concatenate(preds)
            f1 = float(f1_score(y_test, y_pred, average="macro"))
            acc = float(accuracy_score(y_test, y_pred))
            fold_f1s.append(f1)
            fold_accs.append(acc)
            all_y_true.append(y_test)
            all_y_pred.append(y_pred)

            if cohort == "BRCA":
                for gname in ("mRNA", "Proteomics"):
                    if not captured[gname]:
                        continue
                    g_arr = np.concatenate(captured[gname], axis=0)  # (N_test, T, M)
                    flat = g_arr.reshape(g_arr.shape[0], -1)
                    for i in range(flat.shape[0]):
                        v = flat[i]
                        gate_records.append(
                            {
                                "fold": fold_id,
                                "gate": gname,
                                "class_idx": int(y_test[i]),
                                "class_name": CLASS_NAMES["BRCA"][int(y_test[i])],
                                "mean": float(v.mean()),
                                "std": float(v.std()),
                                "q25": float(np.percentile(v, 25)),
                                "q75": float(np.percentile(v, 75)),
                                "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
                                "min": float(v.min()),
                                "max": float(v.max()),
                                "frac_gt_0.5": float((v > 0.5).mean()),
                                "frac_outside_0.45_0.55": float(((v < 0.45) | (v > 0.55)).mean()),
                            }
                        )

        y_true_all = np.concatenate(all_y_true)
        y_pred_all = np.concatenate(all_y_pred)
        labels = CLASS_NAMES[cohort]
        cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(len(labels))))
        cls_rep = classification_report(
            y_true_all, y_pred_all, target_names=labels, output_dict=True, zero_division=0
        )
        oof_f1 = float(f1_score(y_true_all, y_pred_all, average="macro"))
        oof_acc = float(accuracy_score(y_true_all, y_pred_all))

        cm_summary[cohort] = {
            "labels": labels,
            "n_samples": int(len(y_true_all)),
            "fold_f1_mean": float(np.mean(fold_f1s)),
            "fold_f1_std": float(np.std(fold_f1s)),
            "fold_acc_mean": float(np.mean(fold_accs)),
            "fold_acc_std": float(np.std(fold_accs)),
            "oof_f1_macro": oof_f1,
            "oof_accuracy": oof_acc,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_rep,
        }
        plot_cm(
            cm,
            labels,
            f"{cohort} TokenOSCAR (256x32) 5-Fold OOF\nAcc={oof_acc*100:.2f}%, Macro-F1={oof_f1*100:.2f}%",
            out_cm / f"cm_{cohort.lower()}.png",
        )
        print(
            f"[Exp4 {cohort}] Fold F1={np.mean(fold_f1s)*100:.2f}±{np.std(fold_f1s)*100:.2f}% "
            f"| OOF F1={oof_f1*100:.2f}% Acc={oof_acc*100:.2f}%",
            flush=True,
        )
        print(pd.DataFrame(cm, index=labels, columns=labels), flush=True)

    (out_cm / "confusion_matrices.json").write_text(json.dumps(cm_summary, indent=2))

    # Exp 2b gate audit summary
    df_gate = pd.DataFrame(gate_records)
    df_gate.to_csv(out_gate / "brca_gate_coord_stats.csv", index=False)
    gate_audit = {}
    for gname, sub in df_gate.groupby("gate"):
        groups_mean = [grp["mean"].to_numpy() for _, grp in sub.groupby("class_name")]
        groups_frac = [grp["frac_gt_0.5"].to_numpy() for _, grp in sub.groupby("class_name")]
        kw_mean = kruskal(*groups_mean)
        an_mean = f_oneway(*groups_mean)
        kw_frac = kruskal(*groups_frac)
        gate_audit[gname] = {
            "overall_mean": float(sub["mean"].mean()),
            "overall_patient_mean_std": float(sub["mean"].std()),
            "within_patient_coord_std_mean": float(sub["std"].mean()),
            "within_patient_iqr_mean": float(sub["iqr"].mean()),
            "within_patient_min_mean": float(sub["min"].mean()),
            "within_patient_max_mean": float(sub["max"].mean()),
            "frac_gt_0.5_mean": float(sub["frac_gt_0.5"].mean()),
            "frac_outside_0.45_0.55_mean": float(sub["frac_outside_0.45_0.55"].mean()),
            "kruskal_mean_stat": float(kw_mean.statistic),
            "kruskal_mean_p": float(kw_mean.pvalue),
            "anova_mean_p": float(an_mean.pvalue),
            "kruskal_frac_gt_0.5_p": float(kw_frac.pvalue),
            "by_subtype": sub.groupby("class_name")[
                ["mean", "std", "iqr", "frac_gt_0.5", "frac_outside_0.45_0.55"]
            ]
            .mean()
            .to_dict(orient="index"),
        }
        print(
            f"[Exp2b Gate={gname}] mean={gate_audit[gname]['overall_mean']:.4f}, "
            f"within_coord_std={gate_audit[gname]['within_patient_coord_std_mean']:.4f}, "
            f"IQR={gate_audit[gname]['within_patient_iqr_mean']:.4f}, "
            f"range=[{gate_audit[gname]['within_patient_min_mean']:.3f}, {gate_audit[gname]['within_patient_max_mean']:.3f}], "
            f"frac>0.5={gate_audit[gname]['frac_gt_0.5_mean']*100:.2f}%, "
            f"KW_p(mean)={gate_audit[gname]['kruskal_mean_p']:.2e}",
            flush=True,
        )
    (out_gate / "gate_audit_summary.json").write_text(json.dumps(gate_audit, indent=2))


if __name__ == "__main__":
    run_all()
