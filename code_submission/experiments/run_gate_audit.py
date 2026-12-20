"""BRCA gate audit: Table 5.14 (proposed) and Appendix B.1 (reverse order).

Each fold is retrained for the epoch chosen in the main run, then every
test patient's gate values g are recorded (out = g * enhanced + (1 - g) * original,
so g > 0.5 leans on the cross-attended tokens).

  python experiments/run_gate_audit.py                     # needs results/proposed
  python experiments/run_gate_audit.py --variant reverse   # needs results/wiring, key reverse
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from common import ROOT, load_cohort
from scipy.stats import f_oneway, kruskal
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from models.proposed import ProposedModel
from models.variants.reverse_order import ReverseOrderModel
from oscar_utils import configure_runtime, make_loader, run_epoch, set_seed

CLASS_NAMES = ["LumA", "LumB", "Basal", "HER2"]

# variant -> (model class, results file with chosen epochs, result key, out dir, {gate key: (module, edge)})
AUDITS = {
    "proposed": (
        ProposedModel,
        ROOT / "experiments/results/proposed/results.json",
        "proposed",
        ROOT / "experiments/results/gate_audit",
        {"mRNA": ("gate_mrna", "CNV → mRNA"), "Proteomics": ("gate_prot", "mRNA → Proteomics")},
    ),
    "reverse": (
        ReverseOrderModel,
        ROOT / "experiments/results/wiring/results.json",
        "reverse",
        ROOT / "experiments/results/reverse_gate_audit",
        {"prot_to_mrna": ("gate_mrna", "Proteomics → mRNA"), "mrna_to_cnv": ("gate_cnv", "mRNA → CNV")},
    ),
}


def save_output_to(store: list):
    """Forward hook that appends the module output (the gate values g) to ``store``."""

    def hook(module, inputs, output):
        store.append(output.detach().cpu().numpy())

    return hook


def gate_stats(v: np.ndarray) -> dict:
    q25, q75 = np.percentile(v, 25), np.percentile(v, 75)
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(v.min()),
        "max": float(v.max()),
        "frac_gt_0.5": float((v > 0.5).mean()),
        "frac_outside_0.45_0.55": float(((v < 0.45) | (v > 0.55)).mean()),
    }


def summarize_gates(df: pd.DataFrame) -> dict:
    out = {}
    for gname, sub in df.groupby("gate"):
        means = [g["mean"].to_numpy() for _, g in sub.groupby("class_name")]
        fracs = [g["frac_gt_0.5"].to_numpy() for _, g in sub.groupby("class_name")]
        kw = kruskal(*means)
        out[gname] = {
            "overall_mean": float(sub["mean"].mean()),
            "overall_patient_mean_std": float(sub["mean"].std()),
            "within_patient_coord_std_mean": float(sub["std"].mean()),
            "within_patient_iqr_mean": float(sub["iqr"].mean()),
            "within_patient_min_mean": float(sub["min"].mean()),
            "within_patient_max_mean": float(sub["max"].mean()),
            "frac_gt_0.5_mean": float(sub["frac_gt_0.5"].mean()),
            "frac_outside_0.45_0.55_mean": float(sub["frac_outside_0.45_0.55"].mean()),
            "kruskal_mean_stat": float(kw.statistic),
            "kruskal_mean_p": float(kw.pvalue),
            "anova_mean_p": float(f_oneway(*means).pvalue),
            "kruskal_frac_gt_0.5_p": float(kruskal(*fracs).pvalue),
            "by_subtype": sub.groupby("class_name")[["mean", "std", "iqr", "frac_gt_0.5", "frac_outside_0.45_0.55"]]
            .mean()
            .to_dict(orient="index"),
        }
        s = out[gname]
        print(
            f"[Gate {gname}] mean={s['overall_mean']:.4f} within_std={s['within_patient_coord_std_mean']:.4f} "
            f"frac>0.5={s['frac_gt_0.5_mean']*100:.2f}% KW_p={s['kruskal_mean_p']:.2e}",
            flush=True,
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(AUDITS), default="proposed")
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    model_cls, results_path, key, out_dir, gates = AUDITS[args.variant]

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ckpts").mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    block = json.loads(results_path.read_text())["BRCA"][key]
    chosen = {int(r["fold"]): int(r["chosen_epoch"]) for r in block["folds"]}
    cohort = load_cohort("BRCA", args.data_root)
    seed, batch_size = int(cohort.cfg["train"]["seed"]), int(cohort.cfg["train"]["batch_size"])
    kw = cohort.model_kwargs()
    print(f"[Gate audit {args.variant}] device={device} chosen_epochs={chosen}", flush=True)

    records, fold_f1s, fold_accs = [], [], []
    for fold_id, fold in enumerate(cohort.folds, start=1):
        scaled = {}
        for name in ("mRNA", "CNV", "Proteomics"):
            scaler = StandardScaler().fit(fold["dev"][name])
            scaled[name] = (
                scaler.transform(fold["dev"][name]).astype(np.float32),
                scaler.transform(fold["test"][name]).astype(np.float32),
            )
        y_dev, y_test = fold["y_dev"], fold["y_test"]

        set_seed(seed)
        model = model_cls(cohort.pathway_specs, **kw).to(device)
        train_loader = make_loader(*(scaled[n][0] for n in ("mRNA", "CNV", "Proteomics")), y_dev, batch_size, True, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=kw["lr"], weight_decay=kw["weight_decay"])
        for _ in range(chosen[fold_id]):
            run_epoch(model, train_loader, optimizer, device)
        torch.save(
            {"state_dict": model.state_dict(), "chosen_epoch": chosen[fold_id], "fold": fold_id},
            out_dir / "ckpts" / f"fold_{fold_id}.pt",
        )

        model.eval()
        captured = {g: [] for g in gates}
        hooks = []
        for g, (module, _edge) in gates.items():
            gate_mlp = getattr(model, module).gate
            hooks.append(gate_mlp.register_forward_hook(save_output_to(captured[g])))
        test_loader = make_loader(*(scaled[n][1] for n in ("mRNA", "CNV", "Proteomics")), y_test, batch_size, False, seed)
        preds = []
        with torch.no_grad():
            for mrna, cnv, prot, _y in test_loader:
                batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": prot.to(device)}
                preds.append(model(batch).argmax(dim=1).cpu().numpy())
        for h in hooks:
            h.remove()

        y_pred = np.concatenate(preds)
        fold_f1s.append(float(f1_score(y_test, y_pred, average="macro")))
        fold_accs.append(float(accuracy_score(y_test, y_pred)))
        print(f"[fold {fold_id}] epoch={chosen[fold_id]} F1={fold_f1s[-1]*100:.2f}% Acc={fold_accs[-1]*100:.2f}%", flush=True)

        for g, (module, edge) in gates.items():
            values = np.concatenate(captured[g]).reshape(len(y_test), -1)
            for i, v in enumerate(values):
                records.append(
                    {
                        "fold": fold_id,
                        "gate": g,
                        "module": module,
                        "edge": edge,
                        "class_idx": int(y_test[i]),
                        "class_name": CLASS_NAMES[int(y_test[i])],
                        **gate_stats(v),
                    }
                )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "brca_gate_coord_stats.csv", index=False)
    summary = {
        "protocol": {
            "cohort": "BRCA",
            "variant": args.variant,
            "gates": {g: {"module": m, "edge": e} for g, (m, e) in gates.items()},
            "seed": seed,
            "chosen_epochs": chosen,
        },
        "fold_metrics": {
            "f1_macro_mean": float(np.mean(fold_f1s)),
            "f1_macro_std": float(np.std(fold_f1s)),
            "accuracy_mean": float(np.mean(fold_accs)),
            "accuracy_std": float(np.std(fold_accs)),
            "per_fold_f1": fold_f1s,
            "per_fold_acc": fold_accs,
            "suite_reference_f1_mean": block["summary"]["f1_macro_mean"],
        },
        "gate_audit": summarize_gates(df),
    }
    (out_dir / "gate_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE] F1={np.mean(fold_f1s)*100:.2f}±{np.std(fold_f1s)*100:.2f}% "
        f"(main run {block['summary']['f1_macro_mean']*100:.2f}%) -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
