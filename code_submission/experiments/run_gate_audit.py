"""BRCA gate-value analysis: Table 5.15 (proposed) and the reverse-order subtype values in Section 5.4.3.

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
from scipy.stats import kruskal
from sklearn.metrics import f1_score

from models.proposed import ProposedModel
from models.variants.reverse_order import ReverseOrderModel
from oscar_utils import OMIC_NAMES, configure_runtime, make_loader, run_epoch, scale_fold, set_seed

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


# =============================================================================
# Gate statistics
# =============================================================================

def save_output_to(store: list):
    """Forward hook that appends the module output (the gate values g) to ``store``."""

    def hook(_module, _inputs, output):
        store.append(output.detach().cpu().numpy())

    return hook


def gate_stats(v: np.ndarray) -> dict:
    """All gate values of one patient on one edge, flattened over tokens and dims."""
    return {
        "mean": float(v.mean()),
        "iqr": float(np.percentile(v, 75) - np.percentile(v, 25)),
        "min": float(v.min()),
        "max": float(v.max()),
        "frac_gt_0.5": float((v > 0.5).mean()),
    }


def summarize_gates(df: pd.DataFrame) -> dict:
    """Table 5.15 columns per gate, patient-mean α per subtype, and Kruskal–Wallis p across subtypes."""
    out = {}
    for gname, sub in df.groupby("gate"):
        by_class = sub.groupby("class_name")["mean"]
        out[gname] = {
            "mean_alpha": float(sub["mean"].mean()),
            "within_patient_iqr": float(sub["iqr"].mean()),
            "range_min": float(sub["min"].mean()),
            "range_max": float(sub["max"].mean()),
            "frac_gt_0.5": float(sub["frac_gt_0.5"].mean()),
            "subtype_mean_alpha": by_class.mean().to_dict(),
            "kruskal_p": float(kruskal(*[g.to_numpy() for _, g in by_class]).pvalue),
        }
        s = out[gname]
        print(
            f"[Gate {gname}] mean={s['mean_alpha']:.3f} IQR={s['within_patient_iqr']:.3f} "
            f"range=[{s['range_min']:.3f}, {s['range_max']:.3f}] frac>0.5={s['frac_gt_0.5']*100:.1f}% "
            f"KW_p={s['kruskal_p']:.2e}",
            flush=True,
        )
    return out


# =============================================================================
# Retrain each fold and record gate values on its test patients
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(AUDITS), default="proposed")
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()
    model_cls, results_path, key, out_dir, gates = AUDITS[args.variant]

    # --- setup: chosen epochs from the main run, BRCA cohort ---
    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    block = json.loads(results_path.read_text())["BRCA"][key]
    chosen = {int(r["fold"]): int(r["chosen_epoch"]) for r in block["folds"]}
    cohort = load_cohort("BRCA", args.data_root)
    seed, batch_size = int(cohort.cfg["train"]["seed"]), int(cohort.cfg["train"]["batch_size"])
    kw = cohort.model_kwargs()
    print(f"[Gate audit {args.variant}] device={device} chosen_epochs={chosen}", flush=True)

    records, fold_f1s = [], []
    for fold_id, fold in enumerate(cohort.folds, start=1):
        y_dev, y_test = fold["y_dev"], fold["y_test"]

        # --- retrain on the whole fold train for the chosen epoch (step 2 of run_oscar_fold) ---
        dev_idx = np.arange(len(y_dev))
        scaled = scale_fold(fold, dev_idx, {"train": dev_idx, "test": None})
        set_seed(seed)
        model = model_cls(cohort.pathway_specs, **kw).to(device)
        train_loader = make_loader(*(scaled[n]["train"] for n in OMIC_NAMES), y_dev, batch_size, True, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=kw["lr"], weight_decay=kw["weight_decay"])
        for _ in range(chosen[fold_id]):
            run_epoch(model, train_loader, optimizer, device)

        # --- predict on test while hooks capture g from each gate MLP ---
        model.eval()
        captured = {g: [] for g in gates}
        hooks = [
            getattr(model, module).gate.register_forward_hook(save_output_to(captured[g]))
            for g, (module, _edge) in gates.items()
        ]
        test_loader = make_loader(*(scaled[n]["test"] for n in OMIC_NAMES), y_test, batch_size, False, seed)
        preds = []
        with torch.no_grad():
            for mrna, cnv, prot, _y in test_loader:
                batch = {"mRNA": mrna.to(device), "CNV": cnv.to(device), "Proteomics": prot.to(device)}
                preds.append(model(batch).argmax(dim=1).cpu().numpy())
        for h in hooks:
            h.remove()

        # --- sanity check: F1 should match the main run ---
        fold_f1s.append(float(f1_score(y_test, np.concatenate(preds), average="macro")))
        print(f"[fold {fold_id}] epoch={chosen[fold_id]} F1={fold_f1s[-1]*100:.2f}%", flush=True)

        # --- one row per test patient and gate ---
        for g, (module, edge) in gates.items():
            values = np.concatenate(captured[g]).reshape(len(y_test), -1)
            for label, v in zip(y_test, values):
                records.append(
                    {"fold": fold_id, "gate": g, "edge": edge, "class_name": CLASS_NAMES[int(label)], **gate_stats(v)}
                )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- save per-patient rows and the summary ---
    df = pd.DataFrame(records)
    df.to_csv(out_dir / "brca_gate_coord_stats.csv", index=False)
    summary = {
        "variant": args.variant,
        "chosen_epochs": chosen,
        "f1_macro_mean": float(np.mean(fold_f1s)),
        "main_run_f1_macro_mean": block["summary"]["f1_macro_mean"],
        "gate_audit": summarize_gates(df),
    }
    (out_dir / "gate_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE] F1={np.mean(fold_f1s)*100:.2f}% (main run {block['summary']['f1_macro_mean']*100:.2f}%) -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
