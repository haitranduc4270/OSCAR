"""BRCA gate-value audit for Pathway NoSA Bio (tokenizer + cross+gate only).

Stack matches suite `no_self_attn` / claim NoSA Bio:
  pw_bn_pathformer_res_all3, order CNV→mRNA→Proteomics,
  use_self_attention=False, use_self_gate=False, use_pos_embed=False.

Retrains each fold for the suite-chosen epoch (no saved ckpts), hooks
gate_mrna / gate_prot on the held-out test patients, and writes the same
patient-level gate stats as exp2b.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import f_oneway, kruskal
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.run_pathway_ablation_suite import (  # noqa: E402
    UNMAPPED_DIMS,
    _default_oscar_cfg,
    build_variant,
)
from models.pathway_tokenizer import (  # noqa: E402
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from oscar_utils import (  # noqa: E402
    _read_split_matrix,
    configure_runtime,
    make_loader,
    run_epoch as run_oscar_epoch,
    set_seed,
)
from train_token_oscar_matched import COHORTS, _stems, load_fold  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "gate_audit"
SUITE_RESULTS = ROOT / "experiments/pathway_ablation_suite/results.json"
CLASS_NAMES = ["LumA", "LumB", "Basal", "HER2"]
NOSA_BIO = _default_oscar_cfg(
    use_cross_attention=True,
    use_gated_fusion=True,
    use_self_attention=False,
    use_self_gate=False,
    use_pos_embed=False,
    cross_order=("CNV", "mRNA", "Proteomics"),
)


def _summarize_gates(df_gate: pd.DataFrame) -> dict:
    gate_audit: dict = {}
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
            f"[NoSA Bio Gate={gname}] mean={gate_audit[gname]['overall_mean']:.4f}, "
            f"within_coord_std={gate_audit[gname]['within_patient_coord_std_mean']:.4f}, "
            f"IQR={gate_audit[gname]['within_patient_iqr_mean']:.4f}, "
            f"range=[{gate_audit[gname]['within_patient_min_mean']:.3f}, "
            f"{gate_audit[gname]['within_patient_max_mean']:.3f}], "
            f"frac>0.5={gate_audit[gname]['frac_gt_0.5_mean']*100:.2f}%, "
            f"KW_p(mean)={gate_audit[gname]['kruskal_mean_p']:.2e}",
            flush=True,
        )
    return gate_audit


def main() -> None:
    configure_runtime()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    suite = json.loads(SUITE_RESULTS.read_text())
    fold_meta = suite["BRCA"]["no_self_attn"]["folds"]
    chosen = {int(r["fold"]): int(r["chosen_epoch"]) for r in fold_meta}

    spec = COHORTS["BRCA"]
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
    pf_db = load_pathway_sets("pathformer")
    pw_specs = {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
        "Proteomics": build_pathway_spec(
            list(ref_cols["Proteomics"]),
            pf_db,
            feature_mapper=rppa_feature_to_genes,
        ),
    }

    gate_records: list[dict] = []
    fold_f1s: list[float] = []
    fold_accs: list[float] = []
    ckpt_dir = OUT_DIR / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[NoSA Bio gate audit] device={device} chosen_epochs={chosen}",
        flush=True,
    )

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {name: fold["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
        y_dev, y_test = fold["y_dev"], fold["y_test"]
        chosen_epoch = chosen[fold_id]

        scaled = {}
        for name in ("mRNA", "CNV", "Proteomics"):
            scaler = StandardScaler().fit(fold["dev"][name])
            scaled[name] = {
                "train": scaler.transform(fold["dev"][name]).astype(np.float32),
                "test": scaler.transform(fold["test"][name]).astype(np.float32),
            }

        set_seed(seed)
        model = build_variant("BRCA", oscar_cfg, dims, NOSA_BIO, pw_specs).to(device)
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

        torch.save(
            {"state_dict": model.state_dict(), "chosen_epoch": chosen_epoch, "fold": fold_id},
            ckpt_dir / f"fold_{fold_id}.pt",
        )

        model.eval()
        captured = {"mRNA": [], "Proteomics": []}
        hooks = []

        def _make_hook(key: str):
            def _hook(_mod, _inp, out):
                captured[key].append(out.detach().cpu().numpy())

            return _hook

        # Ordered Bio path: gate_mrna / gate_prot (not cross_edges ModuleList).
        if model.gate_mrna.gate is not None:
            hooks.append(model.gate_mrna.gate.register_forward_hook(_make_hook("mRNA")))
        if model.gate_prot.gate is not None:
            hooks.append(model.gate_prot.gate.register_forward_hook(_make_hook("Proteomics")))

        test_loader = make_loader(
            scaled["mRNA"]["test"],
            scaled["CNV"]["test"],
            scaled["Proteomics"]["test"],
            y_test,
            batch_size,
            False,
            seed,
        )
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
        print(
            f"[fold {fold_id}] epoch={chosen_epoch} F1={f1*100:.2f}% Acc={acc*100:.2f}% "
            f"n_test={len(y_test)}",
            flush=True,
        )

        for gname in ("mRNA", "Proteomics"):
            if not captured[gname]:
                raise RuntimeError(f"No gate captures for {gname} on fold {fold_id}")
            g_arr = np.concatenate(captured[gname], axis=0)  # (N_test, T, M)
            flat = g_arr.reshape(g_arr.shape[0], -1)
            for i in range(flat.shape[0]):
                v = flat[i]
                gate_records.append(
                    {
                        "fold": fold_id,
                        "gate": gname,
                        "class_idx": int(y_test[i]),
                        "class_name": CLASS_NAMES[int(y_test[i])],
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

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_gate = pd.DataFrame(gate_records)
    df_gate.to_csv(OUT_DIR / "brca_gate_coord_stats.csv", index=False)
    gate_audit = _summarize_gates(df_gate)

    # Reference: full dense TokenOSCAR exp2b (cross gates only).
    exp2b_path = ROOT / "experiments/defense_followup/exp2b_gate_audit/gate_audit_summary.json"
    exp2b = json.loads(exp2b_path.read_text()) if exp2b_path.is_file() else {}
    comparison = {}
    for gname in ("mRNA", "Proteomics"):
        comparison[gname] = {
            "nosa_bio_mean": gate_audit[gname]["overall_mean"],
            "nosa_bio_within_iqr": gate_audit[gname]["within_patient_iqr_mean"],
            "nosa_bio_frac_gt_0.5": gate_audit[gname]["frac_gt_0.5_mean"],
            "full_dense_exp2b_mean": exp2b.get(gname, {}).get("overall_mean"),
            "full_dense_exp2b_within_iqr": exp2b.get(gname, {}).get("within_patient_iqr_mean"),
            "full_dense_exp2b_frac_gt_0.5": exp2b.get(gname, {}).get("frac_gt_0.5_mean"),
        }

    summary = {
        "protocol": {
            "cohort": "BRCA",
            "stack": "pw_bn_pathformer_res_all3",
            "variant": "NoSA Bio (suite no_self_attn)",
            "use_self_attention": False,
            "use_self_gate": False,
            "use_pos_embed": False,
            "cross_order": list(NOSA_BIO["cross_order"]),
            "seed": seed,
            "chosen_epochs": chosen,
            "note": "Retrained to suite chosen_epoch; no original ckpts available.",
        },
        "fold_metrics": {
            "f1_macro_mean": float(np.mean(fold_f1s)),
            "f1_macro_std": float(np.std(fold_f1s)),
            "accuracy_mean": float(np.mean(fold_accs)),
            "accuracy_std": float(np.std(fold_accs)),
            "per_fold_f1": fold_f1s,
            "per_fold_acc": fold_accs,
            "suite_reference_f1_mean": suite["BRCA"]["no_self_attn"]["summary"]["f1_macro_mean"],
        },
        "gate_audit": gate_audit,
        "vs_full_dense_exp2b": comparison,
    }
    (OUT_DIR / "gate_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE] F1={np.mean(fold_f1s)*100:.2f}±{np.std(fold_f1s)*100:.2f}% "
        f"(suite ref {suite['BRCA']['no_self_attn']['summary']['f1_macro_mean']*100:.2f}%) "
        f"→ {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
