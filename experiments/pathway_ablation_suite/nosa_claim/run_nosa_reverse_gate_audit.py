"""BRCA gate-value audit for Pathway NoSA Reverse.

Stack matches p0_p2 `nosa_reverse`:
  pw_bn_pathformer_res_all3, order Proteomics → mRNA → CNV,
  Cross+Gate, use_self_attention=False, use_self_gate=False, use_pos_embed=False,
  use_original_for_proteomics=True.

Module names are positional, not omic names:
  gate_mrna mixes the middle omic (mRNA) with cross from Proteomics.
  gate_prot mixes the last omic (CNV) with cross from original mRNA.
g > 0.5 weights the cross-attended tokens; g < 0.5 weights the original tokens.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.pathway_ablation_suite.nosa_claim.run_nosa_bio_gate_audit import (  # noqa: E402
    _summarize_gates,
)
from experiments.run_pathway_p0_p2 import VARIANTS, build_variant  # noqa: E402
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

OUT_DIR = Path(__file__).resolve().parent / "gate_audit_reverse"
P0P2_RESULTS = ROOT / "experiments/pathway_ablation_suite/p0_p2/results.json"
CLASS_NAMES = ["LumA", "LumB", "Basal", "HER2"]
# (hook key, module attr, destination omic, source omic)
GATES = (
    ("prot_to_mrna", "gate_mrna", "mRNA", "Proteomics"),
    ("mrna_to_cnv", "gate_prot", "CNV", "mRNA"),
)


def main() -> None:
    configure_runtime()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    suite = json.loads(P0P2_RESULTS.read_text())
    block = suite["BRCA"]["nosa_reverse"]
    fold_meta = block["folds"]
    chosen = {int(r["fold"]): int(r["chosen_epoch"]) for r in fold_meta}
    ref_f1 = [float(r["test"]["f1_macro"]) for r in fold_meta]
    vcfg = VARIANTS["nosa_reverse"]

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
        f"[NoSA Reverse gate audit] device={device} chosen_epochs={chosen}",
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
        model = build_variant(oscar_cfg, dims, pw_specs, vcfg).to(device)
        assert tuple(model.cross_order) == ("Proteomics", "mRNA", "CNV")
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
        for epoch_i in range(chosen_epoch):
            run_oscar_epoch(model, train_loader, optimizer, device)
            if (epoch_i + 1) % 10 == 0 or epoch_i + 1 == chosen_epoch:
                print(
                    f"[fold {fold_id}] epoch {epoch_i + 1}/{chosen_epoch}",
                    flush=True,
                )

        torch.save(
            {"state_dict": model.state_dict(), "chosen_epoch": chosen_epoch, "fold": fold_id},
            ckpt_dir / f"fold_{fold_id}.pt",
        )

        model.eval()
        captured: dict[str, list] = {key: [] for key, *_ in GATES}
        hooks = []

        def _make_hook(key: str):
            def _hook(_mod, _inp, out):
                captured[key].append(out.detach().cpu().numpy())

            return _hook

        for key, attr, _dst, _src in GATES:
            gate_mod = getattr(model, attr)
            if gate_mod.gate is None:
                raise RuntimeError(f"{attr} has no learned gate")
            hooks.append(gate_mod.gate.register_forward_hook(_make_hook(key)))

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
            f"[fold {fold_id}] epoch={chosen_epoch} F1={f1 * 100:.2f}% "
            f"(suite {ref_f1[fold_id - 1] * 100:.2f}%) Acc={acc * 100:.2f}% "
            f"n_test={len(y_test)}",
            flush=True,
        )

        for key, attr, dst, src in GATES:
            if not captured[key]:
                raise RuntimeError(f"No gate captures for {key} on fold {fold_id}")
            g_arr = np.concatenate(captured[key], axis=0)
            flat = g_arr.reshape(g_arr.shape[0], -1)
            for i in range(flat.shape[0]):
                v = flat[i]
                gate_records.append(
                    {
                        "fold": fold_id,
                        "gate": key,
                        "module": attr,
                        "dst": dst,
                        "src": src,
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

    summary = {
        "protocol": {
            "cohort": "BRCA",
            "stack": "pw_bn_pathformer_res_all3",
            "variant": "NoSA Reverse (p0_p2 nosa_reverse)",
            "use_self_attention": False,
            "use_self_gate": False,
            "use_pos_embed": False,
            "use_original_for_proteomics": True,
            "cross_order": ["Proteomics", "mRNA", "CNV"],
            "gate_meaning": (
                "out = g * enhanced + (1-g) * original; "
                "g>0.5 weights the cross-attended destination tokens"
            ),
            "gates": [
                {
                    "key": key,
                    "module": attr,
                    "edge": f"{src} → {dst}",
                    "note": "second hop reads original mRNA, not the gated mRNA",
                }
                if key == "mrna_to_cnv"
                else {"key": key, "module": attr, "edge": f"{src} → {dst}"}
                for key, attr, dst, src in GATES
            ],
            "seed": seed,
            "chosen_epochs": chosen,
            "note": "Retrained to p0_p2 chosen_epoch; no original ckpts available.",
        },
        "fold_metrics": {
            "f1_macro_mean": float(np.mean(fold_f1s)),
            "f1_macro_std": float(np.std(fold_f1s)),
            "accuracy_mean": float(np.mean(fold_accs)),
            "accuracy_std": float(np.std(fold_accs)),
            "per_fold_f1": fold_f1s,
            "per_fold_acc": fold_accs,
            "suite_reference_f1_mean": block["summary"]["f1_macro_mean"],
            "suite_per_fold_f1": ref_f1,
        },
        "gate_audit": gate_audit,
    }
    (OUT_DIR / "gate_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE] F1={np.mean(fold_f1s) * 100:.2f}±{np.std(fold_f1s) * 100:.2f}% "
        f"(suite ref {block['summary']['f1_macro_mean'] * 100:.2f}%) → {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
