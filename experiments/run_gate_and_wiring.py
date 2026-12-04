"""Exp 2a (Fixed gate controls: alpha=0.5, alpha=1.0) and Exp 3 (Architectural wiring:
chained_FT with use_original_for_proteomics=False, and unrestricted all-to-all 6-edge cross-attention).
All run under the exact matched nested 5-fold protocol across BRCA, LUNG, COADREAD.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp2_3_gate_and_wiring"

ALL_6_EDGES = [
    ("CNV", "mRNA"),
    ("CNV", "Proteomics"),
    ("mRNA", "CNV"),
    ("mRNA", "Proteomics"),
    ("Proteomics", "CNV"),
    ("Proteomics", "mRNA"),
]

VARIANTS = {
    "fixed_gate_0.5": {
        "fixed_gate_value": 0.5,
        "use_original_for_proteomics": True,
        "cross_edges": None,
    },
    "fixed_gate_1.0": {
        "fixed_gate_value": 1.0,
        "use_original_for_proteomics": True,
        "cross_edges": None,
    },
    "chained_FT": {
        "fixed_gate_value": None,
        "use_original_for_proteomics": False,
        "cross_edges": None,
    },
    "unrestricted_all2all": {
        "fixed_gate_value": None,
        "use_original_for_proteomics": True,
        "cross_edges": ALL_6_EDGES,
        # Without edge weights the model takes the unweighted branch, which overwrites tokens[dst]
        # so only the last edge per destination survives. Fixed G=1.0 uses the weighted/normalized
        # residual branch that actually sums all 6 edges (same as all2all_norm_fixed in exp9).
        "fixed_edge_weights": [1.0] * 6,
    },
}


def build_variant(oscar_cfg: dict, dims: dict[str, int], vcfg: dict) -> TokenOSCARModel:
    model_cfg = oscar_cfg["model"]
    train_cfg = oscar_cfg["train"]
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
        use_original_for_proteomics=bool(vcfg["use_original_for_proteomics"]),
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
        cross_edges=vcfg["cross_edges"],
        fixed_edge_weights=vcfg.get("fixed_edge_weights"),
        fixed_gate_value=vcfg["fixed_gate_value"],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--variants", nargs="*", default=None, help="Subset of variants to (re)run; merged into existing JSON")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_path = out_dir / "gate_and_wiring_results.json"
    selected = list(args.variants) if args.variants else list(VARIANTS)

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.exists() else {}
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
        results.setdefault(cohort, {})

        for vname in selected:
            vcfg = VARIANTS[vname]
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vc=vcfg: build_variant(oscar_cfg, dims, vc),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            results[cohort][vname] = {"summary": s, "folds": rows}
            print(
                f"[Exp2/3 {cohort} {vname}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp2/3] Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
