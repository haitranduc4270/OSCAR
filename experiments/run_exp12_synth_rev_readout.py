"""Exp 12: Synthetic reverse control readout diagnostic (gỡ Điểm 5).

Tests whether the 24.10% Macro-F1 of S1_control_rev_2edge (Prot->mRNA->CNV) in Exp 9
was caused by reading out only the terminal Proteomics node (which has in-degree 0 under
the reverse chain) versus an inherent failure of message passing in the reverse direction.

Evaluates 5 seeds on the exact same synthetic XOR chain (CNV -> mRNA -> Proteomics) across:
  1. S1_control_rev_2edge_prot_readout  (original Exp 9: readout_omic='Proteomics', 2-step)
  2. S1_control_rev_2edge_sym_readout   (symmetric concat [G, T, P] readout, 2-step)
  3. S1_control_rev_2edge_1step_sym     (symmetric concat [G, T, P] readout, 1-step)
  4. S1_control_rev_2edge_cnv_readout   (reverse terminal node readout_omic='CNV', 2-step)
  5. S1_control_bio_2edge_sym_readout   (forward bio chain with symmetric [G, T, P] readout, 2-step)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.run_exp9_learned_order import (
    generate_synthetic_xor_chain,
    run_fold_learned_edge,
)
from models.token_oscar import TokenOSCARModel
from oscar_utils import configure_runtime, summarize

OUT_DIR = ROOT / "experiments/defense_followup/exp12_synth_rev_readout"
RESULTS_PATH = OUT_DIR / "synth_rev_readout_results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir
    results_path = out_dir / "synth_rev_readout_results.json"

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth_cfg = {"train": {"batch_size": 64, "lr": 1.5e-3, "weight_decay": 1e-5}}
    dims = {"mRNA": 64, "CNV": 64, "Proteomics": 48}
    synth_seeds = (42, 123, 2024, 7, 99)
    max_epochs = 70

    # Edge order in ALL_DIRECTED_EDGES:
    # 0: CNV->mRNA, 1: CNV->Prot, 2: mRNA->CNV, 3: mRNA->Prot, 4: Prot->CNV, 5: Prot->mRNA
    bio_edges = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    rev_edges = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0]

    settings = {
        "S1_control_rev_2edge_prot_readout": {
            "desc": "Original Exp 9: Reverse (Prot->mRNA->CNV), 2-step, readout_omic='Proteomics'",
            "edge_cascade_steps": 2,
            "readout_omic": "Proteomics",
            "fixed_edge_weights": rev_edges,
        },
        "S1_control_rev_2edge_sym_readout": {
            "desc": "Reverse (Prot->mRNA->CNV), 2-step, symmetric concat [CNV, mRNA, Prot] readout",
            "edge_cascade_steps": 2,
            "readout_omic": None,
            "fixed_edge_weights": rev_edges,
        },
        "S1_control_rev_2edge_1step_sym": {
            "desc": "Reverse (Prot->mRNA->CNV), 1-step, symmetric concat [CNV, mRNA, Prot] readout",
            "edge_cascade_steps": 1,
            "readout_omic": None,
            "fixed_edge_weights": rev_edges,
        },
        "S1_control_rev_2edge_cnv_readout": {
            "desc": "Reverse (Prot->mRNA->CNV), 2-step, reverse-terminal readout_omic='CNV'",
            "edge_cascade_steps": 2,
            "readout_omic": "CNV",
            "fixed_edge_weights": rev_edges,
        },
        "S1_control_bio_2edge_sym_readout": {
            "desc": "Forward Bio (CNV->mRNA->Prot), 2-step, symmetric concat [CNV, mRNA, Prot] readout",
            "edge_cascade_steps": 2,
            "readout_omic": None,
            "fixed_edge_weights": bio_edges,
        },
    }

    results = {"seeds": list(synth_seeds), "max_epochs": max_epochs, "settings": {}}
    for sname, scfg in settings.items():
        t0 = time.time()
        rows = []
        for sd in synth_seeds:
            fold = generate_synthetic_xor_chain(seed=sd)

            def build_fn(sc=scfg):
                return TokenOSCARModel(
                    input_dims=dims,
                    num_classes=4,
                    num_tokens=16,
                    token_dim=32,
                    d_mid=64,
                    n_heads=4,
                    n_layers=2,
                    fusion_hidden=64,
                    dropout=0.1,
                    lr=1.5e-3,
                    weight_decay=1e-5,
                    use_cross_attention=True,
                    use_gated_fusion=True,
                    use_original_for_proteomics=True,
                    use_self_attention=False,
                    learnable_edges=False,
                    fixed_edge_weights=sc["fixed_edge_weights"],
                    edge_cascade_steps=sc["edge_cascade_steps"],
                    readout_omic=sc["readout_omic"],
                )

            row = run_fold_learned_edge(
                synth_cfg,
                fold,
                device,
                max_epochs=max_epochs,
                build=build_fn,
                seed=sd,
                reg_mode="none",
                fixed_epochs=max_epochs,
            )
            rows.append(row)

        summary = summarize(rows)
        elapsed = round(time.time() - t0, 1)
        results["settings"][sname] = {
            "desc": scfg["desc"],
            "elapsed_sec": elapsed,
            "summary": summary,
            "folds": rows,
        }
        print(
            f"[Exp12 {sname}] ({elapsed}s) "
            f"F1={summary['f1_macro_mean']*100:.2f}±{summary['f1_macro_std']*100:.2f}% "
            f"Acc={summary['accuracy_mean']*100:.2f}±{summary['accuracy_std']*100:.2f}%",
            flush=True,
        )

    results_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp12] Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
