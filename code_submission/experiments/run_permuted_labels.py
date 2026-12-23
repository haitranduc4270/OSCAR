"""Permuted-label leakage check (Appendix B.4).

BRCA labels are shuffled at random (seed 42), separately inside the train part
(``y_dev``) and the test part (``y_test``) of every fold, so labels no longer
belong to their patients. The unchanged pipeline (ProposedModel +
``run_oscar_fold``) is then run. A leak-free pipeline must score near chance
(4 classes: accuracy about the majority share, macro-F1 about 25% or lower).

  python experiments/run_permuted_labels.py
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import torch
from common import ROOT, load_cohort, run_variant

from models.proposed import ProposedModel
from oscar_utils import configure_runtime


def permute_labels(folds: list[dict], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [{**f, "y_dev": rng.permutation(f["y_dev"]), "y_test": rng.permutation(f["y_test"])} for f in folds]


def build_model(name, cohort):
    return ProposedModel(cohort.pathway_specs, **cohort.model_kwargs())


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cohort = load_cohort("BRCA")
    cohort = replace(cohort, folds=permute_labels(cohort.folds, seed=42))
    result = run_variant("proposed_permuted", cohort, build_model, cohort.cfg, device)
    out_dir = ROOT / "experiments/results/permuted_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"BRCA": {"proposed_permuted": result}}, indent=2))
    s = result["summary"]
    print(f"[permuted BRCA] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
          f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
