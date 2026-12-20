"""Tables 5.13, 5.15: the token-wise gate removed. Model: ``models/variants/no_gate.py``.

  python experiments/run_no_gate.py
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.no_gate import NoGateModel

LABELS = {"nogate_bio": "No token-wise gate"}


def build_model(name, cohort):
    return NoGateModel(cohort.pathway_specs, **cohort.model_kwargs())


if __name__ == "__main__":
    run_experiment("Without token-wise gating", LABELS, build_model, ROOT / "experiments/results/no_gate")
