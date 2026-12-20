"""Table 5.13: every gate fixed at α = 0.5. Model: ``models/variants/fixed_gate.py``.

  python experiments/run_fixed_gate.py
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.fixed_gate import FixedGateModel

LABELS = {"fixed_gate_0.5": "Fixed gate α = 0.5"}


def build_model(name, cohort):
    return FixedGateModel(cohort.pathway_specs, **cohort.model_kwargs())


if __name__ == "__main__":
    run_experiment("Fixed gate α = 0.5", LABELS, build_model, ROOT / "experiments/results/fixed_gate")
