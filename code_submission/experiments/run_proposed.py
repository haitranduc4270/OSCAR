"""Proposed method (Table 5.8, and the Proposed row of Tables 5.9–5.15, B.2).

Model: ``models/proposed.py``.

  python experiments/run_proposed.py
  python experiments/run_proposed.py --cohorts BRCA
  python experiments/run_proposed.py --pathway-db hallmark   # -> results/proposed_hallmark
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.proposed import ProposedModel

LABELS = {"proposed": "Proposed"}


def build_model(name, cohort):
    return ProposedModel(cohort.pathway_specs, **cohort.model_kwargs())


if __name__ == "__main__":
    run_experiment("Proposed method", LABELS, build_model, ROOT / "experiments/results/proposed")
