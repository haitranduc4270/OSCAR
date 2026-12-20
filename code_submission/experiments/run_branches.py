"""Table 5.10: cut one branch of the pathway encoder.

  no_residual  models/variants/no_residual.py  (pathway only)
  no_pathway   models/variants/no_pathway.py   (residual only)

  python experiments/run_branches.py
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.no_pathway import NoPathwayModel
from models.variants.no_residual import NoResidualModel

LABELS = {
    "no_residual": "Pathway only (cut residual)",
    "no_pathway": "Residual only (cut pathway)",
}


def build_model(name, cohort):
    if name == "no_residual":
        return NoResidualModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "no_pathway":
        return NoPathwayModel(cohort.pathway_specs, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Pathway versus residual branch", LABELS, build_model, ROOT / "experiments/results/branches")
