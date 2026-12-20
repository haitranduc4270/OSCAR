"""Table 5.11: other edge sets on the proposed stack.

  reverse  models/variants/reverse_order.py  Proteomics -> mRNA -> CNV
  all2all  models/variants/all_to_all.py     six edges, mean per destination

  python experiments/run_wiring.py
  python experiments/run_wiring.py --variants reverse
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.all_to_all import AllToAllModel
from models.variants.reverse_order import ReverseOrderModel

LABELS = {
    "reverse": "Reverse (Proteomics → mRNA → CNV)",
    "all2all": "All-to-all (6 edges, mean per destination)",
}


def build_model(name, cohort):
    if name == "reverse":
        return ReverseOrderModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "all2all":
        return AllToAllModel(cohort.pathway_specs, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Wiring", LABELS, build_model, ROOT / "experiments/results/wiring")
