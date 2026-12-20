"""Table 5.11: other edge sets on the proposed stack.

  reverse  models/variants/reverse_order.py  Proteomics -> mRNA -> CNV
  all2all          models/variants/all_to_all.py          six edges, mean per destination
  all2all_concat   models/variants/all_to_all_concat.py   six edges, all six pooled and concatenated
  all2all_mixgate  models/variants/all_to_all_mixgate.py  six edges, learned gate instead of mean

  python experiments/run_wiring.py
  python experiments/run_wiring.py --variants reverse
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.all_to_all import AllToAllModel
from models.variants.all_to_all_concat import AllToAllConcatModel
from models.variants.all_to_all_mixgate import AllToAllMixGateModel
from models.variants.reverse_order import ReverseOrderModel

LABELS = {
    "reverse": "Reverse (Proteomics → mRNA → CNV)",
    "all2all": "All-to-all (6 edges, mean per destination)",
    "all2all_concat": "All-to-all (6 edges, concat all 6)",
    "all2all_mixgate": "All-to-all (6 edges, learned mix gate per destination)",
}


def build_model(name, cohort):
    if name == "reverse":
        return ReverseOrderModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "all2all":
        return AllToAllModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "all2all_concat":
        return AllToAllConcatModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "all2all_mixgate":
        return AllToAllMixGateModel(cohort.pathway_specs, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Wiring", LABELS, build_model, ROOT / "experiments/results/wiring")
