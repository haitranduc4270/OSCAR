"""Appendix B.1, B.3: the proposed encoder on one assay. Model: ``models/variants/single_omic.py``.

  python experiments/run_single_omic.py
  python experiments/run_single_omic.py --variants mrna_only
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.single_omic import SingleOmicModel

LABELS = {
    "mrna_only": "mRNA only",
    "cnv_only": "CNV only",
    "rppa_only": "RPPA only",
}
OMIC = {"mrna_only": "mRNA", "cnv_only": "CNV", "rppa_only": "Proteomics"}


def build_model(name, cohort):
    return SingleOmicModel(OMIC[name], cohort.pathway_specs, **cohort.model_kwargs())


if __name__ == "__main__":
    run_experiment("Single assay", LABELS, build_model, ROOT / "experiments/results/single_omic")
