"""Concat (Tables 5.9, 5.12, 5.15, B.1, B.3), one vector per omic and MoXGATE + pathway (B.3).

  concat           models/variants/concat.py
  linear_1x128     models/variants/linear_one_vector.py, width 128
  linear_1x256     models/variants/linear_one_vector.py, width 256
  moxgate_pathway  models/variants/moxgate_pathway.py, trained with the MoXGATE config

  python experiments/run_suite.py
  python experiments/run_suite.py --variants concat
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.concat import ConcatModel
from models.variants.linear_one_vector import LinearOneVectorModel
from models.variants.moxgate_pathway import MoXGATEPathwayModel

LABELS = {
    "concat": "Concat (no cross-attention, no gate)",
    "linear_1x128": "One vector per omic, 1×128",
    "linear_1x256": "One vector per omic, 1×256",
    "moxgate_pathway": "MoXGATE fusion on pathway tokens",
}


def build_model(name, cohort):
    kwargs = cohort.model_kwargs()
    if name == "concat":
        return ConcatModel(cohort.pathway_specs, **kwargs)
    if name == "linear_1x128":
        return LinearOneVectorModel(cohort.dims, token_dim=128, **kwargs)
    if name == "linear_1x256":
        return LinearOneVectorModel(cohort.dims, token_dim=256, **kwargs)
    if name == "moxgate_pathway":
        cfg = cohort.moxgate_cfg()
        m, t = cfg["model"], cfg["train"]
        return MoXGATEPathwayModel(
            cohort.pathway_specs,
            num_classes=int(m["num_classes"]),
            classifier_dim=int(m["classifier_dim"]),
            attn_dropout=float(m["attn_dropout"]),
            classifier_dropout=float(m["classifier_dropout"]),
            n_heads=int(m["n_heads"]),
            joint_n_heads=int(m["joint_n_heads"]),
            lr=float(t["lr"]),
            weight_decay=float(t["weight_decay"]),
        )
    raise ValueError(name)


def train_config(name, cohort):
    # MoXGATE + pathway keeps MoXGATE's own lr / weight decay.
    return cohort.moxgate_cfg() if name == "moxgate_pathway" else cohort.cfg


if __name__ == "__main__":
    run_experiment(
        "Concat, one vector, MoXGATE + pathway",
        LABELS,
        build_model,
        ROOT / "experiments/results/suite",
        train_config=train_config,
    )
