"""Table 5.12: cross-attention patterns from other fields, on the proposed tokenizer.

  coattn_bidir     models/variants/coattn_bidir.py     ViLBERT-style, 4 edges
  decoder_primary  models/variants/decoder_primary.py  Flamingo / encoder-decoder style
  moxgate_joint    models/variants/moxgate_joint.py    MoXGATE joint attention on pooled tokens

  python experiments/run_foreign_cross.py
  python experiments/run_foreign_cross.py --variants moxgate_joint
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.coattn_bidir import CoAttnBidirModel
from models.variants.decoder_primary import DecoderPrimaryModel
from models.variants.moxgate_joint import MoXGATEJointModel

LABELS = {
    "coattn_bidir": "ViLBERT-style co-attention (4 edges)",
    "decoder_primary": "Flamingo / ED-style (mRNA ← concat)",
    "moxgate_joint": "MoXGATE-style joint (pooled tokens)",
}

# Dựng ra được cái model cần test
def build_model(name, cohort):
    if name == "coattn_bidir":
        return CoAttnBidirModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "decoder_primary":
        return DecoderPrimaryModel(cohort.pathway_specs, **cohort.model_kwargs())
    if name == "moxgate_joint":
        return MoXGATEJointModel(cohort.pathway_specs, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Cross-attention from other fields", LABELS, build_model, ROOT / "experiments/results/foreign_cross")
