"""Table 5.9: other tokenizers under the proposed fusion.

  hallmark_tokens  models/variants/hallmark_tokens.py  (50 Hallmark pathway tokens)
  vit_chunk_64     models/variants/vit_chunks.py       (64 contiguous feature chunks)

  python experiments/run_tokenizer.py
"""

from __future__ import annotations

from common import ROOT, pathway_specs, run_experiment

from models.variants.hallmark_tokens import HallmarkTokensModel
from models.variants.vit_chunks import ViTChunksModel

LABELS = {
    "hallmark_tokens": "Hallmark tokens (P = 50)",
    "vit_chunk_64": "ViT-style chunks 64×32",
}
hallmark_specs = {}  # cohort name -> Hallmark pathway specs, built once per cohort


def build_model(name, cohort):
    if name == "hallmark_tokens":
        if cohort.name not in hallmark_specs:
            hallmark_specs[cohort.name] = pathway_specs(cohort.feature_names, "hallmark")
        return HallmarkTokensModel(hallmark_specs[cohort.name], cohort.dims, **cohort.model_kwargs())
    if name == "vit_chunk_64":
        return ViTChunksModel(cohort.dims, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Tokenizer controls", LABELS, build_model, ROOT / "experiments/results/tokenizer")
