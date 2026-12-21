"""Table 5.9: ViT-style chunking under the proposed fusion.

  vit_chunk_64     models/variants/vit_chunks.py       (64 contiguous feature chunks)

The Hallmark row of Table 5.9 is the proposed model with the Hallmark
dictionary: ``python experiments/run_proposed.py --pathway-db hallmark``.

  python experiments/run_tokenizer.py
"""

from __future__ import annotations

from common import ROOT, run_experiment

from models.variants.vit_chunks import ViTChunksModel

LABELS = {"vit_chunk_64": "ViT-style chunks 64×32"}


def build_model(name, cohort):
    if name == "vit_chunk_64":
        return ViTChunksModel(cohort.dims, **cohort.model_kwargs())
    raise ValueError(name)


if __name__ == "__main__":
    run_experiment("Tokenizer controls", LABELS, build_model, ROOT / "experiments/results/tokenizer")
