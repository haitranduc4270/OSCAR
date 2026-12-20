"""Single assay (Appendix B.1, B.3): proposed encoder on one omic only.

Change vs ``ProposedModel``: only one omic (``mRNA``, ``CNV`` or
``Proteomics``) is encoded. With one assay there is nothing to cross-attend,
so the model is encoder -> mean-pool -> classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, UNMAPPED_DIMS, PathwayEncoder


class SingleOmicModel(BaseLightningModel):
    def __init__(
        self,
        omic: str,
        pathway_specs: dict[str, dict],
        num_classes: int,
        token_dim: int = 32,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.omic = omic
        self.num_tokens_map = {omic: NUM_TOKENS[omic]}
        self.encoders = nn.ModuleDict(
            {
                omic: PathwayEncoder(
                    pathway_specs[omic], NUM_TOKENS[omic], token_dim, UNMAPPED_DIMS[omic], dropout
                )
            }
        )
        self.classifier = nn.Sequential(
            nn.Linear(token_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = self.encoders[self.omic](batch[self.omic])
        return self.classifier(z.mean(dim=1))
