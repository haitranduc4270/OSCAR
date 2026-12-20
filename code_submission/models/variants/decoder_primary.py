"""Flamingo / encoder-decoder style (Table 5.12): mRNA queries CNV and RPPA together.

Change vs ``ProposedModel``: one cross-attention instead of two edges. mRNA
tokens query the concatenation [CNV tokens, RPPA tokens]; only mRNA is
updated. The gate is a single Linear + Sigmoid (no hidden layer).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, PathwayEncoder


class DecoderPrimaryModel(BaseLightningModel):
    def __init__(
        self,
        pathway_specs: dict[str, dict],
        num_classes: int,
        token_dim: int = 32,
        n_heads: int = 4,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.num_tokens_map = dict(NUM_TOKENS)
        self.encoders = nn.ModuleDict(
            {
                name: PathwayEncoder(
                    pathway_specs[name], NUM_TOKENS[name], token_dim, UNMAPPED_DIMS[name], dropout
                )
                for name in OMICS
            }
        )
        self.cross = CrossAttention(token_dim, n_heads, dropout)
        self.gate = nn.Sequential(nn.Linear(token_dim * 2, token_dim), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        context = torch.cat([z["CNV"], z["Proteomics"]], dim=1)
        enhanced = self.cross(z["mRNA"], context)
        g = self.gate(torch.cat([z["mRNA"], enhanced], dim=-1))
        mrna = g * enhanced + (1.0 - g) * z["mRNA"]
        fused = torch.cat([mrna.mean(dim=1), z["CNV"].mean(dim=1), z["Proteomics"].mean(dim=1)], dim=-1)
        return self.classifier(fused)
