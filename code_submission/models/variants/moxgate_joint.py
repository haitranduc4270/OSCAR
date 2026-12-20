"""MoXGATE-style joint attention (Table 5.12) on the proposed pathway tokens.

Change vs ``ProposedModel``: no directed edges. Each omic's tokens are
mean-pooled to one vector, the three vectors go through one joint
self-attention (Q = K = V, no residual), and a learned softmax weight per omic
averages them before the classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..moxgate import JointCrossAttention
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, PathwayEncoder


class MoXGATEJointModel(BaseLightningModel):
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
        self.joint = JointCrossAttention(token_dim, n_heads, dropout=min(dropout, 0.1))
        self.modality_logits = nn.Parameter(torch.zeros(len(OMICS)))
        self.classifier = nn.Sequential(
            nn.Linear(token_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        pooled = torch.stack([self.encoders[name](batch[name]).mean(dim=1) for name in OMICS], dim=1)
        fused = self.joint(pooled)
        w = torch.softmax(self.modality_logits, dim=0)
        return self.classifier(torch.einsum("m,bme->be", w, fused))
