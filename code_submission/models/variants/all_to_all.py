"""All-to-all (Table 5.11): all six directed edges instead of two.

Change vs ``ProposedModel``: every ordered omic pair gets its own
cross-attention + gate, all reading the original tokens. Each omic receives
two gated outputs, which are averaged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, Gate, PathwayEncoder

# (source, destination): destination tokens query source tokens.
EDGES = (
    ("CNV", "mRNA"),
    ("CNV", "Proteomics"),
    ("mRNA", "CNV"),
    ("mRNA", "Proteomics"),
    ("Proteomics", "CNV"),
    ("Proteomics", "mRNA"),
)


class AllToAllModel(BaseLightningModel):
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
        self.cross_layers = nn.ModuleList([CrossAttention(token_dim, n_heads, dropout) for _ in EDGES])
        self.cross_gates = nn.ModuleList([Gate(token_dim, token_dim * 2, dropout) for _ in EDGES])
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        incoming: dict[str, list[torch.Tensor]] = {name: [] for name in OMICS}
        for (src, dst), cross, gate in zip(EDGES, self.cross_layers, self.cross_gates):
            incoming[dst].append(gate(z[dst], cross(z[dst], z[src])))
        tokens = {name: torch.stack(incoming[name]).mean(dim=0) for name in OMICS}
        fused = torch.cat([tokens[name].mean(dim=1) for name in OMICS], dim=-1)
        return self.classifier(fused)
