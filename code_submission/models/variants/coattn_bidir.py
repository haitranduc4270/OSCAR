"""ViLBERT-style co-attention (Table 5.12): both directions on the two proposed pairs.

Change vs ``ProposedModel``: four edges (CNV <-> mRNA, mRNA <-> RPPA) instead
of two, all reading the original tokens. Each edge adds a gated, normalized
update to its destination instead of mixing:

  delta = g * LayerNorm(enhanced - original)
  out   = original + sum of delta over incoming edges
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, Gate, PathwayEncoder

# (source, destination): destination tokens query source tokens.
EDGES = (
    ("CNV", "mRNA"),
    ("mRNA", "CNV"),
    ("mRNA", "Proteomics"),
    ("Proteomics", "mRNA"),
)


class CoAttnBidirModel(BaseLightningModel):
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
        self.delta_norm = nn.LayerNorm(token_dim, elementwise_affine=False)
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        update = {name: torch.zeros_like(z[name]) for name in OMICS}
        for (src, dst), cross, gate in zip(EDGES, self.cross_layers, self.cross_gates):
            enhanced = cross(z[dst], z[src])
            g = gate.gate(torch.cat([z[dst], enhanced], dim=-1))
            update[dst] = update[dst] + g * self.delta_norm(enhanced - z[dst])
        tokens = {name: z[name] + update[name] for name in OMICS}
        fused = torch.cat([tokens[name].mean(dim=1) for name in OMICS], dim=-1)
        return self.classifier(fused)
