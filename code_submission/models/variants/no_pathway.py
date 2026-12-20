"""Residual only (Table 5.10): proposed model with the pathway branch cut.

Change vs ``ProposedModel``: the encoder keeps only the unmapped-gene residual
branch. Pathway-mapped genes are not used, so the bottleneck is just the
residual vector (64 / 64 / 16) before expanding to tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, Gate


class ResidualEncoder(nn.Module):
    """(B, D) -> unmapped residual (U) -> (B, T, M)."""

    def __init__(self, spec: dict, num_tokens: int, token_dim: int, unmapped_dim: int, dropout: float):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)

        unmapped_idx = spec["unmapped_idx"]
        self.register_buffer("unmapped_idx", torch.tensor(unmapped_idx, dtype=torch.long))
        self.unmapped_proj = nn.Linear(len(unmapped_idx), unmapped_dim)

        self.expand = nn.Sequential(
            nn.LayerNorm(unmapped_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(unmapped_dim, self.num_tokens * self.token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.unmapped_proj(x.index_select(1, self.unmapped_idx))
        return self.expand(res).view(x.size(0), self.num_tokens, self.token_dim)


class NoPathwayModel(BaseLightningModel):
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
                name: ResidualEncoder(
                    pathway_specs[name], NUM_TOKENS[name], token_dim, UNMAPPED_DIMS[name], dropout
                )
                for name in OMICS
            }
        )
        self.cross_cnv_to_mrna = CrossAttention(token_dim, n_heads, dropout)
        self.cross_mrna_to_prot = CrossAttention(token_dim, n_heads, dropout)
        self.gate_mrna = Gate(token_dim, token_dim * 2, dropout)
        self.gate_prot = Gate(token_dim, token_dim * 2, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        mrna = self.gate_mrna(z["mRNA"], self.cross_cnv_to_mrna(z["mRNA"], z["CNV"]))
        prot = self.gate_prot(z["Proteomics"], self.cross_mrna_to_prot(z["Proteomics"], z["mRNA"]))
        tokens = {"mRNA": mrna, "CNV": z["CNV"], "Proteomics": prot}
        fused = torch.cat([tokens[name].mean(dim=1) for name in OMICS], dim=-1)
        return self.classifier(fused)
