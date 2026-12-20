"""Pathway only (Table 5.10): proposed model with the residual branch cut.

Change vs ``ProposedModel``: the encoder keeps only the sparse gene -> pathway
layer. Genes outside every pathway are dropped, so the bottleneck is the
1,497 pathway scores alone before expanding to tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, CrossAttention, Gate


class PathwayOnlyEncoder(nn.Module):
    """(B, D) -> pathway scores (P) -> (B, T, M)."""

    def __init__(self, spec: dict, num_tokens: int, token_dim: int, dropout: float):
        super().__init__()
        self.num_pathways = int(spec["num_pathways"])
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)

        pw_idx = torch.tensor(spec["pw_idx"], dtype=torch.long)
        pw_deg = torch.tensor(spec["pw_deg"], dtype=torch.float32)
        self.register_buffer("gene_idx", torch.tensor(spec["gene_idx"], dtype=torch.long))
        self.register_buffer("pw_idx", pw_idx)
        self.edge_weight = nn.Parameter(torch.empty(len(spec["gene_idx"])))
        self.pw_bias = nn.Parameter(torch.zeros(self.num_pathways))
        with torch.no_grad():
            self.edge_weight.uniform_(-1.0, 1.0).mul_(1.0 / torch.sqrt(pw_deg[pw_idx]))

        self.expand = nn.Sequential(
            nn.LayerNorm(self.num_pathways),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.num_pathways, self.num_tokens * self.token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        contrib = x.index_select(1, self.gene_idx) * self.edge_weight.unsqueeze(0)
        pw = x.new_zeros((B, self.num_pathways)).index_add_(1, self.pw_idx, contrib) + self.pw_bias
        return self.expand(pw).view(B, self.num_tokens, self.token_dim)


class NoResidualModel(BaseLightningModel):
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
                name: PathwayOnlyEncoder(pathway_specs[name], NUM_TOKENS[name], token_dim, dropout)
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
