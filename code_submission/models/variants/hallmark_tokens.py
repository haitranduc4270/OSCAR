"""Hallmark pathway tokens (Table 5.9): one token per Hallmark pathway.

Change vs ``ProposedModel``: the tokenizer. mRNA and CNV use the 50 MSigDB
Hallmark pathways, one token each. Each gene sends K = 8 learned values to its
pathways, the sums go through a small MLP to width M, and a learned pathway
embedding is added. There is no unmapped residual. RPPA has too few Hallmark
genes, so it uses a dense encoder to 50 tokens. Fusion is the proposed one.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import OMICS, CrossAttention, Gate

NUM_HALLMARK = 50


class PathwayTokenEncoder(nn.Module):
    """(B, D) -> (B, P, M): token p is built only from the genes of pathway p."""

    def __init__(self, spec: dict, token_dim: int, dropout: float, proj_per_pathway: int = 8):
        super().__init__()
        self.num_pathways = int(spec["num_pathways"])
        self.proj_per_pathway = int(proj_per_pathway)

        pw_idx = torch.tensor(spec["pw_idx"], dtype=torch.long)
        pw_deg = torch.tensor(spec["pw_deg"], dtype=torch.float32)
        self.register_buffer("gene_idx", torch.tensor(spec["gene_idx"], dtype=torch.long))
        self.register_buffer("pw_idx", pw_idx)
        self.edge_weight = nn.Parameter(torch.empty(len(spec["gene_idx"]), self.proj_per_pathway))
        self.pw_bias = nn.Parameter(torch.zeros(self.num_pathways, self.proj_per_pathway))
        with torch.no_grad():
            self.edge_weight.uniform_(-1.0, 1.0).mul_((1.0 / torch.sqrt(pw_deg[pw_idx])).unsqueeze(-1))

        self.token_mlp = nn.Sequential(
            nn.LayerNorm(self.proj_per_pathway),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.proj_per_pathway, token_dim),
        )
        self.pathway_embed = nn.Parameter(torch.randn(1, self.num_pathways, token_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        contrib = x.index_select(1, self.gene_idx).unsqueeze(-1) * self.edge_weight.unsqueeze(0)
        pw = x.new_zeros((B, self.num_pathways, self.proj_per_pathway)).index_add_(1, self.pw_idx, contrib)
        return self.token_mlp(pw + self.pw_bias) + self.pathway_embed


class DenseEncoder(nn.Module):
    """(B, D) -> Linear to d_mid -> (B, T, M)."""

    def __init__(self, input_dim: int, num_tokens: int, token_dim: int, dropout: float, d_mid: int = 256):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_mid),
            nn.LayerNorm(d_mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_mid, self.num_tokens * self.token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), self.num_tokens, self.token_dim)


class HallmarkTokensModel(BaseLightningModel):
    def __init__(
        self,
        hallmark_specs: dict[str, dict],
        input_dims: dict[str, int],
        num_classes: int,
        token_dim: int = 32,
        n_heads: int = 4,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.num_tokens_map = {name: NUM_HALLMARK for name in OMICS}
        self.encoders = nn.ModuleDict(
            {
                "mRNA": PathwayTokenEncoder(hallmark_specs["mRNA"], token_dim, dropout),
                "CNV": PathwayTokenEncoder(hallmark_specs["CNV"], token_dim, dropout),
                "Proteomics": DenseEncoder(input_dims["Proteomics"], NUM_HALLMARK, token_dim, dropout),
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
