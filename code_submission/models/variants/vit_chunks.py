"""ViT-style chunks (Table 5.9): tokens are contiguous feature chunks, no pathways.

Change vs ``ProposedModel``: the tokenizer. Each omic's feature vector is
zero-padded and cut into 64 equal chunks; each chunk is projected to width M
by a shared Linear + LayerNorm + GELU. All three omics use 64 tokens.
Fusion is the proposed one.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import BaseLightningModel
from ..proposed import OMICS, CrossAttention, Gate

NUM_CHUNKS = 64


class ChunkEncoder(nn.Module):
    """(B, D) -> pad to T * C -> (B, T, C) -> (B, T, M)."""

    def __init__(self, input_dim: int, num_tokens: int, token_dim: int, dropout: float):
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.chunk_size = max(1, math.ceil(input_dim / num_tokens))
        self.padded_dim = self.chunk_size * self.num_tokens
        self.proj = nn.Sequential(
            nn.Linear(self.chunk_size, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, self.padded_dim - x.size(1)))
        return self.proj(x.view(x.size(0), self.num_tokens, self.chunk_size))


class ViTChunksModel(BaseLightningModel):
    def __init__(
        self,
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
        self.num_tokens_map = {name: NUM_CHUNKS for name in OMICS}
        self.encoders = nn.ModuleDict(
            {name: ChunkEncoder(input_dims[name], NUM_CHUNKS, token_dim, dropout) for name in OMICS}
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
