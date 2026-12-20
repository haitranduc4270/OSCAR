"""One vector per omic (Appendix B.3): no tokenizer, one Linear per omic.

Change vs ``ProposedModel``: the pathway encoder is replaced by a single
``nn.Linear(D, M)`` that maps the raw features to one token of width
``token_dim`` (128 or 256 in the thesis). Cross-attention and gates are the
proposed ones, now over sequences of length 1.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import OMICS, CrossAttention, Gate


class LinearEncoder(nn.Module):
    """(B, D) -> (B, 1, M)."""

    def __init__(self, input_dim: int, token_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, token_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).unsqueeze(1)


class LinearOneVectorModel(BaseLightningModel):
    def __init__(
        self,
        input_dims: dict[str, int],
        num_classes: int,
        token_dim: int = 128,
        n_heads: int = 4,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.num_tokens_map = {name: 1 for name in OMICS}
        self.encoders = nn.ModuleDict({name: LinearEncoder(input_dims[name], token_dim) for name in OMICS})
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
