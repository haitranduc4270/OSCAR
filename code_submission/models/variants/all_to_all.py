"""All-to-all (Table 5.12): all six directed edges instead of two.

Change vs ``ProposedModel``: every omic queries both other omics, so there are
six cross-attentions and six gates instead of two. All edges read the original
tokens. Each omic receives two gated outputs, which are averaged.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, Gate, PathwayEncoder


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
        self.cross_cnv_to_mrna = CrossAttention(token_dim, n_heads, dropout)
        self.cross_cnv_to_prot = CrossAttention(token_dim, n_heads, dropout)
        self.cross_mrna_to_cnv = CrossAttention(token_dim, n_heads, dropout)
        self.cross_mrna_to_prot = CrossAttention(token_dim, n_heads, dropout)
        self.cross_prot_to_cnv = CrossAttention(token_dim, n_heads, dropout)
        self.cross_prot_to_mrna = CrossAttention(token_dim, n_heads, dropout)
        self.gate_cnv_to_mrna = Gate(token_dim, token_dim * 2, dropout)
        self.gate_cnv_to_prot = Gate(token_dim, token_dim * 2, dropout)
        self.gate_mrna_to_cnv = Gate(token_dim, token_dim * 2, dropout)
        self.gate_mrna_to_prot = Gate(token_dim, token_dim * 2, dropout)
        self.gate_prot_to_cnv = Gate(token_dim, token_dim * 2, dropout)
        self.gate_prot_to_mrna = Gate(token_dim, token_dim * 2, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        mrna_from_cnv = self.gate_cnv_to_mrna(z["mRNA"], self.cross_cnv_to_mrna(z["mRNA"], z["CNV"]))
        prot_from_cnv = self.gate_cnv_to_prot(z["Proteomics"], self.cross_cnv_to_prot(z["Proteomics"], z["CNV"]))
        cnv_from_mrna = self.gate_mrna_to_cnv(z["CNV"], self.cross_mrna_to_cnv(z["CNV"], z["mRNA"]))
        prot_from_mrna = self.gate_mrna_to_prot(z["Proteomics"], self.cross_mrna_to_prot(z["Proteomics"], z["mRNA"]))
        cnv_from_prot = self.gate_prot_to_cnv(z["CNV"], self.cross_prot_to_cnv(z["CNV"], z["Proteomics"]))
        mrna_from_prot = self.gate_prot_to_mrna(z["mRNA"], self.cross_prot_to_mrna(z["mRNA"], z["Proteomics"]))

        mrna = (mrna_from_cnv + mrna_from_prot) / 2
        cnv = (cnv_from_mrna + cnv_from_prot) / 2
        prot = (prot_from_cnv + prot_from_mrna) / 2
        tokens = {"mRNA": mrna, "CNV": cnv, "Proteomics": prot}
        fused = torch.cat([tokens[name].mean(dim=1) for name in OMICS], dim=-1)
        return self.classifier(fused)
