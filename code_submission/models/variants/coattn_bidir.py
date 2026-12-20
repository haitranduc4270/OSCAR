"""ViLBERT-style co-attention (Table 5.13): both directions on the two proposed pairs.

Change vs ``ProposedModel``: four edges instead of two (CNV <-> mRNA and
mRNA <-> RPPA), all reading the original tokens. Instead of mixing
original and enhanced tokens, each edge adds a gated, normalized update:

  update = g * LayerNorm(enhanced - original)
  out    = original + sum of updates from incoming edges
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, CrossAttention, Gate, PathwayEncoder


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
        self.cross_cnv_to_mrna = CrossAttention(token_dim, n_heads, dropout)
        self.cross_mrna_to_cnv = CrossAttention(token_dim, n_heads, dropout)
        self.cross_mrna_to_prot = CrossAttention(token_dim, n_heads, dropout)
        self.cross_prot_to_mrna = CrossAttention(token_dim, n_heads, dropout)
        self.gate_cnv_to_mrna = Gate(token_dim, token_dim * 2, dropout)
        self.gate_mrna_to_cnv = Gate(token_dim, token_dim * 2, dropout)
        self.gate_mrna_to_prot = Gate(token_dim, token_dim * 2, dropout)
        self.gate_prot_to_mrna = Gate(token_dim, token_dim * 2, dropout)
        self.update_norm = nn.LayerNorm(token_dim, elementwise_affine=False)
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(OMICS), fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def edge_update(self, cross: CrossAttention, gate: Gate, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        """g * LayerNorm(enhanced - original) for one edge; g is the gate MLP output."""
        enhanced = cross(query, key_value)
        g = gate.gate(torch.cat([query, enhanced], dim=-1))
        return g * self.update_norm(enhanced - query)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z = {name: self.encoders[name](batch[name]) for name in OMICS}
        mrna_from_cnv = self.edge_update(self.cross_cnv_to_mrna, self.gate_cnv_to_mrna, z["mRNA"], z["CNV"])
        cnv_from_mrna = self.edge_update(self.cross_mrna_to_cnv, self.gate_mrna_to_cnv, z["CNV"], z["mRNA"])
        prot_from_mrna = self.edge_update(self.cross_mrna_to_prot, self.gate_mrna_to_prot, z["Proteomics"], z["mRNA"])
        mrna_from_prot = self.edge_update(self.cross_prot_to_mrna, self.gate_prot_to_mrna, z["mRNA"], z["Proteomics"])

        mrna = z["mRNA"] + (mrna_from_cnv + mrna_from_prot)
        cnv = z["CNV"] + cnv_from_mrna
        prot = z["Proteomics"] + prot_from_mrna
        tokens = {"mRNA": mrna, "CNV": cnv, "Proteomics": prot}
        fused = torch.cat([tokens[name].mean(dim=1) for name in OMICS], dim=-1)
        return self.classifier(fused)
