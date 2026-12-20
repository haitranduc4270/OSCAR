"""MoXGATE + pathway (Appendix B.3): the MoXGATE fusion on the proposed tokenizer.

Change vs ``ProposedModel``: the fusion is MoXGATE's instead of directed edges.
  1. per-omic self-attention with residual (no FFN / LayerNorm)
  2. joint self-attention over all 256 + 256 + 16 tokens (Q = K = V, no residual)
  3. mean-pool per omic, learned softmax weight per omic, weighted sum
Hyperparameters (heads, dropouts, lr, weight decay) come from the MoXGATE
configs. Training uses the shared loop, i.e. plain cross-entropy.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..base import BaseLightningModel
from ..moxgate import JointCrossAttention
from ..proposed import NUM_TOKENS, OMICS, UNMAPPED_DIMS, PathwayEncoder


class ModalityAttention(nn.Module):
    """Self-attention inside one omic, residual only."""

    def __init__(self, embed_dim: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attn(x, x, x, need_weights=False)[0] + x


class MoXGATEPathwayModel(BaseLightningModel):
    def __init__(
        self,
        pathway_specs: dict[str, dict],
        num_classes: int,
        token_dim: int = 32,
        classifier_dim: int = 128,
        attn_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
        n_heads: int = 8,
        joint_n_heads: int = 32,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.num_tokens_map = dict(NUM_TOKENS)
        self.encoders = nn.ModuleDict(
            {
                name: PathwayEncoder(
                    pathway_specs[name], NUM_TOKENS[name], token_dim, UNMAPPED_DIMS[name], attn_dropout
                )
                for name in OMICS
            }
        )
        self.modality_attn = nn.ModuleDict(
            {name: ModalityAttention(token_dim, n_heads, attn_dropout) for name in OMICS}
        )
        self.joint_cross_attn = JointCrossAttention(token_dim, joint_n_heads, dropout=attn_dropout)
        self.modality_logits = nn.Parameter(torch.zeros(len(OMICS)))
        self.classifier = nn.Sequential(
            nn.Linear(token_dim, classifier_dim),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_dim, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = torch.cat([self.modality_attn[n](self.encoders[n](batch[n])) for n in OMICS], dim=1)
        fused = self.joint_cross_attn(tokens)
        per_omic = torch.split(fused, [NUM_TOKENS[n] for n in OMICS], dim=1)
        pooled = torch.stack([t.mean(dim=1) for t in per_omic], dim=1)
        w = torch.softmax(self.modality_logits, dim=0)
        return self.classifier(torch.einsum("m,bme->be", w, pooled))
