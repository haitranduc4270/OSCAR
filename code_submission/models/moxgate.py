"""
Faithful MoXGATE reimplementation (arXiv:2506.06980), adapted only for
this repo's omics (CNV / mRNA / Proteomics instead of Gene / Methylation / miRNA).

Paper skeleton (eq. 2–14, §2.1.6):
  1) per-modality linear + ReLU, then MHA residual  Z = AV + H  (no FFN / LN)
  2) stack modality tokens → joint MHA with Q=K=V;  F = AV only  (no residual / FFN / LN)
  3) learnable modality weights (sum=1) → weighted sum
  4) classifier: Linear(embed→128) → ReLU → Dropout(0.3) → Linear→classes

Defaults follow §2.1.6 (embed 256, SA heads 8 / dropout 0.1, joint heads 32,
AdamW lr 1e-4 / wd 1e-2). Training uses the shared cross-entropy loop, not the
paper's focal loss and regularizers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModel


class LinearModalityEncoder(nn.Module):
    """Paper eq. (2): H_m = φ(X_m W_m + b_m), single linear + ReLU."""

    def __init__(self, input_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.proj(x))


class ModalitySelfAttention(nn.Module):
    """Paper eq. (3–5): multi-head SA with residual only (no FFN, no LayerNorm).

    After the linear encoder each sample is one vector, so the sequence length is 1.
    Attention weights are then trivial; the block still applies Q/K/V (+ out) projections
    and the residual Z = AV + H as written.
    """

    def __init__(self, embed_dim: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, E] → [B, 1, E]
        h = x.unsqueeze(1)
        out, _ = self.attn(h, h, h, need_weights=False)
        return (out + h).squeeze(1)


class JointCrossAttention(nn.Module):
    """Paper eq. (7–9): Q=K=V from stacked modality tokens; F = A V (no residual/FFN/LN)."""

    def __init__(self, embed_dim: int, n_heads: int = 32, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, M, E]
        out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        return out


class MoXGATEModel(BaseLightningModel):
    """MoXGATE as specified in arXiv:2506.06980 (omics names adapted to this repo)."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 256,
        classifier_dim: int = 128,
        attn_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        n_heads: int = 8,
        joint_n_heads: int = 32,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)

        self.valid_omics = list(input_dims.keys())
        self.latent_dim = int(latent_dim)

        self.encoders = nn.ModuleDict(
            {
                name: LinearModalityEncoder(input_dims[name], self.latent_dim)
                for name in self.valid_omics
            }
        )
        self.modality_self_attn = nn.ModuleDict(
            {
                name: ModalitySelfAttention(
                    embed_dim=self.latent_dim, n_heads=n_heads, dropout=attn_dropout
                )
                for name in self.valid_omics
            }
        )
        self.joint_cross_attn = JointCrossAttention(
            embed_dim=self.latent_dim, n_heads=joint_n_heads, dropout=attn_dropout
        )
        # Uniform init → softmax ≈ 1/M (paper §2.1.3)
        self.modality_logits = nn.Parameter(torch.zeros(len(self.valid_omics)))

        self.classifier = nn.Sequential(
            nn.Linear(self.latent_dim, classifier_dim),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_dim, num_classes),
        )

    def _encode(self, batch: dict) -> dict[str, torch.Tensor]:
        latents = {}
        for name in self.valid_omics:
            h = self.encoders[name](batch[name])
            latents[name] = self.modality_self_attn[name](h)
        return latents

    def forward(self, batch):
        latents = self._encode(batch)
        tokens = torch.stack([latents[name] for name in self.valid_omics], dim=1)
        fused_tokens = self.joint_cross_attn(tokens)
        weights = torch.softmax(self.modality_logits, dim=0)
        fused = torch.einsum("m,bme->be", weights, fused_tokens)
        return self.classifier(fused)
