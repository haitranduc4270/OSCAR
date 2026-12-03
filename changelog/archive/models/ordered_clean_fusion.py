"""Clean single-path fusion with soft biological order (CNV → mRNA → Proteomics).

Shared trunk: encode → modality SA → one fusion → modality weight pool.
Order enters only as attn bias / soft gate / causal mask — never a second CLS stage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModel
from .moxgate import FocalLoss, ModalitySelfAttention
from .self_attn_fusion import OmicEncoder

BIO_ORDER = ("CNV", "mRNA", "Proteomics")


def _bio_indices(valid_omics: list[str]) -> list[int]:
    missing = [name for name in BIO_ORDER if name not in valid_omics]
    if missing:
        raise ValueError(f"Missing omics for bio order: {missing}")
    return [valid_omics.index(name) for name in BIO_ORDER]


class OrderedBiasJointAttention(nn.Module):
    """Joint MHA + learnable additive bias; reverse bio edges start penalized."""

    def __init__(
        self,
        embed_dim: int,
        n_heads: int,
        bio_indices: list[int],
        dropout: float = 0.1,
        reverse_penalty: float = 2.0,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)

        m = len(bio_indices)
        bias = torch.zeros(m, m)
        pos = {bio_indices[i]: i for i in range(m)}
        for q in range(m):
            for k in range(m):
                if q == k:
                    continue
                # query q reads key k; penalize reading downstream keys
                if pos[k] > pos[q]:
                    bias[q, k] = -reverse_penalty
        self.attn_bias = nn.Parameter(bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = tokens
        attn_out, _ = self.attn(
            tokens, tokens, tokens, attn_mask=self.attn_bias, need_weights=False
        )
        tokens = self.norm(residual + attn_out)
        return tokens + self.ffn(self.ffn_norm(tokens))


class CausalJointAttention(nn.Module):
    """Joint MHA with hard causal mask in biological order."""

    def __init__(self, embed_dim: int, n_heads: int, bio_indices: list[int], dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)

        m = len(bio_indices)
        mask = torch.ones(m, m, dtype=torch.bool)
        pos = {bio_indices[i]: i for i in range(m)}
        for q in range(m):
            for k in range(m):
                if pos[k] <= pos[q]:
                    mask[q, k] = False
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = tokens
        attn_out, _ = self.attn(
            tokens, tokens, tokens, attn_mask=self.causal_mask, need_weights=False
        )
        tokens = self.norm(residual + attn_out)
        return tokens + self.ffn(self.ffn_norm(tokens))


class SymmetricJointAttention(nn.Module):
    def __init__(self, embed_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = tokens
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm(residual + attn_out)
        return tokens + self.ffn(self.ffn_norm(tokens))


class OrderedMessage(nn.Module):
    """Light ordered residual CNV→mRNA→Proteomics (not a full cascade stage)."""

    def __init__(self, embed_dim: int, valid_omics: list[str], dropout: float = 0.1):
        super().__init__()
        self.idx = {name: i for i, name in enumerate(valid_omics)}
        self.cnv_to_mrna = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.mrna_to_prot = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.cnv_to_mrna_v = nn.Linear(embed_dim, embed_dim)
        self.mrna_to_prot_v = nn.Linear(embed_dim, embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = tokens.clone()
        cnv = tokens[:, self.idx["CNV"]]
        mrna = tokens[:, self.idx["mRNA"]]
        prot = tokens[:, self.idx["Proteomics"]]
        g1 = self.cnv_to_mrna(torch.cat([mrna, cnv], dim=-1))
        mrna2 = mrna + g1 * self.cnv_to_mrna_v(cnv)
        g2 = self.mrna_to_prot(torch.cat([prot, mrna2], dim=-1))
        prot2 = prot + g2 * self.mrna_to_prot_v(mrna2)
        out[:, self.idx["mRNA"]] = mrna2
        out[:, self.idx["Proteomics"]] = prot2
        return out


class OrderedCleanFusionModel(BaseLightningModel):
    """modSA + one fusion; mode in {symmetric, ordered_bias, soft_gate, causal}."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        mode: str = "ordered_bias",
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        n_heads: int = 8,
        joint_n_heads: int = 8,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        reverse_penalty: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        if mode not in {"symmetric", "ordered_bias", "soft_gate", "causal"}:
            raise ValueError(mode)
        self.mode = mode
        self.valid_omics = list(input_dims.keys())
        self.bio_indices = _bio_indices(self.valid_omics)
        self.use_focal_loss = use_focal_loss

        self.encoders = nn.ModuleDict(
            {
                name: OmicEncoder(
                    input_dim=input_dims[name],
                    hidden_dim=encoder_hidden_dim,
                    latent_dim=latent_dim,
                    dropout=dropout,
                )
                for name in self.valid_omics
            }
        )
        self.modality_self_attn = nn.ModuleDict(
            {
                name: ModalitySelfAttention(
                    embed_dim=latent_dim, n_heads=n_heads, dropout=dropout
                )
                for name in self.valid_omics
            }
        )

        if mode == "ordered_bias":
            self.fusion = OrderedBiasJointAttention(
                latent_dim, joint_n_heads, self.bio_indices, dropout, reverse_penalty
            )
        elif mode == "causal":
            self.fusion = CausalJointAttention(
                latent_dim, joint_n_heads, self.bio_indices, dropout
            )
        else:
            self.fusion = SymmetricJointAttention(latent_dim, joint_n_heads, dropout)

        if mode == "soft_gate":
            self.ordered_message = OrderedMessage(latent_dim, self.valid_omics, dropout)
            self.order_logit = nn.Parameter(torch.zeros(()))
        else:
            self.ordered_message = None
            self.order_logit = None

        self.modality_logits = nn.Parameter(torch.zeros(len(self.valid_omics)))
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def _encode(self, batch: dict) -> torch.Tensor:
        tokens = [
            self.modality_self_attn[name](self.encoders[name](batch[name]))
            for name in self.valid_omics
        ]
        return torch.stack(tokens, dim=1)

    def forward(self, batch):
        tokens = self._encode(batch)
        if self.mode == "soft_gate":
            alpha = torch.sigmoid(self.order_logit)
            ordered = self.ordered_message(tokens)
            tokens = (1.0 - alpha) * tokens + alpha * ordered
        fused_tokens = self.fusion(tokens)
        weights = torch.softmax(self.modality_logits, dim=0)
        fused = torch.einsum("m,bme->be", weights, fused_tokens)
        return self.classifier(fused)

    def order_alpha(self) -> float | None:
        if self.order_logit is None:
            return None
        return float(torch.sigmoid(self.order_logit.detach()).cpu())

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)
