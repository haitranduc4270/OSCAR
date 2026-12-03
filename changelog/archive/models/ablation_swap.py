"""Hybrid OSCAR ↔ MoXGATE models for component-swap ablation.

- OscarJointModel: OSCAR encoders + MoXGATE joint MHA + modality weights
- MoXGATECascadeModel: MoXGATE encoders/modality-SA + OSCAR cascade + CLS fusion
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseLightningModel
from .moxgate import FocalLoss, JointCrossAttention, ModalitySelfAttention
from .self_attn_fusion import (
    CrossAttention,
    GatedFusion,
    MultiOmicSelfAttentionFusion,
    OmicEncoder,
)


class OscarJointModel(BaseLightningModel):
    """OSCAR-style encoders with MoXGATE joint fusion (no ModalitySelfAttention)."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        joint_n_heads: int = 8,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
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
        self.joint_cross_attn = JointCrossAttention(
            embed_dim=latent_dim, n_heads=joint_n_heads, dropout=dropout
        )
        self.modality_logits = nn.Parameter(torch.zeros(len(self.valid_omics)))
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def forward(self, batch):
        tokens = torch.stack(
            [self.encoders[name](batch[name]) for name in self.valid_omics], dim=1
        )
        fused_tokens = self.joint_cross_attn(tokens)
        weights = torch.softmax(self.modality_logits, dim=0)
        fused = torch.einsum("m,bme->be", weights, fused_tokens)
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class MoXGATECascadeModel(BaseLightningModel):
    """MoXGATE encoders + modality SA, then OSCAR directed cascade + CLS fusion."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        n_heads: int = 8,
        n_layers: int = 2,
        cross_attn_hidden: int = 128,
        gated_fusion_hidden: int = 256,
        use_original_for_proteomics: bool = True,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
        self.use_original_for_proteomics = use_original_for_proteomics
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
        self.cross_attn_cnv_to_mrna = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.cross_attn_mrna_to_proteomics = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.gated_fusion_mrna = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.gated_fusion_proteomics = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.fusion = MultiOmicSelfAttentionFusion(
            latent_dim=latent_dim,
            num_modalities=len(self.valid_omics),
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            fusion_type="attention",
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def _encode(self, batch: dict) -> dict[str, torch.Tensor]:
        latents = {}
        for name in self.valid_omics:
            z = self.encoders[name](batch[name])
            latents[name] = self.modality_self_attn[name](z)
        return latents

    def forward(self, batch):
        latents_dict = self._encode(batch)
        mrna_original = latents_dict["mRNA"]
        proteomics_original = latents_dict["Proteomics"]
        mrna_for_attn = mrna_original if self.use_original_for_proteomics else None

        mrna_enhanced = self.cross_attn_cnv_to_mrna(
            query=latents_dict["mRNA"], key_value=latents_dict["CNV"]
        )
        latents_dict["mRNA"] = self.gated_fusion_mrna(
            original=mrna_original, enhanced=mrna_enhanced
        )

        mrna_for_proteomics = (
            mrna_for_attn if self.use_original_for_proteomics else latents_dict["mRNA"]
        )
        proteomics_enhanced = self.cross_attn_mrna_to_proteomics(
            query=latents_dict["Proteomics"], key_value=mrna_for_proteomics
        )
        latents_dict["Proteomics"] = self.gated_fusion_proteomics(
            original=proteomics_original, enhanced=proteomics_enhanced
        )

        latents = [latents_dict[name] for name in self.valid_omics]
        fused = self.fusion(latents)
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


def _apply_oscar_cascade(
    latents_dict: dict[str, torch.Tensor],
    *,
    cross_attn_cnv_to_mrna: CrossAttention,
    cross_attn_mrna_to_proteomics: CrossAttention,
    gated_fusion_mrna: GatedFusion,
    gated_fusion_proteomics: GatedFusion,
    use_original_for_proteomics: bool,
) -> dict[str, torch.Tensor]:
    """OSCAR stage-1: directed CNV→mRNA→Proteomics cross-attn + gated fusion."""
    mrna_original = latents_dict["mRNA"]
    proteomics_original = latents_dict["Proteomics"]
    mrna_for_attn = mrna_original if use_original_for_proteomics else None

    mrna_enhanced = cross_attn_cnv_to_mrna(
        query=latents_dict["mRNA"], key_value=latents_dict["CNV"]
    )
    latents_dict["mRNA"] = gated_fusion_mrna(
        original=mrna_original, enhanced=mrna_enhanced
    )

    mrna_for_proteomics = (
        mrna_for_attn if use_original_for_proteomics else latents_dict["mRNA"]
    )
    proteomics_enhanced = cross_attn_mrna_to_proteomics(
        query=latents_dict["Proteomics"], key_value=mrna_for_proteomics
    )
    latents_dict["Proteomics"] = gated_fusion_proteomics(
        original=proteomics_original, enhanced=proteomics_enhanced
    )
    return latents_dict


class OscarCascadeMeanModel(BaseLightningModel):
    """OSCAR stage-1 cascade, then mean pool (no CLS Transformer)."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        cross_attn_hidden: int = 128,
        gated_fusion_hidden: int = 256,
        use_original_for_proteomics: bool = True,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
        self.use_original_for_proteomics = use_original_for_proteomics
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
        self.cross_attn_cnv_to_mrna = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.cross_attn_mrna_to_proteomics = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.gated_fusion_mrna = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.gated_fusion_proteomics = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def forward(self, batch):
        latents_dict = {name: self.encoders[name](batch[name]) for name in self.valid_omics}
        latents_dict = _apply_oscar_cascade(
            latents_dict,
            cross_attn_cnv_to_mrna=self.cross_attn_cnv_to_mrna,
            cross_attn_mrna_to_proteomics=self.cross_attn_mrna_to_proteomics,
            gated_fusion_mrna=self.gated_fusion_mrna,
            gated_fusion_proteomics=self.gated_fusion_proteomics,
            use_original_for_proteomics=self.use_original_for_proteomics,
        )
        tokens = torch.stack([latents_dict[name] for name in self.valid_omics], dim=1)
        fused = tokens.mean(dim=1)
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class OscarCascadeJointModel(BaseLightningModel):
    """OSCAR stage-1 cascade, then MoXGATE joint MHA + modality weights."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        joint_n_heads: int = 8,
        cross_attn_hidden: int = 128,
        gated_fusion_hidden: int = 256,
        use_original_for_proteomics: bool = True,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
        self.use_original_for_proteomics = use_original_for_proteomics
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
        self.cross_attn_cnv_to_mrna = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.cross_attn_mrna_to_proteomics = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.gated_fusion_mrna = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.gated_fusion_proteomics = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.joint_cross_attn = JointCrossAttention(
            embed_dim=latent_dim, n_heads=joint_n_heads, dropout=dropout
        )
        self.modality_logits = nn.Parameter(torch.zeros(len(self.valid_omics)))
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def forward(self, batch):
        latents_dict = {name: self.encoders[name](batch[name]) for name in self.valid_omics}
        latents_dict = _apply_oscar_cascade(
            latents_dict,
            cross_attn_cnv_to_mrna=self.cross_attn_cnv_to_mrna,
            cross_attn_mrna_to_proteomics=self.cross_attn_mrna_to_proteomics,
            gated_fusion_mrna=self.gated_fusion_mrna,
            gated_fusion_proteomics=self.gated_fusion_proteomics,
            use_original_for_proteomics=self.use_original_for_proteomics,
        )
        tokens = torch.stack([latents_dict[name] for name in self.valid_omics], dim=1)
        fused_tokens = self.joint_cross_attn(tokens)
        weights = torch.softmax(self.modality_logits, dim=0)
        fused = torch.einsum("m,bme->be", weights, fused_tokens)
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class MoXGATEClsPoolModel(BaseLightningModel):
    """MoXGATE encode + modality SA + joint MHA, CLS Transformer pool (no modality weights)."""

    def __init__(
        self,
        input_dims: dict,
        num_classes: int,
        latent_dim: int = 128,
        encoder_hidden_dim: int = 512,
        fusion_hidden: int = 128,
        dropout: float = 0.4,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        n_heads: int = 8,
        joint_n_heads: int = 8,
        n_layers: int = 2,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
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
        self.joint_cross_attn = JointCrossAttention(
            embed_dim=latent_dim, n_heads=joint_n_heads, dropout=dropout
        )
        self.cls_fusion = MultiOmicSelfAttentionFusion(
            latent_dim=latent_dim,
            num_modalities=len(self.valid_omics),
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            fusion_type="attention",
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None

    def forward(self, batch):
        latents = []
        for name in self.valid_omics:
            z = self.encoders[name](batch[name])
            latents.append(self.modality_self_attn[name](z))
        tokens = torch.stack(latents, dim=1)
        fused_tokens = self.joint_cross_attn(tokens)
        fused = self.cls_fusion([fused_tokens[:, i] for i in range(fused_tokens.size(1))])
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)
