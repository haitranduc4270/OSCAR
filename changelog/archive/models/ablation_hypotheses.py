"""Models for testing OSCAR over-stack hypotheses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ablation_swap import _apply_oscar_cascade
from .base import BaseLightningModel
from .moxgate import FocalLoss, ModalitySelfAttention
from .self_attn_fusion import (
    CrossAttention,
    GatedFusion,
    MultiOmicSelfAttentionFusion,
    OmicEncoder,
)


class EncodeMeanModel(BaseLightningModel):
    """Encoders → mean pool → classifier (no fusion)."""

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
        return self.classifier(tokens.mean(dim=1))

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class CascadeStopgradClsModel(BaseLightningModel):
    """Cascade then detach before CLS — blocks double-mixing gradients into stage1."""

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
        # Aux head trains stage1 while CLS sees stopgrad features.
        self.aux_classifier = nn.Sequential(
            nn.Linear(latent_dim, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma) if use_focal_loss else None
        self._aux_logits: torch.Tensor | None = None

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
        cascaded = [latents_dict[name] for name in self.valid_omics]
        self._aux_logits = self.aux_classifier(torch.stack(cascaded, dim=1).mean(dim=1))
        # Detach after stage1: CLS cannot send grads back into cascade/encoders.
        fused = self.fusion([token.detach() for token in cascaded])
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            main = self.focal_loss(logits, y)
            aux = self.focal_loss(self._aux_logits, y)
        else:
            main = F.cross_entropy(logits, y)
            aux = F.cross_entropy(self._aux_logits, y)
        return main + aux


class CascadeReverseOrderModel(BaseLightningModel):
    """Reversed biological prior: Proteomics→mRNA→CNV, then CLS."""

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
        self.cross_attn_prot_to_mrna = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.cross_attn_mrna_to_cnv = CrossAttention(
            embed_dim=latent_dim, hidden_dim=cross_attn_hidden, dropout=dropout
        )
        self.gated_fusion_mrna = GatedFusion(
            embed_dim=latent_dim, hidden_dim=gated_fusion_hidden, dropout=dropout
        )
        self.gated_fusion_cnv = GatedFusion(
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

    def forward(self, batch):
        latents = {name: self.encoders[name](batch[name]) for name in self.valid_omics}
        mrna_original = latents["mRNA"]
        cnv_original = latents["CNV"]

        mrna_enhanced = self.cross_attn_prot_to_mrna(
            query=latents["mRNA"], key_value=latents["Proteomics"]
        )
        latents["mRNA"] = self.gated_fusion_mrna(
            original=mrna_original, enhanced=mrna_enhanced
        )
        cnv_enhanced = self.cross_attn_mrna_to_cnv(
            query=latents["CNV"], key_value=mrna_original
        )
        latents["CNV"] = self.gated_fusion_cnv(
            original=cnv_original, enhanced=cnv_enhanced
        )
        fused = self.fusion([latents[name] for name in self.valid_omics])
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class OscarNoCrossModSAModel(BaseLightningModel):
    """Drop OSCAR stage1; add MoXGATE modality SA before CLS."""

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
        self.modality_self_attn = nn.ModuleDict(
            {
                name: ModalitySelfAttention(
                    embed_dim=latent_dim, n_heads=n_heads, dropout=dropout
                )
                for name in self.valid_omics
            }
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

    def forward(self, batch):
        latents = []
        for name in self.valid_omics:
            z = self.encoders[name](batch[name])
            latents.append(self.modality_self_attn[name](z))
        fused = self.fusion(latents)
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)


class CascadeThenClsModel(BaseLightningModel):
    """Configurable cascade + CLS (for n_layers / width ablations)."""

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
        use_cross_attention: bool = True,
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(input_dims.keys())
        self.use_original_for_proteomics = use_original_for_proteomics
        self.use_cross_attention = use_cross_attention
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
        if use_cross_attention:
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

    def forward(self, batch):
        latents_dict = {name: self.encoders[name](batch[name]) for name in self.valid_omics}
        if self.use_cross_attention:
            latents_dict = _apply_oscar_cascade(
                latents_dict,
                cross_attn_cnv_to_mrna=self.cross_attn_cnv_to_mrna,
                cross_attn_mrna_to_proteomics=self.cross_attn_mrna_to_proteomics,
                gated_fusion_mrna=self.gated_fusion_mrna,
                gated_fusion_proteomics=self.gated_fusion_proteomics,
                use_original_for_proteomics=self.use_original_for_proteomics,
            )
        fused = self.fusion([latents_dict[name] for name in self.valid_omics])
        return self.classifier(fused)

    def _compute_loss(self, logits, y):
        if self.use_focal_loss and self.focal_loss is not None:
            return self.focal_loss(logits, y)
        return F.cross_entropy(logits, y)
