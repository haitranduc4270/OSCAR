"""Proposed method. Ablations live in ``models/variants/``, one file each.

  Pathformer pathway bottleneck + unmapped residual (64 / 64 / 16) per omic
  tokens 256 / 256 / 16, width 32, 4 heads
  two cross-attention edges CNV -> mRNA and mRNA -> RPPA, both reading the
  original (pre-gate) tokens
  token-wise learned gate, mean-pool per omic, MLP classifier

Module names and construction order match the flag-based ``TokenOSCARModel``
used for the thesis runs, so the same seed gives the same weights
(checked in ``tests/test_variants_match_legacy.py``).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .base import BaseLightningModel

OMICS = ("mRNA", "CNV", "Proteomics")
NUM_TOKENS = {"mRNA": 256, "CNV": 256, "Proteomics": 16}
UNMAPPED_DIMS = {"mRNA": 64, "CNV": 64, "Proteomics": 16}


class PathwayEncoder(nn.Module):
    """(B, D) -> concat[pathway (P), unmapped residual (U)] -> (B, T, M)."""

    def __init__(self, spec: dict, num_tokens: int, token_dim: int, unmapped_dim: int, dropout: float):
        super().__init__()
        self.num_pathways = int(spec["num_pathways"])
        self.num_tokens = int(num_tokens)
        self.token_dim = int(token_dim)

        pw_idx = torch.tensor(spec["pw_idx"], dtype=torch.long)
        pw_deg = torch.tensor(spec["pw_deg"], dtype=torch.float32)
        self.register_buffer("gene_idx", torch.tensor(spec["gene_idx"], dtype=torch.long))
        self.register_buffer("pw_idx", pw_idx)
        self.edge_weight = nn.Parameter(torch.empty(len(spec["gene_idx"])))
        self.pw_bias = nn.Parameter(torch.zeros(self.num_pathways))
        with torch.no_grad():
            self.edge_weight.uniform_(-1.0, 1.0).mul_(1.0 / torch.sqrt(pw_deg[pw_idx]))

        unmapped_idx = spec["unmapped_idx"]
        self.register_buffer("unmapped_idx", torch.tensor(unmapped_idx, dtype=torch.long))
        self.unmapped_proj = nn.Linear(len(unmapped_idx), unmapped_dim)

        bottleneck_dim = self.num_pathways + unmapped_dim
        self.expand = nn.Sequential(
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, self.num_tokens * self.token_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        contrib = x.index_select(1, self.gene_idx) * self.edge_weight.unsqueeze(0)
        pw = x.new_zeros((B, self.num_pathways)).index_add_(1, self.pw_idx, contrib) + self.pw_bias
        res = self.unmapped_proj(x.index_select(1, self.unmapped_idx))
        return self.expand(torch.cat([pw, res], dim=-1)).view(B, self.num_tokens, self.token_dim)


class CrossAttention(nn.Module):
    """Pre-LN multi-head cross-attention (query attends to key_value) + FFN, both residual."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        h = query + self.attn(q, kv, kv, need_weights=False)[0]
        return h + self.ffn(self.norm_ffn(h))


class Gate(nn.Module):
    """g = sigmoid(MLP([original, enhanced])); out = g * enhanced + (1 - g) * original."""

    def __init__(self, embed_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Sigmoid(),
        )

    def forward(self, original: torch.Tensor, enhanced: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([original, enhanced], dim=-1))
        return g * enhanced + (1.0 - g) * original


class ProposedModel(BaseLightningModel):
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
