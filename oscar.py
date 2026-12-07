"""Canonical OSCAR, the flow reported in the thesis.

Each assay is projected to 256 tokens of width 32. Cross-attention runs
CNV -> mRNA, then mRNA -> Proteomics, and each step is mixed by a learned
token-wise gate. The second step reads the original mRNA tokens. A class
token plus the three sequences go through a 2-layer Transformer, a self-gate,
and a linear classifier.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    read_pair,
    run_oscar_fold,
    summarize,
)

NUM_TOKENS = 256
TOKEN_DIM = 32
D_MID = 256
N_HEADS = 4
N_LAYERS = 2
MAX_EPOCHS = 120
OUT_DIR = Path("lightning_logs/oscar_clean")

COHORTS = {
    "BRCA": {
        "prefix": "BRCA",
        "folds": Path("csv/processed/BRCA/5-fold"),
        "config": "configs/config_self_attn_cross_attn_brca.yaml",
    },
    "LUNG": {
        "prefix": "LUNG",
        "folds": Path("csv/processed/LUNG/5-fold"),
        "config": "configs/config_self_attn_cross_attn_lung.yaml",
    },
    "COADREAD": {
        "prefix": "COADREAD",
        "folds": Path("csv/processed/COADREAD/5-fold"),
        "config": "configs/config_self_attn_cross_attn_crc.yaml",
    },
}


class OmicToTokens(nn.Module):
    """(B, D) -> (B, 256, 32) through a 256-d bottleneck."""

    def __init__(self, input_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, D_MID),
            nn.LayerNorm(D_MID),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(D_MID, NUM_TOKENS * TOKEN_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(x.size(0), NUM_TOKENS, TOKEN_DIM)


class TokenCrossAttention(nn.Module):
    """Pre-norm multi-head cross-attention plus a position-wise feed-forward."""

    def __init__(self, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(TOKEN_DIM)
        self.norm_kv = nn.LayerNorm(TOKEN_DIM)
        self.attn = nn.MultiheadAttention(
            embed_dim=TOKEN_DIM,
            num_heads=N_HEADS,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_ffn = nn.LayerNorm(TOKEN_DIM)
        self.ffn = nn.Sequential(
            nn.Linear(TOKEN_DIM, TOKEN_DIM * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(TOKEN_DIM * 4, TOKEN_DIM),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(key_value)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        hidden = query + attn_out
        return hidden + self.ffn(self.norm_ffn(hidden))


class TokenGatedFusion(nn.Module):
    """g * enhanced + (1 - g) * original, with g predicted per token."""

    def __init__(self, dropout: float):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(TOKEN_DIM * 2, TOKEN_DIM * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(TOKEN_DIM * 2, TOKEN_DIM),
            nn.Sigmoid(),
        )

    def forward(self, original: torch.Tensor, enhanced: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([original, enhanced], dim=-1))
        return g * enhanced + (1.0 - g) * original


class Oscar(nn.Module):
    """The proposed method: dense tokens, two-edge cross-attention, self-attention."""

    def __init__(self, input_dims: dict[str, int], num_classes: int, dropout: float = 0.4):
        super().__init__()
        order = ("mRNA", "CNV", "Proteomics")
        self.encoders = nn.ModuleDict(
            {name: OmicToTokens(input_dims[name], dropout) for name in order}
        )
        self.cross_cnv_to_mrna = TokenCrossAttention(dropout)
        self.cross_mrna_to_prot = TokenCrossAttention(dropout)
        self.gate_mrna = TokenGatedFusion(dropout)
        self.gate_prot = TokenGatedFusion(dropout)

        self.modality_embed = nn.ParameterDict(
            {name: nn.Parameter(torch.randn(1, 1, TOKEN_DIM) * 0.02) for name in order}
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, TOKEN_DIM) * 0.02)
        seq_len = 1 + NUM_TOKENS * len(order)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, TOKEN_DIM) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=TOKEN_DIM,
            nhead=N_HEADS,
            dim_feedforward=TOKEN_DIM * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            layer,
            num_layers=N_LAYERS,
            norm=nn.LayerNorm(TOKEN_DIM),
            enable_nested_tensor=False,
        )
        self.self_gate = TokenGatedFusion(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(TOKEN_DIM, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        z_mrna = self.encoders["mRNA"](batch["mRNA"])
        z_cnv = self.encoders["CNV"](batch["CNV"])
        z_prot = self.encoders["Proteomics"](batch["Proteomics"])

        mrna_attn = self.cross_cnv_to_mrna(query=z_mrna, key_value=z_cnv)
        f_mrna = self.gate_mrna(z_mrna, mrna_attn)
        prot_attn = self.cross_mrna_to_prot(query=z_prot, key_value=z_mrna)
        f_prot = self.gate_prot(z_prot, prot_attn)

        sequence = torch.cat(
            [
                self.cls_token.expand(z_mrna.size(0), -1, -1),
                f_mrna + self.modality_embed["mRNA"],
                z_cnv + self.modality_embed["CNV"],
                f_prot + self.modality_embed["Proteomics"],
            ],
            dim=1,
        )
        sequence = sequence + self.pos_embed
        fused = self.fusion(sequence)
        fused = self.self_gate(sequence, fused)
        return self.classifier(fused[:, 0])


def _stems(prefix: str) -> dict[str, str]:
    return {
        "mRNA": f"{prefix}_mRNA",
        "CNV": f"{prefix}_CNV_1_channel",
        "Proteomics": f"{prefix}_proteomics",
        "label": f"{prefix}_label_num",
    }


def load_fold(fold_dir: Path, reference_columns: dict, prefix: str) -> dict:
    import pandas as pd

    stems = _stems(prefix)
    pairs = {name: read_pair(fold_dir, stems[name]) for name in ("mRNA", "CNV", "Proteomics")}
    columns = list(pairs["mRNA"][0].columns)
    for name, (train, _val) in pairs.items():
        if list(train.columns) != columns:
            raise ValueError(f"{name} sample order differs in {fold_dir.name}")
        if not train.index.equals(reference_columns[name]):
            raise ValueError(f"{name} feature order differs in {fold_dir.name}")
    y_dev = pd.read_csv(fold_dir / f"{stems['label']}_train.csv").iloc[:, 0].to_numpy(dtype="int64")
    y_test = pd.read_csv(fold_dir / f"{stems['label']}_val.csv").iloc[:, 0].to_numpy(dtype="int64")
    dev = {name: train.T.to_numpy(dtype="float64") for name, (train, _) in pairs.items()}
    test = {name: val.T.to_numpy(dtype="float64") for name, (_, val) in pairs.items()}
    return {"dev": dev, "test": test, "y_dev": y_dev, "y_test": y_test}


def build(cfg: dict, dims: dict[str, int]) -> Oscar:
    return Oscar(
        input_dims=dims,
        num_classes=int(cfg["model"]["num_classes"]),
        dropout=float(cfg["model"]["dropout"]),
    )


def run_cohort(name: str, device: torch.device) -> dict:
    spec = COHORTS[name]
    cfg = yaml.safe_load(open(spec["config"]))
    folds_dir = spec["folds"]
    prefix = spec["prefix"]
    stems = _stems(prefix)
    reference = {
        omic: _read_split_matrix(folds_dir / "fold_1", stems[omic]).index
        for omic in ("mRNA", "CNV", "Proteomics")
    }
    folds = [load_fold(folds_dir / f"fold_{i}", reference, prefix) for i in range(1, 6)]
    dims = {omic: int(folds[0]["dev"][omic].shape[1]) for omic in ("mRNA", "CNV", "Proteomics")}
    params = sum(p.numel() for p in build(cfg, dims).parameters())
    rows = []
    for fold_id, fold in enumerate(folds, start=1):
        row = run_oscar_fold(
            cfg,
            dims,
            fold,
            device,
            MAX_EPOCHS,
            build=lambda cfg=cfg, dims=dims: build(cfg, dims),
        )
        row["fold"] = fold_id
        rows.append(row)
    summary = summarize(rows)
    print(
        f"{name}  F1 {100 * summary['f1_macro_mean']:.2f} ± {100 * summary['f1_macro_std']:.2f}  "
        f"Acc {100 * summary['accuracy_mean']:.2f} ± {100 * summary['accuracy_std']:.2f}",
        flush=True,
    )
    return {"dims": dims, "params_total": params, "folds": rows, "summary": summary}


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    for name in ("BRCA", "LUNG", "COADREAD"):
        cohorts[name] = run_cohort(name, device)

    (OUT_DIR / "report.json").write_text(
        json.dumps({"cohorts": cohorts}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
