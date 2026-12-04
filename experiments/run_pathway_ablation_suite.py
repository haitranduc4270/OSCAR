"""Full Ablation Suite on Pathway-Bottleneck TokenOSCAR (pw_bn_pathformer_res_all3).

Re-runs all ablation tables from the repository replacing OmicToTokens with
PathwayBottleneckToTokens across all 3 omics (Pathformer 1,497 pathways +
unmapped residual: 64 for mRNA/CNV, 16 for RPPA via curated antibody->HGNC
mapping; default T_mRNA=T_CNV=256, T_RPPA=16, M=32):

  Group 1 (t52):       Table 5.2 Component Ablation (7 variants)
  Group 2 (t53):       Table 5.3 Cross-Attention Order (5 new permutations + full)
  Group 3 (t54):       Sensitivity T x M (5 new + full) & 1x128 Attention Contrast (3 new)
  Group 4 (exp238):    Exp 2a Fixed Gates, Exp 3 Wiring, Exp 8 Softmax Alternatives (9 variants)
  Group 5 (baselines): Generalization to MOT & MoXGATE with PathwayBottleneckToTokens (2 variants)

Supports automatic resume via incremental JSON checkpointing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.base import BaseLightningModel
from models.moxgate import FocalLoss, JointCrossAttention
from models.pathway_tokenizer import (
    PathwayBottleneckToTokens,
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from models.token_oscar import ALL_DIRECTED_EDGES, TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_baselines_matched import MOXGATE_CONFIGS, _run_batch_model_fold
from train_baselines_token import TokenModalitySelfAttention
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/pathway_ablation_suite"
UNMAPPED_DIMS = {"mRNA": 64, "CNV": 64, "Proteomics": 16}


class PathwayMOTModel(nn.Module):
    """MOT replacing OmicToTokens with PathwayBottleneckToTokens (all 3 omics)."""

    def __init__(
        self,
        pathway_specs: dict[str, dict],
        num_classes: int,
        num_tokens_map: dict[str, int],
        token_dim: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.3,
        omic_order: tuple[str, ...] = ("CNV", "mRNA", "Proteomics"),
    ):
        super().__init__()
        self.omic_order = tuple(k for k in omic_order if k in pathway_specs)
        self.num_tokens_map = {k: int(num_tokens_map[k]) for k in self.omic_order}
        self.token_dim = token_dim
        self.proj = nn.ModuleDict(
            {
                name: PathwayBottleneckToTokens(
                    spec=pathway_specs[name],
                    num_tokens=self.num_tokens_map[name],
                    token_dim=token_dim,
                    dropout=dropout,
                    unmapped_dim=UNMAPPED_DIMS[name],
                )
                for name in self.omic_order
            }
        )
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=n_heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(token_dim),
            enable_nested_tensor=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(token_dim * len(self.omic_order), 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = torch.cat([self.proj[k](batch[k]) for k in self.omic_order], dim=1)
        h = self.encoder(tokens)
        splits = torch.split(h, [self.num_tokens_map[k] for k in self.omic_order], dim=1)
        pooled = torch.cat([s.mean(dim=1) for s in splits], dim=-1)
        return self.classifier(pooled)


class PathwayMoXGATEModel(BaseLightningModel):
    """MoXGATE replacing OmicToTokens with PathwayBottleneckToTokens (all 3 omics)."""

    def __init__(
        self,
        pathway_specs: dict[str, dict],
        num_classes: int,
        num_tokens_map: dict[str, int],
        token_dim: int = 32,
        classifier_dim: int = 128,
        attn_dropout: float = 0.1,
        classifier_dropout: float = 0.3,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        n_heads: int = 4,
        joint_n_heads: int = 4,
        use_focal_loss: bool = True,
        focal_gamma: float = 2.0,
        lambda_modality: float = 1e-2,
        lambda_cross_frobenius: float = 1e-2,
    ):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.valid_omics = list(pathway_specs.keys())
        self.num_tokens_map = {k: int(num_tokens_map[k]) for k in self.valid_omics}
        self.token_dim = token_dim
        self.use_focal_loss = use_focal_loss
        self.lambda_modality = float(lambda_modality)
        self.lambda_cross_frobenius = float(lambda_cross_frobenius)

        self.encoders = nn.ModuleDict(
            {
                name: PathwayBottleneckToTokens(
                    spec=pathway_specs[name],
                    num_tokens=self.num_tokens_map[name],
                    token_dim=token_dim,
                    dropout=attn_dropout,
                    unmapped_dim=UNMAPPED_DIMS[name],
                )
                for name in self.valid_omics
            }
        )
        self.modality_self_attn = nn.ModuleDict(
            {
                name: TokenModalitySelfAttention(
                    embed_dim=token_dim, n_heads=n_heads, dropout=attn_dropout
                )
                for name in self.valid_omics
            }
        )
        self.joint_cross_attn = JointCrossAttention(
            embed_dim=token_dim, n_heads=joint_n_heads, dropout=attn_dropout
        )
        self.modality_logits = nn.Parameter(torch.zeros(len(self.valid_omics)))
        self.classifier = nn.Sequential(
            nn.Linear(token_dim, classifier_dim),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(classifier_dim, num_classes),
        )
        self.focal_loss = FocalLoss(gamma=focal_gamma)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        latents = [
            self.modality_self_attn[name](self.encoders[name](batch[name]))
            for name in self.valid_omics
        ]
        tokens = torch.cat(latents, dim=1)
        fused_tokens = self.joint_cross_attn(tokens)
        splits = torch.split(fused_tokens, [self.num_tokens_map[k] for k in self.valid_omics], dim=1)
        fused_per_omic = torch.stack([s.mean(dim=1) for s in splits], dim=1)
        weights = torch.softmax(self.modality_logits, dim=0)
        fused = torch.einsum("m,bme->be", weights, fused_per_omic)
        return self.classifier(fused)

    def _compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = self.focal_loss(logits, y) if self.use_focal_loss else F.cross_entropy(logits, y)
        if self.lambda_modality > 0:
            w = torch.softmax(self.modality_logits, dim=0)
            loss = loss + self.lambda_modality * (w - torch.ones_like(w)).pow(2).sum()
        if self.lambda_cross_frobenius > 0:
            loss = loss + self.lambda_cross_frobenius * self.joint_cross_attn.frobenius_penalty()
        return loss


def _default_oscar_cfg(**overrides) -> dict:
    cfg = {
        "kind": "oscar",
        "num_tokens": 256,
        "rppa_tokens": 16,
        "token_dim": 32,
        "use_cross_attention": True,
        "use_gated_fusion": True,
        "use_original_for_proteomics": True,
        "use_self_attention": True,
        "cross_order": ("CNV", "mRNA", "Proteomics"),
        "cross_edges": None,
        "fixed_edge_weights": None,
        "fixed_gate_value": None,
        "attn_type": "softmax",
        "token_layernorm": False,
    }
    cfg.update(overrides)
    return cfg


SECTIONS: dict[str, dict[str, dict]] = {
    # Group 1: Table 5.2 Component Ablation (5 clean variants)
    "t52": {
        "full": _default_oscar_cfg(),
        "concat": _default_oscar_cfg(
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
        ),
        "no_self_attn": _default_oscar_cfg(
            use_cross_attention=True,
            use_gated_fusion=True,
            use_self_attention=False,
        ),
        "no_cross_attn": _default_oscar_cfg(
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=True,
        ),
        "no_gate": _default_oscar_cfg(
            use_cross_attention=True,
            use_gated_fusion=False,
            use_self_attention=True,
        ),
    },
    # Group 2: Table 5.3 Cross-Attention Order (5 new permutations; bio == full)
    "t53": {
        "order_reverse": _default_oscar_cfg(cross_order=("Proteomics", "mRNA", "CNV")),
        "order_mixed": _default_oscar_cfg(cross_order=("mRNA", "CNV", "Proteomics")),
        "order_cnv_prot_mrna": _default_oscar_cfg(cross_order=("CNV", "Proteomics", "mRNA")),
        "order_mrna_prot_cnv": _default_oscar_cfg(cross_order=("mRNA", "Proteomics", "CNV")),
        "order_prot_cnv_mrna": _default_oscar_cfg(cross_order=("Proteomics", "CNV", "mRNA")),
    },
    # Group 3: Table 5.4 Token Grid Sensitivity & 1x128 Attention Contrast (8 variants)
    "t54": {
        "t1_m128": _default_oscar_cfg(num_tokens=1, rppa_tokens=1, token_dim=128),
        "t64_m32": _default_oscar_cfg(num_tokens=64, rppa_tokens=16, token_dim=32),
        "t128_m32": _default_oscar_cfg(num_tokens=128, rppa_tokens=16, token_dim=32),
        "t128_m64": _default_oscar_cfg(num_tokens=128, rppa_tokens=16, token_dim=64),
        "t256_m64": _default_oscar_cfg(num_tokens=256, rppa_tokens=16, token_dim=64),
        "concat_1x128": _default_oscar_cfg(
            num_tokens=1,
            rppa_tokens=1,
            token_dim=128,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
        ),
        "no_self_attn_1x128": _default_oscar_cfg(
            num_tokens=1,
            rppa_tokens=1,
            token_dim=128,
            use_cross_attention=True,
            use_gated_fusion=True,
            use_self_attention=False,
        ),
        "no_cross_attn_1x128": _default_oscar_cfg(
            num_tokens=1,
            rppa_tokens=1,
            token_dim=128,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=True,
        ),
    },
    # Group 4: Exp 2a Fixed Gates, Exp 3 Wiring, Exp 8 Attention Alternatives (9 variants)
    "exp238": {
        "fixed_gate_0.5": _default_oscar_cfg(fixed_gate_value=0.5),
        "fixed_gate_1.0": _default_oscar_cfg(fixed_gate_value=1.0),
        "chained_FT": _default_oscar_cfg(use_original_for_proteomics=False),
        "unrestricted_all2all": _default_oscar_cfg(
            cross_edges=list(ALL_DIRECTED_EDGES),
            fixed_edge_weights=[1.0] * len(ALL_DIRECTED_EDGES),
        ),
        "attn_sigmoid": _default_oscar_cfg(attn_type="sigmoid"),
        "attn_sparsemax": _default_oscar_cfg(attn_type="sparsemax"),
        "attn_sinkhorn": _default_oscar_cfg(attn_type="sinkhorn"),
        "attn_linear_elu": _default_oscar_cfg(attn_type="linear_elu"),
        "tok_layernorm": _default_oscar_cfg(token_layernorm=True),
    },
    # Group 5: Baseline Generalization (MOT & MoXGATE with PathwayBottleneckToTokens)
    "baselines": {
        "mot_pathway": {"kind": "mot", "num_tokens": 256, "rppa_tokens": 16, "token_dim": 32},
        "moxgate_pathway": {"kind": "moxgate", "num_tokens": 256, "rppa_tokens": 16, "token_dim": 32},
    },
}


def build_variant(
    cohort_name: str,
    oscar_cfg: dict,
    dims: dict[str, int],
    vcfg: dict,
    pw_specs: dict[str, dict],
) -> nn.Module:
    kind = vcfg["kind"]
    num_tokens_map = {
        "mRNA": int(vcfg["num_tokens"]),
        "CNV": int(vcfg["num_tokens"]),
        "Proteomics": int(vcfg["rppa_tokens"]),
    }
    if kind == "oscar":
        model_cfg = oscar_cfg["model"]
        train_cfg = oscar_cfg["train"]
        return TokenOSCARModel(
            input_dims=dims,
            num_classes=int(model_cfg["num_classes"]),
            num_tokens=int(vcfg["num_tokens"]),
            token_dim=int(vcfg["token_dim"]),
            d_mid=256,
            n_heads=4,
            n_layers=int(model_cfg["n_layers"]),
            fusion_hidden=int(model_cfg["fusion_hidden"]),
            dropout=float(model_cfg["dropout"]),
            lr=float(train_cfg["lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
            use_cross_attention=bool(vcfg["use_cross_attention"]),
            use_gated_fusion=bool(vcfg["use_gated_fusion"]),
            use_original_for_proteomics=bool(vcfg["use_original_for_proteomics"]),
            use_self_attention=bool(vcfg["use_self_attention"]),
            cross_order=tuple(vcfg["cross_order"]),
            cross_edges=vcfg["cross_edges"],
            fixed_edge_weights=vcfg.get("fixed_edge_weights"),
            fixed_gate_value=vcfg["fixed_gate_value"],
            num_tokens_per_omic={"Proteomics": int(vcfg["rppa_tokens"])},
            encoder_type="pathway_bottleneck",
            attn_type=str(vcfg["attn_type"]),
            token_layernorm=bool(vcfg["token_layernorm"]),
            pathway_specs=pw_specs,
            pathway_unmapped_dim_per_omic=UNMAPPED_DIMS,
        )
    if kind == "mot":
        num_classes = int(oscar_cfg["model"]["num_classes"])
        return PathwayMOTModel(
            pathway_specs=pw_specs,
            num_classes=num_classes,
            num_tokens_map=num_tokens_map,
            token_dim=int(vcfg["token_dim"]),
        )
    if kind == "moxgate":
        mox_cfg = yaml.safe_load(open(ROOT / MOXGATE_CONFIGS[cohort_name]))
        mcfg, tcfg = mox_cfg["model"], mox_cfg["train"]
        return PathwayMoXGATEModel(
            pathway_specs=pw_specs,
            num_classes=int(mcfg["num_classes"]),
            num_tokens_map=num_tokens_map,
            token_dim=int(vcfg["token_dim"]),
            classifier_dim=int(mcfg.get("classifier_dim", 128)),
            attn_dropout=float(mcfg.get("attn_dropout", 0.1)),
            classifier_dropout=float(mcfg.get("classifier_dropout", 0.3)),
            lr=float(tcfg["lr"]),
            weight_decay=float(tcfg["weight_decay"]),
            n_heads=int(mcfg.get("n_heads", 4)),
            joint_n_heads=int(mcfg.get("joint_n_heads", 4)),
            use_focal_loss=bool(mcfg.get("use_focal_loss", True)),
            focal_gamma=float(mcfg.get("focal_gamma", 2.0)),
            lambda_modality=float(mcfg.get("lambda_modality", 1e-2)),
            lambda_cross_frobenius=float(mcfg.get("lambda_cross_frobenius", 1e-2)),
        )
    raise ValueError(f"Unknown variant kind: {kind}")


def run_variant_folds(
    cohort_name: str,
    oscar_cfg: dict,
    dims: dict[str, int],
    folds: list[dict],
    vcfg: dict,
    pw_specs: dict[str, dict],
    device: torch.device,
) -> list[dict]:
    kind = vcfg["kind"]
    rows = []
    for fid, fold in enumerate(folds, start=1):
        if kind == "oscar":
            row = run_oscar_fold(
                oscar_cfg,
                dims,
                fold,
                device,
                MATCHED_MAX_EPOCHS,
                build=lambda: build_variant(cohort_name, oscar_cfg, dims, vcfg, pw_specs),
            )
        elif kind == "mot":
            row = _run_batch_model_fold(
                fold,
                device,
                lambda _d: build_variant(cohort_name, oscar_cfg, dims, vcfg, pw_specs),
                lr=2e-4,
                weight_decay=1e-4,
            )
        elif kind == "moxgate":
            mox_cfg = yaml.safe_load(open(ROOT / MOXGATE_CONFIGS[cohort_name]))
            row = run_oscar_fold(
                mox_cfg,
                dims,
                fold,
                device,
                MATCHED_MAX_EPOCHS,
                build=lambda: build_variant(cohort_name, oscar_cfg, dims, vcfg, pw_specs),
            )
        else:
            raise ValueError(f"Unknown kind: {kind}")
        row["fold"] = fid
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", default="all", help="all or comma-separated: t52,t53,t54,exp238,baselines")
    parser.add_argument("--cohort", default="all", help="all or comma-separated: BRCA,LUNG,COADREAD")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    results: dict[str, dict] = json.loads(out_path.read_text()) if out_path.is_file() else {}

    sec_names = list(SECTIONS.keys()) if args.section == "all" else [s.strip() for s in args.section.split(",")]
    cohorts = ["BRCA", "LUNG", "COADREAD"] if args.cohort == "all" else [c.strip().upper() for c in args.cohort.split(",")]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PathwayAblation] device={device} sections={sec_names} cohorts={cohorts}", flush=True)

    pf_db = load_pathway_sets("pathformer")

    # Preload cohorts once
    cohort_data = {}
    for cohort in cohorts:
        spec = COHORTS[cohort]
        oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
        folds_dir = ROOT / spec["folds"]
        stems = _stems(spec["prefix"])
        ref_cols = {
            name: _read_split_matrix(folds_dir / "fold_1", stems[name]).index
            for name in ("mRNA", "CNV", "Proteomics")
        }
        folds = [load_fold(folds_dir / f"fold_{i}", ref_cols, spec["prefix"]) for i in range(1, 6)]
        dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
        pw_specs = {
            "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
            "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
            "Proteomics": build_pathway_spec(
                list(ref_cols["Proteomics"]),
                pf_db,
                feature_mapper=rppa_feature_to_genes,
            ),
        }
        cohort_data[cohort] = (oscar_cfg, dims, folds, pw_specs)
        results.setdefault(cohort, {})

    for sec in sec_names:
        for vname, vcfg in SECTIONS[sec].items():
            for cohort in cohorts:
                if vname in results[cohort]:
                    s = results[cohort][vname]["summary"]
                    print(
                        f"[SKIP {sec}:{vname} {cohort}] F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                        f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                        flush=True,
                    )
                    continue
                oscar_cfg, dims, folds, pw_specs = cohort_data[cohort]
                probe = build_variant(cohort, oscar_cfg, dims, vcfg, pw_specs)
                params = sum(p.numel() for p in probe.parameters())
                del probe
                rows = run_variant_folds(cohort, oscar_cfg, dims, folds, vcfg, pw_specs, device)
                s = summarize(rows)
                results[cohort][vname] = {
                    "section": sec,
                    "params_total": params,
                    "summary": s,
                    "folds": rows,
                }
                out_path.write_text(json.dumps(results, indent=2))
                print(
                    f"[DONE {sec}:{vname} {cohort}] params={params:,} "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                    f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                    flush=True,
                )

    print(f"\n[PathwayAblation] ALL DONE! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
