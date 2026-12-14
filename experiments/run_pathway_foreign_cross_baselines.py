"""Foreign-style cross-attention baselines on the same pathway tokenizer.

Goal: foil the proposed Bio 2-edge Cross+Gate with cross patterns used outside
cancer multi-omics (not MoXGATE-specific, not internal all2all self-compare).

Held fixed: pw_bn_pathformer_res_all3, matched nested 5-fold, seed=42.

Variants
  proposed          TokenOSCAR Bio 2-edge Cross+Gate, NoSA (suite recipe)
  coattn_bidir      ViLBERT-style: bidirectional cross on Bio pairs (4 edges)
  decoder_primary   Encoder–decoder / Flamingo-style: mRNA queries concat(CNV, Prot)
  moxgate_joint     Pathway residual tokens → mean-pool → MoXGATE joint MHA (Q=K=V)

Usage:
  .venv/bin/python experiments/run_pathway_foreign_cross_baselines.py
  .venv/bin/python experiments/run_pathway_foreign_cross_baselines.py --variants moxgate_joint
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.base import BaseLightningModel
from models.pathway_tokenizer import (
    PathwayBottleneckToTokens,
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from models.moxgate import JointCrossAttention
from models.token_oscar import TokenCrossAttention, TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/pathway_ablation_suite/foreign_cross"
UNMAPPED = {"mRNA": 64, "CNV": 64, "Proteomics": 16}
COHORT_KEYS = ("BRCA", "LUNG", "COADREAD")
NUM_TOKENS = {"mRNA": 256, "CNV": 256, "Proteomics": 16}

# Suite refs for story context (not re-run here).
SUITE_REF = {
    "proposed": {"avg_f1": 92.30, "label": "Proposed Bio 2-edge Cross+Gate"},
    "concat": {"avg_f1": 90.17, "label": "Concat (no cross)"},
    "moxgate_pathway": {"avg_f1": 89.40, "label": "MoXGATE joint on pathway tokens"},
    "all2all": {"avg_f1": 91.13, "label": "Internal all2all 6-edge"},
}

PAIR_BIDIR_EDGES = [
    ("CNV", "mRNA"),
    ("mRNA", "CNV"),
    ("mRNA", "Proteomics"),
    ("Proteomics", "mRNA"),
]


def _pw_encoders(specs: dict[str, dict], dropout: float) -> nn.ModuleDict:
    return nn.ModuleDict(
        {
            name: PathwayBottleneckToTokens(
                spec=specs[name],
                num_tokens=NUM_TOKENS[name],
                token_dim=32,
                dropout=dropout,
                unmapped_dim=UNMAPPED[name],
            )
            for name in ("mRNA", "CNV", "Proteomics")
        }
    )


class DecoderPrimaryCross(BaseLightningModel):
    """Encoder–decoder / Flamingo-style: primary mRNA queries concat(CNV, Prot)."""

    def __init__(self, pathway_specs, num_classes, dropout, lr, weight_decay, fusion_hidden):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.encoders = _pw_encoders(pathway_specs, dropout)
        self.cross = TokenCrossAttention(embed_dim=32, num_heads=4, dropout=dropout)
        self.gate = nn.Sequential(nn.Linear(64, 32), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(32 * 3, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch):
        z = {n: self.encoders[n](batch[n]) for n in self.encoders}
        kv = torch.cat([z["CNV"], z["Proteomics"]], dim=1)
        enh = self.cross(query=z["mRNA"], key_value=kv)
        g = self.gate(torch.cat([z["mRNA"], enh], dim=-1))
        ft = g * enh + (1.0 - g) * z["mRNA"]
        u = torch.cat([ft.mean(1), z["CNV"].mean(1), z["Proteomics"].mean(1)], dim=-1)
        return self.classifier(u)


class PathwayMoXGATEJoint(BaseLightningModel):
    """Same pathway+residual Stage 1, MoXGATE joint fusion: mean-pool → 3 tokens → Q=K=V MHA."""

    def __init__(self, pathway_specs, num_classes, dropout, lr, weight_decay, fusion_hidden):
        super().__init__(num_classes=num_classes, lr=lr, weight_decay=weight_decay)
        self.omic_names = ("mRNA", "CNV", "Proteomics")
        self.encoders = _pw_encoders(pathway_specs, dropout)
        # Paper uses many heads on dim 256; here token_dim=32 → 4 heads (divisible).
        self.joint = JointCrossAttention(embed_dim=32, n_heads=4, dropout=min(dropout, 0.1))
        self.modality_logits = nn.Parameter(torch.zeros(3))
        self.classifier = nn.Sequential(
            nn.Linear(32, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, num_classes),
        )

    def forward(self, batch):
        # Pathway token sequences → one vector per omic (MoXGATE modality token)
        pooled = torch.stack(
            [self.encoders[n](batch[n]).mean(dim=1) for n in self.omic_names],
            dim=1,
        )  # (B, 3, 32)
        fused = self.joint(pooled)
        w = torch.softmax(self.modality_logits, dim=0)
        u = torch.einsum("m,bme->be", w, fused)
        return self.classifier(u)


def build_proposed(oscar_cfg, dims, pw_specs) -> TokenOSCARModel:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
        cross_order=("CNV", "mRNA", "Proteomics"),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED,
    )


def build_coattn_bidir(oscar_cfg, dims, pw_specs) -> TokenOSCARModel:
    """ViLBERT-style co-attention: both directions on the two Bio-adjacent pairs."""
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return TokenOSCARModel(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        num_tokens=256,
        token_dim=32,
        d_mid=256,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_cross_attention=True,
        use_gated_fusion=True,
        use_original_for_proteomics=True,
        use_self_attention=False,
        use_self_gate=False,
        use_pos_embed=False,
        cross_order=("CNV", "mRNA", "Proteomics"),
        cross_edges=list(PAIR_BIDIR_EDGES),
        fixed_edge_weights=[1.0] * len(PAIR_BIDIR_EDGES),
        num_tokens_per_omic={"Proteomics": 16},
        encoder_type="pathway_bottleneck",
        pathway_specs=pw_specs,
        pathway_unmapped_dim_per_omic=UNMAPPED,
    )


def build_decoder_primary(oscar_cfg, dims, pw_specs) -> DecoderPrimaryCross:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return DecoderPrimaryCross(
        pathway_specs=pw_specs,
        num_classes=int(m["num_classes"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        fusion_hidden=int(m["fusion_hidden"]),
    )


def build_moxgate_joint(oscar_cfg, dims, pw_specs) -> PathwayMoXGATEJoint:
    m, t = oscar_cfg["model"], oscar_cfg["train"]
    return PathwayMoXGATEJoint(
        pathway_specs=pw_specs,
        num_classes=int(m["num_classes"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        fusion_hidden=int(m["fusion_hidden"]),
    )


VARIANTS = {
    "proposed": {
        "label": "Proposed Bio 2-edge Cross+Gate (encoder–decoder directed)",
        "family": "proposed",
        "build": build_proposed,
    },
    "coattn_bidir": {
        "label": "ViLBERT-style co-attn (bidir on Bio pairs, 4 edges)",
        "family": "foreign_cross",
        "build": build_coattn_bidir,
    },
    "decoder_primary": {
        "label": "Flamingo/ED-style: mRNA queries concat(CNV, Prot)",
        "family": "foreign_cross",
        "build": build_decoder_primary,
    },
    "moxgate_joint": {
        "label": "Pathway+residual → MoXGATE joint MHA (Q=K=V on 3 pools)",
        "family": "moxgate_cross",
        "build": build_moxgate_joint,
    },
}


def _avg(results: dict, vkey: str, metric: str) -> float | None:
    vals = []
    for cohort in COHORT_KEYS:
        block = results.get(cohort, {}).get(vkey)
        if not block:
            return None
        vals.append(100.0 * block["summary"][f"{metric}_mean"])
    return float(sum(vals) / len(vals))


def _cell(results: dict, vkey: str, cohort: str, metric: str) -> str:
    block = results.get(cohort, {}).get(vkey)
    if not block:
        return "—"
    s = block["summary"]
    return f"{100.0 * s[f'{metric}_mean']:.2f}±{100.0 * s[f'{metric}_std']:.2f}"


def format_markdown(results: dict) -> str:
    lines = [
        "# Foreign-style cross baselines (same pathway tokenizer)",
        "",
        "Proposed Bio 2-edge vs cross patterns from other domains (co-attn, decoder/Flamingo, MoXGATE joint).",
        "Tokenizer fixed: `pw_bn_pathformer_res_all3`. Protocol: matched nested 5-fold, seed=42.",
        "",
        "## Suite context (already run)",
        "",
        "| Ref | Avg F1 |",
        "|---|---:|",
    ]
    for _, meta in SUITE_REF.items():
        lines.append(f"| {meta['label']} | {meta['avg_f1']:.2f} |")

    lines += [
        "",
        "## Macro-F1 (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg F1 | Δ vs proposed |",
        "|---|---|---|---|---:|---:|",
    ]
    prop = _avg(results, "proposed", "f1_macro")
    if prop is None:
        prop = SUITE_REF["proposed"]["avg_f1"]
        lines.append(
            f"| Proposed Bio 2-edge (suite ref) | 89.58 | 96.16 | 91.16 | {prop:.2f} | 0.00 |"
        )
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "f1_macro")
        d = "—" if avg is None else f"{avg - prop:+.2f}"
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'f1_macro')} | "
            f"{_cell(results, vkey, 'LUNG', 'f1_macro')} | {_cell(results, vkey, 'COADREAD', 'f1_macro')} | "
            f"{avg_s} | {d} |"
        )

    lines += [
        "",
        "## Accuracy (%, mean ± std)",
        "",
        "| Variant | BRCA | LUNG | COADREAD | Avg Acc |",
        "|---|---|---|---|---:|",
    ]
    for vkey, vcfg in VARIANTS.items():
        avg = _avg(results, vkey, "accuracy")
        avg_s = "—" if avg is None else f"{avg:.2f}"
        lines.append(
            f"| {vcfg['label']} | {_cell(results, vkey, 'BRCA', 'accuracy')} | "
            f"{_cell(results, vkey, 'LUNG', 'accuracy')} | {_cell(results, vkey, 'COADREAD', 'accuracy')} | "
            f"{avg_s} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--cohorts", nargs="*", default=None)
    parser.add_argument(
        "--skip-proposed",
        action="store_true",
        help="Skip retrain of proposed; use suite ref in the summary table only.",
    )
    args = parser.parse_args()

    selected = list(args.variants) if args.variants else list(VARIANTS)
    if args.skip_proposed:
        selected = [v for v in selected if v != "proposed"]
    cohorts = tuple(args.cohorts) if args.cohorts else COHORT_KEYS
    unknown = [v for v in selected if v not in VARIANTS]
    if unknown:
        raise SystemExit(f"Unknown variants: {unknown}")

    configure_runtime()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "results.json"
    summary_path = args.out_dir / "summary.md"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ForeignCross] device={device} variants={selected} cohorts={list(cohorts)}", flush=True)

    results: dict = json.loads(out_path.read_text()) if out_path.is_file() else {}
    pf_db = load_pathway_sets("pathformer")
    t0 = time.time()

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
                list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
            ),
        }
        results.setdefault(cohort, {})

        for vname in selected:
            if vname in results[cohort]:
                s = results[cohort][vname]["summary"]
                print(
                    f"[SKIP {cohort} {vname}] "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                    flush=True,
                )
                continue

            vcfg = VARIANTS[vname]
            build_fn = vcfg["build"]
            probe = build_fn(oscar_cfg, dims, pw_specs)
            params = int(sum(p.numel() for p in probe.parameters()))
            with torch.no_grad():
                batch = {
                    n: torch.randn(2, dims[n]) for n in dims
                }
                out = probe(batch)
            print(
                f"[PROBE {cohort} {vname}] params={params:,} out={tuple(out.shape)}",
                flush=True,
            )
            del probe

            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda fn=build_fn: fn(oscar_cfg, dims, pw_specs),
                )
                row["fold"] = fid
                rows.append(row)
                print(
                    f"[ForeignCross {cohort} {vname} fold{fid}] "
                    f"F1={row['test']['f1_macro']*100:.2f}% Acc={row['test']['accuracy']*100:.2f}% "
                    f"epoch={row['chosen_epoch']}",
                    flush=True,
                )

            s = summarize(rows)
            results[cohort][vname] = {
                "label": vcfg["label"],
                "family": vcfg["family"],
                "params_total": params,
                "summary": s,
                "folds": rows,
            }
            out_path.write_text(json.dumps(results, indent=2))
            summary_path.write_text(format_markdown(results))
            print(
                f"[DONE {cohort} {vname}] params={params:,} "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    summary_path.write_text(format_markdown(results))
    print(f"\n[ForeignCross] ALL DONE in {time.time()-t0:.1f}s → {out_path}", flush=True)
    print(format_markdown(results), flush=True)


if __name__ == "__main__":
    main()
