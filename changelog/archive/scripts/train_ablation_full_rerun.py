"""Full BRCA matched 5-fold re-run of all thread ablations + paired t-tests.

Writes lightning_logs/brca_ablation_full_rerun/{report.json,table_*.md,progress.json}.
Supports resume via progress.json (completed variant names are skipped).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from models.ablation_hypotheses import (
    CascadeReverseOrderModel,
    CascadeStopgradClsModel,
    CascadeThenClsModel,
    EncodeMeanModel,
    OscarNoCrossModSAModel,
)
from models.ablation_swap import (
    MoXGATECascadeModel,
    OscarCascadeJointModel,
    OscarCascadeMeanModel,
    OscarJointModel,
)
from models.moxgate import MoXGATEModel
from models.ordered_clean_fusion import OrderedCleanFusionModel
from pathway_data import _read_split_matrix
from stats_folds import compare_variants, format_comparison_table
from train_ablation_swap import run_fold
from train_five_fold import FOLDS, load_fold, summarize
from train_oscar_matched import build_oscar
from train_pathway_tokens import configure_runtime

OUT_DIR = Path("lightning_logs/brca_ablation_full_rerun")

VARIANT_ORDER = [
    # swap
    "oscar",
    "oscar_focal",
    "oscar_joint",
    "moxgate",
    "moxgate_ce",
    "moxgate_cascade",
    # stage / hyp
    "oscar_no_cross",
    "oscar_cascade_mean",
    "oscar_cascade_joint",
    "oscar_cls_1layer",
    "cascade_stopgrad_cls",
    "cascade_reverse",
    "encode_mean",
    "oscar_no_cross_modsa",
    # clean / order
    "modsa_symmetric",
    "ordered_bias",
    "soft_gate",
    "causal",
]

CLEAN_ORDER_VARIANTS = ["modsa_symmetric", "ordered_bias", "soft_gate", "causal"]
MOXGATE_FAMILY = ["moxgate", "moxgate_ce", "moxgate_cascade", "oscar_no_cross_modsa"]


def build_variant(name: str, oscar_cfg: dict, moxgate_cfg: dict, dims: dict):
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    mm = moxgate_cfg["model"]
    mt = moxgate_cfg["train"]
    common = dict(
        input_dims=dims,
        num_classes=int(m["num_classes"]),
        latent_dim=int(m["latent_dim"]),
        encoder_hidden_dim=int(m["hidden_dim"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        use_focal_loss=False,
    )
    clean_kwargs = dict(
        **{k: v for k, v in common.items() if k != "use_focal_loss"},
        n_heads=int(m["n_heads"]),
        joint_n_heads=int(mm["joint_n_heads"]),
        use_focal_loss=False,
    )

    if name == "oscar":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_focal":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = True
        cfg["model"]["focal_gamma"] = 2.0
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_joint":
        return lambda: OscarJointModel(
            **common,
            joint_n_heads=int(mm["joint_n_heads"]),
            focal_gamma=2.0,
        )

    if name == "moxgate":
        return lambda: MoXGATEModel(
            input_dims=dims,
            num_classes=int(mm["num_classes"]),
            latent_dim=int(mm["latent_dim"]),
            encoder_hidden_dim=int(mm["hidden_dim"]),
            fusion_hidden=int(mm["fusion_hidden"]),
            dropout=float(mm["dropout"]),
            lr=float(mt["lr"]),
            weight_decay=float(mt["weight_decay"]),
            n_heads=int(mm["n_heads"]),
            joint_n_heads=int(mm["joint_n_heads"]),
            use_focal_loss=True,
            focal_gamma=float(mm["focal_gamma"]),
            modality_balance_weight=float(mm["modality_balance_weight"]),
        )

    if name == "moxgate_ce":
        return lambda: MoXGATEModel(
            input_dims=dims,
            num_classes=int(mm["num_classes"]),
            latent_dim=int(mm["latent_dim"]),
            encoder_hidden_dim=int(mm["hidden_dim"]),
            fusion_hidden=int(mm["fusion_hidden"]),
            dropout=float(mm["dropout"]),
            lr=float(mt["lr"]),
            weight_decay=float(mt["weight_decay"]),
            n_heads=int(mm["n_heads"]),
            joint_n_heads=int(mm["joint_n_heads"]),
            use_focal_loss=False,
            focal_gamma=float(mm["focal_gamma"]),
            modality_balance_weight=float(mm["modality_balance_weight"]),
        )

    if name == "moxgate_cascade":
        return lambda: MoXGATECascadeModel(
            **{**common, "use_focal_loss": True},
            n_heads=int(mm["n_heads"]),
            n_layers=int(m["n_layers"]),
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
            focal_gamma=float(mm["focal_gamma"]),
        )

    if name == "oscar_no_cross":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_cross_attention"] = False
        cfg["model"]["use_gated_fusion"] = False
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_cascade_mean":
        return lambda: OscarCascadeMeanModel(
            **common,
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
        )

    if name == "oscar_cascade_joint":
        return lambda: OscarCascadeJointModel(
            **common,
            joint_n_heads=int(mm["joint_n_heads"]),
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
        )

    if name == "oscar_cls_1layer":
        return lambda: CascadeThenClsModel(
            **common,
            n_heads=int(m["n_heads"]),
            n_layers=1,
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
            use_cross_attention=True,
        )

    if name == "cascade_stopgrad_cls":
        return lambda: CascadeStopgradClsModel(
            **common,
            n_heads=int(m["n_heads"]),
            n_layers=int(m["n_layers"]),
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
        )

    if name == "cascade_reverse":
        return lambda: CascadeReverseOrderModel(
            **common,
            n_heads=int(m["n_heads"]),
            n_layers=int(m["n_layers"]),
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
        )

    if name == "encode_mean":
        return lambda: EncodeMeanModel(**common)

    if name == "oscar_no_cross_modsa":
        return lambda: OscarNoCrossModSAModel(
            **common,
            n_heads=int(m["n_heads"]),
            n_layers=int(m["n_layers"]),
        )

    if name == "modsa_symmetric":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="symmetric")

    if name == "ordered_bias":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="ordered_bias")

    if name == "soft_gate":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="soft_gate")

    if name == "causal":
        return lambda: OrderedCleanFusionModel(**clean_kwargs, mode="causal")

    raise ValueError(f"Unknown variant {name}")


def uses_moxgate_cfg(name: str) -> bool:
    return name.startswith("moxgate")


def load_progress(path: Path) -> dict:
    if not path.exists():
        return {"completed": [], "models": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_progress(path: Path, progress: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(progress, indent=2), encoding="utf-8")


def write_tables(results: dict) -> dict[str, str]:
    present = [n for n in VARIANT_ORDER if n in results]
    clean_present = [n for n in CLEAN_ORDER_VARIANTS if n in results]
    mox_present = [n for n in MOXGATE_FAMILY if n in results]
    main = format_comparison_table(
        results,
        baseline="oscar",
        variant_order=present,
        metric="f1_macro",
        note="n=5 paired t-test vs oscar on matched BRCA folds; exploratory (no multiplicity correction)",
    )
    main_acc = format_comparison_table(
        results,
        baseline="oscar",
        variant_order=present,
        metric="accuracy",
        note="n=5 paired t-test vs oscar (accuracy); exploratory",
    )
    clean = (
        format_comparison_table(
            results,
            baseline="modsa_symmetric",
            variant_order=clean_present,
            metric="f1_macro",
            note="n=5 paired t-test vs modsa_symmetric; exploratory",
        )
        if "modsa_symmetric" in results
        else "_modsa_symmetric missing_"
    )
    mox = (
        format_comparison_table(
            results,
            baseline="moxgate",
            variant_order=mox_present,
            metric="f1_macro",
            note="n=5 paired t-test vs moxgate; exploratory",
        )
        if "moxgate" in results
        else "_moxgate missing_"
    )
    return {
        "table_main.md": "# F1 vs oscar\n\n" + main + "\n\n# Acc vs oscar\n\n" + main_acc + "\n",
        "table_vs_clean.md": "# F1 vs modsa_symmetric\n\n" + clean + "\n",
        "table_vs_moxgate.md": "# F1 vs moxgate\n\n" + mox + "\n",
    }


def conclusions(results: dict) -> list[str]:
    vs_oscar = compare_variants(results, "oscar", metric="f1_macro", candidates=VARIANT_ORDER)
    lines = []
    sig = []
    for name, payload in vs_oscar.items():
        if name == "oscar":
            continue
        p = payload["paired_ttest"]["p_value"]
        d = payload["paired_ttest"]["delta_mean"]
        if p < 0.05:
            sig.append(f"`{name}` vs oscar ΔF1={d:+.4f}, p={p:.4f}")
    if sig:
        lines.append("Exploratory p<0.05 vs oscar: " + "; ".join(sig) + ".")
    else:
        lines.append("No variant reached exploratory p<0.05 vs oscar on n=5 folds.")

    vs_clean = compare_variants(
        results, "modsa_symmetric", metric="f1_macro", candidates=CLEAN_ORDER_VARIANTS
    )
    for name in ("ordered_bias", "soft_gate", "causal"):
        if name not in vs_clean:
            continue
        d = vs_clean[name]["paired_ttest"]["delta_mean"]
        p = vs_clean[name]["paired_ttest"]["p_value"]
        lines.append(f"`{name}` vs clean ΔF1={d:+.4f}, p={p:.4f}.")
    return lines


def run_all(variants: list[str] | None = None, max_folds: int | None = None) -> Path:
    oscar_cfg = yaml.safe_load(open("configs/config_self_attn_cross_attn_brca.yaml"))
    moxgate_cfg = yaml.safe_load(open("configs/config_moxgate_brca.yaml"))
    pathway_cfg = yaml.safe_load(open("configs/config_pathway_tokens_brca.yaml"))
    configure_runtime()

    reference = _read_split_matrix(FOLDS / "fold_1", "BRCA_mRNA")
    reference_columns = {
        "mRNA": reference.index,
        "CNV": _read_split_matrix(FOLDS / "fold_1", "BRCA_CNV_1_channel").index,
        "Proteomics": _read_split_matrix(FOLDS / "fold_1", "BRCA_proteomics").index,
    }
    fold_ids = list(range(1, 6 if max_folds is None else max_folds + 1))
    folds = [load_fold(FOLDS / f"fold_{i}", reference_columns) for i in fold_ids]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = int(pathway_cfg["train"]["max_epochs"])
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    print(f"device={device} dims={dims} max_epochs={max_epochs} n_folds={len(folds)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = OUT_DIR / "progress.json"
    progress = load_progress(progress_path)
    todo = variants or VARIANT_ORDER

    for name in todo:
        if name in progress.get("completed", []) and name in progress.get("models", {}):
            print(f"skip completed {name}", flush=True)
            continue
        build = build_variant(name, oscar_cfg, moxgate_cfg, dims)
        cfg = moxgate_cfg if uses_moxgate_cfg(name) else oscar_cfg
        rows = []
        for fold_id, fold in zip(fold_ids, folds):
            row = run_fold(cfg, dims, fold, device, max_epochs, build)
            row["fold"] = fold_id
            rows.append(row)
            print(
                f"{name} fold {fold_id}: epoch {row['chosen_epoch']} "
                f"F1 {row['test']['f1_macro']:.4f} Acc {row['test']['accuracy']:.4f}",
                flush=True,
            )
        progress.setdefault("models", {})[name] = {
            "folds": rows,
            "summary": summarize(rows),
        }
        completed = progress.setdefault("completed", [])
        if name not in completed:
            completed.append(name)
        save_progress(progress_path, progress)
        s = progress["models"][name]["summary"]
        print(
            f"{name} mean F1 {s['f1_macro_mean']:.4f}±{s['f1_macro_std']:.4f}",
            flush=True,
        )

    results = progress["models"]
    present = [n for n in VARIANT_ORDER if n in results]
    missing = [n for n in VARIANT_ORDER if n not in results]
    if missing and variants is None:
        raise SystemExit(f"Incomplete results, missing: {missing}")

    def safe_compare(baseline: str, metric: str, candidates: list[str]) -> dict:
        if baseline not in results:
            return {}
        avail = [n for n in candidates if n in results]
        if not avail:
            return {}
        return compare_variants(results, baseline, metric, avail)

    pairwise = {
        "vs_oscar_f1": safe_compare("oscar", "f1_macro", present),
        "vs_oscar_acc": safe_compare("oscar", "accuracy", present),
        "vs_clean_f1": safe_compare("modsa_symmetric", "f1_macro", CLEAN_ORDER_VARIANTS),
        "vs_moxgate_f1": safe_compare("moxgate", "f1_macro", MOXGATE_FAMILY),
    }
    tables = {}
    if "oscar" in results and len(results["oscar"]["folds"]) >= 2:
        tables = write_tables(results)
    elif "oscar" in results:
        print("Skip markdown tables: need >=2 folds for paired tests display", flush=True)
    concl = (
        conclusions(results)
        if "oscar" in results
        and "modsa_symmetric" in results
        and len(results["oscar"]["folds"]) >= 2
        else []
    )

    report = {
        "protocol": {
            "outer_folds": "csv/processed/BRCA/5-fold",
            "inner_val_fraction": 0.2,
            "inner_seed": 42,
            "max_epochs": max_epochs,
            "selection": "first maximum of inner validation macro-F1",
            "retrain": "all samples in the fold training file",
            "n_folds": len(folds),
            "variants": [n for n in VARIANT_ORDER if n in results],
            "stats_note": "paired Student t-test on per-fold metrics; n=5 exploratory",
        },
        "models": results,
        "pairwise": pairwise,
        "conclusions": concl,
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for filename, text in tables.items():
        (OUT_DIR / filename).write_text(text, encoding="utf-8")
    if concl:
        (OUT_DIR / "conclusions.md").write_text(
            "# Conclusions\n\n" + "\n".join(f"- {line}" for line in concl) + "\n",
            encoding="utf-8",
        )
    print(f"Saved report to {report_path}", flush=True)
    for filename, text in tables.items():
        print(f"\n===== {filename} =====\n{text}", flush=True)
    if concl:
        print("\n".join(concl), flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=None, help="Subset of variants")
    parser.add_argument("--max-folds", type=int, default=None, help="Smoke: limit folds")
    parser.add_argument("--fresh", action="store_true", help="Ignore progress.json")
    args = parser.parse_args()
    if args.fresh and (OUT_DIR / "progress.json").exists():
        (OUT_DIR / "progress.json").unlink()
    run_all(variants=args.variants, max_folds=args.max_folds)


if __name__ == "__main__":
    main()
