"""BRCA matched 5-fold: test OSCAR over-stack hypotheses.

Hypotheses
----------
H1 double mixing     : cascade_stopgrad_cls vs oscar
H2 hard prior conflict: cascade_reverse vs oscar / oscar_no_cross
H3 capacity/depth     : oscar_cls_1layer, oscar_cascade_mean, encode_mean; val-test gap
H4 need one mixer     : encode_mean vs oscar_no_cross; oscar_no_cross_modsa vs moxgate
"""

from __future__ import annotations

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
from models.ablation_swap import OscarCascadeMeanModel
from models.moxgate import MoXGATEModel
from pathway_data import _read_split_matrix
from train_ablation_swap import run_fold
from train_five_fold import FOLDS, load_fold, summarize
from train_oscar_matched import build_oscar
from train_pathway_tokens import configure_runtime

VARIANT_ORDER = [
    "oscar",
    "oscar_no_cross",
    "oscar_cls_1layer",
    "oscar_cascade_mean",
    "cascade_stopgrad_cls",
    "cascade_reverse",
    "encode_mean",
    "oscar_no_cross_modsa",
    "moxgate",
]

VARIANT_META = {
    "oscar": ("cascade+CLS(2)", "H0 baseline"),
    "oscar_no_cross": ("CLS only", "H2/H4 drop stage1"),
    "oscar_cls_1layer": ("cascade+CLS(1)", "H3 shallower CLS"),
    "oscar_cascade_mean": ("cascade+mean", "H3 drop CLS TF"),
    "cascade_stopgrad_cls": ("cascade|stopgrad|CLS", "H1 double mixing"),
    "cascade_reverse": ("reverse cascade+CLS", "H2 prior direction"),
    "encode_mean": ("encode+mean", "H4 no mixer"),
    "oscar_no_cross_modsa": ("modSA+CLS", "H4 + MoXGATE modSA"),
    "moxgate": ("joint+weights", "ceiling"),
}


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

    if name == "oscar":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

    if name == "oscar_no_cross":
        cfg = copy.deepcopy(oscar_cfg)
        cfg["model"]["use_cross_attention"] = False
        cfg["model"]["use_gated_fusion"] = False
        cfg["model"]["use_focal_loss"] = False
        return lambda: build_oscar(cfg, dims)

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

    if name == "oscar_cascade_mean":
        return lambda: OscarCascadeMeanModel(
            **common,
            cross_attn_hidden=int(m["cross_attn_hidden"]),
            gated_fusion_hidden=int(m["gated_fusion_hidden"]),
            use_original_for_proteomics=bool(m["use_original_for_proteomics"]),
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

    raise ValueError(name)


def enrich_summary(rows: list[dict]) -> dict:
    summary = summarize(rows)
    val = np.array([r["inner_val_f1_macro"] for r in rows])
    test = np.array([r["test"]["f1_macro"] for r in rows])
    gap = val - test
    summary["inner_val_f1_mean"] = float(val.mean())
    summary["inner_val_f1_std"] = float(val.std())
    summary["val_minus_test_f1_mean"] = float(gap.mean())
    summary["val_minus_test_f1_std"] = float(gap.std())
    summary["chosen_epoch_mean"] = float(np.mean([r["chosen_epoch"] for r in rows]))
    return summary


def format_table(results: dict) -> str:
    base = results["oscar"]["summary"]["f1_macro_mean"]
    lines = [
        "| Variant | Design | Acc | F1 macro | ΔF1 | val−test F1 | mean epoch | Hyp |",
        "|---------|--------|-----|----------|-----|-------------|------------|-----|",
    ]
    for name in VARIANT_ORDER:
        s = results[name]["summary"]
        design, hyp = VARIANT_META[name]
        acc = f"{s['accuracy_mean']:.4f}±{s['accuracy_std']:.4f}"
        f1 = f"{s['f1_macro_mean']:.4f}±{s['f1_macro_std']:.4f}"
        delta = s["f1_macro_mean"] - base
        gap = f"{s['val_minus_test_f1_mean']:+.3f}±{s['val_minus_test_f1_std']:.3f}"
        ep = f"{s['chosen_epoch_mean']:.1f}"
        lines.append(
            f"| `{name}` | {design} | {acc} | {f1} | {delta:+.4f} | {gap} | {ep} | {hyp} |"
        )
    return "\n".join(lines)


def verdicts(results: dict) -> list[str]:
    s = {k: v["summary"] for k, v in results.items()}
    out = []

    # H1: stopgrad should help if double mixing via backprop hurts
    d_stop = s["cascade_stopgrad_cls"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    if d_stop >= 0.01:
        out.append(
            f"H1 double-mixing: SUPPORTED — stopgrad CLS vs full OSCAR ΔF1={d_stop:+.4f} "
            "(blocking stage2→stage1 grads helps)."
        )
    elif d_stop <= -0.01:
        out.append(
            f"H1 double-mixing: REJECTED as primary — stopgrad hurts/no help ΔF1={d_stop:+.4f} "
            "(joint end-to-end training of both stages is not the main bug)."
        )
    else:
        out.append(
            f"H1 double-mixing: INCONCLUSIVE — stopgrad ΔF1={d_stop:+.4f} (~flat)."
        )

    # H2: reverse prior ~ full OSCAR, and both < no_cross => hard prior not helpful / harmful with CLS
    d_rev = s["cascade_reverse"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    d_nocross = s["oscar_no_cross"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    if d_nocross >= 0.01 and abs(d_rev) < 0.01:
        out.append(
            f"H2 hard-prior conflict: SUPPORTED — dropping cascade helps ({d_nocross:+.4f}) "
            f"while reversing order ≈ full OSCAR ({d_rev:+.4f}); direction itself is not the value, stacking is."
        )
    elif d_rev <= -0.01 and d_nocross >= 0.01:
        out.append(
            f"H2 hard-prior conflict: PARTIAL — reverse hurts ({d_rev:+.4f}) so biology order matters a bit, "
            f"but no-cross still better ({d_nocross:+.4f}) so cascade+CLS stack remains harmful."
        )
    elif d_rev >= 0.01:
        out.append(
            f"H2 hard-prior conflict: WEAKENED — reverse cascade better than OSCAR ({d_rev:+.4f}); "
            "canonical CNV→mRNA→RPPA prior may be wrong for BRCA."
        )
    else:
        out.append(
            f"H2 hard-prior conflict: MIXED — reverse Δ={d_rev:+.4f}, no_cross Δ={d_nocross:+.4f}."
        )

    # H3: shallower / drop CLS helps; larger val-test gap on full OSCAR
    d_1 = s["oscar_cls_1layer"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    d_mean = s["oscar_cascade_mean"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    gap_full = s["oscar"]["val_minus_test_f1_mean"]
    gap_nocross = s["oscar_no_cross"]["val_minus_test_f1_mean"]
    if d_1 >= 0.008 or d_mean >= 0.01:
        gap_note = (
            f" Full OSCAR val−test gap {gap_full:+.3f} vs no_cross {gap_nocross:+.3f}."
        )
        out.append(
            f"H3 capacity/depth overstack: SUPPORTED — CLS(1) Δ={d_1:+.4f}, cascade+mean Δ={d_mean:+.4f}."
            + gap_note
        )
    else:
        out.append(
            f"H3 capacity/depth overstack: WEAK — CLS(1) Δ={d_1:+.4f}, mean Δ={d_mean:+.4f}."
        )

    # H4: need one good mixer; encode_mean weak; modSA closes toward moxgate
    d_mean_enc = s["encode_mean"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    d_modsa = s["oscar_no_cross_modsa"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    d_mox = s["moxgate"]["f1_macro_mean"] - s["oscar"]["f1_macro_mean"]
    d_modsa_vs_mox = s["moxgate"]["f1_macro_mean"] - s["oscar_no_cross_modsa"]["f1_macro_mean"]
    if d_mean_enc <= 0.005 and d_nocross >= 0.01:
        out.append(
            f"H4 need-one-mixer: SUPPORTED — encode+mean Δ={d_mean_enc:+.4f} (too weak), "
            f"single CLS mixer helps ({d_nocross:+.4f}); modSA+CLS Δ={d_modsa:+.4f} "
            f"(remaining to MoXGATE {d_modsa_vs_mox:+.4f}, MoXGATE ceiling Δ={d_mox:+.4f})."
        )
    else:
        out.append(
            f"H4 need-one-mixer: MIXED — encode_mean Δ={d_mean_enc:+.4f}, "
            f"no_cross Δ={d_nocross:+.4f}, modSA Δ={d_modsa:+.4f}, moxgate Δ={d_mox:+.4f}."
        )
    return out


def main() -> None:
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
    folds = [load_fold(FOLDS / f"fold_{i}", reference_columns) for i in range(1, 6)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_epochs = int(pathway_cfg["train"]["max_epochs"])
    dims = {name: folds[0]["dev"][name].shape[1] for name in ("mRNA", "CNV", "Proteomics")}
    print(f"device={device} dims={dims} max_epochs={max_epochs}", flush=True)

    results = {}
    for name in VARIANT_ORDER:
        build = build_variant(name, oscar_cfg, moxgate_cfg, dims)
        cfg = moxgate_cfg if name == "moxgate" else oscar_cfg
        rows = []
        for fold_id, fold in enumerate(folds, start=1):
            row = run_fold(cfg, dims, fold, device, max_epochs, build)
            row["fold"] = fold_id
            rows.append(row)
            print(
                f"{name} fold {fold_id}: epoch {row['chosen_epoch']} "
                f"valF1 {row['inner_val_f1_macro']:.4f} "
                f"testF1 {row['test']['f1_macro']:.4f} "
                f"acc {row['test']['accuracy']:.4f}",
                flush=True,
            )
        results[name] = {"folds": rows, "summary": enrich_summary(rows)}
        s = results[name]["summary"]
        print(
            f"{name} mean F1 {s['f1_macro_mean']:.4f}±{s['f1_macro_std']:.4f} "
            f"val−test {s['val_minus_test_f1_mean']:+.3f} "
            f"epoch {s['chosen_epoch_mean']:.1f}",
            flush=True,
        )

    table = format_table(results)
    lines = verdicts(results)
    report = {
        "protocol": {
            "outer_folds": "csv/processed/BRCA/5-fold",
            "inner_val_fraction": 0.2,
            "inner_seed": 42,
            "max_epochs": max_epochs,
            "selection": "first maximum of inner validation macro-F1",
            "variants": VARIANT_ORDER,
        },
        "models": results,
        "table_markdown": table,
        "verdicts": lines,
    }
    out_dir = Path("lightning_logs/brca_ablation_hypotheses")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    with open(out_dir / "table.md", "w", encoding="utf-8") as handle:
        handle.write(table + "\n\n## Verdicts\n\n")
        for line in lines:
            handle.write(f"- {line}\n")
    print(f"Saved report to {out_dir / 'report.json'}", flush=True)
    print(table, flush=True)
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
