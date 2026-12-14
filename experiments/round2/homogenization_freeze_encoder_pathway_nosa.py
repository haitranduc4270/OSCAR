"""Encoder-freeze wiring probe: same Z, compare Stage-2 chain vs all2all homogenization.

For each BRCA fold:
  1. Load Pathway NoSA Bio ``chain`` checkpoint (encoders fixed as Z source).
  2. Build three wirings (chain / chain_norm / all2all), copy+freeze encoders.
  3. Nested-select (budget 60 epochs) + retrain Stage-2 + classifier only.
  4. Measure homogenization metrics and Δ(F−Z) under identical Z.

Usage:
  .venv/bin/python -m experiments.round2.homogenization_freeze_encoder_pathway_nosa
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.round2.homogenization_probe import (  # noqa: E402
    MODELS,
    OMICS,
    VARIANT_WEIGHTS,
    extract,
    linear_cka,
    ms,
    probe,
    scale_fold,
)
from experiments.round2.homogenization_probe_pathway_nosa import (  # noqa: E402
    NOSA_CHAIN,
    weighted_cfg,
)
from experiments.run_pathway_ablation_suite import UNMAPPED_DIMS, build_variant  # noqa: E402
from models.pathway_tokenizer import (  # noqa: E402
    build_pathway_spec,
    load_pathway_sets,
    rppa_feature_to_genes,
)
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    inner_split,
    make_loader,
    run_epoch,
    set_seed,
)
from train.token_oscar_matched import COHORTS, _stems, load_fold

COHORT = "BRCA"
CHAIN_CKPT_DIR = ROOT / "lightning_logs/homogenization_probe_pathway_nosa/chain"
OUT_DIR = ROOT / "experiments/round2/homogenization_freeze_encoder_pathway_nosa"
CKPT_DIR = ROOT / "lightning_logs/homogenization_freeze_encoder_pathway_nosa"
MAX_EPOCHS = 60


def _vcfg(name: str) -> dict:
    if name == "chain":
        return dict(NOSA_CHAIN)
    return weighted_cfg(VARIANT_WEIGHTS[name])


def freeze_encoders(model) -> None:
    for p in model.encoders.parameters():
        p.requires_grad_(False)


def load_frozen_wiring(oscar_cfg, dims, pw_specs, device, chain_state: dict, name: str):
    model = build_variant(COHORT, oscar_cfg, dims, _vcfg(name), pw_specs).to(device)
    enc_state = {k: v for k, v in chain_state.items() if k.startswith("encoders.")}
    missing, unexpected = model.load_state_dict(enc_state, strict=False)
    bad_missing = [k for k in missing if k.startswith("encoders.")]
    if bad_missing:
        raise RuntimeError(f"Failed to load encoders for {name}: {bad_missing[:5]}")
    freeze_encoders(model)
    return model


def trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def select_and_retrain(oscar_cfg, build, scaled_full, y_dev, device):
    """Inner 20% nested select on Stage-2+clf only, then retrain on full train."""
    seed = int(oscar_cfg["train"]["seed"])
    bs = int(oscar_cfg["train"]["batch_size"])
    lr = float(oscar_cfg["train"]["lr"])
    wd = float(oscar_cfg["train"]["weight_decay"])
    train_idx, val_idx = inner_split(y_dev, seed)

    def subset(part_idx):
        return {n: scaled_full[n]["train"][part_idx] for n in OMICS}

    # Fit scalers already applied on full train in scaled_full; for nested we use
    # the same scaled train matrix and index into it (matches freeze-Z intent:
    # encoder sees the same preprocessing as the source chain model).
    set_seed(seed)
    model = build().to(device)
    opt = torch.optim.AdamW(trainable_params(model), lr=lr, weight_decay=wd)
    tr = make_loader(*(subset(train_idx)[n] for n in OMICS), y_dev[train_idx], bs, True, seed)
    va = make_loader(*(subset(val_idx)[n] for n in OMICS), y_dev[val_idx], bs, False, seed)
    best_epoch, best_f1 = 1, -1.0
    for epoch in range(1, MAX_EPOCHS + 1):
        run_epoch(model, tr, opt, device)
        score = evaluate(model, va, device)["f1_macro"]
        if score > best_f1:
            best_f1, best_epoch = score, epoch

    set_seed(seed)
    model = build().to(device)
    opt = torch.optim.AdamW(trainable_params(model), lr=lr, weight_decay=wd)
    full = make_loader(*(scaled_full[n]["train"] for n in OMICS), y_dev, bs, True, seed)
    for _ in range(best_epoch):
        run_epoch(model, full, opt, device)
    return model, best_epoch, best_f1


def delta_table(summary: dict) -> str:
    rows = [
        "## Δ(F − Z) under frozen chain encoders (same Z)",
        "",
        "| Metric | chain Δ | chain_norm Δ | all2all Δ |",
        "|---|---:|---:|---:|",
    ]
    specs = [
        ("mRNA off-diag cos", "offcos_mRNA"),
        ("mRNA erank (centered)", "erank_c_mRNA"),
        ("mRNA erank (uncentered)", "erank_u_mRNA"),
        ("CKA flat mRNA–CNV", "cka_flat_mRNA_CNV"),
        ("Probe flat mRNA", "probe_flat_mRNA"),
    ]
    for label, base in specs:
        cells = []
        for m in MODELS:
            zk = f"Z_{base}" if not base.startswith("cka") and not base.startswith("probe") else (
                f"Z_{base}" if base.startswith(("offcos", "erank")) else f"Z_{base}"
            )
            # unify key construction
            if base.startswith("cka_"):
                zk, fk = f"Z_{base}", f"F_{base}"
            elif base.startswith("probe_"):
                zk, fk = f"Z_{base}", f"F_{base}"
            else:
                zk, fk = f"Z_{base}", f"F_{base}"
            zb, fb = summary[m].get(zk), summary[m].get(fk)
            if zb and fb:
                # probe reported as fraction; show raw delta
                cells.append(f"{fb['mean'] - zb['mean']:+.4f}")
            else:
                cells.append("—")
        rows.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    return "\n".join(rows)


def write_summary(out: dict, path: Path) -> None:
    s = out["summary"]

    def cell(model: str, key: str, pct: bool = False) -> str:
        b = s[model].get(key)
        if not b:
            return "—"
        if pct:
            return f"{100 * b['mean']:.1f}±{100 * b['std']:.1f}"
        return f"{b['mean']:.2f}±{b['std']:.2f}"

    lines = [
        "# Encoder-freeze wiring probe — Pathway NoSA (BRCA)",
        "",
        "Encoders frozen from Pathway NoSA Bio **chain** ckpts; Stage-2 + classifier",
        "retrained per wiring (`chain` / `chain_norm` / `all2all`). Same $Z$ across wirings.",
        f"Nested budget: `{MAX_EPOCHS}` epochs, seed=42.",
        "",
        "## Macro-F1 (test)",
        "",
        "| chain | chain_norm | all2all |",
        "|---|---|---|",
        f"| {cell('chain', 'test_f1', True)} | {cell('chain_norm', 'test_f1', True)} | {cell('all2all', 'test_f1', True)} |",
        "",
        "## Homogenization on $F$ (shared Z)",
        "",
        "| Metric | chain | chain_norm | all2all |",
        "|---|---:|---:|---:|",
        f"| $F$ mRNA off-diag cos | {cell('chain', 'F_offcos_mRNA')} | {cell('chain_norm', 'F_offcos_mRNA')} | {cell('all2all', 'F_offcos_mRNA')} |",
        f"| $F$ mRNA erank (centered) | {cell('chain', 'F_erank_c_mRNA')} | {cell('chain_norm', 'F_erank_c_mRNA')} | {cell('all2all', 'F_erank_c_mRNA')} |",
        f"| $\\|F-Z\\|/\\|Z\\|$ mRNA | {cell('chain', 'upd_mRNA')} | {cell('chain_norm', 'upd_mRNA')} | {cell('all2all', 'upd_mRNA')} |",
        f"| CKA flat mRNA–CNV on $F$ | {cell('chain', 'F_cka_flat_mRNA_CNV')} | {cell('chain_norm', 'F_cka_flat_mRNA_CNV')} | {cell('all2all', 'F_cka_flat_mRNA_CNV')} |",
        f"| CKA flat CNV–Prot on $F$ | {cell('chain', 'F_cka_flat_CNV_Proteomics')} | {cell('chain_norm', 'F_cka_flat_CNV_Proteomics')} | {cell('all2all', 'F_cka_flat_CNV_Proteomics')} |",
        f"| Probe flat $F$ mRNA | {cell('chain', 'F_probe_flat_mRNA', True)} | {cell('chain_norm', 'F_probe_flat_mRNA', True)} | {cell('all2all', 'F_probe_flat_mRNA', True)} |",
        "",
        delta_table(s),
        "",
        "**Verdict:** under identical $Z$, if all2all Δ / $F$-CKA still exceeds chain,",
        "topology (not encoder co-adaptation) drives the extra homogenization.",
        "",
        "Raw: `experiments/round2/homogenization_freeze_encoder_pathway_nosa/results.json`",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[freeze-encoder homogen] device={device} max_epochs={MAX_EPOCHS}", flush=True)

    for fold_id in range(1, 6):
        if not (CHAIN_CKPT_DIR / f"fold_{fold_id}.pt").exists():
            raise FileNotFoundError(
                f"Missing chain ckpt {CHAIN_CKPT_DIR / f'fold_{fold_id}.pt'}; "
                "run homogenization_probe_pathway_nosa first."
            )

    spec = COHORTS[COHORT]
    oscar_cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    seed = int(oscar_cfg["train"]["seed"])
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in OMICS}
    pf_db = load_pathway_sets("pathformer")
    pw_specs = {
        "mRNA": build_pathway_spec(list(ref_cols["mRNA"]), pf_db),
        "CNV": build_pathway_spec(list(ref_cols["CNV"]), pf_db),
        "Proteomics": build_pathway_spec(
            list(ref_cols["Proteomics"]), pf_db, feature_mapper=rppa_feature_to_genes
        ),
    }

    fold_metrics = {m: {} for m in MODELS}
    patient_metrics = {m: {} for m in MODELS}
    model_info = {m: [] for m in MODELS}

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {n: fold["dev"][n].shape[1] for n in OMICS}
        scaled = scale_fold(fold)
        xs_tr = {n: scaled[n]["train"] for n in OMICS}
        xs_te = {n: scaled[n]["test"] for n in OMICS}
        chain_blob = torch.load(
            CHAIN_CKPT_DIR / f"fold_{fold_id}.pt", map_location="cpu", weights_only=False
        )
        chain_state = chain_blob["state_dict"]

        for name in MODELS:
            out_ckpt = CKPT_DIR / name / f"fold_{fold_id}.pt"
            if out_ckpt.exists():
                model = load_frozen_wiring(
                    oscar_cfg, dims, pw_specs, device, chain_state, name
                )
                ck = torch.load(out_ckpt, map_location=device, weights_only=False)
                # load full trainable weights (encoders already match)
                model.load_state_dict(ck["state_dict"], strict=False)
                freeze_encoders(model)
                info = {
                    "chosen_epoch": ck["chosen_epoch"],
                    "inner_val_f1": ck.get("inner_val_f1", float("nan")),
                }
                print(
                    f"[fold {fold_id} {name}] loaded freeze-ckpt epoch={info['chosen_epoch']}",
                    flush=True,
                )
            else:
                print(
                    f"[fold {fold_id} {name}] freeze-encoder nested select ...",
                    flush=True,
                )

                def build(n=name):
                    return load_frozen_wiring(
                        oscar_cfg, dims, pw_specs, device, chain_state, n
                    )

                model, best_epoch, inner_f1 = select_and_retrain(
                    oscar_cfg, build, scaled, fold["y_dev"], device
                )
                info = {"chosen_epoch": best_epoch, "inner_val_f1": inner_f1}
                out_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "chosen_epoch": best_epoch,
                        "inner_val_f1": inner_f1,
                        "source_chain_ckpt": str(
                            (CHAIN_CKPT_DIR / f"fold_{fold_id}.pt").relative_to(ROOT)
                        ),
                        "variant": name,
                    },
                    out_ckpt,
                )

            loader = make_loader(*(xs_te[n] for n in OMICS), fold["y_test"], 64, False, seed)
            info["test_f1"] = evaluate(model, loader, device)["f1_macro"]
            pp_te, fe_te, _ = extract(model, xs_te, fold["y_test"], device, check=False)
            _pp_tr, fe_tr, _ = extract(model, xs_tr, fold["y_dev"], device)
            model_info[name].append(info)
            print(
                f"[fold {fold_id} {name}] epoch {info['chosen_epoch']} "
                f"test F1 {info['test_f1']:.4f} inner {info['inner_val_f1']:.4f}",
                flush=True,
            )

            for k, v in pp_te.items():
                fold_metrics[name].setdefault(k, []).append(float(v.mean()))
                patient_metrics[name].setdefault(k, []).append(v)
            for k in ("Z", "F"):
                for a, b in (("mRNA", "CNV"), ("mRNA", "Proteomics"), ("CNV", "Proteomics")):
                    for p in ("mean", "flat"):
                        fold_metrics[name].setdefault(f"{k}_cka_{p}_{a}_{b}", []).append(
                            linear_cka(fe_te[f"{k}_{a}_{p}"], fe_te[f"{k}_{b}_{p}"])
                        )
                for n in OMICS:
                    for p in ("mean", "flat"):
                        fold_metrics[name].setdefault(f"{k}_probe_{p}_{n}", []).append(
                            probe(
                                fe_tr[f"{k}_{n}_{p}"],
                                fold["y_dev"],
                                fe_te[f"{k}_{n}_{p}"],
                                fold["y_test"],
                                p == "flat",
                                seed,
                            )
                        )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {m: {k: ms(v) for k, v in fold_metrics[m].items()} for m in MODELS}
    for m in MODELS:
        summary[m]["test_f1"] = ms([i["test_f1"] for i in model_info[m]])

    # Sanity: Z metrics should nearly match across wirings (same frozen encoders).
    z_sanity = {}
    for k in ("Z_offcos_mRNA", "Z_erank_c_mRNA", "Z_cka_flat_mRNA_CNV"):
        vals = {m: summary[m][k]["mean"] for m in MODELS if k in summary[m]}
        z_sanity[k] = vals
        print(f"[Z-sanity {k}] {vals}", flush=True)

    tests = {}
    for a, b in (("all2all", "chain_norm"), ("all2all", "chain"), ("chain_norm", "chain")):
        tests[f"{a}_vs_{b}"] = {}
        for k in patient_metrics[a]:
            if k not in patient_metrics[b]:
                continue
            xa = np.concatenate(patient_metrics[a][k])
            xb = np.concatenate(patient_metrics[b][k])
            d = xa - xb
            p = float(wilcoxon(xa, xb).pvalue) if np.any(d != 0) else 1.0
            tests[f"{a}_vs_{b}"][k] = {
                "median_diff": float(np.median(d)),
                "mean_diff": float(d.mean()),
                "p": p,
            }
        for k in fold_metrics[a]:
            if "probe" in k or "cka" in k:
                d = np.array(fold_metrics[a][k]) - np.array(fold_metrics[b][k])
                tests[f"{a}_vs_{b}"][k] = {
                    "mean_diff": float(d.mean()),
                    "fold_diffs": d.tolist(),
                    "n_folds_positive": int((d > 0).sum()),
                }

    # Explicit Δ(F-Z) fold means for reporting
    delta_fz = {}
    for m in MODELS:
        delta_fz[m] = {}
        for base in (
            "offcos_mRNA",
            "erank_c_mRNA",
            "erank_u_mRNA",
            "cka_flat_mRNA_CNV",
            "probe_flat_mRNA",
            "probe_flat_Proteomics",
        ):
            zk, fk = f"Z_{base}", f"F_{base}"
            if zk in summary[m] and fk in summary[m]:
                zf = np.array(summary[m][fk]["folds"]) - np.array(summary[m][zk]["folds"])
                delta_fz[m][base] = ms(zf)

    out = {
        "protocol": {
            "cohort": COHORT,
            "tokenizer": "pw_bn_pathformer_res_all3",
            "stack": "Pathway NoSA; encoders frozen from chain; Stage-2+clf trained",
            "max_epochs": MAX_EPOCHS,
            "chain_ckpt_dir": str(CHAIN_CKPT_DIR.relative_to(ROOT)),
            "unmapped_dims": UNMAPPED_DIMS,
            "device": str(device),
        },
        "models": model_info,
        "summary": summary,
        "delta_fz": delta_fz,
        "z_sanity": z_sanity,
        "paired_tests": tests,
    }
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(out, indent=2))
    write_summary(out, OUT_DIR / "summary.md")
    print((OUT_DIR / "summary.md").read_text(), flush=True)
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
