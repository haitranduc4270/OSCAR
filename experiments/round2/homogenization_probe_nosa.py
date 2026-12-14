"""Homogenization probe remaster on NoSA (cross+gate only, no self-attention).

Same three models as ``homogenization_probe.py``, but:
  use_self_attention=False, use_self_gate=False, use_pos_embed=False.

  chain        Bio 2-edge named modules (loads Exp7a-NoSA BRCA ckpts when present)
  chain_norm   same 2 edges via normalized-residual / weighted-edge branch
  all2all      6 edges, same normalized-residual branch

Usage:
  .venv/bin/python -m experiments.round2.homogenization_probe_nosa
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.round2.homogenization_probe import (  # noqa: E402
    ALL_6_EDGES,
    MODELS,
    OMICS,
    VARIANT_WEIGHTS,
    extract,
    linear_cka,
    ms,
    probe,
    retrain_fixed,
    scale_fold,
)
from models.token_oscar import TokenOSCARModel
from oscar_utils import (
    _read_split_matrix,
    configure_runtime,
    evaluate,
    make_loader,
    run_oscar_fold,
)
from train.token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

COHORT = "BRCA"
CHAIN_CKPT = ROOT / "experiments/defense_followup/exp7a_nosa_entropy/ckpts"
ABLATION_JSON = ROOT / "docs/ablation_study/results.json"
CKPT_DIR = ROOT / "lightning_logs/homogenization_probe_nosa"
OUT_DIR = ROOT / "experiments/round2/homogenization_probe_nosa"


def build_nosa_chain(cfg: dict, dims: dict[str, int]) -> TokenOSCARModel:
    m, t = cfg["model"], cfg["train"]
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
    )


def build_nosa_weighted(cfg: dict, dims: dict[str, int], weights: list[float]) -> TokenOSCARModel:
    m, t = cfg["model"], cfg["train"]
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
        cross_edges=ALL_6_EDGES,
        fixed_edge_weights=weights,
        fixed_gate_value=None,
    )


def chain_epochs() -> list[int]:
    payload = json.loads(ABLATION_JSON.read_text())
    folds = payload["variants"]["no_self_attn"]["BRCA"]["folds"]
    by_fold = {int(row["fold"]): int(row["chosen_epoch"]) for row in folds}
    return [by_fold[i] for i in range(1, 6)]


def get_model(name, fold_id, cfg, dims, fold, scaled, device, epochs_chain):
    if name == "chain":
        path = CHAIN_CKPT / f"fold_{fold_id}.pt"
        build = lambda: build_nosa_chain(cfg, dims)  # noqa: E731
        if path.exists():
            model = build().to(device)
            ck = torch.load(path, map_location=device, weights_only=False)
            model.load_state_dict(ck["state_dict"])
            ref = float(ck.get("test", {}).get("f1_macro", float("nan")))
            return model, {"chosen_epoch": int(ck.get("chosen_epoch", epochs_chain[fold_id - 1])), "ref_f1": ref}
        epoch = epochs_chain[fold_id - 1]
        model = retrain_fixed(cfg, build, scaled, fold["y_dev"], epoch, device)
        ref = float("nan")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"state_dict": model.state_dict(), "dims": dims, "chosen_epoch": epoch, "ref_f1": ref},
            path,
        )
        return model, {"chosen_epoch": epoch, "ref_f1": ref}

    path = CKPT_DIR / name / f"fold_{fold_id}.pt"
    build = lambda: build_nosa_weighted(cfg, dims, VARIANT_WEIGHTS[name])  # noqa: E731
    if path.exists():
        model = build().to(device)
        ck = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        return model, {"chosen_epoch": ck["chosen_epoch"], "ref_f1": ck["ref_f1"]}

    print(f"[NoSA {name} fold {fold_id}] nested select + retrain ...", flush=True)
    row = run_oscar_fold(cfg, dims, fold, device, MATCHED_MAX_EPOCHS, build=build)
    epoch, ref = int(row["chosen_epoch"]), float(row["test"]["f1_macro"])
    model = retrain_fixed(cfg, build, scaled, fold["y_dev"], epoch, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "dims": dims, "chosen_epoch": epoch, "ref_f1": ref},
        path,
    )
    return model, {"chosen_epoch": epoch, "ref_f1": ref}


def write_summary_md(out: dict, path: Path) -> None:
    s = out["summary"]

    def cell(model: str, key: str, pct: bool = False) -> str:
        block = s[model].get(key)
        if not block:
            return "—"
        m, sd = block["mean"], block["std"]
        if pct:
            return f"{100 * m:.1f}±{100 * sd:.1f}"
        return f"{m:.2f}±{sd:.2f}"

    lines = [
        "# Homogenization probe — NoSA (BRCA, seed 42)",
        "",
        "Stack: `OmicToTokens 256×32`, cross+gate, **no self-attention / self-gate / pos_embed**.",
        "",
        "Models: `chain` (Bio 2-edge) · `chain_norm` (2-edge + LN residual) · `all2all` (6-edge + LN residual).",
        "",
        "## Macro-F1 (test)",
        "",
        f"| chain | chain_norm | all2all |",
        f"|---|---|---|",
        f"| {cell('chain', 'test_f1', True)} | {cell('chain_norm', 'test_f1', True)} | {cell('all2all', 'test_f1', True)} |",
        "",
        "## Homogenization markers on $F$ (mean ± std over folds)",
        "",
        "| Metric | chain | chain_norm | all2all |",
        "|---|---:|---:|---:|",
        f"| $F$ mRNA off-diag cos | {cell('chain', 'F_offcos_mRNA')} | {cell('chain_norm', 'F_offcos_mRNA')} | {cell('all2all', 'F_offcos_mRNA')} |",
        f"| $F$ mRNA erank (centered) | {cell('chain', 'F_erank_c_mRNA')} | {cell('chain_norm', 'F_erank_c_mRNA')} | {cell('all2all', 'F_erank_c_mRNA')} |",
        f"| $F$ mRNA erank (uncentered) | {cell('chain', 'F_erank_u_mRNA')} | {cell('chain_norm', 'F_erank_u_mRNA')} | {cell('all2all', 'F_erank_u_mRNA')} |",
        f"| $\\|F-Z\\|/\\|Z\\|$ mRNA | {cell('chain', 'upd_mRNA')} | {cell('chain_norm', 'upd_mRNA')} | {cell('all2all', 'upd_mRNA')} |",
        f"| CKA flat mRNA–CNV on $F$ | {cell('chain', 'F_cka_flat_mRNA_CNV')} | {cell('chain_norm', 'F_cka_flat_mRNA_CNV')} | {cell('all2all', 'F_cka_flat_mRNA_CNV')} |",
        f"| CKA flat CNV–Prot on $F$ | {cell('chain', 'F_cka_flat_CNV_Proteomics')} | {cell('chain_norm', 'F_cka_flat_CNV_Proteomics')} | {cell('all2all', 'F_cka_flat_CNV_Proteomics')} |",
        f"| Probe flat $F$ mRNA | {cell('chain', 'F_probe_flat_mRNA', True)} | {cell('chain_norm', 'F_probe_flat_mRNA', True)} | {cell('all2all', 'F_probe_flat_mRNA', True)} |",
        f"| Probe flat $F$ Proteomics | {cell('chain', 'F_probe_flat_Proteomics', True)} | {cell('chain_norm', 'F_probe_flat_Proteomics', True)} | {cell('all2all', 'F_probe_flat_Proteomics', True)} |",
        "",
        "Raw JSON: `experiments/round2/homogenization_probe_nosa/results.json`",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_runtime()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[NoSA homogen] device={device}", flush=True)

    spec = COHORTS[COHORT]
    cfg = yaml.safe_load(open(ROOT / spec["oscar"]))
    seed = int(cfg["train"]["seed"])
    folds_dir = ROOT / spec["folds"]
    stems = _stems(spec["prefix"])
    ref_cols = {n: _read_split_matrix(folds_dir / "fold_1", stems[n]).index for n in OMICS}
    epochs_chain = chain_epochs()
    print(f"[NoSA homogen] chain epochs={epochs_chain}", flush=True)

    fold_metrics = {m: {} for m in MODELS}
    patient_metrics = {m: {} for m in MODELS}
    model_info = {m: [] for m in MODELS}

    for fold_id in range(1, 6):
        fold = load_fold(folds_dir / f"fold_{fold_id}", ref_cols, spec["prefix"])
        dims = {n: fold["dev"][n].shape[1] for n in OMICS}
        scaled = scale_fold(fold)
        xs_tr = {n: scaled[n]["train"] for n in OMICS}
        xs_te = {n: scaled[n]["test"] for n in OMICS}
        for m in MODELS:
            model, info = get_model(m, fold_id, cfg, dims, fold, scaled, device, epochs_chain)
            loader = make_loader(*(xs_te[n] for n in OMICS), fold["y_test"], 64, False, seed)
            info["test_f1"] = evaluate(model, loader, device)["f1_macro"]
            pp_te, fe_te, err = extract(model, xs_te, fold["y_test"], device, check=False)
            _pp_tr, fe_tr, _ = extract(model, xs_tr, fold["y_dev"], device)
            info["stage2_recon_max_abs_err"] = err
            model_info[m].append(info)
            print(
                f"[fold {fold_id} {m}] epoch {info['chosen_epoch']} test F1 {info['test_f1']:.4f} "
                f"(ref {info['ref_f1']:.4f})",
                flush=True,
            )

            for k, v in pp_te.items():
                fold_metrics[m].setdefault(k, []).append(float(v.mean()))
                patient_metrics[m].setdefault(k, []).append(v)
            for k in ("Z", "F"):
                for a, b in (("mRNA", "CNV"), ("mRNA", "Proteomics"), ("CNV", "Proteomics")):
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_cka_{p}_{a}_{b}", []).append(
                            linear_cka(fe_te[f"{k}_{a}_{p}"], fe_te[f"{k}_{b}_{p}"])
                        )
                for n in OMICS:
                    for p in ("mean", "flat"):
                        fold_metrics[m].setdefault(f"{k}_probe_{p}_{n}", []).append(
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

    from scipy.stats import wilcoxon

    summary = {m: {k: ms(v) for k, v in fold_metrics[m].items()} for m in MODELS}
    for m in MODELS:
        summary[m]["test_f1"] = ms([i["test_f1"] for i in model_info[m]])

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

    out = {
        "protocol": {
            "cohort": COHORT,
            "stack": "NoSA OmicToTokens 256x32 cross+gate",
            "use_self_attention": False,
            "chain_ckpt": str(CHAIN_CKPT.relative_to(ROOT)),
            "device": str(device),
        },
        "models": model_info,
        "summary": summary,
        "paired_tests": tests,
    }
    out_json = OUT_DIR / "results.json"
    out_json.write_text(json.dumps(out, indent=2))
    write_summary_md(out, OUT_DIR / "summary.md")
    print((OUT_DIR / "summary.md").read_text(), flush=True)
    print(f"saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
