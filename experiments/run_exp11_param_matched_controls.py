"""Exp 11: Parameter-matched controls (~16.4M params on BRCA, ~18.1M on LUNG/COADREAD)
matching TokenOSCAR 256x32 capacity across:
  - Concat (no-attention, 256x32 widened d_mid)
  - Concat (no-attention, 1x128 widened d_mid)
  - mRNA_only_mlp (widened d_mid)
  - 1x128 Full (widened d_mid)

Evaluated under the exact matched nested 5-fold CV protocol across BRCA, LUNG, COADREAD
(15 runs per configuration) to isolate multi-token + cross-attention gains from parameter count.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.token_oscar import TokenOSCARModel
from oscar_utils import _read_split_matrix, configure_runtime, run_oscar_fold, summarize
from train_token_oscar_matched import COHORTS, MATCHED_MAX_EPOCHS, _stems, load_fold

OUT_DIR = ROOT / "experiments/defense_followup/exp11_param_matched"
RESULTS_PATH = OUT_DIR / "param_matched_results.json"


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_ref_256x32(oscar_cfg: dict, dims: dict[str, int]) -> TokenOSCARModel:
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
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
        use_self_attention=True,
        cross_order=("CNV", "mRNA", "Proteomics"),
    )


def build_variant(oscar_cfg: dict, dims: dict[str, int], vname: str, d_mid: int) -> TokenOSCARModel:
    m = oscar_cfg["model"]
    t = oscar_cfg["train"]
    common = dict(
        num_classes=int(m["num_classes"]),
        d_mid=d_mid,
        n_heads=4,
        n_layers=int(m["n_layers"]),
        fusion_hidden=int(m["fusion_hidden"]),
        dropout=float(m["dropout"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
    )
    if vname == "concat_256x32_matched":
        return TokenOSCARModel(
            input_dims=dims,
            num_tokens=256,
            token_dim=32,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
            **common,
        )
    if vname == "concat_1x128_matched":
        return TokenOSCARModel(
            input_dims=dims,
            num_tokens=1,
            token_dim=128,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
            **common,
        )
    if vname == "mrna_only_mlp_matched":
        return TokenOSCARModel(
            input_dims={"mRNA": dims["mRNA"]},
            num_tokens=256,
            token_dim=32,
            use_cross_attention=False,
            use_gated_fusion=False,
            use_self_attention=False,
            **common,
        )
    if vname == "full_1x128_matched":
        return TokenOSCARModel(
            input_dims=dims,
            num_tokens=1,
            token_dim=128,
            use_cross_attention=True,
            use_gated_fusion=True,
            use_original_for_proteomics=True,
            use_self_attention=True,
            cross_order=("CNV", "mRNA", "Proteomics"),
            **common,
        )
    raise ValueError(f"Unknown variant: {vname}")


def find_matched_d_mid(oscar_cfg: dict, dims: dict[str, int], vname: str, target_params: int) -> tuple[int, int]:
    """Binary search exact integer d_mid whose total param count is closest to target_params."""
    lo, hi = 64, 2048
    while lo < hi:
        mid = (lo + hi) // 2
        p = count_params(build_variant(oscar_cfg, dims, vname, mid))
        if p < target_params:
            lo = mid + 1
        else:
            hi = mid
    best_d = lo
    best_p = count_params(build_variant(oscar_cfg, dims, vname, lo))
    if lo > 64:
        p_prev = count_params(build_variant(oscar_cfg, dims, vname, lo - 1))
        if abs(p_prev - target_params) < abs(best_p - target_params):
            best_d = lo - 1
            best_p = p_prev
    return best_d, best_p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    out_dir = args.out_dir
    results_path = out_dir / "param_matched_results.json"

    configure_runtime()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = [
        "concat_256x32_matched",
        "concat_1x128_matched",
        "mrna_only_mlp_matched",
        "full_1x128_matched",
    ]

    if results_path.exists():
        results = json.loads(results_path.read_text())
    else:
        results = {}

    for cohort in ("BRCA", "LUNG", "COADREAD"):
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
        ref_params = count_params(build_ref_256x32(oscar_cfg, dims))

        results.setdefault(cohort, {})
        results[cohort]["_ref_256x32_params"] = ref_params

        for vname in variants:
            if vname in results[cohort] and len(results[cohort][vname].get("folds", [])) == 5:
                s = results[cohort][vname]["summary"]
                print(
                    f"[Exp11 {cohort} {vname}] CACHED "
                    f"d_mid={results[cohort][vname]['d_mid']} params={results[cohort][vname]['params_total']:,} "
                    f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}%",
                    flush=True,
                )
                continue

            d_mid, params = find_matched_d_mid(oscar_cfg, dims, vname, ref_params)
            t0 = time.time()
            rows = []
            for fid, fold in enumerate(folds, start=1):
                row = run_oscar_fold(
                    oscar_cfg,
                    dims,
                    fold,
                    device,
                    MATCHED_MAX_EPOCHS,
                    build=lambda vn=vname, dm=d_mid: build_variant(oscar_cfg, dims, vn, dm),
                )
                row["fold"] = fid
                rows.append(row)
            s = summarize(rows)
            elapsed = round(time.time() - t0, 1)
            results[cohort][vname] = {
                "d_mid": d_mid,
                "params_total": params,
                "params_rel_diff_pct": round((params / ref_params - 1.0) * 100.0, 4),
                "elapsed_sec": elapsed,
                "summary": s,
                "folds": rows,
            }
            results_path.write_text(json.dumps(results, indent=2))
            print(
                f"[Exp11 {cohort} {vname}] ({elapsed}s) d_mid={d_mid} "
                f"params={params:,} ({(params/ref_params - 1)*100:+.2f}% vs {ref_params:,}) "
                f"F1={s['f1_macro_mean']*100:.2f}±{s['f1_macro_std']*100:.2f}% "
                f"Acc={s['accuracy_mean']*100:.2f}±{s['accuracy_std']*100:.2f}%",
                flush=True,
            )

    print(f"[Exp11] Saved results to {results_path}", flush=True)


if __name__ == "__main__":
    main()
