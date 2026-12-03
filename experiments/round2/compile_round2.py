"""Compile round-2 results into one JSON + printed tables (no training).

Reads:
  experiments/round2/results/*.json
  experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json   (TokenOSCAR, Concat dmid256; seeds 42/123/2024)
  experiments/defense_followup/exp11_param_matched/param_matched_results.json (seed-42 matched controls)
Writes:
  experiments/round2/results/round2_summary.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, pstdev, variance

from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "experiments/round2/results"
EXP5 = json.loads((ROOT / "experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json").read_text())["results"]
EXP11 = json.loads((ROOT / "experiments/defense_followup/exp11_param_matched/param_matched_results.json").read_text())
CONCAT_M = json.loads((R / "concat_matched_seeds.json").read_text())
T128 = json.loads((R / "t128_seed42.json").read_text())
WD = json.loads((R / "wd_brca.json").read_text())
PERM = json.loads((R / "perm_brca.json").read_text())["permuted_labels"]
COHORTS = ("BRCA", "LUNG", "COADREAD")
SEEDS = ("42", "123", "2024")


def f1s(folds):
    return [f["test"]["f1_macro"] for f in folds]


def concat_matched_folds(cohort, seed):
    return CONCAT_M[cohort][seed]["folds"]


def nb_test(a, b, k=5):
    """Nadeau-Bengio corrected resampled t-test (same formula as exp5)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    md = mean(d)
    var = variance(d)
    se = math.sqrt((1 / n + 1 / (k - 1)) * var)
    t = md / se
    p = 2 * student_t.sf(abs(t), n - 1)
    tc = student_t.ppf(0.975, n - 1)
    return {"n": n, "mean_diff": md, "t": t, "p": p, "ci95": [md - tc * se, md + tc * se]}


def main() -> None:
    out = {}

    # 1) Per-seed average F1 (3-cohort mean) for the three architectures
    per_seed = {}
    for seed in SEEDS:
        tok = {c: f1s(EXP5[c]["TokenOSCAR"]["seeds"][seed]["folds"]) for c in COHORTS}
        cat256 = {c: f1s(EXP5[c]["Concat"]["seeds"][seed]["folds"]) for c in COHORTS}
        catm = {c: f1s(concat_matched_folds(c, seed)) for c in COHORTS}
        per_seed[seed] = {
            "TokenOSCAR": {c: mean(v) for c, v in tok.items()},
            "Concat_dmid256": {c: mean(v) for c, v in cat256.items()},
            "Concat_matched_dmid257": {c: mean(v) for c, v in catm.items()},
        }
        for k in per_seed[seed]:
            per_seed[seed][k]["Avg"] = mean(per_seed[seed][k][c] for c in COHORTS)
    out["per_seed_mean_F1"] = per_seed
    out["mean_over_3_seeds_Avg_F1"] = {
        k: mean(per_seed[s][k]["Avg"] for s in SEEDS)
        for k in ("TokenOSCAR", "Concat_dmid256", "Concat_matched_dmid257")
    }

    # 2) Nadeau-Bengio: TokenOSCAR vs matched Concat, 15 paired folds per cohort (3 seeds x 5 folds)
    nb = {}
    for c in COHORTS:
        a, b = [], []
        for seed in SEEDS:
            a += f1s(EXP5[c]["TokenOSCAR"]["seeds"][seed]["folds"])
            b += f1s(concat_matched_folds(c, seed))
        nb[c] = nb_test(a, b)
    out["nb_TokenOSCAR_vs_concat_matched"] = nb

    # 3) Seed-42 reproduction check of exp11 matched Concat
    out["exp11_reproduction_seed42"] = {
        c: {
            "exp11_F1": EXP11[c]["concat_256x32_matched"]["summary"]["f1_macro_mean"],
            "round2_F1": CONCAT_M[c]["42"]["summary"]["f1_macro_mean"],
        }
        for c in COHORTS
    }

    # 4) Nested selection of T (already computed)
    out["nested_T"] = json.loads((R / "nested_T_selection.json").read_text())

    # 5) T=128 current architecture
    out["T128_seed42"] = {
        c: {
            "params": T128[c]["params_total"],
            "F1": T128[c]["summary"]["f1_macro_mean"],
            "F1_sd_ddof0": T128[c]["summary"]["f1_macro_std"],
            "Acc": T128[c]["summary"]["accuracy_mean"],
        }
        for c in COHORTS
    }

    # 6) Weight decay (BRCA, seed 42) and permuted-label sanity check
    out["weight_decay_BRCA"] = {
        k: {"F1": WD[k]["summary"]["f1_macro_mean"], "F1_sd": WD[k]["summary"]["f1_macro_std"],
            "chosen_epochs": [r["chosen_epoch"] for r in WD[k]["folds"]]}
        for k in ("wd_0.01", "wd_0.1")
    }
    out["permuted_labels_BRCA"] = {
        "F1": PERM["summary"]["f1_macro_mean"], "F1_sd": PERM["summary"]["f1_macro_std"],
        "Acc": PERM["summary"]["accuracy_mean"],
    }

    (R / "round2_summary.json").write_text(json.dumps(out, indent=2, default=float))

    # Printed tables
    print("Per-seed Avg F1 (3 cohorts):")
    for s in SEEDS:
        p = per_seed[s]
        print(f"  seed {s:5s}  TokenOSCAR={p['TokenOSCAR']['Avg']*100:.2f}  "
              f"Concat_dmid256={p['Concat_dmid256']['Avg']*100:.2f}  "
              f"Concat_matched={p['Concat_matched_dmid257']['Avg']*100:.2f}")
    m = out["mean_over_3_seeds_Avg_F1"]
    print(f"  mean 3 seeds  TokenOSCAR={m['TokenOSCAR']*100:.2f}  Concat_dmid256={m['Concat_dmid256']*100:.2f}  "
          f"Concat_matched={m['Concat_matched_dmid257']*100:.2f}")
    print("NB paired t, TokenOSCAR - Concat_matched (15 folds/cohort):")
    for c in COHORTS:
        r = nb[c]
        print(f"  {c:9s} diff={r['mean_diff']*100:+.2f} t={r['t']:.2f} p={r['p']:.3f} "
              f"CI=[{r['ci95'][0]*100:+.2f},{r['ci95'][1]*100:+.2f}]")
    print("exp11 reproduction (seed 42, matched Concat):")
    for c in COHORTS:
        r = out["exp11_reproduction_seed42"][c]
        print(f"  {c:9s} exp11={r['exp11_F1']*100:.2f} round2={r['round2_F1']*100:.2f}")
    print(f"saved {R / 'round2_summary.json'}")


if __name__ == "__main__":
    main()
