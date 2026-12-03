"""Compile round-2 RQ3 results: pathway vs unconstrained vs random grouping.

Reads:
  experiments/round2/results/pathway_nosa_seeds.json      (pw3_nosa: seeds 42 check, 123, 2024)
  experiments/round2/results/pathway_full_seeds.json      (pw3_full: seeds 123, 2024)
  experiments/round2/results/pathway_concat_seeds.json    (pw3_concat: seeds 123, 2024)
  experiments/round2/results/unconstrained_nosa_seeds.json (unc_nosa: seeds 42, 123, 2024)
  experiments/round2/results/random_all3_nosa.json        (rand_all3: 2 random draws, seed 42)
  experiments/round2/results/random_hallmark_bn.json      (rand_hallmark: real + 3 draws, seed 42)
  experiments/pathway_ablation_suite/results.json         (seed 42 pathway full / concat / no-SA)
  experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json (unconstrained full / concat, 3 seeds)
  experiments/defense_followup/exp10_pathway_tokenizer/exp10_results.json (Hallmark pw_bn seed 42)

Writes: experiments/round2/results/round2_pathway_summary.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, variance

from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "experiments/round2/results"
COHORTS = ("BRCA", "LUNG", "COADREAD")
SEEDS = ("42", "123", "2024")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def f1_list(res: dict) -> list[float]:
    """Per-fold test macro-F1 in percent."""
    return [100.0 * f["test"]["f1_macro"] for f in res["folds"]]


def nb_test(a: list[float], b: list[float], k: int = 5) -> dict:
    """Nadeau-Bengio corrected resampled paired t-test (same formula as exp5 / round 2)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    md = mean(d)
    var = variance(d)
    se = math.sqrt((1 / n + 1 / (k - 1)) * var)
    t = md / se
    p = 2 * student_t.sf(abs(t), n - 1)
    tc = student_t.ppf(0.975, n - 1)
    return {
        "n_pairs": n,
        "mean_diff": round(md, 3),
        "t": round(t, 3),
        "p": round(float(p), 4),
        "ci95": [round(md - tc * se, 3), round(md + tc * se, 3)],
    }


def main() -> None:
    # ---- load sources
    pw_nosa = load(R / "pathway_nosa_seeds.json")
    pw_full_new = load(R / "pathway_full_seeds.json")
    pw_concat_new = load(R / "pathway_concat_seeds.json")
    unc_nosa = load(R / "unconstrained_nosa_seeds.json")
    rand_all3 = load(R / "random_all3_nosa.json")
    rand_hm = load(R / "random_hallmark_bn.json")
    suite = load(ROOT / "experiments/pathway_ablation_suite/results.json")
    exp5 = load(ROOT / "experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json")["results"]
    exp10 = load(ROOT / "experiments/defense_followup/exp10_pathway_tokenizer/exp10_results.json")

    # ---- assemble per-config fold lists: cfg[name][seed][cohort] -> list of 5 fold F1
    cfg: dict[str, dict[str, dict[str, list[float]]]] = {
        "pathway_nosa": {}, "pathway_full": {}, "pathway_concat": {},
        "unconstrained_nosa": {}, "unconstrained_full": {}, "unconstrained_concat": {},
    }

    def put(name, seed, cohort, folds):
        cfg[name].setdefault(seed, {})[cohort] = folds

    for c in COHORTS:
        for s in SEEDS:
            put("pathway_nosa", s, c, f1_list(pw_nosa[c]["real"][s]))
            put("unconstrained_nosa", s, c, f1_list(unc_nosa[c][s]))
        for s in ("123", "2024"):
            put("pathway_full", s, c, f1_list(pw_full_new[c]["real"][s]))
            put("pathway_concat", s, c, f1_list(pw_concat_new[c]["real"][s]))
        # seed 42 pathway full / concat from the existing suite (same specs, same protocol)
        put("pathway_full", "42", c, f1_list(suite[c]["full"]))
        put("pathway_concat", "42", c, f1_list(suite[c]["concat"]))
        # unconstrained full / concat, 3 seeds, from exp5
        for s in SEEDS:
            put("unconstrained_full", s, c, f1_list(exp5[c]["TokenOSCAR"]["seeds"][s]))
            put("unconstrained_concat", s, c, f1_list(exp5[c]["Concat"]["seeds"][s]))

    def avg_by_seed(name: str) -> dict[str, float]:
        out = {}
        for s in SEEDS:
            out[s] = round(mean(mean(cfg[name][s][c]) for c in COHORTS), 2)
        return out

    def three_seed_mean(name: str) -> dict:
        per_seed = avg_by_seed(name)
        vals = list(per_seed.values())
        return {
            "per_seed_avgF1": per_seed,
            "mean_over_3_seeds": round(mean(vals), 2),
            "per_cohort_3seed_mean": {
                c: round(mean(mean(cfg[name][s][c]) for s in SEEDS), 2) for c in COHORTS
            },
        }

    names = list(cfg)
    summary: dict = {"configs": {n: three_seed_mean(n) for n in names}}

    # ---- paired comparisons over all (seed, cohort, fold) = 45 pairs; per-cohort = 15 pairs
    def paired(a: str, b: str) -> dict:
        va, vb = [], []
        for s in SEEDS:
            for c in COHORTS:
                va += cfg[a][s][c]
                vb += cfg[b][s][c]
        out = {"all_45": nb_test(va, vb), "per_cohort": {}}
        for c in COHORTS:
            ca, cb = [], []
            for s in SEEDS:
                ca += cfg[a][s][c]
                cb += cfg[b][s][c]
            out["per_cohort"][c] = nb_test(ca, cb)
        return out

    comparisons = {
        "pathway_nosa_minus_unconstrained_nosa": ("pathway_nosa", "unconstrained_nosa"),
        "pathway_full_minus_unconstrained_full": ("pathway_full", "unconstrained_full"),
        "pathway_nosa_minus_pathway_concat": ("pathway_nosa", "pathway_concat"),
        "pathway_full_minus_pathway_concat": ("pathway_full", "pathway_concat"),
        "pathway_full_minus_pathway_nosa (self-attn effect, pathway)": ("pathway_full", "pathway_nosa"),
        "unconstrained_full_minus_unconstrained_nosa (self-attn effect, unconstrained)": (
            "unconstrained_full", "unconstrained_nosa"),
        "unconstrained_full_minus_unconstrained_concat": ("unconstrained_full", "unconstrained_concat"),
    }
    summary["paired_tests_3seed"] = {k: paired(*v) for k, v in comparisons.items()}

    # ---- random-grouping control (seed 42 only)
    real42_all3 = {c: f1_list(pw_nosa[c]["real"]["42"]) for c in COHORTS}
    rand_draws = {}
    for d in ("draw1", "draw2"):
        folds = {c: f1_list(rand_all3[c][d]["42"]) for c in COHORTS}
        rand_draws[d] = {
            "avgF1": round(mean(mean(folds[c]) for c in COHORTS), 2),
            "per_cohort": {c: round(mean(folds[c]), 2) for c in COHORTS},
            "real_minus_draw": nb_test(
                [x for c in COHORTS for x in real42_all3[c]],
                [x for c in COHORTS for x in folds[c]],
            ),
        }
    all3_rand_avg = [rand_draws[d]["avgF1"] for d in rand_draws]
    summary["random_grouping_all3_nosa_seed42"] = {
        "real_avgF1_seed42": round(mean(mean(real42_all3[c]) for c in COHORTS), 2),
        "real_per_cohort_seed42": {c: round(mean(real42_all3[c]), 2) for c in COHORTS},
        "random_draws": rand_draws,
        "random_mean_over_draws": round(mean(all3_rand_avg), 2),
    }

    real_hm = {c: f1_list(rand_hm[c]["real"]["42"]) for c in COHORTS}
    hm_draws = {}
    for d in ("draw1", "draw2", "draw3"):
        folds = {c: f1_list(rand_hm[c][d]["42"]) for c in COHORTS}
        hm_draws[d] = {
            "avgF1": round(mean(mean(folds[c]) for c in COHORTS), 2),
            "per_cohort": {c: round(mean(folds[c]), 2) for c in COHORTS},
            "real_minus_draw": nb_test(
                [x for c in COHORTS for x in real_hm[c]],
                [x for c in COHORTS for x in folds[c]],
            ),
        }
    summary["random_grouping_hallmark_bn_seed42"] = {
        "real_avgF1_seed42": round(mean(mean(real_hm[c]) for c in COHORTS), 2),
        "real_per_cohort_seed42": {c: round(mean(real_hm[c]), 2) for c in COHORTS},
        "random_draws": hm_draws,
        "random_mean_over_draws": round(mean(v["avgF1"] for v in hm_draws.values()), 2),
    }

    # ---- reproduction checks against previously recorded numbers
    suite_nosa_avg = mean(suite[c]["no_self_attn"]["summary"]["f1_macro_mean"] * 100 for c in COHORTS)
    suite_full_avg = mean(suite[c]["full"]["summary"]["f1_macro_mean"] * 100 for c in COHORTS)
    suite_concat_avg = mean(suite[c]["concat"]["summary"]["f1_macro_mean"] * 100 for c in COHORTS)
    unc_nosa_table53 = {"BRCA": 88.71, "LUNG": 95.72, "COADREAD": 87.96}  # Table 5.3 panel B, no self-attn
    exp10_hm = {c: exp10[c]["pw_bn_hallmark"]["summary"]["f1_macro_mean"] * 100 for c in COHORTS}
    summary["reproduction_checks"] = {
        "pathway_nosa_seed42_new_minus_suite_per_cohort": {
            c: round(mean(f1_list(pw_nosa[c]["real"]["42"])) - suite[c]["no_self_attn"]["summary"]["f1_macro_mean"] * 100, 4)
            for c in COHORTS
        },
        "suite_pathway_nosa_seed42_avg": round(suite_nosa_avg, 2),
        "suite_pathway_full_seed42_avg": round(suite_full_avg, 2),
        "suite_pathway_concat_seed42_avg": round(suite_concat_avg, 2),
        "unconstrained_nosa_seed42_new_per_cohort": {
            c: round(mean(f1_list(unc_nosa[c]["42"])), 2) for c in COHORTS
        },
        "unconstrained_nosa_seed42_table53": unc_nosa_table53,
        "hallmark_bn_seed42_real_new_minus_exp10": {
            c: round(mean(real_hm[c]) - exp10_hm[c], 4) for c in COHORTS
        },
    }

    out_path = R / "round2_pathway_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))

    # ---- print a compact report
    print("== 3-seed averages (avg over 3 cohorts, macro-F1 %)")
    for n in names:
        s = summary["configs"][n]
        print(f"{n:22s} seeds={s['per_seed_avgF1']} mean={s['mean_over_3_seeds']}")
    print("\n== paired NB tests (45 pairs; per-cohort 15 pairs)")
    for k, v in summary["paired_tests_3seed"].items():
        a = v["all_45"]
        pc = "  ".join(f"{c}: d={v['per_cohort'][c]['mean_diff']:+.2f} p={v['per_cohort'][c]['p']:.3f}" for c in COHORTS)
        print(f"{k}\n   all: d={a['mean_diff']:+.2f} CI={a['ci95']} p={a['p']:.3f}\n   {pc}")
    print("\n== random grouping (seed 42)")
    print(json.dumps(summary["random_grouping_all3_nosa_seed42"], indent=1))
    print(json.dumps(summary["random_grouping_hallmark_bn_seed42"], indent=1))
    print("\n== reproduction")
    print(json.dumps(summary["reproduction_checks"], indent=1))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
