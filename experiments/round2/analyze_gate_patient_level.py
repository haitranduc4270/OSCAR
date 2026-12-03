"""Patient-level re-analysis of the BRCA gate audit (no retraining).

The original audit (Exp 2b, Table 5.x / Appendix B.4) tested coordinates (T x M per patient) as
independent samples (~4M points), which is pseudo-replication. This script uses one value per
patient per gate: the mean gate over all T x M coordinates of that patient (n = 511 per gate).

Input : experiments/defense_followup/exp2b_gate_audit/brca_gate_coord_stats.csv
          (one row per patient x gate; column 'mean' = patient mean over coordinates)
Output: experiments/round2/results/gate_patient_level.json
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from scipy.stats import kruskal, ttest_1samp

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "experiments/defense_followup/exp2b_gate_audit/brca_gate_coord_stats.csv"
OUT = ROOT / "experiments/round2/results/gate_patient_level.json"


def main() -> None:
    rows = list(csv.DictReader(SRC.open()))
    by_gate: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_gate[r["gate"]].append(r)

    report = {}
    for gate, recs in by_gate.items():
        n = len(recs)
        means = [float(r["mean"]) for r in recs]
        frac = [float(r["frac_gt_0.5"]) for r in recs]
        subtypes = sorted({r["class_name"] for r in recs})
        groups = {s: [float(r["mean"]) for r in recs if r["class_name"] == s] for s in subtypes}
        H, p = kruskal(*groups.values())
        k = len(groups)
        eta2_H = (H - k + 1) / (n - k)  # epsilon^2-style effect size for Kruskal-Wallis
        t1, p1 = ttest_1samp(means, 0.5)
        report[gate] = {
            "n_patients": n,
            "patient_mean_of_means": mean(means),
            "patient_sd_of_means": pstdev(means),
            "patient_min": min(means),
            "patient_max": max(means),
            "frac_patients_mean_gt_0.5": sum(m > 0.5 for m in means) / n,
            "mean_within_patient_frac_gt_0.5": mean(frac),
            "one_sample_t_vs_0.5": {"t": float(t1), "p": float(p1)},
            "kruskal_across_subtypes": {"H": float(H), "p": float(p), "eta2_H": float(eta2_H), "k": k},
            "per_subtype": {
                s: {"n": len(v), "mean": mean(v), "sd": pstdev(v)} for s, v in groups.items()
            },
        }
        g = report[gate]
        print(
            f"[gate {gate}] n={n} mean={g['patient_mean_of_means']:.4f} "
            f"frac_pat>0.5={g['frac_patients_mean_gt_0.5']*100:.1f}% "
            f"KW H={H:.2f} p={p:.3g} eta2_H={eta2_H:.3f} | vs0.5 p={p1:.3g}",
            flush=True,
        )
        for s, v in g["per_subtype"].items():
            print(f"    {s:10s} n={v['n']:3d} mean={v['mean']:.4f} sd={v['sd']:.4f}", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
