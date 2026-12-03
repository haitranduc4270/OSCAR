"""Nested selection of token count T (M=32 fixed) using ONLY inner-validation scores.

For each outer fold k:
  candidates = {T=128, T=256}, each trained with the matched protocol (same inner split, seed 42).
  choose T* = argmax inner_val_f1_macro (first-max rule kept as in the protocol)
  report outer test F1 of T*.
Compared with: fixed T=256 (thesis default), fixed T=128, and the (test-leaking) oracle choice.

Inputs:
  experiments/round2/results/t128_seed42.json            (T=128, new run)
  experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json  (T=256, seed 42)
Output:
  experiments/round2/results/nested_T_selection.json
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[2]
T128 = ROOT / "experiments/round2/results/t128_seed42.json"
EXP5 = ROOT / "experiments/defense_followup/exp5_multiseed_stats/multiseed_results.json"
OUT = ROOT / "experiments/round2/results/nested_T_selection.json"


def main() -> None:
    t128 = json.loads(T128.read_text())
    exp5 = json.loads(EXP5.read_text())["results"]
    report = {}
    for cohort in ("BRCA", "LUNG", "COADREAD"):
        folds256 = exp5[cohort]["TokenOSCAR"]["seeds"]["42"]["folds"]
        folds128 = t128[cohort]["folds"]
        assert [f["fold"] for f in folds256] == [f["fold"] for f in folds128] == [1, 2, 3, 4, 5]
        rows = []
        for a, b in zip(folds256, folds128):
            cand = {
                256: {"inner": a["inner_val_f1_macro"], "test": a["test"]["f1_macro"]},
                128: {"inner": b["inner_val_f1_macro"], "test": b["test"]["f1_macro"]},
            }
            # argmax of inner-val macro-F1; exact ties go to the smaller model (T=128)
            chosen = 256 if cand[256]["inner"] > cand[128]["inner"] else 128
            oracle = max(cand, key=lambda t: cand[t]["test"])
            rows.append(
                {
                    "fold": a["fold"],
                    "inner_256": cand[256]["inner"],
                    "inner_128": cand[128]["inner"],
                    "test_256": cand[256]["test"],
                    "test_128": cand[128]["test"],
                    "chosen_T": chosen,
                    "nested_test": cand[chosen]["test"],
                    "oracle_T": oracle,
                    "oracle_test": cand[oracle]["test"],
                }
            )
        f_nested = [r["nested_test"] for r in rows]
        f256 = [r["test_256"] for r in rows]
        f128 = [r["test_128"] for r in rows]
        foracle = [r["oracle_test"] for r in rows]
        report[cohort] = {
            "folds": rows,
            "fixed_T256_f1": [mean(f256), pstdev(f256)],
            "fixed_T128_f1": [mean(f128), pstdev(f128)],
            "nested_select_f1": [mean(f_nested), pstdev(f_nested)],
            "oracle_test_leaking_f1": [mean(foracle), pstdev(foracle)],
            "chosen_counts": {
                "T256": sum(r["chosen_T"] == 256 for r in rows),
                "T128": sum(r["chosen_T"] == 128 for r in rows),
            },
        }
        s = report[cohort]
        print(
            f"[nested T {cohort}] fixed256={s['fixed_T256_f1'][0]*100:.2f}±{s['fixed_T256_f1'][1]*100:.2f} "
            f"fixed128={s['fixed_T128_f1'][0]*100:.2f}±{s['fixed_T128_f1'][1]*100:.2f} "
            f"nested={s['nested_select_f1'][0]*100:.2f}±{s['nested_select_f1'][1]*100:.2f} "
            f"oracle={s['oracle_test_leaking_f1'][0]*100:.2f} chosen={s['chosen_counts']}",
            flush=True,
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
