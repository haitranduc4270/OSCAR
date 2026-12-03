"""Paired fold statistics for matched 5-fold experiments.

Primary uncertainty report (preferred when n_folds is small):
  mean paired delta and its 95% Student-t confidence interval.
  If the CI for (model - baseline) contains 0, we have not established a
  reliable outperform claim even when the mean delta is positive.

p-values remain available but are exploratory at n=5.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def fold_metric_array(folds: list[dict], metric: str = "f1_macro") -> np.ndarray:
    """Extract per-fold test metric in fold order."""
    ordered = sorted(folds, key=lambda row: int(row["fold"]))
    if metric == "f1_macro":
        return np.asarray([row["test"]["f1_macro"] for row in ordered], dtype=np.float64)
    if metric == "accuracy":
        return np.asarray([row["test"]["accuracy"] for row in ordered], dtype=np.float64)
    raise ValueError(f"Unknown metric {metric}")


def summarize_array(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "n": int(values.size),
        "values": values.tolist(),
    }


def paired_delta_ci(diff: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Mean paired delta and Student-t CI (default 95%)."""
    diff = np.asarray(diff, dtype=np.float64)
    n = int(diff.size)
    if n < 2:
        raise ValueError("Need at least 2 paired folds")
    df = n - 1
    mean = float(diff.mean())
    # sample std for CI / SEM
    sd = float(diff.std(ddof=1))
    sem = sd / np.sqrt(n)
    tcrit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    half = tcrit * sem
    low, high = mean - half, mean + half
    return {
        "delta_mean": mean,
        "delta_std_ddof1": sd,
        "sem": float(sem),
        "ci_alpha": float(alpha),
        "ci_level": float(1.0 - alpha),
        "ci_low": float(low),
        "ci_high": float(high),
        "ci_includes_zero": bool(low <= 0.0 <= high),
        "df": df,
        "n": n,
    }


def paired_ttest(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired Student t-test + 95% CI on paired deltas (a - b)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch {a.shape} vs {b.shape}")
    if a.size < 2:
        raise ValueError("Need at least 2 paired folds")
    diff = a - b
    result = stats.ttest_rel(a, b, alternative="two-sided")
    ci = paired_delta_ci(diff, alpha=0.05)
    return {
        "delta_mean": float(diff.mean()),
        "delta_std": float(diff.std(ddof=0)),
        "t_statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "df": int(a.size - 1),
        "n": int(a.size),
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "ci_level": ci["ci_level"],
        "ci_includes_zero": ci["ci_includes_zero"],
        "sem": ci["sem"],
    }


def compare_variants(
    results: dict[str, Any],
    baseline: str,
    metric: str = "f1_macro",
    candidates: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Paired tests of each candidate vs baseline using raw fold metrics."""
    if baseline not in results:
        raise KeyError(f"Baseline {baseline} missing")
    base_folds = results[baseline]["folds"]
    base = fold_metric_array(base_folds, metric)
    names = candidates or [name for name in results.keys() if name != baseline]
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        if name not in results:
            continue
        other = fold_metric_array(results[name]["folds"], metric)
        summary = summarize_array(other)
        if other.size != base.size or other.size < 2:
            test = {
                "delta_mean": float(other.mean() - base.mean()) if other.size and base.size else float("nan"),
                "delta_std": float("nan"),
                "t_statistic": float("nan"),
                "p_value": float("nan"),
                "df": max(int(min(other.size, base.size) - 1), 0),
                "n": int(min(other.size, base.size)),
                "skipped_reason": "need >=2 paired folds with equal length",
            }
        else:
            test = paired_ttest(other, base)
        out[name] = {
            "baseline": baseline,
            "metric": metric,
            "summary": summary,
            "baseline_summary": summarize_array(base),
            "paired_ttest": test,
        }
    return out


def _fmt_ci(t: dict[str, Any]) -> str:
    low, high = t.get("ci_low"), t.get("ci_high")
    if low is None or high is None or low != low or high != high:
        return "—"
    flag = " incl.0" if t.get("ci_includes_zero") else " excl.0"
    return f"[{low:+.4f}, {high:+.4f}]{flag}"


def format_comparison_table(
    results: dict[str, Any],
    baseline: str,
    variant_order: list[str],
    metric: str = "f1_macro",
    note: str = (
        "Paired delta 95% CI is the primary uncertainty summary at n=5; "
        "p-values are exploratory. CI containing 0 ⇒ no established outperform claim."
    ),
) -> str:
    comps = compare_variants(results, baseline, metric=metric, candidates=variant_order)
    base = fold_metric_array(results[baseline]["folds"], metric)
    base_sum = summarize_array(base)
    metric_label = "F1 macro" if metric == "f1_macro" else "Acc"
    lines = [
        (
            f"| Variant | {metric_label} (mean ± std) | Δ vs `{baseline}` | "
            f"95% CI(Δ) | t | p |"
        ),
        "|---------|--------------------------|-------------------|----------|---|---|",
        (
            f"| `{baseline}` (baseline) | "
            f"{base_sum['mean']:.4f} ± {base_sum['std']:.4f} | "
            f"— | — | — | — |"
        ),
    ]
    for name in variant_order:
        if name == baseline or name not in comps:
            continue
        c = comps[name]
        s = c["summary"]
        t = c["paired_ttest"]
        t_str = "—" if t.get("p_value") != t.get("p_value") else f"{t['t_statistic']:+.3f}"
        p_str = "—" if t.get("p_value") != t.get("p_value") else f"{t['p_value']:.4f}"
        lines.append(
            f"| `{name}` | {s['mean']:.4f} ± {s['std']:.4f} | "
            f"{t['delta_mean']:+.4f} | {_fmt_ci(t)} | {t_str} | {p_str} |"
        )
    lines.append("")
    lines.append(f"_Note: {note}_")
    return "\n".join(lines)
