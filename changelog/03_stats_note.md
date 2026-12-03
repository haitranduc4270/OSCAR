# How we report model differences (BRCA matched 5-fold)

## Choice
For small `n_folds=5`, the **primary** summary is not the p-value alone.

Use the **paired mean delta** and its **95% Student-t confidence interval**:

- Per fold \(i\): \(d_i = \mathrm{metric}(\mathrm{model}, i) - \mathrm{metric}(\mathrm{baseline}, i)\)
- Report \(\bar d\) and 95% CI for the mean of \(\{d_i\}\)
- Implemented in [`stats_folds.py`](../../stats_folds.py) as `paired_delta_ci` / fields `ci_low`, `ci_high`, `ci_includes_zero`

## How to read it
- Mean Δ > 0: model scored higher than baseline on these folds.
- **CI contains 0**: uncertainty still overlaps “no difference” → **do not claim a proven outperform**, even if mean Δ looks good.
- **CI entirely above 0**: evidence for a positive difference at the 95% CI level (still exploratory with n=5; no multiplicity correction).

Paired t / p remain in the tables as secondary, exploratory diagnostics.

## Example (from this rerun)
`moxgate` vs `oscar` on F1: positive mean Δ, but 95% CI includes 0 (same qualitative message as p≈0.14).
