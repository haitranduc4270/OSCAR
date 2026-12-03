# F1 vs moxgate

| Variant | F1 macro (mean ± std) | Δ vs `moxgate` | 95% CI(Δ) | t | p |
|---------|--------------------------|-------------------|----------|---|---|
| `moxgate` (baseline) | 0.8928 ± 0.0332 | — | — | — | — |
| `moxgate_ce` | 0.9000 ± 0.0363 | +0.0072 | [-0.0284, +0.0427] incl.0 | +0.560 | 0.6055 |
| `moxgate_cascade` | 0.8714 ± 0.0231 | -0.0215 | [-0.0497, +0.0068] incl.0 | -2.111 | 0.1024 |
| `oscar_no_cross_modsa` | 0.8929 ± 0.0310 | +0.0001 | [-0.0144, +0.0146] incl.0 | +0.018 | 0.9866 |

_Note: Paired delta 95% CI is the primary uncertainty summary at n=5; p-values are exploratory. CI containing 0 ⇒ no established outperform claim._
