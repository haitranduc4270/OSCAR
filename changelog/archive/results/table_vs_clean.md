# F1 vs modsa_symmetric

| Variant | F1 macro (mean ± std) | Δ vs `modsa_symmetric` | 95% CI(Δ) | t | p |
|---------|--------------------------|-------------------|----------|---|---|
| `modsa_symmetric` (baseline) | 0.9000 ± 0.0363 | — | — | — | — |
| `ordered_bias` | 0.8980 ± 0.0266 | -0.0020 | [-0.0182, +0.0143] incl.0 | -0.339 | 0.7518 |
| `soft_gate` | 0.8974 ± 0.0378 | -0.0026 | [-0.0617, +0.0566] incl.0 | -0.120 | 0.9102 |
| `causal` | 0.8810 ± 0.0264 | -0.0189 | [-0.0722, +0.0343] incl.0 | -0.988 | 0.3791 |

_Note: Paired delta 95% CI is the primary uncertainty summary at n=5; p-values are exploratory. CI containing 0 ⇒ no established outperform claim._
