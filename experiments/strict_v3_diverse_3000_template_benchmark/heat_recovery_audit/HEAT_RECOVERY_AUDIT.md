# strict_v3_diverse heat recovery audit

LLM-free audit for whether generated heat data exposes the forcing `f` strongly enough to recover.

## SR target vs true scaled f
- Rows checked: 300
- Exact/near-exact SR target rows: 300 / 300
- NMSE quantiles: `{'min': 8.282659397958502e-22, 'p10': 3.984750222984382e-21, 'median': 1.12222340867284e-20, 'p90': 3.3926582385446126e-20, 'max': 5.639754974776648e-20}`
- Correlation quantiles: `{'min': 0.9999999999999996, 'p10': 0.9999999999999998, 'median': 1.0, 'p90': 1.0000000000000002, 'max': 1.0000000000000004}`

## Blind dictionary baseline (sanity lower bound)
- Sample rows: 300
- Top-k terms: 12
- Corr quantiles: `{'min': 0.7567884657184318, 'p10': 0.948144386627197, 'median': 0.9981035235765229, 'p90': 0.9999991283001828, 'max': 1.0}`
- NMSE quantiles: `{'min': 6.041749781699332e-18, 'p10': 1.0348726437386996e-06, 'median': 0.0026005355592789315, 'p90': 0.09277917980869127, 'max': 0.38544270985696133}`
- Corr >= 0.85: 294 / 300
- Corr >= 0.70: 300 / 300

Interpretation: SR-target audit should be near exact; dictionary baseline is intentionally blind and only a lower-bound, not the final LLM symbolic result.
