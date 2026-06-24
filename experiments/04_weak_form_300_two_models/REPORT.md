# Weak-form 300 WBENCH recovery report

This report answers the recovery question: **how well did the run recover the true forcing term `f(x)` and boundary parameter `g`, and how close is the discovered `f` to the original generating formula?** It is not an LLM-vs-LLM leaderboard.

## Dataset and scoring view

- Benchmarks: 300 accepted `WBENCH_*` wave problems.
- Attempts available: 600 rows = 300 problems × 2 term-selection runs.
- Primary view below: **best recovered `f` per benchmark** using the lower `f_nmse_ood` among the two attempts. This answers whether the pipeline found a good forcing for each benchmark. Model provenance is retained in `recovery_analysis.csv`.
- `f_nmse_ood`: numerical NMSE between discovered forcing `f_hat(x)` and true forcing `f*(x)` on the x-grid. Lower is better; this is the main formula-recovery score.
- `forward_nmse_ood`: NMSE after solving the PDE with discovered `f_hat,g_hat` and comparing the resulting OOD solution to the true OOD solution. Lower is better; this can be good even when `f` is not symbolically/numerically exact because the forward PDE map smooths and aliases forcing errors.

## Executive summary

- `g` recovery is essentially exact: median `|g-g*| = 1.184e-15`, max `8.660e-15`.
- `f` formula recovery is **not exact** overall. Best-per-problem median `f_nmse_ood = 0.5719` and mean `0.5690`.
- Only **17/300 (5.7%)** benchmarks reach `f_nmse_ood <= 0.1`; **60/300 (20.0%)** reach `<= 0.25`.
- Forward OOD solution recovery is much better than direct `f` recovery: median `forward_nmse_ood = 0.0724`; **162/300 (54.0%)** are `<= 0.1`.
- Strict symbolic family match is **0/300** in the best-per-problem view. The selected sparse dictionary almost always includes Fourier/localized-oscillation proxy terms even when the original formula is Gaussian, rational, polynomial, or smooth-step. Therefore the discovered expression is usually a **functional proxy**, not the original closed form.

## Aggregate recovery metrics: best per benchmark

| metric | n | median | mean | p25 | p75 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f NMSE | 300 | 0.5719 | 0.5690 | 0.2893 | 0.8548 | 0.9529 | 2.024e-04 | 1.0607 |
| forward OOD NMSE | 300 | 0.0724 | 0.2308 | 0.0125 | 0.3131 | 0.7170 | 9.631e-06 | 2.5739 |
| forward OOD final-t NMSE | 300 | 0.0886 | 0.6949 | 0.0124 | 0.5509 | 1.6856 | 1.724e-05 | 12.8844 |
| abs(g-g*) | 300 | 1.184e-15 | 1.853e-15 | 5.583e-16 | 2.887e-15 | 3.997e-15 | 0.0000 | 8.660e-15 |

## Threshold counts

### Direct forcing recovery `f_nmse_ood`

| threshold | count <= threshold | percent |
|---:|---:|---:|
| 0.0010 | 2/300 | 0.7% |
| 0.0100 | 3/300 | 1.0% |
| 0.0500 | 9/300 | 3.0% |
| 0.1000 | 17/300 | 5.7% |
| 0.2500 | 60/300 | 20.0% |
| 0.5000 | 129/300 | 43.0% |
| 1.0000 | 294/300 | 98.0% |

### Forward OOD solution recovery `forward_nmse_ood`

| threshold | count <= threshold | percent |
|---:|---:|---:|
| 0.0010 | 18/300 | 6.0% |
| 0.0100 | 69/300 | 23.0% |
| 0.0500 | 142/300 | 47.3% |
| 0.1000 | 162/300 | 54.0% |
| 0.2500 | 206/300 | 68.7% |
| 0.5000 | 251/300 | 83.7% |
| 1.0000 | 287/300 | 95.7% |

## Symbolic / structural agreement with the original `f`

Exact string-level equality to the original generating formula is not expected here: the solver selects up to five terms from a fixed dictionary, while benchmark formulas have random coefficients, centers, widths, and mixed components. I therefore scored symbolic agreement at two levels:

1. **Category coverage:** whether selected terms include the expected primitive families from the original formula, e.g. Fourier, Gaussian bump, rational, polynomial, smooth step, localized oscillation.
2. **Strict category match:** selected primitive families equal the expected primitive families, with no extra proxy families.

Results, best per benchmark:

- Full category coverage: **87/300 (29.0%)**.
- Strict category match: **0/300 (0.0%)**.
- Fourier primitive recall where the true formula contains Fourier terms: mean `0.205`, exact/full recall `3/135`.
- Localized oscillation mode recall where applicable: mean `0.111`, exact/full recall `3/27`.

Interpretation: the run often finds terms that make the PDE solution fit, but it usually does **not** reconstruct the human-readable generating formula. The strongest evidence is the high `f_nmse_ood` median and zero strict category matches in the primary view.

## Recovery by original f family

| true f family | n | median f NMSE | mean f NMSE | median forward OOD NMSE | category coverage full | strict category match |
|---|---:|---:|---:|---:|---:|---:|
| fourier_high | 27 | 0.4686 | 0.5219 | 0.0054 | 27/27 | 0/27 |
| fourier_low | 27 | 0.6792 | 0.6380 | 0.1419 | 27/27 | 0/27 |
| localized_oscillation | 27 | 0.7627 | 0.5800 | 0.0075 | 27/27 | 0/27 |
| mixed_all | 27 | 0.5743 | 0.5377 | 0.2048 | 0/27 | 0/27 |
| mixed_bump_fourier | 27 | 0.4992 | 0.5250 | 0.0237 | 0/27 | 0/27 |
| mixed_fourier_poly | 27 | 0.4877 | 0.4879 | 0.1282 | 3/27 | 0/27 |
| multi_gaussian | 27 | 0.3556 | 0.4356 | 0.0216 | 0/27 | 0/27 |
| polynomial | 27 | 0.8387 | 0.7136 | 0.2801 | 0/27 | 0/27 |
| rational | 27 | 0.7617 | 0.6052 | 0.1442 | 0/27 | 0/27 |
| single_gaussian | 27 | 0.6352 | 0.6140 | 0.2101 | 0/27 | 0/27 |
| smooth_step | 30 | 0.8830 | 0.5969 | 0.1294 | 3/30 | 0/30 |

Family-level readout:

- Pure Fourier and localized-oscillation families often have good **forward** NMSE, but direct `f` NMSE remains moderate because the selected sparse basis rarely recovers all exact frequencies/coefficients.
- Gaussian, rational, polynomial, and smooth-step families are mostly represented by Fourier/localized proxy terms, not by their native symbolic forms.
- Mixed families are undercovered structurally because a five-term cap is too small for formulas containing several primitive classes.

## Examples

### Best direct f recoveries

| problem | family | f NMSE | forward OOD NMSE | selected categories |
|---|---|---:|---:|---|
| WBENCH_056_GP0P00 | fourier_low | 2.024e-04 | 1.695e-05 | fourier;localized_oscillation;polynomial |
| WBENCH_056_GP2P00 | fourier_low | 7.805e-04 | 6.774e-05 | fourier;localized_oscillation |
| WBENCH_056_GM2P00 | fourier_low | 0.0046 | 9.631e-06 | fourier;localized_oscillation;polynomial |
| WBENCH_062_GP0P00 | smooth_step | 0.0335 | 8.250e-04 | fourier;localized_oscillation;rational |
| WBENCH_062_GP2P00 | smooth_step | 0.0352 | 5.050e-04 | fourier;localized_oscillation;rational |
| WBENCH_048_GP2P00 | single_gaussian | 0.0437 | 8.764e-04 | fourier;localized_oscillation |
| WBENCH_016_GM2P00 | localized_oscillation | 0.0455 | 0.0023 | fourier;localized_oscillation |
| WBENCH_016_GP0P00 | localized_oscillation | 0.0455 | 0.0085 | fourier;localized_oscillation |

### Worst direct f recoveries

| problem | family | f NMSE | forward OOD NMSE | selected categories |
|---|---|---:|---:|---|
| WBENCH_015_GM2P00 | rational | 0.9975 | 0.2390 | fourier;localized_oscillation |
| WBENCH_073_GP2P00 | polynomial | 0.9982 | 0.1428 | fourier;localized_oscillation |
| WBENCH_018_GP2P00 | smooth_step | 1.0014 | 0.1310 | fourier;localized_oscillation |
| WBENCH_099_GP2P00 | smooth_step | 1.0169 | 0.2168 | fourier;localized_oscillation |
| WBENCH_042_GP2P00 | fourier_high | 1.0173 | 0.0027 | fourier;localized_oscillation |
| WBENCH_042_GM2P00 | fourier_high | 1.0185 | 0.0020 | fourier;localized_oscillation |
| WBENCH_003_GP2P00 | smooth_step | 1.0278 | 0.2778 | fourier;localized_oscillation |
| WBENCH_086_GM2P00 | polynomial | 1.0607 | 0.2959 | fourier;localized_oscillation |

### Worst forward OOD recoveries

| problem | family | f NMSE | forward OOD NMSE | selected categories |
|---|---|---:|---:|---|
| WBENCH_002_GP0P00 | fourier_low | 0.7248 | 1.1349 | fourier;localized_oscillation;smooth_step |
| WBENCH_003_GP0P00 | smooth_step | 0.9326 | 1.1838 | fourier;localized_oscillation |
| WBENCH_077_GP0P00 | single_gaussian | 0.8990 | 1.1942 | fourier;localized_oscillation |
| WBENCH_006_GM2P00 | multi_gaussian | 0.9106 | 1.2357 | fourier;localized_oscillation |
| WBENCH_001_GP0P00 | single_gaussian | 0.8803 | 1.3714 | fourier;localized_oscillation |
| WBENCH_077_GP2P00 | single_gaussian | 0.8970 | 1.5038 | fourier;localized_oscillation |
| WBENCH_005_GM2P00 | mixed_bump_fourier | 0.8258 | 1.6663 | fourier |
| WBENCH_037_GM2P00 | single_gaussian | 0.6597 | 2.5739 | fourier;localized_oscillation |

## All-attempt context

The primary analysis above uses the best of two available attempts per problem. Across all 600 attempts:

| metric | n | median | mean | p25 | p75 | p90 | min | max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f NMSE | 600 | 0.7729 | 0.6851 | 0.4879 | 0.9294 | 0.9882 | 2.024e-04 | 1.5096 |
| forward OOD NMSE | 600 | 0.1560 | 0.3367 | 0.0229 | 0.4743 | 0.9097 | 3.408e-06 | 4.9212 |

## Bottom line

The benchmark run succeeds at recovering `g` and often produces forward solutions with acceptable OOD NMSE, but it does **not** reliably recover the original forcing formula `f(x)`. Direct forcing recovery is rough: median best-case `f_nmse_ood` is `0.5719`, and only **17/300** problems are below `0.1`. If the scientific target is equation discovery rather than forward prediction, the current sparse dictionary/selection pipeline needs stronger native basis coverage, coefficient/term-count flexibility, and a report criterion that optimizes true `f` recovery rather than only weak residual or forward solution fit.

## Files

- Best-per-problem audit CSV: `/home/sum/Document/PDESR/experiments/04_weak_form_300_two_models/recovery_analysis.csv`
- Original run summary CSV: `/home/sum/Document/PDESR/experiments/04_weak_form_300_two_models/summary.csv`
- Per-attempt JSON results: `/home/sum/Document/PDESR/experiments/04_weak_form_300_two_models/results`
