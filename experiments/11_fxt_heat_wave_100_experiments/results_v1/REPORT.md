# Strict f(t,x) heat+wave 100-case local experiment report

Generated: `2026-07-01T10:18:19.232184Z`

## Scope

- Source suite: `experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1`
- Results root: `experiments/11_fxt_heat_wave_100_experiments/results_v1`
- Cases run: `100` / `100`
- Equations: `{'heat': 50, 'wave': 50}`
- Families: `{'fourier': 26, 'localized': 24, 'mixed': 24, 'polynomial': 26}`
- Metric rows: `2800` = 100 cases × 7 arms × 4 splits
- Leakage audit: `passed`; non-oracle truth loaded before prediction = `False`
- External/API calls: `false`; dry-run manifest `experiments/11_fxt_heat_wave_100_experiments/results_v1/external_dry_run_manifest.json`

## Arm labels and full-split source recovery metrics

| arm | label | case rows | q NMSE mean | f NMSE mean | q corr mean |
| --- | --- | --- | --- | --- | --- |
| counterfactual_difference_upper_bound | evaluator diagnostic upper-bound | 100 | 0.002755 | 0.002755 | 0.9984 |
| generic_library_ridge | deployable non-oracle | 100 | 6.163 | 6.163 | 0.5513 |
| oracle_derivatives_upper_bound | oracle upper-bound | 100 | 6.452e-33 | 8.73e-33 | 1 |
| oracle_library_upper_bound | oracle upper-bound | 100 | 3.665e-05 | 3.665e-05 | 1 |
| raw_finite_difference | deployable non-oracle | 100 | 0.002763 | 0.002763 | 0.9984 |
| smoothed_finite_difference | deployable non-oracle | 100 | 1.711 | 1.711 | 0.7014 |
| zero_source_baseline | deployable non-oracle | 100 | 1 | 1 | n/a |

Primary metric is `q_nmse`; lower is better. Oracle/evaluator rows are upper-bound diagnostics, not deployable non-oracle results.

## Split breakdown: q_nmse/q_corr

| arm | split | q NMSE mean | q corr mean |
| --- | --- | --- | --- |
| counterfactual_difference_upper_bound | full | 0.002755 | 0.9984 |
| counterfactual_difference_upper_bound | train | 0.002231 | 0.9987 |
| counterfactual_difference_upper_bound | test_id | 0.004977 | 0.9967 |
| counterfactual_difference_upper_bound | ood | 0.004965 | 0.9971 |
| generic_library_ridge | full | 6.163 | 0.5513 |
| generic_library_ridge | train | 0.00232 | 0.9986 |
| generic_library_ridge | test_id | 0.8618 | 0.8374 |
| generic_library_ridge | ood | 18.86 | 0.4415 |
| oracle_derivatives_upper_bound | full | 6.452e-33 | 1 |
| oracle_derivatives_upper_bound | train | 6.384e-33 | 1 |
| oracle_derivatives_upper_bound | test_id | 8.152e-33 | 1 |
| oracle_derivatives_upper_bound | ood | 7.807e-33 | 1 |
| oracle_library_upper_bound | full | 3.665e-05 | 1 |
| oracle_library_upper_bound | train | 5.849e-14 | 1 |
| oracle_library_upper_bound | test_id | 7.21e-08 | 1 |
| oracle_library_upper_bound | ood | 8.126e-05 | 1 |
| raw_finite_difference | full | 0.002763 | 0.9984 |
| raw_finite_difference | train | 0.002242 | 0.9987 |
| raw_finite_difference | test_id | 0.004999 | 0.9966 |
| raw_finite_difference | ood | 0.004989 | 0.9971 |
| smoothed_finite_difference | full | 1.711 | 0.7014 |
| smoothed_finite_difference | train | 0.03523 | 0.9779 |
| smoothed_finite_difference | test_id | 0.2152 | 0.9162 |
| smoothed_finite_difference | ood | 5.416 | 0.5904 |
| zero_source_baseline | full | 1 | n/a |
| zero_source_baseline | train | 1 | n/a |
| zero_source_baseline | test_id | 1 | n/a |
| zero_source_baseline | ood | 1 | n/a |

## Heat vs wave full-split q_nmse

| arm | heat q NMSE | wave q NMSE |
| --- | --- | --- |
| counterfactual_difference_upper_bound | 0.00342 | 0.002091 |
| generic_library_ridge | 2.433 | 9.893 |
| oracle_derivatives_upper_bound | 6.004e-33 | 6.9e-33 |
| oracle_library_upper_bound | 7.307e-05 | 2.175e-07 |
| raw_finite_difference | 0.003417 | 0.00211 |
| smoothed_finite_difference | 0.09233 | 3.329 |
| zero_source_baseline | 1 | 1 |

## Family full-split q_nmse

| arm | family | q NMSE mean |
| --- | --- | --- |
| counterfactual_difference_upper_bound | polynomial | 0.002479 |
| counterfactual_difference_upper_bound | fourier | 0.003711 |
| counterfactual_difference_upper_bound | localized | 0.001663 |
| counterfactual_difference_upper_bound | mixed | 0.003112 |
| generic_library_ridge | polynomial | 5.433 |
| generic_library_ridge | fourier | 5.154 |
| generic_library_ridge | localized | 9.288 |
| generic_library_ridge | mixed | 4.922 |
| oracle_derivatives_upper_bound | polynomial | 6.256e-33 |
| oracle_derivatives_upper_bound | fourier | 6.573e-33 |
| oracle_derivatives_upper_bound | localized | 6.404e-33 |
| oracle_derivatives_upper_bound | mixed | 6.579e-33 |
| oracle_library_upper_bound | polynomial | 1.223e-18 |
| oracle_library_upper_bound | fourier | 2.234e-19 |
| oracle_library_upper_bound | localized | 2.245e-09 |
| oracle_library_upper_bound | mixed | 0.0001527 |
| raw_finite_difference | polynomial | 0.00249 |
| raw_finite_difference | fourier | 0.003717 |
| raw_finite_difference | localized | 0.001678 |
| raw_finite_difference | mixed | 0.003112 |
| smoothed_finite_difference | polynomial | 2.138 |
| smoothed_finite_difference | fourier | 0.8425 |
| smoothed_finite_difference | localized | 2.423 |
| smoothed_finite_difference | mixed | 1.476 |
| zero_source_baseline | polynomial | 1 |
| zero_source_baseline | fourier | 1 |
| zero_source_baseline | localized | 1 |
| zero_source_baseline | mixed | 1 |

## Library support/coefficient reporting

| library arm | label | mean selected support | top selected terms |
| --- | --- | --- | --- |
| generic_library_ridge | deployable non-oracle | 11.81 | x(1-x) (73), sin(1pi*x) (66), x(1-x)*(x-0.5) (59), x(1-x)*t (52), generic_bump(t0=0.3,x0=0.25) (41), generic_bump(t0=0.8,x0=0.75) (40) |
| oracle_library_upper_bound | oracle upper-bound | 3.14 | true_term_2:fourier (62), true_term_1:poly (50), true_term_3:cross (32), true_term_1:fourier (26), true_term_2:bump (24), true_term_1:bump (24) |

For numeric derivative arms, no symbolic expression match is claimed. For library arms, selected support and fitted coefficients are available per case in `metrics/per_case_arm_metrics.csv` and `.json`.

## Output files

- Manifest: `experiments/11_fxt_heat_wave_100_experiments/results_v1/manifest.json`
- Per-case/per-arm CSV: `experiments/11_fxt_heat_wave_100_experiments/results_v1/metrics/per_case_arm_metrics.csv`
- Per-case/per-arm JSON: `experiments/11_fxt_heat_wave_100_experiments/results_v1/metrics/per_case_arm_metrics.json`
- Per-case prediction NPZ directory: `experiments/11_fxt_heat_wave_100_experiments/results_v1/per_case_predictions`
- Leakage audit: `experiments/11_fxt_heat_wave_100_experiments/results_v1/leakage_audit.json`
- External dry-run manifest: `experiments/11_fxt_heat_wave_100_experiments/results_v1/external_dry_run_manifest.json`

## Non-oracle boundary

Deployable non-oracle arms used only `u_forced`, `t`, `x`, split masks, and declared PDE/run parameters before predictions were frozen. Evaluator-only arrays (`u_zero`, `f`, `q`, oracle derivatives) and true source formula/coefficient metadata were loaded only after that boundary for scoring or explicitly labeled upper-bound arms.
