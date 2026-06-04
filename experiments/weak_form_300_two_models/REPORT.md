# Weak-form 300 WBENCH two-model report

Generated rows: 600
Models: google/gemini-2.5-flash-lite, openai/gpt-4o-mini

## Aggregate OOD metrics

| model | n | median forward OOD NMSE | mean forward OOD NMSE | median f OOD NMSE | median |g-g*| |
|---|---:|---:|---:|---:|---:|
| gemini_flash_lite | 300 | 2.734319e-01 | 4.295371e-01 | 8.319030e-01 | 1.183802e-15 |
| gpt | 300 | 8.856225e-02 | 2.437950e-01 | 6.378508e-01 | 1.183802e-15 |

## Selection source counts

| model | source | rows |
|---|---|---:|
| gemini_flash_lite | fallback_top5_after_empty_model_selection | 3 |
| gemini_flash_lite | fallback_top5_llm_error | 8 |
| gemini_flash_lite | model | 289 |
| gpt | model | 300 |

## Method
Each model receives only ID-data weak-form term evidence (top ranked dictionary terms), selects <=5 term IDs, then those terms are refit by weak-form least squares on ID data. Final f,g are evaluated on OOD raw grids with `eval_report.compute_ood_nmse`.

Rows with `selection_source` other than `model` used the deterministic top-ranked weak-form fallback because the provider returned unparsable/empty JSON for that batch; these rows remain in the summary with their source marked explicitly.

## Files
- CSV: `/home/sum/Document/PDESR/experiments/weak_form_300_two_models/summary.csv`
- JSON: `/home/sum/Document/PDESR/experiments/weak_form_300_two_models/summary.json`
- Per-problem results: `/home/sum/Document/PDESR/experiments/weak_form_300_two_models/results`
