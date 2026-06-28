# Representative Experiment Settings Report

- Scope source: `.omx/specs/deep-interview-experiment-settings-doc-ladder.md`
- Generated from existing reports only: **no new LLM rerun** was performed for this document.
- Figure generator: `experiments/06_large_pde/plot_representative_cases.py`
- Machine-readable summary: `representative_experiment_settings_summary.json`

## 1. What this document records

This document summarizes representative cases from the current `06_large_pde` experiment history. The requested "pictures" are data pictures: fixed 2x3 diagnostic heatmaps per representative case.

The selected six cases intentionally include both pass and fail outcomes:

| # | Role | Dataset / problem | Target found | Outcome | Reason selected |
|---:|---|---|---|---|---|
| 1 | `01_fx_highres_fail` | `data/01_high_resolution_id01/ID_01` | `fx` | `False` | f(x) high-resolution failure |
| 2 | `02_fx_validation_pass` | `data/02_validation_06_24/ID_01` | `fx` | `True` | f(x) validation success |
| 3 | `03_fxt_easy_pass` | `data/03_validation_06_24_regenerated/ID_01` | `fxt` | `True` | easy f(x,t) success |
| 4 | `04_gt_pass` | `data/04_validation_06_24_g/ID_02` | `gt` | `True` | g(t) success |
| 5 | `05_strict_fxt_pass` | `data/05_fxt_benchmark_ladder/ID_01` | `fxt` | `True` | strict f(x,t) success |
| 6 | `06_strict_fxt_fail` | `data/05_fxt_benchmark_ladder/ID_04` | `fxt` | `False` | strict f(x,t) failure |

## 2. Fixed 2x3 data figure contract

For source-discovery cases, each 2x3 figure uses these panels:

1. `u(t,x)`
2. `u_t(t,x)`
3. `u_x(t,x)`
4. `u_xx(t,x)`
5. `F/f target` from metadata, used only for reporting/evaluation visualization
6. `PDE residual using metadata target`

For the `g(t)` boundary-forcing case, there is no interior `f`; the fifth panel is `g(t) target (broadcast)` and the sixth panel is `left boundary residual (broadcast)`.

Figure residual panels are data/metadata-target diagnostics. The result table below reports evaluator residuals for the fitted LLM candidate, so the numbers are not expected to be identical in the `g(t)` case.

## 3. Generated 2x3 data figures

### f(x) high-res fail — `data/01_high_resolution_id01/ID_01`

![01_fx_highres_fail](figures/representative_settings/01_fx_highres_fail.png)

### f(x) validation pass — `data/02_validation_06_24/ID_01`

![02_fx_validation_pass](figures/representative_settings/02_fx_validation_pass.png)

### easy f(x,t) pass — `data/03_validation_06_24_regenerated/ID_01`

![03_fxt_easy_pass](figures/representative_settings/03_fxt_easy_pass.png)

### g(t) boundary pass — `data/04_validation_06_24_g/ID_02`

![04_gt_pass](figures/representative_settings/04_gt_pass.png)

### strict f(x,t) pass — `data/05_fxt_benchmark_ladder/ID_01`

![05_strict_fxt_pass](figures/representative_settings/05_strict_fxt_pass.png)

### strict f(x,t) fail — `data/05_fxt_benchmark_ladder/ID_04`

![06_strict_fxt_fail](figures/representative_settings/06_strict_fxt_fail.png)

## 4. Resolution, sample interval, and data files

| Case | Grid shape `(t,x)` | t-range | x-range | saved sample interval | solver dt metadata | metadata | result summary |
|---|---:|---|---|---:|---:|---|---|
| `01_fx_highres_fail` | `1001x1001` | `0.000e+00..1` | `0.000e+00..1` | `0.001` | `1.000e-05` | `data/01_high_resolution_id01/json/ID_01.json` | `outputs/reports/01_high_resolution_id01_ID_01_evolve_summary.json` |
| `02_fx_validation_pass` | `101x101` | `0.000e+00..1` | `0.000e+00..1` | `0.01` | `1.000e-05` | `data/02_validation_06_24/json/ID_01.json` | `outputs/reports/02_validation_06_24_ID_01_evolve_summary.json` |
| `03_fxt_easy_pass` | `101x101` | `0.000e+00..1` | `0.000e+00..1` | `0.01` | `1.000e-05` | `data/03_validation_06_24_regenerated/json/ID_01.json` | `outputs/reports/03_validation_06_24_regenerated_ID_01_evolve_fxt_summary.json` |
| `04_gt_pass` | `101x101` | `0.000e+00..1` | `0.000e+00..1` | `0.01` | `1.000e-04` | `data/04_validation_06_24_g/json/ID_02.json` | `outputs/reports/ID_02_evolve_gt_summary.json` |
| `05_strict_fxt_pass` | `101x101` | `0.000e+00..1` | `0.000e+00..1` | `0.01` | `1.000e-04` | `data/05_fxt_benchmark_ladder/json/ID_01.json` | `outputs/reports/ID_01_evolve_fxt_summary.json` |
| `06_strict_fxt_fail` | `101x101` | `0.000e+00..1` | `0.000e+00..1` | `0.01` | `1.000e-04` | `data/05_fxt_benchmark_ladder/json/ID_04.json` | `outputs/reports/ID_04_evolve_fxt_summary.json` |

CSV fields used for every figure: `u.csv`, `u_t.csv`, `u_x.csv`, `u_xx.csv`. The grid shape above is the saved grid shape used by the LLM evaluation/reporting path, not the internal solver step count.

## 5. LLM input information

The LLM was asked to return strict JSON with a `templates` array. The external evaluator then optimized `params[i]` and PDE coefficients by direct residual. Existing prompt files were reused as evidence; this report did not send new prompts.

| Case | Model | Prompt file | Task in prompt | Symbols | Primitives | Raw CSV names in prompt | Truth expression in prompt | Leakage check |
|---|---|---|---|---|---|---:|---:|---|
| `01_fx_highres_fail` | `google/gemini-2.5-flash-lite` | `outputs/reports/01_high_resolution_id01_ID_01_evolve_iter01_prompt.txt` | Propose expression templates for the unknown PDE source term f(x). | `np, params[i], x` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |
| `02_fx_validation_pass` | `google/gemini-2.5-flash-lite` | `outputs/reports/02_validation_06_24_ID_01_evolve_iter01_prompt.txt` | Propose expression templates for the unknown PDE source term f(x). | `np, params[i], x` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |
| `03_fxt_easy_pass` | `google/gemini-2.5-flash-lite` | `outputs/reports/03_validation_06_24_regenerated_ID_01_evolve_fxt_iter01_prompt.txt` | Propose expression templates for the unknown PDE source term f(x,t). | `np, params[i], t, x` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |
| `04_gt_pass` | `google/gemini-2.5-flash-lite` | `outputs/reports/ID_02_evolve_gt_iter01_prompt.txt` | Propose expression templates for the unknown left-boundary forcing g(t). | `np, params[i], t` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |
| `05_strict_fxt_pass` | `google/gemini-2.5-flash-lite` | `outputs/reports/ID_01_evolve_fxt_iter01_prompt.txt` | Propose expression templates for the unknown PDE source term f(x,t). | `np, params[i], t, x` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |
| `06_strict_fxt_fail` | `google/gemini-2.5-flash-lite` | `outputs/reports/ID_04_evolve_fxt_iter01_prompt.txt` | Propose expression templates for the unknown PDE source term f(x,t). | `np, params[i], t, x` | `add, sub, mul, neg, pow, sin, cos, exp` | `False` | `False` | `pass` |

Shared prompt constraints visible in the prompt files:

- output must be JSON only, no markdown;
- response shape is `{"templates": ["<expression template string>"]}`;
- `params[i]` are placeholders, and the LLM must not assign values to them;
- allowed nonlinear primitives are `np.sin`, `np.cos`, `np.exp`, `np.power`;
- no raw CSV rows are embedded in the prompt;
- for `g(t)`, the prompt says templates represent left-boundary forcing, not an interior source.

## 6. Result summary: truth, fitted function, coefficients

| Case | Truth / target used for reporting | Fitted expression | Iter | Pass | Residual max | Residual mean | NMSE raw | Coefficients |
|---|---|---|---:|---:|---:|---:|---:|---|
| `01_fx_highres_fail` | `0.047286 * sin(1 * pi * x) + 1.801855 * cos(1 * pi * x) - 1.423362 * sin(2 * pi * x) + 1.794598 * cos(2 * pi * x) - 0.752674 * sin(3 * pi * x) - 0.306694 * cos(3 * pi * x) + 1.310810 * sin(4 * pi * x) - 0.363203 * cos(4 * pi * x)` | `np.cos(5.37150986906 * x) * np.exp(-2.28179177449 * x)` | `11` | `False` | `0.0363533` | `0.00761091` | `0.158957` | `{"source": 0.0516461385400267, "u": 0.21280062670331046, "u_xx": -0.004480055021465566}` |
| `02_fx_validation_pass` | `2 * sin(x)` | `3.519398808 * np.sin(1 * x) + -4.14876883149e-16 * np.cos(-0.872524150624 * x)` | `1` | `True` | `3.183e-14` | `1.750e-14` | `9.140e-25` | `{"source": 0.011365577526774553, "u": 0.030000000000001317, "u_xx": 0.010000000000000083}` |
| `03_fxt_easy_pass` | `2 * sin(x) * exp(-t)` | `np.exp(-1 * t) * np.sin(1 * x)` | `3` | `True` | `3.469e-17` | `6.090e-18` | `4.141e-31` | `{"source": 0.040000000000000036, "u": 0.02999999999999913, "u_xx": 0.009999999999999985}` |
| `04_gt_pass` | `exp(-t)` | `1.00310551759 * np.exp(-0.934432564588 * t)` | `1` | `True` | `1.110e-16` | `2.222e-17` | `2.250e-31` | `{"alpha": 0.010000000000000005, "beta": 0.030000000000000013}` |
| `05_strict_fxt_pass` | `1.2 * sin(1.7 * x) * exp(-0.8 * t)` | `np.sin(1.7 * x) * np.exp(-0.8 * t)` | `2` | `True` | `6.573e-14` | `4.509e-16` | `4.886e-30` | `{"source": 0.96, "u": 0.029999999999998694, "u_xx": 0.00999999999999995}` |
| `06_strict_fxt_fail` | `0.8 * sin(1.3 * x) + 0.7 * cos(1.1 * t)` | `np.cos(-1.06350947401 * t) + np.sin(1.40465804121 * x)` | `7` | `False` | `0.0495909` | `0.0107886` | `2.337e-04` | `{"source": 0.5819440195531453, "u": 0.0069465201883063266, "u_xx": 0.009986489346818724}` |

For `04_gt_pass`, the decisive additional boundary metric is:
- `04_gt_pass` left boundary residual max: `0.0105931`

## 7. Case notes

### `01_fx_highres_fail`

- Selection role: f(x) high-resolution failure.
- Finds: `fx`; exact target semantics depend on the branch/runner.
- Meaning: identify an interior source `f(x)` plus PDE coefficients `c_u_xx`, `c_u`, `c_source`.
- Equation metadata: `['u_t = 0.01 * u_xx + 0.03 * u + 0.02 * f']`
- Initial/boundary metadata: initial=``, boundary=``
- Evidence files: summary=`outputs/reports/01_high_resolution_id01_ID_01_evolve_summary.json`, prompt=`outputs/reports/01_high_resolution_id01_ID_01_evolve_iter01_prompt.txt`, metadata=`data/01_high_resolution_id01/json/ID_01.json`, figure=`figures/representative_settings/01_fx_highres_fail.png`.

### `02_fx_validation_pass`

- Selection role: f(x) validation success.
- Finds: `fx`; exact target semantics depend on the branch/runner.
- Meaning: identify an interior source `f(x)` plus PDE coefficients `c_u_xx`, `c_u`, `c_source`.
- Equation metadata: `['u_t = 0.01 * u_xx + 0.03 * u + 0.02 * f']`
- Initial/boundary metadata: initial=``, boundary=``
- Evidence files: summary=`outputs/reports/02_validation_06_24_ID_01_evolve_summary.json`, prompt=`outputs/reports/02_validation_06_24_ID_01_evolve_iter01_prompt.txt`, metadata=`data/02_validation_06_24/json/ID_01.json`, figure=`figures/representative_settings/02_fx_validation_pass.png`.

### `03_fxt_easy_pass`

- Selection role: easy f(x,t) success.
- Finds: `fxt`; exact target semantics depend on the branch/runner.
- Meaning: identify a time-dependent interior source `f(x,t)` plus PDE coefficients `c_u_xx`, `c_u`, `c_source`.
- Equation metadata: `['u_t = 0.01 * u_xx + 0.03 * u + 0.02 * f']`
- Initial/boundary metadata: initial=``, boundary=``
- Evidence files: summary=`outputs/reports/03_validation_06_24_regenerated_ID_01_evolve_fxt_summary.json`, prompt=`outputs/reports/03_validation_06_24_regenerated_ID_01_evolve_fxt_iter01_prompt.txt`, metadata=`data/03_validation_06_24_regenerated/json/ID_01.json`, figure=`figures/representative_settings/03_fxt_easy_pass.png`.

### `04_gt_pass`

- Selection role: g(t) success.
- Finds: `gt`; exact target semantics depend on the branch/runner.
- Meaning: identify left Robin boundary forcing `g(t)` plus PDE coefficients `alpha`, `beta`; this is not an interior-source `f` experiment.
- Equation metadata: `['u_t = 0.01 * u_xx + 0.03 * u']`
- Initial/boundary metadata: initial=`{'type': 'linear (satisfies Robin BC at t=0)', 'python': 'u(x,0) = -1*x + 2', 'a': -1.0, 'b': 2.0}`, boundary=`{'type': 'Robin', 'left': 'u(0,t) + u_x(0,t) = g(t),  g(t) = exp(-t)', 'right': 'u(L,t) + u_x(L,t) = 0'}`
- Evidence files: summary=`outputs/reports/ID_02_evolve_gt_summary.json`, prompt=`outputs/reports/ID_02_evolve_gt_iter01_prompt.txt`, metadata=`data/04_validation_06_24_g/json/ID_02.json`, figure=`figures/representative_settings/04_gt_pass.png`.

### `05_strict_fxt_pass`

- Selection role: strict f(x,t) success.
- Finds: `fxt`; exact target semantics depend on the branch/runner.
- Meaning: identify a time-dependent interior source `f(x,t)` plus PDE coefficients `c_u_xx`, `c_u`, `c_source`.
- Equation metadata: `['u_t = alpha * u_xx + beta * u + gamma * f(x,t)']`
- Initial/boundary metadata: initial=``, boundary=``
- Evidence files: summary=`outputs/reports/ID_01_evolve_fxt_summary.json`, prompt=`outputs/reports/ID_01_evolve_fxt_iter01_prompt.txt`, metadata=`data/05_fxt_benchmark_ladder/json/ID_01.json`, figure=`figures/representative_settings/05_strict_fxt_pass.png`.

### `06_strict_fxt_fail`

- Selection role: strict f(x,t) failure.
- Finds: `fxt`; exact target semantics depend on the branch/runner.
- Meaning: identify a time-dependent interior source `f(x,t)` plus PDE coefficients `c_u_xx`, `c_u`, `c_source`.
- Equation metadata: `['u_t = alpha * u_xx + beta * u + gamma * f(x,t)']`
- Initial/boundary metadata: initial=``, boundary=``
- Evidence files: summary=`outputs/reports/ID_04_evolve_fxt_summary.json`, prompt=`outputs/reports/ID_04_evolve_fxt_iter01_prompt.txt`, metadata=`data/05_fxt_benchmark_ladder/json/ID_04.json`, figure=`figures/representative_settings/06_strict_fxt_fail.png`.

## 8. Explicit non-goals for this report

- It does not rerun the LLM experiments.
- It does not treat older invalidated pre-direct-residual outputs as valid evidence.
- It does not make a new difficulty ladder dataset.
- It does not use `|f - f_data|^2` as the acceptance evidence; the report follows the existing direct-residual summaries.

## 9. Reproduce

```bash
python3 experiments/06_large_pde/plot_representative_cases.py
```

This regenerates the PNG figures and `representative_experiment_settings_summary.json`.
