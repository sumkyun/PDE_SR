# Benchmark Six-Panel Visualization

This document records the benchmark visualization design and usage for the strict
`f(t,x)` heat/wave benchmark.

## Purpose

Generate diagnostic figures for benchmark cases. Each page shows one case with
exactly six heatmap panels:

1. `u_ground`
2. `u_zero`
3. `u_ground-u_zero`
4. `f`
5. `f_llm`
6. `u_llm`

The visualization is diagnostic/reporting-oriented. Ground-truth fields are
allowed in the figure because the goal is to compare benchmark truth, an actual
LLM-guided forcing prediction, and the resulting forced PDE solution.

## Implementation

Scripts:

```text
experiments/12_fxt_heat_wave_visualization/run_actual_llm_predictions.py
experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py
```

Tests:

```text
tests/test_fxt_heat_wave_visualization.py
```

Default actual-LLM output directories:

```text
experiments/12_fxt_heat_wave_visualization/actual_llm_openrouter/
experiments/12_fxt_heat_wave_visualization/outputs_actual_llm/
```

Generated representative actual-LLM output files:

```text
experiments/12_fxt_heat_wave_visualization/outputs_actual_llm/six_panel_benchmark.pdf
experiments/12_fxt_heat_wave_visualization/outputs_actual_llm/six_panel_benchmark_metadata.json
```

## Figure gallery

The rendered representative-8 images are checked into `docs/assets` so this
Markdown file shows the benchmark figures directly. These images use the actual
OpenRouter LLM-guided arm `actual_llm_openrouter`, not the old baseline stand-in.
Each image is one benchmark case with the six required panels in order:

```text
u_ground, u_zero, u_ground-u_zero, f, f_llm, u_llm
```

### Heat / polynomial — `HFXTW_0001`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_t = 0.0232393*u_xx - 0.0132957*u + 0.86442*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = 3.11542*x*(1-x)*(1+0.290313*t-0.18092*t^2)*(1+0.020845*(x-0.5)) - 1.41757*sin(4*pi*x)*(0.958279+sin(1*pi*t+4.77594)+0.209245*cos(2*pi*t))
f_llm(t,x)      = 0.846611*sin(pi*x) - 1.22226*cos(pi*x) + 1.03332*sin(2*pi*x) - 0.00643899*cos(2*pi*x) - 0.0616498*exp(-((x-0.50)^2)/(2*0.13^2)) + 0.0365639*exp(-((t-0.40)^2)/(2*0.22^2)) + 0.049486*exp(-((t-0.80)^2)/(2*0.22^2))
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.640`.

![HFXTW_0001 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0001_six_panel.png)

### Heat / fourier — `HFXTW_0002`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_t = 0.0237557*u_xx - 0.0495345*u + 1.17996*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = 0.781716*sin(4*pi*x)*(0.886975+sin(1*pi*t+5.72642)+0.0755238*cos(2*pi*t)) - 0.944752*sin(1*pi*x)*(0.571129+sin(3*pi*t+2.03955)+0.183495*cos(4*pi*t)) - 1.05165*sin(1*pi*x)*sin(2*pi*t+2.56912)*(1-0.0610524*cos(3*pi*x))
f_llm(t,x)      = -0.253363*sin(pi*x) + 1.39979*cos(pi*x) - 1.17653*sin(2*pi*x) + 0.000210101*cos(2*pi*x) + 9.31182e-05*exp(-((x-0.50)^2)/(2*0.13^2))
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.894`.

![HFXTW_0002 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0002_six_panel.png)

### Heat / localized — `HFXTW_0003`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_t = 0.0172326*u_xx - 0.0369549*u + 0.947626*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = -7.04871*x*(1-x)*exp(-((t-0.558432)^2/0.0585332+(x-0.717089)^2/0.046613)) + 4.75829*x*(1-x)*exp(-((t-0.517515)^2/0.0748443+(x-0.547599)^2/0.0790893)) + 1.38197*sin(2*pi*x)*(1.06014+sin(1*pi*t+5.68794)+0.114624*cos(2*pi*t))
f_llm(t,x)      = 0.317348*sin(pi*x) + 1.93654*cos(pi*x) - 0.00285914*sin(pi*t) - 0.161349
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.595`.

![HFXTW_0003 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0003_six_panel.png)

### Heat / mixed — `HFXTW_0004`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_t = 0.0229365*u_xx - 0.0488795*u + 1.15186*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = -3.07538*x*(1-x)*(1-0.481117*t+0.224125*t^2)*(1-0.11048*(x-0.5)) - 0.508006*sin(2*pi*x)*(0.862412+sin(2*pi*t+1.69146)-0.290725*cos(3*pi*t)) + 1.34138*sin(3*pi*x)*sin(2*pi*t+1.82156)*(1+0.342039*cos(2*pi*x))
f_llm(t,x)      = 0.163188*exp(-((x-0.50)^2)/(2*0.13^2)) - 4.24536*t + 5.06269*t^2 + 0.0408376*cos(pi*t)
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.714`.

![HFXTW_0004 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0004_six_panel.png)

### Wave / polynomial — `WFXTW_0001`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_tt = 0.0352372*u_xx - 0.0407256*u + 0.813429*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = -1.23621*x*(1-x)*(1-0.60812*t+0.203327*t^2)*(1+0.0942104*(x-0.5)) - 0.88648*sin(1*pi*x)*sin(1*pi*t+4.0618)*(1-0.192664*cos(2*pi*x))
f_llm(t,x)      = 0.405157*sin(pi*x) + 0.00435501*cos(pi*x) - 0.0780433*sin(pi*t) + 0.221855*cos(pi*t)
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.385`.

![WFXTW_0001 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0001_six_panel.png)

### Wave / fourier — `WFXTW_0002`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_tt = 0.038751*u_xx - 0.0332088*u + 1.1777*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = -0.771919*sin(1*pi*x)*(0.998556+sin(1*pi*t+2.85079)-0.112082*cos(2*pi*t)) + 0.6398*sin(4*pi*x)*(0.747778+sin(1*pi*t+5.93383)-0.320424*cos(2*pi*t)) - 1.36628*sin(3*pi*x)*sin(2*pi*t+1.81689)*(1+0.155738*cos(1*pi*x))
f_llm(t,x)      = -1.19941*sin(pi*x)*cos(pi*t) + 0.520348*exp(-((x-0.25)^2)/(2*0.13^2))*exp(-((t-0.40)^2)/(2*0.22^2)) - 2.48153*exp(-((x-0.50)^2)/(2*0.13^2))*exp(-((t-0.80)^2)/(2*0.22^2)) + 0.23912
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.887`.

![WFXTW_0002 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0002_six_panel.png)

### Wave / localized — `WFXTW_0003`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_tt = 0.0375023*u_xx - 0.0288979*u + 1.08153*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = -3.85185*x*(1-x)*exp(-((t-0.652847)^2/0.128582+(x-0.417263)^2/0.0723261)) - 4.06419*x*(1-x)*exp(-((t-0.483443)^2/0.0444586+(x-0.184256)^2/0.0185334)) - 0.814854*sin(1*pi*x)*(1.03807+sin(3*pi*t+0.321097)+0.173139*cos(4*pi*t)) + 2.9548*x*(1-x)*(1+0.558104*t+0.192454*t^2)*(1-0.199037*(x-0.5))
f_llm(t,x)      = 0.408035*sin(pi*x) + 0.060864*cos(pi*x) + 0.106805*sin(2*pi*x) - 0.375785*cos(2*pi*x) - 1.25855*exp(-((x-0.25)^2)/(2*0.13^2)) - 1.57912*exp(-((x-0.50)^2)/(2*0.13^2)) - 0.56639*exp(-((x-0.75)^2)/(2*0.13^2)) + 0.851573*exp(-((t-0.40)^2)/(2*0.22^2)) + 0.120173*exp(-((t-0.80)^2)/(2*0.22^2))
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.454`.

![WFXTW_0003 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0003_six_panel.png)

### Wave / mixed — `WFXTW_0004`

그림에 들어간 식은 아래와 같다. `U[g]`는 같은 PDE/IC/BC/grid에서
source를 `g(t,x)`로 넣어 forward-solve한 해다.

```text
PDE: u_tt = 0.0388217*u_xx - 0.0519379*u + 1.19997*source(t,x)
u_ground        = U[f]
u_zero          = U[0]
u_ground-u_zero = U[f] - U[0]
f(t,x)          = 1.28185*x*(1-x)*(1+0.226361*t+0.140852*t^2)*(1+0.213988*(x-0.5)) - 0.71137*sin(4*pi*x)*(0.949244+sin(2*pi*t+2.07168)-0.277718*cos(3*pi*t)) - 4.75045*x*(1-x)*exp(-((t-1.06863)^2/0.0898672+(x-0.632223)^2/0.0613095)) + 1.03821*sin(1*pi*x)*sin(1*pi*t+4.56991)*(1+0.191474*cos(3*pi*x))
f_llm(t,x)      = 0.249609 - 0.172402*sin(pi*x) - 0.611828*cos(pi*t)
u_llm           = U[f_llm]
```

LLM arm: `actual_llm_openrouter`; fit rel L2 to residual estimate: `0.809`.

![WFXTW_0004 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0004_six_panel.png)

## Actual LLM command

First run the actual OpenRouter LLM-guided prediction step. The LLM is given
observed residual samples and an allowed basis list; it does **not** receive the
true `f` array or hidden source-family labels. It selects basis terms, then the
coefficients are fitted locally against the observed residual estimate.

```bash
python experiments/12_fxt_heat_wave_visualization/run_actual_llm_predictions.py \
  --suite-root experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
  --results-root experiments/11_fxt_heat_wave_100_experiments/results_v1 \
  --output-dir experiments/12_fxt_heat_wave_visualization/actual_llm_openrouter \
  --arm actual_llm_openrouter \
  --model google/gemini-2.5-flash-lite
```

Then render the six-panel figures from the actual LLM arm:

```bash
python experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
  --suite-root experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
  --results-root experiments/11_fxt_heat_wave_100_experiments/results_v1 \
  --output-dir experiments/12_fxt_heat_wave_visualization/outputs_actual_llm \
  --arm actual_llm_openrouter \
  --representative-8 \
  --save-png
```

## Representative 8 cases

The first deliverable is the representative-8 set: heat/wave × four source
families.

| PDE | Family | Case ID |
| --- | --- | --- |
| heat | polynomial | `HFXTW_0001` |
| heat | fourier | `HFXTW_0002` |
| heat | localized | `HFXTW_0003` |
| heat | mixed | `HFXTW_0004` |
| wave | polynomial | `WFXTW_0001` |
| wave | fourier | `WFXTW_0002` |
| wave | localized | `WFXTW_0003` |
| wave | mixed | `WFXTW_0004` |

The script selects these manifest-driven cases and validates the expected IDs.

## Data inputs

Suite root:

```text
experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1
```

Result root:

```text
experiments/11_fxt_heat_wave_100_experiments/results_v1
```

Per-case suite NPZ path:

```text
experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1/npz/{CASE_ID}.npz
```

Required suite fields:

- `t`
- `x`
- `u_forced` → plotted as `u_ground`
- `u_zero`
- `f`
- `metadata_json`

Per-case prediction NPZ path:

```text
experiments/11_fxt_heat_wave_100_experiments/results_v1/per_case_predictions/{CASE_ID}.npz
```

Actual LLM prediction field:

```text
actual_llm_openrouter__f_hat
```

The previous baseline field remains available for comparison:

```text
generic_library_ridge__f_hat
```

## `f_llm` and `u_llm`

For the figures in this document, `f_llm` is the actual OpenRouter LLM-guided
prediction:

```text
f_llm = actual_llm_openrouter__f_hat
```

The LLM run artifacts are stored under:

```text
experiments/12_fxt_heat_wave_visualization/actual_llm_openrouter/
```

The LLM selected basis terms from observed residual samples, and local
least-squares fitted the coefficients. Summary:

| Case ID | Model | Selected terms | Fit rel L2 to residual estimate |
| --- | --- | --- | --- |
| `HFXTW_0001` | `google/gemini-2.5-flash-lite` | `sin_pi_x, cos_pi_x, sin_2pi_x, cos_2pi_x, gauss_x_050, gauss_t_040, gauss_t_080` | 0.640 |
| `HFXTW_0002` | `google/gemini-2.5-flash-lite` | `sin_pi_x, cos_pi_x, sin_2pi_x, cos_2pi_x, gauss_x_050` | 0.894 |
| `HFXTW_0003` | `google/gemini-2.5-flash-lite` | `sin_pi_x, cos_pi_x, sin_pi_t, const` | 0.595 |
| `HFXTW_0004` | `google/gemini-2.5-flash-lite` | `gauss_x_050, t, t2, cos_pi_t` | 0.714 |
| `WFXTW_0001` | `google/gemini-2.5-flash-lite` | `sin_pi_x, cos_pi_x, sin_pi_t, cos_pi_t` | 0.385 |
| `WFXTW_0002` | `google/gemini-2.5-flash-lite` | `sin_pi_x_cos_pi_t, gauss_x_025_t_040, gauss_x_050_t_080, const` | 0.887 |
| `WFXTW_0003` | `google/gemini-2.5-flash-lite` | `sin_pi_x, cos_pi_x, sin_2pi_x, cos_2pi_x, gauss_x_025, gauss_x_050, gauss_x_075, gauss_t_040, gauss_t_080` | 0.454 |
| `WFXTW_0004` | `google/gemini-2.5-flash-lite` | `const, sin_pi_x, cos_pi_t` | 0.809 |

`u_llm` is computed by forward-solving the same case PDE with `f_llm` as the
forcing input:

```text
q_hat = gamma * f_llm
```

The script includes heat and wave discrete-forcing solvers and true-`f` parity
checks. The expected parity tolerances are:

- heat relative L2 error: `<= 1e-9`
- wave relative L2 error: `<= 5e-2`

The looser wave tolerance is intentional because stored discrete `f(t,x)` is
linearly interpolated during wave substeps.

## Color-scale contract

All six panels on a page use one global numeric color scale. This means the same
color must represent the same numeric value across:

```text
u_ground, u_zero, u_ground-u_zero, f, f_llm, u_llm
```

The implementation enforces this with:

- one page-level `Normalize(vmin, vmax)` computed from all six arrays;
- one shared colormap;
- one shared colorbar per page.

This intentionally sacrifices some per-panel contrast to preserve diagnostic
comparability.

## Output safety

The visualization script treats benchmark and result artifacts as read-only
inputs. Generated files are confined to `--output-dir`.

Safety checks include:

- rejecting unsafe `--pdf-name` values such as absolute paths or `../` traversal;
- rejecting unsafe case IDs with path separators or traversal patterns;
- resolving PDF, metadata, and optional PNG paths under `--output-dir` before
  writing;
- rejecting output directories inside the suite/result roots;
- tests that confirm input artifact mtimes remain unchanged.

## Verification

Run the focused test suite:

```bash
.venv/bin/python -m pytest -q tests/test_fxt_heat_wave_visualization.py
```

The final verified state passed:

```text
19 passed
```

Additional checks used during implementation:

```bash
.venv/bin/python -m py_compile \
  experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
  tests/test_fxt_heat_wave_visualization.py

.venv/bin/ruff check \
  experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
  tests/test_fxt_heat_wave_visualization.py
```

## Related planning artifacts

The original planning/interview artifacts are under `.omx`:

```text
.omx/specs/ralplan-benchmark-six-panel-visualization-20260715.md
.omx/specs/deep-interview-benchmark-six-panel-visualization.md
.omx/interviews/benchmark-six-panel-visualization-20260715T080900Z.md
.omx/context/benchmark-six-panel-visualization-20260715T000000Z.md
```
