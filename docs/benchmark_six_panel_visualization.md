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
allowed in the figure because the goal is to compare benchmark truth, baseline
forcing prediction, and the resulting forced PDE solution.

## Implementation

Script:

```text
experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py
```

Tests:

```text
tests/test_fxt_heat_wave_visualization.py
```

Default output directory:

```text
experiments/12_fxt_heat_wave_visualization/outputs/
```

Generated representative output files:

```text
experiments/12_fxt_heat_wave_visualization/outputs/six_panel_benchmark.pdf
experiments/12_fxt_heat_wave_visualization/outputs/six_panel_benchmark_metadata.json
```

## Figure gallery

The rendered representative-8 images are checked into `docs/assets` so this
Markdown file shows the benchmark figures directly. Each image is one benchmark
case with the six required panels in order:

```text
u_ground, u_zero, u_ground-u_zero, f, f_llm, u_llm
```

### Heat / polynomial — `HFXTW_0001`

![HFXTW_0001 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0001_six_panel.png)

### Heat / fourier — `HFXTW_0002`

![HFXTW_0002 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0002_six_panel.png)

### Heat / localized — `HFXTW_0003`

![HFXTW_0003 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0003_six_panel.png)

### Heat / mixed — `HFXTW_0004`

![HFXTW_0004 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/HFXTW_0004_six_panel.png)

### Wave / polynomial — `WFXTW_0001`

![WFXTW_0001 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0001_six_panel.png)

### Wave / fourier — `WFXTW_0002`

![WFXTW_0002 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0002_six_panel.png)

### Wave / localized — `WFXTW_0003`

![WFXTW_0003 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0003_six_panel.png)

### Wave / mixed — `WFXTW_0004`

![WFXTW_0004 six-panel benchmark visualization](assets/benchmark_six_panel_visualization/WFXTW_0004_six_panel.png)

## Default command

```bash
python experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
  --suite-root experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
  --results-root experiments/11_fxt_heat_wave_100_experiments/results_v1 \
  --output-dir experiments/12_fxt_heat_wave_visualization/outputs \
  --arm generic_library_ridge \
  --representative-8
```

Optional PNG pages can be emitted with:

```bash
python experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
  --suite-root experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
  --results-root experiments/11_fxt_heat_wave_100_experiments/results_v1 \
  --output-dir experiments/12_fxt_heat_wave_visualization/outputs \
  --arm generic_library_ridge \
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

Default prediction field:

```text
generic_library_ridge__f_hat
```

## `f_llm` and `u_llm`

`f_llm` is not a paid/API LLM output. It is an approved baseline stand-in:

```text
f_llm = generic_library_ridge__f_hat
```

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
