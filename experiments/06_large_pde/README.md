# 06_large_pde

Large 1D heat-equation forcing discovery experiment.

## Goal

Recover the spatial forcing term `f(x)` from a high-resolution PDE trace without leaking the metadata ground-truth expression into the discovery prompt.

## Active dataset

Use only this dataset for the active experiment:

- `datas/data_1/2D/ID_01/u.csv`
- `datas/data_1/2D/ID_01/u_t.csv`
- `datas/data_1/2D/ID_01/u_x.csv`
- `datas/data_1/2D/ID_01/u_xx.csv`
- `datas/data_1/json/ID_01.json`

`datas/code_example/` is reference-only. It shows a compatible py-pde generation pattern but contains different forcing coefficients, so it is not active ground truth for this experiment.

## PDE

Metadata states:

```text
u_t = 0.01*u_xx + 0.03*u + 0.02*f(x)
```

The forcing formula and coefficients in JSON are evaluation truth only. Do not include them in prompts or candidate-generation inputs.

## Current plan

See `plan.md` for the local execution plan, `hypotheses.md` for experiment hypotheses, and `.omx/plans/large-pde-experiment-plan.md` for the session planning artifact.

## Output policy

Generated reports, prompts, intermediate CSVs, model responses, and plots should go under `outputs/` and remain ignored by git unless explicitly promoted into documentation.
