# 06_large_pde

Large 1D heat-equation forcing discovery experiment.

## Goal

Recover the spatial forcing term `f(x)` from a high-resolution PDE trace without leaking the metadata ground-truth expression into the discovery prompt.

## Active dataset

The experiment package now carries its data under `data/` with numbered dataset folders:

- `data/01_high_resolution_id01/` — active high-resolution ID_01 experiment dataset.
- `data/02_validation_06_24/` — compact three-problem validation/regression dataset.
- `data/03_validation_06_24_regenerated/` — compact regenerated validation dataset.
- `data/04_validation_06_24_g/` — compact generator-side validation dataset.

Use `data/01_high_resolution_id01` as the active high-resolution experiment dataset. `references/code_example/` is reference-only and ignored because its forcing coefficients differ from active truth.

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
