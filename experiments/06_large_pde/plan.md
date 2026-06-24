# 06_large_pde local plan

## Summary

Use `data/01_high_resolution_id01` as the active replaced dataset. First prove the data-to-SR adapter and deterministic baseline; then run an optional LLM/SR smoke test.

## Data facts

- Active PDE: `u_t = 0.01*u_xx + 0.03*u + 0.02*f(x)`.
- Active grid: 1001 saved time rows by 1001 spatial columns over `x in [0, 1]`.
- Active metadata: `data/01_high_resolution_id01/json/ID_01.json`.
- Internal residual check already passed: `max_abs_residual ≈ 5.55e-17` for `u_t - (alpha*u_xx + beta*u + gamma*f)`.
- `references/code_example` is reference-only because its forcing coefficients differ from `data/01_high_resolution_id01`.

## Stage 0: dataset card and manifest

Keep data in place. Do not copy large CSVs. Maintain `dataset_manifest.yaml` with paths, sizes, and leakage notes.

## Stage 1: adapter

Implement a local adapter that:

1. loads `u`, `u_t`, `u_x`, `u_xx`, and metadata;
2. computes `f_data = (u_t - alpha*u_xx - beta*u) / gamma` from data;
3. averages selected time rows into `f_hat(x)`;
4. excludes boundary points by default;
5. emits strict SR-compatible columns: `t,x0,x1,x0_t,x1_t`;
6. provides loader hooks compatible with the existing iterative SR pilot.

## Stage 2: deterministic baseline

Before any LLM calls, fit a non-LLM Fourier-library baseline:

```text
sin(k*pi*x), cos(k*pi*x), k=1..8
```

The baseline may use the generic library but must not read JSON forcing coefficients until evaluation.

## Stage 3: LLM/SR smoke

Run one-problem, one-model, low-budget SR only after adapter and baseline pass. If credentials are missing, save prompt artifacts and mark `credential_blocked`.

## Acceptance criteria

- Adapter residual max abs below `1e-10` on validation.
- Generated SR frames contain exactly `t,x0,x1,x0_t,x1_t` with finite values.
- Prompt text contains no `forcing_coefficients`, `f.python`, or copied coefficient values.
- Fourier baseline reaches `NMSE < 1e-8` on dense interior validation.
- Existing repository tests remain passing after code implementation.
