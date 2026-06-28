# 06_large_pde

Large 1D heat-equation forcing and PDE-parameter discovery experiment.

## Goal

Recover source-term templates from PDE traces without leaking metadata truth into the discovery prompt.  On the
`pde_parameter` branch, the direct-residual objective also fits the PDE coefficients:

```text
u_t = c_u_xx*u_xx + c_u*u + c_source*f_template
```

## Active dataset

The experiment package now carries its data under `data/` with numbered dataset folders:

- `data/01_high_resolution_id01/` — active high-resolution ID_01 experiment dataset.
- `data/02_validation_06_24/` — compact three-problem validation/regression dataset.
- `data/03_validation_06_24_regenerated/` — compact regenerated validation dataset.
- `data/04_validation_06_24_g/` — compact generator-side validation dataset.
- `data/05_fxt_benchmark_ladder/` — strict 9-case f(x,t) benchmark ladder that passes the adapted main-style benchmark-validity gates.

Use `data/01_high_resolution_id01` as the active high-resolution experiment dataset. `references/code_example/` is reference-only and ignored because its forcing coefficients differ from active truth.

## Evaluation-only PDE metadata

Metadata states:

```text
u_t = 0.01*u_xx + 0.03*u + 0.02*f(x)
```

The forcing formula and numeric PDE coefficients in JSON are evaluation truth only. Do not include them in prompts or
candidate-generation inputs.  Reports may compare recovered coefficients against metadata only after fitting.

`c_source` is an effective source-template coefficient when the chosen template includes its own amplitude; source
amplitude and `c_source` are not always separately identifiable.

## Benchmark pass criteria

The benchmark gate follows the `main` branch large-PDE acceptance shape:

```text
coverage_pass = true                         # template-only path; no legacy harmonic dictionary gate
residual_pass = pde_residual_max_abs < 1e-8  # direct PDE residual on the full grid
active_harmonics_pass = true                 # template-only path; no Fourier/harmonic prompt leakage
pass = coverage_pass and residual_pass and active_harmonics_pass
```

For `f(x)` and `f(x,t)`, this means a candidate only passes when the fitted template, with fitted PDE coefficients,
satisfies the direct residual

```text
u_t - (c_u_xx*u_xx + c_u*u + c_source*f_template)
```

with max absolute residual `< 1e-8`.  Formula recovery is still reported explicitly, but formula/truth comparison is
post-hoc report evidence only; it is not used as a fitting or ranking objective.

## Generated benchmark validity criteria

This is separate from the LLM-candidate pass/fail gate above.  A generated benchmark dataset is accepted only when
`data/05_fxt_benchmark_ladder/generate_fxt_ladder.py --verify-only` recomputes all validity gates from the saved
artifacts:

- expression quality: finite, non-flat, bounded `f(x,t)`
- effect: forced trace differs from the zero-forcing counterfactual on ID/OOD/late-OOD splits
- numerics: sufficient `f`/`u` magnitude, bounded amplitude, bounded growth
- recovery: `(u_t - alpha*u_xx - beta*u)/gamma` recovers the evaluation-only truth `f(x,t)`
- f-u nontriviality: per-time spatial f/u shape correlation stays below the main-style shape-copy threshold
- diversity: accepted `f(x,t)` fields are not near-duplicates

Current strict f(x,t) suite: `data/05_fxt_benchmark_ladder/`, `accepted_count=9`, `all_gates_verified=true`.

## Boundary `g(t)` experiment path

`data/04_validation_06_24_g/` is a boundary-forcing target, not an interior source target.  Use the dedicated
`g(t)` commands instead of `llm`, `evolve`, or `control-fit`:

```bash
uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py batch-gt \
  --data-root experiments/06_large_pde/data/04_validation_06_24_g

uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py evolve-gt \
  --problem ID_01 \
  --data-root experiments/06_large_pde/data/04_validation_06_24_g \
  --max-iterations 50
```

The `g(t)` path fits `alpha`, `beta`, and `g_template(t)` parameters with direct residuals:

```text
interior_residual = u_t - (alpha*u_xx + beta*u)
left_boundary_residual = u(0,t) + u_x(0,t) - g_template(t)
```

The boundary form and Robin coefficients are fixed for the first `g(t)` branch. Generated `g(t)` reports are written
under `outputs/reports/`, including `gt_boundary_experiment_report.md`.

## Current plan

See `plan.md` for the local execution plan, `hypotheses.md` for experiment hypotheses, and `.omx/plans/large-pde-experiment-plan.md` for the session planning artifact.

## Output policy

Generated reports, prompts, intermediate CSVs, model responses, and plots should go under `outputs/` and remain ignored by git unless explicitly promoted into documentation.
