# Plan: Add a separate `f(x,t)` recovery runner for 06_large_pde

## Requirements Summary


## Deep-interview decisions: 2026-06-24

- First pass scope: `full-fxt-path` — implement `f(x,t)` prompt/evaluator/fitter/commands plus batch report integration after plan review.
- Prompt examples policy: use `generic-examples` only — examples may clarify `x,t` syntax but must not resemble exact known target formulas or leak data/file/range/parameter metadata.
- Execution gate: `need-review-first` — revise/review this plan before implementation.
- `g(t)` remains explicitly out of scope for implementation; batch/reporting may only skip and explain it.

Goal: add a clean experiment path that can recover time-dependent interior forcing `f(x,t)` from existing datasets, without weakening or confusing the current `f(x)` experiment.

Current evidence from the repo:

- `experiments/06_large_pde/data/03_validation_06_24_regenerated/json/ID_01.json` through `ID_03.json` define time-dependent source terms:
  - `2 * sin(x) * exp(-t)`
  - `exp(-x) * t**2`
  - `x**2 * 2 * sin(t)`
- `experiments/06_large_pde/data/04_validation_06_24_g/json/*.json` defines boundary forcing `g(t)`, not interior source forcing, and is out of scope for this branch.
- Current adapter `recover_forcing()` computes a time-by-space implied forcing grid, but then averages across time into `f_hat`, which is only correct for `f(x)` (`large_pde_adapter.py:210-240`).
- Current describe text explicitly says `u_t = alpha*u_xx + beta*u + gamma*f(x0)` and `f(x0) is the unknown time-independent forcing` (`large_pde_adapter.py:340-358`).
- Current runner prompt and evaluator are hard-coded for `f(x)`: prompt task says `f(x)` (`run.py:127-153`), template contract allows only `x`, `params`, and `np` (`run.py:249-251`), evaluator broadcasts `pred[None, :]` over time (`run.py:354-368`), and fitter optimizes the time-mean implied forcing (`run.py:395-414`).

Non-goals for this branch:

- Do not implement `g(t)` boundary recovery here.
- Do not mix `f(x)`, `f(x,t)`, and `g(t)` under one ambiguous prompt.
- Do not put raw samples, file lists, candidate values, search ranges, `np.pi`, Fourier hints, or previous best exact formulas into the LLM prompt.
- Do not make the LLM output coefficients. `params[i]` remains fully owned by the optimizer.

## Design Decision

Create a separate `f(x,t)` execution path rather than modifying the existing `f(x)` path in-place.

Recommended shape:

- Keep existing `run.py` behavior for `f(x)` intact.
- Add target-aware functions inside `run.py` or a small sibling module, with command names such as:
  - `prepare-fxt`
  - `llm-fxt`
  - `evolve-fxt`
  - `all-fxt`
- Reuse `large_pde_adapter.load_grids()`, `pde_parameters()`, and metadata loading.
- Add new adapter helpers for time-dependent truth/evaluation diagnostics only:
  - `eval_truth_forcing_xt(meta, times, xs)` for tests/reports only.
  - `recover_forcing_grid(problem, root)` returning the full implied `f_by_time` grid without time averaging.
  - `create_describe_fxt(problem, root)` that states the PDE as `u_t = alpha*u_xx + beta*u + gamma*f(t,x0)`.

Rationale: the old `f(x)` algorithm intentionally uses time averaging for speed. That becomes mathematically wrong for `f(x,t)`, so a target-specific path avoids silent misuse.

## Prompt Contract for `f(x,t)`

The LLM should receive only the problem definition and output contract.

Required prompt content:

- PDE form:
  - `u_t = alpha*u_xx + beta*u + gamma*f(t,x)`
- Symbol definitions:
  - `x`: spatial coordinate
  - `t`: time coordinate
  - `u(t,x)`: measured PDE solution
  - `u_t`: measured time derivative
  - `u_xx`: measured second spatial derivative
  - `f(t,x)`: unknown time-dependent interior forcing/source term to recover
  - `g`: boundary-condition target, not this branch's target
  - `params[i]`: numeric parameter placeholders optimized externally
- Allowed building blocks as a list, not prose:
  - `['np.sin', 'np.cos', 'np.exp', 'np.power', '+', '-', '*', '/', '(', ')', 'x', 't', 'params[i]']`
- Output format:
  - JSON object only
  - exactly one key: `templates`
  - `templates`: 1 to 5 Python expression strings

Prompt must not include:

- raw rows/samples
- available filenames
- previous exact `f` formulas
- Fourier/frequency hints
- `np.pi`
- fixed parameter candidates or parameter ranges
- `family`, `parameter_grid`, `candidate_dictionaries`, or metadata for the optimizer

Example templates may show only syntax shape, not problem answers, e.g.:

```json
{
  "templates": [
    "params[0] * np.sin(params[1] * x) * np.exp(params[2] * t)",
    "params[0] * np.exp(params[1] * x) * np.power(t, params[2])",
    "params[0] * np.power(x, params[1]) * np.sin(params[2] * t)"
  ]
}
```

These examples are acceptable because they teach cross-dependence syntax; they must not be copied into prompts for a dataset where they exactly reveal the target if that is considered too close. If we want stricter anti-leakage, replace examples with structurally generic mixed templates that are not exact matches to the three known tests.

## Implementation Steps

1. **Target classification**
   - Add a helper that classifies metadata as `static_f_x`, `time_dependent_f_xt`, `boundary_g_t`, or `unsupported`.
   - Use standalone `t` detection, not substring detection, so `exp` does not look like time.
   - Acceptance: the 3 files under `03_validation_06_24_regenerated` classify as `time_dependent_f_xt`; the 3 files under `04_validation_06_24_g` classify as `boundary_g_t`.

2. **Full-grid forcing recovery helper**
   - Add `recover_forcing_grid()` that computes:
     ```text
     f_by_time = (u_t - alpha*u_xx - beta*u) / gamma
     ```
     over the full `time × interior_x` grid.
   - Do not average over time.
   - Acceptance: on `03_validation_06_24_regenerated`, the recovered grid matches metadata truth in tests with max residual below `1e-10` or the existing dataset precision threshold.

3. **Restricted truth evaluator for reports/tests**
   - Extend restricted metadata expression evaluation to allow both `x` and `t`.
   - This is only for diagnostics/tests/reporting; never insert truth into the LLM prompt.
   - Acceptance: truth evaluator handles `sin(x)*exp(-t)`, `exp(-x)*t**2`, and `x**2*sin(t)`.

4. **`f(x,t)` prompt builder**
   - Add `_llm_prompt_fxt(args, history=None)` or a target parameter to the existing prompt builder.
   - Allow `x` and `t` symbols.
   - Keep the user's strict prompt requirements: no raw data, no file names, no `np.pi`, no parameter ranges, no extra schemas, expression templates only.
   - Acceptance: tests assert forbidden strings are absent and `t` is explicitly allowed.

5. **Template contract and evaluator**
   - Add `_assert_python_template_contract_fxt()` or parameterize the existing contract to allow `t`.
   - Add `_eval_python_template_xt(template, t, x, params)`.
   - Use flattened arrays from the full interior grid:
     ```text
     T, X = meshgrid(times, xs_interior)
     pred = template(T_flat, X_flat)
     residual = u_t_flat - (alpha*u_xx_flat + beta*u_flat + gamma*pred)
     ```
   - Acceptance: candidate output shape must match flattened grid shape; scalar-only constants are still rejected unless represented through `params[i]`.

6. **Optimizer for `f(x,t)`**
   - Add `_fit_one_python_template_fxt()` that fits parameters against direct PDE residual on sampled or full `(t,x)` points.
   - Start with deterministic multi-starts matching current policy: zero, ones, negative ones, and a few seeded Gaussian starts. No operator-specific grid or frequency hints.
   - Use full-grid validation even if training uses a deterministic subsample for speed.
   - Acceptance/pass criterion remains:
     ```text
     max(abs(u_t - (alpha*u_xx + beta*u + gamma*f_candidate(t,x)))) < 1e-8
     ```

7. **Commands and reports**
   - Add commands `prepare-fxt`, `llm-fxt`, `evolve-fxt`, `all-fxt`.
   - Report fields must include:
     - dataset/problem
     - target type: `f(x,t)`
     - iterations run
     - pass/fail
     - best fitted `f_candidate(t,x)`
     - residual max/mean/MSE
     - NMSE as secondary metric
   - Acceptance: running all three `03_validation_06_24_regenerated` problems produces per-case summaries and a batch report.

8. **Parallel batch support**
   - Extend the batch runner to execute `static_f_x` and `time_dependent_f_xt` separately.
   - `g(t)` remains skipped with a clear reason.
   - Acceptance: static cases still use `f(x)` commands; `f(x,t)` cases use `fxt` commands; no target is silently coerced into the wrong runner.

9. **Documentation**
   - Update `experiments/06_large_pde/README.md` and/or `plan.md` to explain the three target classes:
     - `f(x)` interior source
     - `f(x,t)` interior source
     - `g(t)` boundary target
   - Acceptance: docs state that `g(t)` is not handled by the `f(x,t)` runner.

## Acceptance Criteria

- Existing `f(x)` tests still pass unchanged.
- New tests cover all 3 `f(x,t)` datasets under `03_validation_06_24_regenerated`.
- `f(x,t)` prompt contains `x`, `t`, allowed function list, `params[i]`, and no forbidden leakage strings.
- Template contract rejects:
  - extra JSON keys
  - fixed numeric constants outside `params[index]`
  - `np.pi`
  - old DSL calls like `add(...)` / `mul(...)`
  - symbols other than `x`, `t`, `params`, `np`
- Fitter can recover the three known `f(x,t)` families when given suitable template proposals.
- Full PDE residual pass criterion is direct and explicit: `pde_residual_max_abs < 1e-8`.
- Batch report distinguishes executed `f(x,t)` cases from skipped `g(t)` cases.

## Risks and Mitigations

- **Risk: prompt examples leak too much structure.**
  - Mitigation: keep examples as syntax-only or use non-exact mixed forms; verify forbidden truth strings are absent.
- **Risk: fitting full `time × x` grid is slow.**
  - Mitigation: fit on deterministic subsample, validate on full grid; record both counts.
- **Risk: optimizer misses hard nonconvex templates.**
  - Mitigation: keep invalid/failed iterations as feedback instead of aborting; run 50 iterations; report best residual.
- **Risk: static `f(x)` behavior regresses.**
  - Mitigation: keep separate commands and run existing test suite.
- **Risk: `g(t)` gets accidentally treated as `f(x,t)`.**
  - Mitigation: metadata classification gate requires actual `f`/`forcing_term` expression with standalone `t`; boundary-only metadata remains skipped.

## Verification Plan

Run after implementation:

```bash
uv run --with-requirements requirements.txt python -m pytest -q
uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py all-fxt \
  --problem ID_01 \
  --data-root experiments/06_large_pde/data/03_validation_06_24_regenerated
uv run --with-requirements requirements.txt python experiments/06_large_pde/run.py evolve-fxt \
  --problem ID_01 \
  --data-root experiments/06_large_pde/data/03_validation_06_24_regenerated \
  --max-iterations 50
```

Expected evidence:

- pytest passes.
- `all-fxt` writes deterministic diagnostics and confirms full-grid residual is tiny.
- `evolve-fxt` writes per-iteration prompt/raw/result files.
- Report includes `f_candidate(t,x)` in tables.
- No `f(x,t)` prompt contains raw samples, file lists, `np.pi`, search ranges, or exact truth formulas.

## Follow-up Execution Recommendation

Use `$ultragoal` or `$team + $ultragoal` for implementation because this has separable lanes:

- `executor`: adapter helpers + runner commands.
- `test-engineer`: prompt contract tests + fxt fitter tests.
- `verifier`: run batch and inspect reports for leakage/target separation.

Ralph fallback is only useful if we want one persistent owner to iterate until all `f(x,t)` cases produce final reports.
