# Benchmark Production Guidelines

Tags: benchmark, strict, counterfactual, f-vs-zero, dataset-generation
Category: reference
Last updated: 2026-07-01

## Purpose

This page records the project's benchmark-production rules that must be preserved when creating new PDE benchmark datasets, including future `f(t,x)` / `f(x,t)` suites. These rules are repo-grounded in:

- `gen_data/strict_counterfactual.py`
- `gen_data/strict_heat_adapter.py`
- `gen_data/generate_strict_benchmarks.py`
- `scripts/verify_strict_smoke.py`
- `tests/verify_strict_benchmark_outputs.py`
- `experiments/03_strict_v3_diverse_3000_template_benchmark/README.md`
- `docs/experiments/reports/018_g_time_benchmark_build_method.md`
- `.omx/specs/deep-interview-fxt-experiment-design-interview.md`

## Non-negotiable core rule: forced-vs-zero counterfactual

A benchmark case is accepted only when the PDE solution with forcing differs materially from the otherwise identical zero-forcing counterfactual.

For each candidate, solve both trajectories:

```text
U_f = solve(PDE with scaled forcing f)
U_0 = solve(same PDE with f=0)
```

The two solves must share exactly the same:

- initial condition;
- boundary condition / boundary source;
- PDE coefficients;
- spatial grid;
- time grid and snapshot cadence;
- solver configuration;
- train / ID / OOD time windows.

Only the forcing is allowed to differ:

```text
forced:        f_scaled(t,x) or f_scaled(x)
counterfactual: 0
```

Do **not** replace this rule with a PDE-RHS balance metric such as `rms(gamma*f) / (rms(gamma*f) + rms(alpha*u_xx + beta*u))`. That can be a secondary diagnostic, but it is not the old benchmark acceptance criterion.

## Counterfactual effect metric

Use the shared strict counterfactual semantics from `gen_data/strict_counterfactual.py`:

```text
effect_rel(A, B) = ||A - B|| / max(||A||, ||B||, eps)
eps = 1e-12
```

Required metrics:

```text
effect_rel_id       = effect_rel(U_f over ID window, U_0 over ID window)
effect_rel_ood      = effect_rel(U_f over full ID+OOD/full OOD solve, U_0 over same window)
effect_rel_late_ood = effect_rel(late OOD slice of U_f, late OOD slice of U_0)
```

Also record when applicable:

```text
effect_final_rel_id
effect_final_rel_ood
effect_corr_id
effect_corr_ood
```

## Effect gates

Default strict gates:

```text
effect_rel_id       >= 0.30
effect_rel_ood      >= 0.30
effect_rel_late_ood >= 0.25
```

For `strict_v2` heat policy, the stricter heat late/final behavior applies unless explicitly overridden:

```text
effect_rel_late_ood  >= 0.30
effect_final_rel_ood >= 0.30
```

For strict-v3 diverse heat/wave corpora, the documented non-weakened gates were:

```text
effect_rel_id       >= 0.30
effect_rel_ood      >= 0.30
effect_rel_late_ood >= 0.25
```

A generated suite summary must include these thresholds as a `strict_gate_policy` or equivalent explicit gate-policy object, not only free-text notes.

## Forcing scale policy

Use a finite, positive, strictly increasing whole-expression `f_scale` schedule.

Repository defaults / examples:

```text
legacy strict default: 1,2,4,8
g(t) strict-v3 run:   1,2,4,8,16
```

For each candidate:

1. Try scales in increasing order.
2. For each scale, solve `U_f` and compare against `U_0`.
3. Apply numerical gates and counterfactual effect gates.
4. Accept the smallest scale that passes all gates.
5. If all scales fail, reject the candidate and preserve all attempted-scale metadata.

Scaling must affect only the forcing expression/value. It must not alter PDE coefficients, initial condition, boundary condition, grid, or solver settings.

Metadata must record:

```text
f_scale
original_f_expr or original time-space source expression
scaled_f_expr or scaled time-space source expression
attempted_scales for rejected candidates
scale_policy
```

## Numerical gates

Preserve or adapt the old numerical stability/recovery gates. At minimum, record and gate:

```text
forcing/source RMS
solution RMS
max absolute solution value
growth ratio
solver recovery RMS/relative errors where oracle/solver traces exist
boundary consistency diagnostics where applicable
finite-array checks for all saved arrays
```

Known adapted defaults used in the f(t,x) planning spec:

```text
min source RMS:       0.20
min solution RMS:     0.02
max |solution|:       25.0
max growth ratio:     12.0
```

A candidate that is nonfinite, near-zero, near-constant, numerically unstable, too large, or solver-inconsistent must be rejected with a reason.

## Anti-copy / source-solution shape gate

Reject cases where the solution profile is too close to an affine copy of the source/forcing shape.

For old `f(x)` corpora, compare centered forcing shape against representative solution profiles:

```text
id_time_mean   = mean_t U_f(t,x) over ID window
id_final       = final ID slice
ood_time_mean  = mean_t U_f(t,x) over full OOD solve
ood_final      = final OOD slice
```

Gate:

```text
f_u_max_abs_corr       <= 0.985
f_u_min_shape_residual >= 0.15
```

For `f(t,x)` suites, adapt this explicitly to time-space shapes. Do not silently replace it with a different metric. The metadata should state the adapted comparison definition.

## Candidate diversity gates

A benchmark suite must preserve diversity metadata and gates:

- unique symbolic skeleton/signature semantics;
- source family / grammar bucket;
- shape bucket;
- case/effect bucket;
- quota caps over grammar/shape/effect buckets where applicable;
- final pairwise forcing-shape similarity threshold, default `< 0.985` where used.

Rejected-by-quota candidates may be replayed only if they already passed the hard gates. Quota replay must not weaken:

- forced-vs-zero effect gates;
- numerical stability gates;
- PDE recovery gates;
- boundary gates;
- anti-copy gates;
- final pairwise forcing-shape similarity gate.

## Artifact schema

Each accepted case must include, at minimum:

```text
metadata JSON
train grid CSV
ID/test grid CSV when used
OOD grid CSV
SR/derivative CSVs or equivalent split artifacts
solver/oracle derivative provenance sidecar
compressed arrays if used by downstream arms
```

Metadata must record:

```text
case id / name
strict version
PDE family / equation kind
PDE coefficients
forcing/source formula and variables
f_scale / scaled expression when scale scheduling is used
train / ID / OOD split provenance
strict_gate_policy / effect thresholds
counterfactual description: same IC/BC/PDE/grid/time except f=0
effect metrics from U_f vs U_0
numerical diagnostics
anti-copy diagnostics
diversity metadata
accepted/rejected status
legacy evidence exclusion
```

Suite summary must record:

```text
accepted_count
rejected_count
rejection_reasons
accepted records with f_scale and effect metrics
metric quantiles
strict_gate_policy
config / generation command or script
underfilled status if target count was not reached
diversity summary
legacy paths read / excluded benchmark evidence
```

## Derivative and SR provenance

For strict benchmark generation, derivative/SR targets should come from solver-captured traces or declared oracle fields, not hidden post-hoc differencing over saved grids unless explicitly documented as an experimental arm.

Record:

```text
derivative_source
parameter_source
sr_csv_source
oracle/solver trace fields
boundary diagnostic sidecar
```

For derivative ablation experiments, strict observed-data arms may use only their declared observed inputs. If an arm is supposed to be strict `(u,t,x)` only, it must not read:

```text
oracle derivatives
true f/q arrays
true formula
true coefficients
metadata_json
hidden sidecars
```

Evaluator/report code may use truth only after arm outputs are frozen, and this boundary must be recorded.

## Leakage rules for LLM/sampler feedback

Sampler-facing inputs must be observable-only.

For the corrected `f(t,x)` heat suite, the approved image protocol is exactly:

```text
observed_u
previous_f_hat
```

Forbidden sampler inputs include:

```text
true f/q heatmap
true formula
true coefficients
oracle derivative image/panel
candidate u/error panel
PINN derivative panel
extra image panels
```

The manifest must prove the allowed image count/kinds for every sampler call.

## Versioned corpus safety

Always write new benchmark data under a strict/versioned root. Do not overwrite or mutate legacy corpus paths unless explicitly requested.

Required safety metadata:

```text
does_not_use_legacy_evidence: true
uses_legacy_evidence: false
legacy_paths_read: []
excluded_benchmarks: [...]
```

Do not use old corpora such as `ID_01`, `experiments/06_large_pde`, legacy `f(x)` corpora, or smoke outputs as completion evidence for a new benchmark, unless the task explicitly asks for a historical comparison.

## Verification requirements

A verifier must fail loudly when any hard contract is missing or below threshold:

- missing `summary.json`;
- missing case metadata;
- missing train/OOD artifacts;
- missing rejected metadata/reasons;
- missing `strict_gate_policy` or thresholds;
- missing `U_f` vs `U_0` counterfactual metrics;
- missing `f_scale` / scale policy where scale scheduling is used;
- effect metrics below threshold;
- missing or invalid numerical diagnostics;
- missing anti-copy diagnostics;
- missing derivative/provenance sidecars;
- forbidden legacy evidence;
- sampler leakage or forbidden images;
- strict arm truth/oracle/sidecar leakage.

## Adaptation checklist for future `f(t,x)` / `f(x,t)` benchmark suites

When adapting old `f(x)` benchmark criteria to time-space forcing, explicitly implement and document all of the following:

1. Define the PDE and source target, e.g. `u_t = alpha*u_xx + beta*u + gamma*f(t,x)`.
2. Generate `U_f` with the time-space forcing.
3. Generate `U_0` by solving the exact same PDE setup with `f(t,x)=0`.
4. Save or reproducibly regenerate `U_0`; record its provenance.
5. Compute strict counterfactual metrics from `U_f` vs `U_0`.
6. Gate accepted cases by the old thresholds or an explicitly justified stricter policy.
7. Preserve source RMS / solution RMS / max solution / growth gates.
8. Adapt anti-copy metrics to time-space source-vs-solution shapes and document the definition.
9. Preserve diversity metadata over source families and shape buckets.
10. Preserve accepted/rejected metadata and attempted scale records.
11. Update the verifier to require the above fields.

## Known caution from experiment 09

`experiments/09_strict_fxt_heat_benchmark` initially recorded `effect_rel_id`, `effect_rel_ood`, and `effect_rel_late_ood` using a PDE source-contribution balance:

```text
rms(gamma*f) / (rms(gamma*f) + rms(alpha*u_xx + beta*u))
```

That is **not** the old benchmark-production criterion. The old criterion requires explicitly comparing:

```text
U_f = solution with f != 0
U_0 = solution with f = 0
```

Future fixes to experiment 09 should add explicit zero-forcing counterfactual artifacts/metrics/gates rather than relying on the PDE-balance diagnostic alone.

## Quick pass/fail summary

A new benchmark passes the old standard only if this statement is true:

> For every accepted case, the dataset proves with saved metadata and verifier-enforced gates that the same PDE/IC/BC/grid/time solve with `f=0` differs sufficiently from the solve with the generated/scaled forcing, while all numerical, diversity, anti-copy, provenance, and leakage constraints also pass.
