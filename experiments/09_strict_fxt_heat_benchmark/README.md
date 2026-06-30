# Experiment 09: strict f(t,x)-only heat benchmark suite

Status: corrected G001 integration target

## Goal

This directory is the versioned G001 evidence surface for the strict heat
benchmark suite with true time-dependent forcing. Evidence for this experiment
must be generated from a heat source over the full `(t,x)` grid and must score
the identifiable source

`q(t,x)=gamma*f(t,x)`

rather than a legacy spatial-only `f(x)` target.

## Evidence boundary

A suite or smoke run counts as experiment-09 evidence only when all of the
following are true:

1. `summary.json` declares `benchmark_kind` or `source_type` as strict
   `f(t,x)` heat / time-space evidence;
2. accepted case metadata records `source_type` as `f(t,x)`-only or time-space;
3. accepted/rejected suite metadata is present, including rejection reasons;
4. provenance records parameter sources, train/OOD split sources, and derivative
   sidecars;
5. `does_not_use_legacy_evidence` or `does_not_use_existing_benchmarks` is
   explicitly `true`; and
6. `ID_01`, `experiments/06_large_pde`, legacy `f(x)`, and experiment-08 smoke
   outputs are not used as benchmark evidence.

Experiment-08 assets may remain as historical scaffolding, but they are not G001
completion evidence.

## CLI shape

Verify a generated strict suite root with:

```bash
python scripts/verify_fxt_heat_suite.py \
  experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --min-accepted 4
```

The current generated suite version is `strict_fxt_heat_v1`.

The verifier expects the suite root to contain a `summary.json` plus per-case
metadata under `json/`, `metadata/`, or `cases/`. It also checks accepted suite
records, rejected metadata/reasons, source/provenance fields, derivative
sidecars, and forbidden legacy-evidence tokens.

## Expected summary artifacts

A valid generated suite should produce or preserve these artifacts under
`experiments/09_strict_fxt_heat_benchmark/suite_v1/`:

- `summary.json` — suite counts, accepted/rejected metadata, source type, and
  no-legacy-evidence declaration.
- `accepted.json` or accepted records embedded in `summary.json` — accepted case
  identifiers and source families.
- `rejected.json` or `rejected_by_reason` / `rejection_reasons` — rejected suite
  metadata.
- `json/<case>.json` or equivalent per-case metadata — source, provenance,
  parameter, gate diagnostics, and derivative sidecar references.
- `sr/<case>/<case>_boundary.json`, `cases/<case>/provenance.json`, or another
  accepted sidecar path documenting derivative/provenance source.

## Verification commands

Focused verifier regression:

```bash
uv run --with pytest --with numpy python -m pytest \
  tests/test_strict_fxt_heat_benchmark_suite.py \
  tests/test_strict_fxt_heat_derivative_arms.py \
  tests/test_strict_fxt_heat_docs.py -q
```

Docs/verification smoke for this root:

```bash
python scripts/verify_fxt_heat_suite.py \
  experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --min-accepted 4
```

If the output root is not generated yet, report that as a generation blocker;
do not substitute experiment-08, `ID_01`, or other legacy `f(x)` evidence.

## G002 derivative/baseline arms

The derivative-arm harness is:

```bash
python experiments/09_strict_fxt_heat_benchmark/derivative_arms.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --nn-epochs 80 --nn-hidden 48 --nn-seed 1234 --nn-device cpu
```

It writes `suite_v1/derivative_arms/manifest.json`,
`suite_v1/derivative_arms/summary.json`, and per-case arm outputs for:

- `oracle_derivatives` — evaluator-only upper bound;
- `raw_finite_difference` — strict `(u,t,x)` finite-difference derivatives;
- `smoothed_finite_difference` — strict `(u,t,x)` derivatives with recorded
  Gaussian smoothing params;
- `nn_pinn_ad_surrogate` — strict observed-`u` neural/PINN-style AD surrogate
  derivative fields, not a full physics-residual PINN first pass; and
- `joint_forward_baseline` — no-derivative-target baseline.

For strict arms, `metadata_json`, true formulas, coefficients, oracle
derivatives, and sidecars are evaluator-only and are not read by the arm
loader. Weak form remains deferred.

## G003 two-image feedback protocol

The sampler-facing image generator is:

```bash
python experiments/09_strict_fxt_heat_benchmark/multimodal_feedback.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --iterations 2
```

Each sampler call receives exactly two images, in this order:

1. `observed_u` — heatmap of the observed/true solution `u(t,x)`;
2. `previous_f_hat` — previous-iteration best candidate `f_hat(t,x)` heatmap
   (iteration 1 uses a clearly marked blank baseline).

The manifest forbids true `f`/`q` heatmaps, true formulas, coefficients,
candidate-`u`/error panels, PINN derivative panels, and any extra images.

## G004 formula-match-first smoke report

The smoke experiment/report runner is:

```bash
python experiments/09_strict_fxt_heat_benchmark/formula_match_experiment.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --max-terms 5 --min-improvement 1e-6
```

It uses NMSE only as the greedy iteration/search objective. Final report tables
prioritize `f_expression_match`: selected term support, missing/extra terms,
coefficient/scale comparison, and per-arm/per-case formula strings. NMSE is
kept as secondary evidence.
