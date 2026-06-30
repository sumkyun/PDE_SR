# strict f(t,x)-only heat benchmark smoke report

Status: generated suite verified for G001

## Benchmark boundary

- Target: strict heat benchmark suite with true `f(t,x)` forcing.
- Primary identifiable source: `q(t,x)=gamma*f(t,x)`.
- Required artifact root:
  `experiments/09_strict_fxt_heat_benchmark/suite_v1/`.
- Required verifier: `scripts/verify_fxt_heat_suite.py`.
- Excluded evidence: experiment-08 smoke outputs, `ID_01`,
  `experiments/06_large_pde`, and legacy `f(x)` corpora.

## Completion gate

The benchmark is complete for G001 when the verifier passes against generated
experiment-09 artifacts and reports:

- accepted strict `f(t,x)` heat cases;
- rejected suite metadata or rejection reasons;
- parameter, split, derivative, and provenance sidecars;
- `legacy_evidence_used: false`; and
- no forbidden legacy evidence tokens outside explicit exclusion metadata.

## Current verification surface

```bash
uv run --with pytest --with numpy python -m pytest \
  tests/test_strict_fxt_heat_benchmark_suite.py \
  tests/test_strict_fxt_heat_docs.py -q
python scripts/verify_fxt_heat_suite.py \
  experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --min-accepted 4
```

## G002 derivative-arm smoke

```bash
python experiments/09_strict_fxt_heat_benchmark/derivative_arms.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --nn-epochs 80 --nn-hidden 48 --nn-seed 1234 --nn-device cpu
```

Current generated report:
`experiments/09_strict_fxt_heat_benchmark/suite_v1/derivative_arms/summary.json`
with 4 cases × 5 arms: oracle derivatives, raw finite difference, smoothed
finite difference, NN/PINN-AD surrogate, and joint-forward no-derivative
baseline. Weak form and full physics-residual PINN are deferred for the first
pass.

## G003 two-image feedback smoke

```bash
python experiments/09_strict_fxt_heat_benchmark/multimodal_feedback.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --iterations 2
```

Current manifest:
`experiments/09_strict_fxt_heat_benchmark/suite_v1/multimodal_feedback/manifest.json`.
It records 8 sampler calls, each with exactly two images:
`observed_u` and `previous_f_hat`; no true `f`/`q`, formula, coefficient,
candidate error, or derivative-panel images are supplied.

## G004 formula-match smoke

```bash
python experiments/09_strict_fxt_heat_benchmark/formula_match_experiment.py \
  --suite-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --max-terms 5 --min-improvement 1e-6
```

Current report:
`experiments/09_strict_fxt_heat_benchmark/suite_v1/formula_match_experiment/REPORT.md`.
The report marks `f_expression_match` as the primary final metric and `nmse`
as the iteration/search objective plus secondary final evidence.
