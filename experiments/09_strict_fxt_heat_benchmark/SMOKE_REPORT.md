# strict f(t,x)-only heat benchmark smoke report

Status: awaiting generated experiment-09 suite artifacts

## Benchmark boundary

- Target: strict heat benchmark suite with true `f(t,x)` forcing.
- Primary identifiable source: `q(t,x)=gamma*f(t,x)`.
- Required artifact root:
  `experiments/09_strict_fxt_heat_benchmark/outputs/strict_fxt_heat_v1/`.
- Required verifier: `scripts/verify_fxt_heat_suite.py`.
- Excluded evidence: experiment-08 smoke outputs, `ID_01`,
  `experiments/06_large_pde`, and legacy `f(x)` corpora.

## Completion gate

Do not mark this benchmark complete until the verifier passes against generated
experiment-09 artifacts and reports:

- accepted strict `f(t,x)` heat cases;
- rejected suite metadata or rejection reasons;
- parameter, split, derivative, and provenance sidecars;
- `legacy_evidence_used: false`; and
- no forbidden legacy evidence tokens outside explicit exclusion metadata.

## Current verification surface

```bash
uv run --with pytest --with numpy python -m pytest \
  tests/test_fxt_heat_suite_verifier.py -q
python scripts/verify_fxt_heat_suite.py \
  experiments/09_strict_fxt_heat_benchmark/outputs/strict_fxt_heat_v1 \
  --min-accepted 1
```
