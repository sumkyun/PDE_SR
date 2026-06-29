# f(t,x) GPU benchmark smoke report

Status: not_run

This placeholder is intentionally checked in before long GPU execution. Use
`write_smoke_report.py` to regenerate it from metrics JSON after the synthetic
`f(t,x)` generator and fitter are integrated.

## Benchmark boundary

- Target: true synthetic `f(t,x)` benchmark.
- Primary metric target: identifiable `q(t,x) = gamma * f(t,x)`.
- Excluded evidence: existing `f(x)` benchmarks such as `ID_01` and
  `experiments/06_large_pde`.

## Required smoke metrics

| metric | value |
|---|---:|
| device | not_run |
| oracle_derivative_q_nmse | not_run |
| raw_derivative_q_nmse | not_run |
| fit_seconds | not_run |
| iterations | not_run |

## Notes

Use this report for environment blockers and short smoke evidence only; promote
full benchmark conclusions to a separate final report after GPU runs complete.
