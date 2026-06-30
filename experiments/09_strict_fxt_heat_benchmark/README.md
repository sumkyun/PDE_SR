# 09 strict f(t,x) heat benchmark

This is the corrected benchmark root for the current experiment design. It is **not** the old `ID_01`, `experiments/06_large_pde`, or experiment-08 smoke benchmark.

- PDE: `u_t = alpha*u_xx + beta*u + gamma*f(t,x)`.
- Source: every accepted case has an explicit formula depending on both `t` and `x`.
- Families: polynomial, Fourier, localized, and mixed time-space sources.
- Artifacts: `summary.json`, `json/*.json`, `2D/*`, `sr/*`, `npz/*`, and `rejected.json`.
- Provenance: oracle derivatives are generated from the heat PDE fields; strict `u,t,x` arms must not read oracle derivatives or formulas.

Generate a smoke suite:

```bash
python experiments/09_strict_fxt_heat_benchmark/generate_strict_fxt_heat.py \
  --output-root experiments/09_strict_fxt_heat_benchmark/suite_v1 \
  --accepted-target 4
```

Verify it:

```bash
python scripts/verify_fxt_heat_suite.py experiments/09_strict_fxt_heat_benchmark/suite_v1 --min-accepted 4
```
