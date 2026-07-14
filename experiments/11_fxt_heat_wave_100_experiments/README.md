# Experiment 11: strict f(t,x) heat+wave 100-case experiments

This directory stores experiment-side code and outputs for the generated
100-case strict `f(t,x)` benchmark:

- source suite: `../10_strict_fxt_heat_wave_100_benchmark/suite_v1`
- results root: `results_v1/`
- first preflight artifact: `results_v1/manifest.json`

Benchmark files are read-only inputs.  Non-oracle experiment arms may use only
`u_forced`, `t`, `x`, split masks, and declared PDE/run parameters
(`equation_kind`, `alpha`, `beta`, `gamma`, boundary condition) before
predictions are frozen.  Arrays or metadata containing `u_zero`, `f`, `q`,
oracle derivatives, true source formulas, true source coefficients, or
provenance sidecars are evaluator-only unless the arm name is explicitly marked
as oracle/upper-bound.

No paid or credential-gated LLM/SR/API calls are run in this pass.  External
experiment hooks, if added, must be dry-run/accounting only until explicitly
authorized.
