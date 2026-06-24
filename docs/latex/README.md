# PDESR Experiment Report Slides

Beamer slide deck summarizing the current experiment questions:

1. Does the Heat initial condition satisfy the Robin boundary condition?
2. How are derivative values numerically approximated in the LLM experiment?
3. Does the LLM experiment code run without errors?
4. Was the same LLM experiment also checked for the Wave equation?
5. Were NPZ RHS-sidecar benchmark cases actually run, and was the full 300-case set used?
6. Beyond rollout NMSE, how do the true forcing function `f` and the LLM-discovered `f_hat` compare?

The latest deck includes the added Heat 10 + Wave 10 RHS-sidecar runs, direct true-`f` vs LLM-`f_hat` figures/tables, and a problem-by-problem appendix that prints all 20 true `f(x)` and final LLM `f_hat(x)` expressions without ellipses.

## Build

```bash
./compile.sh
```

Outputs:

- `main.pdf`
- `pdesr_experiment_summary.pdf`
