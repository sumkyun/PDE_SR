# Experiment 10 — strict heat+wave f(t,x) 100-case benchmark

This experiment creates a new versioned benchmark root that follows
`omx_wiki/benchmark-production-guidelines.md`.

## Scope

- 100 accepted cases total.
- 50 heat cases and 50 wave cases.
- Time-space forcing only: `f(t,x)`.
- Balanced-moderate source difficulty: 2–5 meaningful terms, limited frequency,
  and polynomial/Fourier/localized/mixed families.
- No LLM/SR sweeps and no derivative-ablation arms in this first-pass dataset.
- No mutation or reuse of `ID_01`, `experiments/06_large_pde`, exp09 suite data,
  or legacy `f(x)` evidence.

## Required counterfactual contract

Every accepted case stores both:

```text
U_f = solve(PDE with scaled f(t,x))
U_0 = solve(same PDE/IC/BC/grid/time/solver with f(t,x)=0)
```

The verifier recomputes `effect_rel_id`, `effect_rel_ood`, and
`effect_rel_late_ood` from the saved arrays. PDE RHS balance metrics are not
accepted as a substitute.

## Generate

```bash
python3 experiments/10_strict_fxt_heat_wave_100_benchmark/generate_strict_fxt_heat_wave_100.py
```

Default output:

```text
experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1
```

## Verify

```bash
python3 scripts/verify_strict_fxt_heat_wave_suite.py \
  experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
  --min-accepted 100 \
  --require-heat 50 \
  --require-wave 50
```

Latest verified result:

```text
accepted_count = 100
heat_count     = 50
wave_count     = 50
rejected_count = 1
```
