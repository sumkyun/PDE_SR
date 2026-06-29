# Joint PDE Parameter Discovery Branch Concept

## Problem definition

Given:

```text
u(t, x)                 observed solution data
u(0, x)                 observed initial condition
PDE structural form      e.g. u_t = α u_xx + β u + γ f(x)
Robin boundary form      e.g. s u_x + λ u = g
```

Unknowns of interest:

```text
α, β                    PDE coefficients
λ                       Robin boundary coefficient
h(x)=γf(x)              identifiable forcing source
g                       Robin boundary scalar/source
```

`γ` and the amplitude of `f(x)` are not separately identifiable from a single free-coefficient source without an extra normalization, prior, or additional data. The first implementation therefore reports `h(x)=γf(x)` as the primary recovered source and treats any `γ/f` split as display-only.

Goal:

```text
recover α, β, λ, g and h(x)=γf(x) that best explain observed u(t,x)
```

## Branch concept

Current code mostly assumes PDE coefficients and boundary coefficients are known, and searches mainly for `f(x)` plus `g`.

This branch changes the research target to **joint discovery**:

```text
known PDE family + observed solution
→ infer PDE coefficients, boundary coefficient, identifiable forcing source, and boundary source
```

## Initial implementation direction

1. Add `eval_mode=joint_forward` for heat-like PDEs.
2. Keep the LLM focused on proposing symbolic structure/bases for `f(x)`.
3. Fit numeric values with the evaluator: outer `α,β,λ`, inner source coefficients `η_k` for `h(x)=Ση_kφ_k(x)` plus `g`.
4. Report `source_mode=source_only` by default and include scalar `identifiability_status` so low forward error is not mislabeled as unique recovery.
5. Prefer forward/PINN-style scoring over pure finite-difference residual scoring when fitting unknown PDE coefficients, because residual targets depend directly on the unknown coefficients.
6. Defer PINN, multimodal diagnostic panels, sparse-library expansion, fine-tuning, and CNO/FNO/PINO until the `joint_forward` baseline is measured.

## Key evaluation question

Does joint fitting improve recovery of the observed PDE behavior and identifiable source `h(x)` without falsely claiming non-identifiable `γ/f` separation?
