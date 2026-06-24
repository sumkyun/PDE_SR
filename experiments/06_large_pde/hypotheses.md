# 06_large_pde hypotheses

## Ground-truth handling

The original PDE and forcing expression are present in `data/01_high_resolution_id01/json/ID_01.json` and must be treated as evaluation-only truth.

- Allowed during experiment setup/prompting: PDE form, coefficients `alpha/beta/gamma`, boundary form, grid/domain facts.
- Not allowed during candidate generation: `forcing_coefficients`, `f.python`, copied forcing coefficient values.
- Allowed after prediction: compare recovered expression against the JSON ground truth.

## Experiment family A: adapter/data-recovery sanity

### H-A1: forcing can be recovered directly from the swapped data

If the replaced dataset is valid, then

```text
f_data(t,x) = (u_t(t,x) - alpha*u_xx(t,x) - beta*u(t,x)) / gamma
```

should be effectively time-invariant and match the JSON forcing expression up to numerical precision.

Success criteria:

- PDE residual max abs `< 1e-10` on sampled/full grid.
- Per-time recovered `f_data(t,x)` variance is near numerical noise.
- Interior-point recovery is better than boundary-point recovery or equal within tolerance.

Why this matters:

- Proves the data swap did not break the PDE contract.
- Gives a clean target for later SR/LLM tests.

## Experiment family B: sample-efficiency

### H-B1: very few spatial samples are enough for this forcing

Because the target is a low-order Fourier forcing, sparse interior samples should recover the expression nearly exactly when the basis family is appropriate.

Experimental grid:

- train points: `16, 32, 64, 99, 199`
- validation: dense interior grid
- edge validation: near-boundary interior bands

Success criteria:

- Fourier baseline reaches dense NMSE `< 1e-8` by a modest sample count.
- LLM/SR reaches correct basis terms more reliably as sample count increases.

## Experiment family C: basis/dictionary sensitivity

### H-C1: Fourier dictionary is a strong positive control

A Fourier library up to `k=8` should recover the active low-order harmonics and reject unused higher modes.

Success criteria:

- active harmonics match ground truth support after evaluation.
- unused `k>4` coefficients are near zero.
- dense NMSE `< 1e-8`.

### H-C2: generic symbolic search is less stable than Fourier-aware search

If the candidate basis is unconstrained or too broad, the LLM/SR loop may produce algebraically plausible but numerically worse expressions.

Compare:

1. Fourier-only prompt/library
2. generic elementary prompt/library
3. mixed prompt/library

Success criteria:

- Fourier-only has best support recovery and lowest variance across seeds.
- mixed library may match error but with extra terms.
- generic library likely has higher parse/validation failures.

## Experiment family D: prompt-information ablation

### H-D1: giving PDE structure helps, giving ground-truth forcing leaks

The useful prompt should reveal the PDE structure but not the actual forcing formula.

Prompt variants:

1. minimal: data columns and task only
2. PDE-aware: PDE form + alpha/beta/gamma + boundary form
3. PDE-aware + basis hint: says forcing may be represented by trigonometric terms, without coefficients or max harmonic
4. forbidden/leakage control: includes exact forcing expression only as a sanity upper bound, not as a valid benchmark condition

Success criteria:

- Variant 2 or 3 should outperform minimal.
- Variant 4 should be excluded from benchmark scores and used only to verify parser/evaluator behavior.

## Experiment family E: noise/robustness

### H-E1: recovered forcing remains stable under mild synthetic noise

After adapter correctness is proven, inject controlled noise into `u_t` or into recovered `f_hat` to test robustness.

Noise levels:

- `0`, `1e-6`, `1e-5`, `1e-4`, `1e-3` relative noise

Success criteria:

- Fourier baseline degrades smoothly.
- LLM/SR term support remains stable up to a small noise threshold.
- failure modes are recorded as wrong support, extra terms, coefficient drift, or parser failure.

## Experiment family F: boundary and split sensitivity

### H-F1: boundary points are less reliable than interior points

Robin boundary handling can make edge derivatives more delicate, so excluding boundaries should improve stability.

Compare:

1. strict interior only: indices `1:-1`
2. interior with edge bands weighted normally
3. all points including boundaries
4. edge-only validation

Success criteria:

- interior-only training gives best dense validation.
- all-point training is not better unless boundary derivatives are equally stable.

## Experiment family G: time-window sensitivity

### H-G1: time selection should not matter much for this time-independent forcing

Since forcing is spatial only, using early, middle, late, or all saved time rows to recover `f_hat(x)` should produce the same expression.

Compare:

- early rows
- middle rows
- late rows
- all rows averaged

Success criteria:

- recovered `f_hat` curves agree within numerical tolerance.
- LLM/SR output is insensitive to the selected time window after adapter averaging.

## Recommended first batch

Run these first because they isolate failure causes cheaply:

1. H-A1 adapter/data-recovery sanity.
2. H-C1 Fourier positive-control baseline.
3. H-B1 sample-efficiency sweep with Fourier baseline.
4. H-D1 prompt ablation only after baseline passes.
5. H-E1/H-F1/H-G1 robustness sweeps after the core path is stable.

## Reporting table template

| experiment | variant | train points | prompt type | basis/library | dense NMSE | support match | coefficient error | leakage check | status |
|---|---:|---:|---|---|---:|---|---:|---|---|
| A1 | adapter | all/interior | none | direct recovery | | | | pass/fail | |
| C1 | fourier-k8 | 99 | none | Fourier k<=8 | | | | pass/fail | |
| B1 | sample sweep | 16..199 | none | Fourier k<=8 | | | | pass/fail | |
| D1 | prompt ablation | 99 | minimal/PDE/basis | LLM/SR | | | | pass/fail | |
