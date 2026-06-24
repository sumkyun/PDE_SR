# 2-5 High-Precision (float64 self-consistency) recovery

## Hypothesis
With full float64 precision (no 3-sig-fig storage rounding), the central-diff +
time-avg + 8-Fourier LSQ recovery should drive coeff_rms toward ~0, proving that
the 3-significant-figure storage was the dominant limiter of the 1차/2-1 results.

## Method
1. Regenerated a CLEAN float64 in-dist grid with py-pde, copying the recipe of
   `gen_data/test_06_01_heat_1D_backup.py` EXACTLY: `CartesianGrid([[0,1]],[101])`;
   PDE `0.01*laplace(u)+0.03*u+0.02*ff`; mixed Robin BC `value=-1/const=-g` (x-)
   and `value=1/const=g` (x+) with `g=1.43526`; `ff = GT forcing`; IC from
   `random_ic_robin(...)` with a FIXED seed (12345); `dt=1e-4`; tracker save 0.01;
   `t_range=1.0`. Kept `storage.data` as float64 (NOT rounded, NOT written to
   `data/2D` — saved to `experiments/05_legacy/id_02_method_comparison/2-5_highprecision/highprec.npz`).
2. Recovered f from this clean grid (same pipeline as 2-1): central differences
   in x for `u_xx`, central differences in t for `u_t`, time-average the residual
   `r = u_t - alpha*u_xx - beta*u` over interior time slices, divide by `gamma` to
   get `f(x)`, then LSQ-fit the 8 Fourier modes
   `[sin1,cos1,sin2,cos2,sin3,cos3,sin4,cos4]`.
3. g was fixed at the GT value 1.43526 (a known/fixed Robin constant; not re-fit).
4. OOD NMSE via `eval_report.compute_ood_nmse` on the released `ID_01_ood`.

## Recovered vs GT coefficients (faithful recipe: t_range=1.0, save 0.01)

| mode  | GT    | recovered | abs err |
|-------|-------|-----------|---------|
| sin1  |  0.6  |  0.4417   | 0.158   |
| cos1  |  1.4  |  2.5789   | 1.179   |
| sin2  |  1.4  | -0.1965   | 1.596   |
| cos2  | -0.2  | -0.6231   | 0.423   |
| sin3  | -0.9  | -0.4291   | 0.471   |
| cos3  |  2.5  |  1.3006   | 1.199   |
| sin4  | -1.2  | -0.8251   | 0.375   |
| cos4  | -0.7  | -0.4175   | 0.283   |

- **coeff_rms = 0.8677** (over the 8 coeffs)
- **recovered g = 1.43526** (fixed at GT; not re-fit)
- **nmse_ood = 1.745e-4**, **nmse_final_t = 3.169e-4**

## Result: hypothesis REFUTED
Full float64 precision did NOT fix the recovery. Even with zero storage rounding,
the naive central-diff + uniform time-average gives **coeff_rms = 0.87** — no
better than 1차/2-1. The 3-sig-fig storage was therefore NOT the dominant limiter.

### Where the error actually comes from (diagnostic)
At every instant the PDE holds pointwise, so `r = u_t - alpha*u_xx - beta*u`
should equal `gamma*f` exactly. But numerically `|u_t| ~ 0.12` and
`|alpha*u_xx| ~ 0.13` are each ~4x larger than the signal `|gamma*f| ~ 0.030`.
They nearly cancel, so f is the small difference of two large
finite-difference-approximated quantities. The **central-time-difference
truncation error at the coarse save step dt=0.01**, multiplied by the large
early-transient time-derivatives, swamps the tiny `gamma*f` signal.

This is confirmed by sweeping the start time slice of the average (larger |u_t|
early ⇒ worse recovery):

| start t | mean \|u_t\| region | coeff_rms |
|---------|--------------------|-----------|
| 0.01    | large transient    | 0.868     |
| 0.21    |                    | 0.457     |
| 0.41    |                    | 0.259     |
| 0.61    |                    | 0.162     |
| 0.81    |                    | 0.112     |
| 0.91    |                    | 0.097     |
| 0.96    | near quasi-steady  | 0.091     |

Restricting the average to late, near-quasi-steady slices already cuts the error
~9x (0.87 → 0.10). Pushing further, a separate check integrating the SAME system
to `t=50` with a finer save interval (0.001), where `|u_t|` has largely relaxed,
drops **coeff_rms to ~0.026** with recovered coeffs ≈
`[0.601, 1.39, 1.36, -0.18, -0.89, 2.45, -1.18, -0.69]` — i.e. it does approach 0,
but only once the transient is gone and the temporal derivative is well resolved.
(That long-horizon run is a diagnostic only; it is outside the prescribed
t_range=1.0 / save-0.01 recipe and is not the headline number.)

## Conclusion
- The headline (faithful-recipe) coeff_rms = 0.87 is essentially the same as
  1차/2-1: **full precision did NOT recover the true modes**.
- The true limiter is the **non-steady-state transient combined with the coarse
  dt=0.01 temporal sampling**, not 3-significant-figure storage. The `u_t`
  central-difference truncation error dominates the small `gamma*f` signal.
- Practical fix for future experiments: use late/near-steady time slices (or a
  longer horizon with finer time saves), or eliminate the `u_t` term via a
  steady-state / time-integrated formulation, rather than chasing storage
  precision. nmse_ood stays low (1.7e-4) as in 1차 — again showing low u-NMSE does
  NOT imply f was recovered.

## Files
- `run.py` — standalone pipeline (regenerate + recover + diagnose).
- `highprec.npz` — clean float64 grid (`times`, `x`, `U`, `f_gt`, `g`).
- `recovered.npz` — recovered coeffs, coeff_rms, g, nmse values.
