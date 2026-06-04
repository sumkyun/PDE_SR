# Experiment 2-1: Fourier baseline

## Hypothesis
If we fit the recovered forcing in the CORRECT 8-mode Fourier basis (no junk
x0/constant terms), the coefficient error should drop versus 1차 even though the
finite-difference target is still noisy — this is the "right basis, current
noise" reference.

## Method summary
- PDE known: `u_t = alpha*u_xx + beta*u + gamma*f(x)`, Robin BC `s*u_x + lam*u = g`
  (alpha=0.01, beta=0.03, gamma=0.02, s=1, lam=1) on the in-dist grid (101x101, dt=dx=0.01).
- Build forcing target per interior column j:
  `f_j = mean_i (u_t - alpha*u_xx - beta*u)/gamma`, with central differences
  `u_t=(U[i+1]-U[i-1])/(2 dt)`, `u_xx=(U[:,j+1]-2U[:,j]+U[:,j-1])/dx^2`,
  averaged over interior times i (1..Nt-2) and taken on interior columns j (1..Nx-2).
- Fit ONLY the 8 modes `{sin(k*pi*x), cos(k*pi*x), k=1..4}` to `(xs_interior, f_j)`
  via `numpy.linalg.lstsq` (no extra basis functions, so no junk terms possible).
- g = mean over interior times of `0.5*(g_left + g_right)`, with
  `g_left = s*u_x(0)+lam*u(0)`, `g_right = s*u_x(L)+lam*u(L)`, and `u_x` from
  2nd-order one-sided differences at each end.
- OOD score: evaluate recovered f on the OOD xs grid, forward-solve with py-pde
  via `eval_report.compute_ood_nmse`.

## Recovered vs ground-truth coefficients
Order: [sin1, cos1, sin2, cos2, sin3, cos3, sin4, cos4]

| mode | recovered | GT    | abs err |
|------|-----------|-------|---------|
| sin1 |  0.45800  |  0.6  | 0.14200 |
| cos1 |  1.16956  |  1.4  | 0.23044 |
| sin2 |  1.57398  |  1.4  | 0.17398 |
| cos2 | -0.57220  | -0.2  | 0.37220 |
| sin3 | -0.48726  | -0.9  | 0.41274 |
| cos3 |  2.65796  |  2.5  | 0.15796 |
| sin4 | -1.18261  | -1.2  | 0.01739 |
| cos4 | -0.51485  | -0.7  | 0.18515 |

- **coeff_rms = 0.242889** (over the 8 coeffs)
- **recovered g = 1.390753** (GT g = 1.43526, abs err 0.0445)
- **nmse_ood = 8.632e-05**
- **nmse_final_t = 8.376e-05**

## Conclusion
Yes — fitting in the correct Fourier basis recovers the TRUE modes far better
than 1차. Every recovered coefficient has the correct sign and is within ~0.4 of
ground truth, with no spurious x0/constant junk terms (impossible by construction
here). coeff_rms = 0.243 sits at/below the ~0.4 reference expectation. The
dominant errors are on the lower-magnitude / lower-frequency cosine and odd-sine
modes (cos2, sin3), consistent with finite-difference noise in the f target
rather than basis misspecification. The OOD u-NMSE (~8.6e-5) is tiny, but per the
1차 lesson that alone does NOT certify f; the coeff_rms confirms the modes are
genuinely close. This baseline is the reference to beat: further gains should
come from denoising the f target (e.g. smoothing / regularization), not from
changing the basis.
