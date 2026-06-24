"""
Experiment 2-5: high-precision (float64) self-consistency / precision test.

Hypothesis: the released raw grids were stored at ~3 significant figures, which
caps the achievable forcing-coefficient accuracy. If we regenerate the data at
full float64 precision using the EXACT py-pde recipe and then run the SAME
recovery (central-diff + time-avg + 8-Fourier LSQ as 2-1), coeff_rms should drop
dramatically toward ~0, proving the 3-sig-fig storage was the dominant limiter.

Pipeline:
  1. Regenerate a CLEAN float64 in-dist grid via py-pde, copying the recipe of
     gen_data/test_06_01_heat_1D_backup.py exactly (CartesianGrid [[0,1]],[101];
     PDE "0.01*laplace(u)+0.03*u+0.02*ff"; mixed Robin BC value=-1/const=-g (x-)
     and value=1/const=g (x+), g=1.43526; ff=GT forcing; IC from random_ic_robin
     with a FIXED seed; dt=1e-4; tracker save 0.01; t_range=1.0). Save to
     highprec.npz (NOT to data/2D, NOT rounded).
  2. Recover f from this clean grid: central differences in x for u_xx, central
     differences in t for u_t, average over interior time slices, then
     gamma*f(x) = u_t - alpha*u_xx - beta*u  ->  f(x), and fit f to the 8 Fourier
     modes [sin1,cos1,sin2,cos2,sin3,cos3,sin4,cos4] by least squares.
  3. Report recovered coeffs vs GT, coeff_rms, recovered g, and OOD NMSE.
"""

import os
import sys
from pathlib import Path

import numpy as np

import pde
from pde import CartesianGrid, ScalarField, PDE, MemoryStorage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_utils import (
    chdir_project_root,
    eval_forcing_expr,
    fourier_basis,
    gt_fourier_coeffs,
    gt_g_from_meta,
    load_problem_meta,
    parse_problem_arg,
    pde_params_from_meta,
)

chdir_project_root()
from data_loader import load_raw_grids
import eval_report

ARGS = parse_problem_arg("Experiment 2-5 high-precision heat self-consistency")
PROBLEM = ARGS.problem
META = load_problem_meta(PROBLEM)
PDE_PARAMS_META = pde_params_from_meta(META)
if PDE_PARAMS_META["equation_kind"] != "heat":
    raise SystemExit("2-5 high-precision regeneration is heat/diffusion-only; use 2-1..2-4 for wave residual recovery.")

HERE = str(Path(__file__).resolve().parent)

# -------------------------------
# Parameters from metadata
# -------------------------------
L = float((META.get("time_domain") or {}).get("L", 1.0))
Nx = 101
x = np.linspace(0, L, Nx)
alpha = float(PDE_PARAMS_META["alpha"])
beta = float(PDE_PARAMS_META["beta"])
gamma = float(PDE_PARAMS_META["gamma"])
G = gt_g_from_meta(META)
t_end = float((META.get("time_domain") or {}).get("t_end", 1.0))
dt = 1e-4
save_interval = 0.01
IC_SEED = 12345

GT_COEFFS = gt_fourier_coeffs(META)


# -------------------------------
# IC generator (EXACT copy of random_ic_robin from the backup recipe)
# -------------------------------
def random_ic_robin(x, lambda_left=1.0, lambda_right=1.0, g_left=0.0, g_right=0.0,
                    mean=0.0, n_modes=15, amp=0.3, seed=None,
                    s_left=1.0, s_right=1.0):
    rng = np.random.default_rng(seed)
    x0 = x[0]
    Lx = x[-1] - x[0]
    xi = (x - x0) / Lx
    u = mean * np.ones_like(xi)
    ux_left = 0.0
    ux_right = 0.0
    for k in range(1, n_modes + 1):
        coeff = rng.normal(scale=amp / k)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        u += coeff * np.cos(k * np.pi * xi + phase)
        ux_left += coeff * (-(k * np.pi / Lx) * np.sin(phase))
        ux_right += coeff * (-(k * np.pi / Lx) * np.sin(k * np.pi + phase))
    u_left = u[0]
    u_right = u[-1]
    A = np.array([
        [s_left / Lx, 0.0],
        [s_right / Lx + lambda_right, 2.0 * s_right / Lx + lambda_right],
    ])
    b = np.array([
        g_left - (s_left * ux_left + lambda_left * u_left),
        g_right - (s_right * ux_right + lambda_right * u_right),
    ])
    c1, c2 = np.linalg.solve(A, b)
    u += c1 * xi + c2 * xi**2
    return u


def forcing_term(x):
    return eval_forcing_expr(META, x)


def fourier_design(xv):
    return fourier_basis(xv)


# -------------------------------
# 1) Regenerate the CLEAN float64 grid
# -------------------------------
print("[1] Regenerating clean float64 in-dist grid via py-pde ...")
u_ic = random_ic_robin(
    x, lambda_left=1, lambda_right=1,
    g_left=G, g_right=G, s_left=1, s_right=1, seed=IC_SEED,
)
f_gt = forcing_term(x)

grid = CartesianGrid([[0, L]], [Nx])
field = ScalarField(grid, data=u_ic)
f0 = ScalarField(grid, data=f_gt)

bc_left = {"type": "mixed", "value": -1, "const": -G}
bc_right = {"type": "mixed", "value": 1, "const": G}

eq = PDE(
    {"u": f"{alpha} * laplace(u) + {beta} * u + {gamma}*ff"},
    bc={"x-": bc_left, "x+": bc_right},
    consts={"ff": f0},
)

storage = MemoryStorage()
eq.solve(field, t_range=t_end, dt=dt, tracker=storage.tracker(save_interval))

times = np.array(storage.times, dtype=np.float64)
U = np.array(storage.data, dtype=np.float64)   # (n_t, Nx) full float64, NOT rounded
print(f"    storage.data shape = {U.shape}, dtype = {U.dtype}")
print(f"    sample value full precision: U[10,50] = {U[10,50]!r}")

npz_path = os.path.join(HERE, "highprec.npz")
np.savez(npz_path, times=times, x=x, U=U, f_gt=f_gt, g=G)
print(f"    saved -> {npz_path}")


# -------------------------------
# 2) Recover f via central-diff + time-avg + 8-Fourier LSQ
# -------------------------------
print("[2] Recovering f from the clean grid ...")
dx = x[1] - x[0]
# Use uniform dt from the save interval (storage times are evenly spaced).
dt_save = times[1] - times[0]

# Central difference in space for u_xx on interior points (j=1..Nx-2).
# U_xx[i, j] = (U[i, j+1] - 2 U[i, j] + U[i, j-1]) / dx^2
Uxx = (U[:, 2:] - 2.0 * U[:, 1:-1] + U[:, :-2]) / dx**2   # (n_t, Nx-2)

# Central difference in time for u_t on interior time slices (i=1..n_t-2).
# U_t[i] = (U[i+1] - U[i-1]) / (2 dt)
Ut = (U[2:, :] - U[:-2, :]) / (2.0 * dt_save)             # (n_t-2, Nx)

# Align: use interior time slices and interior space points.
# Uxx indexed over all time; take its interior-time rows [1:-1].
Uxx_int = Uxx[1:-1, :]          # (n_t-2, Nx-2)
Ut_int = Ut[:, 1:-1]            # (n_t-2, Nx-2)
U_int = U[1:-1, 1:-1]          # (n_t-2, Nx-2)
x_int = x[1:-1]                 # (Nx-2,)

# Residual giving gamma*f(x) at each (t, x): r = u_t - alpha u_xx - beta u
R = Ut_int - alpha * Uxx_int - beta * U_int   # (n_t-2, Nx-2)

# Time-average over interior time slices -> f(x) estimate (since f is steady).
f_est_int = R.mean(axis=0) / gamma             # (Nx-2,)

# Fit the 8 Fourier modes by least squares on interior x points.
Phi = fourier_design(x_int)                    # (Nx-2, 8)
coeffs, *_ = np.linalg.lstsq(Phi, f_est_int, rcond=None)

coeff_rms = float(np.sqrt(np.mean((coeffs - GT_COEFFS) ** 2)))
print("    recovered coeffs:", np.array2string(coeffs, precision=6))
print("    GT coeffs       :", np.array2string(GT_COEFFS, precision=6))
print(f"    coeff_rms = {coeff_rms:.3e}")

# Recovered g: this is a known/fixed Robin constant; we did not re-fit it, so we
# report the GT value used (the self-consistency test fixes g = 1.43526).
g_rec = G


# -------------------------------
# 3) OOD NMSE using recovered f evaluated on the OOD xs grid
# -------------------------------
print("[3] Computing OOD NMSE with recovered f, g ...")
raw = load_raw_grids(PROBLEM)
xs_ood = raw["ood"][1]
f_ood = fourier_design(xs_ood) @ coeffs        # recovered f on OOD grid

pde_params = PDE_PARAMS_META
out = eval_report.compute_ood_nmse(f_ood, g_rec, raw["ood"], pde_params)
print("    nmse_ood     =", out["nmse_ood"])
print("    nmse_final_t =", out["nmse_final_t"])

# Persist a compact result for results.md authoring.
res_path = os.path.join(HERE, "recovered.npz")
np.savez(res_path, problem=PROBLEM, coeffs=coeffs, gt=GT_COEFFS, coeff_rms=coeff_rms,
         g=g_rec, nmse_ood=out["nmse_ood"], nmse_final_t=out["nmse_final_t"])
print(f"    saved -> {res_path}")

# -------------------------------
# 4) Diagnostic: where does the error come from? Sweep the start time slice.
#    (Full-precision data still gives large coeff_rms -> the limiter is the
#    non-steady-state transient + coarse dt=0.01 time sampling, NOT 3-sig-fig
#    storage. The naive time-average is dominated by early slices with large
#    |u_t| whose central-difference truncation error swamps the tiny gamma*f.)
# -------------------------------
print("[4] Diagnostic: coeff_rms vs starting time slice ...")
n_t = R.shape[0]
diag = []
for start in [0, 20, 40, 60, 80, 90, 95]:
    if start >= n_t:
        continue
    f_s = R[start:].mean(axis=0) / gamma
    c_s, *_ = np.linalg.lstsq(Phi, f_s, rcond=None)
    rms_s = float(np.sqrt(np.mean((c_s - GT_COEFFS) ** 2)))
    diag.append((float(times[1 + start]), rms_s))
    print(f"    start t={times[1 + start]:.2f}  coeff_rms={rms_s:.4f}")

# Final machine-readable summary line.
print("RESULT_JSON " + repr({
    "recovered_coeffs": coeffs.tolist(),
    "problem": PROBLEM,
    "gt_coeffs": GT_COEFFS.tolist(),
    "coeff_rms": coeff_rms,
    "g": g_rec,
    "nmse_ood": out["nmse_ood"],
    "nmse_final_t": out["nmse_final_t"],
    "diag_start_t_vs_rms": diag,
}))
