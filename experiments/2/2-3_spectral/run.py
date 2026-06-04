"""Experiment 2-3: spectral/Galerkin Fourier recovery by problem name.

Run:
    python run.py --problem ID_02
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_utils import (  # noqa: E402
    chdir_project_root,
    coeff_names,
    compute_ood_nmse_heat_only,
    experiment_output_path,
    fourier_basis,
    gt_fourier_coeffs,
    gt_g_from_meta,
    load_problem_meta,
    parse_problem_arg,
    pde_params_from_meta,
)

chdir_project_root()
from data_loader import load_raw_grids  # noqa: E402

KMAX = 4


def f_from_coeffs(coeffs, xs):
    return fourier_basis(xs, KMAX) @ coeffs


def boundary_values(xs, U, g=None):
    dx = float(np.mean(np.diff(xs)))
    u0 = U[:, 0]
    u1 = U[:, -1]
    if g is None:
        ux0 = (-3.0 * U[:, 0] + 4.0 * U[:, 1] - U[:, 2]) / (2.0 * dx)
        ux1 = (3.0 * U[:, -1] - 4.0 * U[:, -2] + U[:, -3]) / (2.0 * dx)
    else:
        ux0 = g - u0
        ux1 = g - u1
    return u0, u1, ux0, ux1


def modal_time_derivative(mode_values, dt, kind):
    if kind == "wave":
        return (mode_values[2:] - 2.0 * mode_values[1:-1] + mode_values[:-2]) / (dt * dt)
    return (mode_values[2:] - mode_values[:-2]) / (2.0 * dt)


def spectral_recover(ts, xs, U, params, bc_correct=False, g=None):
    n_t = U.shape[0]
    dt = float(np.mean(np.diff(ts)))
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    kind = str(params["equation_kind"])

    U_modes = np.zeros((KMAX, n_t))
    V_modes = np.zeros((KMAX, n_t))
    for k in range(1, KMAX + 1):
        sin_basis = np.sin(k * np.pi * xs)
        cos_basis = np.cos(k * np.pi * xs)
        U_modes[k - 1] = 2.0 * np.trapezoid(U * sin_basis[None, :], xs, axis=1)
        V_modes[k - 1] = 2.0 * np.trapezoid(U * cos_basis[None, :], xs, axis=1)

    u0, u1, ux0, ux1 = boundary_values(xs, U, g=g)
    coeffs = np.zeros(2 * KMAX)

    for k in range(1, KMAX + 1):
        kpi = k * np.pi
        lam_k = kpi ** 2
        Uk = U_modes[k - 1]
        Vk = V_modes[k - 1]

        if bc_correct:
            sign = (-1.0) ** k
            Ssin = 2.0 * (-(u1 * kpi * sign - u0 * kpi))
            Scos = 2.0 * (ux1 * sign - ux0)
        else:
            Ssin = np.zeros(n_t)
            Scos = np.zeros(n_t)

        dUk = modal_time_derivative(Uk, dt, kind)
        dVk = modal_time_derivative(Vk, dt, kind)
        Uk_in = Uk[1:-1]
        Vk_in = Vk[1:-1]
        Ssin_in = Ssin[1:-1]
        Scos_in = Scos[1:-1]

        f_sin_t = (dUk - alpha * Ssin_in + alpha * lam_k * Uk_in - beta * Uk_in) / gamma
        f_cos_t = (dVk - alpha * Scos_in + alpha * lam_k * Vk_in - beta * Vk_in) / gamma
        coeffs[2 * (k - 1)] = float(np.mean(f_sin_t))
        coeffs[2 * (k - 1) + 1] = float(np.mean(f_cos_t))

    return coeffs


def estimate_g(xs, U, params):
    dx = float(np.mean(np.diff(xs)))
    s = float(params["s"])
    lam = float(params["lam"])
    ux_left = (-3.0 * U[:, 0] + 4.0 * U[:, 1] - U[:, 2]) / (2.0 * dx)
    ux_right = (3.0 * U[:, -1] - 4.0 * U[:, -2] + U[:, -3]) / (2.0 * dx)
    g_left = s * ux_left + lam * U[:, 0]
    g_right = s * ux_right + lam * U[:, -1]
    return float(0.5 * (g_left[1:].mean() + g_right[1:].mean())), float(g_left[1:].mean()), float(g_right[1:].mean())


def main():
    args = parse_problem_arg("Experiment 2-3 spectral/Galerkin Fourier recovery")
    problem = args.problem
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    gt = gt_fourier_coeffs(meta)
    gt_g = gt_g_from_meta(meta)

    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]
    g_est, g_left, g_right = estimate_g(xs, U, params)

    coeffs_naive = spectral_recover(ts, xs, U, params, bc_correct=False)
    coeffs_corr = spectral_recover(ts, xs, U, params, bc_correct=True, g=g_est)
    rms_naive = float(np.sqrt(np.mean((coeffs_naive - gt) ** 2)))
    rms_corr = float(np.sqrt(np.mean((coeffs_corr - gt) ** 2)))

    coeffs = coeffs_corr
    f_values_ood = f_from_coeffs(coeffs, raw["ood"][1])
    nmse = compute_ood_nmse_heat_only(f_values_ood, g_est, raw["ood"], params)

    print(f"=== Experiment 2-3 spectral / Galerkin ({problem}, {params['equation_kind']}) ===")
    print(f"{'mode':>6} {'naive':>12} {'BC-corr':>12} {'GT':>10} {'|corr-GT|':>10}")
    for i, lab in enumerate(coeff_names()):
        print(f"{lab:>6} {coeffs_naive[i]:12.5f} {coeffs_corr[i]:12.5f} {gt[i]:10.4f} {abs(coeffs_corr[i] - gt[i]):10.5f}")
    print(f"\ncoeff_rms naive    = {rms_naive:.6f}")
    print(f"coeff_rms BC-corr  = {rms_corr:.6f}   <-- primary")
    print(f"g (estimate)       = {g_est:.6f}  (GT {gt_g}) [left {g_left:.5f}, right {g_right:.5f}]")
    print(f"nmse_ood (corr)    = {nmse.get('nmse_ood')}")
    print(f"nmse_final_t       = {nmse.get('nmse_final_t')}")
    if nmse.get("note"):
        print(nmse["note"])

    result = {
        "problem": problem,
        "equation_kind": params["equation_kind"],
        "recovered_coeffs": [float(c) for c in coeffs],
        "recovered_coeffs_naive": [float(c) for c in coeffs_naive],
        "coeff_rms": rms_corr,
        "coeff_rms_naive": rms_naive,
        "g": g_est,
        "gt_g": gt_g,
        "nmse_ood": nmse.get("nmse_ood"),
        "nmse_final_t": nmse.get("nmse_final_t"),
    }
    out_path = experiment_output_path(__file__, f"result_{problem}.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {out_path}")
    print("\nRESULT_JSON " + json.dumps(result))
    return result


if __name__ == "__main__":
    main()
