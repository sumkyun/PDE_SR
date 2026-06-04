"""Experiment 2-2: weak-form Fourier recovery for any standardized problem CSV.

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
    time_derivative_field,
)

chdir_project_root()
from data_loader import load_raw_grids  # noqa: E402


def ux_left(u_row, dx):
    return (-3.0 * u_row[0] + 4.0 * u_row[1] - u_row[2]) / (2.0 * dx)


def ux_right(u_row, dx):
    return (3.0 * u_row[-1] - 4.0 * u_row[-2] + u_row[-3]) / (2.0 * dx)


def recover_coeffs(ts, xs, U, params):
    dx = float(xs[1] - xs[0])
    dt = float(ts[1] - ts[0])
    alpha = float(params["alpha"])
    beta = float(params["beta"])
    gamma = float(params["gamma"])
    s = float(params["s"])
    lam = float(params["lam"])

    time_term = time_derivative_field(U, dt, str(params["equation_kind"]))
    Uint = U[1:-1, :]
    n_int = Uint.shape[0]

    basis = []
    for k in range(1, 5):
        kp = k * np.pi
        sgn = (-1.0) ** k
        basis.append(("sin", k, np.sin(kp * xs), sgn))
        basis.append(("cos", k, np.cos(kp * xs), sgn))

    gram = np.zeros((8, 8))
    for a in range(8):
        for b in range(8):
            gram[a, b] = np.trapezoid(basis[a][2] * basis[b][2], xs)

    rhs = np.zeros(8)
    for i in range(n_int):
        u_row = Uint[i]
        time_row = time_term[i]
        uxl = ux_left(u_row, dx)
        uxr = ux_right(u_row, dx)
        for ib, (kind, k, phi, sgn) in enumerate(basis):
            kp = k * np.pi
            int_time_phi = np.trapezoid(time_row * phi, xs)
            int_u_phi = np.trapezoid(u_row * phi, xs)
            if kind == "sin":
                bnd = kp * u_row[0] - kp * sgn * u_row[-1]
            else:
                bnd = sgn * uxr - uxl
            int_uxx_phi = bnd - (kp ** 2) * int_u_phi
            rhs[ib] += (int_time_phi - alpha * int_uxx_phi - beta * int_u_phi) / gamma
    rhs /= n_int

    coeffs = np.linalg.solve(gram, rhs)
    coeffs_naive = 2.0 * rhs

    g_vals = []
    for u_row in Uint:
        g_vals.append(s * ux_left(u_row, dx) + lam * u_row[0])
        g_vals.append(s * ux_right(u_row, dx) + lam * u_row[-1])
    return coeffs, coeffs_naive, float(np.mean(g_vals))


def main():
    args = parse_problem_arg("Experiment 2-2 weak-form Fourier recovery")
    problem = args.problem
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    gt = gt_fourier_coeffs(meta)
    gt_g = gt_g_from_meta(meta)

    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]
    coeffs, coeffs_naive, g_est = recover_coeffs(ts, xs, U, params)
    coeff_rms = float(np.sqrt(np.mean((coeffs - gt) ** 2)))
    rms_naive = float(np.sqrt(np.mean((coeffs_naive - gt) ** 2)))

    f_vals = fourier_basis(raw["ood"][1]) @ coeffs
    out = compute_ood_nmse_heat_only(f_vals, g_est, raw["ood"], params)

    print("=" * 72)
    print(f"Experiment 2-2: weak-form Fourier recovery ({problem}, {params['equation_kind']})")
    print("=" * 72)
    print(f"{'mode':>6} {'Gram(prim)':>12} {'2*r(naive)':>12} {'GT':>10} {'abs_err':>10}")
    for lab, rc, rn, gtv in zip(coeff_names(), coeffs, coeffs_naive, gt):
        print(f"{lab:>6} {rc:12.5f} {rn:12.5f} {gtv:10.4f} {abs(rc-gtv):10.5f}")
    print(f"coeff_rms (Gram, primary) = {coeff_rms:.6f}")
    print(f"coeff_rms (2*r, naive)    = {rms_naive:.6f}")
    print(f"recovered g   = {g_est:.6f}   (GT g = {gt_g})")
    print(f"nmse_ood      = {out.get('nmse_ood')}")
    print(f"nmse_final_t  = {out.get('nmse_final_t')}")
    if out.get("note"):
        print(out["note"])

    result = {
        "problem": problem,
        "equation_kind": params["equation_kind"],
        "recovered_coeffs": coeffs.tolist(),
        "recovered_coeffs_naive": coeffs_naive.tolist(),
        "coeff_rms": coeff_rms,
        "coeff_rms_naive": rms_naive,
        "g": g_est,
        "gt_g": gt_g,
        "nmse_ood": out.get("nmse_ood"),
        "nmse_final_t": out.get("nmse_final_t"),
    }
    out_path = experiment_output_path(__file__, f"result_{problem}.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"wrote {out_path}")
    print("RESULT_JSON=" + json.dumps(result))
    return result


if __name__ == "__main__":
    main()
