"""Experiment 2-1: Fourier baseline for any standardized problem CSV.

Run:
    python run.py --problem ID_02

The script reads ``data/json/<problem>.json`` for PDE constants/ground truth and
``data/2D/<problem>.csv`` for the labelled raw grid.  The only dataset selector
is the problem name.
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
    recover_pointwise_forcing,
)

chdir_project_root()
from data_loader import load_raw_grids  # noqa: E402


def estimate_g(xs, U, params):
    dx = float(xs[1] - xs[0])
    s = float(params["s"])
    lam = float(params["lam"])
    ux_left = (-3.0 * U[:, 0] + 4.0 * U[:, 1] - U[:, 2]) / (2.0 * dx)
    ux_right = (3.0 * U[:, -1] - 4.0 * U[:, -2] + U[:, -3]) / (2.0 * dx)
    g_left = s * ux_left + lam * U[:, 0]
    g_right = s * ux_right + lam * U[:, -1]
    return float(0.5 * (g_left[1:-1].mean() + g_right[1:-1].mean()))


def main():
    args = parse_problem_arg("Experiment 2-1 Fourier baseline")
    problem = args.problem
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    gt_coeffs = gt_fourier_coeffs(meta)
    gt_g = gt_g_from_meta(meta)

    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]

    xs_interior, f_j = recover_pointwise_forcing(U, ts, xs, params)
    coeffs, *_ = np.linalg.lstsq(fourier_basis(xs_interior), f_j, rcond=None)
    coeff_rms = float(np.sqrt(np.mean((coeffs - gt_coeffs) ** 2)))
    g_rec = estimate_g(xs, U, params)

    f_values_ood = fourier_basis(raw["ood"][1]) @ coeffs
    out = compute_ood_nmse_heat_only(f_values_ood, g_rec, raw["ood"], params)

    print(f"=== Experiment 2-1: Fourier baseline ({problem}) ===")
    print(f"equation_kind={params['equation_kind']} grid={U.shape}")
    print(f"{'mode':>6} {'recovered':>12} {'GT':>10} {'abs_err':>10}")
    for nm, rc, gt in zip(coeff_names(), coeffs, gt_coeffs):
        print(f"{nm:>6} {rc:12.5f} {gt:10.4f} {abs(rc - gt):10.5f}")
    print(f"\ncoeff_rms     = {coeff_rms:.6f}")
    print(f"recovered g   = {g_rec:.6f}  (GT g = {gt_g})")
    print(f"nmse_ood      = {out.get('nmse_ood')}")
    print(f"nmse_final_t  = {out.get('nmse_final_t')}")
    if out.get("note"):
        print(out["note"])

    result = {
        "name": "2-1_fourier_baseline",
        "problem": problem,
        "equation_kind": params["equation_kind"],
        "recovered_coeffs": [float(c) for c in coeffs],
        "gt_coeffs": [float(c) for c in gt_coeffs],
        "coeff_rms": coeff_rms,
        "g": g_rec,
        "gt_g": gt_g,
        "nmse_ood": out.get("nmse_ood"),
        "nmse_final_t": out.get("nmse_final_t"),
        "ran_ok": True,
    }

    out_path = experiment_output_path(__file__, f"result_{problem}.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nwrote {out_path}")
    return result


if __name__ == "__main__":
    main()
