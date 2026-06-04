"""Experiment 2-4: smooth-then-differentiate Fourier recovery.

Run:
    python run.py --problem ID_02
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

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


def smooth_field(U, sw, sp, tw, tp):
    Us = U
    if sw:
        Us = savgol_filter(Us, window_length=sw, polyorder=sp, axis=1, mode="interp")
    if tw:
        Us = savgol_filter(Us, window_length=tw, polyorder=tp, axis=0, mode="interp")
    return Us


def time_derivative_grid(Us, dt, kind):
    first = np.gradient(Us, dt, axis=0, edge_order=2)
    if kind == "wave":
        return np.gradient(first, dt, axis=0, edge_order=2)
    return first


def second_diff_space(A, h):
    d2 = np.empty_like(A)
    d2[:, 1:-1] = (A[:, 2:] - 2.0 * A[:, 1:-1] + A[:, :-2]) / (h * h)
    d2[:, 0] = (2 * A[:, 0] - 5 * A[:, 1] + 4 * A[:, 2] - A[:, 3]) / (h * h)
    d2[:, -1] = (2 * A[:, -1] - 5 * A[:, -2] + 4 * A[:, -3] - A[:, -4]) / (h * h)
    return d2


def estimate_g(Us, xs, params):
    dx = float(xs[1] - xs[0])
    s = float(params["s"])
    lam = float(params["lam"])
    ux_left = (-3 * Us[:, 0] + 4 * Us[:, 1] - Us[:, 2]) / (2 * dx)
    ux_right = (3 * Us[:, -1] - 4 * Us[:, -2] + Us[:, -3]) / (2 * dx)
    return float(np.concatenate([s * ux_left + lam * Us[:, 0], s * ux_right + lam * Us[:, -1]]).mean())


def recover_coeffs(U, ts, xs, params, sw, sp, tw, tp, edge_drop=1, t_lo=0.1, t_hi=0.9):
    dx = float(xs[1] - xs[0])
    dt = float(ts[1] - ts[0])
    Us = smooth_field(U, sw, sp, tw, tp)
    time_term = time_derivative_grid(Us, dt, str(params["equation_kind"]))
    u_xx = second_diff_space(Us, dx)
    F = (
        time_term
        - float(params["alpha"]) * u_xx
        - float(params["beta"]) * Us
    ) / float(params["gamma"])
    mask = (ts >= t_lo) & (ts <= t_hi)
    f_target = F[mask].mean(axis=0)
    B = fourier_basis(xs)
    sel = slice(edge_drop, -edge_drop) if edge_drop > 0 else slice(None)
    coeffs, *_ = np.linalg.lstsq(B[sel], f_target[sel], rcond=None)
    return coeffs, estimate_g(Us, xs, params)


def main():
    args = parse_problem_arg("Experiment 2-4 smooth-then-differentiate")
    problem = args.problem
    meta = load_problem_meta(problem)
    params = pde_params_from_meta(meta)
    gt = gt_fourier_coeffs(meta)
    gt_g = gt_g_from_meta(meta)

    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]

    sp = tp = 3
    space_windows = [None, 7, 9, 11, 13]
    time_windows = [None, 7, 9, 11, 15]
    edge_drops = [1, 2, 3]

    results = []
    for sw in space_windows:
        for tw in time_windows:
            for ed in edge_drops:
                coeffs, g_hat = recover_coeffs(U, ts, xs, params, sw, sp, tw, tp, edge_drop=ed)
                rms = float(np.sqrt(np.mean((coeffs - gt) ** 2)))
                results.append((rms, sw, tw, ed, coeffs, g_hat))
    results.sort(key=lambda r: r[0])
    best_rms, best_sw, best_tw, best_ed, best_coeffs, best_g = results[0]

    print(f"=== Experiment 2-4 smoothing ({problem}, {params['equation_kind']}) ===")
    print(f"{'rms':>8} {'space_w':>8} {'time_w':>8} {'edge':>5}  g_hat")
    for rms, sw, tw, ed, _, g_hat in results[:15]:
        print(f"{rms:8.4f} {str(sw):>8} {str(tw):>8} {ed:>5}  {g_hat:.5f}")
    print(f"\nBEST space_window={best_sw} time_window={best_tw} edge_drop={best_ed} poly={sp}")
    for nm, c, gtv in zip(coeff_names(), best_coeffs, gt):
        print(f"{nm:>6} {c:12.4f} {gtv:8.4f}")
    print(f"coeff_rms = {best_rms:.6f}")
    print(f"g_hat     = {best_g:.6f}  (GT {gt_g})")

    f_ood = fourier_basis(raw["ood"][1]) @ best_coeffs
    out = compute_ood_nmse_heat_only(f_ood, best_g, raw["ood"], params)
    print(f"nmse_ood     = {out.get('nmse_ood')}")
    print(f"nmse_final_t = {out.get('nmse_final_t')}")
    if out.get("note"):
        print(out["note"])

    summary = {
        "problem": problem,
        "equation_kind": params["equation_kind"],
        "best_space_window": best_sw,
        "best_time_window": best_tw,
        "best_edge_drop": best_ed,
        "polyorder": sp,
        "recovered_coeffs": [float(c) for c in best_coeffs],
        "gt_coeffs": [float(c) for c in gt],
        "coeff_rms": best_rms,
        "g_hat": best_g,
        "gt_g": gt_g,
        "nmse_ood": out.get("nmse_ood"),
        "nmse_final_t": out.get("nmse_final_t"),
        "sweep": [
            {"coeff_rms": r[0], "space_window": r[1], "time_window": r[2], "edge_drop": r[3], "g_hat": r[5]}
            for r in results
        ],
    }
    out_path = experiment_output_path(__file__, f"summary_{problem}.json")
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nwrote {out_path}")
    return summary


if __name__ == "__main__":
    main()
