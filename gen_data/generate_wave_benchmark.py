#!/usr/bin/env python3
"""Generate filtered 1D forced wave-equation benchmark datasets.

Pipeline:
  1. sample many Fourier forcing candidates f(x) and Robin constants g,
  2. solve u_tt = alpha*u_xx + beta*u + gamma*f(x) with Robin BC,
  3. keep only numerically stable / finite-difference-recoverable cases,
  4. write data/json/<P>.json, data/2D/<P>.csv, data/2D/<P>_ood.csv,
  5. optionally write data/sr/<P>/* via preprocess_pde.py helpers.

This intentionally keeps the current project contract: one problem has one
forcing f and one shared boundary constant g (= g_left = g_right).  The current
SR loop fits a single g, so asymmetric g_left/g_right would require downstream
schema changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class Candidate:
    name: str
    seed: int
    family: str
    coeffs: list[float]  # [sin1, cos1, sin2, cos2, ...]
    g: float
    ic_seed: int
    ic_amp: float
    ic_modes: int


@dataclass
class Diagnostics:
    accepted: bool
    reason: str
    f_rms: float
    u_rms_id: float
    u_rms_ood: float
    u_max_abs: float
    growth_ratio: float
    recovery_rms_id: float
    recovery_rel_id: float
    recovery_rms_ood: float
    recovery_rel_ood: float
    g_mean_id: float
    g_left_id: float
    g_right_id: float
    g_avg_abs_err_id: float
    g_side_gap_id: float


def random_ic_robin(
    x: np.ndarray,
    *,
    lambda_left: float = 1.0,
    lambda_right: float = 1.0,
    g_left: float = 0.0,
    g_right: float = 0.0,
    mean: float = 0.0,
    n_modes: int = 15,
    amp: float = 0.3,
    seed: int | None = None,
    s_left: float = 1.0,
    s_right: float = 1.0,
) -> np.ndarray:
    """Generate a random initial displacement satisfying Robin BC at both ends."""
    rng = np.random.default_rng(seed)
    x0 = float(x[0])
    L = float(x[-1] - x[0])
    xi = (x - x0) / L

    u = mean * np.ones_like(xi)
    ux_left = 0.0
    ux_right = 0.0
    for k in range(1, n_modes + 1):
        coeff = rng.normal(scale=amp / k)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        u += coeff * np.cos(k * np.pi * xi + phase)
        ux_left += coeff * (-(k * np.pi / L) * np.sin(phase))
        ux_right += coeff * (-(k * np.pi / L) * np.sin(k * np.pi + phase))

    u_left = float(u[0])
    u_right = float(u[-1])
    A = np.array(
        [
            [s_left / L, 0.0],
            [s_right / L + lambda_right, 2.0 * s_right / L + lambda_right],
        ],
        dtype=float,
    )
    b = np.array(
        [
            g_left - (s_left * ux_left + lambda_left * u_left),
            g_right - (s_right * ux_right + lambda_right * u_right),
        ],
        dtype=float,
    )
    c1, c2 = np.linalg.solve(A, b)
    u += c1 * xi + c2 * xi**2
    return u


def apply_robin(u: np.ndarray, dx: float, *, s_left: float, s_right: float,
                lambda_left: float, lambda_right: float,
                g_left: float, g_right: float) -> None:
    """Set boundary nodes using 2nd-order one-sided Robin derivatives."""
    u[0] = (
        g_left - s_left * (4.0 * u[1] - u[2]) / (2.0 * dx)
    ) / (lambda_left - 3.0 * s_left / (2.0 * dx))
    u[-1] = (
        g_right - s_right * (-4.0 * u[-2] + u[-3]) / (2.0 * dx)
    ) / (lambda_right + 3.0 * s_right / (2.0 * dx))


def eval_forcing(coeffs: Iterable[float], x: np.ndarray) -> np.ndarray:
    coeffs = list(coeffs)
    f = np.zeros_like(x, dtype=float)
    for idx in range(0, len(coeffs), 2):
        k = idx // 2 + 1
        f += coeffs[idx] * np.sin(k * np.pi * x)
        f += coeffs[idx + 1] * np.cos(k * np.pi * x)
    return f


def forcing_expr(coeffs: Iterable[float]) -> str:
    terms: list[str] = []
    for idx, c in enumerate(coeffs):
        if abs(c) < 1e-12:
            continue
        k = idx // 2 + 1
        fn = "sin" if idx % 2 == 0 else "cos"
        arg = "pi * x" if k == 1 else f"{k} * pi * x"
        terms.append(f"{c:.10g} * {fn}({arg})")
    return " + ".join(terms).replace("+ -", "- ") if terms else "0.0"


def solve_wave(
    *,
    xs: np.ndarray,
    snapshot_dt: float,
    t_end: float,
    dt_solve: float,
    initial_u: np.ndarray,
    initial_velocity: float,
    f_values: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
    g_left: float,
    g_right: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit leapfrog solver; returns (times, U[t, x])."""
    dx = float(xs[1] - xs[0])
    n_snapshots = int(round(t_end / snapshot_dt)) + 1
    nsub = max(1, int(round(snapshot_dt / dt_solve)))
    dt = snapshot_dt / nsub
    dx2 = dx * dx
    source = gamma * np.asarray(f_values, dtype=float)

    def acceleration(u: np.ndarray) -> np.ndarray:
        acc = np.empty_like(u)
        uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx2
        acc[1:-1] = alpha * uxx + beta * u[1:-1] + source[1:-1]
        acc[0] = acc[1]
        acc[-1] = acc[-2]
        return acc

    out = np.empty((n_snapshots, len(xs)), dtype=float)
    u_curr = np.array(initial_u, dtype=float).copy()
    apply_robin(
        u_curr, dx,
        s_left=s_left, s_right=s_right,
        lambda_left=lambda_left, lambda_right=lambda_right,
        g_left=g_left, g_right=g_right,
    )
    out[0] = u_curr

    acc0 = acceleration(u_curr)
    u_next = u_curr.copy()
    u_next[1:-1] = (
        u_curr[1:-1]
        + dt * float(initial_velocity)
        + 0.5 * dt * dt * acc0[1:-1]
    )
    apply_robin(
        u_next, dx,
        s_left=s_left, s_right=s_right,
        lambda_left=lambda_left, lambda_right=lambda_right,
        g_left=g_left, g_right=g_right,
    )
    u_prev, u_curr = u_curr, u_next

    for snap in range(1, n_snapshots):
        for sub in range(nsub):
            if snap == 1 and sub == 0:
                continue
            acc = acceleration(u_curr)
            u_next = u_curr.copy()
            u_next[1:-1] = 2.0 * u_curr[1:-1] - u_prev[1:-1] + dt * dt * acc[1:-1]
            apply_robin(
                u_next, dx,
                s_left=s_left, s_right=s_right,
                lambda_left=lambda_left, lambda_right=lambda_right,
                g_left=g_left, g_right=g_right,
            )
            u_prev, u_curr = u_curr, u_next
        out[snap] = u_curr

    ts = np.linspace(0.0, snapshot_dt * (n_snapshots - 1), n_snapshots)
    return ts, out


def recover_forcing_np(U: np.ndarray, ts: np.ndarray, xs: np.ndarray,
                       *, alpha: float, beta: float, gamma: float) -> tuple[np.ndarray, np.ndarray]:
    dt = float(ts[1] - ts[0])
    dx = float(xs[1] - xs[0])
    j = np.arange(1, U.shape[1] - 1)
    u_tt = (U[2:, :] - 2.0 * U[1:-1, :] + U[:-2, :]) / (dt * dt)
    u_xx = (U[:, j + 1] - 2.0 * U[:, j] + U[:, j - 1]) / (dx * dx)
    f_field = (u_tt[:, j] - alpha * u_xx[1:-1, :] - beta * U[1:-1, :][:, j]) / gamma
    return xs[j], f_field.mean(axis=0)


def boundary_stats(U: np.ndarray, ts: np.ndarray, xs: np.ndarray,
                   *, s_left: float, s_right: float,
                   lambda_left: float, lambda_right: float) -> tuple[float, float, float, float]:
    dx = float(xs[1] - xs[0])
    left = []
    right = []
    for row in U[1:-1]:
        ux_l = (-3.0 * row[0] + 4.0 * row[1] - row[2]) / (2.0 * dx)
        ux_r = (3.0 * row[-1] - 4.0 * row[-2] + row[-3]) / (2.0 * dx)
        left.append(s_left * ux_l + lambda_left * row[0])
        right.append(s_right * ux_r + lambda_right * row[-1])
    left_m = float(np.mean(left))
    right_m = float(np.mean(right))
    mean_m = 0.5 * (left_m + right_m)
    return mean_m, left_m, right_m, abs(left_m - right_m)


def assess_candidate(candidate: Candidate, ts: np.ndarray, xs: np.ndarray, U_ood: np.ndarray,
                     n_id: int, args: argparse.Namespace) -> Diagnostics:
    if not np.all(np.isfinite(U_ood)):
        nan = float("nan")
        return Diagnostics(
            accepted=False,
            reason="nonfinite_solution",
            f_rms=nan,
            u_rms_id=nan,
            u_rms_ood=nan,
            u_max_abs=nan,
            growth_ratio=nan,
            recovery_rms_id=nan,
            recovery_rel_id=nan,
            recovery_rms_ood=nan,
            recovery_rel_ood=nan,
            g_mean_id=nan,
            g_left_id=nan,
            g_right_id=nan,
            g_avg_abs_err_id=nan,
            g_side_gap_id=nan,
        )

    U_id = U_ood[:n_id]
    f_full = eval_forcing(candidate.coeffs, xs)
    f_rms = float(np.sqrt(np.mean(f_full[1:-1] ** 2)))
    u_rms_id = float(np.sqrt(np.mean(U_id ** 2)))
    u_rms_ood = float(np.sqrt(np.mean(U_ood ** 2)))
    u_max_abs = float(np.max(np.abs(U_ood)))
    early = float(np.sqrt(np.mean(U_ood[: max(2, n_id // 4)] ** 2)))
    growth_ratio = u_rms_ood / max(early, 1e-12)

    x_int, f_rec_id = recover_forcing_np(
        U_id, ts[:n_id], xs, alpha=args.alpha, beta=args.beta, gamma=args.gamma
    )
    _, f_rec_ood = recover_forcing_np(
        U_ood, ts, xs, alpha=args.alpha, beta=args.beta, gamma=args.gamma
    )
    f_gt = eval_forcing(candidate.coeffs, x_int)
    rec_rms_id = float(np.sqrt(np.mean((f_rec_id - f_gt) ** 2)))
    rec_rms_ood = float(np.sqrt(np.mean((f_rec_ood - f_gt) ** 2)))
    rec_rel_id = rec_rms_id / max(float(np.sqrt(np.mean(f_gt ** 2))), 1e-12)
    rec_rel_ood = rec_rms_ood / max(float(np.sqrt(np.mean(f_gt ** 2))), 1e-12)

    g_mean, g_left, g_right, g_gap = boundary_stats(
        U_id, ts[:n_id], xs,
        s_left=args.s_left, s_right=args.s_right,
        lambda_left=args.lambda_left, lambda_right=args.lambda_right,
    )
    g_err = abs(g_mean - candidate.g)

    checks = [
        (f_rms >= args.min_f_rms, "forcing_too_small"),
        (u_rms_id >= args.min_u_rms, "solution_too_small"),
        (u_max_abs <= args.max_abs_u, "solution_too_large"),
        (growth_ratio <= args.max_growth_ratio, "growth_ratio_too_large"),
        (rec_rms_id <= args.max_recovery_rms_id, "id_recovery_rms_too_large"),
        (rec_rel_id <= args.max_recovery_rel_id, "id_recovery_rel_too_large"),
        (rec_rms_ood <= args.max_recovery_rms_ood, "ood_recovery_rms_too_large"),
        (g_err <= args.max_g_avg_abs_err, "g_average_error_too_large"),
        (g_gap <= args.max_g_side_gap, "g_left_right_gap_too_large"),
    ]
    accepted = True
    reason = "accepted"
    for ok, why in checks:
        if not ok:
            accepted = False
            reason = why
            break

    return Diagnostics(
        accepted=accepted,
        reason=reason,
        f_rms=f_rms,
        u_rms_id=u_rms_id,
        u_rms_ood=u_rms_ood,
        u_max_abs=u_max_abs,
        growth_ratio=growth_ratio,
        recovery_rms_id=rec_rms_id,
        recovery_rel_id=rec_rel_id,
        recovery_rms_ood=rec_rms_ood,
        recovery_rel_ood=rec_rel_ood,
        g_mean_id=g_mean,
        g_left_id=g_left,
        g_right_id=g_right,
        g_avg_abs_err_id=g_err,
        g_side_gap_id=g_gap,
    )


def sample_candidate(rng: np.random.Generator, name: str, seed: int, kmax: int) -> Candidate:
    families = ["sparse_low", "dense_decay", "two_band", "sign_mixed", "near_id02"]
    family = str(rng.choice(families, p=[0.25, 0.25, 0.20, 0.20, 0.10]))
    coeffs = np.zeros(2 * kmax, dtype=float)

    if family == "near_id02" and kmax >= 4:
        base = np.array([0.6, 1.4, 1.4, -0.2, -0.9, 2.5, -1.2, -0.7], dtype=float)
        coeffs[:8] = base + rng.normal(0.0, 0.35, size=8)
    elif family == "sparse_low":
        for k in range(1, kmax + 1):
            for is_cos in (0, 1):
                if rng.random() < 0.55:
                    coeffs[2 * (k - 1) + is_cos] = rng.normal(0.0, 1.4 / (k ** 0.65))
    elif family == "dense_decay":
        amp = rng.uniform(0.7, 2.4)
        for k in range(1, kmax + 1):
            coeffs[2 * (k - 1)] = rng.normal(0.0, amp / (k ** 0.85))
            coeffs[2 * (k - 1) + 1] = rng.normal(0.0, amp / (k ** 0.85))
    elif family == "two_band":
        ks = rng.choice(np.arange(1, kmax + 1), size=min(2, kmax), replace=False)
        for k in ks:
            coeffs[2 * (k - 1)] = rng.normal(0.0, rng.uniform(0.8, 2.8))
            coeffs[2 * (k - 1) + 1] = rng.normal(0.0, rng.uniform(0.8, 2.8))
    else:  # sign_mixed
        scale = rng.uniform(0.4, 1.9)
        signs = rng.choice([-1.0, 1.0], size=2 * kmax)
        mags = rng.uniform(0.15, 1.0, size=2 * kmax) * scale / np.repeat(np.arange(1, kmax + 1), 2) ** 0.4
        mask = rng.random(2 * kmax) < 0.80
        coeffs = signs * mags * mask

    # Avoid degenerate candidates by injecting one low-frequency term when needed.
    if float(np.sqrt(np.mean(coeffs ** 2))) < 0.15:
        coeffs[int(rng.integers(0, min(4, len(coeffs))))] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.8)

    g = float(rng.uniform(-2.5, 2.5))
    ic_seed = int(rng.integers(1, 2**31 - 1))
    ic_amp = float(rng.uniform(0.08, 0.45))
    ic_modes = int(rng.integers(6, 18))
    return Candidate(name=name, seed=seed, family=family, coeffs=coeffs.tolist(),
                     g=g, ic_seed=ic_seed, ic_amp=ic_amp, ic_modes=ic_modes)


def write_grid_csv(path: Path, ts: np.ndarray, xs: np.ndarray, U: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["t/x"] + [f"{x:.4f}" for x in xs])
        for t, row in zip(ts, U):
            w.writerow([f"{t:.4f}"] + [f"{v:.18e}" for v in row])


def write_meta(path: Path, candidate: Candidate, args: argparse.Namespace, idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    expr = forcing_expr(candidate.coeffs)
    meta = {
        "ode_id": args.pde_id_base + idx,
        "pde_id": args.pde_id_base + idx,
        "name": candidate.name,
        "dimension": 1,
        "category": "Wave Equation",
        "description": (
            "Generated forced 1D wave benchmark with shared Robin boundary "
            "constant g_left=g_right. Initial velocity condition is u_t(x,0)=0."
        ),
        "equation": {"python": [f"u_tt = {args.alpha} * u_xx + {args.beta} * u + {args.gamma} * f"]},
        "parameters": {
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "s_left": args.s_left,
            "s_right": args.s_right,
            "lambda_left": args.lambda_left,
            "lambda_right": args.lambda_right,
            "g_left": candidate.g,
            "g_right": candidate.g,
            "u_t(x,0)": 0.0,
        },
        "f": {"python": expr},
        "forcing_term": {"python": expr},
        "time_domain": {
            "t_start": 0.0,
            "t_end": args.t_id_end,
            "t_ood_end": args.t_ood_end,
            "dt": args.dt_solve,
            "snapshot_dt": args.snapshot_dt,
            "L": args.length,
        },
        "generation": {
            "script": "gen_data/generate_wave_benchmark.py",
            "seed": candidate.seed,
            "family": candidate.family,
            "fourier_kmax": args.kmax,
            "coeff_order": [name for k in range(1, args.kmax + 1) for name in (f"sin{k}", f"cos{k}")],
            "coeffs": candidate.coeffs,
            "ic_seed": candidate.ic_seed,
            "ic_amp": candidate.ic_amp,
            "ic_modes": candidate.ic_modes,
        },
    }
    with path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)


def preprocess_problem(data_root: Path, problem: str) -> None:
    import preprocess_pde

    meta_path = data_root / "json" / f"{problem}.json"
    indist_path = data_root / "2D" / f"{problem}.csv"
    ood_path = data_root / "2D" / f"{problem}_ood.csv"
    out_dir = data_root / "sr" / problem
    with meta_path.open(encoding="utf-8") as fp:
        meta = json.load(fp)
    indist_rows, indist_diag = preprocess_pde.build_rows(str(indist_path), meta)
    ood_rows, ood_diag = preprocess_pde.build_rows(str(ood_path), meta)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_train.csv"), indist_rows)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_test_id.csv"), indist_rows)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_test_ood.csv"), ood_rows)
    boundary = {
        "problem": problem,
        "note": "Generated by generate_wave_benchmark.py; g recovered as a single shared boundary constant.",
        "in_distribution": indist_diag,
        "out_of_distribution": ood_diag,
    }
    with (out_dir / f"{problem}_boundary.json").open("w", encoding="utf-8") as fp:
        json.dump(boundary, fp, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate filtered forced-wave benchmark problems")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--prefix", default="WAVE")
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--candidate-count", type=int, default=200)
    ap.add_argument("--target-count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260604)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--manifest", default="data/wave_benchmark_manifest.json")

    ap.add_argument("--nx", type=int, default=101)
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--snapshot-dt", type=float, default=0.01)
    ap.add_argument("--dt-solve", type=float, default=0.001)
    ap.add_argument("--t-id-end", type=float, default=1.0)
    ap.add_argument("--t-ood-end", type=float, default=10.0)
    ap.add_argument("--kmax", type=int, default=4)

    ap.add_argument("--alpha", type=float, default=0.02)
    ap.add_argument("--beta", type=float, default=-0.03)
    ap.add_argument("--gamma", type=float, default=0.04)
    ap.add_argument("--s-left", type=float, default=1.0)
    ap.add_argument("--s-right", type=float, default=1.0)
    ap.add_argument("--lambda-left", type=float, default=1.0)
    ap.add_argument("--lambda-right", type=float, default=1.0)
    ap.add_argument("--pde-id-base", type=int, default=300000)

    # Acceptance gates. Defaults are intentionally a little stricter than ID_02
    # on residual recovery while still allowing varied wave dynamics.
    ap.add_argument("--min-f-rms", type=float, default=0.20)
    ap.add_argument("--min-u-rms", type=float, default=0.02)
    ap.add_argument("--max-abs-u", type=float, default=25.0)
    ap.add_argument("--max-growth-ratio", type=float, default=12.0)
    ap.add_argument("--max-recovery-rms-id", type=float, default=0.30)
    ap.add_argument("--max-recovery-rel-id", type=float, default=0.20)
    ap.add_argument("--max-recovery-rms-ood", type=float, default=0.35)
    ap.add_argument("--max-g-avg-abs-err", type=float, default=0.25)
    ap.add_argument("--max-g-side-gap", type=float, default=0.55)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    xs = np.linspace(0.0, args.length, args.nx)
    n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
    rng = np.random.default_rng(args.seed)

    accepted: list[dict] = []
    rejected: list[dict] = []
    next_index = args.start_index

    for attempt in range(1, args.candidate_count + 1):
        if len(accepted) >= args.target_count:
            break
        seed = int(rng.integers(1, 2**31 - 1))
        name = f"{args.prefix}_{next_index:03d}"
        next_index += 1
        if not args.overwrite and (data_root / "json" / f"{name}.json").exists():
            continue

        cand_rng = np.random.default_rng(seed)
        candidate = sample_candidate(cand_rng, name, seed, args.kmax)
        f_values = eval_forcing(candidate.coeffs, xs)
        u0 = random_ic_robin(
            xs,
            lambda_left=args.lambda_left,
            lambda_right=args.lambda_right,
            g_left=candidate.g,
            g_right=candidate.g,
            n_modes=candidate.ic_modes,
            amp=candidate.ic_amp,
            seed=candidate.ic_seed,
            s_left=args.s_left,
            s_right=args.s_right,
        )
        ts, U_ood = solve_wave(
            xs=xs,
            snapshot_dt=args.snapshot_dt,
            t_end=args.t_ood_end,
            dt_solve=args.dt_solve,
            initial_u=u0,
            initial_velocity=0.0,
            f_values=f_values,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            s_left=args.s_left,
            s_right=args.s_right,
            lambda_left=args.lambda_left,
            lambda_right=args.lambda_right,
            g_left=candidate.g,
            g_right=candidate.g,
        )
        diag = assess_candidate(candidate, ts, xs, U_ood, n_id, args)
        record = {"candidate": asdict(candidate), "diagnostics": asdict(diag)}
        if not diag.accepted:
            rejected.append(record)
            print(f"[reject] {name} {diag.reason} rec_id={diag.recovery_rms_id:.4g} g_err={diag.g_avg_abs_err_id:.4g}")
            continue

        write_meta(data_root / "json" / f"{name}.json", candidate, args, len(accepted) + args.start_index)
        write_grid_csv(data_root / "2D" / f"{name}.csv", ts[:n_id], xs, U_ood[:n_id])
        write_grid_csv(data_root / "2D" / f"{name}_ood.csv", ts, xs, U_ood)
        if args.preprocess:
            preprocess_problem(data_root, name)
        accepted.append(record)
        print(
            f"[accept] {name} family={candidate.family} g={candidate.g:.3f} "
            f"f_rms={diag.f_rms:.3f} rec_id={diag.recovery_rms_id:.4f} "
            f"g_mean={diag.g_mean_id:.3f} umax={diag.u_max_abs:.3f}"
        )

    manifest = {
        "generator": "gen_data/generate_wave_benchmark.py",
        "config": vars(args),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejected_summary": rejected[: min(100, len(rejected))],
    }
    manifest_path = Path(args.manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, ensure_ascii=False, indent=2)

    print(f"[done] accepted={len(accepted)} rejected={len(rejected)} manifest={manifest_path}")
    if len(accepted) < args.target_count:
        print(
            "[warn] target-count not reached. Increase --candidate-count or relax gates "
            "such as --max-recovery-rms-id/--max-g-avg-abs-err.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
