#!/usr/bin/env python3
"""Heat-equation adapter for strict counterfactual benchmark generation.

This module intentionally has no plotting, ``py-pde``, or LLM dependencies.
It provides a side-effect-free explicit finite-difference solve for the
ID_01-style heat PDE

    u_t = alpha*u_xx + beta*u + gamma*f(x)

with the same Robin boundary form used by the existing benchmark metadata.  The
strict generator can call :func:`solve_heat_counterfactual` to obtain both the
forced trajectory and the identical zero-forcing counterfactual needed for
effect-size gates.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
from typing import Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_wave_benchmark import random_ic_robin


@dataclass(frozen=True)
class HeatSolveConfig:
    """Numerical and PDE settings for strict heat benchmark solves.

    Defaults mirror the repo's ID_01 heat data: coefficients
    ``alpha=0.01``, ``beta=0.03``, ``gamma=0.02``, unit Robin coefficients,
    ``t_id_end=1.0``, ``t_ood_end=10.0``, and ``dt_solve=1e-4``.
    """

    nx: int = 101
    length: float = 1.0
    t_id_end: float = 1.0
    t_ood_end: float = 10.0
    snapshot_dt: float = 0.01
    dt_solve: float = 1.0e-4
    alpha: float = 0.01
    beta: float = 0.03
    gamma: float = 0.02
    s_left: float = 1.0
    s_right: float = 1.0
    lambda_left: float = 1.0
    lambda_right: float = 1.0
    g_left: float = 1.43526
    g_right: float = 1.43526
    ic_seed: int | None = None
    ic_modes: int = 15
    ic_amp: float = 0.3
    ic_mean: float = 0.0

    def xs(self) -> np.ndarray:
        """Return the configured spatial grid."""
        if self.nx < 3:
            raise ValueError("nx must be at least 3 for second-order boundaries")
        if self.length <= 0.0:
            raise ValueError("length must be positive")
        return np.linspace(0.0, self.length, self.nx)

    def n_id(self) -> int:
        """Return the number of snapshots in the in-distribution window."""
        return _snapshot_count(self.t_id_end, self.snapshot_dt)

    def validate_time_windows(self) -> None:
        """Ensure the ID window is contained in the OOD solve horizon."""
        if self.t_id_end > self.t_ood_end + 1.0e-12:
            raise ValueError("t_id_end must be less than or equal to t_ood_end")


@dataclass(frozen=True)
class HeatCounterfactual:
    """Forced and zero-forcing heat trajectories sharing one configuration."""

    ts: np.ndarray
    xs: np.ndarray
    u_forced_ood: np.ndarray
    u_zero_ood: np.ndarray
    n_id: int
    config: HeatSolveConfig
    initial_u: np.ndarray

    @property
    def u_forced_id(self) -> np.ndarray:
        """Forced solution restricted to the ID window."""
        return self.u_forced_ood[: self.n_id]

    @property
    def u_zero_id(self) -> np.ndarray:
        """Zero-forcing counterfactual restricted to the ID window."""
        return self.u_zero_ood[: self.n_id]


@dataclass(frozen=True)
class HeatSolveTrace:
    """Heat solve output plus derivatives captured during the solver loop."""

    ts: np.ndarray
    xs: np.ndarray
    U: np.ndarray
    u_t: np.ndarray
    u_xx: np.ndarray
    g_left: np.ndarray
    g_right: np.ndarray


def _snapshot_count(t_end: float, snapshot_dt: float) -> int:
    if snapshot_dt <= 0.0:
        raise ValueError("snapshot_dt must be positive")
    if t_end < 0.0:
        raise ValueError("t_end must be non-negative")
    return int(round(t_end / snapshot_dt)) + 1


def _substep_dt(snapshot_dt: float, dt_solve: float) -> tuple[int, float]:
    if dt_solve <= 0.0:
        raise ValueError("dt_solve must be positive")
    nsub = max(1, int(round(snapshot_dt / dt_solve)))
    return nsub, snapshot_dt / nsub


def _check_explicit_stability(alpha: float, dt: float, dx: float) -> None:
    """Reject heat-solver settings outside the usual explicit diffusion bound."""
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative for the heat adapter")
    courant = alpha * dt / (dx * dx)
    if courant > 0.5 + 1.0e-12:
        raise ValueError(
            "explicit heat solve would be unstable: "
            f"alpha*dt/dx^2={courant:.6g} > 0.5"
        )


def apply_robin_heat(
    u: np.ndarray,
    dx: float,
    *,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
    g_left: float,
    g_right: float,
) -> None:
    """Set boundary nodes using second-order one-sided Robin derivatives."""
    if u.shape[0] < 3:
        raise ValueError("u must have at least 3 spatial nodes")
    u[0] = (
        g_left - s_left * (4.0 * u[1] - u[2]) / (2.0 * dx)
    ) / (lambda_left - 3.0 * s_left / (2.0 * dx))
    u[-1] = (
        g_right - s_right * (-4.0 * u[-2] + u[-3]) / (2.0 * dx)
    ) / (lambda_right + 3.0 * s_right / (2.0 * dx))


BoundaryValue = float | Callable[[float], float]


def _boundary_value(value: BoundaryValue, t: float) -> float:
    """Evaluate a scalar or time-dependent Robin boundary target."""

    return float(value(float(t)) if callable(value) else value)


def _heat_solver_terms(
    u: np.ndarray,
    *,
    dx: float,
    source: np.ndarray,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u_t, u_xx)`` using the same stencil as the heat update."""

    uxx = np.empty_like(u)
    uxx[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
    uxx[0] = uxx[1]
    uxx[-1] = uxx[-2]
    u_t = float(alpha) * uxx + float(beta) * u + source
    return u_t, uxx


def _robin_trace(
    u: np.ndarray,
    *,
    dx: float,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
) -> tuple[float, float]:
    """Return left/right Robin measurements from the current solver state."""

    u_x_left = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * dx)
    u_x_right = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (2.0 * dx)
    return (
        float(s_left) * u_x_left + float(lambda_left) * u[0],
        float(s_right) * u_x_right + float(lambda_right) * u[-1],
    )


def make_heat_initial_condition(
    config: HeatSolveConfig,
    xs: np.ndarray | None = None,
) -> np.ndarray:
    """Generate a Robin-compatible initial condition for a heat solve."""
    grid = config.xs() if xs is None else np.asarray(xs, dtype=float)
    return random_ic_robin(
        grid,
        lambda_left=config.lambda_left,
        lambda_right=config.lambda_right,
        g_left=config.g_left,
        g_right=config.g_right,
        mean=config.ic_mean,
        n_modes=config.ic_modes,
        amp=config.ic_amp,
        seed=config.ic_seed,
        s_left=config.s_left,
        s_right=config.s_right,
    )


def solve_heat(
    *,
    xs: np.ndarray,
    snapshot_dt: float,
    t_end: float,
    dt_solve: float,
    initial_u: np.ndarray,
    f_values: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
    g_left: BoundaryValue,
    g_right: BoundaryValue,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit finite-difference heat solve; returns ``(times, U[t, x])``.

    ``f_values`` are the physical forcing values ``f(x)``.  The solver applies
    ``gamma`` internally so callers can pass zeros for the counterfactual without
    modifying PDE coefficients or boundary/initial data.
    """
    trace = solve_heat_trace(
        xs=xs,
        snapshot_dt=snapshot_dt,
        t_end=t_end,
        dt_solve=dt_solve,
        initial_u=initial_u,
        f_values=f_values,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
        g_left=g_left,
        g_right=g_right,
    )
    return trace.ts, trace.U


def solve_heat_trace(
    *,
    xs: np.ndarray,
    snapshot_dt: float,
    t_end: float,
    dt_solve: float,
    initial_u: np.ndarray,
    f_values: np.ndarray,
    alpha: float,
    beta: float,
    gamma: float,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
    g_left: BoundaryValue,
    g_right: BoundaryValue,
) -> HeatSolveTrace:
    """Explicit heat solve with per-snapshot derivatives captured in-loop."""

    grid = np.asarray(xs, dtype=float)
    ic = np.asarray(initial_u, dtype=float)
    forcing = np.asarray(f_values, dtype=float)
    if grid.ndim != 1 or ic.shape != grid.shape or forcing.shape != grid.shape:
        raise ValueError("xs, initial_u, and f_values must be 1D arrays with the same shape")

    dx = float(grid[1] - grid[0])
    n_snapshots = _snapshot_count(t_end, snapshot_dt)
    nsub, dt = _substep_dt(snapshot_dt, dt_solve)
    _check_explicit_stability(float(alpha), dt, dx)

    source = float(gamma) * forcing
    dx2 = dx * dx
    u = ic.copy()
    out = np.empty((n_snapshots, grid.shape[0]), dtype=float)
    u_t_out = np.empty_like(out)
    u_xx_out = np.empty_like(out)
    g_left_out = np.empty(n_snapshots, dtype=float)
    g_right_out = np.empty(n_snapshots, dtype=float)

    apply_robin_heat(
        u,
        dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
        g_left=_boundary_value(g_left, 0.0),
        g_right=_boundary_value(g_right, 0.0),
    )
    out[0] = u
    u_t_out[0], u_xx_out[0] = _heat_solver_terms(
        u,
        dx=dx,
        source=source,
        alpha=alpha,
        beta=beta,
    )
    g_left_out[0], g_right_out[0] = _robin_trace(
        u,
        dx=dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
    )

    for snap in range(1, n_snapshots):
        for sub in range(nsub):
            t_next = ((snap - 1) * nsub + sub + 1) * dt
            u_new = u.copy()
            uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx2
            u_new[1:-1] = u[1:-1] + dt * (
                float(alpha) * uxx + float(beta) * u[1:-1] + source[1:-1]
            )
            apply_robin_heat(
                u_new,
                dx,
                s_left=s_left,
                s_right=s_right,
                lambda_left=lambda_left,
                lambda_right=lambda_right,
                g_left=_boundary_value(g_left, t_next),
                g_right=_boundary_value(g_right, t_next),
            )
            u = u_new
        out[snap] = u
        u_t_out[snap], u_xx_out[snap] = _heat_solver_terms(
            u,
            dx=dx,
            source=source,
            alpha=alpha,
            beta=beta,
        )
        g_left_out[snap], g_right_out[snap] = _robin_trace(
            u,
            dx=dx,
            s_left=s_left,
            s_right=s_right,
            lambda_left=lambda_left,
            lambda_right=lambda_right,
        )

    ts = np.linspace(0.0, snapshot_dt * (n_snapshots - 1), n_snapshots)
    return HeatSolveTrace(
        ts=ts,
        xs=grid,
        U=out,
        u_t=u_t_out,
        u_xx=u_xx_out,
        g_left=g_left_out,
        g_right=g_right_out,
    )


def solve_heat_counterfactual(
    f_values: np.ndarray,
    config: HeatSolveConfig | None = None,
    *,
    initial_u: np.ndarray | None = None,
    f_scale: float = 1.0,
) -> HeatCounterfactual:
    """Solve forced and zero-forcing heat trajectories for strict gates.

    The two solves share IC, BC, PDE coefficients, grid, time horizon, and
    snapshot cadence.  Only the forcing values differ: ``f_scale * f_values``
    for the forced solve and all zeros for the counterfactual.
    """
    cfg = HeatSolveConfig() if config is None else config
    if not np.isfinite(f_scale) or f_scale <= 0.0:
        raise ValueError("f_scale must be a finite positive number")
    cfg.validate_time_windows()

    xs = cfg.xs()
    forcing = np.asarray(f_values, dtype=float) * float(f_scale)
    if forcing.shape != xs.shape:
        raise ValueError(f"f_values shape {forcing.shape} does not match heat grid {xs.shape}")
    if not np.all(np.isfinite(forcing)):
        raise ValueError("f_values must be finite")

    ic = (
        make_heat_initial_condition(cfg, xs)
        if initial_u is None
        else np.asarray(initial_u, dtype=float)
    )
    if ic.shape != xs.shape:
        raise ValueError(f"initial_u shape {ic.shape} does not match heat grid {xs.shape}")

    solve_kwargs = {
        "xs": xs,
        "snapshot_dt": cfg.snapshot_dt,
        "t_end": cfg.t_ood_end,
        "dt_solve": cfg.dt_solve,
        "initial_u": ic,
        "alpha": cfg.alpha,
        "beta": cfg.beta,
        "gamma": cfg.gamma,
        "s_left": cfg.s_left,
        "s_right": cfg.s_right,
        "lambda_left": cfg.lambda_left,
        "lambda_right": cfg.lambda_right,
        "g_left": cfg.g_left,
        "g_right": cfg.g_right,
    }
    ts_forced, u_forced = solve_heat(f_values=forcing, **solve_kwargs)
    ts_zero, u_zero = solve_heat(f_values=np.zeros_like(forcing), **solve_kwargs)
    if not np.allclose(ts_forced, ts_zero):
        raise RuntimeError("forced and zero heat solves produced different time grids")

    return HeatCounterfactual(
        ts=ts_forced,
        xs=xs,
        u_forced_ood=u_forced,
        u_zero_ood=u_zero,
        n_id=cfg.n_id(),
        config=replace(cfg),
        initial_u=ic.copy(),
    )
