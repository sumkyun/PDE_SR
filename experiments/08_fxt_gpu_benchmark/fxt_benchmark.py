"""GPU/CPU fitter for true ``f(t, x)`` synthetic PDE benchmarks.

The benchmark estimates heat-PDE scalars and the identifiable source
``q(t, x) = gamma * f(t, x)`` from either solver/oracle derivatives or raw
finite differences computed from the observed ``u(t, x)`` grid.

The primary metric is q-NMSE, because ``gamma`` and ``f`` are scale-ambiguous
unless an external normalization fixes one of them.  The fitter uses PyTorch on
CUDA when available, PyTorch on CPU otherwise, and a NumPy fallback only for
local environments where torch is not installed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, TypedDict

import numpy as np


ArrayLike = Any
Array = np.ndarray
PI = math.pi


@dataclass(frozen=True)
class SyntheticTerm:
    """One separable analytic contribution to q(t, x)."""

    coefficient: float
    time: str
    space: str


@dataclass(frozen=True)
class SyntheticCase:
    """A generated benchmark case with analytic fields and metadata."""

    name: str
    ts: Array
    xs: Array
    u: Array
    u_t: Array
    u_x: Array
    u_xx: Array
    q: Array
    f: Array
    alpha: float
    beta: float
    gamma: float
    lam: float
    terms: tuple[SyntheticTerm, ...]
    boundary_g: Array
    metadata: dict[str, Any]


@dataclass(frozen=True)
class FxtDataset:
    """Canonical in-memory schema for a single f(t,x) benchmark case.

    Arrays ``u``, ``q_truth``, ``oracle_time_derivative``, and ``oracle_u_xx``
    may be full-grid ``(nt, nx)`` arrays.  The fitter uses the interior
    ``[1:-1, 1:-1]`` region so raw finite differences and oracle fields align.
    Boundary arrays are full-time ``(nt,)`` unless they already use the interior
    time grid ``(nt - 2,)``.
    """

    name: str
    ts: np.ndarray
    xs: np.ndarray
    u: np.ndarray
    q_truth: np.ndarray
    oracle_time_derivative: np.ndarray
    oracle_u_xx: np.ndarray
    truth: Mapping[str, float]
    equation_kind: str = "heat"
    oracle_ux_left: np.ndarray | None = None
    oracle_ux_right: np.ndarray | None = None
    g_left: np.ndarray | None = None
    g_right: np.ndarray | None = None
    s_left: float = 1.0
    s_right: float = 1.0
    gamma: float | None = None
    source_expression: str | None = None

    def validate(self) -> None:
        _as_1d("ts", self.ts, min_size=3)
        _as_1d("xs", self.xs, min_size=3)
        if self.u.shape != (self.ts.size, self.xs.size):
            raise ValueError(f"u shape {self.u.shape} must be (len(ts), len(xs))")
        if self.equation_kind != "heat":
            raise ValueError("task-2 fitter currently supports heat-style u_t equations")
        _interior_like("q_truth", self.q_truth, self.u.shape)
        _interior_like("oracle_time_derivative", self.oracle_time_derivative, self.u.shape)
        _interior_like("oracle_u_xx", self.oracle_u_xx, self.u.shape)
        for key in ("alpha", "beta"):
            if key not in self.truth:
                raise ValueError(f"truth is missing {key!r}")


class DerivativeFields(TypedDict):
    """Interior derivative fields plus optional boundary derivatives."""

    time_derivative: np.ndarray
    u_xx: np.ndarray
    ux_left: np.ndarray | None
    ux_right: np.ndarray | None


def _as_float_array(name: str, value: ArrayLike) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _as_1d(name: str, value: ArrayLike, *, min_size: int) -> np.ndarray:
    arr = _as_float_array(name, value)
    if arr.ndim != 1 or arr.size < min_size:
        raise ValueError(f"{name} must be 1D with at least {min_size} points")
    return arr


def _uniform_step(name: str, values: np.ndarray) -> float:
    diffs = np.diff(values)
    if np.any(diffs == 0.0):
        raise ValueError(f"{name} contains duplicate grid points")
    step = float(diffs[0])
    if not np.allclose(diffs, step, rtol=1e-5, atol=1e-12):
        raise ValueError(f"{name} grid must be uniform")
    return step


def _interior_like(name: str, arr: np.ndarray, full_shape: tuple[int, int]) -> None:
    if arr.shape not in {full_shape, (full_shape[0] - 2, full_shape[1] - 2)}:
        raise ValueError(
            f"{name} shape {arr.shape} must be full-grid {full_shape} "
            f"or interior {(full_shape[0] - 2, full_shape[1] - 2)}"
        )


def _interior(arr: np.ndarray, full_shape: tuple[int, int]) -> np.ndarray:
    if arr.shape == full_shape:
        return np.asarray(arr[1:-1, 1:-1], dtype=float)
    return np.asarray(arr, dtype=float)


def _interior_time(arr: np.ndarray | None, nt: int) -> np.ndarray | None:
    if arr is None:
        return None
    out = np.asarray(arr, dtype=float)
    if out.shape == (nt,):
        return out[1:-1]
    if out.shape == (nt - 2,):
        return out
    raise ValueError(f"boundary time array shape {out.shape} must be {(nt,)} or {(nt - 2,)}")


def nmse(pred: ArrayLike, truth: ArrayLike) -> float | None:
    pred_arr = np.asarray(pred, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    denom = float(np.sum(truth_arr**2))
    if denom <= 1e-20:
        return None
    return float(np.sum((pred_arr - truth_arr) ** 2) / denom)


def relative_abs_error(pred: float, truth: float) -> float | None:
    truth_abs = abs(float(truth))
    if truth_abs == 0.0:
        return None
    return abs(float(pred) - float(truth)) / truth_abs


def _analytic_demo_fields(ts: np.ndarray, xs: np.ndarray) -> dict[str, np.ndarray]:
    """Analytic heat-style fixture with genuinely time-dependent q(t,x)."""

    t = ts[:, None]
    x = xs[None, :]
    pi = math.pi
    exp = np.exp(-0.35 * t)
    spatial = np.sin(pi * x) + 0.30 * np.sin(2.0 * pi * x)
    transient = 0.12 * np.sin(1.7 * pi * t) * x * (1.0 - x)
    u = exp * spatial + transient

    u_t = -0.35 * exp * spatial + 0.12 * 1.7 * pi * np.cos(1.7 * pi * t) * x * (1.0 - x)
    u_xx = exp * (-(pi**2) * np.sin(pi * x) - 0.30 * (2.0 * pi) ** 2 * np.sin(2.0 * pi * x))
    u_xx = u_xx + 0.12 * np.sin(1.7 * pi * t) * (-2.0) * np.ones_like(x)
    ux = exp * (pi * np.cos(pi * x) + 0.30 * 2.0 * pi * np.cos(2.0 * pi * x))
    ux = ux + 0.12 * np.sin(1.7 * pi * t) * (1.0 - 2.0 * x)
    return {"u": u, "u_t": u_t, "u_xx": u_xx, "ux": ux}


def make_demo_dataset(nt: int = 35, nx: int = 41) -> FxtDataset:
    """Create a small deterministic f(t,x) benchmark fixture.

    This fallback is used only when worker-1's generator artifacts/API are not
    present.  It avoids legacy f(x)-only ID_01/06_large_pde data and exercises
    time-dependent q(t,x) recovery end to end.
    """

    ts = np.linspace(0.0, 0.4, nt)
    xs = np.linspace(0.0, 1.0, nx)
    truth = {"alpha": 0.07, "beta": -0.18, "lambda": 1.25}
    gamma = 0.60
    s_left = 1.0
    s_right = 1.0
    fields = _analytic_demo_fields(ts, xs)
    q = fields["u_t"] - truth["alpha"] * fields["u_xx"] - truth["beta"] * fields["u"]
    g_left = s_left * fields["ux"][:, 0] + truth["lambda"] * fields["u"][:, 0]
    g_right = s_right * fields["ux"][:, -1] + truth["lambda"] * fields["u"][:, -1]
    return FxtDataset(
        name="builtin_time_dependent_heat_demo",
        ts=ts,
        xs=xs,
        u=fields["u"],
        q_truth=q,
        oracle_time_derivative=fields["u_t"],
        oracle_u_xx=fields["u_xx"],
        truth=truth,
        equation_kind="heat",
        oracle_ux_left=fields["ux"][:, 0],
        oracle_ux_right=fields["ux"][:, -1],
        g_left=g_left,
        g_right=g_right,
        s_left=s_left,
        s_right=s_right,
        gamma=gamma,
        source_expression="q(t,x)=gamma*f(t,x)=u_t-alpha*u_xx-beta*u, analytic demo",
    )


@dataclass(frozen=True)
class FitResult:
    """Serializable fit result for one case and derivative source."""

    case: str
    derivative_source: str
    backend: str
    device: str
    used_torch: bool
    used_cuda: bool
    alpha: float
    beta: float
    lambda_: float
    q_nmse: float
    q_mae: float
    pde_residual_rmse: float
    boundary_residual_rmse: float
    alpha_abs_error: float
    beta_abs_error: float
    lambda_abs_error: float
    q_coefficient_rel_error: float
    q_top_terms: list[dict[str, float | str]]
    n_samples: int
    n_q_basis: int
    ridge_q: float

    def as_report_dict(self) -> dict[str, Any]:
        out = self.__dict__.copy()
        out["lambda"] = out.pop("lambda_")
        return out


@dataclass(frozen=True)
class QBasis:
    """Candidate basis used to fit q(t, x)."""

    name: str
    time: str
    space: str


def _time_values(name: str, ts: Array) -> Array:
    if name == "one":
        return np.ones_like(ts, dtype=float)
    if name == "t":
        return ts
    if name == "t2":
        return ts**2
    if name == "sin2pi_t":
        return np.sin(2.0 * PI * ts)
    if name == "cos2pi_t":
        return np.cos(2.0 * PI * ts)
    raise ValueError(f"unknown time basis: {name}")


def _time_dt_values(name: str, ts: Array) -> Array:
    if name == "one":
        return np.zeros_like(ts, dtype=float)
    if name == "t":
        return np.ones_like(ts, dtype=float)
    if name == "t2":
        return 2.0 * ts
    if name == "sin2pi_t":
        return 2.0 * PI * np.cos(2.0 * PI * ts)
    if name == "cos2pi_t":
        return -2.0 * PI * np.sin(2.0 * PI * ts)
    raise ValueError(f"unknown time basis: {name}")


def _robin_poly_coeff(lam: float) -> float:
    """Quadratic coefficient making 1 + x + c*x^2 satisfy Robin equality."""

    return -float(lam) / (2.0 + float(lam))


def _space_values(name: str, xs: Array, lam: float | None = None) -> Array:
    if name == "one":
        return np.ones_like(xs, dtype=float)
    if name == "x":
        return xs
    if name == "x2":
        return xs**2
    if name == "robin_poly":
        if lam is None:
            raise ValueError("robin_poly requires lambda")
        return 1.0 + xs + _robin_poly_coeff(lam) * xs**2
    for harmonic in (1, 2, 3, 4):
        if name == f"sin{harmonic}":
            return np.sin(harmonic * PI * xs)
        if name == f"cos{harmonic}":
            return np.cos(harmonic * PI * xs)
    raise ValueError(f"unknown space basis: {name}")


def _space_dx_values(name: str, xs: Array, lam: float | None = None) -> Array:
    if name == "one":
        return np.zeros_like(xs, dtype=float)
    if name == "x":
        return np.ones_like(xs, dtype=float)
    if name == "x2":
        return 2.0 * xs
    if name == "robin_poly":
        if lam is None:
            raise ValueError("robin_poly requires lambda")
        return 1.0 + 2.0 * _robin_poly_coeff(lam) * xs
    for harmonic in (1, 2, 3, 4):
        if name == f"sin{harmonic}":
            return harmonic * PI * np.cos(harmonic * PI * xs)
        if name == f"cos{harmonic}":
            return -harmonic * PI * np.sin(harmonic * PI * xs)
    raise ValueError(f"unknown space basis: {name}")


def _space_dxx_values(name: str, xs: Array, lam: float | None = None) -> Array:
    if name in {"one", "x"}:
        return np.zeros_like(xs, dtype=float)
    if name == "x2":
        return np.full_like(xs, 2.0, dtype=float)
    if name == "robin_poly":
        if lam is None:
            raise ValueError("robin_poly requires lambda")
        return np.full_like(xs, 2.0 * _robin_poly_coeff(lam), dtype=float)
    for harmonic in (1, 2, 3, 4):
        if name == f"sin{harmonic}":
            return -((harmonic * PI) ** 2) * np.sin(harmonic * PI * xs)
        if name == f"cos{harmonic}":
            return -((harmonic * PI) ** 2) * np.cos(harmonic * PI * xs)
    raise ValueError(f"unknown space basis: {name}")


def _mesh_product(t_values: Array, x_values: Array) -> Array:
    return np.asarray(t_values, dtype=float)[:, None] * np.asarray(x_values, dtype=float)[None, :]


_STATE_SPACES = ("one", "robin_poly", "sin2", "cos2", "sin4", "cos4")
_STATE_INDEX = {name: idx for idx, name in enumerate(_STATE_SPACES)}


def _state_matrix(alpha: float, beta: float, lam: float) -> Array:
    """Linear coefficient ODE for the finite spatial state basis."""

    matrix = np.eye(len(_STATE_SPACES), dtype=float) * float(beta)
    matrix[_STATE_INDEX["one"], _STATE_INDEX["robin_poly"]] += (
        float(alpha) * 2.0 * _robin_poly_coeff(lam)
    )
    for space, eigenvalue in {
        "sin2": -((2.0 * PI) ** 2),
        "cos2": -((2.0 * PI) ** 2),
        "sin4": -((4.0 * PI) ** 2),
        "cos4": -((4.0 * PI) ** 2),
    }.items():
        matrix[_STATE_INDEX[space], _STATE_INDEX[space]] += float(alpha) * eigenvalue
    return matrix


def _q_coeff_vector(t: float, terms: tuple[SyntheticTerm, ...]) -> Array:
    vec = np.zeros(len(_STATE_SPACES), dtype=float)
    ts = np.asarray([float(t)], dtype=float)
    for term in terms:
        if term.space not in _STATE_INDEX:
            raise ValueError(f"q term space {term.space!r} is not supported in state basis")
        vec[_STATE_INDEX[term.space]] += float(term.coefficient) * float(_time_values(term.time, ts)[0])
    return vec


def _integrate_state(
    ts: Array,
    terms: tuple[SyntheticTerm, ...],
    *,
    alpha: float,
    beta: float,
    lam: float,
) -> Array:
    """Integrate da/dt = (alpha*Dxx + beta*I)a + q_coeff(t)."""

    matrix = _state_matrix(alpha, beta, lam)
    states = np.empty((ts.size, len(_STATE_SPACES)), dtype=float)
    # Non-zero initial condition makes alpha/beta identifiable from dynamics,
    # while the q surface is still generated independently.
    states[0] = np.asarray([0.025, 0.36, -0.045, 0.065, 0.018, -0.035], dtype=float)

    def rhs(t: float, coeffs: Array) -> Array:
        return matrix @ coeffs + _q_coeff_vector(t, terms)

    for i in range(ts.size - 1):
        t0 = float(ts[i])
        dt = float(ts[i + 1] - ts[i])
        y = states[i]
        k1 = rhs(t0, y)
        k2 = rhs(t0 + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs(t0 + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs(t0 + dt, y + dt * k3)
        states[i + 1] = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return states


def make_synthetic_case(
    name: str,
    terms: Iterable[SyntheticTerm],
    *,
    alpha: float,
    beta: float,
    gamma: float,
    lam: float,
    nt: int = 41,
    nx: int = 51,
    t_max: float = 1.0,
) -> SyntheticCase:
    """Generate one analytic benchmark case.

    The supplied terms define q(t,x) directly.  The observed u(t,x) is then
    obtained by integrating a small spatial-coefficient ODE for the PDE.  This
    keeps q(t,x) identifiable while still treating alpha, beta, gamma, and
    lambda as unknown in the fitter.
    """

    ts = np.linspace(0.0, float(t_max), int(nt), dtype=float)
    xs = np.linspace(0.0, 1.0, int(nx), dtype=float)
    term_tuple = tuple(terms)
    state = _integrate_state(ts, term_tuple, alpha=alpha, beta=beta, lam=lam)

    u = np.zeros((ts.size, xs.size), dtype=float)
    u_x = np.zeros_like(u)
    u_xx = np.zeros_like(u)
    q = np.zeros_like(u)

    for idx, space in enumerate(_STATE_SPACES):
        sv = _space_values(space, xs, lam)
        sdx = _space_dx_values(space, xs, lam)
        sdxx = _space_dxx_values(space, xs, lam)
        u += _mesh_product(state[:, idx], sv)
        u_x += _mesh_product(state[:, idx], sdx)
        u_xx += _mesh_product(state[:, idx], sdxx)
    for term in term_tuple:
        q += float(term.coefficient) * _mesh_product(
            _time_values(term.time, ts),
            _space_values(term.space, xs, lam),
        )

    u_t = float(alpha) * u_xx + float(beta) * u + q
    f = q / float(gamma)
    boundary_left = u_x[:, 0] + float(lam) * u[:, 0]
    boundary_right = u_x[:, -1] + float(lam) * u[:, -1]
    if not np.allclose(boundary_left, boundary_right, atol=5e-12, rtol=5e-12):
        raise ValueError(f"case {name} does not satisfy consistent Robin boundary")

    metadata = {
        "case": name,
        "equation": "u_t = alpha*u_xx + beta*u + q(t,x)",
        "primary_target": "q(t,x)=gamma*f(t,x)",
        "scale_ambiguity": "gamma and f are not separately identifiable; q is scored first",
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "lambda": float(lam),
        "nt": int(nt),
        "nx": int(nx),
        "t_max": float(t_max),
        "does_not_use_existing_benchmarks": True,
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde"],
        "q_terms": [term.__dict__ for term in term_tuple],
    }
    return SyntheticCase(
        name=name,
        ts=ts,
        xs=xs,
        u=u,
        u_t=u_t,
        u_x=u_x,
        u_xx=u_xx,
        q=q,
        f=f,
        alpha=float(alpha),
        beta=float(beta),
        gamma=float(gamma),
        lam=float(lam),
        terms=term_tuple,
        boundary_g=boundary_left,
        metadata=metadata,
    )


def default_cases(nt: int = 41, nx: int = 51) -> list[SyntheticCase]:
    """Return deterministic benchmark cases with time-dependent q(t, x)."""

    return [
        make_synthetic_case(
            "poly_even_modes",
            [
                SyntheticTerm(0.34, "one", "robin_poly"),
                SyntheticTerm(0.12, "t", "robin_poly"),
                SyntheticTerm(-0.18, "t", "sin2"),
                SyntheticTerm(0.08, "t2", "cos2"),
                SyntheticTerm(0.05, "sin2pi_t", "sin4"),
            ],
            alpha=0.037,
            beta=-0.16,
            gamma=0.72,
            lam=1.35,
            nt=nt,
            nx=nx,
        ),
        make_synthetic_case(
            "oscillatory_even_modes",
            [
                SyntheticTerm(-0.22, "t2", "robin_poly"),
                SyntheticTerm(0.25, "one", "cos4"),
                SyntheticTerm(0.10, "t", "cos4"),
                SyntheticTerm(0.09, "sin2pi_t", "sin2"),
                SyntheticTerm(-0.07, "cos2pi_t", "cos2"),
            ],
            alpha=0.024,
            beta=0.11,
            gamma=1.30,
            lam=0.85,
            nt=nt,
            nx=nx,
        ),
    ]


def q_basis() -> list[QBasis]:
    """Moderately over-complete basis for q(t, x) in this benchmark."""

    time_names = ("one", "t", "t2", "sin2pi_t", "cos2pi_t")
    space_names = ("one", "x", "x2", "sin2", "cos2", "sin4", "cos4")
    return [QBasis(f"{t}*{s}", t, s) for t in time_names for s in space_names]


def _basis_matrix(ts: Array, xs: Array, basis: list[QBasis]) -> Array:
    columns: list[Array] = []
    for item in basis:
        columns.append(_mesh_product(_time_values(item.time, ts), _space_values(item.space, xs)).reshape(-1))
    return np.column_stack(columns) if columns else np.empty((ts.size * xs.size, 0), dtype=float)


def _central_raw_fields(case: SyntheticCase) -> tuple[Array, Array, Array, Array, Array]:
    """Compute post-hoc finite differences from raw observed u,t,x only."""

    ts = case.ts
    xs = case.xs
    u = case.u
    dt = float(ts[1] - ts[0])
    dx = float(xs[1] - xs[0])
    interior_ts = ts[1:-1]
    interior_xs = xs[1:-1]
    u_mid = u[1:-1, 1:-1]
    u_t = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dt)
    u_xx = (u[1:-1, 2:] - 2.0 * u_mid + u[1:-1, :-2]) / (dx * dx)
    return interior_ts, interior_xs, u_mid, u_t, u_xx


def _oracle_fields(case: SyntheticCase) -> tuple[Array, Array, Array, Array, Array]:
    return (
        case.ts[1:-1],
        case.xs[1:-1],
        case.u[1:-1, 1:-1],
        case.u_t[1:-1, 1:-1],
        case.u_xx[1:-1, 1:-1],
    )


def _boundary_derivatives(case: SyntheticCase, derivative_source: str) -> tuple[Array, Array]:
    if derivative_source == "oracle":
        return case.u_x[:, 0], case.u_x[:, -1]
    if derivative_source != "raw_fd":
        raise ValueError(f"unsupported derivative_source: {derivative_source}")
    dx = float(case.xs[1] - case.xs[0])
    left = (-3.0 * case.u[:, 0] + 4.0 * case.u[:, 1] - case.u[:, 2]) / (2.0 * dx)
    right = (3.0 * case.u[:, -1] - 4.0 * case.u[:, -2] + case.u[:, -3]) / (2.0 * dx)
    return left, right


def estimate_lambda(case: SyntheticCase, derivative_source: str) -> tuple[float, float]:
    """Estimate lambda from equality of left/right Robin measurements."""

    ux_left, ux_right = _boundary_derivatives(case, derivative_source)
    a = case.u[:, 0] - case.u[:, -1]
    b = ux_right - ux_left
    denom = float(np.dot(a, a))
    if denom <= 1e-20:
        return float("nan"), float("nan")
    lam = float(np.dot(a, b) / denom)
    residual = (ux_left + lam * case.u[:, 0]) - (ux_right + lam * case.u[:, -1])
    return lam, float(np.sqrt(np.mean(residual**2)))


def _solve_lstsq(
    design: Array,
    target: Array,
    q_column_count: int,
    ridge_q: float,
    prefer_device: str = "auto",
) -> tuple[Array, str, str, bool, bool]:
    """Solve least squares with CUDA torch when available, else NumPy."""

    try:
        import torch  # type: ignore
    except ModuleNotFoundError:
        if prefer_device == "cuda":
            raise RuntimeError("CUDA requested but torch is not installed")
        return _solve_lstsq_numpy(design, target, q_column_count, ridge_q)

    if prefer_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("prefer_device must be auto, cpu, or cuda")
    cuda_available = bool(torch.cuda.is_available())
    use_cuda = prefer_device in {"auto", "cuda"} and cuda_available
    if prefer_device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device("cuda" if use_cuda else "cpu")
    dtype = torch.float64
    x = torch.as_tensor(design, dtype=dtype, device=device)
    y = torch.as_tensor(target.reshape(-1, 1), dtype=dtype, device=device)
    if ridge_q > 0.0 and q_column_count > 0:
        penalty = torch.zeros((q_column_count, design.shape[1]), dtype=dtype, device=device)
        start = design.shape[1] - q_column_count
        penalty[:, start:] = torch.eye(q_column_count, dtype=dtype, device=device) * math.sqrt(ridge_q)
        x = torch.cat([x, penalty], dim=0)
        y = torch.cat([y, torch.zeros((q_column_count, 1), dtype=dtype, device=device)], dim=0)
    sol = torch.linalg.lstsq(x, y).solution[:, 0].detach().cpu().numpy()
    backend = "torch_lstsq"
    return sol.astype(float), backend, str(device), True, bool(use_cuda)


def _solve_lstsq_numpy(
    design: Array,
    target: Array,
    q_column_count: int,
    ridge_q: float,
) -> tuple[Array, str, str, bool, bool]:
    x = np.asarray(design, dtype=float)
    y = np.asarray(target, dtype=float).reshape(-1)
    if ridge_q > 0.0 and q_column_count > 0:
        penalty = np.zeros((q_column_count, x.shape[1]), dtype=float)
        start = x.shape[1] - q_column_count
        penalty[:, start:] = np.eye(q_column_count, dtype=float) * math.sqrt(ridge_q)
        x = np.vstack([x, penalty])
        y = np.concatenate([y, np.zeros(q_column_count, dtype=float)])
    sol, *_ = np.linalg.lstsq(x, y, rcond=None)
    return sol.astype(float), "numpy_lstsq_fallback", "cpu_fallback_torch_unavailable", False, False


def _nmse(pred: Array, true: Array) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    denom = float(np.sum(true**2))
    if denom <= 1e-30:
        return float(np.sum((pred - true) ** 2))
    return float(np.sum((pred - true) ** 2) / denom)


def _q_projection_coefficients(case: SyntheticCase, ts: Array, xs: Array, basis: list[QBasis]) -> Array:
    matrix = _basis_matrix(ts, xs, basis)
    target = case.q[1:-1, 1:-1].reshape(-1)
    coeffs, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    return coeffs.astype(float)


def fit_case(
    case: SyntheticCase,
    derivative_source: str,
    *,
    basis: list[QBasis] | None = None,
    ridge_q: float = 1e-6,
    prefer_device: str = "auto",
) -> FitResult:
    """Fit alpha, beta, lambda, and q(t,x) for one derivative source."""

    if derivative_source == "oracle":
        ts, xs, u_mid, u_t, u_xx = _oracle_fields(case)
    elif derivative_source == "raw_fd":
        ts, xs, u_mid, u_t, u_xx = _central_raw_fields(case)
    else:
        raise ValueError("derivative_source must be 'oracle' or 'raw_fd'")

    basis = q_basis() if basis is None else basis
    q_matrix = _basis_matrix(ts, xs, basis)
    design = np.column_stack([u_xx.reshape(-1), u_mid.reshape(-1), q_matrix])
    target = u_t.reshape(-1)
    coeffs, backend, device, used_torch, used_cuda = _solve_lstsq(
        design,
        target,
        len(basis),
        ridge_q,
        prefer_device=prefer_device,
    )
    alpha_hat = float(coeffs[0])
    beta_hat = float(coeffs[1])
    q_coeffs = coeffs[2:]
    q_hat = (q_matrix @ q_coeffs).reshape(ts.size, xs.size)
    q_true = case.q[1:-1, 1:-1]
    residual = target - design @ coeffs
    lambda_hat, boundary_rmse = estimate_lambda(case, derivative_source)
    true_q_coeffs = _q_projection_coefficients(case, ts, xs, basis)
    coeff_denom = float(np.linalg.norm(true_q_coeffs))
    coeff_err = float(np.linalg.norm(q_coeffs - true_q_coeffs) / coeff_denom) if coeff_denom else 0.0
    top_idx = np.argsort(np.abs(q_coeffs))[::-1][:8]
    top_terms = [
        {"name": basis[int(i)].name, "coefficient": float(q_coeffs[int(i)])}
        for i in top_idx
        if abs(float(q_coeffs[int(i)])) > 1e-10
    ]
    return FitResult(
        case=case.name,
        derivative_source=derivative_source,
        backend=backend,
        device=device,
        used_torch=used_torch,
        used_cuda=used_cuda,
        alpha=alpha_hat,
        beta=beta_hat,
        lambda_=float(lambda_hat),
        q_nmse=_nmse(q_hat, q_true),
        q_mae=float(np.mean(np.abs(q_hat - q_true))),
        pde_residual_rmse=float(np.sqrt(np.mean(residual**2))),
        boundary_residual_rmse=float(boundary_rmse),
        alpha_abs_error=abs(alpha_hat - case.alpha),
        beta_abs_error=abs(beta_hat - case.beta),
        lambda_abs_error=abs(float(lambda_hat) - case.lam),
        q_coefficient_rel_error=coeff_err,
        q_top_terms=top_terms,
        n_samples=int(target.size),
        n_q_basis=len(basis),
        ridge_q=float(ridge_q),
    )


def run_synthetic_benchmark(
    *,
    nt: int = 41,
    nx: int = 51,
    ridge_q: float = 1e-6,
    prefer_device: str = "auto",
) -> dict[str, Any]:
    """Generate cases and fit both oracle and raw finite-difference arms."""

    cases = default_cases(nt=nt, nx=nx)
    results: list[FitResult] = []
    for case in cases:
        for derivative_source in ("oracle", "raw_fd"):
            results.append(
                fit_case(
                    case,
                    derivative_source,
                    ridge_q=ridge_q,
                    prefer_device=prefer_device,
                )
            )
    report_results = [result.as_report_dict() for result in results]
    q_nmses = [float(item["q_nmse"]) for item in report_results]
    any_cuda = any(bool(item["used_cuda"]) for item in report_results)
    any_torch = any(bool(item["used_torch"]) for item in report_results)
    return {
        "benchmark": "08_fxt_gpu_benchmark",
        "primary_target": "q(t,x)=gamma*f(t,x)",
        "scale_ambiguity_policy": "score q(t,x) first; gamma and f split is reported as non-identifiable",
        "treat_unknown": ["alpha", "beta", "gamma", "lambda"],
        "gamma_f_split_identifiability": "not claimed",
        "does_not_use_existing_benchmarks": True,
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde"],
        "device_summary": {
            "torch_available": any_torch,
            "cuda_used": any_cuda,
            "fallback": None if any_torch else "torch unavailable; used NumPy CPU fallback",
        },
        "cases": [case.metadata for case in cases],
        "results": report_results,
        "summary": {
            "max_q_nmse": max(q_nmses),
            "median_q_nmse": float(np.median(q_nmses)),
            "result_count": len(report_results),
        },
    }


def write_datasets(cases: Iterable[SyntheticCase], dataset_dir: Path) -> list[Path]:
    """Write compact NPZ datasets and JSON metadata for reproducible smoke runs."""

    dataset_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for case in cases:
        npz_path = dataset_dir / f"{case.name}.npz"
        meta_path = dataset_dir / f"{case.name}.json"
        np.savez_compressed(
            npz_path,
            ts=case.ts,
            xs=case.xs,
            u=case.u,
            u_t=case.u_t,
            u_x=case.u_x,
            u_xx=case.u_xx,
            q=case.q,
            f=case.f,
            boundary_g=case.boundary_g,
        )
        meta_path.write_text(json.dumps(case.metadata, indent=2), encoding="utf-8")
        paths.extend([npz_path, meta_path])
    return paths

def dataset_from_mapping(raw: Mapping[str, Any]) -> FxtDataset:
    """Normalize worker-1 generator output or JSON-like data to FxtDataset."""

    truth = dict(raw.get("truth", {}) or raw.get("parameters", {}) or {})
    for key in ("alpha", "beta", "lambda"):
        if key in raw and key not in truth:
            truth[key] = raw[key]
    if "lam" in truth and "lambda" not in truth:
        truth["lambda"] = truth["lam"]
    derivatives = raw.get("oracle_derivatives", {}) or raw.get("derivatives", {}) or {}
    boundary = raw.get("boundary", {}) or {}
    u_x = raw.get("u_x", derivatives.get("u_x"))
    boundary_g = raw.get("boundary_g", boundary.get("g"))
    name = str(raw.get("name") or raw.get("case_id") or "fxt_case")
    return FxtDataset(
        name=name,
        ts=_as_float_array("ts", raw["ts"]),
        xs=_as_float_array("xs", raw["xs"]),
        u=_as_float_array("u", raw.get("u", raw.get("U"))),
        q_truth=_as_float_array("q_truth", raw.get("q_truth", raw.get("q", raw.get("gamma_f")))),
        oracle_time_derivative=_as_float_array(
            "oracle_time_derivative",
            raw.get("oracle_time_derivative", raw.get("u_t", derivatives.get("time_derivative", derivatives.get("u_t")))),
        ),
        oracle_u_xx=_as_float_array("oracle_u_xx", raw.get("oracle_u_xx", raw.get("u_xx", derivatives.get("u_xx")))),
        truth={k: float(v) for k, v in truth.items() if k in {"alpha", "beta", "lambda"}},
        equation_kind=str(raw.get("equation_kind", "heat")),
        oracle_ux_left=None
        if raw.get("oracle_ux_left", boundary.get("ux_left")) is None and u_x is None
        else _as_float_array(
            "oracle_ux_left",
            raw.get("oracle_ux_left", boundary.get("ux_left"))
            if raw.get("oracle_ux_left", boundary.get("ux_left")) is not None
            else np.asarray(u_x)[:, 0],
        ),
        oracle_ux_right=None
        if raw.get("oracle_ux_right", boundary.get("ux_right")) is None and u_x is None
        else _as_float_array(
            "oracle_ux_right",
            raw.get("oracle_ux_right", boundary.get("ux_right"))
            if raw.get("oracle_ux_right", boundary.get("ux_right")) is not None
            else np.asarray(u_x)[:, -1],
        ),
        g_left=None
        if raw.get("g_left", boundary.get("g_left")) is None and boundary_g is None
        else _as_float_array(
            "g_left",
            raw.get("g_left", boundary.get("g_left"))
            if raw.get("g_left", boundary.get("g_left")) is not None
            else boundary_g,
        ),
        g_right=None
        if raw.get("g_right", boundary.get("g_right")) is None and boundary_g is None
        else _as_float_array(
            "g_right",
            raw.get("g_right", boundary.get("g_right"))
            if raw.get("g_right", boundary.get("g_right")) is not None
            else boundary_g,
        ),
        s_left=float(raw.get("s_left", truth.get("s_left", 1.0))),
        s_right=float(raw.get("s_right", truth.get("s_right", 1.0))),
        gamma=None if raw.get("gamma", truth.get("gamma")) is None else float(raw.get("gamma", truth.get("gamma"))),
        source_expression=raw.get("source_expression") or raw.get("f_expression"),
    )


def load_npz_dataset(path: Path) -> FxtDataset:
    with np.load(path, allow_pickle=False) as data:
        raw: dict[str, Any] = {key: data[key] for key in data.files}
    if "truth_json" in raw:
        raw["truth"] = json.loads(str(np.asarray(raw.pop("truth_json")).item()))
    if "metadata_json" in raw:
        metadata = json.loads(str(np.asarray(raw.pop("metadata_json")).item()))
        raw.update({k: v for k, v in metadata.items() if k not in raw})
    sidecar = path.with_suffix(".json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        raw.update({k: v for k, v in metadata.items() if k not in raw})
    return dataset_from_mapping(raw)


def load_worker1_generator_dataset() -> FxtDataset | None:
    """Try known same-directory generator API names without hard-coupling to them."""

    module_names = (
        # Same-directory module names are tried first because this experiment is
        # commonly executed as a script with its directory on ``sys.path``.
        "generator",
        "synthetic_generator",
        "generate_fxt_dataset",
        "experiments.08_fxt_gpu_benchmark.synthetic_generator",
        "experiments.08_fxt_gpu_benchmark.generate_fxt_dataset",
        "experiments.08_fxt_gpu_benchmark.generator",
    )
    function_names = ("make_task2_smoke_case", "make_synthetic_case", "generate_case", "build_case")
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError:
            continue
        for function_name in function_names:
            fn = getattr(module, function_name, None)
            if fn is None:
                continue
            try:
                case = fn()
            except TypeError:
                case = fn(seed=20260629)
            if hasattr(case, "to_dict"):
                case = case.to_dict()
            if hasattr(case, "__dict__") and not isinstance(case, Mapping):
                case = vars(case)
            if isinstance(case, Mapping):
                return dataset_from_mapping(case)
    return None


def load_dataset(dataset_npz: Path | None, *, allow_demo_fallback: bool) -> tuple[FxtDataset, str]:
    if dataset_npz is not None:
        dataset = load_npz_dataset(dataset_npz)
        dataset.validate()
        return dataset, f"npz:{dataset_npz}"
    dataset = load_worker1_generator_dataset()
    if dataset is not None:
        dataset.validate()
        return dataset, "worker1_generator_api"
    if allow_demo_fallback:
        dataset = make_demo_dataset()
        dataset.validate()
        return dataset, "builtin_demo_fallback_no_worker1_generator_present"
    raise RuntimeError("No dataset path supplied and no worker-1 generator API was importable")


def raw_finite_difference_fields(dataset: FxtDataset) -> DerivativeFields:
    ts = dataset.ts
    xs = dataset.xs
    u = dataset.u
    dt = _uniform_step("ts", ts)
    dx = _uniform_step("xs", xs)
    time_derivative = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2.0 * dt)
    u_xx = (u[1:-1, 2:] - 2.0 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (dx * dx)
    ux_left = (-3.0 * u[1:-1, 0] + 4.0 * u[1:-1, 1] - u[1:-1, 2]) / (2.0 * dx)
    ux_right = (3.0 * u[1:-1, -1] - 4.0 * u[1:-1, -2] + u[1:-1, -3]) / (2.0 * dx)
    return {
        "time_derivative": np.asarray(time_derivative, dtype=float),
        "u_xx": np.asarray(u_xx, dtype=float),
        "ux_left": np.asarray(ux_left, dtype=float),
        "ux_right": np.asarray(ux_right, dtype=float),
    }


def oracle_derivative_fields(dataset: FxtDataset) -> DerivativeFields:
    full_shape = dataset.u.shape
    return {
        "time_derivative": _interior(dataset.oracle_time_derivative, full_shape),
        "u_xx": _interior(dataset.oracle_u_xx, full_shape),
        "ux_left": _interior_time(dataset.oracle_ux_left, dataset.ts.size),
        "ux_right": _interior_time(dataset.oracle_ux_right, dataset.ts.size),
    }


def _torch_module() -> Any | None:
    try:
        return importlib.import_module("torch")
    except ModuleNotFoundError:
        return None


def _select_backend(requested: str, device_request: str) -> dict[str, Any]:
    if requested not in {"auto", "torch", "numpy"}:
        raise ValueError("backend must be auto, torch, or numpy")
    torch = None if requested == "numpy" else _torch_module()
    if requested == "torch" and torch is None:
        raise RuntimeError("backend='torch' requested, but torch is not installed")
    if torch is None:
        if device_request == "cuda":
            raise RuntimeError("device='cuda' requested, but torch is not installed")
        return {
            "backend_used": "numpy_no_torch_fallback",
            "torch_available": False,
            "cuda_available": False,
            "device": "cpu",
            "torch": None,
        }
    cuda_available = bool(torch.cuda.is_available())
    if device_request == "cuda" and not cuda_available:
        raise RuntimeError("device='cuda' requested, but torch.cuda.is_available() is false")
    device = "cuda" if (device_request == "cuda" or (device_request == "auto" and cuda_available)) else "cpu"
    return {
        "backend_used": "torch",
        "torch_available": True,
        "cuda_available": cuda_available,
        "device": device,
        "torch": torch,
        "torch_version": getattr(torch, "__version__", None),
    }


def _fit_alpha_beta_q_numpy(
    time_derivative: np.ndarray,
    u_xx: np.ndarray,
    u: np.ndarray,
    q_matrix: np.ndarray,
    *,
    ridge_q: float,
) -> tuple[float, float, np.ndarray]:
    """Jointly fit alpha, beta, and q-basis coefficients without q_truth input."""

    design = np.column_stack([u_xx.reshape(-1), u.reshape(-1), q_matrix])
    target = time_derivative.reshape(-1)
    q_count = q_matrix.shape[1]
    if ridge_q > 0.0 and q_count > 0:
        penalty = np.zeros((q_count, design.shape[1]), dtype=float)
        penalty[:, -q_count:] = np.eye(q_count, dtype=float) * math.sqrt(ridge_q)
        design = np.vstack([design, penalty])
        target = np.concatenate([target, np.zeros(q_count, dtype=float)])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    q_hat = (q_matrix @ coef[2:]).reshape(u.shape)
    return float(coef[0]), float(coef[1]), q_hat


def _fit_lambda_numpy(
    u: np.ndarray,
    ux_left: np.ndarray | None,
    ux_right: np.ndarray | None,
    g_left: np.ndarray | None,
    g_right: np.ndarray | None,
    s_left: float,
    s_right: float,
) -> float | None:
    if ux_left is None or ux_right is None or g_left is None or g_right is None:
        return None
    u_left = u[1:-1, 0]
    u_right = u[1:-1, -1]
    design = np.concatenate([u_left, u_right])
    target = np.concatenate([g_left - s_left * ux_left, g_right - s_right * ux_right])
    denom = float(np.dot(design, design))
    if denom <= 1e-20:
        return None
    return float(np.dot(design, target) / denom)


def _fit_alpha_beta_q_torch(
    torch: Any,
    device: str,
    time_derivative: np.ndarray,
    u_xx: np.ndarray,
    u: np.ndarray,
    q_matrix: np.ndarray,
    *,
    ridge_q: float,
) -> tuple[float, float, np.ndarray]:
    """Torch/CUDA joint fit for alpha, beta, and q-basis coefficients."""

    dtype = torch.float64
    design_np = np.column_stack([u_xx.reshape(-1), u.reshape(-1), q_matrix])
    target_np = time_derivative.reshape(-1)
    q_count = q_matrix.shape[1]
    design = torch.as_tensor(design_np, dtype=dtype, device=device)
    target = torch.as_tensor(target_np, dtype=dtype, device=device)
    if ridge_q > 0.0 and q_count > 0:
        penalty = torch.zeros((q_count, design.shape[1]), dtype=dtype, device=device)
        penalty[:, -q_count:] = torch.eye(q_count, dtype=dtype, device=device) * math.sqrt(ridge_q)
        design = torch.cat([design, penalty], dim=0)
        target = torch.cat([target, torch.zeros(q_count, dtype=dtype, device=device)], dim=0)
    coef = torch.linalg.lstsq(design, target.reshape(-1, 1)).solution[:, 0]
    q_coeffs = coef[2:].detach().cpu().numpy()
    q_hat = (q_matrix @ q_coeffs).reshape(u.shape)
    return (
        float(coef[0].detach().cpu()),
        float(coef[1].detach().cpu()),
        q_hat.astype(float),
    )


def _fit_lambda_torch(
    torch: Any,
    device: str,
    u: np.ndarray,
    ux_left: np.ndarray | None,
    ux_right: np.ndarray | None,
    g_left: np.ndarray | None,
    g_right: np.ndarray | None,
    s_left: float,
    s_right: float,
) -> float | None:
    if ux_left is None or ux_right is None or g_left is None or g_right is None:
        return None
    dtype = torch.float64
    design_np = np.concatenate([u[1:-1, 0], u[1:-1, -1]])
    target_np = np.concatenate([g_left - s_left * ux_left, g_right - s_right * ux_right])
    design = torch.as_tensor(design_np, dtype=dtype, device=device)
    target = torch.as_tensor(target_np, dtype=dtype, device=device)
    denom = torch.dot(design, design)
    if float(denom.detach().cpu()) <= 1e-20:
        return None
    lam = torch.dot(design, target) / denom
    return float(lam.detach().cpu())


def fit_one_derivative_source(
    dataset: FxtDataset,
    derivative_source: str,
    *,
    backend: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    """Fit alpha/beta/lambda and q using one derivative source."""

    dataset.validate()
    full_shape = dataset.u.shape
    q_truth = _interior(dataset.q_truth, full_shape)
    u_interior = dataset.u[1:-1, 1:-1]
    if derivative_source == "oracle":
        fields = oracle_derivative_fields(dataset)
    elif derivative_source == "raw_fd":
        fields = raw_finite_difference_fields(dataset)
    else:
        raise ValueError("derivative_source must be oracle or raw_fd")

    q_matrix = _basis_matrix(dataset.ts[1:-1], dataset.xs[1:-1], q_basis())
    backend_info = _select_backend(backend, device)
    if backend_info["backend_used"] == "torch":
        alpha, beta, q_hat = _fit_alpha_beta_q_torch(
            backend_info["torch"],
            backend_info["device"],
            fields["time_derivative"],
            fields["u_xx"],
            u_interior,
            q_matrix,
            ridge_q=0.0,
        )
        lam = _fit_lambda_torch(
            backend_info["torch"],
            backend_info["device"],
            dataset.u,
            fields["ux_left"],
            fields["ux_right"],
            _interior_time(dataset.g_left, dataset.ts.size),
            _interior_time(dataset.g_right, dataset.ts.size),
            dataset.s_left,
            dataset.s_right,
        )
    else:
        alpha, beta, q_hat = _fit_alpha_beta_q_numpy(
            fields["time_derivative"],
            fields["u_xx"],
            u_interior,
            q_matrix,
            ridge_q=0.0,
        )
        lam = _fit_lambda_numpy(
            dataset.u,
            fields["ux_left"],
            fields["ux_right"],
            _interior_time(dataset.g_left, dataset.ts.size),
            _interior_time(dataset.g_right, dataset.ts.size),
            dataset.s_left,
            dataset.s_right,
        )

    residual = fields["time_derivative"] - alpha * fields["u_xx"] - beta * u_interior - q_hat
    truth_alpha = float(dataset.truth["alpha"])
    truth_beta = float(dataset.truth["beta"])
    truth_lam = dataset.truth.get("lambda")
    metrics = {
        "alpha_abs_error": abs(alpha - truth_alpha),
        "alpha_rel_abs_error": relative_abs_error(alpha, truth_alpha),
        "beta_abs_error": abs(beta - truth_beta),
        "beta_rel_abs_error": relative_abs_error(beta, truth_beta),
        "lambda_abs_error": None if lam is None or truth_lam is None else abs(lam - float(truth_lam)),
        "lambda_rel_abs_error": None if lam is None or truth_lam is None else relative_abs_error(lam, float(truth_lam)),
        "q_nmse": nmse(q_hat, q_truth),
        "q_rmse": float(np.sqrt(np.mean((q_hat - q_truth) ** 2))),
        "q_mean_abs_error": float(np.mean(np.abs(q_hat - q_truth))),
        "pde_residual_mse_with_fit_q": float(np.mean(residual**2)),
    }
    return {
        "derivative_source": derivative_source,
        "backend": {k: v for k, v in backend_info.items() if k != "torch"},
        "fit": {"alpha": alpha, "beta": beta, "lambda": lam},
        "truth": {
            "alpha": truth_alpha,
            "beta": truth_beta,
            "lambda": None if truth_lam is None else float(truth_lam),
            "gamma_display_only": dataset.gamma,
        },
        "metrics": metrics,
        "identifiability": {
            "primary_source": "q(t,x)=gamma*f(t,x)",
            "reason": "gamma and f are scale-ambiguous without an external normalization; q is directly identifiable.",
            "alpha_beta_fit_mode": "joint_least_squares_observed_derivatives_plus_q_basis",
            "q_fit_mode": "candidate_basis_no_q_truth_fit_input",
            "lambda_fit_mode": "least_squares_from_robin_g_trace" if lam is not None else "not_available_no_boundary_trace",
        },
    }


def run_dataset_benchmark(
    dataset: FxtDataset,
    *,
    backend: str = "auto",
    device: str = "auto",
) -> dict[str, Any]:
    """Run the worker-2 dataset/fitter benchmark on an explicit dataset."""

    results = [
        fit_one_derivative_source(dataset, "oracle", backend=backend, device=device),
        fit_one_derivative_source(dataset, "raw_fd", backend=backend, device=device),
    ]
    return {
        "schema_version": 1,
        "case": dataset.name,
        "equation_kind": dataset.equation_kind,
        "grid": {"nt": int(dataset.ts.size), "nx": int(dataset.xs.size)},
        "dataset_source_expression": dataset.source_expression,
        "source_metric_policy": {
            "primary": "q_nmse",
            "q_definition": "q(t,x)=gamma*f(t,x)",
            "why_not_f_primary": "gamma/f scale ambiguity",
        },
        "arms": results,
    }


def run_benchmark(
    dataset: FxtDataset | None = None,
    *,
    backend: str = "auto",
    device: str = "auto",
    nt: int = 41,
    nx: int = 51,
    ridge_q: float = 1e-6,
    prefer_device: str | None = None,
) -> dict[str, Any]:
    """Run either the synthetic suite or an explicit dataset benchmark.

    Worker-1's smoke runner calls ``run_benchmark(nt=..., nx=...)``.
    Worker-2's fitter CLI calls ``run_benchmark(dataset, backend=..., device=...)``.
    Supporting both forms keeps the integrated experiment API stable while the
    tests live in a single top-level pytest path.
    """

    if dataset is None:
        return run_synthetic_benchmark(
            nt=nt,
            nx=nx,
            ridge_q=ridge_q,
            prefer_device=device if prefer_device is None else prefer_device,
        )
    return run_dataset_benchmark(dataset, backend=backend, device=device)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    return value


def write_report(report: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-npz", type=Path, default=None, help="Optional worker-1/generated dataset .npz")
    parser.add_argument("--output", type=Path, default=Path("experiments/08_fxt_gpu_benchmark/outputs/task2_smoke_metrics.json"))
    parser.add_argument("--backend", choices=("auto", "torch", "numpy"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--no-demo-fallback",
        action="store_true",
        help="Fail instead of using the built-in non-legacy f(t,x) demo when no generator API/path is present.",
    )
    args = parser.parse_args(argv)

    dataset, dataset_source = load_dataset(args.dataset_npz, allow_demo_fallback=not args.no_demo_fallback)
    report = run_benchmark(dataset, backend=args.backend, device=args.device)
    report["dataset_source"] = dataset_source
    write_report(report, args.output)
    print(json.dumps(_json_safe(report), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke
    raise SystemExit(main())
