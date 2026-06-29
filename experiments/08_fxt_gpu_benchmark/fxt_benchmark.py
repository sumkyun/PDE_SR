"""Synthetic f(t, x) benchmark and GPU-aware baseline fitter.

This experiment intentionally does not reuse the legacy f(x) ID_01 or
experiments/06_large_pde corpora.  It generates small analytic heat-like PDE
surfaces with genuinely time-dependent forcing

    u_t = alpha * u_xx + beta * u + q(t, x),  q(t, x) = gamma * f(t, x),

and fits the identifiable source product q(t, x) rather than claiming a unique
split into gamma and f.  The fitter uses torch on CUDA when available, torch on
CPU when installed without CUDA, and a deterministic NumPy least-squares fallback
when torch is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


Array = np.ndarray
PI = math.pi


@dataclass(frozen=True)
class SyntheticTerm:
    """One separable analytic contribution to u(t, x)."""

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

    The spatial terms are chosen so the two boundary measurements agree under
    the configured lambda.  Lambda is still treated as unknown by the fitter;
    it is estimated from boundary data only.
    """

    ts = np.linspace(0.0, float(t_max), int(nt), dtype=float)
    xs = np.linspace(0.0, 1.0, int(nx), dtype=float)
    u = np.zeros((ts.size, xs.size), dtype=float)
    u_t = np.zeros_like(u)
    u_x = np.zeros_like(u)
    u_xx = np.zeros_like(u)
    term_tuple = tuple(terms)

    for term in term_tuple:
        tv = _time_values(term.time, ts)
        tdv = _time_dt_values(term.time, ts)
        sv = _space_values(term.space, xs, lam)
        sdx = _space_dx_values(term.space, xs, lam)
        sdxx = _space_dxx_values(term.space, xs, lam)
        c = float(term.coefficient)
        u += c * _mesh_product(tv, sv)
        u_t += c * _mesh_product(tdv, sv)
        u_x += c * _mesh_product(tv, sdx)
        u_xx += c * _mesh_product(tv, sdxx)

    q = u_t - float(alpha) * u_xx - float(beta) * u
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
        "terms": [term.__dict__ for term in term_tuple],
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
    except Exception:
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


def run_benchmark(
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


def write_report(report: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
