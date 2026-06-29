"""Derivative-source ablation utilities for observed ``u(t, x)`` grids.

The strict arm in this module is intentionally array-in/array-out: callers pass
``(ts, xs, U)`` that were already loaded from an observed grid, plus an explicit
experiment-harness derivative kind (``heat`` or ``wave``).  The strict transform
never reads metadata, solver traces, SR CSVs, sidecars, or hidden formulas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


DERIVATIVE_SOURCE_ALIASES = {
    "sr_csv": "precomputed_residual_dataset",
    "solver_trace": "trace_rhs_oracle_residual",
    "rhs_sidecar": "trace_rhs_oracle_residual",
    "forward": "forward_none",
    "joint_forward": "joint_forward_none",
}


@dataclass(frozen=True)
class DerivativeFields:
    """Finite-difference fields computed from an observed grid only."""

    derivative_source: str
    numerical_method: str
    parameter_source: str
    equation_kind: str
    ts: np.ndarray
    xs: np.ndarray
    U: np.ndarray
    interior_ts: np.ndarray
    interior_xs: np.ndarray
    u_interior: np.ndarray
    time_derivative: np.ndarray
    u_xx: np.ndarray
    ux_left: np.ndarray
    ux_right: np.ndarray
    smoothing_method: str | None = None
    smoothing_params: Mapping[str, Any] | None = None

    def provenance(self) -> dict[str, Any]:
        return {
            "derivative_source": self.derivative_source,
            "numerical_method": self.numerical_method,
            "parameter_source": self.parameter_source,
            "equation_kind": self.equation_kind,
            "smoothing_method": self.smoothing_method,
            "smoothing_params": dict(self.smoothing_params or {}),
        }


@dataclass(frozen=True)
class OracleResidualResult:
    """Residual/source target built from derivative fields plus oracle scalars."""

    derivative_source: str
    parameter_source: str
    h_grid: np.ndarray
    h_by_x: np.ndarray
    f_by_x: np.ndarray | None
    g_series: np.ndarray | None
    provenance: Mapping[str, Any]


def normalize_derivative_source(label: str, parameter_source: str | None = None) -> str:
    """Normalize legacy derivative-source labels to the canonical plan enum."""

    if label == "posthoc_fd":
        return (
            "posthoc_fd_oracle_residual"
            if parameter_source == "oracle_metadata"
            else "posthoc_fd_derivatives_only"
        )
    if label == "posthoc_smoothed_fd":
        return "posthoc_smoothed_fd_oracle_residual"
    return DERIVATIVE_SOURCE_ALIASES.get(label, label)


def _as_1d_float(name: str, values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 3:
        raise ValueError(f"{name} must be a 1D array with at least 3 points")
    return arr


def _as_grid(ts: np.ndarray, xs: np.ndarray, U: Any) -> np.ndarray:
    arr = np.asarray(U, dtype=float)
    if arr.shape != (ts.size, xs.size):
        raise ValueError(f"U shape {arr.shape} does not match (len(ts), len(xs)) {(ts.size, xs.size)}")
    if ts.size < 3 or xs.size < 3:
        raise ValueError("U must contain at least 3 time and 3 spatial points")
    return arr


def _uniform_step(name: str, values: np.ndarray) -> float:
    diffs = np.diff(values)
    if np.any(diffs == 0):
        raise ValueError(f"{name} grid contains duplicate points")
    step = float(diffs[0])
    if not np.allclose(diffs, step, rtol=1e-5, atol=1e-12):
        raise ValueError(f"{name} grid must be uniform for finite differences")
    return step


def _smooth_grid(U: np.ndarray, method: str | None, params: Mapping[str, Any] | None) -> tuple[np.ndarray, str | None, dict[str, Any]]:
    if method is None:
        return U, None, {}
    if method != "gaussian":
        raise ValueError(f"Unsupported smoothing method: {method}")
    smoothing_params = dict(params or {})
    sigma = smoothing_params.get("sigma", 0.75)
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError as exc:  # pragma: no cover - scipy is a project dependency
        raise RuntimeError("scipy is required for gaussian smoothing") from exc
    return gaussian_filter(U, sigma=sigma, mode="nearest"), "gaussian", {"sigma": sigma}


def compute_posthoc_derivatives(
    ts: Any,
    xs: Any,
    U: Any,
    *,
    equation_kind: str,
    smoothing: Mapping[str, Any] | None = None,
) -> DerivativeFields:
    """Compute derivative fields from observed ``(ts, xs, U)`` only.

    ``equation_kind`` is an explicit experiment-harness config value.  This
    function must not infer it from dataset metadata or formula labels.
    """

    kind = str(equation_kind).lower()
    if kind not in {"heat", "wave"}:
        raise ValueError("equation_kind must be 'heat' or 'wave'")

    ts_arr = _as_1d_float("ts", ts)
    xs_arr = _as_1d_float("xs", xs)
    U_arr = _as_grid(ts_arr, xs_arr, U)
    dt = _uniform_step("ts", ts_arr)
    dx = _uniform_step("xs", xs_arr)

    smoothing_method = None
    smoothing_params: dict[str, Any] = {}
    U_work = U_arr
    derivative_source = "posthoc_fd_derivatives_only"
    if smoothing:
        smoothing_method = str(smoothing.get("method", "gaussian"))
        U_work, smoothing_method, smoothing_params = _smooth_grid(U_arr, smoothing_method, smoothing)
        derivative_source = "posthoc_smoothed_fd_oracle_residual"

    if kind == "wave":
        time_derivative = (U_work[2:, 1:-1] - 2.0 * U_work[1:-1, 1:-1] + U_work[:-2, 1:-1]) / (dt * dt)
    else:
        time_derivative = (U_work[2:, 1:-1] - U_work[:-2, 1:-1]) / (2.0 * dt)
    u_xx = (U_work[1:-1, 2:] - 2.0 * U_work[1:-1, 1:-1] + U_work[1:-1, :-2]) / (dx * dx)
    ux_left = (-3.0 * U_work[1:-1, 0] + 4.0 * U_work[1:-1, 1] - U_work[1:-1, 2]) / (2.0 * dx)
    ux_right = (3.0 * U_work[1:-1, -1] - 4.0 * U_work[1:-1, -2] + U_work[1:-1, -3]) / (2.0 * dx)

    return DerivativeFields(
        derivative_source=derivative_source,
        numerical_method="central_fd_2nd_order_interior__one_sided_2nd_order_boundary",
        parameter_source="none",
        equation_kind=kind,
        ts=ts_arr.copy(),
        xs=xs_arr.copy(),
        U=U_arr.copy(),
        interior_ts=ts_arr[1:-1].copy(),
        interior_xs=xs_arr[1:-1].copy(),
        u_interior=U_work[1:-1, 1:-1].copy(),
        time_derivative=np.asarray(time_derivative, dtype=float),
        u_xx=np.asarray(u_xx, dtype=float),
        ux_left=np.asarray(ux_left, dtype=float),
        ux_right=np.asarray(ux_right, dtype=float),
        smoothing_method=smoothing_method,
        smoothing_params=smoothing_params,
    )


def build_oracle_residual(
    fields: DerivativeFields,
    *,
    alpha: float,
    beta: float,
    gamma: float | None = None,
    lam: float | None = None,
    s_left: float = 1.0,
    s_right: float = 1.0,
) -> OracleResidualResult:
    """Build residual/source diagnostics from fields plus oracle scalars."""

    h_grid = fields.time_derivative - float(alpha) * fields.u_xx - float(beta) * fields.u_interior
    h_by_x = np.mean(h_grid, axis=0)
    f_by_x = h_by_x / float(gamma) if gamma not in (None, 0.0) else None
    g_series = None
    if lam is not None:
        left = float(s_left) * fields.ux_left + float(lam) * fields.U[1:-1, 0]
        right = float(s_right) * fields.ux_right + float(lam) * fields.U[1:-1, -1]
        g_series = 0.5 * (left + right)

    provenance = fields.provenance()
    provenance.update(
        {
            "derivative_source": (
                "posthoc_smoothed_fd_oracle_residual"
                if fields.smoothing_method
                else "posthoc_fd_oracle_residual"
            ),
            "parameter_source": "oracle_metadata",
        }
    )
    return OracleResidualResult(
        derivative_source=str(provenance["derivative_source"]),
        parameter_source="oracle_metadata",
        h_grid=np.asarray(h_grid, dtype=float),
        h_by_x=np.asarray(h_by_x, dtype=float),
        f_by_x=None if f_by_x is None else np.asarray(f_by_x, dtype=float),
        g_series=None if g_series is None else np.asarray(g_series, dtype=float),
        provenance=provenance,
    )


def nmse(pred: Any, truth: Any) -> float | None:
    pred_arr = np.asarray(pred, dtype=float)
    truth_arr = np.asarray(truth, dtype=float)
    denom = float(np.sum(truth_arr**2))
    if denom == 0.0:
        return None
    return float(np.sum((pred_arr - truth_arr) ** 2) / denom)


def derivative_status(metric: float | None, *, equation_kind: str, trace_available: bool, threshold: float = 1e-1) -> str:
    """Return the planned status label for derivative diagnostics."""

    if equation_kind != "wave":
        return "ok"
    if not trace_available:
        return "unverified_wave_second_time_derivative"
    if metric is not None and metric > threshold:
        return "noisy"
    return "ok"
