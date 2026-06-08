#!/usr/bin/env python3
"""Shared strict counterfactual metrics and gate helpers.

The strict benchmark generators use these functions to enforce the same
``U_f`` versus ``U_0`` effect semantics for heat and wave PDE families while
leaving solver details in family-specific adapters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np

EPS = 1e-12


@dataclass(frozen=True)
class EffectThresholds:
    """Default strict counterfactual gates from the ralplan PRD."""

    min_effect_rel_id: float = 0.30
    min_effect_rel_ood: float = 0.30
    min_effect_rel_late_ood: float = 0.25


T = TypeVar("T", bound=Mapping[str, object])


def fmt_float(value: float) -> str:
    """Stable compact float formatting for expression metadata."""

    value = float(value)
    if abs(value) < 5e-12:
        return "0.0"
    return f"{value:.10g}"


def _as_array(values: np.ndarray | Sequence[float]) -> np.ndarray:
    return np.asarray(values, dtype=float)


def finite_array(values: np.ndarray | Sequence[float]) -> bool:
    """Return true only when all array entries are finite."""

    arr = _as_array(values)
    return bool(np.all(np.isfinite(arr)))


def effect_rel(a: np.ndarray | Sequence[float], b: np.ndarray | Sequence[float], eps: float = EPS) -> float:
    """Relative Frobenius effect size ``||a-b|| / max(||a||, ||b||, eps)``."""

    a_arr = _as_array(a)
    b_arr = _as_array(b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"effect_rel requires matching shapes, got {a_arr.shape} and {b_arr.shape}")
    if not finite_array(a_arr) or not finite_array(b_arr):
        return float("nan")
    numerator = float(np.linalg.norm(a_arr - b_arr))
    denominator = max(float(np.linalg.norm(a_arr)), float(np.linalg.norm(b_arr)), float(eps))
    return numerator / denominator


def effect_final_rel(a: np.ndarray | Sequence[float], b: np.ndarray | Sequence[float], eps: float = EPS) -> float:
    """Relative effect on the final saved time slice."""

    a_arr = _as_array(a)
    b_arr = _as_array(b)
    if a_arr.ndim == 0 or b_arr.ndim == 0:
        return effect_rel(a_arr, b_arr, eps=eps)
    return effect_rel(a_arr[-1], b_arr[-1], eps=eps)


def late_ood_slice(values: np.ndarray | Sequence[float], n_id: int) -> np.ndarray:
    """Return the late half of the OOD window from a full ID+OOD trajectory.

    ``n_id`` is the number of rows in the in-distribution window at the start of
    the full trajectory.  The late OOD window is the second half of rows
    ``[n_id:]``.  If an input is too short to have a distinct OOD tail, the
    latest available rows are used instead of returning an empty slice.
    """

    arr = _as_array(values)
    if arr.ndim == 0:
        return arr
    n_rows = arr.shape[0]
    n_id = max(0, min(int(n_id), n_rows - 1))
    ood_len = max(1, n_rows - n_id)
    start = n_id + ood_len // 2
    start = max(0, min(start, n_rows - 1))
    return arr[start:]


def effect_rel_late_ood(
    a: np.ndarray | Sequence[float],
    b: np.ndarray | Sequence[float],
    n_id: int,
    eps: float = EPS,
) -> float:
    """Relative effect over the late half of the OOD trajectory."""

    return effect_rel(late_ood_slice(a, n_id), late_ood_slice(b, n_id), eps=eps)


def effect_corr(a: np.ndarray | Sequence[float], b: np.ndarray | Sequence[float]) -> float | None:
    """Flattened Pearson correlation diagnostic, or ``None`` when degenerate."""

    a_arr = _as_array(a).ravel()
    b_arr = _as_array(b).ravel()
    if a_arr.shape != b_arr.shape or not finite_array(a_arr) or not finite_array(b_arr):
        return None
    if a_arr.size < 2:
        return None
    a_std = float(np.std(a_arr))
    b_std = float(np.std(b_arr))
    if a_std < EPS or b_std < EPS:
        return None
    return float(np.corrcoef(a_arr, b_arr)[0, 1])


def counterfactual_metrics(
    U_forced_ood: np.ndarray,
    U_zero_ood: np.ndarray,
    n_id: int,
    eps: float = EPS,
) -> dict[str, float | None]:
    """Compute strict gate metrics and diagnostics for a full OOD solve."""

    U_f = _as_array(U_forced_ood)
    U_0 = _as_array(U_zero_ood)
    if U_f.shape != U_0.shape:
        raise ValueError(f"counterfactual shapes differ: {U_f.shape} vs {U_0.shape}")
    n_id = max(1, min(int(n_id), U_f.shape[0]))
    U_f_id = U_f[:n_id]
    U_0_id = U_0[:n_id]
    return {
        "effect_rel_id": effect_rel(U_f_id, U_0_id, eps=eps),
        "effect_rel_ood": effect_rel(U_f, U_0, eps=eps),
        "effect_rel_late_ood": effect_rel_late_ood(U_f, U_0, n_id=n_id, eps=eps),
        "effect_final_rel_id": effect_final_rel(U_f_id, U_0_id, eps=eps),
        "effect_final_rel_ood": effect_final_rel(U_f, U_0, eps=eps),
        "effect_corr_id": effect_corr(U_f_id, U_0_id),
        "effect_corr_ood": effect_corr(U_f, U_0),
    }


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def assess_effect_gates(
    metrics: Mapping[str, object],
    thresholds: EffectThresholds = EffectThresholds(),
) -> tuple[bool, str]:
    """Apply strict effect gates in deterministic order."""

    required = (
        ("effect_rel_id", thresholds.min_effect_rel_id, "weak_effect_id"),
        ("effect_rel_ood", thresholds.min_effect_rel_ood, "weak_effect_ood"),
        ("effect_rel_late_ood", thresholds.min_effect_rel_late_ood, "weak_effect_late_ood"),
    )
    for key, threshold, reason in required:
        value = metrics.get(key)
        if not _finite_number(value):
            return False, f"nonfinite_{key}"
        if float(value) < float(threshold):
            return False, reason
    return True, "accepted"


def parse_scale_schedule(text: str | Iterable[float]) -> list[float]:
    """Parse a strictly increasing finite positive f-scale schedule."""

    if isinstance(text, str):
        raw = [part.strip() for part in text.split(",")]
        if any(part == "" for part in raw):
            raise ValueError("f-scale schedule contains an empty item")
        values = [float(part) for part in raw]
    else:
        values = [float(v) for v in text]
    if not values:
        raise ValueError("f-scale schedule must not be empty")
    previous: float | None = None
    for value in values:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("f-scale schedule values must be finite and positive")
        if previous is not None and value <= previous:
            raise ValueError("f-scale schedule must be strictly increasing without duplicates")
        previous = value
    return values


def scale_forcing_values(values: np.ndarray | Sequence[float], scale: float) -> np.ndarray:
    """Scale only the forcing values, not PDE coefficients or IC/BC data."""

    scale = float(scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("f_scale must be finite and positive")
    return _as_array(values) * scale


def scaled_expression(expr: str, scale: float) -> str:
    """Return explicit metadata for a whole-expression forcing scale."""

    return f"({fmt_float(scale)})*({expr})"


def restricted_eval_forcing(expr: str, xs: np.ndarray) -> np.ndarray:
    """Evaluate a repository forcing expression in a restricted NumPy namespace."""

    ns = {
        "x": xs,
        "pi": math.pi,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "np": np,
    }
    out = eval(expr, {"__builtins__": {}}, ns)
    if np.isscalar(out):
        out = np.full_like(xs, float(out), dtype=float)
    arr = np.asarray(out, dtype=float)
    if arr.shape != xs.shape:
        arr = np.broadcast_to(arr, xs.shape).astype(float)
    return arr


def choose_smallest_passing_scale(
    scales: Sequence[float],
    assess_scale: Callable[[float], T],
) -> tuple[T | None, list[T]]:
    """Evaluate scales in order and return the first accepted attempt.

    ``assess_scale`` must return a mapping with an ``accepted`` key.  This helper
    keeps the acceptance policy testable independently of the PDE solvers.
    """

    attempts: list[T] = []
    for scale in scales:
        result = assess_scale(float(scale))
        attempts.append(result)
        if bool(result.get("accepted")):
            return result, attempts
    return None, attempts


def quantiles(values: Iterable[float], probs: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> dict[str, float]:
    """Small JSON-friendly quantile helper for summary files."""

    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return {}
    qs = np.quantile(arr, probs)
    return {f"q{int(p * 100):02d}": float(q) for p, q in zip(probs, qs)}
