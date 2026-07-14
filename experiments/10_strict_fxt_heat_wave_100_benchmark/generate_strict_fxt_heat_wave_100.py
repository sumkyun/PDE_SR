#!/usr/bin/env python3
"""Generate a 100-case strict heat+wave f(t,x) benchmark suite.

This generator is intentionally independent from experiment 09.  Every accepted
case stores both the forced solution U_f and the otherwise identical zero-forcing
counterfactual U_0, then gates effect sizes by recomputing strict
counterfactual metrics from those arrays.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gen_data.strict_counterfactual import (  # noqa: E402
    EffectThresholds,
    assess_effect_gates,
    counterfactual_metrics,
    parse_scale_schedule,
    scaled_expression,
)

STRICT_VERSION = "strict_fxt_heat_wave_v1"
SUITE_KIND = "strict heat+wave f(t,x)-only benchmark suite"
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "suite_v1"
F_SCALE_SCHEDULE = "1,2,4,8,16"

MIN_SOURCE_RMS = 0.20
MIN_SOLUTION_RMS = 0.02
MAX_SOLUTION_ABS = 25.0
MAX_GROWTH_RATIO = 12.0
MAX_SOURCE_SOLUTION_CORR = 0.985
MIN_SOURCE_SOLUTION_RESIDUAL = 0.15
MAX_PAIRWISE_SOURCE_CORR = 0.985

Array = np.ndarray
SourceFn = Callable[[Array, Array], Array]


@dataclass(frozen=True)
class SourceSpec:
    case_id: str
    equation_kind: str
    family: str
    shape_bucket: str
    effect_bucket: str
    formula: str
    coefficients: Mapping[str, Any]
    alpha: float
    beta: float
    gamma: float
    seed: int
    term_count: int
    max_freq_x: int
    max_freq_t: int
    func: SourceFn


@dataclass(frozen=True)
class SolveResult:
    u: Array
    f: Array
    q: Array
    oracle_u_xx: Array
    oracle_time_operator: Array
    oracle_u_t: Array | None = None


@dataclass(frozen=True)
class AcceptedCase:
    spec: SourceSpec
    f_scale: float
    t: Array
    x: Array
    train_mask: Array
    id_test_mask: Array
    ood_mask: Array
    forced: SolveResult
    zero: SolveResult
    diagnostics: Mapping[str, float | None]
    effect_metrics: Mapping[str, float | None]
    attempts: Sequence[Mapping[str, Any]]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def _fmt(value: float) -> str:
    value = float(value)
    if abs(value) < 5.0e-12:
        return "0.0"
    return f"{value:.6g}"


def _rms(values: Array) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(arr * arr)))


def _safe_corr(a: Array, b: Array) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom <= 1.0e-20:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _quantiles(values: Iterable[float | None]) -> dict[str, float | None]:
    arr = np.asarray([float(v) for v in values if v is not None and math.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None}
    return {
        "min": float(np.min(arr)),
        "p25": float(np.quantile(arr, 0.25)),
        "median": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "max": float(np.max(arr)),
    }


def _laplacian_matrix(nx: int, dx: float) -> Array:
    n = nx - 2
    mat = np.zeros((n, n), dtype=float)
    diag = -2.0 / (dx * dx)
    off = 1.0 / (dx * dx)
    for i in range(n):
        mat[i, i] = diag
        if i > 0:
            mat[i, i - 1] = off
        if i + 1 < n:
            mat[i, i + 1] = off
    return mat


def _second_derivative(u: Array, x: Array) -> Array:
    dx = float(x[1] - x[0])
    out = np.zeros_like(u, dtype=float)
    out[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
    out[:, 0] = out[:, 1]
    out[:, -1] = out[:, -2]
    return out


def _time_grid(nt_total: int, t_ood_end: float) -> Array:
    return np.linspace(0.0, float(t_ood_end), int(nt_total), dtype=float)


def _space_grid(nx: int) -> Array:
    return np.linspace(0.0, 1.0, int(nx), dtype=float)


def _split_masks(t: Array, t_id_end: float) -> tuple[Array, Array, Array]:
    train_end = 0.70 * float(t_id_end)
    train_mask = t <= train_end + 1.0e-12
    id_test_mask = (t > train_end + 1.0e-12) & (t <= float(t_id_end) + 1.0e-12)
    ood_mask = t > float(t_id_end) + 1.0e-12
    return train_mask, id_test_mask, ood_mask


def _initial_profiles(seed: int, x: Array, equation_kind: str) -> tuple[Array, Array]:
    rng = np.random.default_rng(seed)
    envelope = x * (1.0 - x)
    phase1 = rng.uniform(0.0, 2.0 * math.pi)
    phase2 = rng.uniform(0.0, 2.0 * math.pi)
    amp = 0.18 if equation_kind == "heat" else 0.14
    u0 = amp * envelope * (
        np.sin(math.pi * x + phase1)
        + 0.55 * np.sin(2.0 * math.pi * x + phase2)
        + 0.25 * np.cos(3.0 * math.pi * x + 0.5 * phase1)
    )
    v0 = 0.06 * envelope * (
        np.cos(math.pi * x + phase2) + 0.35 * np.sin(2.0 * math.pi * x + phase1)
    )
    u0[0] = 0.0
    u0[-1] = 0.0
    v0[0] = 0.0
    v0[-1] = 0.0
    if equation_kind == "heat":
        v0[:] = 0.0
    return u0, v0


def _term_formula(term: Mapping[str, Any]) -> str:
    kind = term["kind"]
    amp = _fmt(float(term["amp"]))
    if kind == "poly":
        a = _fmt(float(term["a_t"]))
        b = _fmt(float(term["b_t2"]))
        c = _fmt(float(term["c_x"]))
        return f"{amp}*x*(1-x)*(1+{a}*t+{b}*t^2)*(1+{c}*(x-0.5))"
    if kind == "fourier":
        k = int(term["kx"])
        w = int(term["wt"])
        phase = _fmt(float(term["phase"]))
        base = _fmt(float(term["base"]))
        mix = _fmt(float(term["mix"]))
        return f"{amp}*sin({k}*pi*x)*({base}+sin({w}*pi*t+{phase})+{mix}*cos({w+1}*pi*t))"
    if kind == "cross":
        k = int(term["kx"])
        w = int(term["wt"])
        phase = _fmt(float(term["phase"]))
        m = int(term["mx"])
        mix = _fmt(float(term["mix"]))
        return f"{amp}*sin({k}*pi*x)*sin({w}*pi*t+{phase})*(1+{mix}*cos({m}*pi*x))"
    if kind == "bump":
        t0 = _fmt(float(term["t0"]))
        x0 = _fmt(float(term["x0"]))
        st = _fmt(float(term["st"]))
        sx = _fmt(float(term["sx"]))
        return f"{amp}*x*(1-x)*exp(-((t-{t0})^2/{st}+(x-{x0})^2/{sx}))"
    raise ValueError(f"unknown term kind: {kind}")


def _eval_terms(terms: Sequence[Mapping[str, Any]], t: Array, x: Array) -> Array:
    tt, xx = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(x, dtype=float))
    out = np.zeros_like(tt, dtype=float)
    for term in terms:
        kind = term["kind"]
        amp = float(term["amp"])
        if kind == "poly":
            out += (
                amp
                * xx
                * (1.0 - xx)
                * (1.0 + float(term["a_t"]) * tt + float(term["b_t2"]) * tt * tt)
                * (1.0 + float(term["c_x"]) * (xx - 0.5))
            )
        elif kind == "fourier":
            k = int(term["kx"])
            w = int(term["wt"])
            out += (
                amp
                * np.sin(k * math.pi * xx)
                * (
                    float(term["base"])
                    + np.sin(w * math.pi * tt + float(term["phase"]))
                    + float(term["mix"]) * np.cos((w + 1) * math.pi * tt)
                )
            )
        elif kind == "cross":
            k = int(term["kx"])
            w = int(term["wt"])
            m = int(term["mx"])
            out += (
                amp
                * np.sin(k * math.pi * xx)
                * np.sin(w * math.pi * tt + float(term["phase"]))
                * (1.0 + float(term["mix"]) * np.cos(m * math.pi * xx))
            )
        elif kind == "bump":
            out += (
                amp
                * xx
                * (1.0 - xx)
                * np.exp(
                    -(
                        ((tt - float(term["t0"])) ** 2) / float(term["st"])
                        + ((xx - float(term["x0"])) ** 2) / float(term["sx"])
                    )
                )
            )
        else:
            raise ValueError(f"unknown term kind: {kind}")
    return out


def _make_terms(family: str, rng: np.random.Generator) -> list[dict[str, Any]]:
    def sign_amp(low: float, high: float) -> float:
        return float(rng.choice([-1.0, 1.0]) * rng.uniform(low, high))

    def poly() -> dict[str, Any]:
        return {
            "kind": "poly",
            "amp": sign_amp(1.2, 3.2),
            "a_t": float(rng.uniform(-0.75, 0.85)),
            "b_t2": float(rng.uniform(-0.25, 0.35)),
            "c_x": float(rng.uniform(-0.60, 0.60)),
        }

    def fourier() -> dict[str, Any]:
        return {
            "kind": "fourier",
            "amp": sign_amp(0.45, 1.65),
            "kx": int(rng.integers(1, 5)),
            "wt": int(rng.integers(1, 4)),
            "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "base": float(rng.uniform(0.45, 1.25)),
            "mix": float(rng.uniform(-0.35, 0.35)),
        }

    def cross() -> dict[str, Any]:
        return {
            "kind": "cross",
            "amp": sign_amp(0.45, 1.50),
            "kx": int(rng.integers(1, 5)),
            "wt": int(rng.integers(1, 4)),
            "mx": int(rng.integers(1, 4)),
            "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
            "mix": float(rng.uniform(-0.35, 0.35)),
        }

    def bump() -> dict[str, Any]:
        return {
            "kind": "bump",
            "amp": sign_amp(3.0, 7.5),
            "t0": float(rng.uniform(0.18, 1.45)),
            "x0": float(rng.uniform(0.18, 0.82)),
            "st": float(rng.uniform(0.035, 0.140)),
            "sx": float(rng.uniform(0.018, 0.080)),
        }

    if family == "polynomial":
        choices = [poly(), fourier() if rng.random() < 0.55 else cross()]
        if rng.random() < 0.45:
            choices.append(poly())
    elif family == "fourier":
        choices = [fourier(), fourier()]
        if rng.random() < 0.75:
            choices.append(cross())
        if rng.random() < 0.40:
            choices.append(fourier())
    elif family == "localized":
        choices = [bump(), bump()]
        if rng.random() < 0.65:
            choices.append(fourier())
        if rng.random() < 0.35:
            choices.append(poly())
    elif family == "mixed":
        choices = [poly(), fourier(), bump() if rng.random() < 0.6 else cross()]
        if rng.random() < 0.65:
            choices.append(cross())
        if rng.random() < 0.35:
            choices.append(fourier())
    else:
        raise ValueError(f"unknown family {family!r}")
    return choices[:5]


def _make_source_spec(equation_kind: str, accepted_index: int, candidate_index: int, seed: int) -> SourceSpec:
    rng = np.random.default_rng(seed)
    families = ["polynomial", "fourier", "localized", "mixed"]
    family = families[candidate_index % len(families)]
    terms = _make_terms(family, rng)
    formula = " + ".join(_term_formula(term) for term in terms).replace("+ -", "- ")
    max_freq_x = max([int(term.get("kx", term.get("mx", 1))) for term in terms] + [1])
    max_freq_t = max([int(term.get("wt", 1)) for term in terms] + [1])
    coeffs = {
        "difficulty_profile": "balanced_moderate",
        "term_count": len(terms),
        "max_freq_x": max_freq_x,
        "max_freq_t": max_freq_t,
        "terms": terms,
    }
    alpha_base = 0.014 if equation_kind == "heat" else 0.030
    alpha = float(alpha_base + rng.uniform(0.0, 0.010))
    beta = float(rng.uniform(-0.055, -0.010))
    gamma = float(rng.uniform(0.75, 1.20))
    prefix = "HFXTW" if equation_kind == "heat" else "WFXTW"
    case_id = f"{prefix}_{accepted_index + 1:04d}"

    def source_func(t: Array, x: Array, term_list: Sequence[Mapping[str, Any]] = tuple(terms)) -> Array:
        return _eval_terms(term_list, t, x)

    return SourceSpec(
        case_id=case_id,
        equation_kind=equation_kind,
        family=family,
        shape_bucket=f"balanced_{family}_{len(terms)}term_time_space",
        effect_bucket="counterfactual_forcing_separation",
        formula=formula,
        coefficients=coeffs,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        seed=seed,
        term_count=len(terms),
        max_freq_x=max_freq_x,
        max_freq_t=max_freq_t,
        func=source_func,
    )


def _solve_heat(spec: SourceSpec, t: Array, x: Array, f_scale: float, *, zero_forcing: bool) -> SolveResult:
    dx = float(x[1] - x[0])
    interior_x = x[1:-1]
    lap = _laplacian_matrix(x.size, dx)
    identity = np.eye(interior_x.size, dtype=float)
    linear = float(spec.alpha) * lap + float(spec.beta) * identity
    u0, _ = _initial_profiles(spec.seed, x, spec.equation_kind)
    state = u0[1:-1].copy()
    u = np.zeros((t.size, x.size), dtype=float)
    u[0] = u0
    tt = t[:, None]
    xx = x[None, :]
    base_f = np.asarray(spec.func(tt, xx), dtype=float)
    f = np.zeros_like(base_f) if zero_forcing else float(f_scale) * base_f
    q = float(spec.gamma) * f
    for i in range(t.size - 1):
        h = float(t[i + 1] - t[i])
        rhs = state + h * q[i + 1, 1:-1]
        lhs = identity - h * linear
        state = np.linalg.solve(lhs, rhs)
        u[i + 1, 1:-1] = state
    u_xx = _second_derivative(u, x)
    u_t = float(spec.alpha) * u_xx + float(spec.beta) * u + q
    return SolveResult(u=u, f=f, q=q, oracle_u_xx=u_xx, oracle_time_operator=u_t, oracle_u_t=u_t)


def _solve_wave(spec: SourceSpec, t: Array, x: Array, f_scale: float, *, zero_forcing: bool, substeps: int) -> SolveResult:
    dx = float(x[1] - x[0])
    u0, v0 = _initial_profiles(spec.seed, x, spec.equation_kind)
    u_int = u0[1:-1].copy()
    v_int = v0[1:-1].copy()
    interior_x = x[1:-1]
    u = np.zeros((t.size, x.size), dtype=float)
    vel = np.zeros_like(u)
    u[0] = u0
    vel[0] = v0
    tt = t[:, None]
    xx = x[None, :]
    base_f = np.asarray(spec.func(tt, xx), dtype=float)
    f_snap = np.zeros_like(base_f) if zero_forcing else float(f_scale) * base_f
    q_snap = float(spec.gamma) * f_snap

    def accel(state: Array, time_value: float) -> Array:
        full = np.zeros(x.size, dtype=float)
        full[1:-1] = state
        uxx_int = (full[2:] - 2.0 * full[1:-1] + full[:-2]) / (dx * dx)
        if zero_forcing:
            src = np.zeros_like(state)
        else:
            tt_int = np.full_like(interior_x, float(time_value), dtype=float)
            src = float(spec.gamma) * float(f_scale) * np.asarray(spec.func(tt_int, interior_x), dtype=float)
        return float(spec.alpha) * uxx_int + float(spec.beta) * state + src

    current_time = float(t[0])
    for i in range(t.size - 1):
        snapshot_dt = float(t[i + 1] - t[i])
        dt = snapshot_dt / int(substeps)
        for _ in range(int(substeps)):
            a0 = accel(u_int, current_time)
            v_half = v_int + 0.5 * dt * a0
            u_next = u_int + dt * v_half
            current_time += dt
            a1 = accel(u_next, current_time)
            v_int = v_half + 0.5 * dt * a1
            u_int = u_next
        u[i + 1, 1:-1] = u_int
        vel[i + 1, 1:-1] = v_int
    u_xx = _second_derivative(u, x)
    u_tt = float(spec.alpha) * u_xx + float(spec.beta) * u + q_snap
    return SolveResult(u=u, f=f_snap, q=q_snap, oracle_u_xx=u_xx, oracle_time_operator=u_tt, oracle_u_t=vel)


def _solve(spec: SourceSpec, t: Array, x: Array, f_scale: float, *, zero_forcing: bool, wave_substeps: int) -> SolveResult:
    if spec.equation_kind == "heat":
        return _solve_heat(spec, t, x, f_scale, zero_forcing=zero_forcing)
    if spec.equation_kind == "wave":
        return _solve_wave(spec, t, x, f_scale, zero_forcing=zero_forcing, substeps=wave_substeps)
    raise ValueError(f"unsupported equation_kind {spec.equation_kind!r}")


def _diagnostics(
    *,
    spec: SourceSpec,
    forced: SolveResult,
    zero: SolveResult,
    train_mask: Array,
    n_id: int,
) -> tuple[dict[str, float | None], dict[str, float | None], list[str]]:
    failures: list[str] = []
    metrics = counterfactual_metrics(forced.u, zero.u, n_id=n_id)
    effects_ok, effect_reason = assess_effect_gates(metrics, EffectThresholds())
    if not effects_ok:
        failures.append(effect_reason)
    source_rms = _rms(forced.f[train_mask])
    solution_rms = _rms(forced.u[train_mask])
    solution_max_abs = float(np.max(np.abs(forced.u)))
    time_rms = np.sqrt(np.mean(forced.u * forced.u, axis=1))
    growth_ratio = float(np.max(time_rms) / max(float(np.mean(time_rms)), 1.0e-12))
    corr = abs(_safe_corr(forced.f[train_mask], forced.u[train_mask]))
    residual = float(math.sqrt(max(0.0, 1.0 - min(corr, 1.0) ** 2)))
    time_variance_mean = float(np.var(forced.f, axis=0).mean())
    space_variance_mean = float(np.var(forced.f, axis=1).mean())
    diag: dict[str, float | None] = {
        "source_rms": source_rms,
        "solution_rms": solution_rms,
        "solution_max_abs": solution_max_abs,
        "growth_ratio": growth_ratio,
        "source_solution_max_abs_corr": corr,
        "source_solution_min_shape_residual": residual,
        "time_variance_mean": time_variance_mean,
        "space_variance_mean": space_variance_mean,
        **metrics,
    }
    if not np.all(np.isfinite(forced.u)) or not np.all(np.isfinite(zero.u)) or not np.all(np.isfinite(forced.f)):
        failures.append("nonfinite_array")
    if time_variance_mean <= 1.0e-10:
        failures.append("source_not_time_dependent")
    if space_variance_mean <= 1.0e-10:
        failures.append("source_not_space_dependent")
    if source_rms < MIN_SOURCE_RMS:
        failures.append("source_rms_below_min")
    if solution_rms < MIN_SOLUTION_RMS:
        failures.append("solution_rms_below_min")
    if solution_max_abs > MAX_SOLUTION_ABS:
        failures.append("solution_max_abs_above_max")
    if growth_ratio > MAX_GROWTH_RATIO:
        failures.append("growth_ratio_above_max")
    if corr > MAX_SOURCE_SOLUTION_CORR:
        failures.append("source_solution_corr_above_max")
    if residual < MIN_SOURCE_SOLUTION_RESIDUAL:
        failures.append("source_solution_residual_below_min")
    if spec.term_count < 2 or spec.term_count > 5 or spec.max_freq_x > 4 or spec.max_freq_t > 3:
        failures.append("difficulty_profile_out_of_bounds")
    return diag, metrics, failures


def _attempt_case(
    spec: SourceSpec,
    *,
    t: Array,
    x: Array,
    train_mask: Array,
    n_id: int,
    scales: Sequence[float],
    wave_substeps: int,
) -> tuple[AcceptedCase | None, list[dict[str, Any]]]:
    zero = _solve(spec, t, x, 1.0, zero_forcing=True, wave_substeps=wave_substeps)
    attempts: list[dict[str, Any]] = []
    for scale in scales:
        forced = _solve(spec, t, x, scale, zero_forcing=False, wave_substeps=wave_substeps)
        diag, metrics, failures = _diagnostics(spec=spec, forced=forced, zero=zero, train_mask=train_mask, n_id=n_id)
        record = {
            "f_scale": float(scale),
            "accepted": not failures,
            "reason": "accepted" if not failures else ";".join(failures),
            "effect_metrics": dict(metrics),
            "numerical_diagnostics": {
                key: diag[key]
                for key in (
                    "source_rms",
                    "solution_rms",
                    "solution_max_abs",
                    "growth_ratio",
                    "source_solution_max_abs_corr",
                    "source_solution_min_shape_residual",
                )
            },
        }
        attempts.append(record)
        if not failures:
            train_mask_full, id_test_mask, ood_mask = _split_masks(t, t_id_end=1.0)
            return (
                AcceptedCase(
                    spec=spec,
                    f_scale=float(scale),
                    t=t,
                    x=x,
                    train_mask=train_mask_full,
                    id_test_mask=id_test_mask,
                    ood_mask=ood_mask,
                    forced=forced,
                    zero=zero,
                    diagnostics=diag,
                    effect_metrics=metrics,
                    attempts=tuple(attempts),
                ),
                attempts,
            )
    return None, attempts


def _relative(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _metadata(case: AcceptedCase, suite_root: Path) -> dict[str, Any]:
    spec = case.spec
    name = spec.case_id
    artifacts = {
        "train_grid": _relative(suite_root / "2D" / f"{name}.csv", suite_root),
        "test_id_grid": _relative(suite_root / "2D" / f"{name}_test_id.csv", suite_root),
        "ood_grid": _relative(suite_root / "2D" / f"{name}_ood.csv", suite_root),
        "sr_train": _relative(suite_root / "sr" / name / f"{name}_train.csv", suite_root),
        "sr_test_id": _relative(suite_root / "sr" / name / f"{name}_test_id.csv", suite_root),
        "sr_test_ood": _relative(suite_root / "sr" / name / f"{name}_test_ood.csv", suite_root),
        "provenance_sidecar": _relative(suite_root / "sr" / name / f"{name}_provenance.json", suite_root),
        "arrays": _relative(suite_root / "npz" / f"{name}.npz", suite_root),
    }
    equation = (
        "u_t = alpha*u_xx + beta*u + gamma*f(t,x)"
        if spec.equation_kind == "heat"
        else "u_tt = alpha*u_xx + beta*u + gamma*f(t,x)"
    )
    strict_gate_policy = {
        "name": f"{STRICT_VERSION}_{spec.equation_kind}_effect",
        "strict_version": STRICT_VERSION,
        "equation_kind": spec.equation_kind,
        "thresholds": EffectThresholds().to_dict(),
        "enabled_effect_gates": ["effect_rel_id", "effect_rel_ood", "effect_rel_late_ood"],
        "effect_metric_definition": "strict counterfactual ||U_f-U_0||/max(||U_f||,||U_0||,eps)",
    }
    return {
        "name": name,
        "case_id": name,
        "accepted": True,
        "strict_version": STRICT_VERSION,
        "suite_kind": SUITE_KIND,
        "equation_kind": spec.equation_kind,
        "equation": equation,
        "source_type": "f(t,x)-only time-space source",
        "fxt_only": True,
        "source_variables": ["t", "x"],
        "source_family": spec.family,
        "family_bucket": spec.family,
        "shape_bucket": spec.shape_bucket,
        "effect_bucket": spec.effect_bucket,
        "difficulty_profile": "balanced_moderate",
        "difficulty_constraints": {
            "term_count_min": 2,
            "term_count_max": 5,
            "max_freq_x": 4,
            "max_freq_t": 3,
            "no_discontinuities": True,
            "no_explosive_terms": True,
        },
        "term_count": spec.term_count,
        "max_freq_x": spec.max_freq_x,
        "max_freq_t": spec.max_freq_t,
        "original_f_expr": spec.formula,
        "source_formula": scaled_expression(spec.formula, case.f_scale),
        "time_space_formula": scaled_expression(spec.formula, case.f_scale),
        "scaled_f_expr": scaled_expression(spec.formula, case.f_scale),
        "f_scale": case.f_scale,
        "f_scale_schedule": F_SCALE_SCHEDULE,
        "scale_policy": "smallest whole-expression f_scale passing all hard gates; PDE coefficients, IC, BC, grid, and solver unchanged",
        "attempted_scales": list(case.attempts),
        "coefficients": dict(spec.coefficients),
        "alpha": spec.alpha,
        "beta": spec.beta,
        "gamma": spec.gamma,
        "parameters": {
            "alpha": spec.alpha,
            "beta": spec.beta,
            "gamma": spec.gamma,
            "boundary_condition": "zero_dirichlet",
            "initial_condition_seed": spec.seed,
        },
        "splits": {
            "train": {"t_min": float(case.t[case.train_mask][0]), "t_max": float(case.t[case.train_mask][-1])},
            "test_id": {"t_min": float(case.t[case.id_test_mask][0]), "t_max": float(case.t[case.id_test_mask][-1])},
            "ood": {"t_min": float(case.t[case.ood_mask][0]), "t_max": float(case.t[case.ood_mask][-1])},
            "n_id_for_counterfactual_metrics": int(np.sum(case.train_mask | case.id_test_mask)),
        },
        "counterfactual": "same IC/BC/PDE coefficients/grid/time/solver except f(t,x)=0",
        "counterfactual_artifacts": {
            "forced_array": "npz:u_forced",
            "zero_forcing_array": "npz:u_zero",
            "n_id": int(np.sum(case.train_mask | case.id_test_mask)),
        },
        "strict_gate_policy": strict_gate_policy,
        "gate_policy": strict_gate_policy,
        "effect_metrics": dict(case.effect_metrics),
        "numerical_diagnostics": {
            key: case.diagnostics[key]
            for key in (
                "source_rms",
                "solution_rms",
                "solution_max_abs",
                "growth_ratio",
                "source_solution_max_abs_corr",
                "source_solution_min_shape_residual",
                "time_variance_mean",
                "space_variance_mean",
            )
        },
        "gate_diagnostics": dict(case.diagnostics),
        **{key: case.effect_metrics[key] for key in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood")},
        "source_rms": case.diagnostics["source_rms"],
        "solution_rms": case.diagnostics["solution_rms"],
        "solution_max_abs": case.diagnostics["solution_max_abs"],
        "growth_ratio": case.diagnostics["growth_ratio"],
        "source_solution_max_abs_corr": case.diagnostics["source_solution_max_abs_corr"],
        "source_solution_min_shape_residual": case.diagnostics["source_solution_min_shape_residual"],
        "derivative_source": "solver_trace",
        "parameter_source": "generator_config",
        "time_operator_field": "u_t" if spec.equation_kind == "heat" else "u_tt",
        "artifacts": artifacts,
        "does_not_use_legacy_evidence": True,
        "does_not_use_existing_benchmarks": True,
        "uses_legacy_evidence": False,
        "legacy_paths_read": [],
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde", "experiment-09 outputs", "legacy f(x)-only corpora"],
        "provenance": {
            "generator_path": "experiments/10_strict_fxt_heat_wave_100_benchmark/generate_strict_fxt_heat_wave_100.py",
            "requirements_spec": ".omx/specs/deep-interview-benchmark-100-fxt.md",
            "guideline": "omx_wiki/benchmark-production-guidelines.md",
            "input_data_sources": ["closed_form_f_t_x_formulas", "local_numpy_pde_solvers"],
            "legacy_paths_read": [],
        },
    }


def _rows(case: AcceptedCase, mask: Array) -> Iterable[dict[str, float]]:
    forced = case.forced
    zero = case.zero
    for ti in np.where(mask)[0]:
        for xi in range(case.x.size):
            yield {
                "t": float(case.t[ti]),
                "x": float(case.x[xi]),
                "u": float(forced.u[ti, xi]),
                "u_zero": float(zero.u[ti, xi]),
                "f": float(forced.f[ti, xi]),
                "q": float(forced.q[ti, xi]),
                "oracle_u_xx": float(forced.oracle_u_xx[ti, xi]),
                "oracle_time_operator": float(forced.oracle_time_operator[ti, xi]),
            }


def _write_csv(path: Path, rows: Iterable[Mapping[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["t", "x", "u", "u_zero", "f", "q", "oracle_u_xx", "oracle_time_operator"]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{float(row[key]):.12g}" for key in fieldnames})


def _write_case(case: AcceptedCase, suite_root: Path) -> dict[str, Any]:
    suite_root.mkdir(parents=True, exist_ok=True)
    name = case.spec.case_id
    metadata = _metadata(case, suite_root)
    _write_csv(suite_root / "2D" / f"{name}.csv", _rows(case, case.train_mask))
    _write_csv(suite_root / "2D" / f"{name}_test_id.csv", _rows(case, case.id_test_mask))
    _write_csv(suite_root / "2D" / f"{name}_ood.csv", _rows(case, case.ood_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_train.csv", _rows(case, case.train_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_test_id.csv", _rows(case, case.id_test_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_test_ood.csv", _rows(case, case.ood_mask))
    sidecar = {
        "case_id": name,
        "equation_kind": case.spec.equation_kind,
        "derivative_source": "solver_trace",
        "parameter_source": "generator_config",
        "boundary_condition": "zero_dirichlet",
        "time_operator_field": metadata["time_operator_field"],
        "counterfactual": metadata["counterfactual"],
        "oracle_fields": ["oracle_u_xx", "oracle_time_operator"],
        "does_not_use_legacy_evidence": True,
    }
    sidecar_path = suite_root / "sr" / name / f"{name}_provenance.json"
    sidecar_path.write_text(json.dumps(_json_safe(sidecar), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (suite_root / "json").mkdir(parents=True, exist_ok=True)
    (suite_root / "json" / f"{name}.json").write_text(
        json.dumps(_json_safe(metadata), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (suite_root / "npz").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        suite_root / "npz" / f"{name}.npz",
        t=case.t,
        x=case.x,
        train_mask=case.train_mask,
        id_test_mask=case.id_test_mask,
        ood_mask=case.ood_mask,
        u_forced=case.forced.u,
        u_zero=case.zero.u,
        f=case.forced.f,
        q=case.forced.q,
        oracle_u_xx=case.forced.oracle_u_xx,
        oracle_time_operator=case.forced.oracle_time_operator,
        oracle_u_t=np.zeros_like(case.forced.u) if case.forced.oracle_u_t is None else case.forced.oracle_u_t,
        metadata_json=json.dumps(_json_safe(metadata), sort_keys=True),
    )
    return metadata


def _assert_safe_output_root(output_root: Path, *, overwrite: bool) -> None:
    resolved = output_root.resolve()
    forbidden_tokens = {"ID_01", "06_large_pde", "09_strict_fxt_heat_benchmark"}
    if any(token in str(resolved) for token in forbidden_tokens):
        raise ValueError(f"refusing to write benchmark into forbidden/legacy path: {resolved}")
    if overwrite:
        experiment_root = Path(__file__).resolve().parent.resolve()
        forbidden_roots = {Path("/").resolve(), Path.home().resolve(), REPO_ROOT.resolve(), experiment_root}
        if resolved in forbidden_roots:
            raise ValueError(f"refusing destructive overwrite of protected path: {resolved}")
        if not resolved.is_relative_to(experiment_root):
            raise ValueError(
                "refusing destructive overwrite outside the strict heat+wave benchmark experiment root: "
                f"{resolved}"
            )
    if resolved.exists() and any(resolved.iterdir()) and not overwrite:
        raise ValueError(f"output root already exists and is non-empty: {resolved}; pass --overwrite to replace it")


def _source_shape(case: AcceptedCase) -> Array:
    vec = np.asarray(case.forced.f, dtype=float).reshape(-1)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1.0e-12)


def _family_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = {"heat": Counter(), "wave": Counter()}
    for row in records:
        out[str(row["equation_kind"])][str(row["source_family"])] += 1
    return {eq: dict(counter) for eq, counter in out.items()}


def _pairwise_corr_max(vectors: Sequence[Array]) -> float:
    best = 0.0
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            best = max(best, abs(_safe_corr(vectors[i], vectors[j])))
    return float(best)


def generate_suite(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    target_count: int = 100,
    heat_target: int = 50,
    wave_target: int = 50,
    seed: int = 20260701,
    nt_total: int = 65,
    nx: int = 49,
    t_id_end: float = 1.0,
    t_ood_end: float = 1.6,
    wave_substeps: int = 5,
    max_candidates_per_equation: int = 2000,
    overwrite: bool = False,
) -> dict[str, Any]:
    if heat_target + wave_target != target_count:
        raise ValueError("heat_target + wave_target must equal target_count")
    _assert_safe_output_root(output_root, overwrite=overwrite)
    if output_root.exists() and overwrite:
        import shutil

        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    t = _time_grid(nt_total, t_ood_end)
    x = _space_grid(nx)
    train_mask, id_test_mask, ood_mask = _split_masks(t, t_id_end)
    n_id = int(np.sum(train_mask | id_test_mask))
    scales = parse_scale_schedule(F_SCALE_SCHEDULE)
    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    source_vectors: list[Array] = []
    equation_targets = {"heat": int(heat_target), "wave": int(wave_target)}
    accepted_by_equation = {"heat": 0, "wave": 0}

    for equation_kind, eq_target in equation_targets.items():
        candidate_index = 0
        while accepted_by_equation[equation_kind] < eq_target:
            if candidate_index >= max_candidates_per_equation:
                raise RuntimeError(f"{equation_kind}: exhausted candidate budget before reaching target {eq_target}")
            case_seed = int(seed + (0 if equation_kind == "heat" else 100000) + candidate_index * 37)
            spec = _make_source_spec(
                equation_kind=equation_kind,
                accepted_index=accepted_by_equation[equation_kind],
                candidate_index=candidate_index,
                seed=case_seed,
            )
            candidate_index += 1
            accepted_case, attempts = _attempt_case(
                spec,
                t=t,
                x=x,
                train_mask=train_mask,
                n_id=n_id,
                scales=scales,
                wave_substeps=wave_substeps,
            )
            if accepted_case is None:
                rejected_records.append(
                    {
                        "case_id": spec.case_id,
                        "equation_kind": equation_kind,
                        "source_family": spec.family,
                        "accepted": False,
                        "reason": attempts[-1]["reason"] if attempts else "no_attempts",
                        "attempted_scales": attempts,
                        "original_f_expr": spec.formula,
                    }
                )
                continue
            vector = _source_shape(accepted_case)
            too_similar = False
            for previous in source_vectors:
                if abs(_safe_corr(vector, previous)) >= MAX_PAIRWISE_SOURCE_CORR:
                    too_similar = True
                    break
            if too_similar:
                rejected_records.append(
                    {
                        "case_id": spec.case_id,
                        "equation_kind": equation_kind,
                        "source_family": spec.family,
                        "accepted": False,
                        "reason": "pairwise_source_shape_corr_above_max",
                        "attempted_scales": attempts,
                        "original_f_expr": spec.formula,
                    }
                )
                continue
            _write_case(accepted_case, output_root)
            source_vectors.append(vector)
            accepted_by_equation[equation_kind] += 1
            accepted_records.append(
                {
                    "name": spec.case_id,
                    "equation_kind": equation_kind,
                    "source_family": spec.family,
                    "shape_bucket": spec.shape_bucket,
                    "effect_bucket": spec.effect_bucket,
                    "difficulty_profile": "balanced_moderate",
                    "term_count": spec.term_count,
                    "f_scale": accepted_case.f_scale,
                    "effect_rel_id": accepted_case.effect_metrics["effect_rel_id"],
                    "effect_rel_ood": accepted_case.effect_metrics["effect_rel_ood"],
                    "effect_rel_late_ood": accepted_case.effect_metrics["effect_rel_late_ood"],
                    "metadata": f"json/{spec.case_id}.json",
                    "arrays": f"npz/{spec.case_id}.npz",
                }
            )

    rejection_reasons = Counter(str(row.get("reason", "unknown")) for row in rejected_records)
    summary = {
        "suite_id": "experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1",
        "suite_version": STRICT_VERSION,
        "strict_version": STRICT_VERSION,
        "benchmark_kind": SUITE_KIND,
        "suite_kind": SUITE_KIND,
        "fxt_only": True,
        "generated_at": _utc_now(),
        "generator": "experiments/10_strict_fxt_heat_wave_100_benchmark/generate_strict_fxt_heat_wave_100.py",
        "requirements_spec": ".omx/specs/deep-interview-benchmark-100-fxt.md",
        "guideline": "omx_wiki/benchmark-production-guidelines.md",
        "target_count": int(target_count),
        "accepted_count": len(accepted_records),
        "heat_count": accepted_by_equation["heat"],
        "wave_count": accepted_by_equation["wave"],
        "rejected_count": len(rejected_records),
        "rejection_reasons": dict(rejection_reasons),
        "accepted": accepted_records,
        "families": _family_counts(accepted_records),
        "difficulty_profile": "balanced_moderate",
        "difficulty_policy": {
            "term_count_min": 2,
            "term_count_max": 5,
            "max_freq_x": 4,
            "max_freq_t": 3,
            "allowed_families": ["polynomial", "fourier", "localized", "mixed"],
            "discontinuous_terms_allowed": False,
            "explosive_terms_allowed": False,
        },
        "strict_gate_policy": {
            "effect_metric_definition": "strict counterfactual ||U_f-U_0||/max(||U_f||,||U_0||,eps), recomputable from npz arrays",
            "thresholds": EffectThresholds().to_dict(),
            "min_source_rms": MIN_SOURCE_RMS,
            "min_solution_rms": MIN_SOLUTION_RMS,
            "max_solution_abs": MAX_SOLUTION_ABS,
            "max_growth_ratio": MAX_GROWTH_RATIO,
            "source_solution_corr_max": MAX_SOURCE_SOLUTION_CORR,
            "source_solution_residual_min": MIN_SOURCE_SOLUTION_RESIDUAL,
            "pairwise_source_shape_corr_max": MAX_PAIRWISE_SOURCE_CORR,
        },
        "scale_policy": {
            "f_scale_schedule": F_SCALE_SCHEDULE,
            "selection": "smallest passing whole-expression f_scale",
        },
        "grid": {
            "nt_total": int(nt_total),
            "nx": int(nx),
            "t_id_end": float(t_id_end),
            "t_ood_end": float(t_ood_end),
            "wave_substeps_per_snapshot": int(wave_substeps),
        },
        "splits": {
            "train": "t <= 0.70*t_id_end",
            "test_id": "0.70*t_id_end < t <= t_id_end",
            "ood": "t > t_id_end",
            "n_id_for_counterfactual_metrics": n_id,
        },
        "metric_quantiles": {
            metric: _quantiles(row.get(metric) for row in accepted_records)
            for metric in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood", "f_scale")
        },
        "diversity_diagnostics": {
            "pairwise_source_shape_corr_max_observed": _pairwise_corr_max(source_vectors),
            "pairwise_source_shape_corr_threshold": MAX_PAIRWISE_SOURCE_CORR,
            "unique_shape_buckets": len({row["shape_bucket"] for row in accepted_records}),
            "unique_source_skeletons": len({(row["source_family"], row["term_count"], row["equation_kind"]) for row in accepted_records}),
        },
        "counterfactual_contract": "Every accepted case stores U_f and U_0 generated with identical IC/BC/PDE/grid/time/solver except f(t,x)=0, and effect metrics are verifier-recomputed from those arrays.",
        "does_not_use_legacy_evidence": True,
        "does_not_use_existing_benchmarks": True,
        "uses_legacy_evidence": False,
        "legacy_paths_read": [],
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde", "experiments/09_strict_fxt_heat_benchmark", "legacy f(x)-only corpora"],
        "non_goals_observed": [
            "no_llm_sr_runs",
            "no_derivative_arms",
            "no_legacy_mutation",
            "no_gate_weakening",
            "no_huge_grids",
        ],
    }
    (output_root / "summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_root / "rejected.json").write_text(
        json.dumps(_json_safe({"rejected_count": len(rejected_records), "records": rejected_records}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "README.md").write_text(
        "# strict_fxt_heat_wave_v1 generated suite\n\n"
        "Generated by `experiments/10_strict_fxt_heat_wave_100_benchmark/generate_strict_fxt_heat_wave_100.py`.\n\n"
        "This suite contains 100 accepted heat+wave f(t,x) cases. Every accepted case stores `U_f` and `U_0` arrays and passes strict counterfactual gates recomputed from those arrays.\n",
        encoding="utf-8",
    )
    if len(accepted_records) != target_count:
        raise RuntimeError(f"accepted_count {len(accepted_records)} != target_count {target_count}")
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--target-count", type=int, default=100)
    parser.add_argument("--heat-target", type=int, default=50)
    parser.add_argument("--wave-target", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument("--nt-total", type=int, default=65)
    parser.add_argument("--nx", type=int, default=49)
    parser.add_argument("--t-id-end", type=float, default=1.0)
    parser.add_argument("--t-ood-end", type=float, default=1.6)
    parser.add_argument("--wave-substeps", type=int, default=5)
    parser.add_argument("--max-candidates-per-equation", type=int, default=2000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    summary = generate_suite(
        args.output_root,
        target_count=args.target_count,
        heat_target=args.heat_target,
        wave_target=args.wave_target,
        seed=args.seed,
        nt_total=args.nt_total,
        nx=args.nx,
        t_id_end=args.t_id_end,
        t_ood_end=args.t_ood_end,
        wave_substeps=args.wave_substeps,
        max_candidates_per_equation=args.max_candidates_per_equation,
        overwrite=args.overwrite,
    )
    print(
        json.dumps(
            _json_safe(
                {
                    "ok": True,
                    "summary_path": str(args.output_root / "summary.json"),
                    "accepted_count": summary["accepted_count"],
                    "heat_count": summary["heat_count"],
                    "wave_count": summary["wave_count"],
                    "rejected_count": summary["rejected_count"],
                }
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
