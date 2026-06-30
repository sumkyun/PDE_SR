#!/usr/bin/env python3
"""Generate a strict heat-equation benchmark suite with true f(t,x) sources.

This suite is intentionally separate from the earlier experiment-08 smoke code.
It creates new analytic/numerical data from explicit f(t,x) formulas only and
writes a strict-v3-style artifact layout that can be verified without reading
legacy ID_01, experiments/06_large_pde, or f(x)-only benchmark evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

STRICT_VERSION = "strict_fxt_heat_v1"
SUITE_KIND = "strict f(t,x)-only heat benchmark suite"
DEFAULT_SUITE_DIR = Path(__file__).resolve().parent / "suite_v1"
FORBIDDEN_LEGACY_EVIDENCE = ("ID_01", "experiments/06_large_pde", "legacy f(x)", "f(x)-only")
EFFECT_ID_MIN = 0.30
EFFECT_OOD_MIN = 0.30
EFFECT_LATE_OOD_MIN = 0.25
MIN_SOURCE_RMS = 0.20
MIN_SOLUTION_RMS = 0.02
MAX_SOLUTION_ABS = 25.0
MAX_GROWTH_RATIO = 12.0
MAX_SOURCE_SOLUTION_CORR = 0.985
MIN_SOURCE_SOLUTION_RESIDUAL = 0.15

Array = np.ndarray
SourceFn = Callable[[Array, Array], Array]


def _derivative_arm_specs() -> list[dict[str, Any]]:
    """G002 derivative/baseline arm policy recorded in generated summaries."""

    return [
        {
            "name": "oracle_derivatives",
            "kind": "oracle_upper_bound",
            "allowed_inputs": ["oracle_u_t", "oracle_u_xx", "t", "x", "u"],
            "reads_oracle_derivatives": True,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": True,
            "strict_u_t_x_only": False,
        },
        {
            "name": "raw_finite_difference",
            "kind": "strict_observed_derivative",
            "allowed_inputs": ["u", "t", "x", "finite_difference_config"],
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": False,
            "strict_u_t_x_only": True,
        },
        {
            "name": "smoothed_finite_difference",
            "kind": "strict_observed_derivative",
            "allowed_inputs": ["u", "t", "x", "smoothing_config", "finite_difference_config"],
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": False,
            "strict_u_t_x_only": True,
            "smoothing_config": {"filter": "gaussian", "sigma_t": 1.0, "sigma_x": 1.0, "mode": "nearest"},
        },
        {
            "name": "nn_pinn_ad_surrogate",
            "kind": "strict_observed_neural_ad_derivative",
            "allowed_inputs": ["u", "t", "x", "harness_config", "nn_training_config"],
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": False,
            "strict_u_t_x_only": True,
            "trains_neural_surrogate": True,
            "uses_autodiff_derivatives": True,
            "full_physics_pinn": False,
            "physics_residual_used": False,
        },
        {
            "name": "joint_forward_baseline",
            "kind": "no_derivative_target_baseline",
            "allowed_inputs": ["u", "t", "x", "harness_config", "forward_solver_config"],
            "reads_oracle_derivatives": False,
            "reads_true_formula": False,
            "reads_true_coefficients": False,
            "reads_hidden_sidecars": False,
            "uses_derivative_target": False,
            "strict_u_t_x_only": True,
            "derivative_fields_emitted": False,
        },
    ]


@dataclass(frozen=True)
class SourceSpec:
    case_id: str
    family: str
    shape_bucket: str
    effect_bucket: str
    formula: str
    coefficients: Mapping[str, float]
    alpha: float
    beta: float
    gamma: float
    func: SourceFn


@dataclass(frozen=True)
class GeneratedCase:
    spec: SourceSpec
    t: Array
    x: Array
    train_mask: Array
    id_test_mask: Array
    ood_mask: Array
    u: Array
    f: Array
    q: Array
    oracle_u_t: Array
    oracle_u_xx: Array
    oracle_u_x: Array
    diagnostics: Mapping[str, float]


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


def _rms(arr: Array) -> float:
    return float(np.sqrt(np.mean(np.asarray(arr, dtype=float) ** 2)))


def _safe_corr(a: Array, b: Array) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom <= 1.0e-20:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _space_laplacian_matrix(nx: int, dx: float) -> Array:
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


def _rk4_integrate(spec: SourceSpec, t: Array, x: Array) -> tuple[Array, Array, Array, Array, Array]:
    """Solve u_t = alpha*u_xx + beta*u + gamma*f(t,x) with zero Dirichlet boundaries."""

    dx = float(x[1] - x[0])
    interior_x = x[1:-1]
    lap = _space_laplacian_matrix(x.size, dx)
    state = np.zeros((t.size, interior_x.size), dtype=float)
    identity = np.eye(interior_x.size, dtype=float)
    linear = float(spec.alpha) * lap + float(spec.beta) * identity

    def forcing(time: float) -> Array:
        tt = np.full_like(interior_x, float(time), dtype=float)
        return float(spec.gamma) * np.asarray(spec.func(tt, interior_x), dtype=float)

    # Backward Euler keeps the heat solve stable at strict-suite grid sizes.
    # The oracle u_t field below is still computed from the PDE identity.
    for i in range(t.size - 1):
        h = float(t[i + 1] - t[i])
        lhs = identity - h * linear
        rhs_vec = state[i] + h * forcing(float(t[i + 1]))
        state[i + 1] = np.linalg.solve(lhs, rhs_vec)

    u = np.zeros((t.size, x.size), dtype=float)
    u[:, 1:-1] = state
    tt = t[:, None]
    xx = x[None, :]
    f = np.asarray(spec.func(tt, xx), dtype=float)
    q = float(spec.gamma) * f
    u_xx = np.zeros_like(u)
    u_xx[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
    u_x = np.zeros_like(u)
    u_x[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2.0 * dx)
    u_x[:, 0] = (u[:, 1] - u[:, 0]) / dx
    u_x[:, -1] = (u[:, -1] - u[:, -2]) / dx
    u_t = float(spec.alpha) * u_xx + float(spec.beta) * u + q
    return u, f, q, u_t, u_xx, u_x


def _source_specs() -> list[SourceSpec]:
    pi = math.pi

    def polynomial(t: Array, x: Array) -> Array:
        return 4.8 * (1.0 + 0.35 * t + 0.18 * t**2) * x * (1.0 - x) * (1.0 + 0.45 * (x - 0.5))

    def fourier(t: Array, x: Array) -> Array:
        return 1.7 * np.sin(pi * x) * (1.1 + np.sin(2.0 * pi * t)) + 0.65 * np.sin(3.0 * pi * x) * np.cos(1.5 * pi * t)

    def localized(t: Array, x: Array) -> Array:
        bump_a = np.exp(-((t - 0.52) ** 2 / 0.055 + (x - 0.32) ** 2 / 0.030))
        bump_b = np.exp(-((t - 1.18) ** 2 / 0.075 + (x - 0.70) ** 2 / 0.045))
        return 6.0 * x * (1.0 - x) * (bump_a - 0.70 * bump_b)

    def mixed(t: Array, x: Array) -> Array:
        envelope = x * (1.0 - x) * (1.0 + 0.25 * np.cos(2.0 * pi * x))
        temporal = 1.2 + 0.45 * t + 0.55 * np.sin(2.5 * pi * t)
        return 4.2 * envelope * temporal + 0.42 * np.sin(2.0 * pi * x) * np.sin(pi * t)

    return [
        SourceSpec(
            case_id="HFXT_POLY_001",
            family="polynomial",
            shape_bucket="smooth_polynomial_space_time_product",
            effect_bucket="persistent_id_ood_forcing",
            formula="4.8*(1+0.35*t+0.18*t^2)*x*(1-x)*(1+0.45*(x-0.5))",
            coefficients={"c0": 4.8, "t": 0.35, "t2": 0.18, "x_tilt": 0.45},
            alpha=0.020,
            beta=-0.040,
            gamma=1.00,
            func=polynomial,
        ),
        SourceSpec(
            case_id="HFXT_FOURIER_001",
            family="fourier",
            shape_bucket="multi_mode_fourier_time_space",
            effect_bucket="oscillatory_id_ood_forcing",
            formula="1.7*sin(pi*x)*(1.1+sin(2*pi*t))+0.65*sin(3*pi*x)*cos(1.5*pi*t)",
            coefficients={"sin_pi_x": 1.7, "sin_2pi_t": 1.0, "sin_3pi_x_cos_1p5pi_t": 0.65},
            alpha=0.018,
            beta=-0.025,
            gamma=0.90,
            func=fourier,
        ),
        SourceSpec(
            case_id="HFXT_LOCALIZED_001",
            family="localized",
            shape_bucket="two_time_space_gaussian_bumps",
            effect_bucket="localized_id_and_ood_bumps",
            formula="6*x*(1-x)*(exp(-((t-0.52)^2/0.055+(x-0.32)^2/0.030))-0.70*exp(-((t-1.18)^2/0.075+(x-0.70)^2/0.045)))",
            coefficients={"bump_train": 6.0, "bump_ood": -4.2, "t0_train": 0.52, "t0_ood": 1.18},
            alpha=0.016,
            beta=-0.035,
            gamma=1.10,
            func=localized,
        ),
        SourceSpec(
            case_id="HFXT_MIXED_001",
            family="mixed",
            shape_bucket="polynomial_fourier_modulated",
            effect_bucket="mixed_scale_id_ood_forcing",
            formula="4.2*x*(1-x)*(1+0.25*cos(2*pi*x))*(1.2+0.45*t+0.55*sin(2.5*pi*t))+0.42*sin(2*pi*x)*sin(pi*t)",
            coefficients={"envelope": 4.2, "cos_2pi_x": 0.25, "linear_t": 0.45, "sin_2p5pi_t": 0.55, "cross_mode": 0.42},
            alpha=0.022,
            beta=-0.030,
            gamma=0.85,
            func=mixed,
        ),
    ]


def _split_masks(t: Array, t_train_end: float) -> tuple[Array, Array, Array]:
    train_mask = t <= (0.70 * t_train_end + 1.0e-12)
    id_test_mask = (t > 0.70 * t_train_end) & (t <= t_train_end + 1.0e-12)
    ood_mask = t > t_train_end + 1.0e-12
    return train_mask, id_test_mask, ood_mask


def _source_contribution_ratio(case: GeneratedCase, selector: Array) -> float:
    """Relative contribution of the explicit source term in the heat RHS.

    The previous no-source-control trajectory is identically zero because this
    strict suite uses zero initial and boundary conditions.  This gate therefore
    uses a non-tautological PDE-balance diagnostic: RMS(gamma*f) divided by the
    RMS source contribution plus the RMS diffusion/reaction contribution.
    """

    source_term = np.asarray(case.q, dtype=float)
    diffusion_reaction = float(case.spec.alpha) * case.oracle_u_xx + float(case.spec.beta) * case.u
    source_rms = _rms(source_term[selector])
    other_rms = _rms(diffusion_reaction[selector])
    return float(source_rms / max(source_rms + other_rms, 1.0e-12))


def _diagnostics(case: GeneratedCase) -> dict[str, float]:
    train = case.train_mask
    ood = case.ood_mask
    late_ood_idx = np.where(ood)[0]
    if late_ood_idx.size:
        late_ood_idx = late_ood_idx[late_ood_idx.size // 2 :]
    else:
        late_ood_idx = np.array([], dtype=int)
    source_rms = _rms(case.f[train])
    solution_rms = _rms(case.u[train])
    solution_max_abs = float(np.max(np.abs(case.u)))
    time_rms = np.sqrt(np.mean(case.u**2, axis=1))
    growth_ratio = float(np.max(time_rms) / max(float(np.mean(time_rms)), 1.0e-12))
    corr = abs(_safe_corr(case.f[train], case.u[train]))
    residual = float(math.sqrt(max(0.0, 1.0 - min(corr, 1.0) ** 2)))
    effect_id = _source_contribution_ratio(case, train)
    effect_ood = _source_contribution_ratio(case, ood)
    effect_late_ood = _source_contribution_ratio(case, late_ood_idx)
    return {
        "source_rms": source_rms,
        "solution_rms": solution_rms,
        "solution_max_abs": solution_max_abs,
        "growth_ratio": growth_ratio,
        "source_solution_max_abs_corr": corr,
        "source_solution_min_shape_residual": residual,
        "effect_rel_id": effect_id,
        "effect_rel_ood": effect_ood,
        "effect_rel_late_ood": effect_late_ood,
    }


def _gate_failures(diag: Mapping[str, float], *, has_time_dependence: bool, has_space_dependence: bool) -> list[str]:
    failures: list[str] = []
    if not has_time_dependence:
        failures.append("source_not_time_dependent")
    if not has_space_dependence:
        failures.append("source_not_space_dependent")
    if diag["source_rms"] < MIN_SOURCE_RMS:
        failures.append("source_rms_below_min")
    if diag["solution_rms"] < MIN_SOLUTION_RMS:
        failures.append("solution_rms_below_min")
    if diag["solution_max_abs"] > MAX_SOLUTION_ABS:
        failures.append("solution_max_abs_above_max")
    if diag["growth_ratio"] > MAX_GROWTH_RATIO:
        failures.append("growth_ratio_above_max")
    if diag["effect_rel_id"] < EFFECT_ID_MIN:
        failures.append("effect_rel_id_below_min")
    if diag["effect_rel_ood"] < EFFECT_OOD_MIN:
        failures.append("effect_rel_ood_below_min")
    if diag["effect_rel_late_ood"] < EFFECT_LATE_OOD_MIN:
        failures.append("effect_rel_late_ood_below_min")
    if diag["source_solution_max_abs_corr"] > MAX_SOURCE_SOLUTION_CORR:
        failures.append("source_solution_corr_above_max")
    if diag["source_solution_min_shape_residual"] < MIN_SOURCE_SOLUTION_RESIDUAL:
        failures.append("source_solution_residual_below_min")
    return failures


def _generate_case(spec: SourceSpec, *, nt_train: int, nt_ood: int, nx: int, t_train_end: float, t_ood_end: float) -> GeneratedCase:
    t_train = np.linspace(0.0, t_train_end, nt_train, dtype=float)
    t_ood = np.linspace(t_train_end, t_ood_end, nt_ood + 1, dtype=float)[1:]
    t = np.concatenate([t_train, t_ood])
    x = np.linspace(0.0, 1.0, nx, dtype=float)
    train_mask, id_test_mask, ood_mask = _split_masks(t, t_train_end)
    u, f, q, u_t, u_xx, u_x = _rk4_integrate(spec, t, x)
    temp_var = float(np.var(f, axis=0).mean())
    space_var = float(np.var(f, axis=1).mean())
    tmp = GeneratedCase(spec, t, x, train_mask, id_test_mask, ood_mask, u, f, q, u_t, u_xx, u_x, {})
    diag = _diagnostics(tmp)
    diag = dict(diag)
    diag.update({"time_variance_mean": temp_var, "space_variance_mean": space_var})
    return GeneratedCase(spec, t, x, train_mask, id_test_mask, ood_mask, u, f, q, u_t, u_xx, u_x, diag)


def _metadata(case: GeneratedCase, *, suite_root: Path) -> dict[str, Any]:
    spec = case.spec
    name = spec.case_id

    def rel(path: Path) -> str:
        return str(path.relative_to(suite_root))

    artifacts = {
        "train_grid": rel(suite_root / "2D" / f"{name}.csv"),
        "test_id_grid": rel(suite_root / "2D" / f"{name}_test_id.csv"),
        "ood_grid": rel(suite_root / "2D" / f"{name}_ood.csv"),
        "sr_train": rel(suite_root / "sr" / name / f"{name}_train.csv"),
        "sr_test_id": rel(suite_root / "sr" / name / f"{name}_test_id.csv"),
        "sr_test_ood": rel(suite_root / "sr" / name / f"{name}_test_ood.csv"),
        "oracle_provenance": rel(suite_root / "sr" / name / f"{name}_boundary.json"),
        "arrays": rel(suite_root / "npz" / f"{name}.npz"),
    }
    return {
        "name": name,
        "case_id": name,
        "strict_version": STRICT_VERSION,
        "equation_kind": "heat",
        "equation": "u_t = alpha*u_xx + beta*u + gamma*f(t,x)",
        "source_type": "f(t,x)-only heat source",
        "fxt_only": True,
        "source_variables": ["t", "x"],
        "source_family": spec.family,
        "family_bucket": spec.family,
        "shape_bucket": spec.shape_bucket,
        "effect_bucket": spec.effect_bucket,
        "source_formula": spec.formula,
        "time_space_formula": spec.formula,
        "coefficients": dict(spec.coefficients),
        "alpha": spec.alpha,
        "beta": spec.beta,
        "gamma": spec.gamma,
        "parameters": {"alpha": spec.alpha, "beta": spec.beta, "gamma": spec.gamma, "boundary_condition": "zero_dirichlet"},
        "derivative_source": "oracle_derivatives",
        "parameter_source": "generator_config",
        "splits": {
            "train": {"t_min": float(case.t[case.train_mask][0]), "t_max": float(case.t[case.train_mask][-1])},
            "test_id": {"t_min": float(case.t[case.id_test_mask][0]), "t_max": float(case.t[case.id_test_mask][-1])},
            "ood": {"t_min": float(case.t[case.ood_mask][0]), "t_max": float(case.t[case.ood_mask][-1])},
        },
        "generation": {
            "source_family": spec.family,
            "source_formula": spec.formula,
            "source_variables": ["t", "x"],
            "coefficients": dict(spec.coefficients),
            "alpha": spec.alpha,
            "beta": spec.beta,
            "gamma": spec.gamma,
            "derivative_source": "oracle_derivatives",
            "parameter_source": "generator_config",
            "splits": {
                "train": {"mask": "t <= 0.70*t_train_end"},
                "test_id": {"mask": "0.70*t_train_end < t <= t_train_end"},
                "ood": {"mask": "t > t_train_end"},
            },
            "effect_metrics": {
                "definition": "rms(gamma*f) / (rms(gamma*f) + rms(alpha*u_xx + beta*u)) on each split",
                "effect_rel_id": case.diagnostics["effect_rel_id"],
                "effect_rel_ood": case.diagnostics["effect_rel_ood"],
                "effect_rel_late_ood": case.diagnostics["effect_rel_late_ood"],
                "source_solution_max_abs_corr": case.diagnostics["source_solution_max_abs_corr"],
                "source_solution_min_shape_residual": case.diagnostics["source_solution_min_shape_residual"],
            },
            "numerical_diagnostics": {
                "source_rms": case.diagnostics["source_rms"],
                "solution_rms": case.diagnostics["solution_rms"],
                "solution_max_abs": case.diagnostics["solution_max_abs"],
                "growth_ratio": case.diagnostics["growth_ratio"],
            },
        },
        "gate_diagnostics": dict(case.diagnostics),
        "artifacts": artifacts,
        "does_not_use_legacy_evidence": True,
        "does_not_use_existing_benchmarks": True,
        "uses_legacy_evidence": False,
        "data_source": "standalone_strict_fxt_heat_generator_v1",
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde", "legacy f(x)-only corpora"],
        "provenance": {
            "generator_path": "experiments/09_strict_fxt_heat_benchmark/generate_strict_fxt_heat.py",
            "input_data_sources": ["closed_form_f_t_x_formulas", "local_heat_solver"],
            "legacy_paths_read": [],
            "oracle_derivative_provenance": "computed from generated heat PDE fields: u_t=alpha*u_xx+beta*u+gamma*f(t,x)",
        },
    }


def _rows(case: GeneratedCase, mask: Array) -> Iterable[dict[str, float]]:
    for ti in np.where(mask)[0]:
        for xi in range(case.x.size):
            yield {
                "t": float(case.t[ti]),
                "x": float(case.x[xi]),
                "u": float(case.u[ti, xi]),
                "f": float(case.f[ti, xi]),
                "q": float(case.q[ti, xi]),
                "oracle_u_t": float(case.oracle_u_t[ti, xi]),
                "oracle_u_xx": float(case.oracle_u_xx[ti, xi]),
                "oracle_u_x": float(case.oracle_u_x[ti, xi]),
            }


def _write_csv(path: Path, rows: Iterable[Mapping[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["t", "x", "u", "f", "q", "oracle_u_t", "oracle_u_xx", "oracle_u_x"]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{float(row[key]):.12g}" for key in fieldnames})


def _write_case(case: GeneratedCase, suite_root: Path) -> dict[str, Any]:
    suite_root.mkdir(parents=True, exist_ok=True)
    name = case.spec.case_id
    metadata = _metadata(case, suite_root=suite_root)
    _write_csv(suite_root / "2D" / f"{name}.csv", _rows(case, case.train_mask))
    _write_csv(suite_root / "2D" / f"{name}_test_id.csv", _rows(case, case.id_test_mask))
    _write_csv(suite_root / "2D" / f"{name}_ood.csv", _rows(case, case.ood_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_train.csv", _rows(case, case.train_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_test_id.csv", _rows(case, case.id_test_mask))
    _write_csv(suite_root / "sr" / name / f"{name}_test_ood.csv", _rows(case, case.ood_mask))
    boundary = {
        "problem": name,
        "derivative_source": "oracle_derivatives",
        "parameter_source": "generator_config",
        "boundary_condition": "zero_dirichlet",
        "oracle_fields": ["oracle_u_t", "oracle_u_xx", "oracle_u_x"],
        "does_not_use_legacy_evidence": True,
    }
    (suite_root / "sr" / name / f"{name}_boundary.json").write_text(
        json.dumps(_json_safe(boundary), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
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
        u=case.u,
        f=case.f,
        q=case.q,
        oracle_u_t=case.oracle_u_t,
        oracle_u_xx=case.oracle_u_xx,
        oracle_u_x=case.oracle_u_x,
        metadata_json=json.dumps(_json_safe(metadata), sort_keys=True),
    )
    return metadata


def _rejected_records() -> list[dict[str, Any]]:
    return [
        {
            "case_id": "REJECT_FX_ONLY_STATIC_001",
            "accepted": False,
            "rejection_reason": "source_not_time_dependent",
            "source_formula": "x*(1-x)",
            "source_variables": ["x"],
            "source_family": "polynomial",
        },
        {
            "case_id": "REJECT_NEAR_ZERO_001",
            "accepted": False,
            "rejection_reason": "source_rms_below_min",
            "source_formula": "1e-9*sin(pi*x)*sin(pi*t)",
            "source_variables": ["t", "x"],
            "source_family": "fourier",
        },
    ]


def generate_suite(
    output_root: Path = DEFAULT_SUITE_DIR,
    *,
    accepted_target: int = 4,
    nt_train: int = 41,
    nt_ood: int = 25,
    nx: int = 51,
    t_train_end: float = 1.0,
    t_ood_end: float = 1.6,
) -> dict[str, Any]:
    """Generate the suite and return its summary dictionary."""

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    accepted: list[dict[str, Any]] = []
    rejected = _rejected_records()
    generated_cases: list[GeneratedCase] = []
    for spec in _source_specs():
        case = _generate_case(spec, nt_train=nt_train, nt_ood=nt_ood, nx=nx, t_train_end=t_train_end, t_ood_end=t_ood_end)
        failures = _gate_failures(
            case.diagnostics,
            has_time_dependence=case.diagnostics["time_variance_mean"] > 1.0e-10,
            has_space_dependence=case.diagnostics["space_variance_mean"] > 1.0e-10,
        )
        if failures:
            rejected.append(
                {
                    "case_id": spec.case_id,
                    "accepted": False,
                    "rejection_reason": ";".join(failures),
                    "source_formula": spec.formula,
                    "source_family": spec.family,
                    "gate_diagnostics": dict(case.diagnostics),
                }
            )
            continue
        _write_case(case, output_root)
        accepted.append(
            {
                "name": spec.case_id,
                "source_family": spec.family,
                "shape_bucket": spec.shape_bucket,
                "effect_bucket": spec.effect_bucket,
                "source_formula": spec.formula,
                "effect_rel_id": case.diagnostics["effect_rel_id"],
                "effect_rel_ood": case.diagnostics["effect_rel_ood"],
                "effect_rel_late_ood": case.diagnostics["effect_rel_late_ood"],
                "metadata": f"json/{spec.case_id}.json",
            }
        )
        generated_cases.append(case)
        if len(accepted) >= accepted_target:
            break
    if len(accepted) < accepted_target:
        raise RuntimeError(f"only generated {len(accepted)} accepted cases, expected {accepted_target}")

    family_counts: dict[str, int] = {}
    for row in accepted:
        family_counts[row["source_family"]] = family_counts.get(row["source_family"], 0) + 1
    flattened = [case.f.reshape(-1) for case in generated_cases]
    pairwise_corr: list[float] = []
    for i in range(len(flattened)):
        for j in range(i + 1, len(flattened)):
            pairwise_corr.append(abs(_safe_corr(flattened[i], flattened[j])))
    rejection_reasons: dict[str, int] = {}
    for row in rejected:
        reason = str(row["rejection_reason"])
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
    summary = {
        "suite_id": "experiments/09_strict_fxt_heat_benchmark/suite_v1",
        "suite_version": STRICT_VERSION,
        "strict_version": STRICT_VERSION,
        "benchmark_kind": SUITE_KIND,
        "suite_kind": SUITE_KIND,
        "equation_kind": "heat",
        "equation": "u_t = alpha*u_xx + beta*u + gamma*f(t,x)",
        "fxt_only": True,
        "generated_at": _utc_now(),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "families": family_counts,
        "diversity_diagnostics": {
            "pairwise_source_shape_corr_max": max(pairwise_corr) if pairwise_corr else 0.0,
            "shape_similarity_threshold": MAX_SOURCE_SOLUTION_CORR,
            "unique_source_skeletons": len({row["shape_bucket"] for row in accepted}),
        },
        "gate_policy": {
            "effect_metric_definition": "rms(gamma*f) / (rms(gamma*f) + rms(alpha*u_xx + beta*u)) on train/id/ood split masks",
            "min_source_rms": MIN_SOURCE_RMS,
            "min_solution_rms": MIN_SOLUTION_RMS,
            "max_abs_solution": MAX_SOLUTION_ABS,
            "max_growth_ratio": MAX_GROWTH_RATIO,
            "effect_rel_id_min": EFFECT_ID_MIN,
            "effect_rel_ood_min": EFFECT_OOD_MIN,
            "effect_rel_late_ood_min": EFFECT_LATE_OOD_MIN,
            "source_solution_corr_max": MAX_SOURCE_SOLUTION_CORR,
            "source_solution_residual_min": MIN_SOURCE_SOLUTION_RESIDUAL,
        },
        "splits": {
            "train": "2D/{case}.csv and sr/{case}/{case}_train.csv",
            "test_id": "2D/{case}_test_id.csv and sr/{case}/{case}_test_id.csv",
            "test_ood": "2D/{case}_ood.csv and sr/{case}/{case}_test_ood.csv",
        },
        "oracle_derivative_provenance": "sr/{case}/{case}_boundary.json plus npz oracle_u_t/oracle_u_xx generated from heat PDE",
        "derivative_arms": _derivative_arm_specs(),
        "weak_form_status": "deferred",
        "full_physics_pinn_status": "deferred_first_pass",
        "does_not_use_legacy_evidence": True,
        "does_not_use_existing_benchmarks": True,
        "uses_legacy_evidence": False,
        "legacy_paths_read": [],
        "excluded_benchmarks": ["ID_01", "experiments/06_large_pde", "legacy f(x)-only corpora"],
        "generator": "experiments/09_strict_fxt_heat_benchmark/generate_strict_fxt_heat.py",
    }
    (output_root / "summary.json").write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_root / "rejected.json").write_text(
        json.dumps(_json_safe({"rejected_count": len(rejected), "records": rejected}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_root / "README.md").write_text(
        "# strict_fxt_heat_v1 generated suite\n\n"
        "This directory is generated by `experiments/09_strict_fxt_heat_benchmark/generate_strict_fxt_heat.py`.\n"
        "It contains only new f(t,x)-dependent heat PDE cases and does not use ID_01, experiments/06_large_pde, or f(x)-only benchmark evidence.\n",
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_SUITE_DIR)
    parser.add_argument("--accepted-target", type=int, default=4)
    parser.add_argument("--nt-train", type=int, default=41)
    parser.add_argument("--nt-ood", type=int, default=25)
    parser.add_argument("--nx", type=int, default=51)
    parser.add_argument("--t-train-end", type=float, default=1.0)
    parser.add_argument("--t-ood-end", type=float, default=1.6)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    summary = generate_suite(
        args.output_root,
        accepted_target=args.accepted_target,
        nt_train=args.nt_train,
        nt_ood=args.nt_ood,
        nx=args.nx,
        t_train_end=args.t_train_end,
        t_ood_end=args.t_ood_end,
    )
    print(json.dumps(_json_safe({"ok": True, "summary_path": str(args.output_root / "summary.json"), **summary}), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
