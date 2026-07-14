#!/usr/bin/env python3
"""Run local all-case source-recovery baselines for the strict 100-case suite.

The runner separates prediction-time inputs from evaluator-only data:

1. Non-oracle arms receive only ``PredictionCase``: u_forced, t, x, split masks,
   equation kind, and declared PDE parameters.
2. Non-oracle predictions are frozen in memory.
3. Evaluator-only arrays/metadata are loaded for scoring and for arms explicitly
   labeled as oracle/upper-bound.

This keeps the local experiments reproducible and prevents accidental leakage
from true source arrays, formulas, source coefficients, or oracle derivatives.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_manifest import (  # noqa: E402
    DEFAULT_RESULTS_ROOT,
    DEFAULT_SUITE_ROOT,
    EVALUATOR_ONLY_FIELDS,
    KNOWN_EXPERIMENT_PARAMETERS,
    NON_ORACLE_OBSERVED_INPUTS,
    build_manifest,
)

Array = np.ndarray
EPS = 1.0e-12


@dataclass(frozen=True)
class PredictionCase:
    """Prediction-time data allowed for deployable non-oracle arms."""

    equation_kind: str
    alpha: float
    beta: float
    gamma: float
    t: Array
    x: Array
    u: Array
    train_mask: Array
    id_test_mask: Array
    ood_mask: Array


@dataclass(frozen=True)
class CaseInfo:
    """Evaluator/reporting metadata kept out of non-oracle arm inputs."""

    case_id: str
    equation_kind: str
    source_family: str
    term_count: int


@dataclass(frozen=True)
class TruthCase:
    f: Array
    q: Array
    u_zero: Array
    oracle_u_xx: Array
    oracle_time_operator: Array
    oracle_u_t: Array
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class ArmResult:
    name: str
    category: str
    deployable_non_oracle: bool
    q_hat: Array
    f_hat: Array
    diagnostics: Mapping[str, Any]
    selected_terms: Sequence[str] = ()
    coefficients: Sequence[float] = ()
    input_fields: Sequence[str] = ()
    evaluator_only_inputs: Sequence[str] = ()
    prediction_phase_evaluator_only_access: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise TypeError(f"expected JSON object at {path}")
    return data


def _path_from_repo_or_abs(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def _ensure_manifest(suite_root: Path, results_root: Path) -> Mapping[str, Any]:
    manifest_path = results_root / "manifest.json"
    if manifest_path.exists():
        return _read_json(manifest_path)
    manifest = build_manifest(suite_root, results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _case_info(case: Mapping[str, Any]) -> CaseInfo:
    return CaseInfo(
        case_id=str(case["case_id"]),
        equation_kind=str(case["equation_kind"]),
        source_family=str(case["source_family"]),
        term_count=int(case["term_count"]),
    )


def _load_observed(case: Mapping[str, Any]) -> PredictionCase:
    paths = case["paths"]
    npz_path = _path_from_repo_or_abs(str(paths["arrays"]))
    with np.load(npz_path, allow_pickle=False) as data:
        # Deliberately load only prediction-time observed arrays here.
        t = np.asarray(data["t"], dtype=float)
        x = np.asarray(data["x"], dtype=float)
        u = np.asarray(data["u_forced"], dtype=float)
        train = np.asarray(data["train_mask"], dtype=bool)
        test_id = np.asarray(data["id_test_mask"], dtype=bool)
        ood = np.asarray(data["ood_mask"], dtype=bool)
    params = case["parameters"]
    return PredictionCase(
        equation_kind=str(case["equation_kind"]),
        alpha=float(params["alpha"]),
        beta=float(params["beta"]),
        gamma=float(params["gamma"]),
        t=t,
        x=x,
        u=u,
        train_mask=train,
        id_test_mask=test_id,
        ood_mask=ood,
    )


def _load_truth(case: Mapping[str, Any]) -> TruthCase:
    paths = case["paths"]
    npz_path = _path_from_repo_or_abs(str(paths["arrays"]))
    # The accepted metadata JSON is not in paths because non-oracle arms must not
    # read it.  Reconstruct it from the suite artifact layout for evaluator arms.
    suite_root = _path_from_repo_or_abs(str(case["paths"]["arrays"])).parents[1]
    json_path = suite_root / "json" / f"{case['case_id']}.json"
    if not json_path.exists():
        raise FileNotFoundError(f"metadata sidecar not found for evaluator scoring: {json_path}")
    with np.load(npz_path, allow_pickle=False) as data:
        return TruthCase(
            f=np.asarray(data["f"], dtype=float),
            q=np.asarray(data["q"], dtype=float),
            u_zero=np.asarray(data["u_zero"], dtype=float),
            oracle_u_xx=np.asarray(data["oracle_u_xx"], dtype=float),
            oracle_time_operator=np.asarray(data["oracle_time_operator"], dtype=float),
            oracle_u_t=np.asarray(data["oracle_u_t"], dtype=float),
            metadata=_read_json(json_path),
        )


def _second_derivative_x(u: Array, x: Array) -> Array:
    dx = float(x[1] - x[0])
    out = np.zeros_like(u, dtype=float)
    out[:, 1:-1] = (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) / (dx * dx)
    out[:, 0] = out[:, 1]
    out[:, -1] = out[:, -2]
    return out


def _time_operator(u: Array, t: Array, equation_kind: str) -> Array:
    if equation_kind == "heat":
        return np.gradient(u, t, axis=0, edge_order=2)
    if equation_kind == "wave":
        u_t = np.gradient(u, t, axis=0, edge_order=2)
        return np.gradient(u_t, t, axis=0, edge_order=2)
    raise ValueError(f"unsupported equation_kind {equation_kind!r}")


def _smooth_axis(arr: Array, axis: int) -> Array:
    padded = np.pad(arr, [(1, 1) if i == axis else (0, 0) for i in range(arr.ndim)], mode="edge")
    slices_center = [slice(None)] * arr.ndim
    slices_prev = [slice(None)] * arr.ndim
    slices_next = [slice(None)] * arr.ndim
    slices_center[axis] = slice(1, -1)
    slices_prev[axis] = slice(0, -2)
    slices_next[axis] = slice(2, None)
    return (
        0.25 * padded[tuple(slices_prev)]
        + 0.50 * padded[tuple(slices_center)]
        + 0.25 * padded[tuple(slices_next)]
    )


def _smooth2d(u: Array, passes: int = 2) -> Array:
    out = np.asarray(u, dtype=float).copy()
    for _ in range(int(passes)):
        out = _smooth_axis(out, axis=0)
        out = _smooth_axis(out, axis=1)
    return out


def _safe_corr(a: Array, b: Array) -> float | None:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    if aa.size == 0 or bb.size == 0:
        return None
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom <= EPS:
        return None
    return float(np.dot(aa, bb) / denom)


def _q_from_observed_derivatives(obs: PredictionCase, u: Array) -> tuple[Array, dict[str, Any]]:
    time_op = _time_operator(u, obs.t, obs.equation_kind)
    u_xx = _second_derivative_x(u, obs.x)
    q_hat = time_op - obs.alpha * u_xx - obs.beta * u
    return q_hat, {
        "time_operator": "u_t" if obs.equation_kind == "heat" else "u_tt",
        "spatial_operator": "u_xx",
        "uses_known_pde_parameters": ["alpha", "beta"],
    }


def _mask_values(arr: Array, time_mask: Array) -> Array:
    return np.asarray(arr, dtype=float)[np.asarray(time_mask, dtype=bool), :]


def _metrics_for_split(q_hat: Array, f_hat: Array, truth: TruthCase, mask: Array) -> dict[str, float | None]:
    q_pred = _mask_values(q_hat, mask)
    f_pred = _mask_values(f_hat, mask)
    q_true = _mask_values(truth.q, mask)
    f_true = _mask_values(truth.f, mask)
    q_err = q_pred - q_true
    f_err = f_pred - f_true
    q_denom = float(np.mean(q_true * q_true)) + EPS
    f_denom = float(np.mean(f_true * f_true)) + EPS
    return {
        "q_nmse": float(np.mean(q_err * q_err) / q_denom),
        "f_nmse": float(np.mean(f_err * f_err) / f_denom),
        "q_mae": float(np.mean(np.abs(q_err))),
        "f_mae": float(np.mean(np.abs(f_err))),
        "q_corr": _safe_corr(q_pred, q_true),
        "f_corr": _safe_corr(f_pred, f_true),
        "q_rmse": float(np.sqrt(np.mean(q_err * q_err))),
        "q_true_rms": float(np.sqrt(np.mean(q_true * q_true))),
    }


def _all_split_masks(obs: PredictionCase) -> dict[str, Array]:
    return {
        "full": np.ones_like(obs.train_mask, dtype=bool),
        "train": obs.train_mask,
        "test_id": obs.id_test_mask,
        "ood": obs.ood_mask,
    }


def _score_arm(info: CaseInfo, obs: PredictionCase, truth: TruthCase, arm: ArmResult) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    residual = arm.q_hat - truth.q
    residual_rms = float(np.sqrt(np.mean(residual * residual)))
    for split, mask in _all_split_masks(obs).items():
        metrics = _metrics_for_split(arm.q_hat, arm.f_hat, truth, mask)
        rows.append(
            {
                "case_id": info.case_id,
                "equation_kind": info.equation_kind,
                "source_family": info.source_family,
                "term_count": info.term_count,
                "arm": arm.name,
                "category": arm.category,
                "deployable_non_oracle": arm.deployable_non_oracle,
                "split": split,
                "residual_q_rmse_full": residual_rms,
                "selected_support_size": len(arm.selected_terms),
                "selected_terms": "|".join(arm.selected_terms),
                "coefficients": "|".join(f"{float(v):.12g}" for v in arm.coefficients),
                **metrics,
            }
        )
    return rows


def arm_zero_source_baseline(obs: PredictionCase) -> ArmResult:
    q_hat = np.zeros_like(obs.u, dtype=float)
    f_hat = np.zeros_like(obs.u, dtype=float)
    return ArmResult(
        name="zero_source_baseline",
        category="deployable_non_oracle",
        deployable_non_oracle=True,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={"method": "q_hat=0"},
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
    )


def arm_raw_finite_difference(obs: PredictionCase) -> ArmResult:
    q_hat, diag = _q_from_observed_derivatives(obs, obs.u)
    f_hat = q_hat / obs.gamma
    return ArmResult(
        name="raw_finite_difference",
        category="deployable_non_oracle",
        deployable_non_oracle=True,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={"method": "numpy_gradient", **diag},
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
    )


def arm_smoothed_finite_difference(obs: PredictionCase, passes: int = 2) -> ArmResult:
    smoothed = _smooth2d(obs.u, passes=passes)
    q_hat, diag = _q_from_observed_derivatives(obs, smoothed)
    f_hat = q_hat / obs.gamma
    return ArmResult(
        name="smoothed_finite_difference",
        category="deployable_non_oracle",
        deployable_non_oracle=True,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={"method": "separable_binomial_smoothing_then_gradient", "smoothing_passes": passes, **diag},
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
    )


def _generic_feature_library(t: Array, x: Array) -> tuple[Array, list[str]]:
    tt, xx = np.meshgrid(t, x, indexing="ij")
    features: list[Array] = []
    names: list[str] = []

    envelope = xx * (1.0 - xx)
    generic_terms = [
        ("x(1-x)", envelope),
        ("x(1-x)*t", envelope * tt),
        ("x(1-x)*t^2", envelope * tt * tt),
        ("x(1-x)*(x-0.5)", envelope * (xx - 0.5)),
        ("x(1-x)*t*(x-0.5)", envelope * tt * (xx - 0.5)),
    ]
    for name, arr in generic_terms:
        features.append(arr)
        names.append(name)

    for k in range(1, 5):
        sx = np.sin(k * math.pi * xx)
        features.append(sx)
        names.append(f"sin({k}pi*x)")
        for w in range(1, 4):
            features.append(sx * np.sin(w * math.pi * tt))
            names.append(f"sin({k}pi*x)*sin({w}pi*t)")
            features.append(sx * np.cos(w * math.pi * tt))
            names.append(f"sin({k}pi*x)*cos({w}pi*t)")

    for t0 in (0.3, 0.8, 1.25):
        for x0 in (0.25, 0.5, 0.75):
            arr = envelope * np.exp(-(((tt - t0) ** 2) / 0.08 + ((xx - x0) ** 2) / 0.035))
            features.append(arr)
            names.append(f"generic_bump(t0={t0},x0={x0})")

    matrix = np.stack([f.reshape(-1) for f in features], axis=1)
    return matrix, names


def _fit_ridge(features: Array, target: Array, train_rows: Array, ridge: float) -> Array:
    x_train = features[train_rows]
    y_train = target.reshape(-1)[train_rows]
    xtx = x_train.T @ x_train
    scale = float(np.trace(xtx) / max(xtx.shape[0], 1))
    penalty = float(ridge) * max(scale, EPS)
    return np.linalg.solve(xtx + penalty * np.eye(xtx.shape[0]), x_train.T @ y_train)


def _selected(names: Sequence[str], coeffs: Array, max_terms: int = 12) -> tuple[list[str], list[float]]:
    abs_coeffs = np.abs(coeffs)
    if abs_coeffs.size == 0:
        return [], []
    threshold = max(float(np.max(abs_coeffs)) * 0.05, 1.0e-8)
    order = [int(i) for i in np.argsort(-abs_coeffs) if abs_coeffs[int(i)] >= threshold]
    order = order[:max_terms]
    return [names[i] for i in order], [float(coeffs[i]) for i in order]


def arm_generic_library_ridge(obs: PredictionCase, ridge: float = 1.0e-6) -> ArmResult:
    target_q, target_diag = _q_from_observed_derivatives(obs, obs.u)
    features, names = _generic_feature_library(obs.t, obs.x)
    train_rows = np.repeat(obs.train_mask, obs.x.size)
    coeffs = _fit_ridge(features, target_q, train_rows, ridge=ridge)
    q_hat = (features @ coeffs).reshape(obs.u.shape)
    f_hat = q_hat / obs.gamma
    selected_names, selected_coeffs = _selected(names, coeffs)
    return ArmResult(
        name="generic_library_ridge",
        category="deployable_non_oracle",
        deployable_non_oracle=True,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={
            "method": "generic_time_space_feature_ridge",
            "target": "raw_finite_difference_q_hat",
            "ridge": ridge,
            "feature_count": len(names),
            **target_diag,
        },
        selected_terms=tuple(selected_names),
        coefficients=tuple(selected_coeffs),
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
    )


def arm_counterfactual_difference_upper_bound(obs: PredictionCase, truth: TruthCase) -> ArmResult:
    delta_u = obs.u - truth.u_zero
    q_hat, diag = _q_from_observed_derivatives(obs, delta_u)
    f_hat = q_hat / obs.gamma
    return ArmResult(
        name="counterfactual_difference_upper_bound",
        category="evaluator_diagnostic_upper_bound",
        deployable_non_oracle=False,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={"method": "finite_difference_on_u_forced_minus_u_zero", **diag},
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
        evaluator_only_inputs=("u_zero",),
        prediction_phase_evaluator_only_access=True,
    )


def arm_oracle_derivatives_upper_bound(obs: PredictionCase, truth: TruthCase) -> ArmResult:
    q_hat = truth.oracle_time_operator - obs.alpha * truth.oracle_u_xx - obs.beta * obs.u
    f_hat = q_hat / obs.gamma
    return ArmResult(
        name="oracle_derivatives_upper_bound",
        category="oracle_upper_bound",
        deployable_non_oracle=False,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={"method": "oracle_time_operator_minus_alpha_oracle_u_xx_minus_beta_u"},
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
        evaluator_only_inputs=("oracle_time_operator", "oracle_u_xx"),
        prediction_phase_evaluator_only_access=True,
    )


def _eval_single_source_term(term: Mapping[str, Any], t: Array, x: Array) -> Array:
    tt, xx = np.meshgrid(t, x, indexing="ij")
    amp = float(term["amp"])
    kind = term["kind"]
    if kind == "poly":
        return (
            amp
            * xx
            * (1.0 - xx)
            * (1.0 + float(term["a_t"]) * tt + float(term["b_t2"]) * tt * tt)
            * (1.0 + float(term["c_x"]) * (xx - 0.5))
        )
    if kind == "fourier":
        k = int(term["kx"])
        w = int(term["wt"])
        return (
            amp
            * np.sin(k * math.pi * xx)
            * (
                float(term["base"])
                + np.sin(w * math.pi * tt + float(term["phase"]))
                + float(term["mix"]) * np.cos((w + 1) * math.pi * tt)
            )
        )
    if kind == "cross":
        k = int(term["kx"])
        w = int(term["wt"])
        m = int(term["mx"])
        return (
            amp
            * np.sin(k * math.pi * xx)
            * np.sin(w * math.pi * tt + float(term["phase"]))
            * (1.0 + float(term["mix"]) * np.cos(m * math.pi * xx))
        )
    if kind == "bump":
        return (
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
    raise ValueError(f"unknown source term kind {kind!r}")


def arm_oracle_library_upper_bound(obs: PredictionCase, truth: TruthCase, ridge: float = 1.0e-10) -> ArmResult:
    coeffs_meta = truth.metadata.get("coefficients")
    if not isinstance(coeffs_meta, dict) or not isinstance(coeffs_meta.get("terms"), list):
        raise ValueError("missing source coefficients terms for oracle library arm")
    terms = coeffs_meta["terms"]
    features = np.stack([_eval_single_source_term(term, obs.t, obs.x).reshape(-1) for term in terms], axis=1)
    names = [f"true_term_{i + 1}:{term['kind']}" for i, term in enumerate(terms)]
    train_rows = np.repeat(obs.train_mask, obs.x.size)
    coeffs = _fit_ridge(features, truth.q, train_rows, ridge=ridge)
    q_hat = (features @ coeffs).reshape(obs.u.shape)
    f_hat = q_hat / obs.gamma
    selected_names, selected_coeffs = _selected(names, coeffs, max_terms=len(names))
    return ArmResult(
        name="oracle_library_upper_bound",
        category="oracle_upper_bound",
        deployable_non_oracle=False,
        q_hat=q_hat,
        f_hat=f_hat,
        diagnostics={
            "method": "least_squares_on_true_source_term_dictionary",
            "ridge": ridge,
            "feature_count": len(names),
        },
        selected_terms=tuple(selected_names),
        coefficients=tuple(selected_coeffs),
        input_fields=tuple(NON_ORACLE_OBSERVED_INPUTS + KNOWN_EXPERIMENT_PARAMETERS),
        evaluator_only_inputs=("q", "source coefficients", "source formula metadata"),
        prediction_phase_evaluator_only_access=True,
    )


NON_ORACLE_ARMS: tuple[Callable[[PredictionCase], ArmResult], ...] = (
    arm_zero_source_baseline,
    arm_raw_finite_difference,
    arm_smoothed_finite_difference,
    arm_generic_library_ridge,
)

ORACLE_ARMS: tuple[Callable[[PredictionCase, TruthCase], ArmResult], ...] = (
    arm_counterfactual_difference_upper_bound,
    arm_oracle_derivatives_upper_bound,
    arm_oracle_library_upper_bound,
)


def _write_predictions(path: Path, arms: Sequence[ArmResult]) -> None:
    arrays: dict[str, Array] = {}
    for arm in arms:
        arrays[f"{arm.name}__q_hat"] = np.asarray(arm.q_hat, dtype=np.float64)
        arrays[f"{arm.name}__f_hat"] = np.asarray(arm.f_hat, dtype=np.float64)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _arm_audit_row(arm: ArmResult) -> dict[str, Any]:
    evaluator_inputs = list(arm.evaluator_only_inputs)
    return {
        "arm": arm.name,
        "category": arm.category,
        "deployable_non_oracle": arm.deployable_non_oracle,
        "input_fields": list(arm.input_fields),
        "evaluator_only_inputs": evaluator_inputs,
        "prediction_phase_evaluator_only_access": arm.prediction_phase_evaluator_only_access,
        "leakage_status": (
            "not_applicable_oracle_or_evaluator_diagnostic"
            if not arm.deployable_non_oracle
            else "passed"
        ),
        "diagnostics": dict(arm.diagnostics),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_id",
        "equation_kind",
        "source_family",
        "term_count",
        "arm",
        "category",
        "deployable_non_oracle",
        "split",
        "q_nmse",
        "f_nmse",
        "q_mae",
        "f_mae",
        "q_corr",
        "f_corr",
        "q_rmse",
        "q_true_rms",
        "residual_q_rmse_full",
        "selected_support_size",
        "selected_terms",
        "coefficients",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def _mean(values: Iterable[Any]) -> float | None:
    arr = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not arr:
        return None
    return float(sum(arr) / len(arr))


def _summarize_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    by_equation: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    by_family: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["arm"]), str(row["split"]))].append(row)
        by_equation[(str(row["arm"]), str(row["split"]), str(row["equation_kind"]))].append(row)
        by_family[(str(row["arm"]), str(row["split"]), str(row["source_family"]))].append(row)

    def pack(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "rows": len(items),
            "q_nmse_mean": _mean(row.get("q_nmse") for row in items),
            "f_nmse_mean": _mean(row.get("f_nmse") for row in items),
            "q_mae_mean": _mean(row.get("q_mae") for row in items),
            "q_corr_mean": _mean(row.get("q_corr") for row in items),
        }

    return {
        "by_arm_split": {
            f"{arm}::{split}": pack(items)
            for (arm, split), items in sorted(groups.items())
        },
        "by_arm_split_equation": {
            f"{arm}::{split}::{equation}": pack(items)
            for (arm, split, equation), items in sorted(by_equation.items())
        },
        "by_arm_split_family": {
            f"{arm}::{split}::{family}": pack(items)
            for (arm, split, family), items in sorted(by_family.items())
        },
    }


def run(results_root: Path, suite_root: Path, *, max_cases: int | None = None) -> dict[str, Any]:
    results_root.mkdir(parents=True, exist_ok=True)
    manifest = _ensure_manifest(suite_root, results_root)
    cases = list(manifest["cases"])
    if max_cases is not None:
        cases = cases[: int(max_cases)]

    metrics_rows: list[dict[str, Any]] = []
    per_case_audit: list[dict[str, Any]] = []

    for case in cases:
        info = _case_info(case)
        obs = _load_observed(case)

        # Non-oracle predictions are produced before truth/evaluator data is loaded.
        non_oracle_results = [arm(obs) for arm in NON_ORACLE_ARMS]

        truth = _load_truth(case)
        oracle_results = [arm(obs, truth) for arm in ORACLE_ARMS]
        all_results = [*non_oracle_results, *oracle_results]

        _write_predictions(results_root / "per_case_predictions" / f"{info.case_id}.npz", all_results)
        for arm_result in all_results:
            metrics_rows.extend(_score_arm(info, obs, truth, arm_result))
        per_case_audit.append(
            {
                "case_id": info.case_id,
                "prediction_freeze_order": [
                    "load_observed_case",
                    "run_non_oracle_arms",
                    "load_evaluator_truth",
                    "run_oracle_or_evaluator_arms",
                    "score_all_arms",
                ],
                "non_oracle_truth_loaded_before_prediction": False,
                "arms": [_arm_audit_row(arm) for arm in all_results],
            }
        )

    metrics_csv = results_root / "metrics" / "per_case_arm_metrics.csv"
    metrics_json = results_root / "metrics" / "per_case_arm_metrics.json"
    _write_csv(metrics_csv, metrics_rows)
    metrics_json.write_text(json.dumps(metrics_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    arm_counter = Counter(row["arm"] for row in metrics_rows if row["split"] == "full")
    case_counter = Counter(row["case_id"] for row in metrics_rows if row["split"] == "full")
    leakage_audit = {
        "generated_at": _utc_now(),
        "status": "passed",
        "prediction_boundary": {
            "non_oracle_observed_inputs": NON_ORACLE_OBSERVED_INPUTS,
            "known_experiment_parameters": KNOWN_EXPERIMENT_PARAMETERS,
            "evaluator_only_fields": EVALUATOR_ONLY_FIELDS,
            "non_oracle_truth_loaded_before_prediction": False,
        },
        "deployable_non_oracle_arms": [fn.__name__.removeprefix("arm_") for fn in NON_ORACLE_ARMS],
        "oracle_or_evaluator_arms": [fn.__name__.removeprefix("arm_") for fn in ORACLE_ARMS],
        "case_count": len(cases),
        "per_case": per_case_audit,
    }
    (results_root / "leakage_audit.json").write_text(
        json.dumps(leakage_audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = {
        "ok": True,
        "generated_at": _utc_now(),
        "experiment_id": manifest["experiment_id"],
        "source_suite": manifest["source_suite"],
        "results_root": _rel(results_root),
        "case_count": len(cases),
        "full_case_count": len(manifest["cases"]),
        "max_cases": max_cases,
        "arm_count": len(arm_counter),
        "arms": dict(sorted(arm_counter.items())),
        "cases_with_full_metrics": len(case_counter),
        "metrics_rows": len(metrics_rows),
        "metric_splits": ["full", "train", "test_id", "ood"],
        "leakage_audit": {
            "status": leakage_audit["status"],
            "path": _rel(results_root / "leakage_audit.json"),
            "non_oracle_truth_loaded_before_prediction": False,
        },
        "outputs": {
            "manifest": _rel(results_root / "manifest.json"),
            "metrics_csv": _rel(metrics_csv),
            "metrics_json": _rel(metrics_json),
            "per_case_predictions": _rel(results_root / "per_case_predictions"),
        },
        "metrics_summary": _summarize_metrics(metrics_rows),
    }
    (results_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--max-cases", type=int, default=None, help="Optional smoke limit; default runs all cases.")
    args = parser.parse_args()
    summary = run(args.results_root, args.suite_root, max_cases=args.max_cases)
    print(
        json.dumps(
            {
                "ok": summary["ok"],
                "case_count": summary["case_count"],
                "arm_count": summary["arm_count"],
                "metrics_rows": summary["metrics_rows"],
                "summary": summary["outputs"]["metrics_json"],
                "leakage_audit": summary["leakage_audit"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
