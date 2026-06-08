#!/usr/bin/env python3
"""Generate strict meaningful-forcing heat/wave benchmark corpora.

A case is accepted only when the forced solution ``U_f`` differs materially from
an otherwise identical zero-forcing counterfactual ``U_0`` under the shared
strict gates in :mod:`gen_data.strict_counterfactual`.  Existing corpora are not
used as output roots; by default an existing strict root with summary/manifest
artifacts is treated as a collision unless ``--overwrite`` is supplied.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_f_candidates import make_candidates  # noqa: E402
from gen_data.generate_wave_benchmark import (  # noqa: E402
    apply_robin,
    boundary_stats,
    random_ic_robin,
    solve_wave,
    write_grid_csv,
)
from gen_data.strict_heat_adapter import solve_heat as solve_heat_adapter  # noqa: E402
from gen_data.strict_counterfactual import (  # noqa: E402
    EffectThresholds,
    assess_effect_gates,
    choose_smallest_passing_scale,
    counterfactual_metrics,
    parse_scale_schedule,
    quantiles,
    restricted_eval_forcing,
    scale_forcing_values,
    scaled_expression,
)


def json_safe(value: Any) -> Any:
    """Convert non-finite floats to ``None`` so JSON artifacts stay strict."""

    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


@dataclass
class StrictCandidate:
    candidate_id: str
    family: str
    original_f_expr: str
    metadata: dict[str, Any]


@dataclass
class RuntimeCase:
    name: str
    candidate: StrictCandidate
    attempt_seed: int
    g: float
    ic_seed: int
    ic_amp: float
    ic_modes: int


CURATED_STRICT_EXPR = (
    "0.6 * sin(pi * x) + 1.4 * cos(pi * x) + "
    "1.4 * sin(2 * pi * x) - 0.2 * cos(2 * pi * x) - "
    "0.9 * sin(3 * pi * x) + 2.5 * cos(3 * pi * x) - "
    "1.2 * sin(4 * pi * x) - 0.7 * cos(4 * pi * x)"
)


CURATED_STRICT_RUNTIME_WAVE = [
    {"g": 2.2152805278618377, "ic_seed": 1892783321, "ic_amp": 0.44121017111185057, "ic_modes": 12},
    {"g": 2.2800085481448766, "ic_seed": 566977184, "ic_amp": 0.3865246075515764, "ic_modes": 8},
]


@dataclass
class NumericalDiagnostics:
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


def _nan_diag(reason: str) -> NumericalDiagnostics:
    nan = float("nan")
    return NumericalDiagnostics(
        accepted=False,
        reason=reason,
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
    g_left: float,
    g_right: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit finite-difference solver for ``u_t = alpha*u_xx + beta*u + gamma*f``."""

    dx = float(xs[1] - xs[0])
    n_snapshots = int(round(t_end / snapshot_dt)) + 1
    nsub = max(1, int(round(snapshot_dt / dt_solve)))
    dt = snapshot_dt / nsub
    dx2 = dx * dx
    source = gamma * np.asarray(f_values, dtype=float)

    # Explicit heat stability guard for the diffusion term.  Reaction/source are
    # still checked through finite/growth gates after solving.
    if alpha > 0.0 and dt > 0.50 * dx2 / alpha:
        raise ValueError(
            f"unstable explicit heat step: dt={dt:.4g} exceeds 0.5*dx^2/alpha={0.50 * dx2 / alpha:.4g}"
        )

    u = np.array(initial_u, dtype=float).copy()
    apply_robin(
        u,
        dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
        g_left=g_left,
        g_right=g_right,
    )
    out = np.empty((n_snapshots, len(xs)), dtype=float)
    out[0] = u

    for snap in range(1, n_snapshots):
        for _ in range(nsub):
            u_new = u.copy()
            uxx = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx2
            u_new[1:-1] = u[1:-1] + dt * (alpha * uxx + beta * u[1:-1] + source[1:-1])
            apply_robin(
                u_new,
                dx,
                s_left=s_left,
                s_right=s_right,
                lambda_left=lambda_left,
                lambda_right=lambda_right,
                g_left=g_left,
                g_right=g_right,
            )
            u = u_new
        out[snap] = u

    ts = np.linspace(0.0, snapshot_dt * (n_snapshots - 1), n_snapshots)
    return ts, out


def recover_forcing_np(
    U: np.ndarray,
    ts: np.ndarray,
    xs: np.ndarray,
    *,
    equation: str,
    alpha: float,
    beta: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt = float(ts[1] - ts[0])
    dx = float(xs[1] - xs[0])
    j = np.arange(1, U.shape[1] - 1)
    u_xx = (U[:, j + 1] - 2.0 * U[:, j] + U[:, j - 1]) / (dx * dx)
    if equation == "wave":
        time_term = (U[2:, :] - 2.0 * U[1:-1, :] + U[:-2, :]) / (dt * dt)
    else:
        time_term = (U[2:, :] - U[:-2, :]) / (2.0 * dt)
    f_field = (time_term[:, j] - alpha * u_xx[1:-1, :] - beta * U[1:-1, :][:, j]) / gamma
    return xs[j], f_field.mean(axis=0)


def assess_numerics(
    *,
    equation: str,
    f_values: np.ndarray,
    ts: np.ndarray,
    xs: np.ndarray,
    U_ood: np.ndarray,
    n_id: int,
    g: float,
    args: argparse.Namespace,
) -> NumericalDiagnostics:
    if not np.all(np.isfinite(U_ood)):
        return _nan_diag("nonfinite_solution")

    U_id = U_ood[:n_id]
    f_rms = float(np.sqrt(np.mean(f_values[1:-1] ** 2)))
    u_rms_id = float(np.sqrt(np.mean(U_id**2)))
    u_rms_ood = float(np.sqrt(np.mean(U_ood**2)))
    u_max_abs = float(np.max(np.abs(U_ood)))
    early_rows = max(2, min(U_ood.shape[0], n_id // 4 if n_id >= 8 else 2))
    early = float(np.sqrt(np.mean(U_ood[:early_rows] ** 2)))
    growth_ratio = u_rms_ood / max(early, 1e-12)

    x_int, f_rec_id = recover_forcing_np(
        U_id,
        ts[:n_id],
        xs,
        equation=equation,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )
    _, f_rec_ood = recover_forcing_np(
        U_ood,
        ts,
        xs,
        equation=equation,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
    )
    f_gt = np.interp(x_int, xs, f_values)
    rec_rms_id = float(np.sqrt(np.mean((f_rec_id - f_gt) ** 2)))
    rec_rms_ood = float(np.sqrt(np.mean((f_rec_ood - f_gt) ** 2)))
    f_gt_rms = max(float(np.sqrt(np.mean(f_gt**2))), 1e-12)
    rec_rel_id = rec_rms_id / f_gt_rms
    rec_rel_ood = rec_rms_ood / f_gt_rms

    g_mean, g_left, g_right, g_gap = boundary_stats(
        U_id,
        ts[:n_id],
        xs,
        s_left=args.s_left,
        s_right=args.s_right,
        lambda_left=args.lambda_left,
        lambda_right=args.lambda_right,
    )
    g_err = abs(g_mean - g)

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

    return NumericalDiagnostics(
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


def load_or_create_candidates(path: Path, *, count: int, seed: int) -> list[StrictCandidate]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        curated = [
            {
                "id": f"STRICT_CURATED_{idx:03d}",
                "family": "curated_fourier_robin",
                "f": {"python": CURATED_STRICT_EXPR},
                "metadata": {
                    "source": "strict generator bootstrap",
                    "note": "Curated to make tiny smoke runs exercise acceptance paths under strict wave gates.",
                },
                "strict_runtime": {"wave": runtime},
            }
            for idx, runtime in enumerate(CURATED_STRICT_RUNTIME_WAVE, start=1)
        ]
        generated_count = max(0, count - len(curated))
        candidates = curated[:count] + make_candidates(count=generated_count, seed=seed, prefix="STRICT_FCAND")
        with path.open("w", encoding="utf-8") as fp:
            json.dump(candidates, fp, ensure_ascii=False, indent=2)
    with path.open(encoding="utf-8") as fp:
        raw = json.load(fp)
    if isinstance(raw, dict):
        raw_candidates = raw.get("candidates") or raw.get("accepted") or []
    else:
        raw_candidates = raw
    parsed: list[StrictCandidate] = []
    for i, item in enumerate(raw_candidates, start=1):
        if not isinstance(item, dict):
            continue
        f_obj = item.get("f") or item.get("forcing_term") or {}
        expr = item.get("expr") or item.get("expression")
        if isinstance(f_obj, dict):
            expr = expr or f_obj.get("python")
        if isinstance(expr, list):
            expr = expr[0]
        if not expr:
            continue
        parsed.append(
            StrictCandidate(
                candidate_id=str(item.get("id") or item.get("candidate_id") or f"candidate_{i:03d}"),
                family=str(item.get("family") or item.get("kind") or "unknown"),
                original_f_expr=str(expr),
                metadata={k: v for k, v in item.items() if k not in {"f", "forcing_term"}},
            )
        )
    if not parsed:
        raise ValueError(f"no usable forcing candidates found in {path}")
    return parsed[:count]


def default_candidate_json(data_root: Path) -> Path:
    parent = data_root.parent if data_root.name in {"heat", "wave"} else data_root
    return parent / "f_candidates.json"


def ensure_output_root(data_root: Path, *, overwrite: bool) -> None:
    if overwrite:
        return
    collision_files = [
        data_root / "accepted.json",
        data_root / "rejected.json",
        data_root / "manifest.csv",
        data_root / "splits.csv",
        data_root / "summary.json",
    ]
    existing = [str(p) for p in collision_files if p.exists()]
    if existing:
        raise FileExistsError(
            "strict output root already contains generation artifacts; use a new versioned root "
            f"or --overwrite: {existing}"
        )


def write_meta(
    path: Path,
    *,
    equation: str,
    case: RuntimeCase,
    args: argparse.Namespace,
    accepted_attempt: dict[str, Any],
    idx: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    category = "Wave Equation" if equation == "wave" else "Diffusion / Heat Equation"
    time_lhs = "u_tt" if equation == "wave" else "u_t"
    meta = {
        "ode_id": args.pde_id_base + idx,
        "pde_id": args.pde_id_base + idx,
        "name": case.name,
        "dimension": 1,
        "category": category,
        "description": (
            "Strict meaningful-forcing benchmark accepted by comparing the forced solution "
            "against a same-configuration zero-forcing counterfactual."
        ),
        "equation": {"python": [f"{time_lhs} = {args.alpha} * u_xx + {args.beta} * u + {args.gamma} * f"]},
        "parameters": {
            "alpha": args.alpha,
            "beta": args.beta,
            "gamma": args.gamma,
            "s_left": args.s_left,
            "s_right": args.s_right,
            "lambda_left": args.lambda_left,
            "lambda_right": args.lambda_right,
            "g_left": case.g,
            "g_right": case.g,
        },
        "f": {"python": accepted_attempt["scaled_f_expr"]},
        "forcing_term": {"python": accepted_attempt["scaled_f_expr"]},
        "time_domain": {
            "t_start": 0.0,
            "t_end": args.t_id_end,
            "t_ood_end": args.t_ood_end,
            "dt": args.dt_solve,
            "snapshot_dt": args.snapshot_dt,
            "L": args.length,
        },
        "generation": {
            "script": "gen_data/generate_strict_benchmarks.py",
            "strict_version": args.strict_version,
            "equation_kind": equation,
            "candidate_id": case.candidate.candidate_id,
            "candidate_family": case.candidate.family,
            "original_f_expr": case.candidate.original_f_expr,
            "scaled_f_expr": accepted_attempt["scaled_f_expr"],
            "f_scale": accepted_attempt["f_scale"],
            "effect_metrics": accepted_attempt["effect_metrics"],
            "numerical_diagnostics": accepted_attempt["numerical_diagnostics"],
            "attempt_seed": case.attempt_seed,
            "ic_seed": case.ic_seed,
            "ic_amp": case.ic_amp,
            "ic_modes": case.ic_modes,
            "counterfactual": "same IC/BC/PDE/grid/time settings except f(x)=0",
            "scale_policy": "whole-expression f_scale only; PDE coefficients and IC/BC unchanged",
        },
    }
    if equation == "wave":
        meta["parameters"]["u_t(x,0)"] = 0.0
    with path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2, allow_nan=False)


def preprocess_problem(data_root: Path, problem: str) -> None:
    import preprocess_pde

    meta_path = data_root / "json" / f"{problem}.json"
    id_path = data_root / "2D" / f"{problem}.csv"
    ood_path = data_root / "2D" / f"{problem}_ood.csv"
    out_dir = data_root / "sr" / problem
    with meta_path.open(encoding="utf-8") as fp:
        meta = json.load(fp)
    id_rows, id_diag = preprocess_pde.build_rows(str(id_path), meta)
    ood_rows, ood_diag = preprocess_pde.build_rows(str(ood_path), meta)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_train.csv"), id_rows)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_test_id.csv"), id_rows)
    preprocess_pde.write_csv(str(out_dir / f"{problem}_test_ood.csv"), ood_rows)
    boundary = {
        "problem": problem,
        "note": "Generated by generate_strict_benchmarks.py; g is a shared boundary constant.",
        "in_distribution": id_diag,
        "out_of_distribution": ood_diag,
    }
    with (out_dir / f"{problem}_boundary.json").open("w", encoding="utf-8") as fp:
        json.dump(boundary, fp, ensure_ascii=False, indent=2)


def make_runtime_case(
    *,
    candidate: StrictCandidate,
    name: str,
    attempt_seed: int,
    rng: np.random.Generator,
    equation: str | None = None,
) -> RuntimeCase:
    strict_runtime = candidate.metadata.get("strict_runtime")
    if isinstance(strict_runtime, dict):
        runtime = strict_runtime.get(equation or "") or strict_runtime.get("default")
        if isinstance(runtime, dict):
            return RuntimeCase(
                name=name,
                candidate=candidate,
                attempt_seed=attempt_seed,
                g=float(runtime["g"]),
                ic_seed=int(runtime["ic_seed"]),
                ic_amp=float(runtime["ic_amp"]),
                ic_modes=int(runtime["ic_modes"]),
            )
    return RuntimeCase(
        name=name,
        candidate=candidate,
        attempt_seed=attempt_seed,
        g=float(rng.uniform(-2.5, 2.5)),
        ic_seed=int(rng.integers(1, 2**31 - 1)),
        ic_amp=float(rng.uniform(0.08, 0.45)),
        ic_modes=int(rng.integers(6, 18)),
    )


def solve_family(
    equation: str,
    *,
    xs: np.ndarray,
    snapshot_dt: float,
    t_end: float,
    dt_solve: float,
    initial_u: np.ndarray,
    f_values: np.ndarray,
    args: argparse.Namespace,
    g: float,
) -> tuple[np.ndarray, np.ndarray]:
    common = dict(
        xs=xs,
        snapshot_dt=snapshot_dt,
        t_end=t_end,
        dt_solve=dt_solve,
        initial_u=initial_u,
        f_values=f_values,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        s_left=args.s_left,
        s_right=args.s_right,
        lambda_left=args.lambda_left,
        lambda_right=args.lambda_right,
        g_left=g,
        g_right=g,
    )
    if equation == "wave":
        return solve_wave(initial_velocity=0.0, **common)
    return solve_heat_adapter(**common)


def attempt_case(
    *,
    equation: str,
    case: RuntimeCase,
    xs: np.ndarray,
    scales: list[float],
    thresholds: EffectThresholds,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[np.ndarray, np.ndarray] | None]:
    base_f_values = restricted_eval_forcing(case.candidate.original_f_expr, xs)
    if not np.all(np.isfinite(base_f_values)):
        return None, [
            {
                "f_scale": None,
                "accepted": False,
                "reason": "nonfinite_forcing",
            }
        ], None

    u0 = random_ic_robin(
        xs,
        lambda_left=args.lambda_left,
        lambda_right=args.lambda_right,
        g_left=case.g,
        g_right=case.g,
        n_modes=case.ic_modes,
        amp=case.ic_amp,
        seed=case.ic_seed,
        s_left=args.s_left,
        s_right=args.s_right,
    )
    zero_values = np.zeros_like(base_f_values)
    ts_zero, U_zero_ood = solve_family(
        equation,
        xs=xs,
        snapshot_dt=args.snapshot_dt,
        t_end=args.t_ood_end,
        dt_solve=args.dt_solve,
        initial_u=u0,
        f_values=zero_values,
        args=args,
        g=case.g,
    )
    n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1

    def assess_scale(scale: float) -> dict[str, Any]:
        f_values = scale_forcing_values(base_f_values, scale)
        try:
            ts, U_ood = solve_family(
                equation,
                xs=xs,
                snapshot_dt=args.snapshot_dt,
                t_end=args.t_ood_end,
                dt_solve=args.dt_solve,
                initial_u=u0,
                f_values=f_values,
                args=args,
                g=case.g,
            )
        except Exception as exc:  # numerical guard / solver failure is an attempt-level rejection
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": "solver_error",
                "error": str(exc),
            }
        if not np.allclose(ts, ts_zero):
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": "time_grid_mismatch",
            }

        diag = assess_numerics(
            equation=equation,
            f_values=f_values,
            ts=ts,
            xs=xs,
            U_ood=U_ood,
            n_id=n_id,
            g=case.g,
            args=args,
        )
        diag_dict = asdict(diag)
        effect_metrics = counterfactual_metrics(U_ood, U_zero_ood, n_id=n_id)
        if not diag.accepted:
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": diag.reason,
                "numerical_diagnostics": diag_dict,
                "effect_metrics": effect_metrics,
                "scaled_f_expr": scaled_expression(case.candidate.original_f_expr, scale),
            }
        effects_ok, effect_reason = assess_effect_gates(effect_metrics, thresholds)
        accepted = bool(effects_ok)
        return {
            "f_scale": scale,
            "accepted": accepted,
            "reason": "accepted" if accepted else effect_reason,
            "numerical_diagnostics": diag_dict,
            "effect_metrics": effect_metrics,
            "scaled_f_expr": scaled_expression(case.candidate.original_f_expr, scale),
            "_solution": (ts, U_ood),
        }

    accepted_attempt, attempts = choose_smallest_passing_scale(scales, assess_scale)
    solution = None
    if accepted_attempt is not None:
        solution = accepted_attempt.pop("_solution")  # keep large arrays out of manifests
    for attempt in attempts:
        attempt.pop("_solution", None)
    return accepted_attempt, attempts, solution


def write_manifest_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "name",
        "equation_kind",
        "candidate_id",
        "candidate_family",
        "f_scale",
        "effect_rel_id",
        "effect_rel_ood",
        "effect_rel_late_ood",
        "effect_final_rel_id",
        "effect_final_rel_ood",
        "effect_corr_id",
        "effect_corr_ood",
        "f_rms",
        "u_rms_id",
        "u_rms_ood",
        "u_max_abs",
        "growth_ratio",
        "recovery_rms_id",
        "recovery_rel_id",
        "recovery_rms_ood",
        "recovery_rel_ood",
        "g_avg_abs_err_id",
        "g_side_gap_id",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_splits_csv(path: Path, accepted: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["name", "split", "path"])
        writer.writeheader()
        for row in accepted:
            name = row["name"]
            writer.writerow({"name": name, "split": "train", "path": f"sr/{name}/{name}_train.csv"})
            writer.writerow({"name": name, "split": "test_id", "path": f"sr/{name}/{name}_test_id.csv"})
            writer.writerow({"name": name, "split": "test_ood", "path": f"sr/{name}/{name}_test_ood.csv"})


def build_summary(
    *,
    args: argparse.Namespace,
    candidate_json: Path,
    accepted: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
) -> dict[str, Any]:
    scale_values = [float(row["f_scale"]) for row in accepted]
    metrics = {
        key: quantiles(float(row[key]) for row in accepted if row.get(key) is not None)
        for key in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood", "f_scale")
    }
    reject_counts = Counter(str(row.get("reason", "unknown")) for row in rejected)
    return {
        "generator": "gen_data/generate_strict_benchmarks.py",
        "strict_version": args.strict_version,
        "equation_kind": args.equation,
        "candidate_json": str(candidate_json),
        "data_root": str(Path(args.data_root)),
        "prefix": args.prefix,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": [
            {
                "name": row["name"],
                "candidate_id": row["candidate_id"],
                "f_scale": row["f_scale"],
                "effect_rel_id": row["effect_rel_id"],
                "effect_rel_ood": row["effect_rel_ood"],
                "effect_rel_late_ood": row["effect_rel_late_ood"],
            }
            for row in accepted
        ],
        "target_count": args.target_count,
        "underfilled": len(accepted) < args.target_count,
        "effect_gate_verified": all(
            row["effect_rel_id"] >= args.min_effect_rel_id
            and row["effect_rel_ood"] >= args.min_effect_rel_ood
            and row["effect_rel_late_ood"] >= args.min_effect_rel_late_ood
            for row in accepted
        ),
        "no_overwrite_root": str(Path(args.data_root)),
        "config": vars(args),
        "rejection_reasons": dict(sorted(reject_counts.items())),
        "scale_distribution": dict(sorted(Counter(str(v) for v in scale_values).items())),
        "quantiles": metrics,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate strict counterfactual heat/wave benchmark problems")
    ap.add_argument("--equation", choices=["heat", "wave"], required=True)
    ap.add_argument("--candidate-json", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--strict-version", default="strict_v1")
    ap.add_argument("--start-index", type=int, default=1)
    ap.add_argument("--candidate-count", type=int, default=200)
    ap.add_argument("--target-count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260604)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preprocess", action="store_true")

    ap.add_argument("--nx", type=int, default=101)
    ap.add_argument("--length", type=float, default=1.0)
    ap.add_argument("--snapshot-dt", type=float, default=0.01)
    ap.add_argument("--dt-solve", type=float, default=0.001)
    ap.add_argument("--t-id-end", type=float, default=1.0)
    ap.add_argument("--t-ood-end", type=float, default=10.0)

    # Family defaults are overwritten below after parsing when omitted.
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--s-left", type=float, default=1.0)
    ap.add_argument("--s-right", type=float, default=1.0)
    ap.add_argument("--lambda-left", type=float, default=1.0)
    ap.add_argument("--lambda-right", type=float, default=1.0)
    ap.add_argument("--pde-id-base", type=int, default=None)

    ap.add_argument("--f-scale-schedule", default="1,2,4,8")
    ap.add_argument("--min-effect-rel-id", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-ood", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-late-ood", type=float, default=0.25)

    ap.add_argument("--min-f-rms", type=float, default=0.20)
    ap.add_argument("--min-u-rms", type=float, default=0.02)
    ap.add_argument("--max-abs-u", type=float, default=25.0)
    ap.add_argument("--max-growth-ratio", type=float, default=12.0)
    ap.add_argument("--max-recovery-rms-id", type=float, default=0.50)
    ap.add_argument("--max-recovery-rel-id", type=float, default=0.35)
    ap.add_argument("--max-recovery-rms-ood", type=float, default=0.75)
    ap.add_argument("--max-g-avg-abs-err", type=float, default=0.25)
    ap.add_argument("--max-g-side-gap", type=float, default=0.55)
    args = ap.parse_args()

    if args.data_root is None:
        args.data_root = f"data/benchmarks/{args.strict_version}/{args.equation}"
    if args.prefix is None:
        args.prefix = "WBENCH_STRICT_V1" if args.equation == "wave" else "HBENCH_STRICT_V1"
    if args.alpha is None:
        args.alpha = 0.02 if args.equation == "wave" else 0.01
    if args.beta is None:
        args.beta = -0.03 if args.equation == "wave" else 0.03
    if args.gamma is None:
        args.gamma = 0.04 if args.equation == "wave" else 0.02
    if args.pde_id_base is None:
        args.pde_id_base = 300000 if args.equation == "wave" else 400000
    return args


def main() -> None:
    args = parse_args()
    scales = parse_scale_schedule(args.f_scale_schedule)
    thresholds = EffectThresholds(
        min_effect_rel_id=args.min_effect_rel_id,
        min_effect_rel_ood=args.min_effect_rel_ood,
        min_effect_rel_late_ood=args.min_effect_rel_late_ood,
    )
    data_root = Path(args.data_root)
    candidate_json = Path(args.candidate_json) if args.candidate_json else default_candidate_json(data_root)
    ensure_output_root(data_root, overwrite=args.overwrite)
    candidates = load_or_create_candidates(candidate_json, count=args.candidate_count, seed=args.seed)

    xs = np.linspace(0.0, args.length, args.nx)
    rng = np.random.default_rng(args.seed)
    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    next_index = args.start_index

    for candidate in candidates:
        if len(accepted_records) >= args.target_count:
            break
        name = f"{args.prefix}_{next_index:03d}"
        next_index += 1
        problem_paths = [
            data_root / "json" / f"{name}.json",
            data_root / "2D" / f"{name}.csv",
            data_root / "2D" / f"{name}_ood.csv",
        ]
        if not args.overwrite and any(path.exists() for path in problem_paths):
            raise FileExistsError(f"strict problem output already exists for {name}; use a new prefix/root or --overwrite")

        attempt_seed = int(rng.integers(1, 2**31 - 1))
        case_rng = np.random.default_rng(attempt_seed)
        case = make_runtime_case(
            candidate=candidate,
            name=name,
            attempt_seed=attempt_seed,
            rng=case_rng,
            equation=args.equation,
        )
        accepted_attempt, attempts, solution = attempt_case(
            equation=args.equation,
            case=case,
            xs=xs,
            scales=scales,
            thresholds=thresholds,
            args=args,
        )
        base_record = {
            "name": name,
            "equation_kind": args.equation,
            "candidate_id": candidate.candidate_id,
            "candidate_family": candidate.family,
            "original_f_expr": candidate.original_f_expr,
            "attempt_seed": case.attempt_seed,
            "ic_seed": case.ic_seed,
            "ic_amp": case.ic_amp,
            "ic_modes": case.ic_modes,
            "g": case.g,
            "attempted_scales": attempts,
        }
        if accepted_attempt is None or solution is None:
            final_reason = attempts[-1].get("reason", "rejected") if attempts else "rejected"
            rejected_records.append({**base_record, "accepted": False, "reason": final_reason})
            print(f"[reject] {name} candidate={candidate.candidate_id} reason={final_reason}")
            continue

        ts, U_ood = solution
        n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
        write_meta(
            data_root / "json" / f"{name}.json",
            equation=args.equation,
            case=case,
            args=args,
            accepted_attempt=accepted_attempt,
            idx=len(accepted_records) + args.start_index,
        )
        write_grid_csv(data_root / "2D" / f"{name}.csv", ts[:n_id], xs, U_ood[:n_id])
        write_grid_csv(data_root / "2D" / f"{name}_ood.csv", ts, xs, U_ood)
        if args.preprocess:
            preprocess_problem(data_root, name)

        metrics = accepted_attempt["effect_metrics"]
        diag = accepted_attempt["numerical_diagnostics"]
        row = {
            **base_record,
            "accepted": True,
            "reason": "accepted",
            "f_scale": accepted_attempt["f_scale"],
            "scaled_f_expr": accepted_attempt["scaled_f_expr"],
            **metrics,
            **diag,
        }
        accepted_records.append(row)
        manifest_rows.append(row)
        print(
            f"[accept] {name} family={candidate.family} scale={accepted_attempt['f_scale']:.4g} "
            f"effect_id={metrics['effect_rel_id']:.3f} effect_ood={metrics['effect_rel_ood']:.3f} "
            f"late_ood={metrics['effect_rel_late_ood']:.3f}"
        )

    data_root.mkdir(parents=True, exist_ok=True)
    with (data_root / "accepted.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(accepted_records), fp, ensure_ascii=False, indent=2, allow_nan=False)
    with (data_root / "rejected.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(rejected_records), fp, ensure_ascii=False, indent=2, allow_nan=False)
    write_manifest_csv(data_root / "manifest.csv", manifest_rows)
    write_splits_csv(data_root / "splits.csv", accepted_records)
    summary = build_summary(args=args, candidate_json=candidate_json, accepted=accepted_records, rejected=rejected_records)
    with (data_root / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(summary), fp, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"[done] equation={args.equation} accepted={len(accepted_records)} rejected={len(rejected_records)} "
        f"root={data_root} summary={data_root / 'summary.json'}"
    )
    if len(accepted_records) < args.target_count:
        print(
            "[warn] target-count not reached. Increase --candidate-count or report under-fill; strict gates were not weakened.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
