#!/usr/bin/env python3
"""Generate strict meaningful-forcing heat/wave benchmark corpora.

A case is accepted only when the forced solution ``U_f`` differs materially from
an otherwise identical zero-forcing counterfactual ``U_0`` under the shared
strict gates in :mod:`gen_data.strict_counterfactual`.  Existing corpora are not
used as output roots; by default an existing strict root with summary/manifest
artifacts is treated as a collision unless ``--overwrite`` is supplied.

When ``--preprocess`` is requested, SR CSV targets are written from derivative
terms captured during the numerical solve (``u_t`` for heat, ``u_tt`` for wave,
plus ``u_xx`` and Robin traces), rather than by re-differentiating the saved
``t,x,u`` grids after generation.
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_f_candidates import make_candidates  # noqa: E402
from gen_data.generate_strict_v3_diverse_candidates import make_diverse_candidates  # noqa: E402
from gen_data.generate_wave_benchmark import (  # noqa: E402
    apply_robin,
    random_ic_robin,
    write_grid_csv,
)
from gen_data.strict_heat_adapter import HeatSolveTrace  # noqa: E402
from gen_data.strict_heat_adapter import solve_heat_trace as solve_heat_trace_adapter  # noqa: E402
from gen_data.strict_counterfactual import (  # noqa: E402
    StrictGatePolicy,
    assess_effect_gates,
    choose_smallest_passing_scale,
    counterfactual_metrics,
    parse_scale_schedule,
    quantiles,
    restricted_eval_forcing,
    scale_forcing_values,
    scaled_expression,
    strict_gate_policy,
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


@dataclass(frozen=True)
class BoundaryGTerm:
    """One smooth Fourier term in a time-dependent Robin target."""

    harmonic: int
    sin: float
    cos_minus_one: float


@dataclass(frozen=True)
class BoundaryGSpec:
    """Robin boundary target shared by both sides of a strict benchmark case.

    ``time_fourier`` is anchored so that ``g(0) == initial``.  This preserves
    the old random scalar ``g`` as the IC-compatible initial boundary value,
    while producing a genuinely non-constant target over the saved time domain.
    """

    mode: str
    initial: float
    expression: str
    terms: tuple[BoundaryGTerm, ...] = ()
    schema_version: int = 1
    reference: str = "PDESR2 Robin_gt_data uses smooth Fourier g(t); this spec keeps the old shared-boundary gate."


@dataclass(frozen=True)
class SolveTrace:
    """Solution plus solver-captured derivative traces for strict outputs.

    ``time_derivative`` is ``u_tt`` for wave and ``u_t`` for heat.  These arrays
    are populated while the solver advances the state, so downstream strict SR
    CSV targets do not need to re-differentiate the saved ``t,x,u`` grid.
    """

    ts: np.ndarray
    xs: np.ndarray
    U: np.ndarray
    time_derivative: np.ndarray
    time_derivative_name: str
    u_xx: np.ndarray
    g_left: np.ndarray
    g_right: np.ndarray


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


CANDIDATE_CACHE_GENERATOR = "gen_data/generate_strict_benchmarks.py:strict_candidate_cache_v2"
STRICT_V3_DIVERSE_VERSION = "strict_v3_diverse"
STRICT_V3_DIVERSE_CACHE_GENERATOR = "gen_data/generate_strict_v3_diverse_candidates.py:v1"
STRICT_V3_DIVERSE_TEMPLATE_SEMANTICS = "distinct_symbolic_skeletons_with_limited_numeric_resampling"


def _format_float_expr(value: float) -> str:
    return f"{float(value):.17g}"


def _boundary_g_expression(initial: float, terms: tuple[BoundaryGTerm, ...]) -> str:
    expr = _format_float_expr(initial)
    for term in terms:
        k = int(term.harmonic)
        sin_coeff = float(term.sin)
        cos_coeff = float(term.cos_minus_one)
        if abs(sin_coeff) > 0.0:
            expr += f" + ({_format_float_expr(sin_coeff)}) * sin({k} * pi * t)"
        if abs(cos_coeff) > 0.0:
            expr += f" + ({_format_float_expr(cos_coeff)}) * (cos({k} * pi * t) - 1)"
    return expr


def make_constant_boundary_g_spec(g: float) -> BoundaryGSpec:
    return BoundaryGSpec(
        mode="constant",
        initial=float(g),
        expression=_format_float_expr(g),
        terms=(),
    )


def make_time_fourier_boundary_g_spec(
    *,
    initial: float,
    rng: np.random.Generator,
    n_modes: int,
    amp_min: float,
    amp_max: float,
) -> BoundaryGSpec:
    """Create a smooth non-constant ``g(t)`` anchored at ``g(0)``.

    The term shape mirrors the PDESR2 reference's Fourier-in-time Robin source,
    but uses ``cos(k*pi*t)-1`` so the initial condition can still be generated
    with the existing scalar Robin target.
    """

    if n_modes < 1:
        raise ValueError("boundary_g_time_modes must be at least 1 for time_fourier")
    amp_lo = float(amp_min)
    amp_hi = float(amp_max)
    if not (0.0 <= amp_lo <= amp_hi):
        raise ValueError("boundary_g_amp_min/max must satisfy 0 <= min <= max")
    amp = float(rng.uniform(amp_lo, amp_hi))
    raw_terms: list[BoundaryGTerm] = []
    for harmonic in range(1, int(n_modes) + 1):
        scale = amp / harmonic
        raw_terms.append(
            BoundaryGTerm(
                harmonic=harmonic,
                sin=float(rng.normal(0.0, scale)),
                cos_minus_one=float(rng.normal(0.0, scale)),
            )
        )
    # Guard against the rare all-near-zero draw so g(t) is measurably non-constant.
    if max(abs(term.sin) + abs(term.cos_minus_one) for term in raw_terms) < 1.0e-6:
        first = raw_terms[0]
        raw_terms[0] = BoundaryGTerm(first.harmonic, sin=max(amp, 1.0e-3), cos_minus_one=first.cos_minus_one)
    terms = tuple(raw_terms)
    return BoundaryGSpec(
        mode="time_fourier",
        initial=float(initial),
        expression=_boundary_g_expression(float(initial), terms),
        terms=terms,
    )


def boundary_g_spec_to_dict(spec: BoundaryGSpec) -> dict[str, Any]:
    return {
        "schema_version": spec.schema_version,
        "mode": spec.mode,
        "canonical_path": "generation.boundary_g",
        "legacy_scalar_role": "parameters.g_left/g_right are initial-value compatibility aliases, not authoritative for time-dependent mode",
        "initial": spec.initial,
        "expression": spec.expression,
        "terms": [asdict(term) for term in spec.terms],
        "left": "same_as_expression",
        "right": "same_as_expression",
        "reference": spec.reference,
    }


def make_boundary_g_spec(case: RuntimeCase, args: argparse.Namespace) -> BoundaryGSpec:
    mode = str(getattr(args, "boundary_g_mode", "constant"))
    if mode == "constant":
        return make_constant_boundary_g_spec(case.g)
    if mode == "time_fourier":
        g_rng = np.random.default_rng(int(case.attempt_seed) ^ 0xB09D_A71E)
        return make_time_fourier_boundary_g_spec(
            initial=case.g,
            rng=g_rng,
            n_modes=int(args.boundary_g_time_modes),
            amp_min=float(args.boundary_g_amp_min),
            amp_max=float(args.boundary_g_amp_max),
        )
    raise ValueError(f"unsupported boundary_g_mode: {mode}")


def evaluate_boundary_g(spec: BoundaryGSpec, t: float | np.ndarray) -> float | np.ndarray:
    values = np.asarray(t, dtype=float)
    out = np.full_like(values, float(spec.initial), dtype=float)
    for term in spec.terms:
        k = int(term.harmonic)
        out = out + float(term.sin) * np.sin(k * np.pi * values)
        out = out + float(term.cos_minus_one) * (np.cos(k * np.pi * values) - 1.0)
    if np.isscalar(t):
        return float(out)
    return out


def boundary_callable(spec: BoundaryGSpec) -> float | Callable[[float], float]:
    if spec.mode == "constant":
        return float(spec.initial)
    return lambda t: float(evaluate_boundary_g(spec, t))


def _boundary_value(value: float | Callable[[float], float], t: float) -> float:
    return float(value(float(t)) if callable(value) else value)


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
    f_u_max_abs_corr: float
    f_u_min_shape_residual: float
    f_u_worst_profile: str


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
        f_u_max_abs_corr=nan,
        f_u_min_shape_residual=nan,
        f_u_worst_profile="",
    )


def forcing_field_from_trace(trace: SolveTrace, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Recover ``f(x)`` from solver-captured derivative terms, not saved-grid differencing."""

    if abs(float(args.gamma)) <= 1.0e-15:
        raise ValueError("gamma must be non-zero to recover forcing")
    interior = slice(1, -1)
    field = (
        trace.time_derivative[:, interior]
        - float(args.alpha) * trace.u_xx[:, interior]
        - float(args.beta) * trace.U[:, interior]
    ) / float(args.gamma)
    return trace.xs[interior], field


def _centered_norm(values: np.ndarray) -> tuple[np.ndarray, float]:
    centered = np.asarray(values, dtype=float) - float(np.mean(values))
    norm = float(np.linalg.norm(centered))
    return centered, norm


def solution_forcing_shape_diagnostics(
    *,
    f_values: np.ndarray,
    trace: SolveTrace,
    n_id: int,
) -> tuple[float, float, str]:
    """Return scale-invariant anti-copy diagnostics between ``f(x)`` and ``u(t,x)``.

    The PDE solution and forcing have different physical units, so this gate
    intentionally compares centered spatial *shape*, not raw magnitude.  Several
    representative solution profiles are checked; the worst absolute correlation
    and the corresponding projection residual are reported.  A residual near
    zero means a solution profile is effectively an affine copy of ``f(x)``.
    """

    f_centered, f_norm = _centered_norm(np.asarray(f_values, dtype=float)[1:-1])
    if not np.isfinite(f_norm) or f_norm < 1.0e-12:
        return float("nan"), float("nan"), "forcing_degenerate"

    U = np.asarray(trace.U, dtype=float)
    n_id = max(1, min(int(n_id), U.shape[0]))
    profiles = {
        "id_time_mean": U[:n_id].mean(axis=0),
        "id_final": U[n_id - 1],
        "ood_time_mean": U.mean(axis=0),
        "ood_final": U[-1],
    }
    max_abs_corr = -1.0
    min_residual = float("inf")
    worst_profile = ""
    for label, raw_profile in profiles.items():
        u_centered, u_norm = _centered_norm(np.asarray(raw_profile, dtype=float)[1:-1])
        if not np.isfinite(u_norm) or u_norm < 1.0e-12:
            return float("nan"), float("nan"), label
        corr = float(np.dot(f_centered, u_centered) / (f_norm * u_norm))
        abs_corr = abs(corr)
        residual = math.sqrt(max(0.0, 1.0 - min(abs_corr, 1.0) ** 2))
        if abs_corr > max_abs_corr:
            max_abs_corr = abs_corr
            min_residual = residual
            worst_profile = label
    if max_abs_corr < 0.0:
        return float("nan"), float("nan"), "missing_profile"
    return max_abs_corr, min_residual, worst_profile


def assess_numerics(
    *,
    f_values: np.ndarray,
    trace: SolveTrace,
    n_id: int,
    g: float,
    boundary_g_spec: BoundaryGSpec | None = None,
    args: argparse.Namespace,
) -> NumericalDiagnostics:
    xs = trace.xs
    U_ood = trace.U
    if not np.all(np.isfinite(U_ood)):
        return _nan_diag("nonfinite_solution")
    if not (
        np.all(np.isfinite(trace.time_derivative))
        and np.all(np.isfinite(trace.u_xx))
        and np.all(np.isfinite(trace.g_left))
        and np.all(np.isfinite(trace.g_right))
    ):
        return _nan_diag("nonfinite_solver_trace")

    U_id = U_ood[:n_id]
    f_rms = float(np.sqrt(np.mean(f_values[1:-1] ** 2)))
    u_rms_id = float(np.sqrt(np.mean(U_id**2)))
    u_rms_ood = float(np.sqrt(np.mean(U_ood**2)))
    u_max_abs = float(np.max(np.abs(U_ood)))
    early_rows = max(2, min(U_ood.shape[0], n_id // 4 if n_id >= 8 else 2))
    early = float(np.sqrt(np.mean(U_ood[:early_rows] ** 2)))
    growth_ratio = u_rms_ood / max(early, 1e-12)

    x_int, f_field = forcing_field_from_trace(trace, args)
    f_rec_id = f_field[:n_id].mean(axis=0)
    f_rec_ood = f_field.mean(axis=0)
    f_gt = np.interp(x_int, xs, f_values)
    rec_rms_id = float(np.sqrt(np.mean((f_rec_id - f_gt) ** 2)))
    rec_rms_ood = float(np.sqrt(np.mean((f_rec_ood - f_gt) ** 2)))
    f_gt_rms = max(float(np.sqrt(np.mean(f_gt**2))), 1e-12)
    rec_rel_id = rec_rms_id / f_gt_rms
    rec_rel_ood = rec_rms_ood / f_gt_rms

    g_left_series = np.asarray(trace.g_left[:n_id], dtype=float)
    g_right_series = np.asarray(trace.g_right[:n_id], dtype=float)
    g_avg_series = 0.5 * (g_left_series + g_right_series)
    g_left = float(np.mean(g_left_series))
    g_right = float(np.mean(g_right_series))
    g_mean = float(np.mean(g_avg_series))
    g_gap = float(np.mean(np.abs(g_left_series - g_right_series)))
    if boundary_g_spec is None or boundary_g_spec.mode == "constant":
        g_err = abs(g_mean - g)
    else:
        g_target = np.asarray(evaluate_boundary_g(boundary_g_spec, trace.ts[:n_id]), dtype=float)
        g_err = float(np.mean(np.abs(g_avg_series - g_target)))
    f_u_corr, f_u_residual, f_u_worst_profile = solution_forcing_shape_diagnostics(
        f_values=f_values,
        trace=trace,
        n_id=n_id,
    )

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
        (np.isfinite(f_u_corr) and np.isfinite(f_u_residual), "nonfinite_f_u_shape_metric"),
        (f_u_corr <= args.max_f_u_shape_corr, "f_u_shape_corr_too_high"),
        (f_u_residual >= args.min_f_u_shape_residual, "f_u_shape_residual_too_low"),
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
        f_u_max_abs_corr=f_u_corr,
        f_u_min_shape_residual=f_u_residual,
        f_u_worst_profile=f_u_worst_profile,
    )


def _candidate_cache_metadata(*, count: int, seed: int, strict_version: str) -> dict[str, Any]:
    if str(strict_version).lower() == STRICT_V3_DIVERSE_VERSION:
        return {
            "generator": STRICT_V3_DIVERSE_CACHE_GENERATOR,
            "strict_version": STRICT_V3_DIVERSE_VERSION,
            "candidate_budget": int(count),
            "seed": int(seed),
            "candidate_prefix": "STRICTV3D_SKEL",
            "template_semantics": STRICT_V3_DIVERSE_TEMPLATE_SEMANTICS,
            "resamples_per_skeleton": 8,
            "at_most_one_candidate_per_skeleton": True,
            "llm_reruns": False,
        }
    return {
        "generator": CANDIDATE_CACHE_GENERATOR,
        "strict_version": str(strict_version),
        "candidate_budget": int(count),
        "seed": int(seed),
        "curated_count": min(count, len(CURATED_STRICT_RUNTIME_WAVE)),
        "generated_count": max(0, int(count) - len(CURATED_STRICT_RUNTIME_WAVE)),
        "candidate_prefix": "STRICT_FCAND",
        "llm_reruns": False,
    }


def _strict_v3_metadata_from_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    count: int,
    seed: int,
) -> dict[str, Any]:
    metadata = _candidate_cache_metadata(
        count=count,
        seed=seed,
        strict_version=STRICT_V3_DIVERSE_VERSION,
    )
    signatures = [str((cand.get("skeleton") or {}).get("signature")) for cand in candidates]
    family_counts = Counter(str(cand.get("family", "unknown")) for cand in candidates)
    grammar_counts = Counter(
        str((cand.get("diversity") or {}).get("grammar_bucket", "unknown"))
        for cand in candidates
    )
    shape_counts = Counter(
        str((cand.get("diversity") or {}).get("shape_bucket", "unknown"))
        for cand in candidates
    )
    if candidates:
        first_id = str(candidates[0].get("id", "STRICTV3D_SKEL"))
        metadata["candidate_prefix"] = first_id.rsplit("_", 1)[0]
    metadata.update(
        {
            "unique_skeleton_count": len(set(signatures)),
            "family_counts": dict(sorted(family_counts.items())),
            "grammar_bucket_counts": dict(sorted(grammar_counts.items())),
            "shape_bucket_counts": dict(sorted(shape_counts.items())),
        }
    )
    return metadata


def _validate_strict_v3_candidate_cache(
    path: Path,
    *,
    metadata: Mapping[str, Any],
    raw_candidates: list[Any],
    raw_count: int,
    count: int,
    seed: int,
) -> None:
    """Reject malformed strict_v3 caches before expensive PDE solves start."""

    problems: list[str] = []

    required = {
        "generator": STRICT_V3_DIVERSE_CACHE_GENERATOR,
        "strict_version": STRICT_V3_DIVERSE_VERSION,
        "seed": int(seed),
        "template_semantics": STRICT_V3_DIVERSE_TEMPLATE_SEMANTICS,
        "at_most_one_candidate_per_skeleton": True,
        "llm_reruns": False,
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            problems.append(f"metadata[{key!r}] expected {expected!r}, found {metadata.get(key)!r}")

    try:
        raw_resamples = metadata.get("resamples_per_skeleton")
        if raw_resamples is None:
            raise TypeError
        resamples_per_skeleton = int(raw_resamples)
    except (TypeError, ValueError):
        resamples_per_skeleton = 0
    if resamples_per_skeleton <= 0:
        problems.append("metadata['resamples_per_skeleton'] must be a positive integer")

    candidate_budget = metadata.get("candidate_budget")
    try:
        if candidate_budget is None:
            raise TypeError
        candidate_budget_int = int(candidate_budget)
    except (TypeError, ValueError):
        candidate_budget_int = -1
        problems.append("metadata['candidate_budget'] must be an integer")

    disjoint_filter = metadata.get("disjoint_filter")
    if isinstance(disjoint_filter, Mapping):
        try:
            raw_remaining = disjoint_filter.get("remaining_candidate_count")
            if raw_remaining is None:
                raise TypeError
            remaining = int(raw_remaining)
        except (TypeError, ValueError):
            remaining = -1
        if remaining != raw_count:
            problems.append(
                "metadata['disjoint_filter']['remaining_candidate_count'] "
                f"expected {raw_count}, found {disjoint_filter.get('remaining_candidate_count')!r}"
            )
        if candidate_budget_int < raw_count:
            problems.append(
                f"metadata['candidate_budget']={candidate_budget!r} is smaller than raw_count={raw_count}"
            )
    elif candidate_budget_int != raw_count:
        problems.append(f"metadata['candidate_budget'] expected {raw_count}, found {candidate_budget!r}")

    ids: list[str] = []
    signatures: list[str] = []
    for idx, item in enumerate(raw_candidates, start=1):
        if not isinstance(item, Mapping):
            problems.append(f"candidate #{idx} is not an object")
            continue
        candidate_id = item.get("id") or item.get("candidate_id")
        if not candidate_id:
            problems.append(f"candidate #{idx} missing id")
        else:
            ids.append(str(candidate_id))

        raw_f_obj = item.get("f")
        f_obj: Mapping[str, Any] = raw_f_obj if isinstance(raw_f_obj, Mapping) else {}
        expr = item.get("expr") or item.get("expression") or f_obj.get("python")
        if not expr:
            problems.append(f"candidate {candidate_id or idx} missing f.python/expression")

        skeleton = item.get("skeleton")
        if not isinstance(skeleton, Mapping):
            problems.append(f"candidate {candidate_id or idx} missing skeleton metadata")
        else:
            signature = skeleton.get("signature")
            if not signature:
                problems.append(f"candidate {candidate_id or idx} missing skeleton.signature")
            else:
                signatures.append(str(signature))
            for key in ("family", "grammar_bucket", "accepted_resample_attempt"):
                if key not in skeleton:
                    problems.append(f"candidate {candidate_id or idx} missing skeleton.{key}")
            try:
                raw_accepted_attempt = skeleton.get("accepted_resample_attempt")
                if raw_accepted_attempt is None:
                    raise TypeError
                accepted_attempt = int(raw_accepted_attempt)
            except (TypeError, ValueError):
                accepted_attempt = 0
            if accepted_attempt <= 0:
                problems.append(f"candidate {candidate_id or idx} has invalid accepted_resample_attempt")
            elif resamples_per_skeleton > 0 and accepted_attempt > resamples_per_skeleton:
                problems.append(
                    f"candidate {candidate_id or idx} accepted_resample_attempt={accepted_attempt} "
                    f"exceeds metadata resamples_per_skeleton={resamples_per_skeleton}"
                )

        diversity = item.get("diversity")
        if not isinstance(diversity, Mapping):
            problems.append(f"candidate {candidate_id or idx} missing diversity metadata")
        else:
            for key in ("grammar_bucket", "shape_bucket", "case_bucket", "case_token"):
                if not diversity.get(key):
                    problems.append(f"candidate {candidate_id or idx} missing diversity.{key}")

    duplicate_ids = [value for value, n in Counter(ids).items() if n > 1]
    duplicate_signatures = [value for value, n in Counter(signatures).items() if n > 1]
    if duplicate_ids:
        problems.append(f"duplicate candidate ids: {duplicate_ids[:5]}")
    if duplicate_signatures:
        problems.append(f"duplicate skeleton signatures: {duplicate_signatures[:3]}")

    unique_skeleton_count = len(set(signatures))
    if unique_skeleton_count < count:
        problems.append(f"unique skeleton signatures {unique_skeleton_count} < requested {count}")
    metadata_unique = metadata.get("unique_skeleton_count")
    try:
        if metadata_unique is None:
            raise TypeError
        metadata_unique_int = int(metadata_unique)
    except (TypeError, ValueError):
        metadata_unique_int = -1
        problems.append("metadata['unique_skeleton_count'] must be an integer")
    if isinstance(disjoint_filter, Mapping):
        if metadata_unique_int < unique_skeleton_count:
            problems.append(
                f"metadata['unique_skeleton_count']={metadata_unique!r} < raw unique skeletons={unique_skeleton_count}"
            )
    elif metadata_unique_int != unique_skeleton_count:
        problems.append(
            f"metadata['unique_skeleton_count'] expected {unique_skeleton_count}, found {metadata_unique!r}"
        )

    if problems:
        preview = "; ".join(problems[:12])
        suffix = f"; ... {len(problems) - 12} more" if len(problems) > 12 else ""
        raise ValueError(f"{path}: invalid strict_v3_diverse candidate cache: {preview}{suffix}")


def _validate_candidate_cache_metadata(
    path: Path,
    *,
    metadata: Mapping[str, Any],
    raw_candidates: list[Any],
    raw_count: int,
    count: int,
    seed: int,
    strict_version: str,
) -> None:
    """Reject stale candidate caches before any PDE solve starts."""

    version = str(strict_version).lower()
    if raw_count < count:
        raise ValueError(f"{path}: candidate cache has {raw_count} candidates, requested {count}")
    if version == STRICT_V3_DIVERSE_VERSION:
        _validate_strict_v3_candidate_cache(
            path,
            metadata=metadata,
            raw_candidates=raw_candidates,
            raw_count=raw_count,
            count=count,
            seed=seed,
        )
        return
    if version != "strict_v2":
        return
    required = {
        "generator": CANDIDATE_CACHE_GENERATOR,
        "strict_version": version,
        "candidate_budget": int(count),
        "seed": int(seed),
        "llm_reruns": False,
    }
    mismatches = {
        key: {"expected": expected, "found": metadata.get(key)}
        for key, expected in required.items()
        if metadata.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"{path}: stale or unversioned strict_v2 candidate cache metadata: {mismatches}. "
            "Use a new candidate-json path or the same seed+candidate-count."
        )


def load_or_create_candidates(
    path: Path,
    *,
    count: int,
    seed: int,
    strict_version: str,
) -> tuple[list[StrictCandidate], dict[str, Any]]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        candidates: Sequence[Mapping[str, Any]]
        if str(strict_version).lower() == STRICT_V3_DIVERSE_VERSION:
            candidates = make_diverse_candidates(
                count=count,
                seed=seed,
                prefix="STRICTV3D_SKEL",
                resamples_per_skeleton=8,
            )
        else:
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
            json.dump(
                {
                    "metadata": (
                        _strict_v3_metadata_from_candidates(candidates, count=count, seed=seed)
                        if str(strict_version).lower() == STRICT_V3_DIVERSE_VERSION
                        else _candidate_cache_metadata(
                            count=count,
                            seed=seed,
                            strict_version=strict_version,
                        )
                    ),
                    "candidates": candidates,
                },
                fp,
                ensure_ascii=False,
                indent=2,
            )
    with path.open(encoding="utf-8") as fp:
        raw = json.load(fp)
    raw_candidates: list[Any]
    metadata: dict[str, Any]
    if isinstance(raw, dict):
        raw_candidate_payload = raw.get("candidates") or raw.get("accepted") or []
        if not isinstance(raw_candidate_payload, list):
            raise ValueError(f"candidate cache payload must be a list at {path}")
        raw_candidates = raw_candidate_payload
        raw_metadata = raw.get("metadata")
        metadata = raw_metadata if isinstance(raw_metadata, dict) else {}
    else:
        if not isinstance(raw, list):
            raise ValueError(f"candidate cache payload must be a list at {path}")
        raw_candidates = raw
        metadata = {
            "format": "legacy_list",
            "candidate_budget": len(raw_candidates) if isinstance(raw_candidates, list) else 0,
            "strict_version": "unknown",
        }
    _validate_candidate_cache_metadata(
        path,
        metadata=metadata,
        raw_candidates=raw_candidates,
        raw_count=len(raw_candidates),
        count=count,
        seed=seed,
        strict_version=strict_version,
    )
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
    cache_summary = {
        **dict(metadata),
        "path": str(path),
        "usable_count": len(parsed),
        "requested_count": int(count),
    }
    return parsed[:count], cache_summary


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


def _safe_case_token(text: str) -> str:
    token = "".join(ch for ch in str(text).upper() if ch.isalnum())
    return token[:24] or "UNK"


def _candidate_diversity(candidate: StrictCandidate) -> dict[str, Any]:
    raw_diversity = candidate.metadata.get("diversity")
    diversity: dict[str, Any] = raw_diversity if isinstance(raw_diversity, dict) else {}
    raw_skeleton = candidate.metadata.get("skeleton")
    skeleton: dict[str, Any] = raw_skeleton if isinstance(raw_skeleton, dict) else {}
    grammar_bucket = str(
        diversity.get("grammar_bucket")
        or skeleton.get("grammar_bucket")
        or candidate.family
        or "unknown"
    )
    shape_bucket = str(diversity.get("shape_bucket") or "unknown_shape")
    case_bucket = str(diversity.get("case_bucket") or f"{grammar_bucket}_{shape_bucket}")
    return {
        "grammar_bucket": grammar_bucket,
        "shape_bucket": shape_bucket,
        "case_bucket": case_bucket,
        "case_token": _safe_case_token(diversity.get("case_token") or case_bucket),
        "skeleton_signature": skeleton.get("signature"),
        "skeleton_id": skeleton.get("id"),
        "raw": diversity,
    }


def semantic_case_name(prefix: str, candidate: StrictCandidate, index: int, *, enabled: bool) -> str:
    if not enabled:
        return f"{prefix}_{index:03d}"
    token = _candidate_diversity(candidate)["case_token"]
    return f"{prefix}_{token}_{index:04d}"


def forcing_shape_vector(expr: str, xs: np.ndarray) -> np.ndarray:
    values = restricted_eval_forcing(expr, xs)
    values = np.asarray(values, dtype=float)
    centered = values - float(np.mean(values))
    norm = float(np.linalg.norm(centered))
    if not np.isfinite(norm) or norm < 1.0e-12:
        centered = values
        norm = float(np.linalg.norm(centered))
    if not np.isfinite(norm) or norm < 1.0e-12:
        return np.zeros_like(values, dtype=float)
    return centered / norm


def pde_effect_bucket(metrics: Mapping[str, Any]) -> str:
    values = [
        float(metrics[key])
        for key in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood", "effect_final_rel_ood")
        if metrics.get(key) is not None and math.isfinite(float(metrics[key]))
    ]
    score = min(values) if values else 0.0
    if score < 0.50:
        return "ELOW"
    if score < 0.90:
        return "EMID"
    return "EHIGH"


def _quota_cap(*, target_count: int, bucket_count: int, multiplier: float) -> int:
    if bucket_count <= 1:
        return max(1, int(target_count))
    return max(1, int(math.ceil((float(target_count) / float(bucket_count)) * float(multiplier))))


def init_diversity_state(
    *,
    candidates: list[StrictCandidate],
    target_count: int,
    quota_multiplier: float,
) -> dict[str, Any]:
    grammar_buckets = sorted({_candidate_diversity(candidate)["grammar_bucket"] for candidate in candidates})
    shape_buckets = sorted({_candidate_diversity(candidate)["shape_bucket"] for candidate in candidates})
    effect_buckets = ["ELOW", "EMID", "EHIGH"]
    return {
        "shape_vectors": [],
        "counts": {"grammar": Counter(), "shape": Counter(), "effect": Counter(), "case": Counter()},
        "caps": {
            "grammar": _quota_cap(target_count=target_count, bucket_count=len(grammar_buckets), multiplier=quota_multiplier),
            "shape": _quota_cap(target_count=target_count, bucket_count=len(shape_buckets), multiplier=quota_multiplier),
            "effect": _quota_cap(target_count=target_count, bucket_count=len(effect_buckets), multiplier=quota_multiplier),
        },
        "bucket_universe": {
            "grammar": grammar_buckets,
            "shape": shape_buckets,
            "effect": effect_buckets,
        },
        "quota_multiplier": float(quota_multiplier),
    }


def assess_diversity_acceptance(
    *,
    candidate: StrictCandidate,
    accepted_attempt: Mapping[str, Any],
    xs: np.ndarray,
    state: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[bool, str, dict[str, Any]]:
    div = _candidate_diversity(candidate)
    metrics = accepted_attempt["effect_metrics"]
    effect_bucket = pde_effect_bucket(metrics)
    vector = forcing_shape_vector(candidate.original_f_expr, xs)
    max_shape_similarity = 0.0
    for prior in state["shape_vectors"]:
        if len(prior) != len(vector):
            continue
        max_shape_similarity = max(max_shape_similarity, abs(float(np.dot(prior, vector))))
    info = {
        **div,
        "pde_effect_bucket": effect_bucket,
        "max_shape_similarity": max_shape_similarity,
        "shape_similarity_threshold": float(args.shape_similarity_threshold),
        "quota_caps": dict(state["caps"]),
    }
    if max_shape_similarity >= float(args.shape_similarity_threshold):
        return False, "shape_similarity_too_high", info

    quota_checks = [
        ("grammar", div["grammar_bucket"]),
        ("shape", div["shape_bucket"]),
        ("effect", effect_bucket),
    ]
    for axis, bucket in quota_checks:
        if state["counts"][axis][bucket] >= int(state["caps"][axis]):
            info["quota_axis"] = axis
            info["quota_bucket"] = bucket
            return False, f"quota_{axis}_full", info
    return True, "accepted", info


def update_diversity_state(*, state: dict[str, Any], info: Mapping[str, Any], vector: np.ndarray) -> None:
    state["shape_vectors"].append(vector)
    state["counts"]["grammar"][str(info["grammar_bucket"])] += 1
    state["counts"]["shape"][str(info["shape_bucket"])] += 1
    state["counts"]["effect"][str(info["pde_effect_bucket"])] += 1
    state["counts"]["case"][str(info["case_bucket"])] += 1


def diversity_summary(state: dict[str, Any] | None) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "caps": state["caps"],
        "bucket_universe": state["bucket_universe"],
        "counts": {
            axis: dict(sorted(counter.items()))
            for axis, counter in state["counts"].items()
        },
        "quota_multiplier": state["quota_multiplier"],
    }


def write_meta(
    path: Path,
    *,
    equation: str,
    case: RuntimeCase,
    args: argparse.Namespace,
    policy: StrictGatePolicy,
    accepted_attempt: dict[str, Any],
    diversity_info: Mapping[str, Any] | None,
    boundary_g_spec: BoundaryGSpec,
    idx: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    category = "Wave Equation" if equation == "wave" else "Diffusion / Heat Equation"
    time_lhs = "u_tt" if equation == "wave" else "u_t"
    initial_g = float(evaluate_boundary_g(boundary_g_spec, 0.0))
    meta = {
        "ode_id": args.pde_id_base + idx,
        "pde_id": args.pde_id_base + idx,
        "name": case.name,
        "dimension": 1,
        "category": category,
        "description": (
            "Strict meaningful-forcing benchmark accepted by comparing the forced solution "
            "against a same-configuration zero-forcing counterfactual. Robin boundary "
            f"target g is {boundary_g_spec.mode}."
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
            "g_left_initial": initial_g,
            "g_right_initial": initial_g,
            "g_legacy_scalar_role": (
                "initial_value_compatibility_alias; use generation.boundary_g or top-level g expressions "
                "as canonical for time-dependent mode"
            ),
            "boundary_g_mode": boundary_g_spec.mode,
        },
        "g": {
            "g_left": {"python": boundary_g_spec.expression},
            "g_right": {"python": boundary_g_spec.expression},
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
            "strict_gate_policy": policy.to_dict(),
            "candidate_budget": args.candidate_count,
            "candidate_id": case.candidate.candidate_id,
            "candidate_family": case.candidate.family,
            "candidate_metadata": json_safe(case.candidate.metadata),
            "original_f_expr": case.candidate.original_f_expr,
            "scaled_f_expr": accepted_attempt["scaled_f_expr"],
            "f_scale": accepted_attempt["f_scale"],
            "effect_metrics": accepted_attempt["effect_metrics"],
            "numerical_diagnostics": accepted_attempt["numerical_diagnostics"],
            "attempt_seed": case.attempt_seed,
            "boundary_g": boundary_g_spec_to_dict(boundary_g_spec),
            "boundary_g_contract": (
                "generation.boundary_g is the canonical boundary schema. "
                "parameters.g_left/g_right remain initial-value compatibility aliases."
            ),
            "ic_seed": case.ic_seed,
            "ic_amp": case.ic_amp,
            "ic_modes": case.ic_modes,
            "derivative_source": "solver_trace",
            "sr_csv_source": (
                "solver-captured u_t/u_tt, u_xx, and Robin boundary traces; "
                "not post-hoc finite differences over saved t,x,u grids"
            ),
            "counterfactual": "same IC/BC/PDE/grid/time settings except f(x)=0",
            "scale_policy": "whole-expression f_scale only; PDE coefficients and IC/BC unchanged",
        },
    }
    if diversity_info is not None:
        meta["generation"]["diversity"] = json_safe(dict(diversity_info))
    if equation == "wave":
        meta["parameters"]["u_t(x,0)"] = 0.0
    with path.open("w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2, allow_nan=False)


def preprocess_problem(data_root: Path, problem: str) -> None:
    """Legacy fallback: post-hoc grid differencing, intentionally not used by ``main``."""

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


def _subsample_indices(length: int, n: int) -> np.ndarray:
    """Return ``n`` monotonically non-decreasing indices into a time series."""

    if length <= 0:
        raise ValueError("cannot subsample an empty series")
    if n <= 0:
        return np.asarray([], dtype=int)
    if length <= n:
        return np.minimum(np.arange(n), length - 1)
    return np.asarray([min(int(k * length / n), length - 1) for k in range(n)], dtype=int)


def _write_sr_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fields = ["t", "x0", "x1", "x0_t", "x1_t"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: f"{row[field]:.10g}" for field in fields})


def _solver_trace_sr_rows(
    *,
    trace: SolveTrace,
    args: argparse.Namespace,
    f_values: np.ndarray,
    time_stop: int | None,
    split_name: str,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Build SR rows from derivatives captured inside the numerical solver."""

    stop = trace.U.shape[0] if time_stop is None else int(time_stop)
    if stop < 1:
        raise ValueError("solver trace split must contain at least one snapshot")
    subtrace = SolveTrace(
        ts=trace.ts[:stop],
        xs=trace.xs,
        U=trace.U[:stop],
        time_derivative=trace.time_derivative[:stop],
        time_derivative_name=trace.time_derivative_name,
        u_xx=trace.u_xx[:stop],
        g_left=trace.g_left[:stop],
        g_right=trace.g_right[:stop],
    )
    x_int, f_field = forcing_field_from_trace(subtrace, args)
    f_points = f_field.mean(axis=0)
    g_series = 0.5 * (subtrace.g_left + subtrace.g_right)
    g_indices = _subsample_indices(len(g_series), len(f_points))

    rows = [
        {
            "t": float(subtrace.ts[g_idx]),
            "x0": float(x0),
            "x1": float(subtrace.ts[g_idx]),
            "x0_t": float(f_target),
            "x1_t": float(g_series[g_idx]),
        }
        for x0, f_target, g_idx in zip(x_int, f_points, g_indices)
    ]

    f_gt = np.asarray(f_values[1:-1], dtype=float)
    f_err = f_points - f_gt
    g_left_mean = float(np.mean(subtrace.g_left))
    g_right_mean = float(np.mean(subtrace.g_right))
    diag = {
        "split": split_name,
        "derivative_source": "solver_trace",
        "equation_kind": args.equation,
        "time_derivative": trace.time_derivative_name,
        "n_snapshots": int(stop),
        "n_rows": len(rows),
        "f_recovery_rms_vs_gt": float(np.sqrt(np.mean(f_err**2))),
        "f_recovery_max_abs_err": float(np.max(np.abs(f_err))),
        "g_left_mean": g_left_mean,
        "g_right_mean": g_right_mean,
        "g_target_mean": float(np.mean(g_series)),
        "g_gt_left": None,
        "g_gt_right": None,
    }
    return rows, diag


def write_solver_trace_sr(
    *,
    data_root: Path,
    problem: str,
    trace: SolveTrace,
    args: argparse.Namespace,
    f_values: np.ndarray,
    n_id: int,
    g: float,
    boundary_g_spec: BoundaryGSpec | None = None,
) -> None:
    """Write strict SR CSVs from solver-captured derivatives and boundary traces."""

    out_dir = data_root / "sr" / problem
    id_rows, id_diag = _solver_trace_sr_rows(
        trace=trace,
        args=args,
        f_values=f_values,
        time_stop=n_id,
        split_name="id",
    )
    ood_rows, ood_diag = _solver_trace_sr_rows(
        trace=trace,
        args=args,
        f_values=f_values,
        time_stop=None,
        split_name="ood",
    )
    _write_sr_csv(out_dir / f"{problem}_train.csv", id_rows)
    _write_sr_csv(out_dir / f"{problem}_test_id.csv", id_rows)
    _write_sr_csv(out_dir / f"{problem}_test_ood.csv", ood_rows)
    g_spec = boundary_g_spec or make_constant_boundary_g_spec(g)
    g_payload = boundary_g_spec_to_dict(g_spec)
    boundary = {
        "problem": problem,
        "note": (
            "Generated by generate_strict_benchmarks.py from solver-captured "
            f"{trace.time_derivative_name}, u_xx, and Robin traces; no post-hoc "
            "time differentiation of saved t,x,u grids was used."
        ),
        "derivative_source": "solver_trace",
        "time_derivative": trace.time_derivative_name,
        "g": g_payload,
        "g_gt_left": g if g_spec.mode == "constant" else None,
        "g_gt_right": g if g_spec.mode == "constant" else None,
        "g_left_expression": g_spec.expression,
        "g_right_expression": g_spec.expression,
        "in_distribution": {
            **id_diag,
            "g_gt_left": g if g_spec.mode == "constant" else None,
            "g_gt_right": g if g_spec.mode == "constant" else None,
            "g_left_expression": g_spec.expression,
            "g_right_expression": g_spec.expression,
        },
        "out_of_distribution": {
            **ood_diag,
            "g_gt_left": g if g_spec.mode == "constant" else None,
            "g_gt_right": g if g_spec.mode == "constant" else None,
            "g_left_expression": g_spec.expression,
            "g_right_expression": g_spec.expression,
        },
    }
    with (out_dir / f"{problem}_boundary.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(boundary), fp, ensure_ascii=False, indent=2, allow_nan=False)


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


def _robin_measurements(
    u: np.ndarray,
    *,
    dx: float,
    s_left: float,
    s_right: float,
    lambda_left: float,
    lambda_right: float,
) -> tuple[float, float]:
    """Return left/right Robin measurements from a solver state."""

    ux_l = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * dx)
    ux_r = (3.0 * u[-1] - 4.0 * u[-2] + u[-3]) / (2.0 * dx)
    return (
        float(s_left) * ux_l + float(lambda_left) * u[0],
        float(s_right) * ux_r + float(lambda_right) * u[-1],
    )


def _wave_solver_terms(
    u: np.ndarray,
    *,
    dx: float,
    source: np.ndarray,
    alpha: float,
    beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(u_tt, u_xx)`` using the same stencil as the leapfrog update."""

    dx2 = dx * dx
    uxx = np.empty_like(u)
    uxx[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx2
    uxx[0] = uxx[1]
    uxx[-1] = uxx[-2]
    u_tt = float(alpha) * uxx + float(beta) * u + source
    return u_tt, uxx


def solve_wave_trace(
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
    g_left: float | Callable[[float], float],
    g_right: float | Callable[[float], float],
) -> SolveTrace:
    """Explicit leapfrog wave solve with solver-time ``u_tt``/``u_xx`` traces."""

    grid = np.asarray(xs, dtype=float)
    ic = np.asarray(initial_u, dtype=float)
    forcing = np.asarray(f_values, dtype=float)
    if grid.ndim != 1 or ic.shape != grid.shape or forcing.shape != grid.shape:
        raise ValueError("xs, initial_u, and f_values must be 1D arrays with the same shape")

    dx = float(grid[1] - grid[0])
    n_snapshots = int(round(t_end / snapshot_dt)) + 1
    nsub = max(1, int(round(snapshot_dt / dt_solve)))
    dt = snapshot_dt / nsub
    source = float(gamma) * forcing

    out = np.empty((n_snapshots, len(grid)), dtype=float)
    u_tt_out = np.empty_like(out)
    u_xx_out = np.empty_like(out)
    g_left_out = np.empty(n_snapshots, dtype=float)
    g_right_out = np.empty(n_snapshots, dtype=float)

    u_curr = ic.copy()
    apply_robin(
        u_curr,
        dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
        g_left=_boundary_value(g_left, 0.0),
        g_right=_boundary_value(g_right, 0.0),
    )
    out[0] = u_curr
    u_tt_out[0], u_xx_out[0] = _wave_solver_terms(
        u_curr,
        dx=dx,
        source=source,
        alpha=alpha,
        beta=beta,
    )
    g_left_out[0], g_right_out[0] = _robin_measurements(
        u_curr,
        dx=dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
    )

    u_next = u_curr.copy()
    u_next[1:-1] = (
        u_curr[1:-1]
        + dt * float(initial_velocity)
        + 0.5 * dt * dt * u_tt_out[0, 1:-1]
    )
    apply_robin(
        u_next,
        dx,
        s_left=s_left,
        s_right=s_right,
        lambda_left=lambda_left,
        lambda_right=lambda_right,
        g_left=_boundary_value(g_left, dt),
        g_right=_boundary_value(g_right, dt),
    )
    u_prev, u_curr = u_curr, u_next

    for snap in range(1, n_snapshots):
        for sub in range(nsub):
            if snap == 1 and sub == 0:
                continue
            u_tt, _ = _wave_solver_terms(
                u_curr,
                dx=dx,
                source=source,
                alpha=alpha,
                beta=beta,
            )
            u_next = u_curr.copy()
            u_next[1:-1] = 2.0 * u_curr[1:-1] - u_prev[1:-1] + dt * dt * u_tt[1:-1]
            t_next = ((snap - 1) * nsub + sub + 1) * dt
            apply_robin(
                u_next,
                dx,
                s_left=s_left,
                s_right=s_right,
                lambda_left=lambda_left,
                lambda_right=lambda_right,
                g_left=_boundary_value(g_left, t_next),
                g_right=_boundary_value(g_right, t_next),
            )
            u_prev, u_curr = u_curr, u_next
        out[snap] = u_curr
        u_tt_out[snap], u_xx_out[snap] = _wave_solver_terms(
            u_curr,
            dx=dx,
            source=source,
            alpha=alpha,
            beta=beta,
        )
        g_left_out[snap], g_right_out[snap] = _robin_measurements(
            u_curr,
            dx=dx,
            s_left=s_left,
            s_right=s_right,
            lambda_left=lambda_left,
            lambda_right=lambda_right,
        )

    ts = np.linspace(0.0, snapshot_dt * (n_snapshots - 1), n_snapshots)
    return SolveTrace(
        ts=ts,
        xs=grid,
        U=out,
        time_derivative=u_tt_out,
        time_derivative_name="u_tt",
        u_xx=u_xx_out,
        g_left=g_left_out,
        g_right=g_right_out,
    )


def _heat_trace_to_common(trace: HeatSolveTrace) -> SolveTrace:
    return SolveTrace(
        ts=trace.ts,
        xs=trace.xs,
        U=trace.U,
        time_derivative=trace.u_t,
        time_derivative_name="u_t",
        u_xx=trace.u_xx,
        g_left=trace.g_left,
        g_right=trace.g_right,
    )


def solve_family_trace(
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
    boundary_g_spec: BoundaryGSpec | None = None,
) -> SolveTrace:
    g_spec = boundary_g_spec or make_constant_boundary_g_spec(g)
    g_value = boundary_callable(g_spec)
    common: dict[str, Any] = dict(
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
        g_left=g_value,
        g_right=g_value,
    )
    if equation == "wave":
        return solve_wave_trace(initial_velocity=0.0, **common)
    return _heat_trace_to_common(solve_heat_trace_adapter(**common))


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
    boundary_g_spec: BoundaryGSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility wrapper returning only ``(ts, U)`` from solver traces."""

    trace = solve_family_trace(
        equation,
        xs=xs,
        snapshot_dt=snapshot_dt,
        t_end=t_end,
        dt_solve=dt_solve,
        initial_u=initial_u,
        f_values=f_values,
        args=args,
        g=g,
        boundary_g_spec=boundary_g_spec,
    )
    return trace.ts, trace.U


def attempt_case(
    *,
    equation: str,
    case: RuntimeCase,
    xs: np.ndarray,
    scales: list[float],
    policy: StrictGatePolicy,
    args: argparse.Namespace,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], SolveTrace | None]:
    boundary_g_spec = make_boundary_g_spec(case, args)
    base_f_values = restricted_eval_forcing(case.candidate.original_f_expr, xs)
    if not np.all(np.isfinite(base_f_values)):
        return None, [
            {
                "f_scale": None,
                "accepted": False,
                "reason": "nonfinite_forcing",
            }
        ], None

    initial_g = float(evaluate_boundary_g(boundary_g_spec, 0.0))
    u0 = random_ic_robin(
        xs,
        lambda_left=args.lambda_left,
        lambda_right=args.lambda_right,
        g_left=initial_g,
        g_right=initial_g,
        n_modes=case.ic_modes,
        amp=case.ic_amp,
        seed=case.ic_seed,
        s_left=args.s_left,
        s_right=args.s_right,
    )
    zero_values = np.zeros_like(base_f_values)
    zero_trace = solve_family_trace(
        equation,
        xs=xs,
        snapshot_dt=args.snapshot_dt,
        t_end=args.t_ood_end,
        dt_solve=args.dt_solve,
        initial_u=u0,
        f_values=zero_values,
        args=args,
        g=case.g,
        boundary_g_spec=boundary_g_spec,
    )
    U_zero_ood = zero_trace.U
    n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1

    def assess_scale(scale: float) -> dict[str, Any]:
        f_values = scale_forcing_values(base_f_values, scale)
        try:
            trace = solve_family_trace(
                equation,
                xs=xs,
                snapshot_dt=args.snapshot_dt,
                t_end=args.t_ood_end,
                dt_solve=args.dt_solve,
                initial_u=u0,
                f_values=f_values,
                args=args,
                g=case.g,
                boundary_g_spec=boundary_g_spec,
            )
        except Exception as exc:  # numerical guard / solver failure is an attempt-level rejection
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": "solver_error",
                "error": str(exc),
            }
        if not np.allclose(trace.ts, zero_trace.ts):
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": "time_grid_mismatch",
            }

        diag = assess_numerics(
            f_values=f_values,
            trace=trace,
            n_id=n_id,
            g=case.g,
            boundary_g_spec=boundary_g_spec,
            args=args,
        )
        diag_dict = asdict(diag)
        effect_metrics = counterfactual_metrics(trace.U, U_zero_ood, n_id=n_id)
        if not diag.accepted:
            return {
                "f_scale": scale,
                "accepted": False,
                "reason": diag.reason,
                "numerical_diagnostics": diag_dict,
                "effect_metrics": effect_metrics,
                "scaled_f_expr": scaled_expression(case.candidate.original_f_expr, scale),
            }
        effects_ok, effect_reason = assess_effect_gates(effect_metrics, policy.thresholds)
        accepted = bool(effects_ok)
        return {
            "f_scale": scale,
            "accepted": accepted,
            "reason": "accepted" if accepted else effect_reason,
            "strict_gate_policy": policy.to_dict(),
            "numerical_diagnostics": diag_dict,
            "effect_metrics": effect_metrics,
            "scaled_f_expr": scaled_expression(case.candidate.original_f_expr, scale),
            "_solution": trace,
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
        "diversity_case_bucket",
        "diversity_grammar_bucket",
        "diversity_shape_bucket",
        "diversity_pde_effect_bucket",
        "max_shape_similarity",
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
        "f_u_max_abs_corr",
        "f_u_min_shape_residual",
        "f_u_worst_profile",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            raw_diversity = row.get("diversity")
            diversity: dict[str, Any] = raw_diversity if isinstance(raw_diversity, dict) else {}
            flat.update(
                {
                    "diversity_case_bucket": diversity.get("case_bucket", ""),
                    "diversity_grammar_bucket": diversity.get("grammar_bucket", ""),
                    "diversity_shape_bucket": diversity.get("shape_bucket", ""),
                    "diversity_pde_effect_bucket": diversity.get("pde_effect_bucket", ""),
                    "max_shape_similarity": diversity.get("max_shape_similarity", ""),
                }
            )
            writer.writerow({field: flat.get(field, "") for field in fields})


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
    candidate_metadata: Mapping[str, Any],
    policy: StrictGatePolicy,
    accepted: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    diversity_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    scale_values = [float(row["f_scale"]) for row in accepted]
    metrics = {
        key: quantiles(float(row[key]) for row in accepted if row.get(key) is not None)
        for key in (
            "effect_rel_id",
            "effect_rel_ood",
            "effect_rel_late_ood",
            "effect_final_rel_ood",
            "f_scale",
            "f_u_max_abs_corr",
            "f_u_min_shape_residual",
        )
    }
    reject_counts = Counter(str(row.get("reason", "unknown")) for row in rejected)
    gate_items = policy.thresholds.gate_items()
    return {
        "generator": "gen_data/generate_strict_benchmarks.py",
        "strict_version": args.strict_version,
        "equation_kind": args.equation,
        "strict_gate_policy": policy.to_dict(),
        "candidate_json": str(candidate_json),
        "candidate_metadata": dict(candidate_metadata),
        "candidate_budget": args.candidate_count,
        "data_root": str(Path(args.data_root)),
        "prefix": args.prefix,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted": [
            {
                "name": row["name"],
                "candidate_id": row["candidate_id"],
                "diversity": row.get("diversity"),
                "f_scale": row["f_scale"],
                "effect_rel_id": row["effect_rel_id"],
                "effect_rel_ood": row["effect_rel_ood"],
                "effect_rel_late_ood": row["effect_rel_late_ood"],
                "effect_final_rel_ood": row.get("effect_final_rel_ood"),
                "f_u_max_abs_corr": row.get("f_u_max_abs_corr"),
                "f_u_min_shape_residual": row.get("f_u_min_shape_residual"),
                "f_u_worst_profile": row.get("f_u_worst_profile"),
                "boundary_g_mode": row.get("boundary_g_mode"),
            }
            for row in accepted
        ],
        "target_count": args.target_count,
        "underfilled": len(accepted) < args.target_count,
        "effect_gate_verified": all(
            all(float(row[key]) >= float(threshold) for key, threshold, _ in gate_items)
            for row in accepted
        ),
        "f_u_shape_gate_verified": all(
            float(row.get("f_u_max_abs_corr", float("inf"))) <= float(args.max_f_u_shape_corr)
            and float(row.get("f_u_min_shape_residual", float("-inf"))) >= float(args.min_f_u_shape_residual)
            for row in accepted
        ),
        "derivative_source": "solver_trace",
        "boundary_g_mode": args.boundary_g_mode,
        "no_overwrite_root": str(Path(args.data_root)),
        "config": vars(args),
        "rejection_reasons": dict(sorted(reject_counts.items())),
        "scale_distribution": dict(sorted(Counter(str(v) for v in scale_values).items())),
        "quantiles": metrics,
        "diversity_profile": args.diversity_profile,
        "diversity_summary": diversity_summary(diversity_state),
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
    ap.add_argument(
        "--allow-underfill",
        action="store_true",
        help=(
            "Permit a partial strict run to exit successfully. Without this flag, "
            "the command fails after writing artifacts when accepted < target-count."
        ),
    )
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
    ap.add_argument(
        "--boundary-g-mode",
        choices=["constant", "time_fourier"],
        default="constant",
        help="Robin boundary target mode; time_fourier creates a shared non-constant g(t) anchored at the old scalar g.",
    )
    ap.add_argument("--boundary-g-time-modes", type=int, default=4)
    ap.add_argument("--boundary-g-amp-min", type=float, default=0.15)
    ap.add_argument("--boundary-g-amp-max", type=float, default=0.45)

    ap.add_argument("--f-scale-schedule", default="1,2,4,8")
    ap.add_argument("--min-effect-rel-id", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-ood", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-late-ood", type=float, default=None)
    ap.add_argument("--min-effect-final-rel-ood", type=float, default=None)

    ap.add_argument("--min-f-rms", type=float, default=0.20)
    ap.add_argument("--min-u-rms", type=float, default=0.02)
    ap.add_argument("--max-abs-u", type=float, default=25.0)
    ap.add_argument("--max-growth-ratio", type=float, default=12.0)
    ap.add_argument("--max-recovery-rms-id", type=float, default=0.50)
    ap.add_argument("--max-recovery-rel-id", type=float, default=0.35)
    ap.add_argument("--max-recovery-rms-ood", type=float, default=0.75)
    ap.add_argument("--max-g-avg-abs-err", type=float, default=0.25)
    ap.add_argument("--max-g-side-gap", type=float, default=0.55)
    ap.add_argument(
        "--max-f-u-shape-corr",
        type=float,
        default=0.985,
        help=(
            "Reject cases where any representative solution profile is too close "
            "to an affine copy of f(x) by centered absolute correlation."
        ),
    )
    ap.add_argument(
        "--min-f-u-shape-residual",
        type=float,
        default=0.15,
        help=(
            "Reject cases where the best scale-invariant residual between f(x) "
            "and representative u profiles is too small."
        ),
    )
    ap.add_argument("--diversity-profile", choices=["none", STRICT_V3_DIVERSE_VERSION], default="none")
    ap.add_argument("--shape-similarity-threshold", type=float, default=0.985)
    ap.add_argument("--diversity-quota-multiplier", type=float, default=2.5)
    ap.add_argument("--semantic-case-names", action="store_true")
    args = ap.parse_args()

    if args.data_root is None:
        args.data_root = f"data/benchmarks/{args.strict_version}/{args.equation}"
    if args.prefix is None:
        version_suffix = str(args.strict_version).upper()
        if str(args.strict_version).lower() == STRICT_V3_DIVERSE_VERSION:
            args.prefix = "WSTRICTV3D" if args.equation == "wave" else "HSTRICTV3D"
        else:
            args.prefix = (
                f"WBENCH_{version_suffix}"
                if args.equation == "wave"
                else f"HBENCH_{version_suffix}"
            )
    if args.alpha is None:
        args.alpha = 0.02 if args.equation == "wave" else 0.01
    if args.beta is None:
        args.beta = -0.03 if args.equation == "wave" else 0.03
    if args.gamma is None:
        args.gamma = 0.04 if args.equation == "wave" else 0.02
    if args.pde_id_base is None:
        args.pde_id_base = 300000 if args.equation == "wave" else 400000
    if args.min_effect_rel_late_ood is None:
        args.min_effect_rel_late_ood = (
            0.30
            if str(args.strict_version).lower() == "strict_v2" and args.equation == "heat"
            else 0.25
        )
    if (
        args.min_effect_final_rel_ood is None
        and str(args.strict_version).lower() == "strict_v2"
        and args.equation == "heat"
    ):
        args.min_effect_final_rel_ood = 0.30
    if not (0.0 <= float(args.max_f_u_shape_corr) <= 1.0):
        raise ValueError("--max-f-u-shape-corr must be in [0, 1]")
    if not (0.0 <= float(args.min_f_u_shape_residual) <= 1.0):
        raise ValueError("--min-f-u-shape-residual must be in [0, 1]")
    if str(args.strict_version).lower() == STRICT_V3_DIVERSE_VERSION:
        if args.diversity_profile == "none":
            args.diversity_profile = STRICT_V3_DIVERSE_VERSION
        args.semantic_case_names = True
    return args


def main() -> None:
    args = parse_args()
    scales = parse_scale_schedule(args.f_scale_schedule)
    policy = strict_gate_policy(
        equation_kind=args.equation,
        strict_version=args.strict_version,
        min_effect_rel_id=args.min_effect_rel_id,
        min_effect_rel_ood=args.min_effect_rel_ood,
        min_effect_rel_late_ood=args.min_effect_rel_late_ood,
        min_effect_final_rel_ood=args.min_effect_final_rel_ood,
    )
    data_root = Path(args.data_root)
    candidate_json = Path(args.candidate_json) if args.candidate_json else default_candidate_json(data_root)
    ensure_output_root(data_root, overwrite=args.overwrite)
    candidates, candidate_metadata = load_or_create_candidates(
        candidate_json,
        count=args.candidate_count,
        seed=args.seed,
        strict_version=args.strict_version,
    )
    diversity_state = (
        init_diversity_state(
            candidates=candidates,
            target_count=args.target_count,
            quota_multiplier=args.diversity_quota_multiplier,
        )
        if args.diversity_profile != "none"
        else None
    )

    xs = np.linspace(0.0, args.length, args.nx)
    rng = np.random.default_rng(args.seed)
    accepted_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    next_index = args.start_index

    for candidate in candidates:
        if len(accepted_records) >= args.target_count:
            break
        name = semantic_case_name(
            args.prefix,
            candidate,
            next_index,
            enabled=bool(args.semantic_case_names),
        )
        next_index += 1

        attempt_seed = int(rng.integers(1, 2**31 - 1))
        case_rng = np.random.default_rng(attempt_seed)
        case = make_runtime_case(
            candidate=candidate,
            name=name,
            attempt_seed=attempt_seed,
            rng=case_rng,
            equation=args.equation,
        )
        boundary_g_spec = make_boundary_g_spec(case, args)
        accepted_attempt, attempts, solution = attempt_case(
            equation=args.equation,
            case=case,
            xs=xs,
            scales=scales,
            policy=policy,
            args=args,
        )
        base_record = {
            "name": name,
            "equation_kind": args.equation,
            "strict_version": args.strict_version,
            "strict_gate_policy": policy.to_dict(),
            "candidate_id": candidate.candidate_id,
            "candidate_family": candidate.family,
            "original_f_expr": candidate.original_f_expr,
            "attempt_seed": case.attempt_seed,
            "ic_seed": case.ic_seed,
            "ic_amp": case.ic_amp,
            "ic_modes": case.ic_modes,
            "g": case.g,
            "boundary_g_mode": boundary_g_spec.mode,
            "boundary_g": boundary_g_spec_to_dict(boundary_g_spec),
            "attempted_scales": attempts,
        }
        if accepted_attempt is None or solution is None:
            final_reason = attempts[-1].get("reason", "rejected") if attempts else "rejected"
            rejected_records.append({**base_record, "accepted": False, "reason": final_reason})
            print(f"[reject] {name} candidate={candidate.candidate_id} reason={final_reason}")
            continue

        diversity_info: dict[str, Any] | None = None
        diversity_vector: np.ndarray | None = None
        if diversity_state is not None:
            diversity_ok, diversity_reason, diversity_info = assess_diversity_acceptance(
                candidate=candidate,
                accepted_attempt=accepted_attempt,
                xs=xs,
                state=diversity_state,
                args=args,
            )
            if not diversity_ok:
                metrics = accepted_attempt["effect_metrics"]
                diag = accepted_attempt["numerical_diagnostics"]
                rejected_records.append(
                    {
                        **base_record,
                        "accepted": False,
                        "f_scale": accepted_attempt["f_scale"],
                        "scaled_f_expr": accepted_attempt["scaled_f_expr"],
                        **metrics,
                        **diag,
                        "reason": diversity_reason,
                        "diversity": json_safe(diversity_info),
                    }
                )
                print(f"[reject] {name} candidate={candidate.candidate_id} reason={diversity_reason}")
                continue
            diversity_vector = forcing_shape_vector(candidate.original_f_expr, xs)
            name = semantic_case_name(
                args.prefix,
                candidate,
                len(accepted_records) + args.start_index,
                enabled=bool(args.semantic_case_names),
            )
            case.name = name
            base_record["name"] = name

        problem_paths = [
            data_root / "json" / f"{name}.json",
            data_root / "2D" / f"{name}.csv",
            data_root / "2D" / f"{name}_ood.csv",
        ]
        if not args.overwrite and any(path.exists() for path in problem_paths):
            raise FileExistsError(f"strict problem output already exists for {name}; use a new prefix/root or --overwrite")

        trace = solution
        n_id = int(round(args.t_id_end / args.snapshot_dt)) + 1
        write_meta(
            data_root / "json" / f"{name}.json",
            equation=args.equation,
            case=case,
            args=args,
            policy=policy,
            accepted_attempt=accepted_attempt,
            diversity_info=diversity_info,
            boundary_g_spec=boundary_g_spec,
            idx=len(accepted_records) + args.start_index,
        )
        write_grid_csv(data_root / "2D" / f"{name}.csv", trace.ts[:n_id], trace.xs, trace.U[:n_id])
        write_grid_csv(data_root / "2D" / f"{name}_ood.csv", trace.ts, trace.xs, trace.U)
        if args.preprocess:
            accepted_f_values = scale_forcing_values(
                restricted_eval_forcing(candidate.original_f_expr, trace.xs),
                accepted_attempt["f_scale"],
            )
            write_solver_trace_sr(
                data_root=data_root,
                problem=name,
                trace=trace,
                args=args,
                f_values=accepted_f_values,
                n_id=n_id,
                g=case.g,
                boundary_g_spec=boundary_g_spec,
            )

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
        if diversity_info is not None:
            row["diversity"] = json_safe(diversity_info)
        accepted_records.append(row)
        if diversity_state is not None and diversity_info is not None and diversity_vector is not None:
            update_diversity_state(state=diversity_state, info=diversity_info, vector=diversity_vector)
        manifest_rows.append(row)
        print(
            f"[accept] {name} family={candidate.family} scale={accepted_attempt['f_scale']:.4g} "
            f"effect_id={metrics['effect_rel_id']:.3f} effect_ood={metrics['effect_rel_ood']:.3f} "
            f"late_ood={metrics['effect_rel_late_ood']:.3f} "
            f"final_ood={metrics.get('effect_final_rel_ood', float('nan')):.3f} "
            f"f_u_corr={diag['f_u_max_abs_corr']:.3f}"
        )

    data_root.mkdir(parents=True, exist_ok=True)
    with (data_root / "accepted.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(accepted_records), fp, ensure_ascii=False, indent=2, allow_nan=False)
    with (data_root / "rejected.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(rejected_records), fp, ensure_ascii=False, indent=2, allow_nan=False)
    write_manifest_csv(data_root / "manifest.csv", manifest_rows)
    write_splits_csv(data_root / "splits.csv", accepted_records)
    summary = build_summary(
        args=args,
        candidate_json=candidate_json,
        candidate_metadata=candidate_metadata,
        policy=policy,
        accepted=accepted_records,
        rejected=rejected_records,
        diversity_state=diversity_state,
    )
    with (data_root / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(json_safe(summary), fp, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"[done] equation={args.equation} accepted={len(accepted_records)} rejected={len(rejected_records)} "
        f"root={data_root} summary={data_root / 'summary.json'}"
    )
    if len(accepted_records) < args.target_count:
        message = (
            f"target-count not reached: accepted={len(accepted_records)} target={args.target_count}. "
            "Increase --candidate-count, use a repaired second pass, or pass --allow-underfill for an exploratory run."
        )
        print(
            f"[warn] {message} Strict gates were not weakened.",
            file=sys.stderr,
        )
        if not args.allow_underfill:
            raise SystemExit(message)


if __name__ == "__main__":
    main()
