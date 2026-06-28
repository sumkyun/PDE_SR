#!/usr/bin/env python3
"""Generate and verify strict f(x,t) benchmark-ladder data.

This suite adapts the main-branch strict benchmark acceptance idea to the
current large-PDE direct-residual experiment.  It creates finite-difference
manufactured traces for

    u_t = alpha*u_xx + beta*u + gamma*f(x,t)

and accepts a case only when the generated benchmark itself passes truth-aware
validity gates.  These truth fields are evaluation-only artifacts; LLM prompt
construction must not read them.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
JSON_DIR = ROOT / "json"
CSV_DIR = ROOT / "csv"
ACCEPTED_PATH = ROOT / "accepted.json"
REJECTED_PATH = ROOT / "rejected.json"
SUMMARY_PATH = ROOT / "summary.json"
README_PATH = ROOT / "README.md"

ALPHA = 0.01
BETA = 0.03
GAMMA = 0.80
NX = 101
T_ID_END = 1.0
T_OOD_END = 2.0
DT = 1e-4
SAVE_INTERVAL = 100
TARGET_COUNT = 9
F_U_NORM_EPS = 1e-12
DIVERSITY_MAX_SIMILARITY = 0.985

THRESHOLDS: dict[str, float] = {
    "expression_rms_min": 1e-4,
    "expression_std_over_rms_min": 0.03,
    "expression_max_abs_over_rms_max": 35.0,
    "effect_rel_id_min": 0.30,
    "effect_rel_ood_min": 0.30,
    "effect_rel_late_ood_min": 0.25,
    "f_rms_min": 0.20,
    "u_rms_id_min": 0.02,
    "u_max_abs_max": 25.0,
    "growth_ratio_max": 12.0,
    "recovery_rms_id_max": 0.50,
    "recovery_rel_id_max": 0.35,
    "recovery_rms_ood_max": 0.75,
    "f_u_max_abs_corr_max": 0.985,
    "f_u_min_shape_residual_min": 0.15,
    "diversity_max_similarity_max": DIVERSITY_MAX_SIMILARITY,
}

FxtEvaluator = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class CaseSpec:
    problem_id: str
    level: int
    name: str
    f_expr: str
    grammar_note: str
    shape_bucket: str
    effect_bucket: str


CASE_SPECS: tuple[CaseSpec, ...] = (
    CaseSpec(
        "ID_01",
        1,
        "separable_sin_exp_decay",
        "1.2 * sin(1.7 * x) * exp(-0.8 * t)",
        "separable product: sin(x-scale) times exp(t-scale)",
        "separable_product",
        "strong",
    ),
    CaseSpec(
        "ID_02",
        1,
        "separable_cos_linear_time",
        "1.0 * cos(2.1 * x) * (0.6 + 0.4 * t)",
        "separable product: cos(x-scale) times affine time envelope",
        "separable_product",
        "moderate",
    ),
    CaseSpec(
        "ID_03",
        2,
        "exp_x_sin_time_offset",
        "1.1 * exp(-1.2 * x) * sin(1.4 * t + 0.2)",
        "separable exponential x envelope with shifted sinusoidal time factor",
        "separable_shifted",
        "strong",
    ),
    CaseSpec(
        "ID_04",
        2,
        "additive_x_time_terms",
        "0.8 * sin(1.3 * x) + 0.7 * cos(1.1 * t)",
        "additive x-only and t-only components",
        "additive_components",
        "strong",
    ),
    CaseSpec(
        "ID_05",
        3,
        "exp_envelope_plus_power",
        "0.9 * exp(-0.7 * x) * (0.5 + sin(1.2 * t)) + 0.4 * pow(x, 1.5)",
        "product plus power term",
        "mixed_product_power",
        "strong",
    ),
    CaseSpec(
        "ID_06",
        3,
        "mixed_phase_sin_cos",
        "0.7 * sin(1.4 * x + 0.8 * t) + 0.5 * cos(2.0 * x - 0.6 * t)",
        "non-separable mixed x/t phases",
        "mixed_phase",
        "strong",
    ),
    CaseSpec(
        "ID_07",
        3,
        "time_modulated_spatial_sum",
        "(0.8 + 0.5 * sin(1.3 * t)) * (sin(1.7 * x) + 0.4 * cos(2.5 * x))",
        "time-modulated spatial sum",
        "modulated_spatial_sum",
        "strong",
    ),
    CaseSpec(
        "ID_08",
        4,
        "mixed_xt_enveloped_sum",
        "0.85 * (sin(2.2 * x * t + 0.3 * t) + 0.45 * cos(2.7 * x + 1.1 * t)) * exp(-0.4 * t)",
        "x*t interaction plus mixed phase under exponential time envelope",
        "xt_interaction_envelope",
        "strong",
    ),
    CaseSpec(
        "ID_09",
        4,
        "compound_time_modulated_mixed_source",
        "(sin(1.6 * x + 0.7 * t) + 0.4 * exp(-0.8 * x)) * (0.6 + 0.3 * cos(1.5 * t))",
        "mixed phase and exponential x term modulated by time factor",
        "compound_modulation",
        "strong",
    ),
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def canonical_json(payload: Any) -> Any:
    """Normalize JSON-compatible payloads before manifest equality checks."""
    return json.loads(json.dumps(payload, sort_keys=True, default=_json_default, allow_nan=False))


def _validate_expr_ast(tree: ast.AST) -> None:
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.USub,
        ast.UAdd,
    )
    allowed_names = {"x", "t", "sin", "cos", "exp", "pow"}
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            raise ValueError(f"unsupported expression node: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in allowed_names:
            raise ValueError(f"unsupported expression symbol: {node.id}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in {"sin", "cos", "exp", "pow"}:
                raise ValueError("unsupported expression function call")


def compile_expr(expr: str) -> FxtEvaluator:
    tree = ast.parse(expr, mode="eval")
    _validate_expr_ast(tree)
    code = compile(tree, "<fxt-benchmark-expression>", "eval")

    def evaluator(x: np.ndarray, t: np.ndarray) -> np.ndarray:
        with np.errstate(all="ignore"):
            value = eval(  # noqa: S307 - restricted evaluator for benchmark truth expressions
                code,
                {"__builtins__": {}},
                {"x": x, "t": t, "sin": np.sin, "cos": np.cos, "exp": np.exp, "pow": np.power},
            )
        out = np.asarray(value, dtype=float)
        if out.shape == ():
            out = np.full_like(np.broadcast_arrays(x, t)[0], float(out), dtype=float)
        expected = np.broadcast_shapes(np.shape(x), np.shape(t))
        if out.shape != expected:
            out = np.broadcast_to(out, expected).astype(float)
        return out

    return evaluator


def grid(t_end: float) -> tuple[np.ndarray, np.ndarray]:
    n_saves = int(round(t_end / (DT * SAVE_INTERVAL))) + 1
    times = np.linspace(0.0, t_end, n_saves, dtype=float)
    xs = np.linspace(0.0, 1.0, NX, dtype=float)
    return times, xs


def initial_condition(case_index: int, xs: np.ndarray) -> np.ndarray:
    k = float(case_index)
    u = 0.18 * (
        np.sin((4.2 + 0.2 * k) * xs + 0.31 * k)
        + 0.45 * np.cos((5.1 + 0.17 * k) * xs + 0.3)
        + 0.15 * np.sin((2.7 + 0.11 * k) * xs)
    )
    u[0] = 0.0
    u[-1] = 0.0
    return u


def centered_laplacian(u: np.ndarray, dx: float) -> np.ndarray:
    out = np.empty_like(u, dtype=float)
    out[1:-1] = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
    out[0] = (u[2] - 2.0 * u[1] + u[0]) / (dx * dx)
    out[-1] = (u[-1] - 2.0 * u[-2] + u[-3]) / (dx * dx)
    return out


def centered_gradient(u: np.ndarray, dx: float) -> np.ndarray:
    return np.gradient(u, dx, edge_order=2)


def solve_trace(spec: CaseSpec, *, t_end: float, source: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, FxtEvaluator]:
    times, xs = grid(t_end)
    dx = float(xs[1] - xs[0])
    total_steps = int(round(t_end / DT))
    n_save_steps = SAVE_INTERVAL
    f_eval = compile_expr(spec.f_expr)
    case_index = int(spec.problem_id.split("_")[-1])
    u = initial_condition(case_index, xs)
    saved: list[np.ndarray] = []
    saved_times: list[float] = []
    for step in range(total_steps + 1):
        if step % n_save_steps == 0:
            saved.append(u.copy())
            saved_times.append(step * DT)
        if step == total_steps:
            break
        lap = centered_laplacian(u, dx)
        rhs = ALPHA * lap[1:-1] + BETA * u[1:-1]
        if source:
            rhs = rhs + GAMMA * f_eval(xs[1:-1], np.full(NX - 2, step * DT, dtype=float))
        u[1:-1] = u[1:-1] + DT * rhs
        u[0] = 0.0
        u[-1] = 0.0
    time_arr = np.asarray(saved_times, dtype=float)
    if not np.allclose(time_arr, times):
        raise RuntimeError("internal time save mismatch")
    return np.asarray(saved_times, dtype=float), xs, np.vstack(saved), f_eval


def fields_for_trace(spec: CaseSpec, *, t_end: float, source: bool) -> dict[str, np.ndarray]:
    times, xs, u, f_eval = solve_trace(spec, t_end=t_end, source=source)
    dx = float(xs[1] - xs[0])
    u_x = np.vstack([centered_gradient(row, dx) for row in u])
    u_xx = np.vstack([centered_laplacian(row, dx) for row in u])
    tt, xx = np.meshgrid(times, xs, indexing="ij")
    f_values = f_eval(xx, tt)
    if source:
        u_t = ALPHA * u_xx + BETA * u + GAMMA * f_values
    else:
        u_t = ALPHA * u_xx + BETA * u
    return {"times": times, "xs": xs, "u": u, "u_x": u_x, "u_xx": u_xx, "u_t": u_t, "f": f_values}


def rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(arr, dtype=float)))))


def rel_norm(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).ravel()
    bb = np.asarray(b, dtype=float).ravel()
    return float(np.linalg.norm(aa - bb) / max(np.linalg.norm(aa), np.linalg.norm(bb), 1e-12))


def expression_quality(f_values: np.ndarray) -> dict[str, float | bool]:
    f_rms = rms(f_values)
    std_over_rms = float(np.std(f_values) / f_rms) if f_rms else math.inf
    max_abs_over_rms = float(np.max(np.abs(f_values)) / f_rms) if f_rms else math.inf
    ok = bool(
        np.all(np.isfinite(f_values))
        and f_rms >= THRESHOLDS["expression_rms_min"]
        and std_over_rms >= THRESHOLDS["expression_std_over_rms_min"]
        and max_abs_over_rms <= THRESHOLDS["expression_max_abs_over_rms_max"]
    )
    return {
        "expression_quality_ok": ok,
        "expression_rms": f_rms,
        "expression_std_over_rms": std_over_rms,
        "expression_max_abs_over_rms": max_abs_over_rms,
    }


def f_u_shape_metrics(f_values: np.ndarray, u_values: np.ndarray) -> dict[str, float | int | bool]:
    row_corrs: list[float] = []
    for f_row, u_row in zip(f_values, u_values, strict=True):
        f_mid = np.asarray(f_row[1:-1], dtype=float)
        u_mid = np.asarray(u_row[1:-1], dtype=float)
        f_centered = f_mid - float(np.mean(f_mid))
        u_centered = u_mid - float(np.mean(u_mid))
        denom = float(np.linalg.norm(f_centered) * np.linalg.norm(u_centered))
        if denom <= F_U_NORM_EPS:
            continue
        row_corrs.append(abs(float(np.dot(f_centered, u_centered) / denom)))
    if not row_corrs:
        return {"f_u_shape_ok": False, "f_u_valid_rows": 0, "f_u_max_abs_corr": math.inf, "f_u_min_shape_residual": -math.inf}
    max_corr = max(row_corrs)
    min_residual = math.sqrt(max(0.0, 1.0 - max_corr * max_corr))
    ok = bool(
        max_corr <= THRESHOLDS["f_u_max_abs_corr_max"]
        and min_residual >= THRESHOLDS["f_u_min_shape_residual_min"]
    )
    return {
        "f_u_shape_ok": ok,
        "f_u_valid_rows": int(len(row_corrs)),
        "f_u_max_abs_corr": float(max_corr),
        "f_u_min_shape_residual": float(min_residual),
    }


def normalized_shape(f_values: np.ndarray) -> np.ndarray:
    flat = np.asarray(f_values, dtype=float).ravel()
    centered = flat - float(np.mean(flat))
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-12:
        raise ValueError("cannot normalize near-constant f field")
    return centered / norm


def assess_case(
    spec: CaseSpec,
    *,
    prior_shapes: list[tuple[str, np.ndarray]],
    include_arrays: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    id_fields = fields_for_trace(spec, t_end=T_ID_END, source=True)
    id_zero = fields_for_trace(spec, t_end=T_ID_END, source=False)
    ood_fields = fields_for_trace(spec, t_end=T_OOD_END, source=True)
    ood_zero = fields_for_trace(spec, t_end=T_OOD_END, source=False)

    recovered_id = (id_fields["u_t"] - ALPHA * id_fields["u_xx"] - BETA * id_fields["u"]) / GAMMA
    recovered_ood = (ood_fields["u_t"] - ALPHA * ood_fields["u_xx"] - BETA * ood_fields["u"]) / GAMMA
    direct_residual_id = id_fields["u_t"] - (ALPHA * id_fields["u_xx"] + BETA * id_fields["u"] + GAMMA * id_fields["f"])

    growth_early_rows = max(1, len(id_fields["times"]) // 10)
    growth_ratio = rms(id_fields["u"]) / max(rms(id_fields["u"][:growth_early_rows]), 1e-12)
    late_start = int(0.75 * len(ood_fields["times"]))
    shape = normalized_shape(id_fields["f"])
    similarities = {problem_id: abs(float(np.dot(shape, other))) for problem_id, other in prior_shapes}
    max_similarity = max(similarities.values(), default=0.0)
    diversity_ok = bool(max_similarity < DIVERSITY_MAX_SIMILARITY)

    quality = expression_quality(id_fields["f"])
    f_u = f_u_shape_metrics(id_fields["f"], id_fields["u"])
    effect = {
        "effect_rel_id": rel_norm(id_fields["u"], id_zero["u"]),
        "effect_rel_ood": rel_norm(ood_fields["u"], ood_zero["u"]),
        "effect_rel_late_ood": rel_norm(ood_fields["u"][late_start:], ood_zero["u"][late_start:]),
    }
    recovery = {
        "recovery_rms_id": rms(recovered_id - id_fields["f"]),
        "recovery_rel_id": rel_norm(recovered_id, id_fields["f"]),
        "recovery_rms_ood": rms(recovered_ood - ood_fields["f"]),
    }
    numerics = {
        "finite_fields_ok": bool(
            all(np.all(np.isfinite(id_fields[key])) for key in ("u", "u_x", "u_xx", "u_t", "f"))
            and all(np.all(np.isfinite(ood_fields[key])) for key in ("u", "u_x", "u_xx", "u_t", "f"))
        ),
        "f_rms": rms(id_fields["f"]),
        "u_rms_id": rms(id_fields["u"]),
        "u_max_abs": float(np.max(np.abs(id_fields["u"]))),
        "growth_ratio": float(growth_ratio),
        "direct_residual_max_abs": float(np.max(np.abs(direct_residual_id))),
        "direct_residual_mean_abs": float(np.mean(np.abs(direct_residual_id))),
    }

    gates = {
        "expression_quality_gate": bool(quality["expression_quality_ok"]),
        "effect_gate": bool(
            effect["effect_rel_id"] >= THRESHOLDS["effect_rel_id_min"]
            and effect["effect_rel_ood"] >= THRESHOLDS["effect_rel_ood_min"]
            and effect["effect_rel_late_ood"] >= THRESHOLDS["effect_rel_late_ood_min"]
        ),
        "numerics_gate": bool(
            numerics["finite_fields_ok"]
            and numerics["f_rms"] >= THRESHOLDS["f_rms_min"]
            and numerics["u_rms_id"] >= THRESHOLDS["u_rms_id_min"]
            and numerics["u_max_abs"] <= THRESHOLDS["u_max_abs_max"]
            and numerics["growth_ratio"] <= THRESHOLDS["growth_ratio_max"]
        ),
        "recovery_gate": bool(
            recovery["recovery_rms_id"] <= THRESHOLDS["recovery_rms_id_max"]
            and recovery["recovery_rel_id"] <= THRESHOLDS["recovery_rel_id_max"]
            and recovery["recovery_rms_ood"] <= THRESHOLDS["recovery_rms_ood_max"]
        ),
        "f_u_shape_gate": bool(f_u["f_u_shape_ok"]),
        "diversity_gate": diversity_ok,
    }
    pass_all = bool(all(gates.values()))
    record: dict[str, Any] = {
        "problem_id": spec.problem_id,
        "name": spec.name,
        "level": spec.level,
        "f_expr": spec.f_expr,
        "f_scale": 1.0,
        "grammar_note": spec.grammar_note,
        "grammar_bucket": f"level_{spec.level}",
        "shape_bucket": spec.shape_bucket,
        "effect_bucket": spec.effect_bucket,
        "parameters": {"alpha": ALPHA, "beta": BETA, "gamma": GAMMA},
        "grid": {"Nx": NX, "n_t_id": len(id_fields["times"]), "n_t_ood": len(ood_fields["times"]), "t_id_end": T_ID_END, "t_ood_end": T_OOD_END},
        "quality": quality,
        "effect": effect,
        "numerics": numerics,
        "recovery": recovery,
        "f_u_shape": f_u,
        "diversity": {"max_shape_similarity": float(max_similarity), "similarities": similarities},
        "gates": {**gates, "pass": pass_all},
    }
    arrays = id_fields if include_arrays else None
    return record, arrays


def save_csv_matrix(path: Path, times: np.ndarray, xs: np.ndarray, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        values,
        index=pd.Index([f"{float(t):.10g}" for t in times]),
        columns=pd.Index([f"{float(x):.10g}" for x in xs]),
    )
    frame.to_csv(path)


def metadata_for(spec: CaseSpec) -> dict[str, Any]:
    case_index = int(spec.problem_id.split("_")[-1])
    return {
        "ode_id": 500 + case_index,
        "pde_id": 500 + case_index,
        "problem_id": spec.problem_id,
        "name": spec.problem_id,
        "display_name": spec.name,
        "dimension": 1,
        "category": "Diffusion / Heat Equation",
        "equation": {"python": ["u_t = alpha * u_xx + beta * u + gamma * f(x,t)"]},
        "parameters": {"alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "s_left": 1.0, "s_right": 1.0, "lambda_left": 1.0, "lambda_right": 1.0, "g_left": 0.0, "g_right": 0.0},
        "f": {"python": spec.f_expr},
        "forcing_term": {"python": spec.f_expr},
        "forcing_type": "time-dependent interior source f(x,t)",
        "truth_usage": "evaluation_only_not_prompt_input",
        "grammar_note": spec.grammar_note,
        "time_domain": {
            "t_start": 0.0,
            "t_end": T_ID_END,
            "t_ood_end": T_OOD_END,
            "dt": DT,
            "Nx": NX,
            "n_t_save": int(T_ID_END / (DT * SAVE_INTERVAL)) + 1,
            "save_interval": DT * SAVE_INTERVAL,
            "L": 1.0,
        },
        "benchmark_suite": "05_fxt_benchmark_ladder",
    }


def write_case_artifacts(spec: CaseSpec, arrays: dict[str, np.ndarray]) -> None:
    write_json(JSON_DIR / f"{spec.problem_id}.json", metadata_for(spec))
    for field in ("u", "u_x", "u_xx", "u_t"):
        save_csv_matrix(CSV_DIR / spec.problem_id / f"{field}.csv", arrays["times"], arrays["xs"], arrays[field])


def build_summary(accepted: list[dict[str, Any]], rejected: list[dict[str, Any]], *, verify_only: bool = False) -> dict[str, Any]:
    gate_names = ["expression_quality_gate", "effect_gate", "numerics_gate", "recovery_gate", "f_u_shape_gate", "diversity_gate"]
    gate_verified = {name + "_verified": bool(accepted and all(row["gates"].get(name) is True for row in accepted)) for name in gate_names}
    return {
        "suite": "05_fxt_benchmark_ladder",
        "generated_by": "generate_fxt_ladder.py",
        "verify_only": verify_only,
        "data_root": str(ROOT),
        "target_count": TARGET_COUNT,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "underfilled": len(accepted) != TARGET_COUNT,
        "all_gates_verified": bool(len(accepted) == TARGET_COUNT and all(gate_verified.values())),
        "thresholds": THRESHOLDS,
        "id_ood_split": {
            "id_t_range": [0.0, T_ID_END],
            "ood_t_range": [0.0, T_OOD_END],
            "n_id_rows": int(T_ID_END / (DT * SAVE_INTERVAL)) + 1,
            "n_ood_rows": int(T_OOD_END / (DT * SAVE_INTERVAL)) + 1,
            "growth_early_rows": max(1, (int(T_ID_END / (DT * SAVE_INTERVAL)) + 1) // 10),
            "late_ood_start_fraction": 0.75,
            "f_u_valid_row_norm_threshold": F_U_NORM_EPS,
        },
        **gate_verified,
        "accepted_problem_ids": [row["problem_id"] for row in accepted],
        "levels": {str(level): sum(1 for row in accepted if int(row["level"]) == level) for level in sorted({row["level"] for row in accepted})},
        "max_diversity_similarity": max((row["diversity"]["max_shape_similarity"] for row in accepted), default=0.0),
        "max_f_u_abs_corr": max((row["f_u_shape"]["f_u_max_abs_corr"] for row in accepted), default=0.0),
        "min_f_u_shape_residual": min((row["f_u_shape"]["f_u_min_shape_residual"] for row in accepted), default=math.inf),
        "min_effect_rel_id": min((row["effect"]["effect_rel_id"] for row in accepted), default=math.inf),
        "min_effect_rel_ood": min((row["effect"]["effect_rel_ood"] for row in accepted), default=math.inf),
        "min_effect_rel_late_ood": min((row["effect"]["effect_rel_late_ood"] for row in accepted), default=math.inf),
        "max_recovery_rms_id": max((row["recovery"]["recovery_rms_id"] for row in accepted), default=0.0),
        "max_recovery_rel_id": max((row["recovery"]["recovery_rel_id"] for row in accepted), default=0.0),
        "max_recovery_rms_ood": max((row["recovery"]["recovery_rms_ood"] for row in accepted), default=0.0),
    }


def write_readme(summary: dict[str, Any]) -> None:
    README_PATH.write_text(
        "\n".join(
            [
                "# 05_fxt_benchmark_ladder",
                "",
                "Strict f(x,t) benchmark-ladder data for `experiments/06_large_pde`.",
                "",
                "This folder contains nine accepted time-dependent interior-source cases.  The truth `f_expr` values are stored only in metadata/manifests for evaluation and reporting; LLM prompts must not read or echo them.",
                "",
                "## PDE form",
                "",
                "```text",
                "u_t = alpha*u_xx + beta*u + gamma*f(x,t)",
                f"alpha={ALPHA}, beta={BETA}, gamma={GAMMA}",
                "```",
                "",
                "The CSV files store finite-difference traces on the ID split `t in [0, 1]`.  OOD traces are regenerated by `generate_fxt_ladder.py --verify-only` for validity metrics.",
                "",
                "## Validity gates",
                "",
                "A case is accepted only if all adapted main-style gates pass:",
                "",
                "- expression quality: finite, non-flat, bounded f(x,t)",
                "- effect: forced trace differs from zero-forcing counterfactual on ID/OOD/late-OOD splits",
                "- numerics: sufficient u/f magnitude, bounded amplitude, bounded growth",
                "- recovery: `(u_t - alpha*u_xx - beta*u)/gamma` recovers the truth f(x,t)",
                "- f-u nontriviality: per-time spatial correlation stays below the main-style shape-copy threshold",
                "- diversity: flattened f(x,t) shapes are not near-duplicates of earlier accepted cases",
                "",
                "## Files",
                "",
                "- `generate_fxt_ladder.py` — generator and verify-only validator",
                "- `json/<ID>.json` — evaluation-only metadata with truth formula",
                "- `csv/<ID>/{u,u_x,u_xx,u_t}.csv` — ID split grids",
                "- `accepted.json` — accepted cases and metrics",
                "- `rejected.json` — rejected attempts and reasons",
                "- `summary.json` — suite-level gate evidence",
                "",
                "## Current summary",
                "",
                f"- accepted_count: {summary['accepted_count']} / {summary['target_count']}",
                f"- all_gates_verified: {summary['all_gates_verified']}",
                f"- max_f_u_abs_corr: {summary['max_f_u_abs_corr']:.6f}",
                f"- max_diversity_similarity: {summary['max_diversity_similarity']:.6f}",
                "",
                "Regenerate and verify:",
                "",
                "```bash",
                "uv run python experiments/06_large_pde/data/05_fxt_benchmark_ladder/generate_fxt_ladder.py --force",
                "uv run python experiments/06_large_pde/data/05_fxt_benchmark_ladder/generate_fxt_ladder.py --verify-only",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )


def generate(force: bool) -> dict[str, Any]:
    if force:
        for path in (JSON_DIR, CSV_DIR):
            if path.exists():
                shutil.rmtree(path)
        for path in (ACCEPTED_PATH, REJECTED_PATH, SUMMARY_PATH, README_PATH):
            if path.exists():
                path.unlink()
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    CSV_DIR.mkdir(parents=True, exist_ok=True)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    prior_shapes: list[tuple[str, np.ndarray]] = []
    for spec in CASE_SPECS:
        record, arrays = assess_case(spec, prior_shapes=prior_shapes, include_arrays=True)
        if record["gates"]["pass"] and arrays is not None:
            accepted.append(record)
            prior_shapes.append((spec.problem_id, normalized_shape(arrays["f"])))
            write_case_artifacts(spec, arrays)
        else:
            failed = [name for name, ok in record["gates"].items() if ok is False]
            rejected.append({**record, "rejection_reason": failed or ["unknown"]})
    summary = build_summary(accepted, rejected, verify_only=False)
    write_json(ACCEPTED_PATH, accepted)
    write_json(REJECTED_PATH, rejected)
    write_json(SUMMARY_PATH, summary)
    write_readme(summary)
    if len(accepted) != TARGET_COUNT or not summary["all_gates_verified"]:
        raise SystemExit(f"accepted suite underfilled or invalid: {len(accepted)}/{TARGET_COUNT}")
    return summary


def _load_csv_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frame = pd.read_csv(path, index_col=0)
    return frame.index.to_numpy(dtype=float), frame.columns.to_numpy(dtype=float), frame.to_numpy(dtype=float)


def verify_existing() -> dict[str, Any]:
    if not ACCEPTED_PATH.exists():
        raise FileNotFoundError(ACCEPTED_PATH)
    saved_accepted = json.loads(ACCEPTED_PATH.read_text(encoding="utf-8"))
    saved_rejected = json.loads(REJECTED_PATH.read_text(encoding="utf-8")) if REJECTED_PATH.exists() else None
    saved_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else None
    saved_ids = [row["problem_id"] for row in saved_accepted]
    if saved_ids != [spec.problem_id for spec in CASE_SPECS]:
        raise ValueError(f"accepted IDs do not match CASE_SPECS: {saved_ids}")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    prior_shapes: list[tuple[str, np.ndarray]] = []
    for spec in CASE_SPECS:
        meta_path = JSON_DIR / f"{spec.problem_id}.json"
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("boundary_conditions") or meta.get("left_forcing"):
            raise ValueError(f"{spec.problem_id} leaks boundary target metadata")
        if meta.get("forcing_type") != "time-dependent interior source f(x,t)":
            raise ValueError(f"{spec.problem_id} forcing_type is not f(x,t)")
        if (meta.get("f") or {}).get("python") != spec.f_expr:
            raise ValueError(f"{spec.problem_id} f expression changed unexpectedly")

        recomputed, _ = assess_case(spec, prior_shapes=prior_shapes, include_arrays=False)
        expected_fields = fields_for_trace(spec, t_end=T_ID_END, source=True)
        for field in ("u", "u_x", "u_xx", "u_t"):
            times, xs, values = _load_csv_matrix(CSV_DIR / spec.problem_id / f"{field}.csv")
            if not np.allclose(times, expected_fields["times"]):
                raise ValueError(f"{spec.problem_id}/{field}.csv time grid mismatch")
            if not np.allclose(xs, expected_fields["xs"]):
                raise ValueError(f"{spec.problem_id}/{field}.csv x grid mismatch")
            if not np.allclose(values, expected_fields[field], rtol=1e-10, atol=1e-12):
                raise ValueError(f"{spec.problem_id}/{field}.csv values do not match regenerated trace")
        if recomputed["gates"]["pass"]:
            accepted.append(recomputed)
            prior_shapes.append((spec.problem_id, normalized_shape(expected_fields["f"])))
        else:
            failed = [name for name, ok in recomputed["gates"].items() if ok is False]
            rejected.append({**recomputed, "rejection_reason": failed or ["unknown"]})
    summary = build_summary(accepted, rejected, verify_only=True)
    expected_saved_summary = build_summary(accepted, rejected, verify_only=False)
    if saved_rejected is None:
        raise FileNotFoundError(REJECTED_PATH)
    if saved_summary is None:
        raise FileNotFoundError(SUMMARY_PATH)
    if canonical_json(saved_accepted) != canonical_json(accepted):
        raise ValueError("accepted.json does not match recomputed accepted manifest")
    if canonical_json(saved_rejected) != canonical_json(rejected):
        raise ValueError("rejected.json does not match recomputed rejected manifest")
    if canonical_json(saved_summary) != canonical_json(expected_saved_summary):
        raise ValueError("summary.json does not match recomputed generation summary")
    if len(accepted) != TARGET_COUNT or not summary["all_gates_verified"]:
        raise SystemExit(f"verify-only failed: {len(accepted)}/{TARGET_COUNT}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="delete and regenerate existing artifacts")
    parser.add_argument("--verify-only", action="store_true", help="recompute gates and compare CSV/JSON artifacts without rewriting")
    args = parser.parse_args()
    if args.verify_only:
        summary = verify_existing()
        print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))
        return
    summary = generate(force=args.force)
    print(json.dumps(summary, indent=2, sort_keys=True, default=_json_default))


if __name__ == "__main__":
    main()
