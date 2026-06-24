"""Shared helpers for second-round PDE experiments.

Every experiment in this folder should select a dataset by problem name
(``--problem ID_02`` or ``PDESR_PROBLEM=ID_02``) and then read all PDE constants,
ground truth, and paths from the repository metadata/layout.  This keeps the
scripts dataset-agnostic once ``data/2D/<problem>.csv`` follows the standard
``t/x`` CSV contract.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
KMAX_DEFAULT = 4

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def chdir_project_root() -> None:
    os.chdir(PROJECT_ROOT)


def parse_problem_arg(description: str, default: str | None = None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--problem",
        default=default or os.environ.get("PDESR_PROBLEM", "ID_02"),
        help="Problem/dataset name, matching data/json/<problem>.json and data/2D/<problem>.csv.",
    )
    return parser.parse_args()


def load_problem_meta(problem: str) -> dict[str, Any]:
    path = PROJECT_ROOT / "data" / "json" / f"{problem}.json"
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def equation_kind(meta: dict[str, Any]) -> str:
    category = str(meta.get("category", "")).lower()
    eq = " ".join((meta.get("equation") or {}).get("python", []))
    return "wave" if "wave" in category or "u_tt" in eq else "heat"


def pde_params_from_meta(meta: dict[str, Any]) -> dict[str, float | str]:
    p = meta["parameters"]
    td = meta.get("time_domain") or {}
    return {
        "alpha": float(p["alpha"]),
        "beta": float(p["beta"]),
        "gamma": float(p["gamma"]),
        "s": float(p.get("s_left", 1.0)),
        "lam": float(p.get("lambda_left", 1.0)),
        "s_left": float(p.get("s_left", 1.0)),
        "s_right": float(p.get("s_right", p.get("s_left", 1.0))),
        "lambda_left": float(p.get("lambda_left", 1.0)),
        "lambda_right": float(p.get("lambda_right", p.get("lambda_left", 1.0))),
        "dt": float(td.get("dt", 1e-4)),
        "initial_velocity": float(p.get("u_t(x,0)", 0.0)),
        "equation_kind": equation_kind(meta),
    }


def gt_g_from_meta(meta: dict[str, Any]) -> float:
    p = meta["parameters"]
    return float(0.5 * (float(p.get("g_left", 0.0)) + float(p.get("g_right", 0.0))))


def fourier_basis(xs, kmax: int = KMAX_DEFAULT) -> np.ndarray:
    xs = np.asarray(xs, dtype=float)
    cols = []
    for k in range(1, kmax + 1):
        cols.append(np.sin(k * np.pi * xs))
        cols.append(np.cos(k * np.pi * xs))
    return np.stack(cols, axis=1)


def coeff_names(kmax: int = KMAX_DEFAULT) -> list[str]:
    return [name for k in range(1, kmax + 1) for name in (f"sin{k}", f"cos{k}")]


def eval_forcing_expr(meta: dict[str, Any], xs) -> np.ndarray:
    expr = (meta.get("f") or meta.get("forcing_term") or {}).get("python", "")
    xs = np.asarray(xs, dtype=float)
    namespace = {
        "x": xs,
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "pi": math.pi,
    }
    return np.asarray(eval(expr, {"__builtins__": {}}, namespace), dtype=float)


def gt_fourier_coeffs(meta: dict[str, Any], kmax: int = KMAX_DEFAULT) -> np.ndarray:
    xs = np.linspace(0.0, float((meta.get("time_domain") or {}).get("L", 1.0)), 2001)
    values = eval_forcing_expr(meta, xs)
    coeffs, *_ = np.linalg.lstsq(fourier_basis(xs, kmax), values, rcond=None)
    return coeffs


def time_derivative_field(U: np.ndarray, dt: float, kind: str) -> np.ndarray:
    if kind == "wave":
        return (U[2:, :] - 2.0 * U[1:-1, :] + U[:-2, :]) / (dt * dt)
    return (U[2:, :] - U[:-2, :]) / (2.0 * dt)


def recover_pointwise_forcing(U, ts, xs, params: dict[str, float | str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(xs_interior, f_j)`` from a labelled raw grid and PDE metadata."""
    U = np.asarray(U, dtype=float)
    ts = np.asarray(ts, dtype=float)
    xs = np.asarray(xs, dtype=float)
    dt = float(ts[1] - ts[0])
    dx = float(xs[1] - xs[0])
    interior_j = np.arange(1, U.shape[1] - 1)
    time_term = time_derivative_field(U, dt, str(params["equation_kind"]))
    u_xx = (U[:, interior_j + 1] - 2.0 * U[:, interior_j] + U[:, interior_j - 1]) / (dx * dx)
    u_val = U[:, interior_j]
    f_field = (
        time_term[:, interior_j]
        - float(params["alpha"]) * u_xx[1:-1, :]
        - float(params["beta"]) * u_val[1:-1, :]
    ) / float(params["gamma"])
    return xs[interior_j], f_field.mean(axis=0)


def compute_ood_nmse_heat_only(f_values, g, raw_ood, params):
    import eval_report

    return eval_report.compute_ood_nmse(f_values, g, raw_ood, params)


def experiment_output_path(script_file: str, filename: str) -> Path:
    return Path(script_file).resolve().parent / filename
