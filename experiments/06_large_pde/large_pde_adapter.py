"""Adapter and deterministic baseline utilities for experiment 06_large_pde.

The active dataset stores full PDE grids. This module converts those grids into
an SR-compatible dataframe contract without exposing the ground-truth forcing
formula to candidate generation. Ground truth evaluation helpers are kept
separate and should be used only by tests/reports.
"""

from __future__ import annotations

import json
import math
import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ROOT / "data" / "01_high_resolution_id01"
DEFAULT_PROBLEM = "ID_01"
SR_COLUMNS = ["t", "x0", "x1", "x0_t", "x1_t"]
FORBIDDEN_PROMPT_TOKENS = (
    "forcing_coefficients",
    "f.python",
    "forcing_term.python",
    # rounded coefficient strings from the active metadata; evaluation-only
    "0.047286",
    "1.801855",
    "-1.423362",
    "1.794598",
    "-0.752674",
    "-0.306694",
    "1.310810",
    "-0.363203",
)


@dataclass(frozen=True)
class GridData:
    times: np.ndarray
    xs: np.ndarray
    values: dict[str, np.ndarray]


@dataclass(frozen=True)
class RecoveryResult:
    xs: np.ndarray
    times: np.ndarray
    f_by_time: np.ndarray
    f_hat: np.ndarray
    truth: np.ndarray
    residual: np.ndarray
    time_variance_max: float


@dataclass(frozen=True)
class SplitFrames:
    train: pd.DataFrame
    test_id: pd.DataFrame
    dense: pd.DataFrame
    edge: pd.DataFrame


def data_root(path: str | Path | None = None) -> Path:
    return Path(path).resolve() if path is not None else DEFAULT_DATA_ROOT


def metadata_path(problem: str = DEFAULT_PROBLEM, root: str | Path | None = None) -> Path:
    return data_root(root) / "json" / f"{problem}.json"


def grid_path(field: str, problem: str = DEFAULT_PROBLEM, root: str | Path | None = None) -> Path:
    base = data_root(root)
    legacy = base / "2D" / problem / f"{field}.csv"
    if legacy.exists():
        return legacy
    current = base / "csv" / problem / f"{field}.csv"
    if current.exists():
        return current
    return legacy


def load_metadata(problem: str = DEFAULT_PROBLEM, root: str | Path | None = None) -> dict[str, Any]:
    with metadata_path(problem, root).open("r", encoding="utf-8") as fp:
        return json.load(fp)


def _read_grid_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path, index_col=0)
    times = df.index.to_numpy(dtype=float)
    xs = df.columns.to_numpy(dtype=float)
    values = df.to_numpy(dtype=float)
    return times, xs, values


def load_grids(problem: str = DEFAULT_PROBLEM, root: str | Path | None = None) -> GridData:
    fields = ["u", "u_t", "u_x", "u_xx"]
    values: dict[str, np.ndarray] = {}
    base_times: np.ndarray | None = None
    base_xs: np.ndarray | None = None
    for field in fields:
        times, xs, arr = _read_grid_csv(grid_path(field, problem, root))
        if base_times is None or base_xs is None:
            base_times = times
            base_xs = xs
        else:
            current_times = np.asarray(base_times, dtype=float)
            current_xs = np.asarray(base_xs, dtype=float)
            if not np.array_equal(current_times, times):
                raise ValueError(f"time grid mismatch for {field}")
            if not np.array_equal(current_xs, xs):
                raise ValueError(f"x grid mismatch for {field}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"non-finite values in {field}")
        values[field] = arr
    if base_times is None or base_xs is None:
        raise ValueError("no grids loaded")
    return GridData(times=np.asarray(base_times, dtype=float), xs=np.asarray(base_xs, dtype=float), values=values)


def pde_parameters(meta: dict[str, Any]) -> dict[str, float]:
    params = meta["parameters"]
    return {
        "alpha": float(params["alpha"]),
        "beta": float(params["beta"]),
        "gamma": float(params["gamma"]),
        "s_left": float(params.get("s_left", 1.0)),
        "s_right": float(params.get("s_right", 1.0)),
        "lambda_left": float(params.get("lambda_left", 1.0)),
        "lambda_right": float(params.get("lambda_right", 1.0)),
        "g_left": float(params.get("g_left", 0.0)),
        "g_right": float(params.get("g_right", 0.0)),
    }


def _validate_forcing_ast(node: ast.AST) -> None:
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
    allowed_names = {"x", "pi", "sin", "cos", "exp", "pow"}
    for child in ast.walk(node):
        if not isinstance(child, allowed_nodes):
            raise ValueError(f"unsupported forcing expression node: {type(child).__name__}")
        if isinstance(child, ast.Name) and child.id not in allowed_names:
            raise ValueError(f"unsupported forcing expression name: {child.id}")
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in {"sin", "cos", "exp", "pow"}:
                raise ValueError("unsupported forcing expression call")


def _eval_restricted_forcing_expression(expr: str, x: np.ndarray) -> np.ndarray:
    tree = ast.parse(expr, mode="eval")
    _validate_forcing_ast(tree)
    safe_locals = {
        "x": x,
        "pi": math.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "pow": np.power,
    }
    value = eval(compile(tree, "<forcing-expression>", "eval"), {"__builtins__": {}}, safe_locals)  # noqa: S307
    out = np.asarray(value, dtype=float)
    if out.shape == ():
        out = np.full_like(x, float(out), dtype=float)
    if out.shape != x.shape:
        raise ValueError(f"forcing expression returned shape {out.shape}, expected {x.shape}")
    return out


def eval_truth_forcing(meta: dict[str, Any], xs: Iterable[float]) -> np.ndarray:
    """Evaluate structured metadata truth. Use only for tests/reports.

    Prefer exact structured Fourier coefficients when present. Newer compact
    datasets provide only a metadata expression; evaluate those through a
    restricted arithmetic/function AST rather than arbitrary Python.
    """
    x = np.asarray(list(xs), dtype=float)
    coeffs = meta.get("forcing_coefficients") or {}
    if coeffs:
        out = np.zeros_like(x, dtype=float)
        for key in sorted(coeffs, key=lambda item: int(str(item).lstrip("k"))):
            k = int(str(key).lstrip("k"))
            pair = coeffs[key]
            out += float(pair["a"]) * np.sin(k * math.pi * x)
            out += float(pair["b"]) * np.cos(k * math.pi * x)
        return out

    expr = (meta.get("f") or meta.get("forcing_term") or {}).get("python")
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("metadata is missing forcing_coefficients and f.python")
    return _eval_restricted_forcing_expression(expr, x)

def recover_forcing(
    problem: str = DEFAULT_PROBLEM,
    root: str | Path | None = None,
    *,
    time_selector: str = "all",
) -> RecoveryResult:
    meta = load_metadata(problem, root)
    grids = load_grids(problem, root)
    params = pde_parameters(meta)
    gamma = params["gamma"]
    if gamma == 0:
        raise ValueError("gamma must be non-zero to recover f")

    u = grids.values["u"]
    u_t = grids.values["u_t"]
    u_xx = grids.values["u_xx"]
    f_by_time = (u_t - params["alpha"] * u_xx - params["beta"] * u) / gamma
    truth = eval_truth_forcing(meta, grids.xs)
    residual = u_t - (params["alpha"] * u_xx + params["beta"] * u + gamma * truth[None, :])

    indices = select_time_indices(len(grids.times), time_selector)
    f_hat = np.mean(f_by_time[indices], axis=0)
    time_variance_max = float(np.max(np.var(f_by_time[indices], axis=0)))
    return RecoveryResult(
        xs=grids.xs,
        times=grids.times,
        f_by_time=f_by_time,
        f_hat=f_hat,
        truth=truth,
        residual=residual,
        time_variance_max=time_variance_max,
    )


def select_time_indices(n_times: int, selector: str) -> np.ndarray:
    if selector == "all":
        return np.arange(n_times)
    if selector == "early":
        return np.arange(max(1, n_times // 5))
    if selector == "middle":
        start = n_times // 2 - max(1, n_times // 10)
        end = n_times // 2 + max(1, n_times // 10)
        return np.arange(max(0, start), min(n_times, end))
    if selector == "late":
        return np.arange(max(0, n_times - max(1, n_times // 5)), n_times)
    raise ValueError(f"unknown time selector: {selector}")


def interior_mask(xs: np.ndarray, *, exclude_boundaries: bool = True) -> np.ndarray:
    mask = np.ones_like(xs, dtype=bool)
    if exclude_boundaries and len(xs) >= 3:
        mask[0] = False
        mask[-1] = False
    return mask


def _even_indices(length: int, n: int) -> np.ndarray:
    if n <= 0:
        raise ValueError("n must be positive")
    if length <= n:
        return np.arange(length)
    return np.unique(np.linspace(0, length - 1, n, dtype=int))


def make_sr_dataframe(xs: np.ndarray, f_values: np.ndarray, *, times: np.ndarray | None = None) -> pd.DataFrame:
    xs = np.asarray(xs, dtype=float)
    f_values = np.asarray(f_values, dtype=float)
    if times is None:
        times = np.linspace(0.0, 1.0, len(xs), dtype=float)
    else:
        times = np.asarray(times, dtype=float)
    if not (len(xs) == len(f_values) == len(times)):
        raise ValueError("xs, f_values, and times must have equal length")
    df = pd.DataFrame(
        {
            "t": times,
            "x0": xs,
            "x1": times,  # compatibility/sample-time coordinate
            "x0_t": f_values,  # recovered forcing target f(x)
            "x1_t": np.zeros_like(xs),  # zero Robin boundary/helper scalar target for this problem
        }
    )
    df = df.loc[:, SR_COLUMNS]
    matrix = np.asarray(df.to_numpy(dtype=float), dtype=float)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("SR dataframe contains non-finite values")
    return df


def build_splits(
    problem: str = DEFAULT_PROBLEM,
    root: str | Path | None = None,
    *,
    train_points: int = 99,
    exclude_boundaries: bool = True,
    time_selector: str = "all",
) -> SplitFrames:
    rec = recover_forcing(problem, root, time_selector=time_selector)
    mask = interior_mask(rec.xs, exclude_boundaries=exclude_boundaries)
    xs = rec.xs[mask]
    f_hat = rec.f_hat[mask]
    base_times = np.linspace(float(rec.times[0]), float(rec.times[-1]), len(xs), dtype=float)

    train_idx = _even_indices(len(xs), train_points)
    remaining = np.setdiff1d(np.arange(len(xs)), train_idx)
    test_idx = remaining if len(remaining) else train_idx
    edge_n = min(50, max(1, len(xs) // 10))
    edge_idx = np.r_[np.arange(edge_n), np.arange(len(xs) - edge_n, len(xs))]

    return SplitFrames(
        train=make_sr_dataframe(xs[train_idx], f_hat[train_idx], times=base_times[train_idx]),
        test_id=make_sr_dataframe(xs[test_idx], f_hat[test_idx], times=base_times[test_idx]),
        dense=make_sr_dataframe(xs, f_hat, times=base_times),
        edge=make_sr_dataframe(xs[edge_idx], f_hat[edge_idx], times=base_times[edge_idx]),
    )


def load_dataframes(problem: str = DEFAULT_PROBLEM, dim: int = 2, root: str | Path | None = None):
    """Return canonical strict SR frames: train, test_id, test_ood.

    For this single active dataset, ``test_ood`` is a dense interior validation
    frame rather than a true temporal/domain OOD split; reports label it as
    dense validation to avoid overclaiming.
    """
    del dim
    splits = build_splits(problem, root)
    test_ood = splits.dense
    return splits.train, splits.test_id, test_ood


def create_describe(problem: str = DEFAULT_PROBLEM, root: str | Path | None = None) -> str:
    meta = load_metadata(problem, root)
    params = pde_parameters(meta)
    td = meta.get("time_domain") or {}
    text = "\n".join(
        [
            f"Known 1D heat equation problem {problem} with spatial x0 in [0, {float(td.get('L', 1.0))}]:",
            f"    u_t = {params['alpha']}*u_xx + {params['beta']}*u + {params['gamma']}*f(x0)",
            "Definitions:",
            "    u(t,x0) is the measured PDE solution.",
            "    u_t and u_xx are measured derivatives of u.",
            "    f(x0) is the unknown time-independent forcing/source term to recover.",
            "    g is the boundary-condition target, not the forcing term.",
            "Robin boundary conditions:",
            f"    at x0=0: {params['s_left']}*u_x(t,0) + {params['lambda_left']}*u(t,0) = {params['g_left']}",
            f"    at x0={float(td.get('L', 1.0))}: {params['s_right']}*u_x(t,L) + {params['lambda_right']}*u(t,L) = {params['g_right']}",
            f"Time/grid summary: t in [{float(td.get('t_start', 0.0))}, {float(td.get('t_end', 1.0))}], Nx={int(td.get('Nx', 0) or 0)}, dt={float(td.get('dt', 0.0))}.",
            "Find the forcing f(x0) from the measured PDE rows.",
        ]
    ).strip()
    assert_no_prompt_leakage(text)
    return text


def assert_no_prompt_leakage(text: str) -> None:
    lowered = text.lower()
    leaked = [token for token in FORBIDDEN_PROMPT_TOKENS if token.lower() in lowered]
    if leaked:
        raise ValueError(f"prompt text leaks evaluation-only forcing truth: {leaked}")


def fourier_design(xs: np.ndarray, max_k: int) -> tuple[np.ndarray, list[str]]:
    cols = []
    names = []
    for k in range(1, max_k + 1):
        cols.append(np.sin(k * math.pi * xs))
        names.append(f"sin({k}*pi*x)")
        cols.append(np.cos(k * math.pi * xs))
        names.append(f"cos({k}*pi*x)")
    return np.column_stack(cols), names


def fit_fourier_baseline(
    problem: str = DEFAULT_PROBLEM,
    root: str | Path | None = None,
    *,
    max_k: int = 8,
    train_points: int = 99,
) -> dict[str, Any]:
    rec = recover_forcing(problem, root)
    mask = interior_mask(rec.xs, exclude_boundaries=True)
    xs = rec.xs[mask]
    y_data = rec.f_hat[mask]
    y_truth = rec.truth[mask]
    train_idx = _even_indices(len(xs), train_points)

    x_train = xs[train_idx]
    y_train = y_data[train_idx]
    design_train, names = fourier_design(x_train, max_k)
    coef, *_ = np.linalg.lstsq(design_train, y_train, rcond=None)

    design_dense, _ = fourier_design(xs, max_k)
    pred = design_dense @ coef
    err = pred - y_truth
    mse = float(np.mean(err**2))
    denom = float(np.mean((y_truth - np.mean(y_truth)) ** 2))
    nmse = mse / denom if denom else mse
    active_terms = [name for name, c in zip(names, coef) if abs(float(c)) > 1e-8]
    active_harmonics = sorted({int(name.split("(")[1].split("*")[0]) for name in active_terms})

    return {
        "problem": problem,
        "max_k": int(max_k),
        "train_points": int(len(train_idx)),
        "dense_points": int(len(xs)),
        "nmse": float(nmse),
        "mae": float(np.mean(np.abs(err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "coefficients": {name: float(c) for name, c in zip(names, coef)},
        "active_terms": active_terms,
        "active_harmonics": active_harmonics,
    }


def adapter_diagnostics(
    problem: str = DEFAULT_PROBLEM,
    root: str | Path | None = None,
    *,
    train_points: int = 99,
) -> dict[str, Any]:
    meta = load_metadata(problem, root)
    grids = load_grids(problem, root)
    rec = recover_forcing(problem, root)
    splits = build_splits(problem, root, train_points=train_points)
    desc = create_describe(problem, root)
    return {
        "problem": problem,
        "data_root": str(data_root(root)),
        "grid_shape": list(grids.values["u"].shape),
        "x_min": float(grids.xs.min()),
        "x_max": float(grids.xs.max()),
        "t_min": float(grids.times.min()),
        "t_max": float(grids.times.max()),
        "parameters": pde_parameters(meta),
        "residual_max_abs": float(np.max(np.abs(rec.residual))),
        "residual_mean_abs": float(np.mean(np.abs(rec.residual))),
        "time_variance_max": rec.time_variance_max,
        "splits": {
            "train": int(len(splits.train)),
            "test_id": int(len(splits.test_id)),
            "dense": int(len(splits.dense)),
            "edge": int(len(splits.edge)),
            "columns": SR_COLUMNS,
        },
        "describe": desc,
        "leakage_check": "pass",
    }
