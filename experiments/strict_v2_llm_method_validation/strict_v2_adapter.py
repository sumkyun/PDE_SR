"""Local adapter for the versioned strict_v2 heat/wave benchmark corpus.

This module deliberately avoids the legacy repository roots (`data/json`,
`data/2D`, `data/sr`).  It resolves every path through
`data/benchmarks/strict_v2/{heat,wave}` so experiments can run without copying or
symlinking strict_v2 data into legacy layouts.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "benchmarks" / "strict_v2"
DEFAULT_MODEL = "google/gemini-2.5-flash-lite"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

PILOT_HEAT = [
    "HBENCH_STRICT_V2_002",
    "HBENCH_STRICT_V2_025",
    "HBENCH_STRICT_V2_026",
    "HBENCH_STRICT_V2_168",
]
PILOT_WAVE = [
    "WBENCH_STRICT_V2_001",
    "WBENCH_STRICT_V2_027",
    "WBENCH_STRICT_V2_032",
    "WBENCH_STRICT_V2_100",
]
PILOT_PROBLEMS = PILOT_HEAT + PILOT_WAVE
ALLOWED_FAMILIES = ("heat", "wave")


@dataclass(frozen=True)
class ProblemPaths:
    root: Path
    family: str
    problem: str
    meta: Path
    grid_id: Path
    grid_ood: Path
    sr_dir: Path
    train: Path
    test_id: Path
    test_ood: Path
    boundary: Path

    def all_required(self) -> list[Path]:
        return [
            self.meta,
            self.grid_id,
            self.grid_ood,
            self.train,
            self.test_id,
            self.test_ood,
        ]


def _root(root: str | Path | None = None) -> Path:
    return Path(root).resolve() if root is not None else DEFAULT_ROOT.resolve()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def family_for_problem(problem: str, root: str | Path | None = None) -> str:
    """Return `heat` or `wave` for a strict_v2 problem ID."""
    if problem.startswith("HBENCH_STRICT_V2_"):
        return "heat"
    if problem.startswith("WBENCH_STRICT_V2_"):
        return "wave"
    base = _root(root)
    for family in ALLOWED_FAMILIES:
        if (base / family / "json" / f"{problem}.json").exists():
            return family
    raise ValueError(f"Cannot resolve strict_v2 family for problem {problem!r}")


def paths_for_problem(problem: str, root: str | Path | None = None) -> ProblemPaths:
    base = _root(root)
    family = family_for_problem(problem, base)
    fam_root = base / family
    sr_dir = fam_root / "sr" / problem
    paths = ProblemPaths(
        root=base,
        family=family,
        problem=problem,
        meta=fam_root / "json" / f"{problem}.json",
        grid_id=fam_root / "2D" / f"{problem}.csv",
        grid_ood=fam_root / "2D" / f"{problem}_ood.csv",
        sr_dir=sr_dir,
        train=sr_dir / f"{problem}_train.csv",
        test_id=sr_dir / f"{problem}_test_id.csv",
        test_ood=sr_dir / f"{problem}_test_ood.csv",
        boundary=sr_dir / f"{problem}_boundary.json",
    )
    for path in paths.all_required():
        if not path.exists():
            raise FileNotFoundError(f"Missing strict_v2 file for {problem}: {path}")
        if not _is_relative_to(path, base):
            raise ValueError(f"Resolved path escapes strict_v2 root: {path}")
    return paths


def list_strict_v2_problems(
    root: str | Path | None = None,
    families: Iterable[str] = ALLOWED_FAMILIES,
    pilot_problem_ids: Iterable[str] | None = None,
) -> list[str]:
    """List strict_v2 problem IDs, preserving a supplied pilot order when given."""
    base = _root(root)
    if pilot_problem_ids is not None:
        problems = list(pilot_problem_ids)
        for problem in problems:
            paths_for_problem(problem, base)
        return problems
    out: list[str] = []
    for family in families:
        if family not in ALLOWED_FAMILIES:
            raise ValueError(f"Unsupported strict_v2 family: {family}")
        manifest = base / family / "manifest.csv"
        if manifest.exists():
            df = pd.read_csv(manifest)
            out.extend(str(x) for x in df["name"].tolist())
        else:
            out.extend(sorted(p.stem for p in (base / family / "json").glob("*.json")))
    return out


def load_problem_meta(problem: str, root: str | Path | None = None) -> dict[str, Any]:
    path = paths_for_problem(problem, root).meta
    return json.loads(path.read_text(encoding="utf-8"))


def _read_grid(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path, index_col=0)
    ts = df.index.to_numpy(dtype=float)
    xs = df.columns.to_numpy(dtype=float)
    u = df.to_numpy(dtype=float)
    return ts, xs, u


def load_raw_grids(problem: str, root: str | Path | None = None) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    paths = paths_for_problem(problem, root)
    return {"in_dist": _read_grid(paths.grid_id), "ood": _read_grid(paths.grid_ood)}


def load_dataframes(problem: str, dim: int = 2, root: str | Path | None = None):
    """Load solver-trace SR train/test dataframes for strict_v2.

    `dim` is accepted for legacy API compatibility but does not affect path
    resolution.  Target columns such as x0_t/x1_t are read from CSV as-is.
    """
    paths = paths_for_problem(problem, root)
    return (
        pd.read_csv(paths.train),
        pd.read_csv(paths.test_id),
        pd.read_csv(paths.test_ood),
    )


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


def eval_forcing_expr(meta: dict[str, Any], xs) -> np.ndarray:
    expr = (meta.get("f") or meta.get("forcing_term") or {}).get("python", "")
    xs = np.asarray(xs, dtype=float)
    namespace = {
        "x": xs,
        "x0": xs,
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "abs": np.abs,
        "log": np.log,
        "pi": math.pi,
    }
    return np.asarray(eval(expr, {"__builtins__": {}}, namespace), dtype=float)


def create_describe(problem: str, root: str | Path | None = None) -> str:
    meta = load_problem_meta(problem, root)
    params = pde_params_from_meta(meta)
    lhs = "u_tt" if params["equation_kind"] == "wave" else "u_t"
    name = "wave equation" if lhs == "u_tt" else "heat equation"
    return "\n".join(
        [
            f"Known strict_v2 1D {name} problem {problem} (spatial x0 in [0, 1]):",
            f"    {lhs} = {params['alpha']}*u_xx + {params['beta']}*u + {params['gamma']}*f(x0)",
            f"Known Robin boundary at both ends: s*u_x + lambda*u = g",
            f"    left: s={params['s_left']}, lambda={params['lambda_left']}",
            f"    right: s={params['s_right']}, lambda={params['lambda_right']}",
            "",
            "Find the forcing f(x0). Propose terms for f only; g is fit automatically.",
            "Terms must be coefficient-free basis expressions. Do not include params[], C, or fitted numeric multipliers.",
        ]
    ).strip()


def validate_solver_trace_contract(problem: str, root: str | Path | None = None) -> dict[str, Any]:
    paths = paths_for_problem(problem, root)
    meta = load_problem_meta(problem, root)
    gen = meta.get("generation") or {}
    errors: list[str] = []
    if gen.get("strict_version") != "strict_v2":
        errors.append(f"strict_version={gen.get('strict_version')!r}")
    if gen.get("derivative_source") != "solver_trace":
        errors.append(f"derivative_source={gen.get('derivative_source')!r}")
    for path in paths.all_required():
        if not path.exists():
            errors.append(f"missing {path}")
    if errors:
        raise ValueError(f"{problem} violates strict_v2 solver-trace contract: {errors}")
    return {
        "problem": problem,
        "family": paths.family,
        "strict_version": gen.get("strict_version"),
        "derivative_source": gen.get("derivative_source"),
        "sr_csv_source": gen.get("sr_csv_source"),
        "candidate_id": gen.get("candidate_id"),
        "candidate_family": gen.get("candidate_family"),
        "f_scale": gen.get("f_scale"),
        "effect_metrics": gen.get("effect_metrics") or {},
    }


def legacy_roots(project_root: Path | None = None) -> list[Path]:
    base = project_root or PROJECT_ROOT
    return [base / "data" / "json", base / "data" / "2D", base / "data" / "sr"]


def assert_no_legacy_path(path: str | Path, project_root: Path | None = None) -> None:
    p = Path(path).resolve()
    for legacy in legacy_roots(project_root):
        if _is_relative_to(p, legacy):
            raise AssertionError(f"strict_v2 path unexpectedly resolves under legacy root: {p}")
