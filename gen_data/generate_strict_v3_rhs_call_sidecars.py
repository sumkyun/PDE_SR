#!/usr/bin/env python3
"""Generate RHS-call derivative sidecars for strict_v3 Heat/Wave benchmarks.

This script follows the derivative-capture contract of
``gen_data/make_burgers_py_pde_simple.py``: derivative arrays are saved at the
state where the solver evaluates its RHS/acceleration during a numerical
substep.  They are not post-hoc time finite differences of saved snapshots.

Existing benchmark roots are read-only inputs.  Outputs are compressed NPZ
sidecars under ``results/derivative_traces/...`` by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_strict_benchmarks import (  # noqa: E402
    _robin_measurements,
    _wave_solver_terms,
)
from gen_data.generate_wave_benchmark import (  # noqa: E402
    apply_robin,
    random_ic_robin,
)
from gen_data.strict_counterfactual import (  # noqa: E402
    restricted_eval_forcing,
    scale_forcing_values,
)
from gen_data.strict_heat_adapter import (  # noqa: E402
    _check_explicit_stability,
    _heat_solver_terms,
    _robin_trace,
    _substep_dt,
    apply_robin_heat,
)

SOURCE_CONTRACT = "rhs_call_trace_only"
DEFAULT_INPUT_ROOT = Path("data/benchmarks/strict_v3_diverse_300x2")
DEFAULT_OUTPUT_ROOT = Path("results/derivative_traces/strict_v3_diverse_300x2")


@dataclass(frozen=True)
class StrictCase:
    equation: str
    problem: str
    json_path: Path
    csv_path: Path
    meta: dict[str, Any]
    x: np.ndarray
    f_values: np.ndarray
    alpha: float
    beta: float
    gamma: float
    s_left: float
    s_right: float
    lambda_left: float
    lambda_right: float
    g_left: float
    g_right: float
    ic_seed: int
    ic_amp: float
    ic_modes: int
    initial_velocity: float
    snapshot_dt: float
    dt_solve: float
    t_end: float
    length: float
    original_f_expr: str
    f_scale: float


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        v = float(value)
        return v if np.isfinite(v) else None
    return str(value)


def _read_grid_from_2d_csv(path: Path) -> np.ndarray:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    if len(header) < 4 or header[0] not in {"t/x", "t"}:
        raise ValueError(f"{path}: expected grid CSV header beginning with t/x")
    return np.asarray([float(item) for item in header[1:]], dtype=float)


def _case_csv_path(input_root: Path, equation: str, problem: str) -> Path:
    # The OOD file contains the same spatial grid and reflects the full strict
    # horizon.  Fall back to the ID file only if the OOD file is absent.
    root = input_root / equation / "2D"
    ood = root / f"{problem}_ood.csv"
    if ood.exists():
        return ood
    csv_path = root / f"{problem}.csv"
    if csv_path.exists():
        return csv_path
    raise FileNotFoundError(f"missing 2D grid CSV for {equation}/{problem}")


def _load_case(json_path: Path, input_root: Path, equation: str) -> StrictCase:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    problem = str(meta.get("name") or json_path.stem)
    params = meta.get("parameters") or {}
    generation = meta.get("generation") or {}
    time_domain = meta.get("time_domain") or {}
    csv_path = _case_csv_path(input_root, equation, problem)
    x = _read_grid_from_2d_csv(csv_path)

    original_f_expr = str(generation.get("original_f_expr") or meta.get("f", {}).get("python") or "0.0")
    f_scale = float(generation.get("f_scale", 1.0))
    base_f = restricted_eval_forcing(original_f_expr, x)
    f_values = scale_forcing_values(base_f, f_scale)
    if not np.all(np.isfinite(f_values)):
        raise ValueError(f"{problem}: non-finite forcing values")

    return StrictCase(
        equation=equation,
        problem=problem,
        json_path=json_path,
        csv_path=csv_path,
        meta=meta,
        x=x,
        f_values=f_values,
        alpha=float(params["alpha"]),
        beta=float(params["beta"]),
        gamma=float(params["gamma"]),
        s_left=float(params.get("s_left", 1.0)),
        s_right=float(params.get("s_right", 1.0)),
        lambda_left=float(params.get("lambda_left", 1.0)),
        lambda_right=float(params.get("lambda_right", 1.0)),
        g_left=float(params.get("g_left", params.get("g", 0.0))),
        g_right=float(params.get("g_right", params.get("g", 0.0))),
        ic_seed=int(generation["ic_seed"]),
        ic_amp=float(generation["ic_amp"]),
        ic_modes=int(generation["ic_modes"]),
        initial_velocity=float(params.get("u_t(x,0)", 0.0)),
        snapshot_dt=float(time_domain["snapshot_dt"]),
        dt_solve=float(time_domain["dt"]),
        t_end=float(time_domain.get("t_ood_end", time_domain.get("t_end"))),
        length=float(time_domain.get("L", float(x[-1] - x[0]))),
        original_f_expr=original_f_expr,
        f_scale=f_scale,
    )


def iter_cases(input_root: Path, equations: Iterable[str], problems: set[str] | None = None) -> Iterable[StrictCase]:
    for equation in equations:
        json_dir = input_root / equation / "json"
        if not json_dir.exists():
            raise FileNotFoundError(f"missing JSON input directory: {json_dir}")
        for json_path in sorted(json_dir.glob("*.json")):
            problem = json_path.stem
            if problems is not None and problem not in problems:
                continue
            yield _load_case(json_path, input_root, equation)


def _n_steps(snapshot_dt: float, dt_solve: float, t_end: float) -> tuple[int, float, int]:
    nsub, dt = _substep_dt(snapshot_dt, dt_solve)
    n_snapshots = int(round(t_end / snapshot_dt)) + 1
    return (n_snapshots - 1) * nsub, dt, nsub


def _initial_condition(case: StrictCase) -> np.ndarray:
    return random_ic_robin(
        case.x,
        lambda_left=case.lambda_left,
        lambda_right=case.lambda_right,
        g_left=case.g_left,
        g_right=case.g_right,
        n_modes=case.ic_modes,
        amp=case.ic_amp,
        seed=case.ic_seed,
        s_left=case.s_left,
        s_right=case.s_right,
    )


def _heat_rhs_call_trace(case: StrictCase) -> dict[str, np.ndarray]:
    x = case.x
    dx = float(x[1] - x[0])
    n_steps, dt, _ = _n_steps(case.snapshot_dt, case.dt_solve, case.t_end)
    _check_explicit_stability(case.alpha, dt, dx)
    source = case.gamma * case.f_values
    dx2 = dx * dx

    u = _initial_condition(case).astype(float, copy=True)
    apply_robin_heat(
        u,
        dx,
        s_left=case.s_left,
        s_right=case.s_right,
        lambda_left=case.lambda_left,
        lambda_right=case.lambda_right,
        g_left=case.g_left,
        g_right=case.g_right,
    )

    t_rhs = np.empty(n_steps, dtype=float)
    u_rhs = np.empty((n_steps, x.size), dtype=float)
    uxx_rhs = np.empty_like(u_rhs)
    ut_rhs = np.empty_like(u_rhs)
    g_left_rhs = np.empty(n_steps, dtype=float)
    g_right_rhs = np.empty(n_steps, dtype=float)

    for step in range(n_steps):
        t_rhs[step] = step * dt
        ut, uxx_full = _heat_solver_terms(
            u,
            dx=dx,
            source=source,
            alpha=case.alpha,
            beta=case.beta,
        )
        u_rhs[step] = u
        uxx_rhs[step] = uxx_full
        ut_rhs[step] = ut
        g_left_rhs[step], g_right_rhs[step] = _robin_trace(
            u,
            dx=dx,
            s_left=case.s_left,
            s_right=case.s_right,
            lambda_left=case.lambda_left,
            lambda_right=case.lambda_right,
        )

        u_new = u.copy()
        uxx_interior = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / dx2
        u_new[1:-1] = u[1:-1] + dt * (
            case.alpha * uxx_interior + case.beta * u[1:-1] + source[1:-1]
        )
        apply_robin_heat(
            u_new,
            dx,
            s_left=case.s_left,
            s_right=case.s_right,
            lambda_left=case.lambda_left,
            lambda_right=case.lambda_right,
            g_left=case.g_left,
            g_right=case.g_right,
        )
        u = u_new

    return {
        "t_rhs": t_rhs,
        "u_rhs": u_rhs,
        "uxx_rhs": uxx_rhs,
        "ut_rhs": ut_rhs,
        "g_left_rhs": g_left_rhs,
        "g_right_rhs": g_right_rhs,
        "initial_u": u_rhs[0].copy() if n_steps else u.copy(),
        "dt_rhs": np.array(dt, dtype=float),
        "n_rhs": np.array(n_steps, dtype=np.int64),
    }


def _wave_rhs_call_trace(case: StrictCase) -> dict[str, np.ndarray]:
    x = case.x
    dx = float(x[1] - x[0])
    n_steps, dt, _ = _n_steps(case.snapshot_dt, case.dt_solve, case.t_end)
    source = case.gamma * case.f_values

    u_curr = _initial_condition(case).astype(float, copy=True)
    apply_robin(
        u_curr,
        dx,
        s_left=case.s_left,
        s_right=case.s_right,
        lambda_left=case.lambda_left,
        lambda_right=case.lambda_right,
        g_left=case.g_left,
        g_right=case.g_right,
    )

    t_rhs = np.empty(n_steps, dtype=float)
    u_rhs = np.empty((n_steps, x.size), dtype=float)
    uxx_rhs = np.empty_like(u_rhs)
    utt_rhs = np.empty_like(u_rhs)
    g_left_rhs = np.empty(n_steps, dtype=float)
    g_right_rhs = np.empty(n_steps, dtype=float)

    def record(step: int, u_state: np.ndarray) -> np.ndarray:
        utt, uxx = _wave_solver_terms(
            u_state,
            dx=dx,
            source=source,
            alpha=case.alpha,
            beta=case.beta,
        )
        t_rhs[step] = step * dt
        u_rhs[step] = u_state
        uxx_rhs[step] = uxx
        utt_rhs[step] = utt
        g_left_rhs[step], g_right_rhs[step] = _robin_measurements(
            u_state,
            dx=dx,
            s_left=case.s_left,
            s_right=case.s_right,
            lambda_left=case.lambda_left,
            lambda_right=case.lambda_right,
        )
        return utt

    if n_steps == 0:
        return {
            "t_rhs": t_rhs,
            "u_rhs": u_rhs,
            "uxx_rhs": uxx_rhs,
            "utt_rhs": utt_rhs,
            "g_left_rhs": g_left_rhs,
            "g_right_rhs": g_right_rhs,
            "initial_u": u_curr.copy(),
            "dt_rhs": np.array(dt, dtype=float),
            "n_rhs": np.array(n_steps, dtype=np.int64),
        }

    utt0 = record(0, u_curr)
    u_next = u_curr.copy()
    u_next[1:-1] = (
        u_curr[1:-1]
        + dt * case.initial_velocity
        + 0.5 * dt * dt * utt0[1:-1]
    )
    apply_robin(
        u_next,
        dx,
        s_left=case.s_left,
        s_right=case.s_right,
        lambda_left=case.lambda_left,
        lambda_right=case.lambda_right,
        g_left=case.g_left,
        g_right=case.g_right,
    )
    u_prev, u_curr = u_curr, u_next

    for step in range(1, n_steps):
        utt = record(step, u_curr)
        u_next = u_curr.copy()
        u_next[1:-1] = 2.0 * u_curr[1:-1] - u_prev[1:-1] + dt * dt * utt[1:-1]
        apply_robin(
            u_next,
            dx,
            s_left=case.s_left,
            s_right=case.s_right,
            lambda_left=case.lambda_left,
            lambda_right=case.lambda_right,
            g_left=case.g_left,
            g_right=case.g_right,
        )
        u_prev, u_curr = u_curr, u_next

    return {
        "t_rhs": t_rhs,
        "u_rhs": u_rhs,
        "uxx_rhs": uxx_rhs,
        "utt_rhs": utt_rhs,
        "g_left_rhs": g_left_rhs,
        "g_right_rhs": g_right_rhs,
        "initial_u": u_rhs[0].copy(),
        "dt_rhs": np.array(dt, dtype=float),
        "n_rhs": np.array(n_steps, dtype=np.int64),
    }


def identity_error(case: StrictCase, arrays: dict[str, np.ndarray]) -> float:
    source = case.gamma * case.f_values[None, :]
    lhs_key = "ut_rhs" if case.equation == "heat" else "utt_rhs"
    lhs = arrays[lhs_key]
    rhs = case.alpha * arrays["uxx_rhs"] + case.beta * arrays["u_rhs"] + source
    if lhs.size == 0:
        return 0.0
    return float(np.max(np.abs(lhs - rhs)))


def estimate_case_bytes(case: StrictCase) -> int:
    n_steps, _, _ = _n_steps(case.snapshot_dt, case.dt_solve, case.t_end)
    # Three dense rhs matrices (u, uxx, ut/utt) dominate; all float64.
    return int(n_steps * case.x.size * 3 * np.dtype(float).itemsize)


def _scalar_metadata(case: StrictCase) -> dict[str, Any]:
    return {
        "problem": case.problem,
        "equation_kind": case.equation,
        "source_contract": SOURCE_CONTRACT,
        "json_path": str(case.json_path),
        "csv_path": str(case.csv_path),
        "alpha": case.alpha,
        "beta": case.beta,
        "gamma": case.gamma,
        "s_left": case.s_left,
        "s_right": case.s_right,
        "lambda_left": case.lambda_left,
        "lambda_right": case.lambda_right,
        "g_left": case.g_left,
        "g_right": case.g_right,
        "ic_seed": case.ic_seed,
        "ic_amp": case.ic_amp,
        "ic_modes": case.ic_modes,
        "initial_velocity": case.initial_velocity,
        "snapshot_dt": case.snapshot_dt,
        "dt_solve": case.dt_solve,
        "t_end": case.t_end,
        "length": case.length,
        "original_f_expr": case.original_f_expr,
        "f_scale": case.f_scale,
    }


def save_case_sidecar(case: StrictCase, output_root: Path, *, overwrite: bool = False) -> dict[str, Any]:
    arrays = _heat_rhs_call_trace(case) if case.equation == "heat" else _wave_rhs_call_trace(case)
    max_identity_error = identity_error(case, arrays)
    out_dir = output_root / case.equation
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{case.problem}_rhs_calls.npz"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"output exists; use --overwrite to replace: {out_path}")

    metadata = _scalar_metadata(case)
    payload: dict[str, Any] = {
        "x": case.x,
        "f_values": case.f_values,
        "equation_kind": np.array(case.equation),
        "problem": np.array(case.problem),
        "source_contract": np.array(SOURCE_CONTRACT),
        "metadata_json": np.array(json.dumps(_json_safe(metadata), ensure_ascii=False, sort_keys=True)),
        "max_rhs_identity_error": np.array(max_identity_error, dtype=float),
        "alpha": np.array(case.alpha, dtype=float),
        "beta": np.array(case.beta, dtype=float),
        "gamma": np.array(case.gamma, dtype=float),
        "f_scale": np.array(case.f_scale, dtype=float),
    }
    payload.update(arrays)
    np.savez_compressed(out_path, **payload)

    derivative_key = "ut_rhs" if case.equation == "heat" else "utt_rhs"
    return {
        "problem": case.problem,
        "equation": case.equation,
        "path": str(out_path),
        "n_rhs": int(arrays["n_rhs"]),
        "nx": int(case.x.size),
        "shape": list(arrays["u_rhs"].shape),
        "derivative_key": derivative_key,
        "max_rhs_identity_error": max_identity_error,
        "all_finite": bool(
            np.all(np.isfinite(arrays["u_rhs"]))
            and np.all(np.isfinite(arrays["uxx_rhs"]))
            and np.all(np.isfinite(arrays[derivative_key]))
        ),
        "estimated_dense_bytes": estimate_case_bytes(case),
    }


def _selected_equations(value: str) -> list[str]:
    if value == "both":
        return ["heat", "wave"]
    return [value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate strict_v3 Heat/Wave RHS-call derivative sidecar NPZ files."
    )
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--equation", choices=["heat", "wave", "both"], default="both")
    parser.add_argument("--max-cases", type=int, default=None, help="limit cases per selected equation after sorting")
    parser.add_argument("--problem", action="append", default=None, help="specific problem id; may be repeated")
    parser.add_argument("--dry-run", action="store_true", help="estimate selected cases without writing NPZ files")
    parser.add_argument("--overwrite", action="store_true", help="replace existing sidecar files")
    parser.add_argument("--summary-name", default="summary.json", help="summary filename under output root")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_cases is not None and args.max_cases < 0:
        raise SystemExit("--max-cases must be non-negative")

    equations = _selected_equations(args.equation)
    problems = set(args.problem) if args.problem else None
    selected: list[StrictCase] = []
    for equation in equations:
        eq_cases = list(iter_cases(args.input_root, [equation], problems=problems))
        if args.max_cases is not None:
            eq_cases = eq_cases[: args.max_cases]
        selected.extend(eq_cases)

    estimates = [estimate_case_bytes(case) for case in selected]
    summary: dict[str, Any] = {
        "source_contract": SOURCE_CONTRACT,
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "equations": equations,
        "dry_run": bool(args.dry_run),
        "selected_count": len(selected),
        "estimated_dense_bytes": int(sum(estimates)),
        "estimated_dense_gib": float(sum(estimates) / (1024**3)),
        "cases": [],
    }

    if args.dry_run:
        for case, est in zip(selected, estimates):
            n_steps, dt, nsub = _n_steps(case.snapshot_dt, case.dt_solve, case.t_end)
            summary["cases"].append(
                {
                    "problem": case.problem,
                    "equation": case.equation,
                    "n_rhs": n_steps,
                    "nx": int(case.x.size),
                    "dt_rhs": dt,
                    "nsub_per_snapshot": nsub,
                    "estimated_dense_bytes": est,
                }
            )
        print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2))
        return 0

    args.output_root.mkdir(parents=True, exist_ok=True)
    for case in selected:
        result = save_case_sidecar(case, args.output_root, overwrite=args.overwrite)
        summary["cases"].append(result)
        print(
            f"wrote {result['path']} shape={tuple(result['shape'])} "
            f"identity_error={result['max_rhs_identity_error']:.3e}",
            flush=True,
        )

    summary_path = args.output_root / args.summary_name
    summary_path.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"summary {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
