"""Smoke experiment for derivative-source ablation on observed u(t,x) grids.

This runner intentionally computes the strict derivative arm from the raw grid
first, then loads metadata/SR targets only in evaluator/oracle-diagnostic code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pdesr.data_loader import load_raw_grids  # noqa: E402
from pdesr.derivative_source import (  # noqa: E402
    build_oracle_residual,
    compute_posthoc_derivatives,
    derivative_status,
    nmse,
    normalize_derivative_source,
)


def _load_meta(problem: str) -> dict[str, Any]:
    path = REPO_ROOT / "data" / "json" / f"{problem}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_precomputed_residual_dataset(problem: str) -> tuple[np.ndarray, np.ndarray]:
    path = REPO_ROOT / "data" / "sr" / problem / f"{problem}_train.csv"
    df = pd.read_csv(path)
    grouped = df.groupby("x0", as_index=False)["x0_t"].mean()
    return (
        np.asarray(grouped["x0"], dtype=float),
        np.asarray(grouped["x0_t"], dtype=float),
    )


def _align_by_x(xs: np.ndarray, values: np.ndarray, target_xs: np.ndarray) -> np.ndarray:
    if xs.shape == target_xs.shape and np.allclose(xs, target_xs):
        return values
    return np.interp(target_xs, xs, values)


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _as_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_as_jsonable(v) for v in value]
    return value


def run(problem: str, smoothing_sigma: float, equation_kind: str) -> dict[str, Any]:
    raw = load_raw_grids(problem)
    ts, xs, U = raw["in_dist"]
    harness_equation_kind = equation_kind

    # STRICT ARM: no metadata/SR/trace reads inside this transform.
    strict_fields = compute_posthoc_derivatives(ts, xs, U, equation_kind=harness_equation_kind)
    strict_snapshot = {
        "derivative_source": strict_fields.derivative_source,
        "input_contract": "ts,xs,U only",
        "parameter_source": strict_fields.parameter_source,
        "shape": {
            "time_derivative": list(strict_fields.time_derivative.shape),
            "u_xx": list(strict_fields.u_xx.shape),
        },
        "provenance": strict_fields.provenance(),
    }

    # Evaluator/oracle diagnostics begin only after strict outputs are frozen.
    meta = _load_meta(problem)
    p = meta["parameters"]
    oracle = build_oracle_residual(
        strict_fields,
        alpha=p["alpha"],
        beta=p["beta"],
        gamma=p["gamma"],
        lam=p.get("lambda_left", p.get("lambda", 1.0)),
        s_left=p.get("s_left", 1.0),
        s_right=p.get("s_right", 1.0),
    )

    sr_x, sr_f = _load_precomputed_residual_dataset(problem)
    oracle_f_on_sr = _align_by_x(strict_fields.interior_xs, oracle.f_by_x, sr_x) if oracle.f_by_x is not None else None
    raw_f_nmse = nmse(oracle_f_on_sr, sr_f) if oracle_f_on_sr is not None else None

    smoothed_fields = compute_posthoc_derivatives(
        ts,
        xs,
        U,
        equation_kind=harness_equation_kind,
        smoothing={"method": "gaussian", "sigma": smoothing_sigma},
    )
    smoothed = build_oracle_residual(
        smoothed_fields,
        alpha=p["alpha"],
        beta=p["beta"],
        gamma=p["gamma"],
        lam=p.get("lambda_left", p.get("lambda", 1.0)),
        s_left=p.get("s_left", 1.0),
        s_right=p.get("s_right", 1.0),
    )
    smoothed_f_on_sr = _align_by_x(smoothed_fields.interior_xs, smoothed.f_by_x, sr_x) if smoothed.f_by_x is not None else None
    smoothed_f_nmse = nmse(smoothed_f_on_sr, sr_f) if smoothed_f_on_sr is not None else None
    smoothing_status = (
        "improved"
        if raw_f_nmse is not None and smoothed_f_nmse is not None and smoothed_f_nmse <= raw_f_nmse
        else "no_improvement"
    )

    joint_smoke_path = REPO_ROOT / "docs" / "experiments" / "reports" / "joint_forward_smoke.json"
    joint_forward_summary = None
    if joint_smoke_path.exists():
        joint_forward_summary = json.loads(joint_smoke_path.read_text(encoding="utf-8"))

    rows = [
        {
            "arm": "precomputed_residual_dataset",
            "derivative_source": normalize_derivative_source("sr_csv"),
            "parameter_source": "oracle_metadata",
            "primary_metric": "reference",
            "source_f_nmse_vs_precomputed_residual_dataset": 0.0,
            "status": "reference",
        },
        {
            "arm": "posthoc_fd_derivatives_only",
            "derivative_source": strict_fields.derivative_source,
            "parameter_source": "none",
            "primary_metric": "derivative_fields_only",
            "source_f_nmse_vs_precomputed_residual_dataset": None,
            "status": derivative_status(None, equation_kind=harness_equation_kind, trace_available=False),
        },
        {
            "arm": "posthoc_fd_oracle_residual",
            "derivative_source": oracle.derivative_source,
            "parameter_source": oracle.parameter_source,
            "primary_metric": "f_nmse_vs_precomputed_residual_dataset",
            "source_f_nmse_vs_precomputed_residual_dataset": raw_f_nmse,
            "status": "diagnostic_oracle_scalars",
        },
        {
            "arm": "posthoc_smoothed_fd_oracle_residual",
            "derivative_source": smoothed.derivative_source,
            "parameter_source": smoothed.parameter_source,
            "primary_metric": "f_nmse_vs_precomputed_residual_dataset",
            "source_f_nmse_vs_precomputed_residual_dataset": smoothed_f_nmse,
            "smoothing_method": smoothed.provenance["smoothing_method"],
            "smoothing_params": smoothed.provenance["smoothing_params"],
            "smoothing_status": smoothing_status,
            "status": "diagnostic_oracle_scalars",
        },
        {
            "arm": "forward_none",
            "derivative_source": normalize_derivative_source("forward"),
            "parameter_source": "oracle_metadata",
            "primary_metric": "not_run_in_this_smoke",
            "status": "baseline_label_only",
        },
        {
            "arm": "joint_forward_none",
            "derivative_source": normalize_derivative_source("joint_forward"),
            "parameter_source": "fitted",
            "primary_metric": "existing_joint_forward_smoke_if_available",
            "source_h_nmse": None if joint_forward_summary is None else joint_forward_summary.get("source_h_nmse"),
            "status": "available" if joint_forward_summary else "not_run_in_this_smoke",
        },
    ]

    return {
        "problem": problem,
        "harness_equation_kind": harness_equation_kind,
        "strict_arm": strict_snapshot,
        "oracle_parameters_used_only_after_strict_freeze": {
            "alpha": p["alpha"],
            "beta": p["beta"],
            "gamma": p["gamma"],
            "lambda": p.get("lambda_left", p.get("lambda", 1.0)),
        },
        "arms": rows,
        "metrics": {
            "posthoc_fd_oracle_f_nmse_vs_precomputed_residual_dataset": raw_f_nmse,
            "posthoc_smoothed_fd_oracle_f_nmse_vs_precomputed_residual_dataset": smoothed_f_nmse,
            "smoothing_status": smoothing_status,
            "g_mean_posthoc_fd_oracle": None if oracle.g_series is None else float(np.mean(oracle.g_series)),
            "g_truth_mean": float(0.5 * (p.get("g_left", np.nan) + p.get("g_right", np.nan))),
            "alpha_abs_error": None,
            "beta_abs_error": None,
            "lambda_abs_error": None,
        },
        "provenance": {
            "strict_diagnostics_rule": "trace/analytic/SR comparisons are evaluator-only after strict outputs are frozen",
            "canonical_enum_mapping": {
                "sr_csv": normalize_derivative_source("sr_csv"),
                "rhs_sidecar": normalize_derivative_source("rhs_sidecar"),
                "solver_trace": normalize_derivative_source("solver_trace"),
            },
        },
        "deferred": ["derivative_regression_later", "weak_form_u_only_deferred", "pinn_ad_diagnostic_later"],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Derivative-source ablation smoke",
        "",
        f"Problem: `{report['problem']}`",
        f"Harness equation kind: `{report['harness_equation_kind']}`",
        "",
        "## Arms",
        "",
        "| arm | derivative_source | parameter_source | metric/status |",
        "|---|---|---|---|",
    ]
    for row in report["arms"]:
        metric = row.get("source_f_nmse_vs_precomputed_residual_dataset")
        if metric is None:
            metric = row.get("source_h_nmse")
        if metric is None:
            metric = row.get("status")
        lines.append(
            f"| `{row['arm']}` | `{row['derivative_source']}` | `{row['parameter_source']}` | `{metric}` |"
        )
    lines.extend(
        [
            "",
            "## Key metrics",
            "",
            "```json",
            json.dumps(report["metrics"], indent=2),
            "```",
            "",
            "Strict arm reads only `(ts, xs, U)`; oracle metadata and SR comparison are evaluator-only after strict outputs are frozen.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", default="ID_01")
    parser.add_argument("--output-json", default="docs/experiments/reports/derivative_source_ablation.json")
    parser.add_argument("--output-md", default="docs/experiments/reports/derivative_source_ablation.md")
    parser.add_argument("--smoothing-sigma", type=float, default=0.75)
    parser.add_argument("--equation-kind", choices=["heat", "wave"], default="heat")
    args = parser.parse_args()

    report = run(args.problem, args.smoothing_sigma, args.equation_kind)
    out_json = REPO_ROOT / args.output_json
    out_md = REPO_ROOT / args.output_md
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(_as_jsonable(report), indent=2), encoding="utf-8")
    write_markdown(_as_jsonable(report), out_md)
    print(json.dumps(_as_jsonable(report), indent=2))


if __name__ == "__main__":
    main()
