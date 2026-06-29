"""Render the experiment-08 smoke report from optional metrics JSON.

The writer is intentionally dependency-light so it can run before GPU/PyTorch
installation succeeds. It never treats historical f(x) experiments as benchmark
results for the true f(t,x) task.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

EXCLUDED_FX_BENCHMARKS = ("ID_01", "experiments/06_large_pde")
REQUIRED_METRICS = (
    "device",
    "oracle_derivative_q_nmse",
    "raw_derivative_q_nmse",
    "fit_seconds",
    "iterations",
)
UNKNOWN_SCALARS = ("alpha", "beta", "lambda", "gamma")


def load_metrics(path: Path) -> dict[str, Any]:
    """Load metrics JSON, or return a not-run scaffold when it is absent."""

    if not path.exists():
        return {
            "status": "not_run",
            "device": "not_run",
            "notes": [
                f"Metrics JSON not found: {path}",
                "Record environment/GPU blockers here without claiming results.",
            ],
        }
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected object metrics JSON at {path}")
    return data


def _display(value: Any) -> str:
    if value is None:
        return "not_recorded"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_report(metrics: dict[str, Any]) -> str:
    """Return a deterministic Markdown smoke report."""

    status = str(metrics.get("status", "complete" if any(k in metrics for k in REQUIRED_METRICS) else "not_run"))
    lines = [
        "# f(t,x) GPU benchmark smoke report",
        "",
        f"Status: {status}",
        "",
        "## Benchmark boundary",
        "",
        "- Target: true synthetic `f(t,x)` benchmark.",
        "- Primary identifiable target: `q(t,x) = gamma * f(t,x)`.",
        "- Unknown scalar treatment: `alpha`, `beta`, `lambda`, and `gamma` are fitted/unknown unless a metrics file explicitly documents otherwise.",
        "- Excluded evidence: existing `f(x)` benchmarks such as `ID_01` and `experiments/06_large_pde`.",
        "",
        "## Smoke metrics",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for key in REQUIRED_METRICS:
        lines.append(f"| {key} | {_display(metrics.get(key, 'not_run'))} |")

    scalar_status = metrics.get("unknown_scalar_status")
    if isinstance(scalar_status, dict):
        lines.extend(["", "## Unknown scalar status", "", "| scalar | status |", "|---|---|"])
        for scalar in UNKNOWN_SCALARS:
            lines.append(f"| {scalar} | {_display(scalar_status.get(scalar, 'unknown'))} |")

    notes = metrics.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    lines.extend(["", "## Notes", ""])
    if notes:
        for note in notes:
            lines.append(f"- {note}")
    else:
        lines.append("- No additional notes recorded.")

    lines.extend(
        [
            "",
            "## Exclusion check",
            "",
            "The following historical `f(x)` assets were not used as benchmark evidence:",
        ]
    )
    for name in EXCLUDED_FX_BENCHMARKS:
        lines.append(f"- `{name}`")
    lines.append("")
    return "\n".join(lines)


def write_report(metrics_json: Path, output: Path) -> str:
    report = render_report(load_metrics(metrics_json))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Render experiment-08 f(t,x) GPU smoke report")
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=Path("experiments/08_fxt_gpu_benchmark/outputs/smoke_metrics.json"),
        help="Metrics JSON emitted by the future GPU fitter smoke run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/08_fxt_gpu_benchmark/SMOKE_REPORT.md"),
        help="Markdown report path to write.",
    )
    args = parser.parse_args()
    print(write_report(args.metrics_json, args.output))


if __name__ == "__main__":
    main()
