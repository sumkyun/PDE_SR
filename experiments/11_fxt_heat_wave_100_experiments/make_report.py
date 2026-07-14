#!/usr/bin/env python3
"""Create aggregate reports for the 100-case local experiment pass."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPO_ROOT / "experiments/11_fxt_heat_wave_100_experiments/results_v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}g}"
    return str(value)


def _mean(values: Iterable[Any]) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(_fmt(cell) for cell in row) + " |")
    return "\n".join(out)


def _metric(summary: Mapping[str, Any], arm: str, split: str, key: str) -> Any:
    return summary["metrics_summary"]["by_arm_split"].get(f"{arm}::{split}", {}).get(key)


def _metric_equation(summary: Mapping[str, Any], arm: str, split: str, equation: str, key: str) -> Any:
    return summary["metrics_summary"]["by_arm_split_equation"].get(f"{arm}::{split}::{equation}", {}).get(key)


def _metric_family(summary: Mapping[str, Any], arm: str, split: str, family: str, key: str) -> Any:
    return summary["metrics_summary"]["by_arm_split_family"].get(f"{arm}::{split}::{family}", {}).get(key)


def _candidate_external_scripts() -> list[dict[str, Any]]:
    patterns = ("*llm*.py", "*openai*.py", "*sr*.py", "*symbolic*.py")
    candidates: dict[Path, str] = {}
    for root_name in ("experiments", "scripts"):
        root = REPO_ROOT / root_name
        if not root.exists():
            continue
        for pattern in patterns:
            for path in root.rglob(pattern):
                if "__pycache__" in path.parts:
                    continue
                candidates[path] = pattern
    extra = [
        REPO_ROOT / "experiments/08_fxt_gpu_benchmark/fxt_benchmark.py",
        REPO_ROOT / "experiments/09_strict_fxt_heat_benchmark/formula_match_experiment.py",
    ]
    for path in extra:
        if path.exists():
            candidates[path] = "known_previous_experiment_script"
    return [
        {
            "path": _rel(path),
            "matched_pattern": pattern,
            "status": "not_run",
            "reason": (
                "Dry-run only in this Ultragoal pass: previous scripts are either legacy/f(x)-only, "
                "heat-only, four-case exp09-specific, or potentially credential/API-gated. "
                "The completed run uses the new local experiment-11 runner on suite_v1 instead."
            ),
        }
        for path, pattern in sorted(candidates.items(), key=lambda item: _rel(item[0]))
    ]


def _write_external_manifest(results_root: Path) -> Path:
    manifest = {
        "generated_at": _utc_now(),
        "status": "dry_run_only",
        "external_api_calls_executed": False,
        "paid_or_credential_gated_calls_executed": False,
        "local_runner_executed": "experiments/11_fxt_heat_wave_100_experiments/run_local_experiments.py",
        "boundary": (
            "No LLM/SR/API calls were executed. Candidate external or legacy scripts are listed "
            "for accounting only and require explicit credential/cost authorization plus f(t,x) "
            "heat+wave compatibility work before any real run."
        ),
        "candidate_scripts": _candidate_external_scripts(),
    }
    out = results_root / "external_dry_run_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def build_report(results_root: Path) -> dict[str, str]:
    summary_path = results_root / "summary.json"
    manifest_path = results_root / "manifest.json"
    metrics_path = results_root / "metrics" / "per_case_arm_metrics.json"
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    metrics = _read_json(metrics_path)
    external_path = _write_external_manifest(results_root)

    arms = sorted(summary["arms"].keys())
    deployable = {
        "zero_source_baseline": "deployable non-oracle",
        "raw_finite_difference": "deployable non-oracle",
        "smoothed_finite_difference": "deployable non-oracle",
        "generic_library_ridge": "deployable non-oracle",
        "counterfactual_difference_upper_bound": "evaluator diagnostic upper-bound",
        "oracle_derivatives_upper_bound": "oracle upper-bound",
        "oracle_library_upper_bound": "oracle upper-bound",
    }

    full_rows = [
        [
            arm,
            deployable.get(arm, "unknown"),
            summary["arms"][arm],
            _metric(summary, arm, "full", "q_nmse_mean"),
            _metric(summary, arm, "full", "f_nmse_mean"),
            _metric(summary, arm, "full", "q_corr_mean"),
        ]
        for arm in arms
    ]

    split_rows = []
    for arm in arms:
        for split in ("full", "train", "test_id", "ood"):
            split_rows.append([arm, split, _metric(summary, arm, split, "q_nmse_mean"), _metric(summary, arm, split, "q_corr_mean")])

    equation_rows = []
    for arm in arms:
        equation_rows.append(
            [
                arm,
                _metric_equation(summary, arm, "full", "heat", "q_nmse_mean"),
                _metric_equation(summary, arm, "full", "wave", "q_nmse_mean"),
            ]
        )

    family_rows = []
    for arm in arms:
        for family in ("polynomial", "fourier", "localized", "mixed"):
            family_rows.append([arm, family, _metric_family(summary, arm, "full", family, "q_nmse_mean")])

    library_rows = []
    for arm in ("generic_library_ridge", "oracle_library_upper_bound"):
        rows = [row for row in metrics if row["split"] == "full" and row["arm"] == arm]
        terms = Counter()
        for row in rows:
            for term in str(row.get("selected_terms") or "").split("|"):
                if term:
                    terms[term] += 1
        top_terms = ", ".join(f"{name} ({count})" for name, count in terms.most_common(6))
        library_rows.append(
            [
                arm,
                deployable[arm],
                _mean(row.get("selected_support_size") for row in rows),
                top_terms or "n/a",
            ]
        )

    source_suite = manifest["source_suite"]
    lines = [
        "# Strict f(t,x) heat+wave 100-case local experiment report",
        "",
        f"Generated: `{_utc_now()}`",
        "",
        "## Scope",
        "",
        f"- Source suite: `{source_suite['root']}`",
        f"- Results root: `{summary['results_root']}`",
        f"- Cases run: `{summary['case_count']}` / `{summary['full_case_count']}`",
        f"- Equations: `{source_suite['equation_counts']}`",
        f"- Families: `{source_suite['family_counts']}`",
        f"- Metric rows: `{summary['metrics_rows']}` = 100 cases × 7 arms × 4 splits",
        f"- Leakage audit: `{summary['leakage_audit']['status']}`; non-oracle truth loaded before prediction = `{summary['leakage_audit']['non_oracle_truth_loaded_before_prediction']}`",
        f"- External/API calls: `false`; dry-run manifest `{_rel(external_path)}`",
        "",
        "## Arm labels and full-split source recovery metrics",
        "",
        _table(["arm", "label", "case rows", "q NMSE mean", "f NMSE mean", "q corr mean"], full_rows),
        "",
        "Primary metric is `q_nmse`; lower is better. Oracle/evaluator rows are upper-bound diagnostics, not deployable non-oracle results.",
        "",
        "## Split breakdown: q_nmse/q_corr",
        "",
        _table(["arm", "split", "q NMSE mean", "q corr mean"], split_rows),
        "",
        "## Heat vs wave full-split q_nmse",
        "",
        _table(["arm", "heat q NMSE", "wave q NMSE"], equation_rows),
        "",
        "## Family full-split q_nmse",
        "",
        _table(["arm", "family", "q NMSE mean"], family_rows),
        "",
        "## Library support/coefficient reporting",
        "",
        _table(["library arm", "label", "mean selected support", "top selected terms"], library_rows),
        "",
        "For numeric derivative arms, no symbolic expression match is claimed. For library arms, selected support and fitted coefficients are available per case in `metrics/per_case_arm_metrics.csv` and `.json`.",
        "",
        "## Output files",
        "",
        f"- Manifest: `{summary['outputs']['manifest']}`",
        f"- Per-case/per-arm CSV: `{summary['outputs']['metrics_csv']}`",
        f"- Per-case/per-arm JSON: `{summary['outputs']['metrics_json']}`",
        f"- Per-case prediction NPZ directory: `{summary['outputs']['per_case_predictions']}`",
        f"- Leakage audit: `{summary['leakage_audit']['path']}`",
        f"- External dry-run manifest: `{_rel(external_path)}`",
        "",
        "## Non-oracle boundary",
        "",
        "Deployable non-oracle arms used only `u_forced`, `t`, `x`, split masks, and declared PDE/run parameters before predictions were frozen. Evaluator-only arrays (`u_zero`, `f`, `q`, oracle derivatives) and true source formula/coefficient metadata were loaded only after that boundary for scoring or explicitly labeled upper-bound arms.",
        "",
    ]
    report_path = results_root / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "report": _rel(report_path),
        "external_dry_run_manifest": _rel(external_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    outputs = build_report(args.results_root)
    print(json.dumps({"ok": True, **outputs}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
