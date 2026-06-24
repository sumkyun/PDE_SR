#!/usr/bin/env python3
"""Summarize strict_v2 LLM pilot method outputs."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    from .pilot_utils import count_status, read_json, write_json  # type: ignore[import-not-found]
except ImportError:  # direct script/sibling import
    from pilot_utils import count_status, read_json, write_json


def load_method_summary(root: Path, method: str) -> dict[str, Any]:
    path = root / method / "summary.json"
    if not path.exists():
        return {"method": method, "missing": True, "status_counts": count_status([])}
    return read_json(path)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return ""
    try:
        return f"{float(value):.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def load_weak_rows(root: Path) -> list[dict[str, str]]:
    path = root / "weak_form" / "summary.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def load_iterative_rows(root: Path) -> list[dict[str, Any]]:
    path = root / "iterative_sr" / "rows.json"
    if not path.exists():
        return []
    rows = read_json(path)
    return rows if isinstance(rows, list) else []


def _read_final_metric(row: dict[str, Any], key: str) -> Any:
    path = row.get("final_report_path")
    if not path:
        return None
    try:
        report = read_json(path)
    except Exception:
        return None
    return report.get(key)


def _raw_response_stats(root: Path, row: dict[str, Any]) -> dict[str, int]:
    problem = str(row.get("problem") or "")
    stats = {"count": int(row.get("raw_response_count") or 0), "parse_failures": 0, "validation_failures": 0}
    if not problem:
        return stats
    raw_dir = root / "iterative_sr" / "raw_responses"
    records = []
    for path in sorted(raw_dir.glob(f"{problem}_*.json")):
        try:
            records.append(read_json(path))
        except Exception:
            stats["parse_failures"] += 1
    if records:
        stats["count"] = len(records)
    for record in records:
        if not record.get("parse_ok"):
            stats["parse_failures"] += 1
        stats["validation_failures"] += len(record.get("validation_errors") or [])
    return stats


def main(argv: list[str] | None = None) -> dict[str, Any]:
    p = argparse.ArgumentParser(description="summarize strict_v2 LLM pilot")
    p.add_argument("--output-root", required=True)
    args = p.parse_args(argv)
    root = Path(args.output_root)
    weak = load_method_summary(root, "weak_form")
    iterative = load_method_summary(root, "iterative_sr")
    summary = {
        "output_root": str(root),
        "weak_form": weak,
        "iterative_sr": iterative,
    }
    weak_rows = load_weak_rows(root)
    iterative_rows = load_iterative_rows(root)
    lines = [
        "# strict_v2 LLM method-validation pilot report",
        "",
        f"Output root: `{root}`",
        "",
        "## Counts",
        "",
        "| method | rows | llm_success | fallback | parse_error | credential_blocked | validation_error | runtime_error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, obj in [("weak_form", weak), ("iterative_sr", iterative)]:
        c = obj.get("status_counts") or {}
        lines.append(f"| {method} | {c.get('row_count', 0)} | {c.get('llm_success_count', 0)} | {c.get('fallback_count', 0)} | {c.get('parse_error_count', 0)} | {c.get('credential_blocked_count', 0)} | {c.get('validation_error_count', 0)} | {c.get('runtime_error_count', 0)} |")
    lines.extend([
        "",
        "Fallback, baseline, parser-repair, validation-error, runtime-error, and credential-blocked rows are excluded from LLM success counts.",
    ])
    if weak_rows:
        lines.extend([
            "",
            "## Weak-form selected-term pilot",
            "",
            "| problem | family | llm_success | f_nmse_ood | g_abs_error | selected f basis |",
            "|---|---|---:|---:|---:|---|",
        ])
        for row in weak_rows:
            selected = str(row.get("selected_exprs") or "")
            if len(selected) > 140:
                selected = selected[:137] + "..."
            lines.append(
                "| {problem} | {family} | {llm_success} | {f_nmse} | {gerr} | `{selected}` |".format(
                    problem=row.get("problem", ""),
                    family=row.get("family", ""),
                    llm_success=row.get("llm_success", ""),
                    f_nmse=_fmt(row.get("f_nmse_ood")),
                    gerr=_fmt(row.get("g_abs_error")),
                    selected=selected.replace("`", "'"),
                )
            )
    if iterative_rows:
        phase = ((iterative.get("args") or {}).get("phase") or iterative.get("phase") or "pilot")
        lines.extend([
            "",
            f"## Iterative SR {phase}-pilot",
            "",
            "| problem | family | status | raw responses | raw parse failures | raw validation failures | nmse_ood | nmse_final_t | final report |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ])
        for row in iterative_rows:
            raw_stats = _raw_response_stats(root, row)
            final_report = str(row.get("final_report_path") or "")
            if final_report:
                final_report = Path(final_report).name
            lines.append(
                "| {problem} | {family} | {status} | {raw_count} | {parse_failures} | {validation_failures} | {nmse_ood} | {nmse_final_t} | {final_report} |".format(
                    problem=row.get("problem", ""),
                    family=row.get("family", ""),
                    status=row.get("status", ""),
                    raw_count=raw_stats["count"],
                    parse_failures=raw_stats["parse_failures"],
                    validation_failures=raw_stats["validation_failures"],
                    nmse_ood=_fmt(_read_final_metric(row, "nmse_ood")),
                    nmse_final_t=_fmt(_read_final_metric(row, "nmse_final_t")),
                    final_report=final_report,
                )
            )
    write_json(root / "summary.json", summary)
    (root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
