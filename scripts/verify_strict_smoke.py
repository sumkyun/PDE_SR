#!/usr/bin/env python3
"""Run and verify tiny strict heat/wave smoke corpora.

This script is intentionally LLM-free.  It invokes only
``gen_data/generate_strict_benchmarks.py`` and validates that generated data
appears under caller-provided strict/versioned roots while legacy corpus paths
remain unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LEGACY_PATHS = [
    Path("data/benchmarks/strict_v1"),
    Path("data/benchmarks/wave"),
    Path("data/json"),
    Path("data/2D"),
    Path("data/sr"),
]
REQUIRED_EFFECT_KEYS = (
    "effect_rel_id",
    "effect_rel_ood",
    "effect_rel_late_ood",
)
REQUIRED_METADATA_KEYS = (
    "original_f_expr",
    "f_scale",
    "scaled_f_expr",
    "effect_final_rel_id",
    "effect_final_rel_ood",
    "effect_corr_id",
    "effect_corr_ood",
    "numerical_diagnostics",
)


def _git_status(paths: list[Path]) -> list[str]:
    existing = [str(path) for path in paths if (REPO_ROOT / path).exists()]
    if not existing:
        return []
    proc = subprocess.run(
        ["git", "status", "--short", "--", *existing],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout.splitlines()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise AssertionError(f"expected object JSON at {path}")
    return data


def _record_name(record: dict[str, Any], fallback_index: int) -> str:
    for key in ("name", "problem", "problem_id", "id", "pde_id"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return f"UNKNOWN_{fallback_index:03d}"


def _records_from_summary(summary: dict[str, Any]) -> list[dict[str, Any]]:
    accepted = summary.get("accepted") or summary.get("accepted_records") or summary.get("manifest")
    if isinstance(accepted, list):
        return [item for item in accepted if isinstance(item, dict)]
    return []


def _generation_meta(meta: dict[str, Any]) -> dict[str, Any]:
    generation = meta.get("generation")
    return generation if isinstance(generation, dict) else {}


def _effect_metrics(meta: dict[str, Any]) -> dict[str, Any]:
    generation = _generation_meta(meta)
    metrics = generation.get("effect_metrics")
    return metrics if isinstance(metrics, dict) else meta


def _meta_value(meta: dict[str, Any], key: str) -> Any:
    if key in meta:
        return meta[key]
    generation = _generation_meta(meta)
    if key in generation:
        return generation[key]
    metrics = _effect_metrics(meta)
    return metrics.get(key)


def verify_strict_root(
    data_root: Path,
    *,
    equation: str,
    min_accepted: int,
    strict_version: str = "strict_v1",
    min_effect_rel_id: float = 0.30,
    min_effect_rel_ood: float = 0.30,
    min_effect_rel_late_ood: float | None = None,
    min_effect_final_rel_ood: float | None = None,
    require_preprocess: bool = True,
) -> dict[str, Any]:
    """Validate one generated strict corpus root and return a compact report."""
    data_root = data_root.resolve()
    summary_path = data_root / "summary.json"
    if not summary_path.exists():
        raise AssertionError(f"missing summary.json under {data_root}")
    summary = _read_json(summary_path)
    if summary.get("equation_kind") not in {equation, None}:
        raise AssertionError(f"summary equation_kind mismatch: {summary.get('equation_kind')!r} != {equation!r}")
    reported_version = summary.get("strict_version")
    if reported_version is not None and str(reported_version) != strict_version:
        raise AssertionError(f"summary strict_version mismatch: {reported_version!r} != {strict_version!r}")

    accepted_count = int(summary.get("accepted_count", 0))
    records = _records_from_summary(summary)
    json_records = sorted((data_root / "json").glob("*.json"))
    if accepted_count < min_accepted:
        raise AssertionError(f"accepted_count {accepted_count} < required {min_accepted}")
    if len(json_records) < min_accepted:
        raise AssertionError(f"metadata JSON count {len(json_records)} < required {min_accepted}")
    if records and accepted_count != len(records):
        raise AssertionError(f"accepted_count {accepted_count} != summary accepted records {len(records)}")

    metadata_by_name: dict[str, dict[str, Any]] = {}
    for path in json_records:
        meta = _read_json(path)
        name = _record_name(meta, len(metadata_by_name) + 1)
        metadata_by_name[name] = meta

    late_threshold = (
        0.30
        if min_effect_rel_late_ood is None and strict_version == "strict_v2" and equation == "heat"
        else (0.25 if min_effect_rel_late_ood is None else float(min_effect_rel_late_ood))
    )
    final_threshold = min_effect_final_rel_ood
    if final_threshold is None and strict_version == "strict_v2" and equation == "heat":
        final_threshold = 0.30
    thresholds = {
        "effect_rel_id": min_effect_rel_id,
        "effect_rel_ood": min_effect_rel_ood,
        "effect_rel_late_ood": late_threshold,
    }
    if final_threshold is not None:
        thresholds["effect_final_rel_ood"] = float(final_threshold)
    for idx, meta in enumerate(metadata_by_name.values(), start=1):
        name = _record_name(meta, idx)
        generation = _generation_meta(meta)
        family = (
            meta.get("family")
            or meta.get("equation_kind")
            or generation.get("equation_kind")
            or meta.get("category", "").lower()
        )
        equation_kind = str(meta.get("equation_kind") or generation.get("equation_kind") or "").lower()
        if equation not in str(family).lower() and equation_kind not in {"", equation}:
            raise AssertionError(f"{name}: family/equation metadata does not include {equation!r}")
        missing = [
            key
            for key in (*REQUIRED_EFFECT_KEYS, *REQUIRED_METADATA_KEYS)
            if _meta_value(meta, key) is None
        ]
        if missing:
            raise AssertionError(f"{name}: missing required metadata keys {missing}")
        for key, threshold in thresholds.items():
            value = float(_meta_value(meta, key))
            if value < threshold:
                raise AssertionError(f"{name}: {key}={value} below {threshold}")
        f_scale = float(_meta_value(meta, "f_scale"))
        if f_scale not in {1.0, 2.0, 4.0, 8.0}:
            raise AssertionError(f"{name}: f_scale not in bounded default schedule: {f_scale}")
        for suffix in ("", "_ood"):
            grid_path = data_root / "2D" / f"{name}{suffix}.csv"
            if not grid_path.exists():
                raise AssertionError(f"{name}: missing grid {grid_path}")
        if require_preprocess:
            sr_dir = data_root / "sr" / name
            train = sr_dir / f"{name}_train.csv"
            test_id = sr_dir / f"{name}_test_id.csv"
            test_ood = sr_dir / f"{name}_test_ood.csv"
            boundary = sr_dir / f"{name}_boundary.json"
            if not (train.exists() and test_id.exists() and test_ood.exists()):
                raise AssertionError(f"{name}: missing preprocess SR files under {sr_dir}")
            if not boundary.exists():
                raise AssertionError(f"{name}: missing solver-trace boundary diagnostics {boundary}")
            boundary_meta = _read_json(boundary)
            if boundary_meta.get("derivative_source") != "solver_trace":
                raise AssertionError(f"{name}: SR CSVs must be sourced from solver_trace, not post-hoc differencing")
            if _meta_value(meta, "derivative_source") != "solver_trace":
                raise AssertionError(f"{name}: metadata derivative_source must be solver_trace")

    rejection_reasons = summary.get("rejection_reasons") or summary.get("rejected_by_reason") or {}
    if accepted_count > 0 and not isinstance(rejection_reasons, dict):
        raise AssertionError("summary rejection reasons must be a JSON object")

    return {
        "equation": equation,
        "root": str(data_root),
        "accepted_count": accepted_count,
        "problem_count": len(metadata_by_name),
        "summary_path": str(summary_path),
        "rejection_reasons": rejection_reasons,
    }


def _run_generation(args: argparse.Namespace, equation: str, data_root: Path, prefix: str) -> None:
    cmd = [
        sys.executable,
        "gen_data/generate_strict_benchmarks.py",
        "--equation",
        equation,
        "--strict-version",
        args.strict_version,
        "--data-root",
        str(data_root),
        "--prefix",
        prefix,
        "--target-count",
        str(args.target_count),
        "--candidate-count",
        str(args.candidate_count),
        "--f-scale-schedule",
        args.f_scale_schedule,
        "--min-effect-rel-id",
        str(args.min_effect_rel_id),
        "--min-effect-rel-ood",
        str(args.min_effect_rel_ood),
    ]
    if args.min_effect_rel_late_ood is not None:
        cmd += ["--min-effect-rel-late-ood", str(args.min_effect_rel_late_ood)]
    if args.min_effect_final_rel_ood is not None:
        cmd += ["--min-effect-final-rel-ood", str(args.min_effect_final_rel_ood)]
    if args.candidate_json:
        cmd += ["--candidate-json", str(args.candidate_json)]
    if args.preprocess:
        cmd.append("--preprocess")
    if args.extra_generator_arg:
        for item in args.extra_generator_arg:
            cmd.extend(item.split())
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run/verify strict heat+wave smoke generation without LLMs")
    ap.add_argument("--smoke-root", type=Path, default=Path("data/benchmarks/strict_v1_smoke"))
    ap.add_argument("--strict-version", default="strict_v1")
    ap.add_argument("--candidate-json", type=Path, default=None)
    ap.add_argument("--target-count", type=int, default=2)
    ap.add_argument("--candidate-count", type=int, default=20)
    ap.add_argument("--f-scale-schedule", default="1,2,4,8")
    ap.add_argument("--min-effect-rel-id", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-ood", type=float, default=0.30)
    ap.add_argument("--min-effect-rel-late-ood", type=float, default=None)
    ap.add_argument("--min-effect-final-rel-ood", type=float, default=None)
    ap.add_argument("--preprocess", action="store_true", default=True)
    ap.add_argument("--no-preprocess", action="store_false", dest="preprocess")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--extra-generator-arg", action="append", help="Additional generator args, quoted as one shell-free string")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    roots = {
        "wave": (args.smoke_root / "wave", "WBENCH_STRICT_SMOKE"),
        "heat": (args.smoke_root / "heat", "HBENCH_STRICT_SMOKE"),
    }
    before = _git_status(LEGACY_PATHS)
    if not args.verify_only:
        for equation, (root, prefix) in roots.items():
            _run_generation(args, equation, root, prefix)
    after = _git_status(LEGACY_PATHS)
    if before != after:
        raise SystemExit(
            "legacy corpus paths changed during strict smoke generation:\n"
            + "before:\n" + "\n".join(before)
            + "\nafter:\n" + "\n".join(after)
        )

    reports = []
    for equation, (root, _prefix) in roots.items():
        reports.append(
            verify_strict_root(
                root,
                equation=equation,
                min_accepted=args.target_count,
                strict_version=args.strict_version,
                min_effect_rel_id=args.min_effect_rel_id,
                min_effect_rel_ood=args.min_effect_rel_ood,
                min_effect_rel_late_ood=args.min_effect_rel_late_ood,
                min_effect_final_rel_ood=args.min_effect_final_rel_ood,
                require_preprocess=args.preprocess,
            )
        )
    print(json.dumps({"ok": True, "legacy_status_unchanged": True, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
