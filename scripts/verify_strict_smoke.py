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
    if key in metrics:
        return metrics.get(key)
    diagnostics = generation.get("numerical_diagnostics")
    if isinstance(diagnostics, dict):
        return diagnostics.get(key)
    return None


def _parse_scale_schedule(value: Any) -> set[float]:
    if value is None:
        return {1.0, 2.0, 4.0, 8.0}
    if isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raw_items = str(value).split(",")
    out: set[float] = set()
    for item in raw_items:
        text = str(item).strip()
        if not text:
            continue
        out.add(float(text))
    return out or {1.0, 2.0, 4.0, 8.0}


def _assert_close(label: str, actual: Any, expected: float, *, tol: float = 1.0e-9) -> None:
    try:
        actual_float = float(actual)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{label}: expected numeric {expected!r}, found {actual!r}") from exc
    if abs(actual_float - float(expected)) > tol:
        raise AssertionError(f"{label}: {actual_float!r} does not match expected {expected!r}")


def _verify_boundary_g_contract(
    *,
    meta: dict[str, Any],
    boundary_meta: dict[str, Any] | None,
    summary_boundary_mode: str | None,
) -> None:
    """Validate the optional canonical boundary-g schema for g(t) corpora."""

    generation = _generation_meta(meta)
    raw_boundary_g = generation.get("boundary_g")
    raw_parameters = meta.get("parameters")
    parameters: dict[str, Any] = raw_parameters if isinstance(raw_parameters, dict) else {}
    raw_top_level_g = meta.get("g")
    top_level_g: dict[str, Any] = raw_top_level_g if isinstance(raw_top_level_g, dict) else {}
    boundary_g_mode = raw_boundary_g.get("mode") if isinstance(raw_boundary_g, dict) else None
    mode = boundary_g_mode or parameters.get("boundary_g_mode") or summary_boundary_mode

    if mode != "time_fourier":
        return
    if not isinstance(raw_boundary_g, dict):
        raise AssertionError("time_fourier metadata must include generation.boundary_g")
    boundary_g: dict[str, Any] = raw_boundary_g
    if boundary_g.get("schema_version") != 1:
        raise AssertionError("generation.boundary_g.schema_version must be 1")
    if boundary_g.get("canonical_path") != "generation.boundary_g":
        raise AssertionError("generation.boundary_g.canonical_path must point to generation.boundary_g")
    if "initial-value compatibility aliases" not in str(boundary_g.get("legacy_scalar_role", "")):
        raise AssertionError("generation.boundary_g must document legacy scalar field role")
    expr = boundary_g.get("expression")
    if not isinstance(expr, str) or not expr.strip():
        raise AssertionError("generation.boundary_g.expression must be a non-empty string")
    raw_initial = boundary_g.get("initial")
    if raw_initial is None:
        raise AssertionError("generation.boundary_g.initial must be present")
    initial = float(raw_initial)
    _assert_close("parameters.g_left_initial", parameters.get("g_left_initial"), initial)
    _assert_close("parameters.g_right_initial", parameters.get("g_right_initial"), initial)
    _assert_close("parameters.g_left legacy alias", parameters.get("g_left"), initial)
    _assert_close("parameters.g_right legacy alias", parameters.get("g_right"), initial)

    raw_left_g = top_level_g.get("g_left")
    raw_right_g = top_level_g.get("g_right")
    left_expr = raw_left_g.get("python") if isinstance(raw_left_g, dict) else None
    right_expr = raw_right_g.get("python") if isinstance(raw_right_g, dict) else None
    if left_expr != expr or right_expr != expr:
        raise AssertionError("top-level g.g_left/g_right expressions must match generation.boundary_g.expression")

    if boundary_meta is None:
        return
    boundary_payload = boundary_meta.get("g")
    if not isinstance(boundary_payload, dict):
        raise AssertionError("time_fourier SR boundary diagnostics must include g payload")
    if boundary_payload.get("schema_version") != 1 or boundary_payload.get("mode") != "time_fourier":
        raise AssertionError("SR boundary g payload must preserve time_fourier schema_version=1")
    if boundary_payload.get("expression") != expr:
        raise AssertionError("SR boundary g expression must match generation.boundary_g.expression")
    if boundary_meta.get("g_gt_left") is not None or boundary_meta.get("g_gt_right") is not None:
        raise AssertionError("time_fourier SR boundary g_gt_left/g_gt_right must be null compatibility fields")
    if boundary_meta.get("g_left_expression") != expr or boundary_meta.get("g_right_expression") != expr:
        raise AssertionError("SR boundary left/right expressions must match generation.boundary_g.expression")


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
    f_scale_schedule: str | None = None,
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
    raw_config = summary.get("config")
    config: dict[str, Any] = raw_config if isinstance(raw_config, dict) else {}
    allowed_f_scales = _parse_scale_schedule(config.get("f_scale_schedule") or f_scale_schedule)
    require_f_u_shape_gate = bool(
        summary.get("f_u_shape_gate_verified") is not None
        or config.get("max_f_u_shape_corr") is not None
        or config.get("min_f_u_shape_residual") is not None
    )
    max_f_u_shape_corr = float(config.get("max_f_u_shape_corr", 0.985))
    min_f_u_shape_residual = float(config.get("min_f_u_shape_residual", 0.15))
    if summary.get("f_u_shape_gate_verified") is not None and not bool(summary.get("f_u_shape_gate_verified")):
        raise AssertionError("summary f_u_shape_gate_verified is present but not true")

    accepted_count = int(summary.get("accepted_count", 0))
    records = _records_from_summary(summary)
    json_records = sorted((data_root / "json").glob("*.json"))
    if accepted_count < min_accepted:
        raise AssertionError(f"accepted_count {accepted_count} < required {min_accepted}")
    if len(json_records) < min_accepted:
        raise AssertionError(f"metadata JSON count {len(json_records)} < required {min_accepted}")
    if records and accepted_count != len(records):
        raise AssertionError(f"accepted_count {accepted_count} != summary accepted records {len(records)}")
    summary_boundary_mode = summary.get("boundary_g_mode")
    summary_boundary_mode = str(summary_boundary_mode) if summary_boundary_mode is not None else None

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
        if not any(abs(f_scale - allowed) <= 1.0e-12 for allowed in allowed_f_scales):
            raise AssertionError(f"{name}: f_scale not in configured schedule {sorted(allowed_f_scales)}: {f_scale}")
        if require_f_u_shape_gate:
            corr_value = _meta_value(meta, "f_u_max_abs_corr")
            residual_value = _meta_value(meta, "f_u_min_shape_residual")
            if corr_value is None or residual_value is None:
                raise AssertionError(f"{name}: missing f-u shape gate diagnostics")
            corr = float(corr_value)
            residual = float(residual_value)
            if corr > max_f_u_shape_corr:
                raise AssertionError(f"{name}: f_u_max_abs_corr={corr} above {max_f_u_shape_corr}")
            if residual < min_f_u_shape_residual:
                raise AssertionError(f"{name}: f_u_min_shape_residual={residual} below {min_f_u_shape_residual}")
        for suffix in ("", "_ood"):
            grid_path = data_root / "2D" / f"{name}{suffix}.csv"
            if not grid_path.exists():
                raise AssertionError(f"{name}: missing grid {grid_path}")
        boundary_meta = None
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
        _verify_boundary_g_contract(
            meta=meta,
            boundary_meta=boundary_meta,
            summary_boundary_mode=summary_boundary_mode,
        )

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
                f_scale_schedule=args.f_scale_schedule,
                require_preprocess=args.preprocess,
            )
        )
    print(json.dumps({"ok": True, "legacy_status_unchanged": True, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
