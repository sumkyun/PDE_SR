#!/usr/bin/env python3
"""Verify strict f(t,x)-only heat benchmark suite artifacts.

The verifier is intentionally generator-agnostic and LLM-free.  It validates the
artifact contract required by the corrected f(t,x) experiment spec without
using legacy ID_01/f(x) benchmark evidence.  It accepts the existing strict
layout (``summary.json``, ``json/*.json``, ``2D/*``, ``sr/*``) plus equivalent
explicit paths recorded in metadata.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

STRICT_FXT_VERSION = "strict_fxt_heat_v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE_ROOT = REPO_ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "suite_v1"
REQUIRED_EFFECT_THRESHOLDS = {
    "effect_rel_id": 0.30,
    "effect_rel_ood": 0.30,
    "effect_rel_late_ood": 0.25,
}
REQUIRED_NUMERICAL_LIMITS = {
    "source_rms": (0.20, None),
    "solution_rms": (0.02, None),
    "solution_max_abs": (None, 25.0),
    "growth_ratio": (None, 12.0),
}
MAX_SOURCE_SOLUTION_CORR = 0.985
MIN_SOURCE_SOLUTION_RESIDUAL = 0.15
ALLOWED_SOURCE_FAMILIES = {"polynomial", "fourier", "localized", "mixed"}
ALLOWED_DERIVATIVE_SOURCES = {"oracle_derivatives", "solver_trace"}
STRICT_UTX_INPUTS = {
    "u",
    "t",
    "x",
    "harness_config",
    "finite_difference_config",
    "smoothing_config",
    "nn_training_config",
    "forward_solver_config",
}
REQUIRED_DERIVATIVE_ARMS = {
    "oracle_derivatives",
    "raw_finite_difference",
    "smoothed_finite_difference",
    "nn_pinn_ad_surrogate",
    "joint_forward_baseline",
}
STRICT_UTX_ARMS = {
    "raw_finite_difference",
    "raw_fd",
    "smoothed_finite_difference",
    "smoothed_fd",
    "nn_pinn_ad_surrogate",
}
STRICT_NO_TRUTH_ARMS = STRICT_UTX_ARMS | {"joint_forward_baseline", "joint_forward"}
NO_DERIVATIVE_TARGET_ARMS = {"joint_forward_baseline", "joint_forward"}
FORBIDDEN_STRICT_ARM_INPUTS = {
    "oracle_derivatives",
    "oracle_derivative",
    "oracle_u_t",
    "oracle_u_xx",
    "true_formula",
    "source_formula",
    "f",
    "q",
    "true_f",
    "true_q",
    "coefficients",
    "metadata_json",
    "sidecars",
    "hidden_sidecars",
}
FORBIDDEN_LEGACY_TOKENS = ("ID_01", "experiments/06_large_pde", "legacy f(x)", "f(x)-only")
FORBIDDEN_ROOT_TOKENS = ("experiments/08_fxt_gpu_benchmark", "08_fxt_gpu_benchmark", "ID_01", "experiments/06_large_pde")
FORBIDDEN_SAMPLER_IMAGE_KINDS = {
    "true_f",
    "true_q",
    "oracle_derivative",
    "oracle_derivatives",
    "candidate_u",
    "candidate_error",
    "error_panel",
    "pinn_derivative",
    "derivative_panel",
}
ALLOWED_SAMPLER_IMAGE_KINDS = {"observed_u", "previous_f_hat"}
REQUIRED_SAMPLER_IMAGE_KINDS = {"observed_u", "previous_f_hat"}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise AssertionError(f"expected JSON object at {path}")
    return data


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _lower_text(value: Any) -> str:
    return _text(value).strip().lower()


def _record_name(record: Mapping[str, Any], fallback: int) -> str:
    for key in ("name", "problem", "problem_id", "id", "case_id", "pde_id"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    return f"UNKNOWN_{fallback:03d}"


def _nested_dicts(meta: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    out: list[Mapping[str, Any]] = [meta]
    for key in ("generation", "source", "provenance", "parameters", "gate_diagnostics", "diagnostics"):
        value = meta.get(key)
        if isinstance(value, dict):
            out.append(value)
    generation = _mapping(meta.get("generation"))
    for key in ("effect_metrics", "numerical_diagnostics", "gate_diagnostics", "source", "provenance"):
        value = generation.get(key)
        if isinstance(value, dict):
            out.append(value)
    return out


def _first_value(meta: Mapping[str, Any], *keys: str) -> Any:
    for scope in _nested_dicts(meta):
        for key in keys:
            if key in scope and scope[key] is not None:
                return scope[key]
    return None


def _numeric(meta: Mapping[str, Any], key: str) -> float | None:
    value = _first_value(meta, key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"{_record_name(meta, 0)}: {key} must be numeric, found {value!r}") from exc


def _token_present(expr: str, token: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", expr) is not None


def _has_time_and_space_dependence(meta: Mapping[str, Any]) -> bool:
    variables = _first_value(meta, "source_variables", "variables", "depends_on")
    if isinstance(variables, (list, tuple, set)):
        lowered = {_lower_text(item) for item in variables}
        if "t" in lowered and "x" in lowered:
            return True
    if isinstance(variables, str):
        lowered = {item.strip().lower() for item in re.split(r"[, ]+", variables) if item.strip()}
        if "t" in lowered and "x" in lowered:
            return True
    expr = _text(_first_value(meta, "time_space_formula", "source_formula", "source_expression", "f_expr", "scaled_f_expr", "original_f_expr"))
    return bool(expr.strip()) and _token_present(expr, "t") and _token_present(expr, "x")


def _family_bucket(meta: Mapping[str, Any]) -> str | None:
    value = _first_value(meta, "source_family", "family_bucket", "grammar_bucket", "family")
    if value is None:
        return None
    lowered = _lower_text(value)
    for allowed in ALLOWED_SOURCE_FAMILIES:
        if allowed in lowered:
            return allowed
    return lowered or None


def _assert_path_exists(root: Path, rel_or_abs: Any, label: str) -> None:
    if rel_or_abs is None:
        raise AssertionError(f"missing {label} path")
    path = Path(str(rel_or_abs))
    if not path.is_absolute():
        path = root / path
    if not path.exists():
        raise AssertionError(f"missing {label}: {path}")


def _candidate_paths(root: Path, name: str, *relative: str) -> list[Path]:
    return [root / item.format(name=name) for item in relative]


def _assert_any_path(root: Path, name: str, label: str, *relative: str) -> None:
    paths = _candidate_paths(root, name, *relative)
    if not any(path.exists() for path in paths):
        pretty = ", ".join(str(path) for path in paths)
        raise AssertionError(f"{name}: missing {label}; checked {pretty}")


def _assert_heat_fxt_contract(meta: Mapping[str, Any], *, name: str) -> None:
    equation = _lower_text(_first_value(meta, "equation_kind", "pde_family", "pde", "family"))
    category = _lower_text(meta.get("category"))
    if "heat" not in equation and "heat" not in category:
        raise AssertionError(f"{name}: metadata must declare heat equation_kind/family")
    source_type = _lower_text(_first_value(meta, "source_type", "benchmark_source_type", "forcing_kind"))
    if source_type and "f(t,x" not in source_type and "time" not in source_type:
        raise AssertionError(f"{name}: source_type must be f(t,x)-only/time-space, found {source_type!r}")
    if not _has_time_and_space_dependence(meta):
        raise AssertionError(f"{name}: source formula/variables must depend on both t and x")
    family = _family_bucket(meta)
    if family is None:
        raise AssertionError(f"{name}: missing source family/bucket metadata")
    if family not in ALLOWED_SOURCE_FAMILIES:
        raise AssertionError(f"{name}: unsupported source family/bucket {family!r}")
    coeffs = _first_value(meta, "coefficients", "source_coefficients")
    if not isinstance(coeffs, (dict, list)) or len(coeffs) == 0:
        raise AssertionError(f"{name}: missing non-empty source coefficient metadata")
    params = _mapping(_first_value(meta, "parameters")) or _mapping(meta.get("parameters"))
    for key in ("alpha", "beta", "gamma"):
        if _first_value(meta, key) is None and key not in params:
            raise AssertionError(f"{name}: missing {key} convention/parameter metadata")


def _assert_gates(meta: Mapping[str, Any], *, name: str) -> None:
    for key, threshold in REQUIRED_EFFECT_THRESHOLDS.items():
        value = _numeric(meta, key)
        if value is None:
            raise AssertionError(f"{name}: missing effect gate diagnostic {key}")
        if value < threshold:
            raise AssertionError(f"{name}: {key}={value} below required {threshold}")
    for key, (minimum, maximum) in REQUIRED_NUMERICAL_LIMITS.items():
        value = _numeric(meta, key)
        if value is None:
            raise AssertionError(f"{name}: missing numerical gate diagnostic {key}")
        if minimum is not None and value < minimum:
            raise AssertionError(f"{name}: {key}={value} below required {minimum}")
        if maximum is not None and value > maximum:
            raise AssertionError(f"{name}: {key}={value} above allowed {maximum}")
    corr = _numeric(meta, "source_solution_max_abs_corr")
    residual = _numeric(meta, "source_solution_min_shape_residual")
    if corr is None:
        corr = _numeric(meta, "f_u_max_abs_corr")
    if residual is None:
        residual = _numeric(meta, "f_u_min_shape_residual")
    if corr is None or residual is None:
        raise AssertionError(f"{name}: missing anti-copy source-solution diagnostics")
    if corr > MAX_SOURCE_SOLUTION_CORR:
        raise AssertionError(f"{name}: source-solution corr {corr} above {MAX_SOURCE_SOLUTION_CORR}")
    if residual < MIN_SOURCE_SOLUTION_RESIDUAL:
        raise AssertionError(f"{name}: source-solution residual {residual} below {MIN_SOURCE_SOLUTION_RESIDUAL}")


def _assert_provenance(meta: Mapping[str, Any], *, name: str) -> None:
    derivative_source = _lower_text(_first_value(meta, "derivative_source", "oracle_derivative_source"))
    if derivative_source not in ALLOWED_DERIVATIVE_SOURCES:
        raise AssertionError(
            f"{name}: derivative source must be one of {sorted(ALLOWED_DERIVATIVE_SOURCES)}, found {derivative_source!r}"
        )
    if _first_value(meta, "parameter_source", "solver_parameter_source") is None:
        raise AssertionError(f"{name}: missing parameter_source provenance")
    splits = _first_value(meta, "splits", "split_provenance")
    if not isinstance(splits, dict) or not {"train", "ood"}.issubset(set(splits.keys())):
        raise AssertionError(f"{name}: missing train/OOD split provenance")
    no_legacy = _first_value(meta, "does_not_use_legacy_evidence", "does_not_use_existing_benchmarks")
    if no_legacy is not True:
        raise AssertionError(f"{name}: must explicitly declare no legacy benchmark evidence was used")
    for key in ("source_benchmark", "benchmark_evidence", "benchmark_source", "data_source", "source_dataset"):
        value = _first_value(meta, key)
        if value is None:
            continue
        value_text = _text(value)
        if any(token in value_text for token in FORBIDDEN_LEGACY_TOKENS):
            raise AssertionError(f"{name}: forbidden legacy evidence in {key}: {value_text!r}")


def _assert_artifacts(root: Path, meta: Mapping[str, Any], *, name: str) -> None:
    artifacts = _mapping(_first_value(meta, "artifacts"))
    explicit_train = artifacts.get("train_grid") or artifacts.get("train")
    explicit_ood = artifacts.get("ood_grid") or artifacts.get("ood")
    if explicit_train is not None:
        _assert_path_exists(root, explicit_train, f"{name} train grid")
    else:
        _assert_any_path(root, name, "train grid", "2D/{name}.csv", "grids/{name}_train.csv", "cases/{name}/train.csv")
    if explicit_ood is not None:
        _assert_path_exists(root, explicit_ood, f"{name} OOD grid")
    else:
        _assert_any_path(root, name, "OOD grid", "2D/{name}_ood.csv", "grids/{name}_ood.csv", "cases/{name}/ood.csv")
    _assert_any_path(
        root,
        name,
        "SR/train split artifact",
        "sr/{name}/{name}_train.csv",
        "splits/{name}_train.csv",
        "cases/{name}/train_split.csv",
    )
    _assert_any_path(
        root,
        name,
        "SR/OOD split artifact",
        "sr/{name}/{name}_test_ood.csv",
        "splits/{name}_ood.csv",
        "cases/{name}/ood_split.csv",
    )
    boundary_paths = _candidate_paths(root, name, "sr/{name}/{name}_boundary.json", "cases/{name}/provenance.json")
    boundary_meta = None
    for path in boundary_paths:
        if path.exists():
            boundary_meta = _read_json(path)
            break
    if boundary_meta is None:
        raise AssertionError(f"{name}: missing derivative/provenance sidecar")
    boundary_source = _lower_text(boundary_meta.get("derivative_source"))
    if boundary_source not in ALLOWED_DERIVATIVE_SOURCES:
        raise AssertionError(f"{name}: sidecar derivative_source {boundary_source!r} is not accepted")


def _assert_sampler_manifest(summary: Mapping[str, Any], root: Path) -> None:
    manifest_value = summary.get("sampler_feedback_manifest") or summary.get("sampler_manifest")
    if manifest_value is None:
        return
    path = Path(str(manifest_value))
    if not path.is_absolute():
        path = root / path
    manifest = _read_json(path)
    calls = manifest.get("calls") or manifest.get("sampler_calls") or []
    if not isinstance(calls, list):
        raise AssertionError("sampler feedback manifest calls must be a list")
    for idx, call in enumerate(calls, start=1):
        images = call.get("images", []) if isinstance(call, dict) else []
        if not isinstance(images, list):
            raise AssertionError(f"sampler call {idx}: images must be a list")
        if len(images) != 2:
            raise AssertionError(f"sampler call {idx}: expected exactly two images")
        kinds = {_lower_text(img.get("kind") if isinstance(img, dict) else img) for img in images}
        forbidden = kinds & FORBIDDEN_SAMPLER_IMAGE_KINDS
        if forbidden:
            raise AssertionError(f"sampler call {idx}: forbidden image kinds {sorted(forbidden)}")
        unknown = kinds - ALLOWED_SAMPLER_IMAGE_KINDS
        if unknown:
            raise AssertionError(f"sampler call {idx}: unknown image kinds {sorted(unknown)}")
        if kinds != REQUIRED_SAMPLER_IMAGE_KINDS:
            raise AssertionError(f"sampler call {idx}: image kinds must be exactly {sorted(REQUIRED_SAMPLER_IMAGE_KINDS)}")
        for image_idx, image in enumerate(images, start=1):
            if not isinstance(image, dict):
                continue
            if (
                image.get("contains_true_f") is True
                or image.get("contains_true_q") is True
                or image.get("contains_formula") is True
                or image.get("contains_coefficients") is True
                or image.get("contains_derivative_panel") is True
            ):
                raise AssertionError(f"sampler call {idx} image {image_idx}: forbidden truth/formula/derivative content")
            if image.get("path") is not None:
                _assert_path_exists(root, image["path"], f"sampler call {idx} image {image_idx}")
        iteration = int(call.get("iteration", idx) if isinstance(call, dict) else idx)
        if iteration > 1 and "previous_f_hat" not in kinds:
            raise AssertionError(f"sampler call {idx}: iteration {iteration} missing previous_f_hat image")
        if "observed_u" not in kinds:
            raise AssertionError(f"sampler call {idx}: missing observed_u image")


def _assert_derivative_arm_policies(summary: Mapping[str, Any]) -> None:
    arms = summary.get("derivative_arms") or summary.get("arms") or []
    if not isinstance(arms, list):
        raise AssertionError("derivative arms must be a list when present")
    names = {_lower_text(arm.get("name") or arm.get("derivative_source")) for arm in arms if isinstance(arm, dict)}
    missing = REQUIRED_DERIVATIVE_ARMS - names
    if missing:
        raise AssertionError(f"missing required derivative arms: {sorted(missing)}")
    for path_key in ("derivative_arms_manifest", "derivative_arms_report"):
        if summary.get(path_key) is not None:
            # Existence is checked in verify_fxt_heat_suite_root where root is available.
            continue
    for arm in arms:
        if not isinstance(arm, dict):
            continue
        name = _lower_text(arm.get("name") or arm.get("derivative_source"))
        allowed_inputs = {_lower_text(item) for item in _sequence(arm.get("allowed_inputs"))}
        if name in STRICT_NO_TRUTH_ARMS:
            if not allowed_inputs:
                raise AssertionError(f"{name}: strict u,t,x/no-truth arm must declare allowed_inputs")
            forbidden_inputs = allowed_inputs & FORBIDDEN_STRICT_ARM_INPUTS
            if forbidden_inputs:
                raise AssertionError(f"{name}: forbidden inputs for strict u,t,x arm: {sorted(forbidden_inputs)}")
            if (
                arm.get("reads_oracle_derivatives") is True
                or arm.get("reads_true_formula") is True
                or arm.get("reads_true_coefficients") is True
                or arm.get("reads_hidden_sidecars") is True
            ):
                raise AssertionError(f"{name}: strict u,t,x/no-truth arm declares forbidden oracle/truth/sidecar access")
        if name in STRICT_NO_TRUTH_ARMS:
            extra = allowed_inputs - STRICT_UTX_INPUTS
            if extra:
                raise AssertionError(f"{name}: forbidden inputs for strict u,t,x/no-truth arm: {sorted(extra)}")
        if name in NO_DERIVATIVE_TARGET_ARMS:
            if arm.get("uses_derivative_target") is True:
                raise AssertionError(f"{name}: joint-forward baseline must not use derivative target")
            if arm.get("derivative_fields_emitted") is True:
                raise AssertionError(f"{name}: joint-forward baseline must not emit derivative fields")


def _summary_records(summary: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    accepted = summary.get("accepted") or summary.get("accepted_records") or summary.get("manifest")
    return [item for item in _sequence(accepted) if isinstance(item, dict)]


def _assert_allowed_suite_root(root: Path) -> None:
    normalized = root.as_posix()
    forbidden = [token for token in FORBIDDEN_ROOT_TOKENS if token in normalized]
    if forbidden:
        raise AssertionError(f"suite root uses forbidden legacy location tokens: {forbidden}")


def verify_fxt_heat_suite_root(root: Path, *, min_accepted: int = 1) -> dict[str, Any]:
    """Validate a strict f(t,x)-only heat suite root and return a compact report."""

    root = root.resolve()
    _assert_allowed_suite_root(root)
    summary_path = root / "summary.json"
    if not summary_path.exists():
        raise AssertionError(f"missing summary.json under {root}")
    summary = _read_json(summary_path)
    equation = _lower_text(summary.get("equation_kind") or summary.get("pde_family"))
    suite_kind = _lower_text(summary.get("suite_kind") or summary.get("benchmark_kind") or summary.get("source_type"))
    if "heat" not in equation and "heat" not in suite_kind:
        raise AssertionError("summary must declare heat equation/suite kind")
    if "f(t,x" not in suite_kind and "time" not in suite_kind and summary.get("fxt_only") is not True:
        raise AssertionError("summary must declare f(t,x)-only/time-space source suite")
    if summary.get("uses_legacy_evidence") is True:
        raise AssertionError("summary declares legacy evidence use")
    if summary.get("does_not_use_legacy_evidence") is not True and summary.get("does_not_use_existing_benchmarks") is not True:
        raise AssertionError("summary must explicitly declare no legacy benchmark evidence was used")

    accepted_count = int(summary.get("accepted_count", 0))
    if accepted_count < min_accepted:
        raise AssertionError(f"accepted_count {accepted_count} < required {min_accepted}")
    rejected_count = int(summary.get("rejected_count", 0))
    if rejected_count < 0:
        raise AssertionError("rejected_count must be non-negative")
    if "rejection_reasons" not in summary and "rejected_by_reason" not in summary:
        raise AssertionError("summary must include rejected suite metadata/rejection reasons")
    for path_key in ("derivative_arms_manifest", "derivative_arms_report"):
        if summary.get(path_key) is not None:
            _assert_path_exists(root, summary[path_key], path_key)
    if summary.get("formula_match_report") is not None:
        _assert_path_exists(root, summary["formula_match_report"], "formula_match_report")
        report_path = Path(str(summary["formula_match_report"]))
        if not report_path.is_absolute():
            report_path = root / report_path
        report = _read_json(report_path)
        if _lower_text(report.get("primary_metric")) != "f_expression_match":
            raise AssertionError("formula-match report primary_metric must be f_expression_match")
        if _lower_text(report.get("search_objective")) != "nmse":
            raise AssertionError("formula-match report search_objective must be nmse")
        if report.get("nmse_role") and "secondary" not in _lower_text(report.get("nmse_role")):
            raise AssertionError("formula-match report must keep NMSE as secondary final evidence")
    if summary.get("formula_match_markdown_report") is not None:
        _assert_path_exists(root, summary["formula_match_markdown_report"], "formula_match_markdown_report")

    records = _summary_records(summary)
    json_records = sorted((root / "json").glob("*.json"))
    if not json_records:
        json_records = sorted((root / "cases").glob("*/metadata.json"))
    if len(json_records) < min_accepted:
        raise AssertionError(f"metadata JSON count {len(json_records)} < required {min_accepted}")
    if records and accepted_count != len(records):
        raise AssertionError(f"accepted_count {accepted_count} != summary accepted records {len(records)}")

    verified_names: list[str] = []
    for idx, path in enumerate(json_records, start=1):
        meta = _read_json(path)
        name = _record_name(meta, idx)
        verified_names.append(name)
        _assert_heat_fxt_contract(meta, name=name)
        _assert_gates(meta, name=name)
        _assert_provenance(meta, name=name)
        _assert_artifacts(root, meta, name=name)

    _assert_sampler_manifest(summary, root)
    _assert_derivative_arm_policies(summary)

    return {
        "ok": True,
        "suite_version": summary.get("strict_version") or summary.get("suite_version") or STRICT_FXT_VERSION,
        "root": str(root),
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "problem_count": len(verified_names),
        "problems": verified_names,
        "summary_path": str(summary_path),
        "legacy_evidence_used": False,
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite_root",
        type=Path,
        nargs="?",
        default=DEFAULT_SUITE_ROOT,
        help="strict f(t,x) heat suite root to verify (default: experiments/09_strict_fxt_heat_benchmark/suite_v1)",
    )
    parser.add_argument("--min-accepted", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    report = verify_fxt_heat_suite_root(args.suite_root, min_accepted=args.min_accepted)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as exc:
        print(f"verify_fxt_heat_suite: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
