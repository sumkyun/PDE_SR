#!/usr/bin/env python3
"""Verify a strict heat+wave f(t,x) benchmark suite.

The key contract is explicit counterfactual evidence: every accepted case must
store U_f and U_0 arrays, and effect_rel_* metadata must match recomputation
from those arrays.  PDE-RHS balance metrics are not accepted as a substitute.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gen_data.strict_counterfactual import counterfactual_metrics  # noqa: E402

STRICT_VERSION = "strict_fxt_heat_wave_v1"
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
MAX_PAIRWISE_SOURCE_CORR = 0.985
FORBIDDEN_LEGACY_TOKENS = (
    "ID_01",
    "experiments/06_large_pde",
    "06_large_pde",
    "legacy f(x)",
    "f(x)-only",
)
FORBIDDEN_ROOT_TOKENS = (
    "ID_01",
    "experiments/06_large_pde",
    "experiments/09_strict_fxt_heat_benchmark/suite_v1",
)
ALLOWED_FAMILIES = {"polynomial", "fourier", "localized", "mixed"}
ALLOWED_EQUATIONS = {"heat", "wave"}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise AssertionError(f"expected JSON object at {path}")
    return data


def _text(value: Any) -> str:
    return "" if value is None else str(value)


def _lower(value: Any) -> str:
    return _text(value).strip().lower()


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _numeric(mapping: Mapping[str, Any], key: str) -> float | None:
    value = mapping.get(key)
    if value is None:
        gate = mapping.get("gate_diagnostics")
        if isinstance(gate, dict):
            value = gate.get(key)
    if value is None:
        effect = mapping.get("effect_metrics")
        if isinstance(effect, dict):
            value = effect.get(key)
    if value is None:
        numerical = mapping.get("numerical_diagnostics")
        if isinstance(numerical, dict):
            value = numerical.get(key)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _path_from_artifact(root: Path, value: Any) -> Path:
    path = Path(str(value))
    if not path.is_absolute():
        path = root / path
    return path


def _assert_path(root: Path, meta: Mapping[str, Any], artifact_key: str, label: str) -> Path:
    artifacts = _mapping(meta.get("artifacts"))
    value = artifacts.get(artifact_key)
    if value is None:
        raise AssertionError(f"{meta.get('case_id')}: missing artifact key {artifact_key}")
    path = _path_from_artifact(root, value)
    if not path.exists():
        raise AssertionError(f"{meta.get('case_id')}: missing {label}: {path}")
    if path.stat().st_size <= 0:
        raise AssertionError(f"{meta.get('case_id')}: empty {label}: {path}")
    return path


def _assert_no_legacy(value: Any, *, where: str) -> None:
    text = _text(value)
    for token in FORBIDDEN_LEGACY_TOKENS:
        if token in text:
            raise AssertionError(f"forbidden legacy token {token!r} in {where}: {text[:240]!r}")


def _assert_no_legacy_evidence(meta: Mapping[str, Any], *, where: str) -> None:
    """Reject legacy evidence usage while allowing explicit exclusion lists."""

    if meta.get("uses_legacy_evidence") is True:
        raise AssertionError(f"{where}: uses_legacy_evidence must not be true")
    if meta.get("does_not_use_legacy_evidence") is not True:
        raise AssertionError(f"{where}: does_not_use_legacy_evidence must be true")
    legacy_paths = meta.get("legacy_paths_read")
    if legacy_paths not in (None, []):
        raise AssertionError(f"{where}: legacy_paths_read must be empty, found {legacy_paths!r}")
    for key in ("source_benchmark", "benchmark_evidence", "benchmark_source", "data_source", "source_dataset"):
        if key in meta:
            _assert_no_legacy(meta.get(key), where=f"{where}.{key}")
    provenance = meta.get("provenance")
    if isinstance(provenance, dict):
        if provenance.get("legacy_paths_read") not in (None, []):
            raise AssertionError(f"{where}: provenance.legacy_paths_read must be empty")


def _assert_root_allowed(root: Path) -> None:
    text = str(root.resolve())
    for token in FORBIDDEN_ROOT_TOKENS:
        if token in text:
            raise AssertionError(f"refusing to verify forbidden/legacy root: {root}")


def _flatten_json_values(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for item in value.values():
            yield from _flatten_json_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from _flatten_json_values(item)
    else:
        yield value


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=float).reshape(-1)
    bb = np.asarray(b, dtype=float).reshape(-1)
    aa = aa - float(np.mean(aa))
    bb = bb - float(np.mean(bb))
    denom = float(np.sqrt(np.dot(aa, aa) * np.dot(bb, bb)))
    if denom <= 1.0e-20:
        return 0.0
    return float(np.dot(aa, bb) / denom)


def _assert_meta_contract(meta: Mapping[str, Any], *, name: str) -> None:
    if meta.get("strict_version") != STRICT_VERSION:
        raise AssertionError(f"{name}: strict_version mismatch: {meta.get('strict_version')!r}")
    equation = _lower(meta.get("equation_kind"))
    if equation not in ALLOWED_EQUATIONS:
        raise AssertionError(f"{name}: equation_kind must be heat or wave, found {equation!r}")
    if meta.get("fxt_only") is not True:
        raise AssertionError(f"{name}: fxt_only must be true")
    variables = meta.get("source_variables")
    if not isinstance(variables, list) or set(variables) != {"t", "x"}:
        raise AssertionError(f"{name}: source_variables must be exactly ['t','x'] order-insensitive")
    formula = _text(meta.get("source_formula") or meta.get("time_space_formula") or meta.get("scaled_f_expr"))
    if "t" not in formula or "x" not in formula:
        raise AssertionError(f"{name}: formula must visibly depend on t and x")
    family = _lower(meta.get("source_family") or meta.get("family_bucket"))
    if family not in ALLOWED_FAMILIES:
        raise AssertionError(f"{name}: unsupported source family {family!r}")
    if meta.get("difficulty_profile") != "balanced_moderate":
        raise AssertionError(f"{name}: difficulty_profile must be balanced_moderate")
    term_count = meta.get("term_count")
    if not isinstance(term_count, int) or term_count < 2 or term_count > 5:
        raise AssertionError(f"{name}: term_count {term_count!r} outside 2..5")
    if float(meta.get("max_freq_x", 99)) > 4 or float(meta.get("max_freq_t", 99)) > 3:
        raise AssertionError(f"{name}: frequency metadata outside balanced moderate bounds")
    for key in ("alpha", "beta", "gamma", "f_scale"):
        if _numeric(meta, key) is None:
            raise AssertionError(f"{name}: missing finite {key}")
    if "same IC/BC/PDE" not in _text(meta.get("counterfactual")):
        raise AssertionError(f"{name}: missing explicit same-configuration counterfactual description")
    _assert_no_legacy_evidence(meta, where=f"metadata {name}")
    policy = _mapping(meta.get("strict_gate_policy") or meta.get("gate_policy"))
    if not policy:
        raise AssertionError(f"{name}: missing strict_gate_policy")
    definition = _lower(policy.get("effect_metric_definition"))
    if "counterfactual" not in definition or "u_f" not in definition or "u_0" not in definition:
        raise AssertionError(f"{name}: strict_gate_policy must define U_f vs U_0 counterfactual metrics")


def _assert_gates(meta: Mapping[str, Any], *, name: str) -> None:
    for key, threshold in REQUIRED_EFFECT_THRESHOLDS.items():
        value = _numeric(meta, key)
        if value is None:
            raise AssertionError(f"{name}: missing effect metric {key}")
        if value < threshold:
            raise AssertionError(f"{name}: {key}={value} below required {threshold}")
    for key, (minimum, maximum) in REQUIRED_NUMERICAL_LIMITS.items():
        value = _numeric(meta, key)
        if value is None:
            raise AssertionError(f"{name}: missing numerical metric {key}")
        if minimum is not None and value < minimum:
            raise AssertionError(f"{name}: {key}={value} below required {minimum}")
        if maximum is not None and value > maximum:
            raise AssertionError(f"{name}: {key}={value} above allowed {maximum}")
    corr = _numeric(meta, "source_solution_max_abs_corr")
    residual = _numeric(meta, "source_solution_min_shape_residual")
    if corr is None or residual is None:
        raise AssertionError(f"{name}: missing anti-copy diagnostics")
    if corr > MAX_SOURCE_SOLUTION_CORR:
        raise AssertionError(f"{name}: source-solution corr {corr} above {MAX_SOURCE_SOLUTION_CORR}")
    if residual < MIN_SOURCE_SOLUTION_RESIDUAL:
        raise AssertionError(f"{name}: source-solution residual {residual} below {MIN_SOURCE_SOLUTION_RESIDUAL}")


def _assert_arrays(root: Path, meta: Mapping[str, Any], *, name: str) -> np.ndarray:
    npz_path = _assert_path(root, meta, "arrays", "npz arrays")
    with np.load(npz_path, allow_pickle=False) as data:
        required = {"t", "x", "train_mask", "id_test_mask", "ood_mask", "u_forced", "u_zero", "f", "q"}
        missing = required - set(data.files)
        if missing:
            raise AssertionError(f"{name}: npz missing arrays {sorted(missing)}")
        u_forced = np.asarray(data["u_forced"], dtype=float)
        u_zero = np.asarray(data["u_zero"], dtype=float)
        f = np.asarray(data["f"], dtype=float)
        q = np.asarray(data["q"], dtype=float)
        train = np.asarray(data["train_mask"], dtype=bool)
        id_test = np.asarray(data["id_test_mask"], dtype=bool)
        ood = np.asarray(data["ood_mask"], dtype=bool)
        if u_forced.shape != u_zero.shape or u_forced.shape != f.shape or u_forced.shape != q.shape:
            raise AssertionError(f"{name}: u_forced/u_zero/f/q shape mismatch")
        if train.shape[0] != u_forced.shape[0] or id_test.shape[0] != u_forced.shape[0] or ood.shape[0] != u_forced.shape[0]:
            raise AssertionError(f"{name}: split masks do not match time dimension")
        for label, arr in (("u_forced", u_forced), ("u_zero", u_zero), ("f", f), ("q", q)):
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"{name}: nonfinite values in {label}")
        n_id_meta = _mapping(meta.get("splits")).get("n_id_for_counterfactual_metrics")
        n_id = int(n_id_meta) if n_id_meta is not None else int(np.sum(train | id_test))
        metrics = counterfactual_metrics(u_forced, u_zero, n_id=n_id)
        for key, threshold in REQUIRED_EFFECT_THRESHOLDS.items():
            recomputed = metrics[key]
            recorded = _numeric(meta, key)
            if recorded is None:
                raise AssertionError(f"{name}: missing recorded {key}")
            if recomputed is None or not math.isfinite(float(recomputed)):
                raise AssertionError(f"{name}: recomputed {key} is nonfinite")
            if abs(float(recomputed) - float(recorded)) > 5.0e-8:
                raise AssertionError(f"{name}: {key} metadata {recorded} != recomputed {recomputed}")
            if float(recomputed) < threshold:
                raise AssertionError(f"{name}: recomputed {key}={recomputed} below {threshold}")
        if np.linalg.norm(u_forced - u_zero) <= 1.0e-12:
            raise AssertionError(f"{name}: U_f and U_0 are indistinguishable")
        time_variance = float(np.var(f, axis=0).mean())
        space_variance = float(np.var(f, axis=1).mean())
        if time_variance <= 1.0e-10 or space_variance <= 1.0e-10:
            raise AssertionError(f"{name}: f is not truly time-space dependent")
        return f.reshape(-1)


def _assert_artifacts(root: Path, meta: Mapping[str, Any], *, name: str) -> None:
    for key, label in (
        ("train_grid", "train grid"),
        ("test_id_grid", "ID/test grid"),
        ("ood_grid", "OOD grid"),
        ("sr_train", "SR train"),
        ("sr_test_ood", "SR OOD"),
        ("provenance_sidecar", "provenance sidecar"),
    ):
        _assert_path(root, meta, key, label)
    sidecar_path = _assert_path(root, meta, "provenance_sidecar", "provenance sidecar")
    sidecar = _read_json(sidecar_path)
    if sidecar.get("derivative_source") != "solver_trace":
        raise AssertionError(f"{name}: sidecar derivative_source must be solver_trace")
    if "same IC/BC/PDE" not in _text(sidecar.get("counterfactual")):
        raise AssertionError(f"{name}: sidecar missing counterfactual contract")


def verify_suite(root: Path, *, min_accepted: int, require_heat: int | None, require_wave: int | None) -> dict[str, Any]:
    root = root.resolve()
    _assert_root_allowed(root)
    summary_path = root / "summary.json"
    if not summary_path.exists():
        raise AssertionError(f"missing summary.json under {root}")
    summary = _read_json(summary_path)
    if summary.get("strict_version") != STRICT_VERSION:
        raise AssertionError(f"summary strict_version mismatch: {summary.get('strict_version')!r}")
    if summary.get("fxt_only") is not True:
        raise AssertionError("summary must declare fxt_only true")
    _assert_no_legacy_evidence(summary, where="summary")
    accepted_count = int(summary.get("accepted_count", 0))
    if accepted_count < min_accepted:
        raise AssertionError(f"accepted_count {accepted_count} < required {min_accepted}")
    if require_heat is not None and int(summary.get("heat_count", -1)) != int(require_heat):
        raise AssertionError(f"heat_count {summary.get('heat_count')} != required {require_heat}")
    if require_wave is not None and int(summary.get("wave_count", -1)) != int(require_wave):
        raise AssertionError(f"wave_count {summary.get('wave_count')} != required {require_wave}")
    if not isinstance(summary.get("rejection_reasons"), dict):
        raise AssertionError("summary missing rejection_reasons dict")
    policy = _mapping(summary.get("strict_gate_policy"))
    definition = _lower(policy.get("effect_metric_definition"))
    if "counterfactual" not in definition or "u_f" not in definition or "u_0" not in definition:
        raise AssertionError("summary strict_gate_policy must define U_f vs U_0 counterfactual metric")
    records = summary.get("accepted")
    if not isinstance(records, list) or len(records) != accepted_count:
        raise AssertionError("summary accepted list must match accepted_count")
    json_records = sorted((root / "json").glob("*.json"))
    if len(json_records) != accepted_count:
        raise AssertionError(f"metadata JSON count {len(json_records)} != accepted_count {accepted_count}")
    equation_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    source_vectors: list[np.ndarray] = []
    for idx, path in enumerate(json_records, start=1):
        meta = _read_json(path)
        name = str(meta.get("case_id") or meta.get("name") or path.stem)
        _assert_meta_contract(meta, name=name)
        _assert_gates(meta, name=name)
        _assert_artifacts(root, meta, name=name)
        vector = _assert_arrays(root, meta, name=name)
        source_vectors.append(vector)
        equation_counts[_lower(meta.get("equation_kind"))] += 1
        family_counts[_lower(meta.get("source_family"))] += 1
    pairwise_max = 0.0
    for i in range(len(source_vectors)):
        for j in range(i + 1, len(source_vectors)):
            pairwise_max = max(pairwise_max, abs(_safe_corr(source_vectors[i], source_vectors[j])))
    if pairwise_max >= MAX_PAIRWISE_SOURCE_CORR + 1.0e-12:
        raise AssertionError(f"pairwise source shape corr {pairwise_max} >= {MAX_PAIRWISE_SOURCE_CORR}")
    return {
        "ok": True,
        "root": str(root),
        "suite_version": STRICT_VERSION,
        "accepted_count": accepted_count,
        "heat_count": equation_counts.get("heat", 0),
        "wave_count": equation_counts.get("wave", 0),
        "family_counts": dict(family_counts),
        "rejected_count": int(summary.get("rejected_count", 0)),
        "pairwise_source_shape_corr_max_recomputed": pairwise_max,
    }


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--min-accepted", type=int, default=100)
    parser.add_argument("--require-heat", type=int, default=None)
    parser.add_argument("--require-wave", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    report = verify_suite(
        args.root,
        min_accepted=args.min_accepted,
        require_heat=args.require_heat,
        require_wave=args.require_wave,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
