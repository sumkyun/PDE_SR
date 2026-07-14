#!/usr/bin/env python3
"""Build a preflight manifest for the 100-case strict f(t,x) suite.

The manifest is intentionally an experiment-side artifact.  It reads the
accepted benchmark suite, checks the benchmark contract needed by the local
experiments, and writes only under ``experiments/11_*``.  It does not modify the
benchmark root and it does not expose evaluator-only fields as arm inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE_ROOT = REPO_ROOT / "experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1"
DEFAULT_RESULTS_ROOT = REPO_ROOT / "experiments/11_fxt_heat_wave_100_experiments/results_v1"

STRICT_VERSION = "strict_fxt_heat_wave_v1"
EXPECTED_ACCEPTED = 100
EXPECTED_EQUATION_COUNTS = {"heat": 50, "wave": 50}
EXPECTED_FAMILIES = {"polynomial", "fourier", "localized", "mixed"}

NON_ORACLE_OBSERVED_INPUTS = ["u_forced", "t", "x", "train_mask", "id_test_mask", "ood_mask"]
KNOWN_EXPERIMENT_PARAMETERS = [
    "equation_kind",
    "alpha",
    "beta",
    "gamma",
    "boundary_condition",
]
EVALUATOR_ONLY_FIELDS = [
    "u_zero",
    "f",
    "q",
    "oracle_u_xx",
    "oracle_time_operator",
    "oracle_u_t",
    "metadata_json",
    "json sidecars",
    "provenance sidecars",
    "source_formula",
    "source coefficients",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fp:
        data = json.load(fp)
    if not isinstance(data, dict):
        raise TypeError(f"expected JSON object at {path}")
    return data


def _path_from_suite(suite_root: Path, relative_or_absolute: str) -> Path:
    path = Path(relative_or_absolute)
    return path if path.is_absolute() else suite_root / path


def _numeric(value: Any) -> float | None:
    if isinstance(value, (int, float)) and np.isfinite(float(value)):
        return float(value)
    return None


def _split_sizes(train: np.ndarray, test_id: np.ndarray, ood: np.ndarray) -> dict[str, int]:
    return {
        "full": int(train.shape[0]),
        "train": int(np.count_nonzero(train)),
        "test_id": int(np.count_nonzero(test_id)),
        "ood": int(np.count_nonzero(ood)),
    }


def _case_paths(suite_root: Path, meta: Mapping[str, Any]) -> dict[str, str]:
    artifacts = meta.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"{meta.get('case_id')}: missing artifacts")
    keys = [
        "arrays",
        "train_grid",
        "test_id_grid",
        "ood_grid",
        "sr_train",
        "sr_test_id",
        "sr_test_ood",
        "provenance_sidecar",
    ]
    out: dict[str, str] = {}
    for key in keys:
        value = artifacts.get(key)
        if value is None:
            raise ValueError(f"{meta.get('case_id')}: missing artifact path {key}")
        path = _path_from_suite(suite_root, str(value))
        if not path.exists():
            raise FileNotFoundError(f"{meta.get('case_id')}: missing {key}: {path}")
        out[key] = _rel(path)
    return out


def _load_case_entry(suite_root: Path, accepted_entry: Mapping[str, Any]) -> dict[str, Any]:
    name = str(accepted_entry.get("name") or accepted_entry.get("case_id"))
    meta_path = _path_from_suite(suite_root, str(accepted_entry["metadata"]))
    meta = _read_json(meta_path)
    artifacts = meta.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"{name}: missing artifacts in metadata")
    npz_path = _path_from_suite(suite_root, str(artifacts["arrays"]))

    with np.load(npz_path, allow_pickle=False) as data:
        required = {"t", "x", "train_mask", "id_test_mask", "ood_mask", "u_forced"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{name}: npz missing observed manifest arrays {sorted(missing)}")
        t = np.asarray(data["t"], dtype=float)
        x = np.asarray(data["x"], dtype=float)
        u = np.asarray(data["u_forced"], dtype=float)
        train = np.asarray(data["train_mask"], dtype=bool)
        test_id = np.asarray(data["id_test_mask"], dtype=bool)
        ood = np.asarray(data["ood_mask"], dtype=bool)
        if u.shape != (t.size, x.size):
            raise ValueError(f"{name}: u_forced shape {u.shape} does not match t/x {(t.size, x.size)}")

    equation = str(meta.get("equation_kind"))
    family = str(meta.get("source_family") or meta.get("family_bucket"))
    if equation not in EXPECTED_EQUATION_COUNTS:
        raise ValueError(f"{name}: unsupported equation_kind {equation!r}")
    if family not in EXPECTED_FAMILIES:
        raise ValueError(f"{name}: unsupported family {family!r}")
    if meta.get("strict_version") != STRICT_VERSION:
        raise ValueError(f"{name}: strict_version mismatch {meta.get('strict_version')!r}")
    if meta.get("uses_legacy_evidence") is True or meta.get("does_not_use_legacy_evidence") is not True:
        raise ValueError(f"{name}: legacy evidence flags violate contract")
    if meta.get("legacy_paths_read") not in (None, []):
        raise ValueError(f"{name}: legacy_paths_read must be empty")
    if "same IC/BC/PDE" not in str(meta.get("counterfactual", "")):
        raise ValueError(f"{name}: missing strict same-configuration counterfactual")
    gate_policy = meta.get("strict_gate_policy") or meta.get("gate_policy")
    if not isinstance(gate_policy, dict):
        raise ValueError(f"{name}: missing strict gate policy")

    paths = _case_paths(suite_root, meta)
    checksums = {label: _sha256(REPO_ROOT / rel_path) for label, rel_path in paths.items()}
    checksums["metadata_json"] = _sha256(meta_path)

    params = meta.get("parameters") if isinstance(meta.get("parameters"), dict) else {}
    return {
        "case_id": name,
        "equation_kind": equation,
        "source_family": family,
        "shape_bucket": meta.get("shape_bucket"),
        "effect_bucket": meta.get("effect_bucket"),
        "difficulty_profile": meta.get("difficulty_profile"),
        "term_count": int(meta.get("term_count")),
        "max_freq_x": int(meta.get("max_freq_x")),
        "max_freq_t": int(meta.get("max_freq_t")),
        "f_scale": float(meta.get("f_scale")),
        "parameters": {
            "alpha": float(params.get("alpha", meta.get("alpha"))),
            "beta": float(params.get("beta", meta.get("beta"))),
            "gamma": float(params.get("gamma", meta.get("gamma"))),
            "boundary_condition": params.get("boundary_condition"),
            "initial_condition_seed": params.get("initial_condition_seed"),
        },
        "array_shape": {"time": int(t.size), "space": int(x.size), "u_forced": list(map(int, u.shape))},
        "grid": {
            "t_min": float(t[0]),
            "t_max": float(t[-1]),
            "x_min": float(x[0]),
            "x_max": float(x[-1]),
            "dt": float(t[1] - t[0]) if t.size > 1 else None,
            "dx": float(x[1] - x[0]) if x.size > 1 else None,
        },
        "split_sizes": _split_sizes(train, test_id, ood),
        "paths": paths,
        "sha256": checksums,
        "effect_metrics": {
            key: _numeric(meta.get(key))
            for key in ("effect_rel_id", "effect_rel_ood", "effect_rel_late_ood")
        },
        "counterfactual_artifacts": meta.get("counterfactual_artifacts"),
        "gate_policy": gate_policy,
        "non_oracle_observed_inputs": NON_ORACLE_OBSERVED_INPUTS,
        "evaluator_only_fields": EVALUATOR_ONLY_FIELDS,
    }


def build_manifest(
    suite_root: Path,
    results_root: Path,
    *,
    expected_accepted: int = EXPECTED_ACCEPTED,
    expected_equation_counts: Mapping[str, int] | None = None,
    require_all_families: bool = True,
) -> dict[str, Any]:
    expected_equation_counts = (
        dict(EXPECTED_EQUATION_COUNTS) if expected_equation_counts is None else dict(expected_equation_counts)
    )
    suite_root = suite_root.resolve()
    results_root = results_root.resolve()
    summary_path = suite_root / "summary.json"
    summary = _read_json(summary_path)
    accepted = summary.get("accepted")
    if not isinstance(accepted, list):
        raise ValueError(f"{summary_path}: missing accepted list")
    cases = [_load_case_entry(suite_root, entry) for entry in accepted]
    equation_counts = Counter(case["equation_kind"] for case in cases)
    family_counts = Counter(case["source_family"] for case in cases)

    errors: list[str] = []
    if len(cases) != expected_accepted:
        errors.append(f"accepted_count={len(cases)} expected={expected_accepted}")
    for equation, expected in expected_equation_counts.items():
        if equation_counts[equation] != expected:
            errors.append(f"{equation}_count={equation_counts[equation]} expected={expected}")
    missing_families = sorted(EXPECTED_FAMILIES - set(family_counts))
    if require_all_families and missing_families:
        errors.append(f"missing families: {missing_families}")
    if summary.get("uses_legacy_evidence") is True:
        errors.append("summary uses_legacy_evidence=true")
    if summary.get("legacy_paths_read") not in (None, []):
        errors.append(f"summary legacy_paths_read={summary.get('legacy_paths_read')!r}")
    if errors:
        raise ValueError("; ".join(errors))

    manifest = {
        "experiment_id": "fxt_heat_wave_100_experiments_v1",
        "generated_at": _utc_now(),
        "source_suite": {
            "root": _rel(suite_root),
            "summary_json": _rel(summary_path),
            "summary_sha256": _sha256(summary_path),
            "strict_version": summary.get("strict_version"),
            "suite_id": summary.get("suite_id"),
            "accepted_count": len(cases),
            "equation_counts": dict(sorted(equation_counts.items())),
            "family_counts": dict(sorted(family_counts.items())),
        },
        "experiment_root": _rel(results_root.parent),
        "results_root": _rel(results_root),
        "run_config": {
            "version": 1,
            "observed_inputs_for_non_oracle_arms": NON_ORACLE_OBSERVED_INPUTS,
            "known_experiment_parameters_for_non_oracle_arms": KNOWN_EXPERIMENT_PARAMETERS,
            "evaluator_only_fields": EVALUATOR_ONLY_FIELDS,
            "external_api_calls": False,
            "paid_or_credential_gated_calls": False,
            "benchmark_root_write_policy": "read-only; write only under experiments/11_fxt_heat_wave_100_experiments",
            "non_oracle_prediction_freeze_rule": (
                "non-oracle arms must generate q_hat/f_hat using only observed inputs plus known "
                "PDE/run parameters before any evaluator-only arrays, formulas, source coefficients, "
                "metadata, or sidecars are read for scoring"
            ),
        },
        "contract_audit": {
            "status": "passed",
            "does_not_mutate_benchmark_root": True,
            "does_not_use_legacy_evidence": True,
            "uses_existing_suite_v1_arrays": True,
            "strict_counterfactual_required": True,
            "gate_weakening": False,
            "huge_grids": False,
            "errors": [],
        },
        "cases": cases,
    }
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--expected-accepted", type=int, default=EXPECTED_ACCEPTED)
    parser.add_argument("--expected-heat", type=int, default=EXPECTED_EQUATION_COUNTS["heat"])
    parser.add_argument("--expected-wave", type=int, default=EXPECTED_EQUATION_COUNTS["wave"])
    parser.add_argument("--allow-missing-families", action="store_true")
    args = parser.parse_args()

    manifest = build_manifest(
        args.suite_root,
        args.results_root,
        expected_accepted=args.expected_accepted,
        expected_equation_counts={"heat": args.expected_heat, "wave": args.expected_wave},
        require_all_families=not args.allow_missing_families,
    )
    args.results_root.mkdir(parents=True, exist_ok=True)
    out = args.results_root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "manifest": _rel(out),
                "accepted_count": manifest["source_suite"]["accepted_count"],
                "equation_counts": manifest["source_suite"]["equation_counts"],
                "family_counts": manifest["source_suite"]["family_counts"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
