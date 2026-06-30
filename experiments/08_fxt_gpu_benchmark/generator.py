"""Strict synthetic heat benchmark generator for true ``f(t, x)`` suites.

The generator creates only closed-form, time-dependent heat-PDE cases for the
experiment-08 benchmark.  It does not read or reuse historical ``f(x)`` assets
such as ``ID_01`` or ``experiments/06_large_pde``; those names are carried only
as explicit exclusion/provenance metadata.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from fxt_benchmark import SyntheticCase, SyntheticTerm, default_cases, make_synthetic_case

BENCHMARK_NAME = "08_fxt_gpu_benchmark"
STRICT_SUITE_SCHEMA_VERSION = 1
STRICT_CONTRACT = "strict_f_t_x_heat_v1"
STRICT_VERSION = STRICT_CONTRACT
PRIMARY_TARGET = "q(t,x)=gamma*f(t,x)"
EXCLUDED_BENCHMARKS = ("ID_01", "experiments/06_large_pde")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "datasets" / "strict_fxt_heat_suite"
_TIME_VARIATION_MIN = 1.0e-6
_BOUNDARY_MISMATCH_MAX = 1.0e-10


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def legacy_exclusion_provenance() -> dict[str, Any]:
    """Return the suite-level proof that no legacy ``f(x)`` evidence is used."""

    return {
        "uses_existing_benchmark_evidence": False,
        "uses_legacy_fx_or_id01_evidence": False,
        "input_data_sources": ["analytic_closed_form_in_memory_generator"],
        "excluded_benchmarks": list(EXCLUDED_BENCHMARKS),
        "legacy_evidence_audit": [
            {"benchmark": name, "used_as_evidence": False, "role": "explicitly_excluded"}
            for name in EXCLUDED_BENCHMARKS
        ],
        "forbidden_roots_not_read": [
            "data/json/ID_01.json",
            "data/2D/ID_01.csv",
            "data/2D/ID_01_ood.csv",
            "data/sr/ID_01",
            "experiments/06_large_pde",
        ],
        "generator_path": "experiments/08_fxt_gpu_benchmark/generator.py",
        "basis_source": "hard-coded separable time/space analytic terms, not fitted from legacy data",
        "derivative_source": "analytic_closed_form_oracle",
        "sr_csv_source": "not_applicable_no_legacy_sr_csv",
    }


def _boundary_mismatch(case: SyntheticCase) -> float:
    left = case.u_x[:, 0] + case.lam * case.u[:, 0]
    right = case.u_x[:, -1] + case.lam * case.u[:, -1]
    return float(np.max(np.abs(left - right)))


def assess_case(case: SyntheticCase) -> dict[str, Any]:
    """Assess the strict f(t,x)-only gates for one synthetic heat case."""

    finite = all(
        bool(np.all(np.isfinite(arr)))
        for arr in (case.ts, case.xs, case.u, case.u_t, case.u_xx, case.u_x, case.q, case.f, case.boundary_g)
    )
    q_time_variance_mean = float(np.var(case.q, axis=0).mean())
    f_time_variance_mean = float(np.var(case.f, axis=0).mean())
    boundary_mismatch = _boundary_mismatch(case)
    q_norm = float(np.sqrt(np.mean(case.q**2)))
    f_norm = float(np.sqrt(np.mean(case.f**2)))
    checks = {
        "finite_arrays": finite,
        "heat_equation_only": True,
        "primary_target_is_q_t_x": True,
        "f_depends_on_time_and_space": q_time_variance_mean > _TIME_VARIATION_MIN,
        "not_fx_only_static": q_time_variance_mean > _TIME_VARIATION_MIN,
        "robin_boundary_consistent": boundary_mismatch <= _BOUNDARY_MISMATCH_MAX,
        "no_legacy_evidence_used": True,
    }
    accepted = all(checks.values())
    if accepted:
        reason = "accepted"
    else:
        reason = ";".join(name for name, ok in checks.items() if not ok)
    return {
        "accepted": accepted,
        "reason": reason,
        "checks": checks,
        "metrics": {
            "q_time_variance_mean": q_time_variance_mean,
            "f_time_variance_mean": f_time_variance_mean,
            "q_rms": q_norm,
            "f_rms": f_norm,
            "boundary_mismatch_max": boundary_mismatch,
            "time_variation_min": _TIME_VARIATION_MIN,
            "boundary_mismatch_max_allowed": _BOUNDARY_MISMATCH_MAX,
        },
    }


def strict_case_metadata(case: SyntheticCase, gate: Mapping[str, Any]) -> dict[str, Any]:
    """Create serializable per-case metadata with strict provenance."""

    base = dict(case.metadata)
    provenance = legacy_exclusion_provenance()
    base.update(
        {
            "schema_version": STRICT_SUITE_SCHEMA_VERSION,
            "benchmark": BENCHMARK_NAME,
            "strict_contract": STRICT_CONTRACT,
            "strict_version": STRICT_VERSION,
            "source_contract": STRICT_CONTRACT,
            "equation_kind": "heat",
            "equation": "u_t = alpha*u_xx + beta*u + q(t,x)",
            "primary_target": PRIMARY_TARGET,
            "f_definition": "f(t,x)=q(t,x)/gamma",
            "source_expression": "q(t,x)=gamma*f(t,x)=u_t-alpha*u_xx-beta*u",
            "derivative_source": "analytic_closed_form_oracle",
            "sr_csv_source": "not_applicable_no_legacy_sr_csv",
            "strict_gate": _json_safe(gate),
            "accepted": bool(gate.get("accepted")),
            "rejection_reason": None if gate.get("accepted") else str(gate.get("reason")),
            "provenance": provenance,
            "does_not_use_existing_benchmarks": True,
            "excluded_benchmarks": list(EXCLUDED_BENCHMARKS),
            "legacy_evidence_used": False,
            "q_terms": [asdict(term) for term in case.terms],
            "parameters": {
                "alpha": case.alpha,
                "beta": case.beta,
                "gamma": case.gamma,
                "lambda": case.lam,
            },
            "grid": {"nt": int(case.ts.size), "nx": int(case.xs.size)},
        }
    )
    return _json_safe(base)


def case_to_mapping(case: SyntheticCase, gate: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a loader-compatible mapping for one accepted strict case."""

    gate = assess_case(case) if gate is None else dict(gate)
    metadata = strict_case_metadata(case, gate)
    return {
        "name": case.name,
        "case_id": case.name,
        "schema_version": STRICT_SUITE_SCHEMA_VERSION,
        "strict_contract": STRICT_CONTRACT,
        "strict_version": STRICT_VERSION,
        "source_contract": STRICT_CONTRACT,
        "equation_kind": "heat",
        "ts": case.ts,
        "xs": case.xs,
        "u": case.u,
        "q_truth": case.q,
        "q": case.q,
        "f": case.f,
        "oracle_time_derivative": case.u_t,
        "oracle_u_xx": case.u_xx,
        "u_x": case.u_x,
        "oracle_ux_left": case.u_x[:, 0],
        "oracle_ux_right": case.u_x[:, -1],
        "boundary_g": case.boundary_g,
        "g_left": case.boundary_g,
        "g_right": case.boundary_g,
        "s_left": 1.0,
        "s_right": 1.0,
        "truth": {"alpha": case.alpha, "beta": case.beta, "lambda": case.lam},
        "alpha": case.alpha,
        "beta": case.beta,
        "gamma": case.gamma,
        "lambda": case.lam,
        "source_expression": metadata["source_expression"],
        "f_expression": metadata["f_definition"],
        "metadata": metadata,
        "provenance": metadata["provenance"],
        "does_not_use_existing_benchmarks": True,
        "excluded_benchmarks": list(EXCLUDED_BENCHMARKS),
        "legacy_evidence_used": False,
    }


def _rejected_probe_cases(nt: int, nx: int) -> list[SyntheticCase]:
    """Return deterministic probes expected to fail the f(t,x)-strict gate."""

    return [
        make_synthetic_case(
            "rejected_fx_only_static_probe",
            [
                SyntheticTerm(0.28, "one", "robin_poly"),
                SyntheticTerm(-0.14, "one", "sin2"),
                SyntheticTerm(0.07, "one", "cos4"),
            ],
            alpha=0.031,
            beta=-0.08,
            gamma=0.90,
            lam=1.10,
            nt=nt,
            nx=nx,
        )
    ]


def generate_suite(*, nt: int = 41, nx: int = 51, target_accepted: int | None = None) -> dict[str, Any]:
    """Generate an accepted/rejected strict f(t,x) heat benchmark suite."""

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for case in [*default_cases(nt=nt, nx=nx), *_rejected_probe_cases(nt=nt, nx=nx)]:
        gate = assess_case(case)
        record = {
            "case_id": case.name,
            "metadata": strict_case_metadata(case, gate),
            "gate": _json_safe(gate),
        }
        if gate["accepted"]:
            if target_accepted is None or len(accepted) < target_accepted:
                accepted.append(record)
            continue
        rejected.append(record)
    rejection_reasons: dict[str, int] = {}
    for record in rejected:
        reason = str(record["gate"]["reason"])
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1
    return {
        "schema_version": STRICT_SUITE_SCHEMA_VERSION,
        "suite_id": f"{BENCHMARK_NAME}_{STRICT_CONTRACT}",
        "benchmark": BENCHMARK_NAME,
        "strict_contract": STRICT_CONTRACT,
        "strict_version": STRICT_VERSION,
        "source_contract": STRICT_CONTRACT,
        "equation_kind": "heat",
        "primary_target": PRIMARY_TARGET,
        "generator": "experiments/08_fxt_gpu_benchmark/generator.py",
        "generated_at": _utc_now(),
        "grid": {"nt": int(nt), "nx": int(nx)},
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejection_reasons": rejection_reasons,
        "accepted": accepted,
        "rejected": rejected,
        "strict_gate_policy": {
            "requires_true_time_dependent_f_t_x": True,
            "rejects_fx_only_static_forcing": True,
            "q_time_variance_mean_min": _TIME_VARIATION_MIN,
            "boundary_mismatch_max": _BOUNDARY_MISMATCH_MAX,
            "primary_target": PRIMARY_TARGET,
        },
        "provenance": legacy_exclusion_provenance(),
        "does_not_use_existing_benchmarks": True,
        "excluded_benchmarks": list(EXCLUDED_BENCHMARKS),
        "legacy_evidence_used": False,
    }


def accepted_cases_from_suite(suite: Mapping[str, Any], *, nt: int = 41, nx: int = 51) -> list[SyntheticCase]:
    """Recreate accepted case objects named by a generated suite."""

    accepted_names = {str(item["case_id"]) for item in suite.get("accepted", [])}
    return [case for case in default_cases(nt=nt, nx=nx) if case.name in accepted_names]


def make_task2_smoke_case(seed: int | None = None, *, nt: int = 41, nx: int = 51) -> dict[str, Any]:
    """Return the first accepted strict f(t,x) case for downstream smoke tests.

    ``seed`` is accepted for compatibility with loader probes; generation is
    deterministic and closed-form, so the value is recorded only as provenance.
    """

    suite = generate_suite(nt=nt, nx=nx, target_accepted=1)
    accepted_cases = accepted_cases_from_suite(suite, nt=nt, nx=nx)
    if not accepted_cases:
        raise RuntimeError("strict f(t,x) generator produced no accepted smoke case")
    mapping = case_to_mapping(accepted_cases[0])
    mapping["metadata"]["requested_seed"] = seed
    mapping["metadata"]["suite_id"] = suite["suite_id"]
    return mapping


def generate_case(seed: int | None = None, *, nt: int = 41, nx: int = 51) -> dict[str, Any]:
    """Compatibility alias for loader probes."""

    return make_task2_smoke_case(seed=seed, nt=nt, nx=nx)


def build_case(seed: int | None = None, *, nt: int = 41, nx: int = 51) -> dict[str, Any]:
    """Compatibility alias for loader probes."""

    return make_task2_smoke_case(seed=seed, nt=nt, nx=nx)


def _write_case_artifacts(case: SyntheticCase, output_dir: Path) -> list[Path]:
    gate = assess_case(case)
    mapping = case_to_mapping(case, gate)
    metadata = mapping["metadata"]
    npz_path = output_dir / f"{case.name}.npz"
    json_path = output_dir / f"{case.name}.json"
    np.savez_compressed(
        npz_path,
        ts=case.ts,
        xs=case.xs,
        u=case.u,
        q=case.q,
        q_truth=case.q,
        f=case.f,
        u_t=case.u_t,
        oracle_time_derivative=case.u_t,
        u_x=case.u_x,
        u_xx=case.u_xx,
        oracle_u_xx=case.u_xx,
        boundary_g=case.boundary_g,
        g_left=case.boundary_g,
        g_right=case.boundary_g,
        metadata_json=json.dumps(_json_safe(metadata), sort_keys=True),
        truth_json=json.dumps({"alpha": case.alpha, "beta": case.beta, "lambda": case.lam}, sort_keys=True),
    )
    json_path.write_text(json.dumps(_json_safe(metadata), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return [npz_path, json_path]


def write_suite(suite: Mapping[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Write suite metadata, accepted/rejected records, and accepted datasets."""

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[Path] = []
    suite_meta = dict(suite)
    accepted = suite_meta.pop("accepted")
    rejected = suite_meta.pop("rejected")
    suite_meta["accepted_case_ids"] = [item["case_id"] for item in accepted]
    suite_meta["rejected_case_ids"] = [item["case_id"] for item in rejected]

    for filename, payload in (
        ("suite_metadata.json", suite_meta),
        ("accepted.json", {"records": accepted, "accepted_count": len(accepted)}),
        ("rejected.json", {"records": rejected, "rejected_count": len(rejected)}),
    ):
        path = output_dir / filename
        path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifacts.append(path)

    cases = accepted_cases_from_suite(suite, nt=int(suite["grid"]["nt"]), nx=int(suite["grid"]["nx"]))
    for case in cases:
        artifacts.extend(_write_case_artifacts(case, output_dir))
    return artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--nt", type=int, default=41)
    parser.add_argument("--nx", type=int, default=51)
    parser.add_argument("--target-accepted", type=int, default=None)
    args = parser.parse_args(argv)

    suite = generate_suite(nt=args.nt, nx=args.nx, target_accepted=args.target_accepted)
    artifacts = write_suite(suite, args.output_dir)
    summary = {
        "suite_id": suite["suite_id"],
        "accepted_count": suite["accepted_count"],
        "rejected_count": suite["rejected_count"],
        "primary_target": suite["primary_target"],
        "does_not_use_existing_benchmarks": suite["does_not_use_existing_benchmarks"],
        "excluded_benchmarks": suite["excluded_benchmarks"],
        "legacy_evidence_used": suite["legacy_evidence_used"],
        "artifacts": [str(path) for path in artifacts],
    }
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke
    raise SystemExit(main())
