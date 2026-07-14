import csv
import dataclasses
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/11_fxt_heat_wave_100_experiments/results_v1"
RUNNER = ROOT / "experiments/11_fxt_heat_wave_100_experiments/run_local_experiments.py"
MANIFEST_BUILDER = ROOT / "experiments/11_fxt_heat_wave_100_experiments/build_manifest.py"
REPORT_BUILDER = ROOT / "experiments/11_fxt_heat_wave_100_experiments/make_report.py"
GENERATOR = ROOT / "experiments/10_strict_fxt_heat_wave_100_benchmark/generate_strict_fxt_heat_wave_100.py"


def _read_json(path: Path):
    with path.open(encoding="utf-8") as fp:
        return json.load(fp)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_runner_module():
    return _load_module("run_local_experiments_test_module", RUNNER)


def test_manifest_covers_all_100_cases_and_preserves_contract():
    manifest = _read_json(RESULTS / "manifest.json")

    assert manifest["source_suite"]["accepted_count"] == 100
    assert manifest["source_suite"]["equation_counts"] == {"heat": 50, "wave": 50}
    assert manifest["source_suite"]["family_counts"] == {
        "fourier": 26,
        "localized": 24,
        "mixed": 24,
        "polynomial": 26,
    }
    assert len(manifest["cases"]) == 100
    assert manifest["contract_audit"] == {
        "does_not_mutate_benchmark_root": True,
        "does_not_use_legacy_evidence": True,
        "errors": [],
        "gate_weakening": False,
        "huge_grids": False,
        "status": "passed",
        "strict_counterfactual_required": True,
        "uses_existing_suite_v1_arrays": True,
    }
    assert manifest["run_config"]["external_api_calls"] is False
    assert manifest["run_config"]["paid_or_credential_gated_calls"] is False

    ids = [case["case_id"] for case in manifest["cases"]]
    assert len(ids) == len(set(ids)) == 100
    assert Counter(case["equation_kind"] for case in manifest["cases"]) == {"heat": 50, "wave": 50}
    for case in manifest["cases"]:
        assert case["split_sizes"] == {"full": 65, "ood": 24, "test_id": 12, "train": 29}
        assert case["array_shape"] == {"space": 49, "time": 65, "u_forced": [65, 49]}
        assert case["counterfactual_artifacts"]["forced_array"] == "npz:u_forced"
        assert case["counterfactual_artifacts"]["zero_forcing_array"] == "npz:u_zero"
        for rel_path in case["paths"].values():
            assert (ROOT / rel_path).exists()


def test_all_required_arms_have_all_case_split_metrics():
    summary = _read_json(RESULTS / "summary.json")
    expected_arms = {
        "zero_source_baseline",
        "counterfactual_difference_upper_bound",
        "oracle_derivatives_upper_bound",
        "raw_finite_difference",
        "smoothed_finite_difference",
        "generic_library_ridge",
        "oracle_library_upper_bound",
    }

    assert summary["ok"] is True
    assert summary["case_count"] == 100
    assert summary["full_case_count"] == 100
    assert summary["arm_count"] == 7
    assert summary["metrics_rows"] == 100 * 7 * 4
    assert set(summary["arms"]) == expected_arms
    assert all(count == 100 for count in summary["arms"].values())

    with (RESULTS / "metrics/per_case_arm_metrics.csv").open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 100 * 7 * 4

    by_case_arm = defaultdict(set)
    for row in rows:
        by_case_arm[(row["case_id"], row["arm"])].add(row["split"])
        assert row["arm"] in expected_arms
        assert row["split"] in {"full", "train", "test_id", "ood"}
        assert row["q_nmse"]
        assert row["f_nmse"]
    assert len(by_case_arm) == 100 * 7
    assert all(splits == {"full", "train", "test_id", "ood"} for splits in by_case_arm.values())


def test_leakage_audit_and_external_boundary_are_explicit():
    audit = _read_json(RESULTS / "leakage_audit.json")
    external = _read_json(RESULTS / "external_dry_run_manifest.json")

    assert audit["status"] == "passed"
    assert audit["prediction_boundary"]["non_oracle_truth_loaded_before_prediction"] is False
    assert audit["case_count"] == 100
    assert len(audit["per_case"]) == 100

    deployable = {
        "zero_source_baseline",
        "raw_finite_difference",
        "smoothed_finite_difference",
        "generic_library_ridge",
    }
    for case in audit["per_case"]:
        assert case["non_oracle_truth_loaded_before_prediction"] is False
        for arm in case["arms"]:
            if arm["arm"] in deployable:
                assert arm["leakage_status"] == "passed"
                assert arm["evaluator_only_inputs"] == []
                assert arm["prediction_phase_evaluator_only_access"] is False

    assert external["status"] == "dry_run_only"
    assert external["external_api_calls_executed"] is False
    assert external["paid_or_credential_gated_calls_executed"] is False
    assert external["candidate_scripts"]
    assert all(item["status"] == "not_run" for item in external["candidate_scripts"])


def test_prediction_case_exposes_only_allowed_non_oracle_fields():
    module = _load_runner_module()
    manifest = _read_json(RESULTS / "manifest.json")
    prediction_case = module._load_observed(manifest["cases"][0])
    exposed = {field.name for field in dataclasses.fields(prediction_case)}
    allowed = {
        "equation_kind",
        "alpha",
        "beta",
        "gamma",
        "t",
        "x",
        "u",
        "train_mask",
        "id_test_mask",
        "ood_mask",
    }
    forbidden = {
        "case_id",
        "source_family",
        "term_count",
        "manifest_case",
        "paths",
        "source_formula",
        "coefficients",
        "f",
        "q",
        "u_zero",
        "oracle_u_xx",
        "oracle_time_operator",
        "oracle_u_t",
        "metadata",
    }

    assert exposed == allowed
    assert not (exposed & forbidden)


def test_report_exists_and_labels_oracle_vs_deployable_arms():
    report = (RESULTS / "REPORT.md").read_text(encoding="utf-8")
    assert "Cases run: `100` / `100`" in report
    assert "Metric rows: `2800`" in report
    assert "deployable non-oracle" in report
    assert "oracle upper-bound" in report
    assert "External/API calls: `false`" in report


def test_source_exercising_smoke_generation_verifier_runner_and_report(tmp_path):
    generator = _load_module("strict_fxt_heat_wave_generator_smoke", GENERATOR)
    build_manifest = _load_module("fxt_hw_manifest_builder_smoke", MANIFEST_BUILDER)
    runner = _load_runner_module()
    make_report = _load_module("fxt_hw_report_builder_smoke", REPORT_BUILDER)

    suite_root = tmp_path / "suite_smoke"
    results_root = tmp_path / "results_smoke"
    generated = generator.generate_suite(
        suite_root,
        target_count=4,
        heat_target=2,
        wave_target=2,
        max_candidates_per_equation=80,
    )
    assert generated["accepted_count"] == 4
    assert generated["heat_count"] == 2
    assert generated["wave_count"] == 2

    verifier = _load_module("strict_fxt_heat_wave_verifier_smoke", ROOT / "scripts/verify_strict_fxt_heat_wave_suite.py")
    verified = verifier.verify_suite(suite_root, min_accepted=4, require_heat=2, require_wave=2)
    assert verified["ok"] is True

    manifest = build_manifest.build_manifest(
        suite_root,
        results_root,
        expected_accepted=4,
        expected_equation_counts={"heat": 2, "wave": 2},
        require_all_families=False,
    )
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    summary = runner.run(results_root, suite_root)
    assert summary["case_count"] == 4
    assert summary["arm_count"] == 7
    assert summary["metrics_rows"] == 4 * 7 * 4
    assert summary["leakage_audit"]["status"] == "passed"

    outputs = make_report.build_report(results_root)
    assert (ROOT / outputs["report"]).exists() or (results_root / "REPORT.md").exists()
    external = _read_json(results_root / "external_dry_run_manifest.json")
    assert external["external_api_calls_executed"] is False
