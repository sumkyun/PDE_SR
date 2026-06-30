from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.verify_fxt_heat_suite import verify_fxt_heat_suite_root


ROOT = Path(__file__).resolve().parents[1]
GENERATOR_PATH = ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "generate_strict_fxt_heat.py"


def _load_generator_module():
    spec = importlib.util.spec_from_file_location("strict_fxt_heat_generator", GENERATOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("t/x,0.0,1.0\n0.0,0.1,0.2\n", encoding="utf-8")


def _minimal_suite(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "experiments" / "09_strict_fxt_heat_benchmark"
    name = "HFXT_STRICT_SMOKE_001"
    for rel in (
        "feedback/iter001_observed_u.png",
        "feedback/iter001_previous_f_hat.png",
        "feedback/iter002_observed_u.png",
        "feedback/iter002_previous_f_hat.png",
    ):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x89PNG\r\n\x1a\n")
    _write_csv(root / "2D" / f"{name}.csv")
    _write_csv(root / "2D" / f"{name}_ood.csv")
    for split in ("train", "test_id", "test_ood"):
        _write_csv(root / "sr" / name / f"{name}_{split}.csv")
    _write_json(
        root / "sr" / name / f"{name}_boundary.json",
        {
            "problem": name,
            "derivative_source": "oracle_derivatives",
            "parameter_source": "solver_config",
        },
    )
    _write_json(
        root / "json" / f"{name}.json",
        {
            "name": name,
            "equation_kind": "heat",
            "source_type": "f(t,x)-only heat source",
            "does_not_use_legacy_evidence": True,
            "excluded_benchmarks": ["ID_01", "experiments/06_large_pde"],
            "generation": {
                "source_family": "fourier",
                "source_formula": "1.5 * sin(pi*x) * cos(2*pi*t)",
                "source_variables": ["t", "x"],
                "coefficients": {"a": 1.5},
                "alpha": 0.01,
                "beta": 0.03,
                "gamma": 0.02,
                "derivative_source": "oracle_derivatives",
                "parameter_source": "solver_config",
                "splits": {"train": {"t_max": 0.6}, "ood": {"t_min": 0.6}},
                "effect_metrics": {
                    "effect_rel_id": 0.31,
                    "effect_rel_ood": 0.33,
                    "effect_rel_late_ood": 0.27,
                    "source_solution_max_abs_corr": 0.4,
                    "source_solution_min_shape_residual": 0.7,
                },
                "numerical_diagnostics": {
                    "source_rms": 0.4,
                    "solution_rms": 0.08,
                    "solution_max_abs": 1.5,
                    "growth_ratio": 2.0,
                },
            },
        },
    )
    _write_json(
        root / "sampler_manifest.json",
        {
            "calls": [
                {
                    "iteration": 1,
                    "images": [
                        {"kind": "observed_u", "path": "feedback/iter001_observed_u.png"},
                        {"kind": "previous_f_hat", "path": "feedback/iter001_previous_f_hat.png", "blank_baseline": True},
                    ],
                },
                {
                    "iteration": 2,
                    "images": [
                        {"kind": "observed_u", "path": "feedback/iter002_observed_u.png"},
                        {"kind": "previous_f_hat", "path": "feedback/iter002_previous_f_hat.png"},
                    ],
                },
            ]
        },
    )
    _write_json(
        root / "summary.json",
        {
            "benchmark_kind": "strict f(t,x)-only heat benchmark suite",
            "equation_kind": "heat",
            "strict_version": "strict_fxt_heat_v1",
            "does_not_use_legacy_evidence": True,
            "accepted_count": 1,
            "accepted": [{"name": name, "source_family": "fourier"}],
            "rejected_count": 1,
            "rejection_reasons": {"near_constant_source": 1},
            "sampler_feedback_manifest": "sampler_manifest.json",
            "derivative_arms": [
                {
                    "name": "oracle_derivatives",
                    "allowed_inputs": ["oracle_u_t", "oracle_u_xx", "t", "x", "u"],
                    "reads_oracle_derivatives": True,
                    "reads_true_formula": False,
                    "reads_true_coefficients": False,
                    "reads_hidden_sidecars": False,
                    "uses_derivative_target": True,
                },
                {
                    "name": "raw_finite_difference",
                    "allowed_inputs": ["u", "t", "x", "finite_difference_config"],
                    "reads_oracle_derivatives": False,
                    "reads_true_formula": False,
                    "reads_true_coefficients": False,
                    "reads_hidden_sidecars": False,
                },
                {
                    "name": "smoothed_finite_difference",
                    "allowed_inputs": ["u", "t", "x", "smoothing_config", "finite_difference_config"],
                    "reads_oracle_derivatives": False,
                    "reads_true_formula": False,
                    "reads_true_coefficients": False,
                    "reads_hidden_sidecars": False,
                },
                {
                    "name": "nn_pinn_ad_surrogate",
                    "allowed_inputs": ["u", "t", "x", "harness_config", "nn_training_config"],
                    "reads_oracle_derivatives": False,
                    "reads_true_formula": False,
                    "reads_true_coefficients": False,
                    "reads_hidden_sidecars": False,
                    "uses_derivative_target": False,
                },
                {
                    "name": "joint_forward_baseline",
                    "allowed_inputs": ["u", "t", "x", "harness_config", "forward_solver_config"],
                    "reads_oracle_derivatives": False,
                    "reads_true_formula": False,
                    "reads_true_coefficients": False,
                    "reads_hidden_sidecars": False,
                    "uses_derivative_target": False,
                    "derivative_fields_emitted": False,
                },
            ],
        },
    )
    return root, name


def test_verifier_accepts_minimal_strict_fxt_heat_suite(tmp_path: Path) -> None:
    root, name = _minimal_suite(tmp_path)

    report = verify_fxt_heat_suite_root(root, min_accepted=1)

    assert report["ok"] is True
    assert report["accepted_count"] == 1
    assert report["problems"] == [name]
    assert report["legacy_evidence_used"] is False


def test_verifier_cli_smoke_accepts_new_versioned_root_suite(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_fxt_heat_suite.py"), str(root), "--min-accepted", "1"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert '"ok": true' in proc.stdout
    assert '"legacy_evidence_used": false' in proc.stdout


def test_verifier_rejects_legacy_08_root_even_with_valid_artifacts(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    legacy_root = tmp_path / "experiments" / "08_fxt_gpu_benchmark"
    legacy_root.parent.mkdir(parents=True, exist_ok=True)
    root.rename(legacy_root)

    with pytest.raises(AssertionError, match="forbidden legacy location"):
        verify_fxt_heat_suite_root(legacy_root)


def test_verifier_rejects_fx_only_formula(tmp_path: Path) -> None:
    root, name = _minimal_suite(tmp_path)
    meta_path = root / "json" / f"{name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["generation"]["source_formula"] = "sin(pi*x) + x**2"
    meta["generation"]["source_variables"] = ["x"]
    _write_json(meta_path, meta)

    with pytest.raises(AssertionError, match="depend on both t and x"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_missing_gate_diagnostics(tmp_path: Path) -> None:
    root, name = _minimal_suite(tmp_path)
    meta_path = root / "json" / f"{name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["generation"]["effect_metrics"]["effect_rel_ood"]
    _write_json(meta_path, meta)

    with pytest.raises(AssertionError, match="effect_rel_ood"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_legacy_benchmark_evidence(tmp_path: Path) -> None:
    root, name = _minimal_suite(tmp_path)
    meta_path = root / "json" / f"{name}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["generation"]["source_benchmark"] = "ID_01 legacy f(x) benchmark"
    _write_json(meta_path, meta)

    with pytest.raises(AssertionError, match="forbidden legacy evidence"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_forbidden_sampler_images(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    _write_json(
        root / "sampler_manifest.json",
        {"calls": [{"iteration": 1, "images": [{"kind": "observed_u"}, {"kind": "true_f"}]}]},
    )

    with pytest.raises(AssertionError, match="forbidden image kinds"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_sampler_calls_without_exactly_two_images(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    _write_json(
        root / "sampler_manifest.json",
        {"calls": [{"iteration": 1, "images": [{"kind": "observed_u"}]}]},
    )

    with pytest.raises(AssertionError, match="expected exactly two images"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_sampler_truth_or_derivative_content_flags(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    _write_json(
        root / "sampler_manifest.json",
        {
            "calls": [
                {
                    "iteration": 2,
                    "images": [
                        {"kind": "observed_u"},
                        {"kind": "previous_f_hat", "contains_derivative_panel": True},
                    ],
                }
            ]
        },
    )

    with pytest.raises(AssertionError, match="forbidden truth/formula/derivative content"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_raw_fd_oracle_leakage(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for arm in summary["derivative_arms"]:
        if arm["name"] == "raw_finite_difference":
            arm["allowed_inputs"].append("oracle_derivatives")
            arm["reads_oracle_derivatives"] = True
    _write_json(summary_path, summary)

    with pytest.raises(AssertionError, match="forbidden inputs|forbidden oracle"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_missing_required_g002_derivative_arm(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["derivative_arms"] = [
        arm for arm in summary["derivative_arms"] if arm["name"] != "nn_pinn_ad_surrogate"
    ]
    _write_json(summary_path, summary)

    with pytest.raises(AssertionError, match="missing required derivative arms"):
        verify_fxt_heat_suite_root(root)


def test_verifier_rejects_joint_forward_derivative_target(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for arm in summary["derivative_arms"]:
        if arm["name"] == "joint_forward_baseline":
            arm["uses_derivative_target"] = True
    _write_json(summary_path, summary)

    with pytest.raises(AssertionError, match="joint-forward baseline must not use derivative target"):
        verify_fxt_heat_suite_root(root)


def test_generator_effect_gates_are_pde_source_contribution_not_self_division() -> None:
    generator = _load_generator_module()
    case = generator._generate_case(
        generator._source_specs()[0],
        nt_train=24,
        nt_ood=12,
        nx=24,
        t_train_end=1.0,
        t_ood_end=1.45,
    )

    for key, threshold in (
        ("effect_rel_id", generator.EFFECT_ID_MIN),
        ("effect_rel_ood", generator.EFFECT_OOD_MIN),
        ("effect_rel_late_ood", generator.EFFECT_LATE_OOD_MIN),
    ):
        value = case.diagnostics[key]
        assert value >= threshold
        assert abs(value - 1.0) > 1.0e-6


def test_verifier_rejects_joint_forward_truth_inputs(tmp_path: Path) -> None:
    root, _ = _minimal_suite(tmp_path)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for arm in summary["derivative_arms"]:
        if arm["name"] == "joint_forward_baseline":
            arm["allowed_inputs"].extend(["f", "q"])
    _write_json(summary_path, summary)

    with pytest.raises(AssertionError, match="forbidden inputs"):
        verify_fxt_heat_suite_root(root)
