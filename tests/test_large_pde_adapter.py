from __future__ import annotations

import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import json as jsonlib

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments" / "06_large_pde" / "large_pde_adapter.py"
DATA_06_24_ROOT = ROOT / "experiments" / "06_large_pde" / "data" / "02_validation_06_24"
DATA_FXT_ROOT = ROOT / "experiments" / "06_large_pde" / "data" / "03_validation_06_24_regenerated"
DATA_G_ROOT = ROOT / "experiments" / "06_large_pde" / "data" / "04_validation_06_24_g"
DATA_FXT_LADDER_ROOT = ROOT / "experiments" / "06_large_pde" / "data" / "05_fxt_benchmark_ladder"
sys.path.insert(0, str(MODULE_PATH.parent))
spec = importlib.util.spec_from_file_location("large_pde_adapter_test", MODULE_PATH)
assert spec is not None and spec.loader is not None
adapter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = adapter
spec.loader.exec_module(adapter)

RUNNER_PATH = ROOT / "experiments" / "06_large_pde" / "run.py"
run_spec = importlib.util.spec_from_file_location("large_pde_run_test", RUNNER_PATH)
assert run_spec is not None and run_spec.loader is not None
runner = importlib.util.module_from_spec(run_spec)
sys.modules[run_spec.name] = runner
try:
    run_spec.loader.exec_module(runner)
finally:
    sys.path.remove(str(RUNNER_PATH.parent))


def test_loads_active_metadata_and_grids() -> None:
    meta = adapter.load_metadata()
    grids = adapter.load_grids()
    assert meta["name"] == "ID_01"
    assert grids.values["u"].shape == (1001, 1001)
    assert grids.values["u_t"].shape == (1001, 1001)
    assert np.isclose(grids.xs[0], 0.0)
    assert np.isclose(grids.xs[-1], 1.0)
    assert np.all(np.isfinite(grids.values["u_xx"]))


def test_loads_data_06_24_csv_layout_and_expression_truth() -> None:
    expected = {
        "ID_01": lambda x: 2.0 * np.sin(x),
        "ID_02": lambda x: np.exp(-x),
        "ID_03": lambda x: x**2,
    }
    xs = np.linspace(0.0, 1.0, 11)
    for problem, fn in expected.items():
        grids = adapter.load_grids(problem, DATA_06_24_ROOT)
        meta = adapter.load_metadata(problem, DATA_06_24_ROOT)
        truth = adapter.eval_truth_forcing(meta, xs)
        assert grids.values["u"].shape == (101, 101)
        assert np.allclose(truth, fn(xs))
        assert adapter.grid_path("u", problem, DATA_06_24_ROOT).parts[-3:] == ("csv", problem, "u.csv")


def test_recover_forcing_residual_is_precise() -> None:
    rec = adapter.recover_forcing()
    assert float(np.max(np.abs(rec.residual))) < 1e-10
    assert np.all(np.isfinite(rec.f_hat))
    assert rec.time_variance_max < 1e-24


def test_sr_splits_contract_and_placeholder_semantics() -> None:
    splits = adapter.build_splits(train_points=99)
    for frame in (splits.train, splits.test_id, splits.dense, splits.edge):
        assert list(frame.columns) == adapter.SR_COLUMNS
        assert np.all(np.isfinite(frame.to_numpy(dtype=float)))
    assert len(splits.train) == 99
    assert splits.dense["x0"].min() > 0.0
    assert splits.dense["x0"].max() < 1.0
    assert np.allclose(splits.train["x1"].to_numpy(), splits.train["t"].to_numpy())
    assert np.allclose(splits.train["x1_t"].to_numpy(), 0.0)


def test_describe_has_no_ground_truth_or_numeric_pde_leakage() -> None:
    text = adapter.create_describe()
    adapter.assert_no_prompt_leakage(text)
    assert "forcing_coefficients" not in text
    assert "alpha*u_xx" in text
    assert "0.01" not in text
    assert "0.02" not in text
    assert "g(t) is a boundary-condition target" in text


def test_fourier_baseline_recovers_dense_truth() -> None:
    result = adapter.fit_fourier_baseline(max_k=8, train_points=99)
    assert result["nmse"] < 1e-8
    assert set(result["active_harmonics"]) == {1, 2, 3, 4}
    assert result["max_abs_error"] < 1e-6


def test_llm_prompts_are_sanitized_for_fx_and_fxt() -> None:
    args = runner.build_parser().parse_args([
        "llm",
        "--config",
        str(ROOT / "experiments" / "06_large_pde" / "config.example.yaml"),
    ])
    runner.apply_config(args)
    prompts = [runner._llm_prompt(args), runner._llm_prompt_fxt(args)]
    for prompt in prompts:
        payload = jsonlib.loads(prompt.split("\n", 1)[1])
        assert set(payload["response_shape"]) == {"templates"}
        assert payload["allowed_primitives"] == ["add", "sub", "mul", "neg", "pow", "sin", "cos", "exp"]
        assert "params[i]" in payload["symbols"]
        assert "known_pde" not in prompt
        assert "available_data_not_in_prompt" not in prompt
        assert "output_schema" not in prompt
        assert "candidate_dictionaries" not in prompt
        assert "family" not in prompt
        assert "parameter_grid" not in prompt
        assert "u.csv" not in prompt
        assert "ID_01.json" not in prompt
        assert "np.pi" not in prompt
        assert "Fourier" not in prompt
        assert "frequency" not in prompt.lower()
        assert "harmonic" not in prompt.lower()
        assert "previous-best" not in prompt
        assert "best_known" not in prompt
        assert "target_mean" not in prompt
        assert "f_data" not in prompt
        assert "f_by_time" not in prompt
        assert "f_hat" not in prompt
        assert "0.01*u_xx" not in prompt
        assert "0.02*f" not in prompt
        assert "params[0] * np.sin(params[1] * x)" not in prompt
    assert '"t"' not in prompts[0]
    assert '"t"' in prompts[1]


def test_llm_prompt_is_sanitized_for_gt_boundary_target() -> None:
    args = runner.build_parser().parse_args([
        "llm-gt",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_G_ROOT),
    ])
    prompt = runner._llm_prompt_gt(args)
    payload = jsonlib.loads(prompt.split("\n", 1)[1])
    assert set(payload["response_shape"]) == {"templates"}
    assert payload["allowed_primitives"] == ["add", "sub", "mul", "neg", "pow", "sin", "cos", "exp"]
    assert "t" in payload["symbols"]
    assert "x" not in payload["symbols"]
    forbidden = [
        "known_pde",
        "available_data_not_in_prompt",
        "output_schema",
        "candidate_dictionaries",
        "family",
        "parameter_grid",
        "u.csv",
        "u_t.csv",
        "u_x.csv",
        "u_xx.csv",
        "ID_01.json",
        "np.pi",
        "Fourier",
        "frequency",
        "harmonic",
        "previous-best",
        "best_known",
        "target_mean",
        "f_data",
        "f_by_time",
        "f_hat",
        "2 * sin(t)",
        "exp(-t)",
        "t**2",
        "0.01",
        "0.03",
    ]
    for token in forbidden:
        assert token.lower() not in prompt.lower()



def test_evolve_prompt_feedback_does_not_echo_formulas_or_templates() -> None:
    history = [
        {
            "iteration": 1,
            "templates": ["params[0] * np.sin(params[1] * x)"],
            "fitted_expression": "2 * np.sin(1 * x)",
            "target_kind": "fx",
            "direct_pde_residual_max_abs": 0.1,
            "direct_pde_residual_mean_abs": 0.01,
            "pde_ut_nmse_raw": 0.2,
            "pass": False,
            "residual_pass": False,
        }
    ]
    prompt = runner._llm_prompt_for_kind("fx", history)
    payload = jsonlib.loads(prompt.split("\n", 1)[1])
    feedback = payload["previous_attempt_feedback"][0]
    assert "templates" not in feedback
    assert "fitted_expression" not in feedback
    assert "params[0] * np.sin(params[1] * x)" not in prompt
    assert "2 * np.sin(1 * x)" not in prompt
    assert feedback["direct_pde_residual_max_abs"] == 0.1


def test_llm_fit_rejects_non_string_templates() -> None:
    with np.testing.assert_raises(ValueError):
        runner._fit_llm_dictionaries({"templates": ["params[0] * x", 123]}, "ID_01", str(DATA_06_24_ROOT), target_kind="fx")


def test_llm_and_evolve_skip_g_t_boundary_without_calling_llm(monkeypatch) -> None:
    def fail_call(*_args, **_kwargs):
        raise AssertionError("LLM should not be called for g(t) boundary data")

    monkeypatch.setattr(runner, "_call_openrouter", fail_call)
    llm_args = runner.build_parser().parse_args([
        "llm",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_G_ROOT),
    ])
    llm_payload = runner.command_llm(llm_args)
    assert llm_payload["status"] == "skipped"
    assert llm_payload["problem_class"] == "boundary_g_t"

    evolve_args = runner.build_parser().parse_args([
        "evolve",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_G_ROOT),
        "--max-iterations",
        "3",
    ])
    evolve_payload = runner.command_evolve(evolve_args)
    assert evolve_payload["status"] == "skipped"
    assert evolve_payload["iterations_run"] == 0
    assert evolve_payload["valid_fit_attempts"] == 0


def test_gt_specific_llm_path_does_not_skip_g_t_boundary(monkeypatch) -> None:
    def fake_call(_args, _prompt):
        return {"templates": ["params[0] * np.sin(params[1] * t)"]}, json.dumps({"choices": [{"message": {"content": "{}"}}]})

    monkeypatch.setattr(runner, "_call_openrouter", fake_call)
    args = runner.build_parser().parse_args([
        "llm-gt",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_G_ROOT),
    ])
    payload = runner.command_llm_gt(args)
    assert payload["target_kind"] == "gt"
    assert payload["evaluation"]["pde_residual_pass"] is True
    assert "left_boundary_residual_max_abs" in payload["evaluation"]

def test_template_contract_rejects_old_dsl_pi_constants_and_wrong_symbols() -> None:
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["mul(params[0], sin(mul(params[1], x)))"]})
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * np.sin(params[1] * np.pi * x)"]})
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * np.sin(2 * x)"]})
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * x**2"]})
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[name] * np.sin(x)"]})
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * t"]}, target_kind="fx")
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * np.sin(params[1] * x)"]}, target_kind="fxt")
    runner._assert_python_template_contract(
        {"templates": ["params[0] * np.sin(params[1] * x) + params[2] * np.cos(params[3] * x)"]}
    )
    runner._assert_python_template_contract(
        {"templates": ["params[0] * np.sin(params[1] * x) * np.exp(params[2] * t)"]},
        target_kind="fxt",
    )
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract({"templates": ["params[0] * np.sin(params[1] * x)"]}, target_kind="gt")
    runner._assert_python_template_contract({"templates": ["params[0] * np.exp(params[1] * t)"]}, target_kind="gt")


def test_llm_fit_source_has_no_implied_forcing_proxy_objective() -> None:
    source = inspect.getsource(runner._fit_one_python_template)
    forbidden = ["target_mean", "f_data", "f_by_time", "f_hat", "f_truth", "metadata_truth", "pde_parameters"]
    for token in forbidden:
        assert token not in source
    assert "_solve_pde_coefficients" in source
    assert "direct_pde_residual_with_unknown_pde_coefficients" in source


def test_fx_template_fit_uses_direct_residual_for_validation_families() -> None:
    proposals = {
        "ID_01": ({"templates": ["np.sin(params[0] * x)"]}, 0.04),
        "ID_02": ({"templates": ["np.exp(params[0] * x)"]}, 0.02),
        "ID_03": ({"templates": ["np.power(x, params[0])"]}, 0.02),
    }
    for problem, (proposal, expected_source_coeff) in proposals.items():
        fit = runner._fit_llm_dictionaries(proposal, problem, str(DATA_06_24_ROOT), target_kind="fx")
        assert fit["fit_threshold"] == runner.BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD
        assert fit["benchmark_pass_criteria"]["criteria"]["pass"] == (
            "coverage_pass and residual_pass and active_harmonics_pass"
        )
        assert fit["objective"] == "direct_pde_residual_with_unknown_pde_coefficients"
        assert fit["best"]["acceptance"] == {
            "coverage_pass": True,
            "residual_pass": True,
            "active_harmonics_pass": True,
            "pass": True,
        }
        assert fit["best"]["acceptance"]["pass"] is True
        assert fit["best"]["evaluation"]["comparison"] == "direct_pde_residual_with_unknown_pde_coefficients"
        assert fit["best"]["evaluation"]["pde_residual_max_abs"] < 1e-8
        coefs = fit["best"]["evaluation"]["pde_coefficients"]
        assert np.isclose(coefs["u_xx"], 0.01, atol=1e-10)
        assert np.isclose(coefs["u"], 0.03, atol=1e-10)
        assert np.isclose(abs(coefs["source"]), expected_source_coeff, atol=1e-10)


def test_fxt_classification_and_direct_residual_fit() -> None:
    assert runner.classify_problem("ID_01", DATA_FXT_ROOT) == "time_dependent_f_xt"
    assert runner.classify_problem("ID_01", DATA_G_ROOT) == "boundary_g_t"
    proposals = {
        "ID_01": ({"templates": ["np.sin(params[0] * x) * np.exp(params[1] * t)"]}, 0.04),
        "ID_02": ({"templates": ["np.exp(params[0] * x) * np.power(t, params[1])"]}, 0.02),
        "ID_03": ({"templates": ["np.power(x, params[0]) * np.sin(params[1] * t)"]}, 0.04),
    }
    for problem, (proposal, expected_source_coeff) in proposals.items():
        fit = runner._fit_llm_dictionaries(proposal, problem, str(DATA_FXT_ROOT), target_kind="fxt")
        assert fit["fit_threshold"] == runner.BENCHMARK_PDE_RESIDUAL_MAX_ABS_THRESHOLD
        assert fit["benchmark_pass_criteria"]["criteria"]["residual_pass"] == "pde_residual_max_abs < 1e-08"
        assert fit["best"]["acceptance"] == {
            "coverage_pass": True,
            "residual_pass": True,
            "active_harmonics_pass": True,
            "pass": True,
        }
        assert fit["best"]["acceptance"]["pass"] is True
        assert fit["best"]["evaluation"]["comparison"] == "direct_pde_residual_with_unknown_pde_coefficients"
        assert fit["best"]["evaluation"]["pde_residual_max_abs"] < 1e-8
        coefs = fit["best"]["evaluation"]["pde_coefficients"]
        assert np.isclose(coefs["u_xx"], 0.01, atol=1e-10)
        assert np.isclose(coefs["u"], 0.03, atol=1e-10)
        assert np.isclose(abs(coefs["source"]), expected_source_coeff, atol=1e-10)


def test_fxt_benchmark_ladder_verify_only_recomputes_main_style_gates() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(DATA_FXT_LADDER_ROOT / "generate_fxt_ladder.py"),
            "--verify-only",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    summary = json.loads(result.stdout)
    assert summary["accepted_count"] == 9
    assert summary["target_count"] == 9
    assert summary["underfilled"] is False
    assert summary["all_gates_verified"] is True
    assert summary["expression_quality_gate_verified"] is True
    assert summary["effect_gate_verified"] is True
    assert summary["numerics_gate_verified"] is True
    assert summary["recovery_gate_verified"] is True
    assert summary["f_u_shape_gate_verified"] is True
    assert summary["diversity_gate_verified"] is True
    assert summary["min_effect_rel_id"] >= summary["thresholds"]["effect_rel_id_min"]
    assert summary["min_effect_rel_ood"] >= summary["thresholds"]["effect_rel_ood_min"]
    assert summary["min_effect_rel_late_ood"] >= summary["thresholds"]["effect_rel_late_ood_min"]
    assert summary["max_f_u_abs_corr"] <= summary["thresholds"]["f_u_max_abs_corr_max"]
    assert summary["min_f_u_shape_residual"] >= summary["thresholds"]["f_u_min_shape_residual_min"]
    assert summary["max_diversity_similarity"] < summary["thresholds"]["diversity_max_similarity_max"]


def test_fxt_benchmark_ladder_metadata_classifies_as_source_fxt_not_boundary() -> None:
    accepted = json.loads((DATA_FXT_LADDER_ROOT / "accepted.json").read_text())
    assert [row["problem_id"] for row in accepted] == [f"ID_{index:02d}" for index in range(1, 10)]
    for row in accepted:
        assert row["gates"]["pass"] is True
        assert row["f_expr"]
        meta = adapter.load_metadata(row["problem_id"], DATA_FXT_LADDER_ROOT)
        assert "boundary_conditions" not in meta
        assert "left_forcing" not in meta
        assert runner.classify_problem(row["problem_id"], DATA_FXT_LADDER_ROOT) == "time_dependent_f_xt"


def test_control_fit_skips_g_t_boundary_data() -> None:
    args = runner.build_parser().parse_args([
        "control-fit",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_G_ROOT),
    ])
    payload = runner.command_control_fit(args)
    assert payload["status"] == "skipped"
    assert payload["problem_class"] == "boundary_g_t"


def test_gt_control_fit_recovers_boundary_trace_and_pde_coefficients() -> None:
    for problem in ["ID_01", "ID_02", "ID_03"]:
        args = runner.build_parser().parse_args([
            "control-fit-gt",
            "--problem",
            problem,
            "--data-root",
            str(DATA_G_ROOT),
        ])
        payload = runner.command_control_fit_gt(args)
        assert payload["status"] == "fit"
        assert payload["target_kind"] == "gt"
        assert payload["evaluation"]["pde_residual_max_abs"] < 1e-8
        assert payload["evaluation"]["left_boundary_residual_max_abs"] < 2e-2
        assert payload["evaluation"]["pass"] is True
        coefs = payload["evaluation"]["pde_coefficients"]
        assert np.isclose(coefs["alpha"], 0.01, atol=1e-10)
        assert np.isclose(coefs["beta"], 0.03, atol=1e-10)
        assert payload["candidate"]["expression"]


def test_load_dataframes_uses_canonical_third_split_name() -> None:
    train, test_id, test_ood = adapter.load_dataframes()
    assert list(train.columns) == adapter.SR_COLUMNS
    assert list(test_id.columns) == adapter.SR_COLUMNS
    assert list(test_ood.columns) == adapter.SR_COLUMNS
    assert len(test_ood) == 999


def test_runner_config_and_smoke_gate_without_credentials(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("KEY", raising=False)
    monkeypatch.setattr(runner, "load_dotenv_keys", lambda: None)
    args = runner.build_parser().parse_args([
        "smoke-gate",
        "--config",
        str(ROOT / "experiments" / "06_large_pde" / "config.example.yaml"),
    ])
    runner.apply_config(args)
    assert args.problem == "ID_01"
    assert args.train_points == 99
    assert args.max_k == 8
    payload = runner.command_smoke_gate(args)
    assert payload["status"] == "credential_blocked"
    assert payload["leakage_check"] == "pass"


def test_evolve_command_defaults_to_fifty_iterations() -> None:
    args = runner.build_parser().parse_args([
        "evolve",
        "--problem",
        "ID_01",
        "--data-root",
        str(DATA_06_24_ROOT),
    ])
    assert args.max_iterations == 50
    assert args.command == "evolve"


def test_report_payload_schema() -> None:
    base = ROOT / "experiments" / "06_large_pde" / "outputs" / "reports"
    if not (base / "ID_01_all_summary.json").exists():
        args = runner.build_parser().parse_args(["all", "--config", str(ROOT / "experiments" / "06_large_pde" / "config.example.yaml")])
        runner.apply_config(args)
        runner.command_all(args)
    payload = json.loads((base / "ID_01_all_summary.json").read_text())
    assert payload["prepare"]["leakage_check"] == "pass"
    assert payload["baseline"]["nmse"] < 1e-8
    assert payload["smoke_gate"]["status"] in {"ready", "credential_blocked"}


def test_prepare_respects_configured_train_points(tmp_path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "problem: ID_01\n"
        "data_root: data/01_high_resolution_id01\n"
        "adapter:\n"
        "  train_points: 16\n"
        "baseline:\n"
        "  max_k: 8\n"
    )
    args = runner.build_parser().parse_args(["prepare", "--config", str(config)])
    runner.apply_config(args)
    payload = runner.command_prepare(args)
    assert payload["splits"]["train"] == 16


def test_runner_smoke_gate_loads_key_alias(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("KEY=test-secret-value\n")
    runner.load_dotenv_keys(env_file)
    assert runner.os.environ.get("KEY") == "test-secret-value"
