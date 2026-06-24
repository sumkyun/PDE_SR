from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import json as jsonlib

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "experiments" / "06_large_pde" / "large_pde_adapter.py"
DATA_06_24_ROOT = ROOT / "experiments" / "06_large_pde" / "datas" / "data_06_24"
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
sys.path.insert(0, str(RUNNER_PATH.parent))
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


def test_describe_has_no_ground_truth_leakage() -> None:
    text = adapter.create_describe()
    adapter.assert_no_prompt_leakage(text)
    assert "forcing_coefficients" not in text
    assert "Find the forcing" in text
    assert "g is the boundary-condition target" in text
    assert "1.0*u_x(t,0) + 1.0*u(t,0) = 0.0" in text


def test_fourier_baseline_recovers_dense_truth() -> None:
    result = adapter.fit_fourier_baseline(max_k=8, train_points=99)
    assert result["nmse"] < 1e-8
    assert set(result["active_harmonics"]) == {1, 2, 3, 4}
    assert result["max_abs_error"] < 1e-6


def test_llm_evaluation_compares_candidate_inside_pde() -> None:
    meta = adapter.load_metadata()
    candidate = {"terms": []}
    for key, pair in sorted(meta["forcing_coefficients"].items(), key=lambda item: int(item[0].lstrip("k"))):
        k = int(key.lstrip("k"))
        candidate["terms"].append({"basis": "sin", "k": k, "coef": pair["a"]})
        candidate["terms"].append({"basis": "cos", "k": k, "coef": pair["b"]})

    exact = runner._evaluate_llm_terms(candidate, adapter.DEFAULT_PROBLEM, str(adapter.DEFAULT_DATA_ROOT))
    wrong = runner._evaluate_llm_terms(
        {"terms": [{"basis": "sin", "k": 1, "coef": 3.0}, {"basis": "sin", "k": 2, "coef": -1.0}]},
        adapter.DEFAULT_PROBLEM,
        str(adapter.DEFAULT_DATA_ROOT),
    )

    assert exact["comparison"] == "direct_pde_ut"
    assert exact["pde_residual_max_abs"] < 1e-10
    assert wrong["pde_residual_max_abs"] > exact["pde_residual_max_abs"]


def test_llm_prompt_is_dictionary_task_with_format_example_without_truth_leakage() -> None:
    args = runner.build_parser().parse_args([
        "llm",
        "--config",
        str(ROOT / "experiments" / "06_large_pde" / "config.example.yaml"),
        "--llm-points",
        "8",
    ])
    runner.apply_config(args)
    prompt = runner._llm_prompt(args)

    assert "Return numeric coefficients" not in prompt
    assert "Prefer the sparsest accurate expression" not in prompt
    assert "coefficient-free" not in prompt
    assert "Do not assign parameter values" in prompt
    assert "historical_best_performance" in prompt
    assert "best_known_pde_residual_max_abs" in prompt
    assert "best_known_f_expression" in prompt
    assert "0.047286 * sin(1 * pi * x)" in prompt
    assert '"example"' in prompt
    assert '"Use example only to understand the JSON format."' in prompt
    assert "params[0] * np.sin(params[1] * x)" in prompt
    assert "params[0] * np.exp(params[1] * x)" in prompt
    assert "params[0] * np.power(x, params[1])" in prompt
    assert "add(...)" in prompt
    assert "mul(...)" in prompt
    assert "valid Python expression syntax" in prompt
    assert "f_allowed_building_blocks" in prompt
    for operator in ['"np.sin"', '"np.cos"', '"np.exp"', '"np.power"', '"+"', '"*"']:
        assert operator in prompt
    assert '"templates"' in prompt
    assert "candidate_dictionaries" not in prompt
    assert "family" not in prompt
    assert "parameter_grid" not in prompt
    assert "search ranges" in prompt
    assert '"samples"' not in prompt
    assert "available_data_not_in_prompt" not in prompt
    assert "u.csv" not in prompt
    assert "output_schema" not in prompt
    assert "params[0] * sin(params[1] * x)" not in prompt
    assert "mul(params[0]" not in prompt
    payload = jsonlib.loads(prompt.split("\n", 1)[1])
    assert payload["response_contract"]["json_keys"] == ["templates"]
    assert set(payload["example"]) == {"templates"}
    smoke_x = np.array([0.25, 0.5])
    smoke_params = np.ones(8)
    for template in payload["example"]["templates"]:
        values = eval(template, {"__builtins__": {}, "np": np}, {"x": smoke_x, "params": smoke_params})  # noqa: S307
        assert np.asarray(values).shape == smoke_x.shape


def test_llm_template_contract_rejects_old_dsl() -> None:
    with np.testing.assert_raises(ValueError):
        runner._assert_python_template_contract(
            {"templates": ["mul(params[0], sin(mul(params[1], x)))"]}
        )
    runner._assert_python_template_contract(
        {"templates": ["params[0] * np.sin(params[1] * x) + params[2] * np.cos(params[3] * x)"]}
    )


def test_fitted_candidate_expression_is_numpy_executable() -> None:
    candidate = runner._candidate_from_fit(
        [
            {"basis": "sin", "alpha": -1.0},
            {"basis": "cos", "k": 2},
            {"basis": "poly", "degree": 3},
            {"basis": "exp", "alpha": -2.0},
        ],
        np.array([-2.0, 0.5, 1.25, -0.75]),
        1e-12,
    )
    expression = candidate["expression"]
    assert "np.sin" in expression
    assert "np.cos" in expression
    assert "np.power" in expression
    assert "np.exp" in expression
    x = np.array([0.1, 0.2])
    values = eval(expression, {"__builtins__": {}, "np": np}, {"x": x})  # noqa: S307
    assert np.asarray(values).shape == x.shape


def test_llm_dictionary_fit_uses_llm_triggered_fourier_candidate_for_harmonics() -> None:
    proposal = {
        "templates": [
            "params[0] * np.sin(params[1] * np.pi * x)",
            "params[0] * np.cos(params[1] * np.pi * x)",
        ]
    }
    fit = runner._fit_llm_dictionaries(proposal, adapter.DEFAULT_PROBLEM, str(adapter.DEFAULT_DATA_ROOT))

    assert fit["fit_mode"] == "direct_python_expression_with_llm_triggered_fourier_candidate"
    assert fit["best"]["dictionary_variant"] == "llm_triggered_fourier_pi_basis"
    assert fit["best"]["evaluation"]["active_harmonics"] == [1, 2, 3, 4]
    assert fit["best"]["evaluation"]["pde_residual_max_abs"] < 1e-8


def test_llm_template_fit_covers_data_06_24_truth_families() -> None:
    proposals = {
        "ID_01": {"templates": ["params[0] * np.sin(params[1] * x)"]},
        "ID_02": {"templates": ["params[0] * np.exp(params[1] * x)"]},
        "ID_03": {"templates": ["params[0] * np.power(x, params[1])"]},
    }
    for problem, proposal in proposals.items():
        fit = runner._fit_llm_dictionaries(proposal, problem, str(DATA_06_24_ROOT))
        assert fit["best"]["acceptance"]["pass"] is True
        assert fit["best"]["evaluation"]["pde_residual_max_abs"] < 1e-8


def test_broad_dictionary_families_are_fit_evaluable() -> None:
    xs = np.linspace(0.001, 0.999, 32)
    with np.testing.assert_raises(RuntimeError):
        runner._dictionary_design(
            xs,
            {
                "templates": [
                    "params[0] * np.sin(params[1] * x)",
                    "params[0] * np.cos(params[1] * x)",
                    "params[0] * np.exp(params[1] * x)",
                    "params[0] * np.power(x, params[1])",
                ]
            },
        )


def test_non_pi_templates_do_not_get_implicit_fourier_prior() -> None:
    xs = np.linspace(0.001, 0.999, 32)
    with np.testing.assert_raises(RuntimeError):
        runner._dictionary_design(
            xs,
            {
                "templates": [
                    "params[0] * np.sin(params[1] * x)",
                    "params[0] * np.cos(params[1] * x)",
                ]
            },
        )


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
        "data_root: datas/data_1\n"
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
