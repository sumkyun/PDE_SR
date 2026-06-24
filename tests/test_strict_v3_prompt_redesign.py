import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd

from tests.experiment_imports import strict_v2, strict_v3

runner = strict_v3.heat_llm_top_effect_runner
pilot = strict_v2.iterative_sr_pilot
from evolution import build_attempt_evidence_prompt
from prompt import make_sampler_ODE_prompt
from utils import code_to_equation, params_rhs_to_function_code, terms_to_function_code, validate_params_rhs_expression
from with_structured_output import create_function_output_class


PROBLEM = "HSTRICTV3D_GSTEPSMIX_0071"
ROOT = Path("data/benchmarks/strict_v3_diverse_300x2")


class StrictV3PromptRedesignTests(unittest.TestCase):
    def test_describe_and_sampler_prompt_do_not_leak_hidden_metadata_or_truth(self):
        meta = runner.adapter.load_problem_meta(PROBLEM, ROOT)
        true_expr = meta["f"]["python"]

        describe = runner.create_strict_v3_describe(PROBLEM, ROOT)
        prompt = runner.strict_v3_sampler_prompt(
            describe,
            previous_attempt_str="### HYPOTHESIS FEEDBACK FOR NEXT SAMPLER\nTry a smooth transition only if residual evidence supports it.",
            variant="observable_v1",
            candidate_count=5,
            max_params=7,
        )

        combined = f"{describe}\n{prompt}"
        self.assertEqual(runner.prompt_has_leakage(combined, problem=PROBLEM, true_expr=true_expr), [])
        self.assertIn("candidate family", runner.prompt_has_leakage("candidate family"))
        self.assertIn("grammar bucket", runner.prompt_has_leakage("grammar bucket"))
        self.assertIn("shape bucket", runner.prompt_has_leakage("shape bucket"))
        self.assertNotIn(PROBLEM, combined)
        self.assertNotIn(true_expr, combined)
        for forbidden in [
            "candidate_family",
            "forcing family hint",
            "diversity buckets",
            "grammar_bucket",
            "shape_bucket",
        ]:
            self.assertNotIn(forbidden, combined.lower())
        self.assertIn("RHS Expression Format", combined)
        self.assertIn("Discovery target: find f(x0) itself, not gamma*f(x0)", combined)
        self.assertIn("gamma=0.02 is applied by the evaluator/solver automatically", combined)
        self.assertIn("g is one unknown scalar boundary constant", combined)
        self.assertIn("The LLM must not propose a g expression", combined)
        self.assertIn("Initial condition: fixed by the provided trajectory at t=0", combined)
        self.assertIn("Use fitted g values shown in Best/Previous attempts", combined)
        self.assertIn("params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))", combined)
        self.assertIn("Allowed mathematical symbols and primitives", combined)
        self.assertIn("np.sin, np.cos, np.exp, np.tanh", combined)
        self.assertNotIn("gaussian", combined.lower())
        self.assertNotIn("fourier", combined.lower())
        self.assertNotIn("rbf", combined.lower())
        self.assertNotIn("wave packet", combined.lower())
        self.assertIn("Multiplicative structures are allowed", combined)
        self.assertIn("params[0]*np.sin(params[1]*np.pi*x0)", combined)
        self.assertIn("params[0]*np.exp(-((x0-params[1])/params[2])**2)", combined)
        self.assertIn("params[0]*(np.exp(-((x0-0.5)/0.1)**2) + x0**2)", combined)
        self.assertIn("Incorrect product", combined)
        self.assertIn("params[0]*env*(params[1]*np.sin(8*np.pi*x0) + params[2]*np.cos(8*np.pi*x0))", combined)
        self.assertIn("Correct product split", combined)
        self.assertIn("Candidate diversity allocation", combined)
        self.assertIn("Correct two-step terrace", combined)
        self.assertIn("Correct tanh step pair", combined)
        self.assertIn("multi-smooth-step / two-step terrace candidate", combined)
        self.assertIn("asymmetric two-step candidate", combined)
        self.assertIn("1/(1 + np.exp(-30*(x0-0.35)))", combined)
        self.assertIn("np.tanh(30*(x0-0.35))", combined)
        self.assertIn("include at least one multiplicative product candidate", combined)
        self.assertIn("x0*(1-x0)*np.sin(2*np.pi*x0)", combined)
        self.assertIn("Propose exactly 5 candidate RHS expressions", combined)
        self.assertIn("Use at most 7 trainable placeholders", combined)
        for leaked_true_value in [
            "0.524627",
            "0.614915",
            "44.765202",
            "38.422173",
            "-1.152837",
            "0.513247",
            "4.827052",
        ]:
            self.assertNotIn(leaked_true_value, combined)
        self.assertNotIn("WITHOUT coefficients", combined)
        self.assertNotIn("system automatically attaches", combined)
        self.assertNotIn("import numpy as np", combined)
        self.assertNotIn('"term"', combined)
        self.assertIn("HYPOTHESIS FEEDBACK FOR NEXT SAMPLER", combined)
        self.assertNotIn(str(meta["parameters"]["g_left"]), describe)

    def test_rhs_expression_schema_and_validator_accept_params_placeholders(self):
        FunctionOutput = create_function_output_class(
            dim=2,
            num_equations=1,
            max_params=4,
            field_names=["f"],
            output_mode="rhs_expression",
        )
        parsed = FunctionOutput.model_validate(
            {
                "ode_pairs": [
                    {
                        "f": {
                            "expression": "params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))",
                            "reasoning": "whole function",
                        },
                        "pair_reasoning": "candidate",
                    }
                ]
            }
        ).model_dump()
        expr = parsed["ode_pairs"][0]["f"]["expression"]
        ok, error, normalized = validate_params_rhs_expression(
            expr,
            "f",
            dim=2,
            max_params=4,
            allowed_vars=["x0"],
        )
        self.assertTrue(ok, error)
        code, n_params = params_rhs_to_function_code(
            normalized,
            "x0_t",
            dim=2,
            max_params=4,
            allowed_vars=["x0"],
        )
        self.assertEqual(n_params, 2)
        self.assertIn("def x0_t(x0, x1, params):", code)
        self.assertIn("return params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))", code)

    def test_rhs_expression_validator_rejects_missing_params_and_invalid_symbols(self):
        bad_cases = [
            "x0 + np.tanh(20*(x0-0.5))",
            "params[0]*(x1)",
            "params[1]*(x0)",
            "params[0]*(x0) + 0.5",
            "def f(x0, params): return params[0]*(x0)",
            "params[0]*(random(x0))",
            "np",
            "params",
            "params + params[0]*(x0)",
            "params[0]*np.sin(params[1]*np.pi*x0)",
            "params[0]*np.exp(-((x0-params[1])/params[2])**2)",
            "params[0]*(x0) + params[1]*(x0*params[2])",
            "params[0]*(np.exp(-((x0-0.5)/0.1)**2) + x0**2)",
            "params[0]*np.exp(-((x0-0.35)/0.12)**2)*(params[1]*np.sin(8*np.pi*x0) + params[2]*np.cos(8*np.pi*x0))",
        ]
        for expr in bad_cases:
            ok, _, _ = validate_params_rhs_expression(
                expr,
                "f",
                dim=2,
                max_params=4,
                allowed_vars=["x0"],
            )
            self.assertFalse(ok, expr)

    def test_rhs_expression_validator_accepts_fixed_shape_localized_wave_packet(self):
        expr = "params[0]*(np.exp(-((x0-0.35)/0.12)**2)*(x0-0.35)**2*np.sin(7*np.pi*x0))"
        ok, error, normalized = validate_params_rhs_expression(
            expr,
            "f",
            dim=2,
            max_params=4,
            allowed_vars=["x0"],
        )
        self.assertTrue(ok, error)
        self.assertEqual(normalized, expr)

    def test_structured_output_enforces_exact_candidate_count(self):
        FunctionOutput = create_function_output_class(
            dim=2,
            num_equations=2,
            max_params=4,
            field_names=["f"],
            output_mode="rhs_expression",
        )
        candidate = {
            "f": {
                "expression": "params[0]*(x0)",
                "reasoning": "linear candidate",
            },
            "pair_reasoning": "candidate",
        }
        with self.assertRaises(Exception):
            FunctionOutput.model_validate({"ode_pairs": [candidate]})
        with self.assertRaises(Exception):
            FunctionOutput.model_validate(
                {"ode_pairs": [candidate, candidate, candidate]}
            )
        parsed = FunctionOutput.model_validate(
            {"ode_pairs": [candidate, candidate]}
        ).model_dump()
        self.assertEqual(len(parsed["ode_pairs"]), 2)

    def test_strict_v3_raw_candidate_count_is_checked_before_filtering(self):
        valid = {"f": {"expression": "params[0]*(x0)", "reasoning": "ok"}}
        too_many = {
            "ode_pairs": [
                valid,
                {"f": {"expression": "params[0]*(x0**2)", "reasoning": "ok"}},
                {"f": {"expression": "x0", "reasoning": "invalid missing params"}},
            ]
        }
        ok, error = runner.validate_strict_v3_candidate_count(too_many, 2)
        self.assertFalse(ok)
        self.assertIn("expected exactly 2 raw RHS candidates, got 3", error)

        malformed_extra = {"ode_pairs": [valid, valid, {"f": {}}]}
        self.assertEqual(len(runner.normalize_rhs_ode_pairs(malformed_extra)["ode_pairs"]), 2)
        ok, error = runner.validate_strict_v3_candidate_count(malformed_extra, 2)
        self.assertFalse(ok)
        self.assertIn("expected exactly 2 raw RHS candidates, got 3", error)

        ok, error = runner.validate_strict_v3_candidate_count(
            {"ode_pairs": too_many["ode_pairs"][:2]},
            2,
        )
        self.assertTrue(ok, error)

    def test_sampler_prompt_includes_best_and_previous_attempt_evidence(self):
        best_f_code, _ = params_rhs_to_function_code(
            "params[0]*(x0)",
            "x0_t",
            dim=2,
            max_params=6,
            allowed_vars=["x0"],
        )
        prev_f_code, _ = params_rhs_to_function_code(
            "params[0]*(x0) + params[1]*(np.tanh(20*(x0-0.5)))",
            "x0_t",
            dim=2,
            max_params=6,
            allowed_vars=["x0"],
        )
        g_code, _ = terms_to_function_code(["1"], "x1_t", 2, 6)
        best_system = {
            "codes": {"x0_t": best_f_code, "x1_t": g_code},
            "dim_params": {"x0_t": np.asarray([0.25]), "x1_t": np.asarray([1.0])},
            "dim_scores": {"x0_t": 1.0e-6, "x1_t": 1.0e-6},
        }
        previous_system = {
            "codes": {"x0_t": prev_f_code, "x1_t": g_code},
            "dim_params": {
                "x0_t": np.asarray([0.2, -0.5]),
                "x1_t": np.asarray([1.0]),
            },
            "dim_scores": {"x0_t": 1.0e-2, "x1_t": 1.0e-2},
        }
        evidence = build_attempt_evidence_prompt(
            best_ode_system=best_system,
            previous_generation_ode_system=previous_system,
            col_to_label={"x0_t": "f", "x1_t": "g"},
        )
        prompt = runner.strict_v3_sampler_prompt(
            "Known observable PDE description",
            previous_attempt_str=evidence,
            candidate_count=4,
            max_params=6,
        )

        self.assertIn("[Best Attempt So Far (Optimized Params + MSE)]", prompt)
        self.assertIn("[Previous Attempt (Optimized Params + MSE)]", prompt)
        self.assertLess(
            prompt.index("[Best Attempt So Far"),
            prompt.index("[Previous Attempt"),
        )
        self.assertIn("f = 0.2500*(x0)   (MSE: 1.000000e-06)", prompt)
        self.assertIn(
            "f = 0.2000*(x0) - 0.5000*(np.tanh(20*(x0-0.5)))   (MSE: 1.000000e-02)",
            prompt,
        )
        self.assertIn(
            "If the Previous Attempt is worse than the Best Attempt So Far",
            prompt,
        )
        self.assertIn("reported g line is the fitted scalar Robin boundary constant", prompt)
        self.assertIn("Propose exactly 4 candidate RHS expressions", prompt)

    def test_prompt_equation_formatting_cleans_constant_g_without_mangling_constants(self):
        g_code, _ = terms_to_function_code(["1"], "x1_t", 2, 6)
        scaled_code = """def x0_t(x0, x1, params):
    import numpy as np
    return params[0]*(1e-3*x0)"""
        offset_code = """def x0_t(x0, x1, params):
    import numpy as np
    return params[0]*(1+x0) + params[1]*(1-x0)"""
        legacy_multi_code = """def x0_t(x0, x1, params):
    import numpy as np
    return (params[0]*(x0)) + (params[1]*(np.sin(x0)))"""

        self.assertEqual(code_to_equation(g_code, "g", [1.0]), "g = 1.0000")
        self.assertIn("1e-3*x0", code_to_equation(scaled_code, "f", [0.25]))
        formatted = code_to_equation(offset_code, "f", [0.25, -0.75])
        self.assertIn("0.2500*(1+x0)", formatted)
        self.assertIn("- 0.7500*(1-x0)", formatted)
        self.assertEqual(
            code_to_equation(legacy_multi_code, "f", [0.25, 0.5]),
            "f = (0.2500*(x0)) + (0.5000*(np.sin(x0)))",
        )

    def test_hypothesis_evidence_variants_are_switchable(self):
        f_code, _ = terms_to_function_code(["x0"], "x0_t", 2, 12)
        g_code, _ = terms_to_function_code(["1"], "x1_t", 2, 12)
        system = {
            "codes": {"x0_t": f_code, "x1_t": g_code},
            "dim_params": {"x0_t": np.asarray([1.0]), "x1_t": np.asarray([0.0])},
            "dim_scores": {"x0_t": 1.0e-2, "x1_t": 1.0e-2},
        }
        df = pd.DataFrame(
            {
                "x0": np.linspace(0.0, 1.0, 9),
                "x1": np.zeros(9),
                "x0_t": np.linspace(0.0, 1.0, 9) + np.linspace(0.0, 0.8, 9),
                "x1_t": np.zeros(9),
            }
        )
        chain = runner._SmokeChain(df)
        state = {"describe": "Known observable PDE description", "previous_generation_ode_system": system}
        selected = {"current_ode_system": system, "best_ode_system": system}

        no_feedback = runner.build_hypothesis_prompt(chain, state, selected, "none")
        three_way = runner.build_hypothesis_prompt(chain, state, selected, "three_way_comparison")
        residual = runner.build_hypothesis_prompt(chain, state, selected, "residual_location_summary")
        combined = runner.build_hypothesis_prompt(chain, state, selected, "three_way_plus_residual")

        self.assertEqual(no_feedback, "")
        self.assertIn("Three-way comparison", three_way)
        self.assertNotIn("Compact residual-location summary", three_way)
        self.assertIn("Compact residual-location summary", residual)
        self.assertNotIn("Three-way comparison", residual)
        self.assertIn("Three-way comparison", combined)
        self.assertIn("Compact residual-location summary", combined)

    def test_hypothesis_guidance_sanitizes_broad_family_labels(self):
        guidance = runner.guidance_from_hypothesis(
            {
                "diagnosis": "The Gaussian term and Fourier-only structure failed.",
                "promising_structures": ["non-Gaussian smooth transition"],
                "weak_or_misleading_structures": ["Gaussian derivatives", "rational bump"],
                "next_sampler_guidance": ["Do not add Gaussian derivatives."],
                "avoid_repeating": ["Fourier"],
            }
        )
        lowered = guidance.lower()
        self.assertNotIn("gaussian", lowered)
        self.assertNotIn("fourier", lowered)
        self.assertNotIn("rational bump", lowered)

    def test_deterministic_prompt_loop_smoke_writes_feed_and_leakage_evidence(self):
        args = Namespace(
            root=ROOT,
            cases_from=runner.DEFAULT_CASE_ROWS,
            top_count=1,
            problems=[PROBLEM],
            output_dir=Path("."),
            run_id="unit",
            model=runner.adapter.DEFAULT_MODEL,
            evolution_num=2,
            num_equations=3,
            max_params=12,
            timeout=30,
            max_retries=0,
            prompt_variant="observable_v1",
            hypothesis_feedback="three_way_plus_residual",
            dry_run_hypothesis=True,
            dry_run_prompt_loop=True,
            resume=False,
        )
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            result = runner.run_prompt_loop_smoke(args, ROOT.resolve(), [PROBLEM], run_dir)
            summary = result["summary"]
            self.assertEqual(summary["leakage_marker_count"], 0)
            self.assertTrue(summary["hypothesis_guidance_in_prompt_iter2"])
            record = json.loads(Path(summary["smoke_path"]).read_text(encoding="utf-8"))
            self.assertEqual(record["leakage_markers"]["iter1"], [])
            self.assertEqual(record["leakage_markers"]["hypothesis"], [])
            self.assertEqual(record["leakage_markers"]["iter2"], [])
        self.assertIn(record["hypothesis_guidance"], record["sampler_prompt_iter2"])
        self.assertIn("[Best Attempt So Far (Optimized Params + MSE)]", record["sampler_prompt_iter2"])
        self.assertIn("[Previous Attempt (Optimized Params + MSE)]", record["sampler_prompt_iter2"])

    def test_hypothesis_failures_are_visible_in_result_accounting(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw_responses"
            hyp_dir = raw_dir / "hypothesis_feedback"
            hyp_dir.mkdir(parents=True)
            (hyp_dir / f"{PROBLEM}_iter1_1.json").write_text(
                json.dumps(
                    {
                        "problem": PROBLEM,
                        "iteration": 1,
                        "parse_ok": False,
                        "error": "ValueError('bad json')",
                        "guidance": "",
                    }
                ),
                encoding="utf-8",
            )
            row = {"status": "llm_success", "llm_success": True, "error": None}
            updated = runner.attach_hypothesis_accounting(
                row,
                raw_dir,
                PROBLEM,
                "three_way_plus_residual",
            )
            self.assertEqual(updated["status"], "hypothesis_error")
            self.assertFalse(updated["llm_success"])
            self.assertTrue(updated["sampler_success"])
            self.assertFalse(updated["hypothesis_success"])
            self.assertFalse(updated["combined_success"])
            self.assertEqual(updated["hypothesis_feedback"]["error_count"], 1)
            self.assertEqual(updated["hypothesis_feedback"]["sampler_prompt_parse_error_count"], 0)

    def test_live_prompt_leakage_accounting_is_persistable(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw_responses"
            hyp_dir = raw_dir / "hypothesis_feedback"
            hyp_dir.mkdir(parents=True)
            clean_prompt = runner.strict_v3_sampler_prompt(
                runner.create_strict_v3_describe(PROBLEM, ROOT),
                previous_attempt_str="### HYPOTHESIS FEEDBACK FOR NEXT SAMPLER\nUse exact observed expressions only.",
                variant="shape_v2",
            )
            (raw_dir / f"{PROBLEM}_iter1_1.json").write_text(
                json.dumps({"sampler_prompt": clean_prompt}),
                encoding="utf-8",
            )
            (hyp_dir / f"{PROBLEM}_iter1_2.json").write_text(
                json.dumps({"prompt": "Use only observable scalar scores and exact observed candidate terms."}),
                encoding="utf-8",
            )
            row = {}
            updated = runner.attach_prompt_leakage_accounting(row, raw_dir, PROBLEM, ROOT)
            self.assertTrue(updated["prompt_leakage"]["success"])
            self.assertEqual(updated["prompt_leakage"]["parse_error_count"], 0)
            self.assertEqual(updated["prompt_leakage"]["leakage_marker_count"], 0)
            self.assertEqual(updated["prompt_leakage"]["pollution_marker_count"], 0)
            self.assertIn("deprecated compatibility alias", runner.PROMPT_VARIANT_NOTES["shape_v2"])

    def test_prompt_accounting_parse_failures_are_not_silent(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw_responses"
            hyp_dir = raw_dir / "hypothesis_feedback"
            hyp_dir.mkdir(parents=True)
            (raw_dir / f"{PROBLEM}_iter1_1.json").write_text("{not-json", encoding="utf-8")
            (hyp_dir / f"{PROBLEM}_iter1_2.json").write_text(
                json.dumps(
                    {
                        "problem": PROBLEM,
                        "iteration": 1,
                        "parse_ok": True,
                        "prompt": "Use only observable scalar scores.",
                        "guidance": "Try a structurally different params-placeholder expression.",
                    }
                ),
                encoding="utf-8",
            )

            row = {"status": "llm_success", "llm_success": True, "error": None}
            updated = runner.attach_hypothesis_accounting(
                row,
                raw_dir,
                PROBLEM,
                "three_way_plus_residual",
            )
            self.assertEqual(updated["status"], "hypothesis_error")
            self.assertFalse(updated["hypothesis_success"])
            self.assertEqual(updated["hypothesis_feedback"]["sampler_prompt_parse_error_count"], 1)

            leakage_row = runner.attach_prompt_leakage_accounting({}, raw_dir, PROBLEM, ROOT)
            self.assertFalse(leakage_row["prompt_leakage"]["success"])
            self.assertEqual(leakage_row["prompt_leakage"]["parse_error_count"], 1)

    def test_hypothesis_guidance_must_feed_a_later_sampler_prompt_when_available(self):
        with tempfile.TemporaryDirectory() as td:
            raw_dir = Path(td) / "raw_responses"
            hyp_dir = raw_dir / "hypothesis_feedback"
            hyp_dir.mkdir(parents=True)
            guidance = "### HYPOTHESIS FEEDBACK FOR NEXT SAMPLER\nTry a different transition."
            (raw_dir / f"{PROBLEM}_iter1_1.json").write_text(
                json.dumps({"sampler_prompt": "initial sampler prompt"}),
                encoding="utf-8",
            )
            (raw_dir / f"{PROBLEM}_iter2_2.json").write_text(
                json.dumps({"sampler_prompt": "second sampler prompt without feedback"}),
                encoding="utf-8",
            )
            (hyp_dir / f"{PROBLEM}_iter1_3.json").write_text(
                json.dumps(
                    {
                        "problem": PROBLEM,
                        "iteration": 1,
                        "parse_ok": True,
                        "prompt": "hypothesis prompt",
                        "guidance": guidance,
                    }
                ),
                encoding="utf-8",
            )

            row = {"status": "llm_success", "llm_success": True, "error": None}
            updated = runner.attach_hypothesis_accounting(
                row,
                raw_dir,
                PROBLEM,
                "three_way_plus_residual",
            )

            self.assertEqual(updated["status"], "hypothesis_error")
            self.assertFalse(updated["llm_success"])
            self.assertFalse(updated["hypothesis_success"])
            self.assertFalse(updated["combined_success"])
            self.assertEqual(updated["hypothesis_feedback"]["guidance_injection_count"], 0)
            self.assertIn("not found", updated["error"])

    def test_strict_runtime_customization_uses_explicit_hooks_without_global_prompt_mutation(self):
        import sys

        before_evolution_module = sys.modules.get("evolution")
        before_pilot_prompt = pilot.strict_v2_sampler_prompt
        prompt_builder = pilot.make_strict_prompt_builder(
            runner.strict_v3_sampler_prompt,
            "observable_v1",
        )
        hook = runner.make_hypothesis_post_select_hook(Path(tempfile.gettempdir()), "none")

        self.assertIs(sys.modules.get("evolution"), before_evolution_module)
        self.assertIs(pilot.strict_v2_sampler_prompt, before_pilot_prompt)
        self.assertTrue(callable(hook))
        prompt = prompt_builder(
            x_cols=["x0"],
            func_names="f",
            max_params=12,
            describe="Known observable PDE description",
            dim=2,
            previous_attempt_str="",
        )
        self.assertIn("observable evidence only", prompt)
        self.assertIn("candidate RHS expressions", prompt)
        self.assertEqual(runner.prompt_has_leakage(prompt, problem=PROBLEM), [])

    def test_legacy_prompt_helper_uses_runtime_candidate_count(self):
        prompt = make_sampler_ODE_prompt(
            x_cols=["x0"],
            func_names="f",
            max_params=5,
            describe="Known PDE",
            dim=1,
            field_names=["f"],
            candidate_count=9,
        )
        self.assertIn("Propose exactly 9 complete candidate system(s)", prompt)

    def test_runtime_kwargs_carry_current_env_api_key_explicitly(self):
        import sys

        before_evolution_module = sys.modules.get("evolution")
        old_env = os.environ.get("OPENROUTER_API_KEY")
        old_sampler_factory = pilot.make_strict_sampler
        try:
            os.environ["OPENROUTER_API_KEY"] = "explicit-test-key"
            pilot.make_strict_sampler = lambda raw_dir: "dummy-sampler-node"
            kwargs = pilot.make_strict_runtime_kwargs(
                root=ROOT.resolve(),
                raw_dir=Path(tempfile.gettempdir()) / "pdesr_dummy_raw",
                prompt_variant="observable_v1",
                prompt_builder=runner.strict_v3_sampler_prompt,
            )
            self.assertEqual(kwargs["sampler_api_key"], "explicit-test-key")
            self.assertEqual(kwargs["sampler_node"], "dummy-sampler-node")
            self.assertIs(sys.modules.get("evolution"), before_evolution_module)
        finally:
            pilot.make_strict_sampler = old_sampler_factory
            if old_env is not None:
                os.environ["OPENROUTER_API_KEY"] = old_env
            else:
                os.environ.pop("OPENROUTER_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
