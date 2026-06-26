from __future__ import annotations

import inspect
import unittest

from tests.experiment_imports import strict_v2

adapter = strict_v2.strict_v2_adapter
accounting_row = strict_v2.iterative_sr_pilot.accounting_row
count_status = strict_v2.pilot_utils.count_status
validate_strict_v2_term = strict_v2.strict_v2_terms.validate_strict_v2_term
validate_strict_v2_terms = strict_v2.strict_v2_terms.validate_strict_v2_terms
strict_v2_sampler_prompt = strict_v2.strict_v2_terms.strict_v2_sampler_prompt
iterative_sr_pilot = strict_v2.iterative_sr_pilot


class StrictV2TermValidatorTests(unittest.TestCase):
    def test_valid_strict_v2_terms(self):
        valid = [
            "np.sin(np.pi*x0)",
            "np.cos(3*np.pi*x0)",
            "x0",
            "x0**2",
            "(x0-0.5)**3",
            "np.tanh(18*(x0-0.3))",
            "np.exp(-((x0-0.5)/0.18)**2)",
            "np.sin(3*np.pi*x0)*np.exp(-((x0-0.5)/0.18)**2)",
            "1/(1+70*(x0-0.5)**2)",
        ]
        for term in valid:
            self.assertEqual(validate_strict_v2_term(term), term)
        ok, error, normalized = validate_strict_v2_terms(valid[:5])
        self.assertTrue(ok, error)
        self.assertEqual(normalized, valid[:5])

    def test_invalid_strict_v2_terms(self):
        invalid = [
            "params[0]*x0",
            "C*x0",
            "0.25*np.sin(np.pi*x0)",
            "np.random.rand()",
            "open('x')",
            "__import__('os')",
            "lambda x0: x0",
            "x1",
            "u",
            "import os",
        ]
        for term in invalid:
            with self.assertRaises(Exception, msg=term):
                validate_strict_v2_term(term)

    def test_prompt_guardrails(self):
        prompt = strict_v2_sampler_prompt("Known PDE")
        self.assertIn("f ONLY", prompt)
        self.assertIn("g is fit automatically", prompt)
        self.assertIn("coefficient-free", prompt)
        self.assertNotIn("fourier_only", prompt.lower())


class StrictV2AccountingTests(unittest.TestCase):
    def test_iterative_success_requires_all_booleans(self):
        row = accounting_row(
            "HBENCH_STRICT_V2_002",
            adapter.DEFAULT_MODEL,
            "data/benchmarks/strict_v2",
            "llm_success",
            llm_response_received=True,
            llm_response_parsed=True,
            terms_validated=True,
            used_model_terms=True,
        )
        self.assertTrue(row["llm_success"])
        blocked = accounting_row("HBENCH_STRICT_V2_002", adapter.DEFAULT_MODEL, "data/benchmarks/strict_v2", "credential_blocked")
        self.assertFalse(blocked["llm_success"])
        fallback = accounting_row(
            "HBENCH_STRICT_V2_002",
            adapter.DEFAULT_MODEL,
            "data/benchmarks/strict_v2",
            "fallback_or_baseline",
            llm_response_received=True,
            llm_response_parsed=True,
            terms_validated=True,
            used_model_terms=False,
        )
        self.assertFalse(fallback["llm_success"])

    def test_count_status_excludes_fallback_from_llm_success(self):
        rows = [
            {"status": "llm_success", "llm_success": True},
            {"status": "credential_blocked", "llm_success": False},
            {"status": "parse_error", "llm_success": False},
            {"status": "validation_error", "llm_success": False},
            {"status": "fallback_or_baseline", "llm_success": False},
            {"status": "model", "llm_success": False},
        ]
        counts = count_status(rows)
        self.assertEqual(counts["llm_success_count"], 1)
        self.assertEqual(counts["credential_blocked_count"], 1)
        self.assertEqual(counts["parse_error_count"], 1)
        self.assertEqual(counts["validation_error_count"], 1)
        self.assertEqual(counts["fallback_count"], 1)


class StrictV2SamplerImageCliTests(unittest.TestCase):
    def test_sampler_image_cli_collects_repeated_inputs(self):
        args = iterative_sr_pilot.parse_args(
            [
                "--sampler-image",
                "figures/train_u.png",
                "--sampler_image",
                "https://example.test/train_u.webp",
            ]
        )

        self.assertEqual(
            args.sampler_image,
            ["figures/train_u.png", "https://example.test/train_u.webp"],
        )

    def test_run_problem_accepts_sampler_image_inputs(self):
        self.assertIn(
            "sampler_image_inputs",
            inspect.signature(iterative_sr_pilot.run_problem).parameters,
        )


if __name__ == "__main__":
    unittest.main()
