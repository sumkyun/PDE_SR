from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.strict_v2_llm_method_validation import strict_v2_adapter as adapter
from experiments.strict_v2_llm_method_validation.pilot_utils import create_run_dir, enforce_only_model


class StrictV2AdapterTests(unittest.TestCase):
    def test_pilot_problem_paths_stay_under_strict_v2_root(self):
        root = Path("data/benchmarks/strict_v2").resolve()
        for problem in adapter.PILOT_PROBLEMS:
            paths = adapter.paths_for_problem(problem, root)
            self.assertIn(paths.family, {"heat", "wave"})
            for path in paths.all_required():
                resolved = path.resolve()
                self.assertTrue(resolved.is_relative_to(root), resolved)
                for legacy in adapter.legacy_roots():
                    self.assertFalse(resolved.is_relative_to(legacy.resolve()), resolved)

    def test_solver_trace_contract_and_dataframe_targets(self):
        for problem in adapter.PILOT_PROBLEMS:
            contract = adapter.validate_solver_trace_contract(problem, "data/benchmarks/strict_v2")
            self.assertEqual(contract["strict_version"], "strict_v2")
            self.assertEqual(contract["derivative_source"], "solver_trace")
            train, test_id, test_ood = adapter.load_dataframes(problem, root="data/benchmarks/strict_v2")
            for df in (train, test_id, test_ood):
                self.assertIn("x0_t", df.columns)
                self.assertIn("x1_t", df.columns)

    def test_create_describe_mentions_equation_kind_and_f_only(self):
        heat = adapter.create_describe("HBENCH_STRICT_V2_002", "data/benchmarks/strict_v2")
        wave = adapter.create_describe("WBENCH_STRICT_V2_001", "data/benchmarks/strict_v2")
        self.assertIn("u_t =", heat)
        self.assertIn("u_tt =", wave)
        self.assertIn("Propose terms for f only", heat)
        self.assertIn("g is fit automatically", wave)

    def test_model_enforcement_and_no_overwrite_run_dir(self):
        self.assertEqual(enforce_only_model([adapter.DEFAULT_MODEL]), [adapter.DEFAULT_MODEL])
        with self.assertRaises(ValueError):
            enforce_only_model([adapter.DEFAULT_MODEL, "openai/gpt-4o-mini"])
        with tempfile.TemporaryDirectory() as td:
            first = create_run_dir(td, "pilot_unit")
            self.assertTrue(first.exists())
            with self.assertRaises(FileExistsError):
                create_run_dir(td, "pilot_unit")


if __name__ == "__main__":
    unittest.main()
