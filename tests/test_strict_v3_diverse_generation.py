"""Tests for strict_v3 diverse skeleton candidate generation and naming gates."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

from gen_data.generate_strict_benchmarks import (
    StrictCandidate,
    _strict_v3_metadata_from_candidates,
    assess_diversity_acceptance,
    init_diversity_state,
    load_or_create_candidates,
    semantic_case_name,
    update_diversity_state,
    forcing_shape_vector,
)
from gen_data.generate_strict_v3_diverse_candidates import make_diverse_candidates


def _load_wave_merge_module():
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "strict_v3_diverse_3000_template_benchmark"
        / "merge_wave_quota_supplement.py"
    )
    spec = importlib.util.spec_from_file_location("merge_wave_quota_supplement_test_module", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StrictV3DiverseGenerationTests(unittest.TestCase):
    def test_candidate_generator_creates_unique_skeletons_with_metadata(self) -> None:
        candidates = make_diverse_candidates(count=80, seed=20260609, prefix="TESTV3D", resamples_per_skeleton=4)
        signatures = [(cand.get("skeleton") or {}).get("signature") for cand in candidates]
        self.assertEqual(len(candidates), 80)
        self.assertEqual(len(set(signatures)), 80)
        for cand in candidates:
            self.assertIn("f", cand)
            self.assertIn("python", cand["f"])
            self.assertIn("diversity", cand)
            div = cand["diversity"]
            self.assertIn("grammar_bucket", div)
            self.assertIn("shape_bucket", div)
            self.assertIn("case_bucket", div)
            self.assertLessEqual(cand["skeleton"]["accepted_resample_attempt"], 4)

    def test_semantic_case_name_includes_diversity_bucket(self) -> None:
        cand = StrictCandidate(
            candidate_id="C1",
            family="localized_wave_packet",
            original_f_expr="sin(pi*x)",
            metadata={"diversity": {"case_token": "GENVF_SOSC"}},
        )
        self.assertEqual(semantic_case_name("HSTRICTV3D", cand, 7, enabled=True), "HSTRICTV3D_GENVFSOSC_0007")
        self.assertEqual(semantic_case_name("HSTRICTV3D", cand, 7, enabled=False), "HSTRICTV3D_007")

    def test_diversity_gate_rejects_high_shape_similarity(self) -> None:
        xs = np.linspace(0.0, 1.0, 101)
        args = Namespace(shape_similarity_threshold=0.98)
        cand1 = StrictCandidate(
            candidate_id="C1",
            family="fourier_combo",
            original_f_expr="sin(pi*x)",
            metadata={"diversity": {"grammar_bucket": "GFOUR", "shape_bucket": "SGLOB", "case_bucket": "GFOUR_SGLOB"}},
        )
        cand2 = StrictCandidate(
            candidate_id="C2",
            family="fourier_combo",
            original_f_expr="2*sin(pi*x)",
            metadata={"diversity": {"grammar_bucket": "GFOUR", "shape_bucket": "SGLOB", "case_bucket": "GFOUR_SGLOB"}},
        )
        state = init_diversity_state(candidates=[cand1, cand2], target_count=10, quota_multiplier=10.0)
        attempt = {
            "effect_metrics": {"effect_rel_id": 0.7, "effect_rel_ood": 0.7, "effect_rel_late_ood": 0.7},
        }
        ok, reason, info = assess_diversity_acceptance(candidate=cand1, accepted_attempt=attempt, xs=xs, state=state, args=args)
        self.assertTrue(ok, reason)
        update_diversity_state(state=state, info=info, vector=forcing_shape_vector(cand1.original_f_expr, xs))
        ok, reason, _ = assess_diversity_acceptance(candidate=cand2, accepted_attempt=attempt, xs=xs, state=state, args=args)
        self.assertFalse(ok)
        self.assertEqual(reason, "shape_similarity_too_high")

    def test_strict_v3_cache_validation_rejects_stale_metadata(self) -> None:
        candidates = make_diverse_candidates(count=3, seed=20260609, prefix="TESTV3D", resamples_per_skeleton=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad_candidates.json"
            path.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "generator": "legacy_generator",
                            "strict_version": "strict_v2",
                            "candidate_budget": 3,
                            "seed": 1,
                        },
                        "candidates": candidates,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "invalid strict_v3_diverse candidate cache"):
                load_or_create_candidates(path, count=3, seed=20260609, strict_version="strict_v3_diverse")

    def test_strict_v3_cache_validation_rejects_duplicate_skeletons(self) -> None:
        candidates = make_diverse_candidates(count=3, seed=20260609, prefix="TESTV3D", resamples_per_skeleton=3)
        candidates[1]["skeleton"]["signature"] = candidates[0]["skeleton"]["signature"]
        metadata = _strict_v3_metadata_from_candidates(candidates, count=3, seed=20260609)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate_candidates.json"
            path.write_text(
                json.dumps({"metadata": metadata, "candidates": candidates}, ensure_ascii=False),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate skeleton signatures"):
                load_or_create_candidates(path, count=3, seed=20260609, strict_version="strict_v3_diverse")

    def test_wave_merge_recomputes_final_shape_similarity(self) -> None:
        module = _load_wave_merge_module()
        xs = np.linspace(0.0, 1.0, 101)
        rows = [
            {
                "name": "WAVE_A",
                "candidate_id": "A",
                "original_f_expr": "sin(pi*x)",
                "diversity": {"max_shape_similarity": 0.0},
            },
            {
                "name": "WAVE_B",
                "candidate_id": "B",
                "original_f_expr": "2*sin(pi*x)",
                "diversity": {"max_shape_similarity": 0.0},
            },
        ]
        summary = module.final_shape_similarity_summary(rows, xs=xs, threshold=0.98)
        self.assertFalse(summary["shape_similarity_gate_verified"])
        self.assertGreater(summary["max_shape_similarity"], 0.999)
        self.assertEqual(summary["most_similar_pair"], ["WAVE_A", "WAVE_B"])


if __name__ == "__main__":
    unittest.main()
