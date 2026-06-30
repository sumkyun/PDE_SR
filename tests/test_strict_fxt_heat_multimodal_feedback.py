from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_PATH = ROOT / "experiments" / "09_strict_fxt_heat_benchmark" / "multimodal_feedback.py"


def _load_feedback_module():
    spec = importlib.util.spec_from_file_location("strict_fxt_heat_multimodal_feedback", FEEDBACK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_suite_npz(root: Path) -> None:
    t = np.linspace(0.0, 1.0, 5)
    x = np.linspace(0.0, 1.0, 6)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    u = np.sin(np.pi * xx) * (1.0 + 0.2 * tt)
    (root / "npz").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "npz" / "CASE_IMG.npz", t=t, x=x, u=u, f=999 * np.ones_like(u), q=999 * np.ones_like(u))
    (root / "summary.json").write_text(json.dumps({"accepted_count": 1}), encoding="utf-8")


def test_multimodal_feedback_generates_exactly_two_allowed_images_per_call(tmp_path: Path) -> None:
    feedback = _load_feedback_module()
    suite_root = tmp_path / "suite"
    _write_suite_npz(suite_root)

    manifest = feedback.generate_feedback(suite_root, iterations=2)

    assert manifest["strict_two_image_feedback"] is True
    assert manifest["allowed_image_kinds"] == ["observed_u", "previous_f_hat"]
    assert len(manifest["calls"]) == 2
    for call in manifest["calls"]:
        images = call["images"]
        assert [image["kind"] for image in images] == ["observed_u", "previous_f_hat"]
        assert len(images) == 2
        for image in images:
            assert image["contains_true_f"] is False
            assert image["contains_true_q"] is False
            assert image["contains_formula"] is False
            assert image["contains_coefficients"] is False
            assert image["contains_derivative_panel"] is False
            image_path = suite_root / image["path"]
            assert image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert manifest["calls"][0]["images"][1]["blank_baseline"] is True
    assert manifest["calls"][1]["images"][1]["candidate_derived"] is True


def test_multimodal_feedback_updates_suite_summary_manifest_path(tmp_path: Path) -> None:
    feedback = _load_feedback_module()
    suite_root = tmp_path / "suite"
    _write_suite_npz(suite_root)

    feedback.generate_feedback(suite_root, iterations=1)
    summary = json.loads((suite_root / "summary.json").read_text(encoding="utf-8"))

    assert summary["sampler_feedback_manifest"] == "multimodal_feedback/manifest.json"
    assert summary["sampler_feedback_protocol"] == "two_image_previous_iteration_best_f_hat"
    assert summary["strict_two_image_feedback"] is True
    assert summary["sampler_feedback_allowed_image_kinds"] == ["observed_u", "previous_f_hat"]
