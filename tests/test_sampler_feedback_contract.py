from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pytest

from pdesr import evolution


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _best_f_renderer():
    renderer = getattr(evolution, "render_best_f_feedback_image", None)
    if renderer is None:
        pytest.skip(
            "render_best_f_feedback_image is implemented in worker-1's "
            "evolution.py lane; worker-3 keeps this contract test ready."
        )
    return renderer


def _best_f_xt_renderer():
    renderer = getattr(evolution, "render_best_f_xt_feedback_image", None)
    if renderer is None:
        pytest.skip("render_best_f_xt_feedback_image is not implemented")
    return renderer


def test_best_f_feedback_renderer_falls_back_without_matplotlib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    render_best_f_feedback_image = _best_f_renderer()
    output_path = tmp_path / "iter_002_best_f_from_best_iter_001.png"
    code = """def x0_t(x0, x1, params):
    import numpy as np
    return params[0] * x0 + params[1]"""
    best_ode_system = {
        "codes": {"x0_t": code},
        "dim_params": {"x0_t": np.asarray([2.0, -1.0])},
        "dim_scores": {"x0_t": 0.125},
        "source_iteration_per_dim": {"x0_t": 1},
    }

    real_import = builtins.__import__

    def import_without_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError("matplotlib intentionally unavailable in test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_matplotlib)

    metadata = render_best_f_feedback_image(
        best_ode_system=best_ode_system,
        forcing_col="x0_t",
        x_values=np.linspace(0.0, 1.0, 8),
        output_path=output_path,
        source_best_iteration=1,
        source_score=0.125,
    )

    assert output_path.read_bytes().startswith(PNG_SIGNATURE)
    assert metadata["kind"] == "best_f_plot"
    assert metadata["source"] == "best_ode_system"
    assert metadata["path"] == str(output_path)
    assert metadata["forcing_col"] == "x0_t"
    assert metadata["source_best_iteration"] == 1
    assert metadata["source_score"] == 0.125
    assert metadata["source_code"] == code
    assert metadata["renderer"] != "matplotlib"


def test_best_f_xt_feedback_renderer_creates_candidate_heatmap(
    tmp_path: Path,
) -> None:
    render_best_f_xt_feedback_image = _best_f_xt_renderer()
    output_path = tmp_path / "iter_002_best_f_xt_from_best_iter_001.png"
    code = """def x0_t(x0, x1, params):
    import numpy as np
    return params[0] * x0 + params[1] * x1"""
    best_ode_system = {
        "codes": {"x0_t": code},
        "dim_params": {"x0_t": np.asarray([2.0, -1.0])},
        "dim_scores": {"x0_t": 0.125},
        "source_iteration_per_dim": {"x0_t": 1},
    }

    metadata = render_best_f_xt_feedback_image(
        best_ode_system=best_ode_system,
        forcing_col="x0_t",
        t_values=np.linspace(0.0, 1.0, 5),
        x_values=np.linspace(0.0, 1.0, 8),
        output_path=output_path,
        source_best_iteration=1,
        source_score=0.125,
    )

    assert output_path.read_bytes().startswith(PNG_SIGNATURE)
    assert metadata["kind"] == "best_f_xt_heatmap"
    assert metadata["source"] == "best_ode_system"
    assert metadata["path"] == str(output_path)
    assert metadata["forcing_col"] == "x0_t"
    assert metadata["source_best_iteration"] == 1
    assert metadata["source_score"] == 0.125
    assert metadata["source_code"] == code
    assert metadata["grid_shape"] == [5, 8]
    assert metadata["t_min"] == 0.0
    assert metadata["t_max"] == 1.0
    assert metadata["x_min"] == 0.0
    assert metadata["x_max"] == 1.0
    assert "not ground truth" in metadata["visual_semantics"]


def test_observed_u_visual_label_is_opt_in_for_feedback_mode() -> None:
    records = [{"kind": "observed_u", "image_index": 1}]

    assert (
        evolution.evolution_chain._prompt_with_visual_evidence(
            "base prompt",
            records,
            label_static_images=False,
        )
        == "base prompt"
    )

    prompt = evolution.evolution_chain._prompt_with_visual_evidence(
        "base prompt",
        records,
        label_static_images=True,
    )

    assert "base prompt" in prompt
    assert "observed training solution u(t,x0)" in prompt


def test_best_f_xt_visual_label_describes_candidate_heatmap() -> None:
    records = [
        {"kind": "observed_u", "image_index": 1},
        {
            "kind": "best_f_xt_heatmap",
            "image_index": 2,
            "source_best_iteration": 1,
        },
    ]

    prompt = evolution.evolution_chain._prompt_with_visual_evidence(
        "base prompt",
        records,
        label_static_images=True,
    )

    assert "observed training solution u(t,x0)" in prompt
    assert "candidate-derived best-so-far f(t,x0)-style heatmap" in prompt
    assert "current f(x0) model class" in prompt
    assert "not ground truth" in prompt


def test_best_f_feedback_omission_is_recorded_without_image_block(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "observed_u.png"
    image_path.write_bytes(PNG_SIGNATURE + b"fake")
    chain = object.__new__(evolution.evolution_chain)
    chain.sampler_feedback_image_mode = "best_f_plot"
    chain.sampler_feedback_dir = tmp_path / "feedback"
    chain.sampler_image_inputs = [str(image_path)]
    chain.sampler_image_content_blocks = [
        evolution.image_input_to_content_block(str(image_path))
    ]

    content, records, final_prompt = evolution.evolution_chain.build_sampler_content_for_state(
        chain,
        {"sampler_prompt": "base prompt", "current_iteration": 2},
    )

    assert len(content) == 2
    assert [record["kind"] for record in records] == ["observed_u", "best_f_plot"]
    assert records[1]["status"] == "omitted"
    assert records[1]["reason"] == "missing_best_ode_system"
    assert records[1]["path"] is None
    assert "observed training solution u(t,x0)" in final_prompt
    assert "best-so-far fitted" not in final_prompt
    manifest = tmp_path / "feedback" / "manifest.json"
    assert '"status": "omitted"' in manifest.read_text(encoding="utf-8")


def test_best_f_xt_feedback_builds_second_image_after_first_iteration(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "observed_u.png"
    image_path.write_bytes(PNG_SIGNATURE + b"fake")
    chain = object.__new__(evolution.evolution_chain)
    chain.sampler_feedback_image_mode = "best_f_xt_heatmap"
    chain.sampler_feedback_dir = tmp_path / "feedback"
    chain.sampler_image_inputs = [str(image_path)]
    chain.sampler_image_content_blocks = [
        evolution.image_input_to_content_block(str(image_path))
    ]
    chain.llm_field_to_col = {"f": "x0_t"}
    chain.df_train = None
    chain.raw_grids = {
        "in_dist": (
            np.linspace(0.0, 1.0, 4),
            np.linspace(0.0, 1.0, 5),
            np.zeros((4, 5)),
        )
    }
    code = """def x0_t(x0, x1, params):
    import numpy as np
    return params[0] * x0"""
    best_ode_system = {
        "codes": {"x0_t": code},
        "dim_params": {"x0_t": np.asarray([2.0])},
        "dim_scores": {"x0_t": 0.125},
        "source_iteration_per_dim": {"x0_t": 1},
    }

    content, records, final_prompt = evolution.evolution_chain.build_sampler_content_for_state(
        chain,
        {
            "sampler_prompt": "base prompt",
            "current_iteration": 2,
            "best_ode_system": best_ode_system,
        },
    )

    assert len(content) == 3
    assert [record["kind"] for record in records] == [
        "observed_u",
        "best_f_xt_heatmap",
    ]
    assert records[1].get("status") != "omitted"
    assert Path(records[1]["path"]).read_bytes().startswith(PNG_SIGNATURE)
    assert records[1]["grid_source"] == "raw_grids.in_dist"
    assert records[1]["grid_shape"] == [4, 5]
    assert "candidate-derived best-so-far f(t,x0)-style heatmap" in final_prompt
    manifest = tmp_path / "feedback" / "manifest.json"
    assert '"kind": "best_f_xt_heatmap"' in manifest.read_text(encoding="utf-8")
