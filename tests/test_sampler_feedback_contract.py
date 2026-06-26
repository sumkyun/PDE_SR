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
