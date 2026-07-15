"""Tests for the f(t,x) heat+wave six-panel visualization script."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib.colors import Normalize


REPO_ROOT = Path(__file__).resolve().parents[1]
VIS_PATH = REPO_ROOT / "experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py"
SUITE_ROOT = REPO_ROOT / "experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1"
RESULTS_ROOT = REPO_ROOT / "experiments/11_fxt_heat_wave_100_experiments/results_v1"
ARM = "generic_library_ridge"
EXPECTED_REPRESENTATIVE_8 = [
    "HFXTW_0001",
    "HFXTW_0002",
    "HFXTW_0003",
    "HFXTW_0004",
    "WFXTW_0001",
    "WFXTW_0002",
    "WFXTW_0003",
    "WFXTW_0004",
]


def import_visualization_module():
    """Import the standalone script directly from its file path."""
    spec = importlib.util.spec_from_file_location("fxt_heat_wave_visualization", VIS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def viz():
    return import_visualization_module()


def _metadata(equation_kind: str = "heat") -> str:
    return json.dumps(
        {
            "case_id": "CASE_0001",
            "equation_kind": equation_kind,
            "source_family": "polynomial",
            "parameters": {
                "initial_condition_seed": 123,
                "alpha": 0.02,
                "beta": -0.01,
                "gamma": 0.5,
            },
        }
    )


def _write_fixture_roots(
    tmp_path: Path,
    *,
    suite_overrides: dict[str, np.ndarray] | None = None,
    omit_suite_keys: set[str] | None = None,
    pred_overrides: dict[str, np.ndarray] | None = None,
    omit_pred_key: bool = False,
) -> tuple[Path, Path, str]:
    suite_root = tmp_path / "suite"
    results_root = tmp_path / "results"
    (suite_root / "npz").mkdir(parents=True)
    (results_root / "per_case_predictions").mkdir(parents=True)
    case_id = "CASE_0001"
    t = np.array([0.0, 0.5, 1.0], dtype=float)
    x = np.array([0.0, 0.5, 1.0, 1.5], dtype=float)
    shape = (t.size, x.size)
    suite_arrays: dict[str, np.ndarray] = {
        "t": t,
        "x": x,
        "u_forced": np.ones(shape),
        "u_zero": np.zeros(shape),
        "f": np.full(shape, 0.25),
        "metadata_json": np.array(_metadata()),
    }
    if suite_overrides:
        suite_arrays.update(suite_overrides)
    for key in omit_suite_keys or set():
        suite_arrays.pop(key, None)
    np.savez(suite_root / "npz" / f"{case_id}.npz", **suite_arrays)

    pred_key = f"{ARM}__f_hat"
    pred_arrays = {pred_key: np.full(shape, 0.5)}
    if pred_overrides:
        pred_arrays.update(pred_overrides)
    if omit_pred_key:
        pred_arrays.pop(pred_key, None)
        pred_arrays["other_arm__f_hat"] = np.full(shape, 0.5)
    np.savez(results_root / "per_case_predictions" / f"{case_id}.npz", **pred_arrays)
    return suite_root, results_root, case_id


def _is_relative_to(path: Path, parent: Path) -> bool:
    return path.resolve().is_relative_to(parent.resolve())


def _count_pdf_pages_by_marker(pdf_path: Path) -> int:
    # Matplotlib PDFs include one /Type /Page entry per page object plus a /Pages tree.
    data = pdf_path.read_bytes()
    return len(re.findall(rb"/Type\s*/Page(?!s)\b", data))


def test_imports_standalone_module_without_package_installation(viz):
    assert viz.PANEL_ORDER == ("u_ground", "u_zero", "u_ground-u_zero", "f", "f_llm", "u_llm")


def test_select_representative_8_returns_expected_fixture_ids(viz):
    assert viz.select_representative_8(RESULTS_ROOT) == EXPECTED_REPRESENTATIVE_8


@pytest.mark.parametrize(
    ("kwargs", "error_type", "message"),
    [
        ({"omit_suite_keys": {"u_forced"}}, KeyError, "missing suite keys"),
        ({"omit_pred_key": True}, KeyError, "missing prediction key"),
        ({"suite_overrides": {"f": np.zeros((2, 4))}}, ValueError, "f shape"),
        ({"pred_overrides": {f"{ARM}__f_hat": np.zeros((3, 3))}}, ValueError, f"{ARM}__f_hat shape"),
    ],
)
def test_load_case_data_rejects_missing_required_keys_and_shape_mismatches(viz, tmp_path, kwargs, error_type, message):
    suite_root, results_root, case_id = _write_fixture_roots(tmp_path, **kwargs)

    with pytest.raises(error_type, match=message):
        viz.load_case_data(suite_root, results_root, case_id, ARM)


def test_global_color_normalization_uses_one_limit_pair_and_handles_constant_arrays(viz):
    norm, vmin, vmax = viz.global_color_normalization([np.array([[2.0, 4.0]]), np.array([[-1.0, np.nan]])])

    assert isinstance(norm, Normalize)
    assert (norm.vmin, norm.vmax) == (vmin, vmax)
    assert (vmin, vmax) == (-1.0, 4.0)

    constant_norm, constant_vmin, constant_vmax = viz.global_color_normalization([np.full((2, 3), 7.0)])
    assert constant_vmin < 7.0 < constant_vmax
    assert constant_norm.vmin == constant_vmin
    assert constant_norm.vmax == constant_vmax


def test_render_case_page_reports_shared_viridis_normalization_contract(viz):
    shape = (3, 4)
    case = viz.CaseData(
        case_id="CASE_0001",
        t=np.array([0.0, 0.5, 1.0]),
        x=np.array([0.0, 0.25, 0.5, 0.75]),
        u_ground=np.full(shape, 1.0),
        u_zero=np.zeros(shape),
        f=np.full(shape, 2.0),
        f_llm=np.full(shape, -1.0),
        metadata={"equation_kind": "heat", "source_family": "polynomial"},
        prediction_path=Path("prediction.npz"),
        suite_path=Path("suite.npz"),
    )

    page = viz.render_case_page(case, np.full(shape, 0.5), arm=ARM)

    assert page["panel_order"] == list(viz.PANEL_ORDER)
    assert page["colormap"] == "viridis"
    assert page["vmin"] == -1.0
    assert page["vmax"] == 2.0
    assert "shared" in page["normalization"]
    assert "Normalize" in page["normalization"]


def test_render_case_page_applies_shared_norm_cmap_and_one_colorbar_to_artists(viz, monkeypatch):
    shape = (3, 4)
    case = viz.CaseData(
        case_id="CASE_0001",
        t=np.array([0.0, 0.5, 1.0]),
        x=np.array([0.0, 0.25, 0.5, 0.75]),
        u_ground=np.full(shape, 1.0),
        u_zero=np.zeros(shape),
        f=np.full(shape, 2.0),
        f_llm=np.full(shape, -1.0),
        metadata={"equation_kind": "heat", "source_family": "polynomial"},
        prediction_path=Path("prediction.npz"),
        suite_path=Path("suite.npz"),
    )

    original_close = viz.plt.close
    closed: list[object] = []

    def fake_close(fig):
        closed.append(fig)

    monkeypatch.setattr(viz.plt, "close", fake_close)

    page = viz.render_case_page(case, np.full(shape, 0.5), arm=ARM)
    fig = closed[-1]
    try:
        panel_axes = fig.axes[:6]
        images = [image for ax in panel_axes for image in ax.images]

        assert page["colormap"] == "viridis"
        assert len(images) == 6
        assert len({id(image.norm) for image in images}) == 1
        assert {image.cmap.name for image in images} == {"viridis"}
        assert {(image.norm.vmin, image.norm.vmax) for image in images} == {(-1.0, 2.0)}
        assert len(fig.axes) == 7
        assert fig.axes[-1].get_ylabel() == "shared numeric value"
    finally:
        original_close(fig)


def test_generate_rejects_parent_traversal_pdf_name_without_escaped_output(viz, tmp_path):
    suite_root, results_root, case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"
    pdf_name = "../escape.pdf"
    escaped_pdf = (output_dir / pdf_name).resolve()

    with pytest.raises(ValueError, match="pdf_name"):
        viz.generate_six_panel_benchmark(
            suite_root=suite_root,
            results_root=results_root,
            output_dir=output_dir,
            arm=ARM,
            case_ids=[case_id],
            pdf_name=pdf_name,
            save_png=False,
            wave_substeps=5,
            no_parity_check=True,
        )

    assert not escaped_pdf.exists()
    assert not (tmp_path / "escape.pdf").exists()


def test_generate_rejects_absolute_pdf_name(viz, tmp_path):
    suite_root, results_root, case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"
    escaped_pdf = tmp_path / "absolute-escape.pdf"

    with pytest.raises(ValueError, match="pdf_name"):
        viz.generate_six_panel_benchmark(
            suite_root=suite_root,
            results_root=results_root,
            output_dir=output_dir,
            arm=ARM,
            case_ids=[case_id],
            pdf_name=str(escaped_pdf),
            save_png=False,
            wave_substeps=5,
            no_parity_check=True,
        )

    assert not escaped_pdf.exists()



def test_generate_rejects_traversal_case_id_with_save_png_without_escaped_output(viz, tmp_path):
    suite_root, results_root, _case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"
    unsafe_case_id = "../escape"
    escaped_png = (output_dir / f"{unsafe_case_id}_six_panel.png").resolve()

    with pytest.raises(ValueError, match="case_id"):
        viz.generate_six_panel_benchmark(
            suite_root=suite_root,
            results_root=results_root,
            output_dir=output_dir,
            arm=ARM,
            case_ids=[unsafe_case_id],
            pdf_name="safe-name.pdf",
            save_png=True,
            wave_substeps=5,
            no_parity_check=True,
        )

    assert not escaped_png.exists()
    assert not (tmp_path / "escape_six_panel.png").exists()


@pytest.mark.parametrize("unsafe_case_id", ["subdir/escape", "subdir\\escape"])
def test_generate_rejects_separator_case_ids(viz, tmp_path, unsafe_case_id):
    suite_root, results_root, _case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"

    with pytest.raises(ValueError, match="case_id"):
        viz.generate_six_panel_benchmark(
            suite_root=suite_root,
            results_root=results_root,
            output_dir=output_dir,
            arm=ARM,
            case_ids=[unsafe_case_id],
            pdf_name="safe-name.pdf",
            save_png=True,
            wave_substeps=5,
            no_parity_check=True,
        )

    if output_dir.exists():
        assert not any(output_dir.rglob("*.png"))


def test_generate_accepts_safe_case_id_with_save_png_confined_to_output_dir(viz, tmp_path):
    suite_root, results_root, case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"

    metadata = viz.generate_six_panel_benchmark(
        suite_root=suite_root,
        results_root=results_root,
        output_dir=output_dir,
        arm=ARM,
        case_ids=[case_id],
        pdf_name="safe-name.pdf",
        save_png=True,
        wave_substeps=5,
        no_parity_check=True,
    )

    png_path = Path(metadata["pages"][0]["png_path"])
    pdf_path = Path(metadata["outputs"]["pdf"])
    metadata_path = Path(metadata["outputs"]["metadata_json"])
    assert _is_relative_to(png_path, output_dir)
    assert _is_relative_to(pdf_path, output_dir)
    assert _is_relative_to(metadata_path, output_dir)
    assert png_path == (output_dir / f"{case_id}_six_panel.png").resolve()
    assert png_path.exists() and png_path.stat().st_size > 0
    assert not (tmp_path / f"{case_id}_six_panel.png").exists()


def test_generate_accepts_safe_pdf_basename_and_confines_outputs(viz, tmp_path):
    suite_root, results_root, case_id = _write_fixture_roots(tmp_path)
    output_dir = tmp_path / "viz-output"

    metadata = viz.generate_six_panel_benchmark(
        suite_root=suite_root,
        results_root=results_root,
        output_dir=output_dir,
        arm=ARM,
        case_ids=[case_id],
        pdf_name="safe-name.pdf",
        save_png=False,
        wave_substeps=5,
        no_parity_check=True,
    )

    pdf_path = Path(metadata["outputs"]["pdf"])
    metadata_path = Path(metadata["outputs"]["metadata_json"])
    assert _is_relative_to(pdf_path, output_dir)
    assert _is_relative_to(metadata_path, output_dir)
    assert pdf_path.name == "safe-name.pdf"
    assert metadata_path.name == "safe-name_metadata.json"
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert metadata_path.exists() and metadata_path.stat().st_size > 0


@pytest.mark.parametrize(
    ("case_id", "max_rel_l2"),
    [("HFXTW_0001", 1.0e-9), ("WFXTW_0001", 5.0e-2)],
)
def test_true_f_solver_parity_is_finite_with_zero_boundaries(viz, case_id, max_rel_l2):
    case = viz.load_case_data(SUITE_ROOT, RESULTS_ROOT, case_id, ARM)

    result = viz.parity_check_case(case, wave_substeps=5)

    assert result["finite"] is True
    assert result["boundary_max_abs"] <= 1.0e-12
    assert result["relative_l2"] <= max_rel_l2
    assert result["passed"] is True


def test_default_representative_generation_writes_only_confined_outputs_with_metadata(viz, tmp_path):
    selected = viz.select_representative_8(RESULTS_ROOT)
    watched_paths = [
        RESULTS_ROOT / "manifest.json",
        *(SUITE_ROOT / "npz" / f"{case_id}.npz" for case_id in selected),
        *(RESULTS_ROOT / "per_case_predictions" / f"{case_id}.npz" for case_id in selected),
    ]
    before_mtimes = {path: path.stat().st_mtime_ns for path in watched_paths}
    output_dir = tmp_path / "viz-output"

    metadata = viz.generate_six_panel_benchmark(
        suite_root=SUITE_ROOT,
        results_root=RESULTS_ROOT,
        output_dir=output_dir,
        arm=ARM,
        case_ids=selected,
        pdf_name="six_panel_benchmark.pdf",
        save_png=False,
        wave_substeps=5,
    )

    after_mtimes = {path: path.stat().st_mtime_ns for path in watched_paths}
    assert after_mtimes == before_mtimes

    pdf_path = Path(metadata["outputs"]["pdf"])
    metadata_path = Path(metadata["outputs"]["metadata_json"])
    assert _is_relative_to(pdf_path, output_dir)
    assert _is_relative_to(metadata_path, output_dir)
    assert pdf_path.exists() and pdf_path.stat().st_size > 0
    assert metadata_path.exists() and metadata_path.stat().st_size > 0
    assert _count_pdf_pages_by_marker(pdf_path) == 8

    persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert persisted["selected_case_ids"] == EXPECTED_REPRESENTATIVE_8
    assert persisted["panel_order"] == list(viz.PANEL_ORDER)
    assert persisted["color_scale_contract"] == "one page-level shared Normalize, same colormap, same vmin/vmax, one shared colorbar"
    assert len(persisted["pages"]) == 8
    assert [page["case_id"] for page in persisted["pages"]] == EXPECTED_REPRESENTATIVE_8
    assert all(page["panel_order"] == list(viz.PANEL_ORDER) for page in persisted["pages"])
    assert all(page["colormap"] == "viridis" for page in persisted["pages"])
    assert all(page["vmin"] < page["vmax"] for page in persisted["pages"])
    assert {check["equation_kind"] for check in persisted["parity_checks"]} == {"heat", "wave"}
    assert all(check["passed"] is True for check in persisted["parity_checks"])
