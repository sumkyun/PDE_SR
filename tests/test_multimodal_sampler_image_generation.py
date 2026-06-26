from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_generator_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "gen_data"
        / "generate_multimodal_sampler_images.py"
    )
    spec = importlib.util.spec_from_file_location(
        "generate_multimodal_sampler_images", script_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_raw_grid(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "t/x,0.0,0.5,1.0",
                "0.0,0.0,1.0,0.0",
                "0.5,0.5,0.25,-0.5",
                "1.0,1.0,0.0,-1.0",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_generates_train_u_heatmap_png_and_manifest(tmp_path: Path) -> None:
    generator = _load_generator_module()
    raw_dir = tmp_path / "data" / "2D"
    output_dir = (
        tmp_path
        / "data"
        / "benchmarks"
        / "multimodal_sampler_images"
        / "legacy_2d_train_heatmaps"
    )
    _write_raw_grid(raw_dir / "TINY_001.csv")
    _write_raw_grid(raw_dir / "TINY_001_ood.csv")

    rows = generator.generate_benchmark_heatmaps(
        raw_dir=raw_dir,
        output_dir=output_dir,
        repo_root=tmp_path,
        overwrite=True,
    )

    assert [row["problem"] for row in rows] == ["TINY_001"]
    image_path = output_dir / "TINY_001_train_u_heatmap.png"
    assert image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert rows[0]["source_csv"] == "data/2D/TINY_001.csv"
    assert rows[0]["image_path"] == (
        "data/benchmarks/multimodal_sampler_images/"
        "legacy_2d_train_heatmaps/TINY_001_train_u_heatmap.png"
    )
    assert rows[0]["llm_visible_contents"] == "observed train u(t,x0) heatmap only"

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "true formulas" in manifest["non_leakage_contract"][1]
    assert manifest["rows"][0]["problem"] == "TINY_001"


def test_discover_problem_names_excludes_ood_grids(tmp_path: Path) -> None:
    generator = _load_generator_module()
    raw_dir = tmp_path / "data" / "2D"
    _write_raw_grid(raw_dir / "A.csv")
    _write_raw_grid(raw_dir / "A_ood.csv")
    _write_raw_grid(raw_dir / "B.csv")

    assert generator.discover_problem_names(raw_dir) == ["A", "B"]
