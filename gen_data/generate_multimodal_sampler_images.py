#!/usr/bin/env python3
"""Generate pre-made observed-u heatmap images for multimodal sampler smoke tests.

This script intentionally reads raw solution grids from ``data/2D/<problem>.csv``
only.  It does not read SR target CSVs, formulas, candidate-family metadata, or
OOD grids.  The generated PNG is meant to be attached explicitly with
``--sampler_image <png>`` as additional observed evidence for the existing
sampler prompt contract.
"""

from __future__ import annotations

import argparse
import csv
import json
import struct
import zlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


DEFAULT_RAW_DIR = Path("data/2D")
DEFAULT_OUTPUT_DIR = Path(
    "data/benchmarks/multimodal_sampler_images/legacy_2d_train_heatmaps"
)


def discover_problem_names(raw_dir: Path = DEFAULT_RAW_DIR) -> list[str]:
    """Return all local raw-grid problem names, excluding OOD grids."""
    return sorted(
        path.stem
        for path in raw_dir.glob("*.csv")
        if path.is_file() and not path.stem.endswith("_ood")
    )


def read_raw_grid(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the raw ``u(t, x)`` grid CSV contract used by ``data/2D``."""
    df = pd.read_csv(csv_path, index_col=0)
    ts = df.index.to_numpy(dtype=float)
    xs = df.columns.to_numpy(dtype=float)
    values = df.to_numpy(dtype=float)
    if values.ndim != 2 or values.size == 0:
        raise ValueError(f"Raw grid must be a non-empty 2D matrix: {csv_path}")
    if ts.size != values.shape[0] or xs.size != values.shape[1]:
        raise ValueError(f"Raw grid axis sizes do not match values: {csv_path}")
    if not np.isfinite(values).any():
        raise ValueError(f"Raw grid has no finite observed u values: {csv_path}")
    return ts, xs, values


def _finite_range(values: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("No finite values available for heatmap rendering")
    return float(finite.min()), float(finite.max())


def _render_with_matplotlib(
    *,
    output_path: Path,
    ts: np.ndarray,
    xs: np.ndarray,
    values: np.ndarray,
    dpi: int,
) -> str:
    """Render a labeled heatmap when matplotlib is available."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=dpi)
    image = ax.imshow(
        values,
        aspect="auto",
        origin="lower",
        extent=(float(xs.min()), float(xs.max()), float(ts.min()), float(ts.max())),
        cmap="viridis",
    )
    ax.set_xlabel("x0")
    ax.set_ylabel("t")
    # Do not include the problem id or hidden benchmark metadata in the bitmap.
    ax.set_title("Observed training solution u(t, x0)")
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("u")
    fig.tight_layout()
    fig.savefig(output_path, format="png")
    plt.close(fig)
    return "matplotlib"


def _normalise_to_uint8(values: np.ndarray) -> np.ndarray:
    vmin, vmax = _finite_range(values)
    clean = np.nan_to_num(values, nan=vmin, posinf=vmax, neginf=vmin)
    if np.isclose(vmin, vmax):
        return np.full(clean.shape, 127, dtype=np.uint8)
    scaled = (clean - vmin) / (vmax - vmin)
    return np.clip(np.rint(scaled * 255), 0, 255).astype(np.uint8)


def _simple_viridis_like(gray: np.ndarray) -> np.ndarray:
    """Map uint8 intensity to a compact blue-green-yellow heat palette."""
    x = gray.astype(np.float32) / 255.0
    r = np.clip(1.8 * x - 0.35, 0.0, 1.0)
    g = np.clip(1.6 - np.abs(2.0 * x - 1.0), 0.0, 1.0)
    b = np.clip(1.2 - 1.5 * x, 0.0, 1.0)
    return np.dstack([r, g, b]).astype(np.float32)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _write_rgb_png(output_path: Path, rgb: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB PNG writer expects an array with shape (height, width, 3)")
    height, width, _channels = rgb.shape
    rgb_bytes = np.clip(np.rint(rgb * 255), 0, 255).astype(np.uint8)
    raw_scanlines = b"".join(
        b"\x00" + rgb_bytes[row].tobytes() for row in range(height)
    )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw_scanlines, level=9))
        + _png_chunk(b"IEND", b"")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(png)


def _render_with_stdlib_png(output_path: Path, values: np.ndarray) -> str:
    """Dependency-free fallback renderer.

    The fallback has no axis labels, but it still produces a valid heatmap PNG so
    offline payload tests and pre-generation workflows do not require matplotlib.
    """
    gray = _normalise_to_uint8(np.flipud(values))
    _write_rgb_png(output_path, _simple_viridis_like(gray))
    return "stdlib_png"


def render_heatmap_png(
    *,
    output_path: Path,
    ts: np.ndarray,
    xs: np.ndarray,
    values: np.ndarray,
    overwrite: bool = False,
    dpi: int = 160,
) -> str:
    """Render one train-only observed ``u(t, x0)`` heatmap PNG."""
    if output_path.exists() and not overwrite:
        return "existing"
    try:
        return _render_with_matplotlib(
            output_path=output_path,
            ts=ts,
            xs=xs,
            values=values,
            dpi=dpi,
        )
    except ImportError:
        return _render_with_stdlib_png(output_path, values)


def _rel(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def generate_benchmark_heatmaps(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    problems: Sequence[str] | None = None,
    overwrite: bool = False,
    dpi: int = 160,
    repo_root: Path | None = None,
) -> list[dict[str, object]]:
    """Generate train-only observed-u heatmaps and return manifest rows."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    repo_root = Path.cwd() if repo_root is None else Path(repo_root)
    selected = list(problems) if problems else discover_problem_names(raw_dir)
    if not selected:
        raise ValueError(f"No raw-grid problem CSVs found under {raw_dir}")

    rows: list[dict[str, object]] = []
    for problem in selected:
        source_csv = raw_dir / f"{problem}.csv"
        if not source_csv.exists():
            raise FileNotFoundError(f"Missing raw train grid for {problem}: {source_csv}")
        ts, xs, values = read_raw_grid(source_csv)
        output_path = output_dir / f"{problem}_train_u_heatmap.png"
        renderer = render_heatmap_png(
            output_path=output_path,
            ts=ts,
            xs=xs,
            values=values,
            overwrite=overwrite,
            dpi=dpi,
        )
        u_min, u_max = _finite_range(values)
        rows.append(
            {
                "problem": problem,
                "split": "train",
                "source_csv": _rel(source_csv, repo_root),
                "image_path": _rel(output_path, repo_root),
                "n_t": int(values.shape[0]),
                "n_x": int(values.shape[1]),
                "t_min": float(ts.min()),
                "t_max": float(ts.max()),
                "x_min": float(xs.min()),
                "x_max": float(xs.max()),
                "u_min": u_min,
                "u_max": u_max,
                "renderer": renderer,
                "llm_visible_contents": "observed train u(t,x0) heatmap only",
            }
        )

    write_manifest(rows, output_dir=output_dir)
    return rows


def write_manifest(rows: Sequence[dict[str, object]], *, output_dir: Path) -> None:
    """Write CSV and JSON manifests next to the generated image assets."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "manifest.csv"
    json_path = output_dir / "manifest.json"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")
    payload = {
        "description": (
            "Pre-generated train-only observed u(t,x0) heatmaps for the "
            "multimodal sampler offline smoke path."
        ),
        "non_leakage_contract": [
            "images are generated from raw data/2D/<problem>.csv grids only",
            "images do not include true formulas, candidate families, shape buckets, or f-target curves",
            "sampler must attach images explicitly with --sampler_image <png>",
        ],
        "rows": list(rows),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate train-only observed u(t,x0) heatmap PNGs for sampler image smoke tests."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--problem",
        action="append",
        default=[],
        help="Problem name to render. May be repeated. Defaults to all non-OOD CSVs in --raw-dir.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing PNGs.")
    parser.add_argument("--dpi", type=int, default=160, help="Matplotlib output DPI.")
    parser.add_argument("--json", action="store_true", help="Emit manifest rows as JSON.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    rows = generate_benchmark_heatmaps(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        problems=args.problem or None,
        overwrite=args.overwrite,
        dpi=args.dpi,
    )
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        print(f"Generated/verified {len(rows)} sampler heatmap image(s):")
        for row in rows:
            print(f"  - {row['problem']}: {row['image_path']} ({row['renderer']})")
        print(f"Manifest: {(args.output_dir / 'manifest.csv').as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
