"""
Evolution chain for LLM-guided symbolic regression (Sampler + optimizer only).

This module implements the search workflow using LangGraph. The Scientist agent
present in the original DoLQ codebase has been removed; the loop is:

    make_func_list -> make_prompt -> sampler -> parse_candidates
        -> evaluate_candidates -> select_best -> update_global_best -> END
"""

import base64
import json
import mimetypes
import os
import struct
import time
import warnings
import zlib
from datetime import datetime, timezone
from typing import List, Optional, Callable, Dict, Any
from abc import ABC, abstractmethod
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph, START
from langchain_openai import ChatOpenAI
from typing_extensions import TypedDict, Annotated

# Local imports
from .config import (
    OPENROUTER_BASE_URL,
    SAMPLER_MAX_TOKENS,
    SAMPLER_TEMPERATURE,
    DEFAULT_NUM_EQUATIONS,
    PARALLEL_N_JOBS,
)
from .utils import (
    get_x_cols,
    get_func_names,
    get_target_cols,
    make_function_from_code,
    create_functions_from_codes,
)
from .optimization import (
    calculate_scores,
    run_differential_evolution,
    run_bfgs_optimization,
)
from .io_utils import get_experiment_logger


LOGGER = get_experiment_logger(__name__)

SUPPORTED_SAMPLER_IMAGE_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
}
MAX_SAMPLER_IMAGE_BYTES = 20 * 1024 * 1024
BEST_F_FEEDBACK_IMAGE_KINDS = {"best_f_plot", "best_f_xt_heatmap"}
SUPPORTED_SAMPLER_FEEDBACK_IMAGE_MODES = {"none", *BEST_F_FEEDBACK_IMAGE_KINDS}


def _is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _is_data_image_url(value: str) -> bool:
    return value.startswith("data:image/")


def _mime_type_from_data_url(value: str) -> str:
    header, _, _payload = value.partition(",")
    mime_part = header.removeprefix("data:").split(";", 1)[0]
    return mime_part or "application/octet-stream"


def _local_image_to_data_url(image_path: Path) -> tuple[str, str, int]:
    """Encode a local image as an OpenAI/OpenRouter-compatible data URL."""
    path = image_path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Sampler image input not found: {path}")
    if not path.is_file():
        raise ValueError(f"Sampler image input must be a file: {path}")

    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type not in SUPPORTED_SAMPLER_IMAGE_MIME_TYPES:
        supported = ", ".join(sorted(SUPPORTED_SAMPLER_IMAGE_MIME_TYPES))
        raise ValueError(
            f"Unsupported sampler image type for {path}: {mime_type!r}. "
            f"Supported MIME types: {supported}"
        )

    image_bytes = path.read_bytes()
    byte_count = len(image_bytes)
    if byte_count > MAX_SAMPLER_IMAGE_BYTES:
        raise ValueError(
            f"Sampler image input is too large: {path} has {byte_count} bytes "
            f"(limit {MAX_SAMPLER_IMAGE_BYTES})"
        )
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}", mime_type, byte_count


def normalize_sampler_image_inputs(
    image_inputs: Optional[List[str]],
    base_dir: Optional[Path] = None,
) -> List[str]:
    """Resolve local sampler image paths while leaving URLs/data URLs untouched."""
    normalized: List[str] = []
    for raw_value in image_inputs or []:
        value = str(raw_value)
        if _is_url(value) or _is_data_image_url(value):
            normalized.append(value)
            continue
        path = Path(value).expanduser()
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        normalized.append(str(path))
    return normalized


def image_input_to_content_block(image_input: str) -> Dict[str, Any]:
    """Convert one image reference into an OpenAI-compatible chat content block.

    ``image_input`` may be an http(s) URL, a ``data:image/...`` URL, or a local
    raster image path. Local files are encoded as data URLs so the sampler can be
    run through OpenRouter's OpenAI-compatible chat API without extra hosting.
    """
    value = str(image_input)
    if _is_url(value):
        return {"type": "image_url", "image_url": {"url": value}}
    if _is_data_image_url(value):
        mime_type = _mime_type_from_data_url(value)
        if mime_type not in SUPPORTED_SAMPLER_IMAGE_MIME_TYPES:
            supported = ", ".join(sorted(SUPPORTED_SAMPLER_IMAGE_MIME_TYPES))
            raise ValueError(
                f"Unsupported sampler data URL image type: {mime_type!r}. "
                f"Supported MIME types: {supported}"
            )
        return {"type": "image_url", "image_url": {"url": value}}

    data_url, _mime_type, _byte_count = _local_image_to_data_url(Path(value))
    return {"type": "image_url", "image_url": {"url": data_url}}


def build_sampler_image_content_blocks(
    image_inputs: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Build immutable image content blocks for sampler LLM messages."""
    return [image_input_to_content_block(value) for value in image_inputs or []]


def build_sampler_message_content(
    sampler_prompt: str,
    image_inputs: Optional[List[str]] = None,
    image_content_blocks: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Return the multimodal content list sent in the HumanMessage."""
    blocks = (
        list(image_content_blocks)
        if image_content_blocks is not None
        else build_sampler_image_content_blocks(image_inputs)
    )
    return [
        {"type": "text", "text": sampler_prompt},
        *blocks,
    ]


def summarize_sampler_image_inputs(
    image_inputs: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Create a non-base64 summary safe to store in run metadata."""
    summary: List[Dict[str, Any]] = []
    for raw_value in image_inputs or []:
        value = str(raw_value)
        if _is_url(value):
            summary.append({"source": "url", "url": value})
            continue
        if _is_data_image_url(value):
            mime_type = _mime_type_from_data_url(value)
            payload_chars = max(0, len(value.partition(",")[2]))
            summary.append(
                {
                    "source": "data_url",
                    "mime_type": mime_type,
                    "payload_chars": payload_chars,
                }
            )
            continue

        path = Path(value).expanduser()
        mime_type, _ = mimetypes.guess_type(path.name)
        summary.append(
            {
                "source": "file",
                "path": str(path),
                "mime_type": mime_type,
                "bytes": path.stat().st_size if path.exists() and path.is_file() else None,
            }
        )
    return summary


def sampler_image_input_to_provenance_record(
    image_input: str,
    *,
    attached_iteration: Optional[int],
    image_index: int,
    kind: str = "observed_u",
    source: str = "explicit_sampler_image",
) -> Dict[str, Any]:
    """Create a non-base64 provenance record for one sampler image input."""
    value = str(image_input)
    record: Dict[str, Any] = {
        "kind": kind,
        "source": source,
        "path": value,
        "attached_iteration": attached_iteration,
        "image_index": image_index,
        "mime_type": None,
        "bytes": None,
    }
    if _is_url(value):
        mime_type, _ = mimetypes.guess_type(value)
        record.update({"source": source, "url": value, "mime_type": mime_type})
        return record
    if _is_data_image_url(value):
        payload = value.partition(",")[2]
        mime_type = _mime_type_from_data_url(value)
        # Keep base64 out of JSON while still recording approximate payload size.
        padding = payload.count("=")
        byte_count = max(0, (len(payload) * 3) // 4 - padding)
        record.update(
            {
                "source": "explicit_sampler_image_data_url",
                "path": "<data_url omitted>",
                "mime_type": mime_type,
                "bytes": byte_count,
            }
        )
        return record

    path = Path(value).expanduser()
    mime_type, _ = mimetypes.guess_type(path.name)
    record.update(
        {
            "path": str(path),
            "mime_type": mime_type,
            "bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        }
    )
    return record


def build_sampler_image_provenance_records(
    image_inputs: Optional[List[str]],
    *,
    attached_iteration: Optional[int],
    start_index: int = 1,
) -> List[Dict[str, Any]]:
    """Create non-base64 provenance records for sampler image attachments."""
    return [
        sampler_image_input_to_provenance_record(
            value,
            attached_iteration=attached_iteration,
            image_index=start_index + offset,
        )
        for offset, value in enumerate(image_inputs or [])
    ]


def build_sampler_content_for_chain_state(
    chain: Any,
    state: Dict[str, Any],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Return sampler content/provenance for either modern or legacy chains.

    Strict experiment wrappers call this helper so the modern dynamic payload
    builder remains the single source of truth while older/static-image-only
    chains still emit non-base64 provenance dictionaries instead of raw strings.
    """
    dynamic_builder = getattr(chain, "build_sampler_content_for_state", None)
    if callable(dynamic_builder):
        payload = dynamic_builder(state)
        if isinstance(payload, tuple):
            content = payload[0]
            sampler_attached_images = list(payload[1] if len(payload) > 1 else [])
            final_prompt = str(
                payload[2] if len(payload) > 2 else state["sampler_prompt"]
            )
            return content, sampler_attached_images, final_prompt
        return payload, [], str(state["sampler_prompt"])

    sampler_prompt = str(state["sampler_prompt"])
    image_inputs = list(getattr(chain, "sampler_image_inputs", []) or [])
    current_iteration = state.get("current_iteration")
    content = build_sampler_message_content(
        sampler_prompt,
        image_content_blocks=getattr(chain, "sampler_image_content_blocks", []),
    )
    sampler_attached_images = build_sampler_image_provenance_records(
        image_inputs,
        attached_iteration=int(current_iteration)
        if current_iteration is not None
        else None,
    )
    return content, sampler_attached_images, sampler_prompt


def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc)
    return (
        struct.pack(">I", len(payload))
        + chunk_type
        + payload
        + struct.pack(">I", crc & 0xFFFFFFFF)
    )


def _write_rgb_png(path: Path, pixels: np.ndarray) -> None:
    """Write an RGB uint8 image as PNG using only stdlib zlib/struct."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("pixels must be a uint8 RGB array")
    height, width, _channels = pixels.shape
    raw_rows = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw_rows))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _draw_line(
    pixels: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    """Draw one clipped Bresenham line segment into an RGB image."""
    height, width, _channels = pixels.shape
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            pixels[y0, x0] = color
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _render_best_f_feedback_image_stdlib(
    x_values: np.ndarray,
    y_values: np.ndarray,
    output_path: Path,
) -> None:
    """Render a simple candidate-derived f(x0) line plot without matplotlib."""
    width, height = 640, 400
    margin_left, margin_right, margin_top, margin_bottom = 56, 24, 32, 52
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)

    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if x.size == 0:
        raise ValueError("Cannot render best-f feedback image with no finite values")
    if x.size == 1:
        x = np.asarray([x[0] - 0.5, x[0] + 0.5], dtype=float)
        y = np.asarray([y[0], y[0]], dtype=float)

    x_min, x_max = float(np.min(x)), float(np.max(x))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    if np.isclose(x_min, x_max):
        x_min -= 0.5
        x_max += 0.5
    if np.isclose(y_min, y_max):
        y_min -= 0.5
        y_max += 0.5
    y_pad = 0.08 * (y_max - y_min)
    y_min -= y_pad
    y_max += y_pad

    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom

    # Axes.
    _draw_line(pixels, plot_left, plot_top, plot_left, plot_bottom, (0, 0, 0))
    _draw_line(pixels, plot_left, plot_bottom, plot_right, plot_bottom, (0, 0, 0))

    px = plot_left + ((x - x_min) / (x_max - x_min) * (plot_right - plot_left))
    py = plot_bottom - ((y - y_min) / (y_max - y_min) * (plot_bottom - plot_top))
    points = list(zip(px.astype(int), py.astype(int)))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        _draw_line(pixels, x0, y0, x1, y1, (34, 99, 180))
        _draw_line(pixels, x0, y0 + 1, x1, y1 + 1, (34, 99, 180))

    # Small top-left color swatch communicates the plotted series even without
    # text rendering support in the fallback path.
    pixels[12:24, 12:120] = np.asarray([34, 99, 180], dtype=np.uint8)
    _write_rgb_png(output_path, pixels)


def _evaluate_best_f_values(
    *,
    code: str,
    forcing_col: str,
    params: np.ndarray,
    x_values: np.ndarray,
) -> np.ndarray:
    """Evaluate candidate-derived best f(x0) on a train-domain x-grid."""
    import inspect

    func = make_function_from_code(code, forcing_col)
    zeros = np.zeros_like(x_values, dtype=float)
    signature = inspect.signature(func)
    args = []
    for name in signature.parameters:
        if name == "params":
            args.append(params)
        elif name == "x0":
            args.append(x_values)
        elif name == "x1":
            args.append(zeros)
        else:
            args.append(zeros)
    values = np.asarray(func(*args), dtype=float)
    if values.shape == ():
        values = np.full_like(x_values, float(values), dtype=float)
    values = np.reshape(values, (-1,))
    if values.size != x_values.size:
        if values.size == 1:
            values = np.full_like(x_values, float(values[0]), dtype=float)
        else:
            raise ValueError(
                f"Best-f function returned {values.size} values for "
                f"{x_values.size} x-grid points"
            )
    return values


def _evaluate_best_f_values_on_tx_grid(
    *,
    code: str,
    forcing_col: str,
    params: np.ndarray,
    t_values: np.ndarray,
    x_values: np.ndarray,
) -> np.ndarray:
    """Evaluate candidate-derived f over a train-domain (t, x0) display grid.

    The current SR model class is normally f(x0).  Passing ``x1=t`` lets future
    or legacy candidates that explicitly use the second feature render honestly,
    while f(x0)-only candidates become constant along t.  This function uses
    only candidate code/params and display coordinates supplied by the caller;
    it does not read benchmark formulas or target forcing fields.
    """
    import inspect

    t_grid = np.asarray(t_values, dtype=float).reshape(-1)
    x_grid = np.asarray(x_values, dtype=float).reshape(-1)
    finite_t = t_grid[np.isfinite(t_grid)]
    finite_x = x_grid[np.isfinite(x_grid)]
    if finite_t.size == 0:
        raise ValueError("Cannot render best-f t-x heatmap without finite t values")
    if finite_x.size == 0:
        raise ValueError("Cannot render best-f t-x heatmap without finite x values")
    t_grid = np.unique(np.sort(finite_t))
    x_grid = np.unique(np.sort(finite_x))
    xx, tt = np.meshgrid(x_grid, t_grid, indexing="xy")

    func = make_function_from_code(code, forcing_col)
    zeros = np.zeros_like(xx, dtype=float)
    signature = inspect.signature(func)
    args = []
    for name in signature.parameters:
        if name == "params":
            args.append(params)
        elif name == "x0":
            args.append(xx)
        elif name in {"x1", "t", "time"}:
            args.append(tt)
        else:
            args.append(zeros)

    values = np.asarray(func(*args), dtype=float)
    if values.shape == ():
        return np.full_like(xx, float(values), dtype=float)
    if values.shape == xx.shape:
        return values

    values = np.squeeze(values)
    if values.shape == (x_grid.size,):
        return np.tile(values.reshape(1, -1), (t_grid.size, 1))
    if values.shape == (t_grid.size,):
        return np.tile(values.reshape(-1, 1), (1, x_grid.size))
    if values.size == 1:
        return np.full_like(xx, float(values.reshape(-1)[0]), dtype=float)
    if values.size == xx.size:
        return np.reshape(values, xx.shape)
    raise ValueError(
        f"Best-f function returned shape {values.shape} for "
        f"t-x grid shape {xx.shape}"
    )


def _render_best_f_xt_feedback_image_stdlib(
    t_values: np.ndarray,
    x_values: np.ndarray,
    field_values: np.ndarray,
    output_path: Path,
) -> None:
    """Render a simple f(t,x0) heatmap without matplotlib."""
    width, height = 640, 420
    margin_left, margin_right, margin_top, margin_bottom = 56, 44, 32, 52
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)

    field = np.asarray(field_values, dtype=float)
    finite = np.isfinite(field)
    if not np.any(finite):
        raise ValueError("Cannot render best-f t-x heatmap with no finite values")
    finite_values = field[finite]
    vmin, vmax = float(np.min(finite_values)), float(np.max(finite_values))
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
        vmin = vmin - 1.0
    norm = np.clip((field - vmin) / (vmax - vmin), 0.0, 1.0)
    norm[~finite] = 0.5

    # Compact purple -> blue -> yellow colormap, enough for feedback visuals.
    stops = np.asarray(
        [
            [68, 1, 84],
            [59, 82, 139],
            [33, 145, 140],
            [94, 201, 98],
            [253, 231, 37],
        ],
        dtype=float,
    )
    scaled = norm * (len(stops) - 1)
    lo = np.floor(scaled).astype(int)
    hi = np.clip(lo + 1, 0, len(stops) - 1)
    frac = (scaled - lo)[..., None]
    colors = (stops[lo] * (1.0 - frac) + stops[hi] * frac).astype(np.uint8)

    plot_left = margin_left
    plot_right = width - margin_right
    plot_top = margin_top
    plot_bottom = height - margin_bottom
    plot_h = plot_bottom - plot_top + 1
    plot_w = plot_right - plot_left + 1
    row_idx = np.linspace(0, colors.shape[0] - 1, plot_h).astype(int)
    col_idx = np.linspace(0, colors.shape[1] - 1, plot_w).astype(int)
    # Flip vertically so increasing t is visually upward, matching origin=lower.
    heat = colors[row_idx[:, None], col_idx[None, :]][::-1]
    pixels[plot_top : plot_bottom + 1, plot_left : plot_right + 1] = heat

    _draw_line(pixels, plot_left, plot_top, plot_left, plot_bottom, (0, 0, 0))
    _draw_line(pixels, plot_left, plot_bottom, plot_right, plot_bottom, (0, 0, 0))

    # Colorbar swatch.
    bar_left, bar_right = width - 30, width - 16
    bar = np.linspace(1.0, 0.0, plot_h)
    scaled_bar = bar * (len(stops) - 1)
    lo_bar = np.floor(scaled_bar).astype(int)
    hi_bar = np.clip(lo_bar + 1, 0, len(stops) - 1)
    frac_bar = (scaled_bar - lo_bar)[:, None]
    bar_colors = (
        stops[lo_bar] * (1.0 - frac_bar) + stops[hi_bar] * frac_bar
    ).astype(np.uint8)
    pixels[plot_top : plot_bottom + 1, bar_left:bar_right] = bar_colors[:, None, :]

    # Red warning stripe: fallback has no text renderer, so this marks the image
    # as a caution/non-ground-truth diagnostic artifact.
    pixels[12:22, 12:160] = np.asarray([140, 35, 35], dtype=np.uint8)
    _write_rgb_png(output_path, pixels)


def render_best_f_feedback_image(
    *,
    best_ode_system: Dict[str, Any],
    forcing_col: str,
    x_values: np.ndarray,
    output_path: Path,
    attached_iteration: Optional[int] = None,
    image_index: int = 1,
    source_best_iteration: Optional[int] = None,
    source_score: Optional[float] = None,
    source_score_name: str = "train_mse",
) -> Dict[str, Any]:
    """Render candidate-derived best fitted f(x0) and return provenance.

    The plot is computed only from ``best_ode_system`` code/params and the
    train-domain x-grid supplied by the caller. It intentionally does not read
    benchmark formulas, OOD data, or hidden target metadata.
    """
    codes = best_ode_system.get("codes", {}) or {}
    dim_params = best_ode_system.get("dim_params", {}) or {}
    code = str(codes.get(forcing_col) or "")
    if not code:
        raise ValueError(f"best_ode_system has no code for forcing column {forcing_col}")
    params = np.asarray(dim_params.get(forcing_col, []), dtype=float)
    x_grid = np.asarray(x_values, dtype=float).reshape(-1)
    finite_x = x_grid[np.isfinite(x_grid)]
    if finite_x.size == 0:
        raise ValueError("Cannot render best-f feedback image without finite x values")
    x_grid = np.unique(np.sort(finite_x))
    y_values = _evaluate_best_f_values(
        code=code,
        forcing_col=forcing_col,
        params=params,
        x_values=x_grid,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = "stdlib_png_line"
    try:
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=100)
        ax.plot(x_grid, y_values, color="#2263b4", linewidth=2)
        ax.set_title("best fitted f(x0) so far")
        ax.set_xlabel("x0 (train domain)")
        ax.set_ylabel("candidate-derived f(x0)")
        ax.text(
            0.02,
            0.02,
            "not ground truth",
            transform=ax.transAxes,
            fontsize=9,
            color="#7a1f1f",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        fig.tight_layout()
        fig.savefig(output_path, format="png")
        plt.close(fig)
        renderer = "matplotlib"
    except Exception as exc:  # pragma: no cover - exercised by monkeypatch tests.
        LOGGER.warning(
            "Falling back to stdlib PNG renderer for best-f feedback image: %s",
            exc,
        )
        _render_best_f_feedback_image_stdlib(x_grid, y_values, output_path)

    source_score_value = None
    if source_score is not None:
        try:
            source_score_value = float(source_score)
            if not np.isfinite(source_score_value):
                source_score_value = None
        except (TypeError, ValueError):
            source_score_value = None

    return {
        "kind": "best_f_plot",
        "source": "best_ode_system",
        "path": str(output_path),
        "attached_iteration": attached_iteration,
        "image_index": image_index,
        "source_best_iteration": source_best_iteration,
        "source_score": source_score_value,
        "source_score_name": source_score_name,
        "forcing_col": forcing_col,
        "source_code": code,
        "renderer": renderer,
        "mime_type": "image/png",
        "bytes": output_path.stat().st_size if output_path.exists() else None,
    }


def render_best_f_xt_feedback_image(
    *,
    best_ode_system: Dict[str, Any],
    forcing_col: str,
    t_values: np.ndarray,
    x_values: np.ndarray,
    output_path: Path,
    attached_iteration: Optional[int] = None,
    image_index: int = 1,
    source_best_iteration: Optional[int] = None,
    source_score: Optional[float] = None,
    source_score_name: str = "train_mse",
) -> Dict[str, Any]:
    """Render candidate-derived best fitted f over a train (t, x0) grid.

    This is a visual feedback representation for the current run, not ground
    truth and not a claim that the current model class recovers arbitrary
    time-dependent forcing.  For f(x0)-only candidates, the heatmap is expected
    to be constant along the t axis.
    """
    codes = best_ode_system.get("codes", {}) or {}
    dim_params = best_ode_system.get("dim_params", {}) or {}
    code = str(codes.get(forcing_col) or "")
    if not code:
        raise ValueError(f"best_ode_system has no code for forcing column {forcing_col}")
    params = np.asarray(dim_params.get(forcing_col, []), dtype=float)

    t_grid = np.asarray(t_values, dtype=float).reshape(-1)
    x_grid = np.asarray(x_values, dtype=float).reshape(-1)
    t_grid = np.unique(np.sort(t_grid[np.isfinite(t_grid)]))
    x_grid = np.unique(np.sort(x_grid[np.isfinite(x_grid)]))
    if t_grid.size == 0:
        raise ValueError("Cannot render best-f t-x feedback image without finite t values")
    if x_grid.size == 0:
        raise ValueError("Cannot render best-f t-x feedback image without finite x values")
    field_values = _evaluate_best_f_values_on_tx_grid(
        code=code,
        forcing_col=forcing_col,
        params=params,
        t_values=t_grid,
        x_values=x_grid,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    renderer = "stdlib_png_heatmap"
    try:
        import matplotlib.pyplot as plt  # type: ignore

        fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=100)
        image = ax.imshow(
            field_values,
            origin="lower",
            aspect="auto",
            extent=[
                float(np.min(x_grid)),
                float(np.max(x_grid)),
                float(np.min(t_grid)),
                float(np.max(t_grid)),
            ],
            cmap="viridis",
        )
        ax.set_title("best fitted f(t,x0) visual so far")
        ax.set_xlabel("x0 (train domain)")
        ax.set_ylabel("t (train domain)")
        fig.colorbar(image, ax=ax, label="candidate-derived f")
        ax.text(
            0.02,
            0.02,
            "not ground truth; current model may be f(x0)",
            transform=ax.transAxes,
            fontsize=8,
            color="#7a1f1f",
            bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
        )
        fig.tight_layout()
        fig.savefig(output_path, format="png")
        plt.close(fig)
        renderer = "matplotlib"
    except Exception as exc:  # pragma: no cover - exercised by monkeypatch tests.
        LOGGER.warning(
            "Falling back to stdlib PNG renderer for best-f t-x feedback image: %s",
            exc,
        )
        _render_best_f_xt_feedback_image_stdlib(
            t_grid,
            x_grid,
            field_values,
            output_path,
        )

    source_score_value = None
    if source_score is not None:
        try:
            source_score_value = float(source_score)
            if not np.isfinite(source_score_value):
                source_score_value = None
        except (TypeError, ValueError):
            source_score_value = None

    return {
        "kind": "best_f_xt_heatmap",
        "source": "best_ode_system",
        "path": str(output_path),
        "attached_iteration": attached_iteration,
        "image_index": image_index,
        "source_best_iteration": source_best_iteration,
        "source_score": source_score_value,
        "source_score_name": source_score_name,
        "forcing_col": forcing_col,
        "source_code": code,
        "renderer": renderer,
        "mime_type": "image/png",
        "bytes": output_path.stat().st_size if output_path.exists() else None,
        "grid_shape": [int(field_values.shape[0]), int(field_values.shape[1])],
        "t_min": float(np.min(t_grid)),
        "t_max": float(np.max(t_grid)),
        "x_min": float(np.min(x_grid)),
        "x_max": float(np.max(x_grid)),
        "visual_semantics": (
            "candidate-derived best-so-far f evaluated on the train t-x grid; "
            "not ground truth; current f(x0) candidates may be constant along t"
        ),
    }


def should_log_score_improvement(previous_score: float, current_score: float) -> bool:
    """Return True for improvements large enough to be useful in human logs."""
    if not (np.isfinite(previous_score) and np.isfinite(current_score)):
        return True
    return not np.isclose(previous_score, current_score, rtol=1e-12, atol=1e-15)


def _format_optimized_system_lines(
    system: Optional[Dict[str, Any]],
    col_to_label: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Format an optimized ODE/PDE system for LLM-visible evidence blocks.

    The sampler is allowed to see optimized *attempts* and scalar scores, but not
    hidden benchmark answers.  This helper keeps that evidence formatting shared
    between the global-best and previous-attempt prompt sections.
    """
    if not system:
        return ["No available optimized attempt."]

    from .utils import code_to_equation

    label_map = col_to_label or {}
    codes = system.get("codes", {}) or {}
    params = system.get("dim_params", {}) or {}
    scores = system.get("dim_scores", {}) or {}
    if not codes:
        return ["No valid equation."]

    lines: List[str] = []
    for dim_name in sorted(codes.keys()):
        code = codes.get(dim_name)
        p_list = params.get(dim_name, [])
        mse = scores.get(dim_name, float("inf"))
        label = label_map.get(dim_name, dim_name)
        try:
            has_params = len(p_list) > 0
        except TypeError:
            has_params = False
        if code and has_params:
            eq_str = code_to_equation(code, label, p_list)
            lines.append(f"{eq_str}   (MSE: {float(mse):.6e})")
        else:
            lines.append(f"{label}: No valid equation")
    return lines


def build_attempt_evidence_prompt(
    best_ode_system: Optional[Dict[str, Any]] = None,
    previous_generation_ode_system: Optional[Dict[str, Any]] = None,
    col_to_label: Optional[Dict[str, str]] = None,
) -> str:
    """Build sampler-visible optimized-attempt evidence.

    Includes both the monotonic best-so-far anchor and the immediate previous
    generation attempt when available.  This is observable run evidence, not
    hidden-answer metadata.
    """
    sections: List[str] = []
    if best_ode_system:
        sections.append(
            "\n".join(
                [
                    "[Best Attempt So Far (Optimized Params + MSE)]",
                    *_format_optimized_system_lines(best_ode_system, col_to_label),
                ]
            )
        )
    if previous_generation_ode_system:
        sections.append(
            "\n".join(
                [
                    "[Previous Attempt (Optimized Params + MSE)]",
                    *_format_optimized_system_lines(
                        previous_generation_ode_system, col_to_label
                    ),
                ]
            )
        )

    if sections:
        usage_lines = ["[How to use these results]"]
        if best_ode_system:
            usage_lines.append(
                "- Treat the Best Attempt So Far as the performance anchor to improve upon."
            )
        if previous_generation_ode_system:
            usage_lines.append(
                "- Treat the Previous Attempt as immediate evidence about the most recent structural change."
            )
        if best_ode_system and previous_generation_ode_system:
            usage_lines.append(
                "- If the Previous Attempt is worse than the Best Attempt So Far, do not treat it as successful; identify the structural change that regressed."
            )
        if col_to_label and "g" in set(col_to_label.values()):
            usage_lines.append(
                "- The reported g line is the fitted scalar Robin boundary constant, not a sampler target; use it only as boundary-fit diagnostic evidence while proposing f."
            )
        sections.append("\n".join(usage_lines))

    return "\n\n".join(sections).strip()


# ==============================================================================
# Module-level helper function for parallel candidate evaluation (pickle-safe)
# ==============================================================================
def _evaluate_single_candidate(args):
    """Evaluate a single candidate function with DE and BFGS optimization.

    Defined at module level for pickle compatibility with multiprocessing.Pool.

    Args:
        args: Tuple of (code_str, func_name, df_train_dict, y_true, n_params,
              use_de, de_tol, bfgs_tol, cand_original)
              func_name: Function name (e.g., 'x0_t').
                         Note: Also used as DataFrame column name for target data access.
              n_params: Number of params the code actually uses (from terms_to_function_code return value, can exceed MAX_PARAMS)

    Returns:
        Dict with candidate info, score, optimized_params, and opt_details
    """
    from .utils import make_function_from_code

    (
        code_str,
        func_name,
        df_train_dict,
        y_true,
        n_params,
        use_de,
        de_tol,
        bfgs_tol,
        cand_original,
    ) = args
    df_train = pd.DataFrame(df_train_dict)

    opt_details = {}  # Store loss and params for each method

    try:
        func = make_function_from_code(code_str, func_name)
        candidates = []

        # 1. Pure BFGS (Always check)
        init_params_ones = np.ones(n_params)
        bfgs_params = run_bfgs_optimization(
            func, df_train, y_true, init_params_ones, tol=bfgs_tol
        )
        bfgs_score_res = calculate_scores(
            func_list=[func],
            params_list=[bfgs_params],
            df_dict={"train": df_train},
            dt_cols=[func_name],
        )
        bfgs_score = bfgs_score_res["train"][0]
        candidates.append(
            {"score": bfgs_score, "params": bfgs_params, "method": "BFGS"}
        )

        opt_details["BFGS"] = {
            "loss": bfgs_score,
            "params": bfgs_params.tolist()
            if isinstance(bfgs_params, np.ndarray)
            else bfgs_params,
        }

        if use_de:
            # 2. Differential Evolution
            de_params, de_score = run_differential_evolution(
                func, df_train, y_true, max_params=n_params, tol=de_tol
            )
            candidates.append({"score": de_score, "params": de_params, "method": "DE"})

            opt_details["DE"] = {
                "loss": de_score,
                "params": de_params.tolist()
                if isinstance(de_params, np.ndarray)
                else de_params,
            }

            # 3. DE + BFGS (Hybrid)
            hybrid_params = run_bfgs_optimization(
                func, df_train, y_true, de_params, tol=bfgs_tol
            )
            hybrid_score_res = calculate_scores(
                func_list=[func],
                params_list=[hybrid_params],
                df_dict={"train": df_train},
                dt_cols=[func_name],
            )
            hybrid_score = hybrid_score_res["train"][0]
            candidates.append(
                {"score": hybrid_score, "params": hybrid_params, "method": "DE+BFGS"}
            )

            opt_details["DE+BFGS"] = {
                "loss": hybrid_score,
                "params": hybrid_params.tolist()
                if isinstance(hybrid_params, np.ndarray)
                else hybrid_params,
            }

        # Select best based on score (minimized)
        best_candidate = min(candidates, key=lambda x: x["score"])

        best_score = best_candidate["score"]
        best_params = best_candidate["params"]
        best_method = best_candidate["method"]

        return {
            **cand_original,
            "score": best_score,
            "optimized_params": best_params,
            "optimization_method": best_method,
            "opt_details": opt_details,
        }

    except Exception as e:
        LOGGER.exception("Error evaluating candidate for %s: %s", func_name, e)
        return {
            **cand_original,
            "score": 1e10,
            "optimized_params": np.ones(n_params),
            "optimization_method": "error",
            "opt_details": {},
        }


from .prompt import make_sampler_ODE_prompt
from .with_structured_output import create_function_output_class

warnings.filterwarnings("ignore")
load_dotenv(".env")


def get_openrouter_api_key() -> Optional[str]:
    """Return the OpenRouter key from supported environment variable names."""
    return (
        os.getenv("OPENROUTER_API_KEY")
        or os.getenv("OPEN_ROUTER_API_KEY")
        or os.getenv("KEY")
    )


openrouter_api_key = get_openrouter_api_key()


def init_score(
    evo, init_func_str_list: List[str], df_dict: dict, params_list: List
) -> dict:
    """Calculate initial scores for given function strings.

    Args:
        evo: Evolution chain instance
        init_func_str_list: List of initial function code strings
        df_dict: Dictionary of DataFrames
        params_list: List of parameter arrays

    Returns:
        Dictionary with scores for each dataset
    """
    func_names = evo.get_func_names()
    target_cols = evo.get_target_cols()
    func_list = [
        make_function_from_code(code_str, func_names[idx])
        for idx, code_str in enumerate(init_func_str_list)
    ]

    # Ensure params are numpy arrays
    params_numpy = [
        np.array(p) if not isinstance(p, np.ndarray) else p for p in params_list
    ]

    score_dict = calculate_scores(func_list, params_numpy, df_dict, target_cols)
    return score_dict


class RuntimeMetrics(TypedDict, total=False):
    started_at: Optional[str]
    ended_at: Optional[str]
    elapsed_seconds: Optional[float]
    started_at_monotonic: Optional[float]
    ended_at_monotonic: Optional[float]
    process_cpu_seconds_start: Optional[float]
    process_cpu_seconds_end: Optional[float]
    process_cpu_seconds_delta: Optional[float]


def _process_cpu_seconds() -> float:
    return time.process_time()


def start_runtime_metrics() -> RuntimeMetrics:
    started_at = datetime.now(timezone.utc).isoformat()
    started_at_monotonic = time.perf_counter()
    process_cpu_seconds_start = _process_cpu_seconds()
    return {
        "started_at": started_at,
        "ended_at": None,
        "elapsed_seconds": None,
        "started_at_monotonic": started_at_monotonic,
        "ended_at_monotonic": None,
        "process_cpu_seconds_start": process_cpu_seconds_start,
        "process_cpu_seconds_end": None,
        "process_cpu_seconds_delta": None,
    }


def finish_runtime_metrics(runtime_metrics: Dict[str, Any]) -> RuntimeMetrics:
    ended_at = datetime.now(timezone.utc).isoformat()
    ended_at_monotonic = time.perf_counter()
    process_cpu_seconds_end = _process_cpu_seconds()
    started_at_monotonic = runtime_metrics.get("started_at_monotonic")
    process_cpu_seconds_start = runtime_metrics.get("process_cpu_seconds_start")
    return {
        **runtime_metrics,
        "ended_at": ended_at,
        "elapsed_seconds": ended_at_monotonic - started_at_monotonic
        if started_at_monotonic is not None
        else None,
        "ended_at_monotonic": ended_at_monotonic,
        "process_cpu_seconds_end": process_cpu_seconds_end,
        "process_cpu_seconds_delta": process_cpu_seconds_end - process_cpu_seconds_start
        if process_cpu_seconds_start is not None
        else None,
    }


class GraphState(TypedDict, total=False):
    """State definition for the evolution graph."""

    ### Initial state
    initial_state: Annotated[Optional[dict], "Initial state"]

    ### Boolean flags (served from main.py)
    use_var_desc: Annotated[bool, "Whether to use variable description"]
    use_differential_evolution: Annotated[
        bool, "Whether to use Differential Evolution"
    ]

    ### Iteration tracking (served from main.py)
    current_iteration: Annotated[Optional[int], "Current iteration number (1-based)"]
    total_iterations: Annotated[Optional[int], "Total number of iterations"]

    ### served from main.py
    generated_code: Annotated[Optional[List[str]], "Generated Python function strings"]
    describe: Annotated[Optional[str], "Variable/System description string"]
    score: Annotated[
        Optional[Dict[str, List[float]]], "MSE scores (train/test_id/test_ood)"
    ]

    ### made by evolution_chain
    sampler_prompt: Annotated[Optional[str], "Full prompt string sent to LLM"]
    sampler_prompt_sent: Annotated[
        Optional[str],
        "Exact final sampler prompt sent to the LLM after dynamic visual labels",
    ]
    sampler_attached_images: Annotated[
        Optional[List[Dict[str, Any]]],
        "Non-base64 provenance records for images attached to the sampler call",
    ]
    func_list: Annotated[
        Optional[List[Callable]], "Executable function objects compiled from code"
    ]
    params_list: Annotated[
        Optional[List[np.ndarray]], "Optimized parameters (numpy arrays)"
    ]
    error_occurred: Annotated[bool, "Flag indicating if an error occurred in the chain"]
    total_error_count: Annotated[int, "Total accumulated errors during evolution"]
    sampler_output: Annotated[
        Optional[Dict[str, Any]], "Raw structured output from functional generation"
    ]
    raw_candidates: Annotated[
        Optional[List[Dict[str, Any]]], "List of system pairs"
    ]

    ### system-based fields
    evaluated_candidates: Annotated[
        Optional[List[Dict[str, Any]]], "List of evaluated system pairs"
    ]
    best_ode_system: Annotated[
        Optional[Dict[str, Any]], "Best system (codes, dim_scores, combined_mse)"
    ]
    current_ode_system: Annotated[
        Optional[Dict[str, Any]], "Current iteration's best system"
    ]
    previous_generation_ode_system: Annotated[
        Optional[Dict[str, Any]],
        "Previous iteration's batch-best system; shown to the Sampler as the previous attempt",
    ]
    hypothesis_guidance: Annotated[
        Optional[str],
        "Optional post-evaluation hypothesis guidance from the previous iteration",
    ]
    hypothesis_feedback: Annotated[
        Optional[Dict[str, Any]],
        "Optional structured hypothesis feedback record from the previous iteration",
    ]
    best_iteration_per_dim: Annotated[
        Optional[Dict[str, int]],
        "Iteration number where the best equation for each dimension was found",
    ]

    ### Logging
    token_usage: Annotated[
        Optional[Dict[str, Dict[str, int]]], "Token usage stats for this iteration"
    ]
    iteration_runtime_metrics: Annotated[
        Optional[RuntimeMetrics], "Per-iteration runtime metrics"
    ]
    stage_runtime_metrics: Annotated[
        Optional[Dict[str, RuntimeMetrics]],
        "Per-stage runtime metrics keyed by node name",
    ]
    runtime_metrics_history: Annotated[
        Optional[List[RuntimeMetrics]], "Optional runtime metric snapshots/history"
    ]


class EvolutionBase(ABC):
    """Abstract base class for evolution chain with error handling."""

    @abstractmethod
    def handle_error(
        self, error: Exception, state: GraphState, func_name: str = ""
    ) -> GraphState:
        """Handle errors during node execution."""
        pass


def safe_node(func: Callable) -> Callable:
    """Decorator to wrap node functions with error handling."""

    @wraps(func)
    def wrapper(self, state: GraphState, *args, **kwargs) -> GraphState:
        stage_name = func.__name__
        stage_metrics = start_runtime_metrics()
        try:
            result = func(self, state, *args, **kwargs)
            finished_stage_metrics = finish_runtime_metrics(stage_metrics)
            stage_runtime_metrics = dict(
                result.get("stage_runtime_metrics")
                or state.get("stage_runtime_metrics")
                or {}
            )
            stage_runtime_metrics[stage_name] = finished_stage_metrics
            return {**result, "stage_runtime_metrics": stage_runtime_metrics}
        except Exception as e:
            finished_stage_metrics = finish_runtime_metrics(stage_metrics)
            stage_runtime_metrics = dict(state.get("stage_runtime_metrics") or {})
            stage_runtime_metrics[stage_name] = finished_stage_metrics
            error_state = {**state, "stage_runtime_metrics": stage_runtime_metrics}
            return self.handle_error(e, error_state, func_name=stage_name)

    return wrapper


class evolution_chain(EvolutionBase):
    """Main evolution chain class for LLM-guided symbolic regression."""

    def __init__(
        self,
        df_train: pd.DataFrame,
        df_test_id: pd.DataFrame,
        df_test_ood: pd.DataFrame,
        max_params: int,
        dim: int,
        num_equations: int = DEFAULT_NUM_EQUATIONS,
        de_tolerance: float = None,
        bfgs_tolerance: float = None,
        use_gt: bool = False,
        sampler_model_name: str = "google/gemini-2.5-flash-lite",
        eval_mode: str = "residual",
        raw_grids: Optional[dict] = None,
        problem_name: Optional[str] = None,
        solver_cfg: Optional[dict] = None,
        pde_params_loader: Optional[Callable[[str], dict]] = None,
        sampler_node: Optional[Callable[..., GraphState]] = None,
        sampler_prompt_builder: Optional[Callable[..., str]] = None,
        validate_terms_fn: Optional[Callable[..., tuple[bool, str]]] = None,
        post_select_best_hook: Optional[Callable[..., GraphState]] = None,
        sampler_api_key: Optional[str] = None,
        sampler_image_inputs: Optional[List[str]] = None,
        sampler_feedback_image_mode: str = "none",
        sampler_feedback_dir: Optional[Path] = None,
    ):
        """Initialize evolution chain.

        Args:
            df_train: Training dataframe
            df_test_id: In-distribution test dataframe
            df_test_ood: Out-of-distribution test dataframe
            max_params: Maximum number of parameters allowed
            dim: Dimension of the system
            num_equations: Number of equations in the system
            de_tolerance: Differential Evolution tolerance
            bfgs_tolerance: BFGS Optimization tolerance
            use_gt: Whether to use ground truth targets (x*_t_gt)
            sampler_model_name: Model name for Sampler LLM
            eval_mode: Evaluation mode, "residual" (default), "forward", or
                "joint_forward". Forward-like modes score candidates by solving
                the PDE and comparing u to the observed grid (system-level
                u-MSE), instead of finite-difference residual targets.
            raw_grids: Raw 2D solution grids (from data_loader.load_raw_grids),
                required when eval_mode == "forward".
            problem_name: Problem name used to read PDE parameters from
                data/json/<problem_name>.json (forward mode only).
            solver_cfg: Optional solver configuration passed to ForwardFitter.
            pde_params_loader: Optional explicit PDE-parameter provider.
            sampler_node: Optional sampler node injected by experiment runners.
            sampler_prompt_builder: Optional prompt builder injected by
                experiment runners.
            validate_terms_fn: Optional term validator injected by experiment
                runners.
            post_select_best_hook: Optional hook that augments select_best output
                after candidate evaluation (for example, hypothesis feedback).
            sampler_api_key: Optional explicit API key for the sampler LLM.
            sampler_image_inputs: Optional image references appended to every
                sampler message. Each entry may be a local image path, an http(s)
                URL, or a data:image URL.
            sampler_feedback_image_mode: "none" preserves legacy image behavior;
                "best_f_plot" attaches candidate-derived best-f visual feedback
                after iteration 1; "best_f_xt_heatmap" attaches a
                candidate-derived train-grid f(t,x0)-style heatmap after
                iteration 1.
            sampler_feedback_dir: Optional directory for generated feedback PNGs
                and their manifest. It can also be set later via
                set_sampler_feedback_dir once the run log directory exists.
        """
        self.df_train = df_train
        self.df_test_id = df_test_id
        self.df_test_ood = df_test_ood
        self.max_params = max_params
        self.sampler_model_name = sampler_model_name
        self.dim = dim
        self.num_equations = num_equations
        self.de_tolerance = de_tolerance
        self.bfgs_tolerance = bfgs_tolerance
        self.use_gt = use_gt

        # Evaluation mode wiring. "residual" keeps the original behavior; in
        # forward-like modes we build a fitter that solves the PDE and scores u
        # directly (see docs/evaluation.md).
        self.eval_mode = eval_mode
        self.raw_grids = raw_grids
        self.problem_name = problem_name
        self.solver_cfg = solver_cfg
        self.pde_params_loader = pde_params_loader
        self.sampler_node = sampler_node
        self.sampler_prompt_builder = sampler_prompt_builder
        self.validate_terms_fn = validate_terms_fn
        self.post_select_best_hook = post_select_best_hook
        self.sampler_api_key = sampler_api_key or get_openrouter_api_key() or openrouter_api_key
        self.sampler_image_inputs = list(sampler_image_inputs or [])
        sampler_feedback_image_mode = str(sampler_feedback_image_mode or "none")
        if sampler_feedback_image_mode not in SUPPORTED_SAMPLER_FEEDBACK_IMAGE_MODES:
            supported = ", ".join(sorted(SUPPORTED_SAMPLER_FEEDBACK_IMAGE_MODES))
            raise ValueError(
                f"Unsupported sampler_feedback_image_mode "
                f"{sampler_feedback_image_mode!r}; supported: {supported}"
            )
        self.sampler_feedback_image_mode = sampler_feedback_image_mode
        self.sampler_feedback_dir = (
            Path(sampler_feedback_dir) if sampler_feedback_dir is not None else None
        )
        self.sampler_image_content_blocks = build_sampler_image_content_blocks(
            self.sampler_image_inputs
        )
        if self.sampler_image_content_blocks:
            LOGGER.info(
                "[Sampler Multimodal] Attaching %s image input(s) to each sampler call.",
                len(self.sampler_image_content_blocks),
            )
        self.forward_fitter = None
        if self.eval_mode in {"forward", "joint_forward"}:
            try:
                from . import pde_solver
            except ImportError:
                import pde_solver  # type: ignore

            pde_param_loader = self.pde_params_loader or self._load_pde_params
            pde_params = pde_param_loader(problem_name)
            fitter_cls = (
                pde_solver.JointForwardFitter
                if self.eval_mode == "joint_forward"
                else pde_solver.ForwardFitter
            )
            self.forward_fitter = fitter_cls(raw_grids, pde_params, solver_cfg)

        # The LLM only proposes terms for the forcing f. The boundary constant g is
        # NOT a term list — it is auto-filled as a single constant by the system.
        #   f -> forcing column (x0_t, LLM proposes terms)
        #   g -> boundary column (x1_t, auto constant ["1"])
        internal = self.get_func_names()  # sorted, e.g. ['x0_t', 'x1_t']
        if self.dim == 2:
            self.col_to_label = {internal[0]: "f", internal[1]: "g"}
            self.llm_field_names = ["f"]                 # only f is asked of the LLM
            self.llm_field_to_col = {"f": internal[0]}   # f -> x0_t
            self.const_cols = internal[1:]               # x1_t auto-filled as constant
        else:
            self.col_to_label = {n: n for n in internal}
            self.llm_field_names = list(internal)
            self.llm_field_to_col = {n: n for n in internal}
            self.const_cols = []

        # Sampler LLM (Term Generation)
        self.llm = ChatOpenAI(
            model=sampler_model_name,
            api_key=self.sampler_api_key,
            base_url=OPENROUTER_BASE_URL,
            max_tokens=SAMPLER_MAX_TOKENS,
            verbose=True,
            temperature=SAMPLER_TEMPERATURE,
        )

        self.graph = StateGraph(GraphState)

    @staticmethod
    def _load_pde_params(problem_name: Optional[str]) -> dict:
        """Read PDE parameters {alpha, beta, gamma, s, lam} from the metadata JSON.

        Reads ``data/json/<problem_name>.json`` and maps the stored names
        (s_left/lambda_left) to the short names the forward solver expects.
        """
        import json

        if not problem_name:
            raise ValueError("problem_name is required for forward eval mode")
        meta_path = os.path.join("data", "json", f"{problem_name}.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        p = meta.get("parameters", {})
        category = str(meta.get("category", "")).lower()
        eq = " ".join((meta.get("equation") or {}).get("python", []))
        equation_kind = "wave" if "wave" in category or "u_tt" in eq else "heat"
        return {
            "alpha": p.get("alpha"),
            "beta": p.get("beta"),
            "gamma": p.get("gamma"),
            "s": p.get("s_left", 1.0),
            "lam": p.get("lambda_left", 1.0),
            "equation_kind": equation_kind,
        }

    def set_sampler_feedback_dir(self, feedback_dir: Path | str) -> None:
        """Set the directory used for generated sampler feedback PNG artifacts."""
        self.sampler_feedback_dir = Path(feedback_dir)
        self.sampler_feedback_dir.mkdir(parents=True, exist_ok=True)

    def get_x_cols(self) -> List[str]:
        """Get x column names from training data."""
        return get_x_cols(self.df_train)

    def get_func_names(self) -> List[str]:
        """Get function names (always x*_t, regardless of use_gt)."""
        return get_func_names(self.df_train)

    def get_target_cols(self) -> List[str]:
        """Get target column names from training data (x*_t or x*_t_gt based on use_gt)."""
        return get_target_cols(self.df_train, use_gt=self.use_gt)

    def handle_error(
        self, error: Exception, state: GraphState, func_name: str = ""
    ) -> GraphState:
        """Handle errors by logging and reverting to initial state."""
        LOGGER.exception("Error occurred in %s: %s", func_name, error)
        initial_state = state.get("initial_state", state)
        current_errors = state.get("total_error_count", 0)
        stage_runtime_metrics = dict(initial_state.get("stage_runtime_metrics") or {})
        stage_runtime_metrics.update(state.get("stage_runtime_metrics") or {})
        return {
            **initial_state,
            "error_occurred": True,
            "initial_state": initial_state,
            "total_error_count": current_errors + 1,
            "stage_runtime_metrics": stage_runtime_metrics,
        }

    @safe_node
    def make_func_list(self, state: GraphState) -> GraphState:
        """Create function list from state."""
        # Evaluate error state and restore initial state if needed
        if state.get("error_occurred", False) and state.get("initial_state"):
            state = {**state.get("initial_state"), "error_occurred": False}

        func_names = self.get_func_names()
        initial_state = state

        func_list = create_functions_from_codes(state["generated_code"], func_names)

        return {
            **state,
            "func_list": func_list,
            "initial_state": initial_state,
            "error_occurred": False,
        }

    @safe_node
    def make_prompt(self, state: GraphState) -> GraphState:
        """Generate the Sampler prompt from state."""
        x_cols = self.get_x_cols()
        describe = state.get("describe", "")

        # Format observable optimized attempts.  The global best is the
        # performance anchor; the previous generation is the most recent
        # structural evidence.  Both are LLM-visible run evidence, not hidden
        # benchmark answers.
        previous_attempt_str = build_attempt_evidence_prompt(
            best_ode_system=state.get("best_ode_system"),
            previous_generation_ode_system=state.get(
                "previous_generation_ode_system"
            ),
            col_to_label=self.col_to_label,
        )

        hypothesis_guidance = str(state.get("hypothesis_guidance") or "").strip()
        if hypothesis_guidance:
            if previous_attempt_str:
                previous_attempt_str += "\n\n"
            previous_attempt_str += hypothesis_guidance

        prompt_builder = self.sampler_prompt_builder or make_sampler_ODE_prompt
        prompt = prompt_builder(
            x_cols=x_cols,
            func_names=", ".join(self.llm_field_names),
            max_params=self.max_params,
            describe=describe,
            dim=self.dim,
            previous_attempt_str=previous_attempt_str,
            field_names=self.llm_field_names,
            candidate_count=self.num_equations,
        )

        return {**state, "sampler_prompt": prompt}

    def _feedback_forcing_col(self) -> Optional[str]:
        """Return the forcing column used for best-f visual feedback."""
        if "f" in self.llm_field_to_col:
            return self.llm_field_to_col["f"]
        func_names = self.get_func_names()
        return func_names[0] if func_names else None

    def _feedback_x_values(self) -> np.ndarray:
        """Return sorted unique train-domain x0 values for visual feedback."""
        x_col = "x0" if "x0" in self.df_train.columns else None
        if x_col is None:
            x_cols = self.get_x_cols()
            x_col = x_cols[0] if x_cols else None
        if x_col is None:
            raise ValueError("Cannot build best-f feedback without an x column")
        values = np.asarray(self.df_train[x_col].values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError("Cannot build best-f feedback with no finite x values")
        return np.unique(np.sort(values))

    def _feedback_tx_grid(self) -> tuple[np.ndarray, np.ndarray, str]:
        """Return train-domain (t, x0) display grid for heatmap feedback."""
        raw_grids = getattr(self, "raw_grids", None) or {}
        in_dist_grid = raw_grids.get("in_dist") if isinstance(raw_grids, dict) else None
        if in_dist_grid is not None:
            try:
                t_values, x_values, _u_values = in_dist_grid
                t_grid = np.asarray(t_values, dtype=float).reshape(-1)
                x_grid = np.asarray(x_values, dtype=float).reshape(-1)
                t_grid = t_grid[np.isfinite(t_grid)]
                x_grid = x_grid[np.isfinite(x_grid)]
                if t_grid.size > 0 and x_grid.size > 0:
                    return (
                        np.unique(np.sort(t_grid)),
                        np.unique(np.sort(x_grid)),
                        "raw_grids.in_dist",
                    )
            except Exception as exc:
                LOGGER.warning(
                    "Could not derive sampler feedback t-x grid from raw_grids: %s",
                    exc,
                )

        t_col = "t" if "t" in self.df_train.columns else None
        if t_col is None and "x1" in self.df_train.columns:
            t_col = "x1"
        if t_col is None:
            raise ValueError("Cannot build best-f t-x feedback without t/x1 column")
        t_values = np.asarray(self.df_train[t_col].values, dtype=float)
        t_values = t_values[np.isfinite(t_values)]
        if t_values.size == 0:
            raise ValueError("Cannot build best-f t-x feedback with no finite t values")
        return np.unique(np.sort(t_values)), self._feedback_x_values(), f"df_train.{t_col}/x0"

    def _feedback_output_dir(self) -> Path:
        """Return/create feedback artifact dir, falling back loudly if unset."""
        if self.sampler_feedback_dir is None:
            self.sampler_feedback_dir = Path("sampler_feedback_images")
            LOGGER.warning(
                "sampler_feedback_dir was not set; writing feedback images under %s",
                self.sampler_feedback_dir,
            )
        self.sampler_feedback_dir.mkdir(parents=True, exist_ok=True)
        return self.sampler_feedback_dir

    def _append_sampler_feedback_manifest(self, record: Dict[str, Any]) -> None:
        """Append one generated-feedback record to manifest.json without base64."""
        feedback_dir = self._feedback_output_dir()
        manifest_path = feedback_dir / "manifest.json"
        manifest: Dict[str, Any] = {"records": []}
        if manifest_path.exists():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
                    manifest = loaded
                elif isinstance(loaded, list):
                    manifest = {"records": loaded}
            except (OSError, json.JSONDecodeError):
                LOGGER.warning(
                    "Could not read sampler feedback manifest %s; recreating",
                    manifest_path,
                )
        manifest["records"].append(record)
        tmp_path = manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, manifest_path)

    @staticmethod
    def _best_f_feedback_omission_record(
        *,
        kind: str,
        attached_iteration: Optional[int],
        image_index: int,
        reason: str,
        message: str,
        forcing_col: Optional[str] = None,
        source_best_iteration: Optional[int] = None,
        source_score: Optional[float] = None,
        source_score_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a machine-readable record for omitted best-f feedback."""
        return {
            "kind": kind,
            "status": "omitted",
            "source": "best_ode_system",
            "path": None,
            "attached_iteration": attached_iteration,
            "image_index": image_index,
            "reason": reason,
            "message": message,
            "forcing_col": forcing_col,
            "source_best_iteration": source_best_iteration,
            "source_score": source_score,
            "source_score_name": source_score_name,
            "mime_type": None,
            "bytes": 0,
        }

    def _build_best_f_feedback_record(
        self,
        state: GraphState,
        *,
        image_index: int,
    ) -> Optional[Dict[str, Any]]:
        """Generate best-f feedback PNG/provenance when the opt-in mode requires it."""
        feedback_mode = self.sampler_feedback_image_mode
        if feedback_mode not in BEST_F_FEEDBACK_IMAGE_KINDS:
            return None

        current_iteration = state.get("current_iteration")
        if current_iteration is None or int(current_iteration) <= 1:
            return None
        attached_iteration = int(current_iteration)

        best_ode_system = state.get("best_ode_system")
        if not best_ode_system:
            message = (
                f"{feedback_mode} requested but no best_ode_system is available; "
                "static sampler images only."
            )
            LOGGER.warning(
                "[Sampler Feedback] Iteration %s %s",
                current_iteration,
                message,
            )
            record = self._best_f_feedback_omission_record(
                kind=feedback_mode,
                attached_iteration=attached_iteration,
                image_index=image_index,
                reason="missing_best_ode_system",
                message=message,
            )
            self._append_sampler_feedback_manifest(record)
            return record

        forcing_col = self._feedback_forcing_col()
        if not forcing_col:
            message = (
                f"{feedback_mode} requested but no forcing column is available; "
                "static sampler images only."
            )
            LOGGER.warning(
                "[Sampler Feedback] Iteration %s %s",
                current_iteration,
                message,
            )
            record = self._best_f_feedback_omission_record(
                kind=feedback_mode,
                attached_iteration=attached_iteration,
                image_index=image_index,
                reason="missing_forcing_col",
                message=message,
            )
            self._append_sampler_feedback_manifest(record)
            return record

        source_iteration_per_dim = best_ode_system.get("source_iteration_per_dim") or {}
        fallback_iteration_per_dim = state.get("best_iteration_per_dim") or {}
        source_best_iteration = source_iteration_per_dim.get(
            forcing_col, fallback_iteration_per_dim.get(forcing_col)
        )
        dim_scores = best_ode_system.get("dim_scores", {}) or {}
        source_score = dim_scores.get(forcing_col)
        source_score_name = f"{forcing_col}_train_mse"

        source_iter_token = (
            f"{int(source_best_iteration):03d}"
            if source_best_iteration is not None
            else "unknown"
        )
        output_path = (
            self._feedback_output_dir()
            / (
                f"iter_{int(current_iteration):03d}_best_f_xt_from_best_iter_"
                f"{source_iter_token}.png"
                if feedback_mode == "best_f_xt_heatmap"
                else f"iter_{int(current_iteration):03d}_best_f_from_best_iter_"
                f"{source_iter_token}.png"
            )
        )
        try:
            if feedback_mode == "best_f_xt_heatmap":
                t_values, x_values, grid_source = self._feedback_tx_grid()
                record = render_best_f_xt_feedback_image(
                    best_ode_system=best_ode_system,
                    forcing_col=forcing_col,
                    t_values=t_values,
                    x_values=x_values,
                    output_path=output_path,
                    attached_iteration=attached_iteration,
                    image_index=image_index,
                    source_best_iteration=source_best_iteration,
                    source_score=source_score,
                    source_score_name=source_score_name,
                )
                record["grid_source"] = grid_source
            else:
                record = render_best_f_feedback_image(
                    best_ode_system=best_ode_system,
                    forcing_col=forcing_col,
                    x_values=self._feedback_x_values(),
                    output_path=output_path,
                    attached_iteration=attached_iteration,
                    image_index=image_index,
                    source_best_iteration=source_best_iteration,
                    source_score=source_score,
                    source_score_name=source_score_name,
                )
        except Exception as exc:
            message = (
                f"{feedback_mode} render failed: {exc}; static sampler images only."
            )
            LOGGER.warning(
                "[Sampler Feedback] Could not render %s for iteration %s: %s; "
                "attaching only static sampler images.",
                feedback_mode,
                current_iteration,
                exc,
            )
            record = self._best_f_feedback_omission_record(
                kind=feedback_mode,
                attached_iteration=attached_iteration,
                image_index=image_index,
                reason="render_error",
                message=message,
                forcing_col=forcing_col,
                source_best_iteration=source_best_iteration,
                source_score=source_score,
                source_score_name=source_score_name,
            )
            self._append_sampler_feedback_manifest(record)
            return record

        self._append_sampler_feedback_manifest(record)
        return record

    @staticmethod
    def _prompt_with_visual_evidence(
        sampler_prompt: str,
        sampler_attached_images: List[Dict[str, Any]],
        *,
        label_static_images: bool = False,
    ) -> str:
        """Append an LLM-visible description of dynamically attached visual evidence."""
        attached_visual_records = [
            r for r in sampler_attached_images if r.get("status") != "omitted"
        ]
        has_dynamic_feedback = any(
            r.get("kind") in BEST_F_FEEDBACK_IMAGE_KINDS
            for r in attached_visual_records
        )
        if not attached_visual_records or (
            not has_dynamic_feedback and not label_static_images
        ):
            return sampler_prompt

        visual_lines = ["[Attached Visual Evidence]"]
        for record in attached_visual_records:
            image_index = record.get("image_index")
            kind = record.get("kind")
            if kind == "best_f_plot":
                source_iter = record.get("source_best_iteration")
                visual_lines.append(
                    f"- Image {image_index}: candidate-derived best-so-far fitted "
                    f"f(x0) curve from the run's optimizer"
                    + (
                        f" (best source iteration {source_iter})"
                        if source_iter is not None
                        else ""
                    )
                    + "; this is not ground truth. Use it only as feedback to "
                    "improve the next skeleton."
                )
            elif kind == "best_f_xt_heatmap":
                source_iter = record.get("source_best_iteration")
                visual_lines.append(
                    f"- Image {image_index}: candidate-derived best-so-far "
                    "f(t,x0)-style heatmap over the train grid from the run's "
                    "optimizer/current f model"
                    + (
                        f" (best source iteration {source_iter})"
                        if source_iter is not None
                        else ""
                    )
                    + "; this is not ground truth. In the current f(x0) model "
                    "class it may be constant along t. Use it only as feedback "
                    "to improve the next skeleton."
                )
            else:
                visual_lines.append(
                    f"- Image {image_index}: observed training solution u(t,x0) "
                    "heatmap supplied as a fixed observation anchor."
                )
        return f"{sampler_prompt.rstrip()}\n\n" + "\n".join(visual_lines)

    def build_sampler_content_for_state(
        self, state: GraphState
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
        """Build the single dynamic multimodal sampler payload for a graph state.

        Returns:
            (OpenAI-compatible content blocks,
             non-base64 sampler_attached_images provenance,
             exact final prompt text sent to the LLM)
        """
        current_iteration = state.get("current_iteration")
        sampler_attached_images = build_sampler_image_provenance_records(
            self.sampler_image_inputs,
            attached_iteration=int(current_iteration)
            if current_iteration is not None
            else None,
        )

        image_content_blocks = list(self.sampler_image_content_blocks)
        best_f_record = self._build_best_f_feedback_record(
            state,
            image_index=len(sampler_attached_images) + 1,
        )
        if best_f_record is not None:
            sampler_attached_images.append(best_f_record)
            if best_f_record.get("status") != "omitted" and best_f_record.get("path"):
                image_content_blocks.append(
                    image_input_to_content_block(best_f_record["path"])
                )

        final_prompt = self._prompt_with_visual_evidence(
            state["sampler_prompt"],
            sampler_attached_images,
            label_static_images=self.sampler_feedback_image_mode != "none",
        )
        content = build_sampler_message_content(
            final_prompt,
            image_content_blocks=image_content_blocks,
        )
        return content, sampler_attached_images, final_prompt

    @safe_node
    def sampler(self, state: GraphState) -> GraphState:
        """Sample new functions from LLM based on current state."""
        content, sampler_attached_images, final_prompt = self.build_sampler_content_for_state(
            state
        )
        message = HumanMessage(content=content)

        # Dynamically create FunctionOutput class with the legacy term-list schema.
        FunctionOutput = create_function_output_class(
            dim=self.dim,
            num_equations=self.num_equations,
            max_params=self.max_params,
            field_names=self.llm_field_names,
        )

        llm = self.llm.with_structured_output(FunctionOutput, include_raw=True)
        response = llm.invoke([message])

        # Extract parsed result and raw usage
        result = response["parsed"].model_dump()
        raw_msg = response["raw"]

        # Log token usage
        token_usage_update = {}
        if hasattr(raw_msg, "usage_metadata"):
            usage = raw_msg.usage_metadata
            input_tokens = usage.get("input_tokens", 0)
            output_tokens = usage.get("output_tokens", 0)
            LOGGER.info(
                "[Sampler Token Usage] Input: %s, Output: %s",
                input_tokens,
                output_tokens,
            )
            token_usage_update["sampler"] = {
                "input": input_tokens,
                "output": output_tokens,
            }

        current_usage = state.get("token_usage") or {}
        current_usage.update(token_usage_update)

        return {
            **state,
            "sampler_prompt": final_prompt,
            "sampler_prompt_sent": final_prompt,
            "sampler_attached_images": sampler_attached_images,
            "sampler_output": result,
            "token_usage": current_usage,
        }

    @safe_node
    def parse_candidates(self, state: GraphState) -> GraphState:
        """Parse LLM output candidates into system pairs with Python code."""
        from .utils import (
            params_rhs_to_function_code,
            terms_to_function_code,
            validate_params_rhs_expression,
            validate_terms,
        )

        result = state["sampler_output"]
        func_names = self.get_func_names()
        validate_terms_fn = self.validate_terms_fn or validate_terms

        ode_pairs = result.get("ode_pairs", [])
        if len(ode_pairs) != self.num_equations:
            raise ValueError(
                f"Sampler returned {len(ode_pairs)} candidates; expected "
                f"{self.num_equations} from runtime num_equations/candidate_count"
            )
        raw_candidates = []

        for ode_system in ode_pairs:
            codes = {}
            dim_n_params = {}
            ode_system_valid = True
            validation_errors = []
            term_reasonings = {}

            # 1) LLM-proposed fields (the forcing f): build code from either
            # legacy term lists or the strict-v3 params-placeholder RHS contract.
            for llm_field in self.llm_field_names:
                func_name = self.llm_field_to_col[llm_field]
                suggestion = ode_system.get(llm_field)
                if isinstance(suggestion, dict) and (
                    "expression" in suggestion or "rhs" in suggestion
                ):
                    expression = str(
                        suggestion.get("expression") or suggestion.get("rhs") or ""
                    )
                    reasoning = str(suggestion.get("reasoning") or "")
                    allowed_vars = ["x0"] if llm_field == "f" else None
                    is_valid, error_msg, normalized_expr = validate_params_rhs_expression(
                        expression,
                        func_name,
                        self.dim,
                        self.max_params,
                        allowed_vars=allowed_vars,
                    )
                    if is_valid:
                        code, n_params = params_rhs_to_function_code(
                            normalized_expr,
                            func_name,
                            self.dim,
                            self.max_params,
                            allowed_vars=allowed_vars,
                        )
                        codes[func_name] = code
                        dim_n_params[func_name] = n_params
                        term_reasonings[func_name] = [reasoning]
                    else:
                        ode_system_valid = False
                        validation_errors.append(error_msg)
                elif isinstance(suggestion, str):
                    allowed_vars = ["x0"] if llm_field == "f" else None
                    is_valid, error_msg, normalized_expr = validate_params_rhs_expression(
                        suggestion,
                        func_name,
                        self.dim,
                        self.max_params,
                        allowed_vars=allowed_vars,
                    )
                    if is_valid:
                        code, n_params = params_rhs_to_function_code(
                            normalized_expr,
                            func_name,
                            self.dim,
                            self.max_params,
                            allowed_vars=allowed_vars,
                        )
                        codes[func_name] = code
                        dim_n_params[func_name] = n_params
                        term_reasonings[func_name] = [""]
                    else:
                        ode_system_valid = False
                        validation_errors.append(error_msg)
                elif suggestion and isinstance(suggestion, list):
                    terms = []
                    reasonings = []
                    for ts in suggestion:
                        if isinstance(ts, dict):
                            terms.append(ts.get("term", ""))
                            reasonings.append(ts.get("reasoning", ""))
                        else:
                            terms.append(str(ts))
                            reasonings.append("")

                    is_valid, error_msg = validate_terms_fn(
                        terms, func_name, self.dim, self.max_params
                    )
                    if is_valid:
                        code, n_params = terms_to_function_code(
                            terms, func_name, self.dim, self.max_params
                        )
                        codes[func_name] = code
                        dim_n_params[func_name] = n_params
                        term_reasonings[func_name] = reasonings
                    else:
                        ode_system_valid = False
                        validation_errors.append(error_msg)
                else:
                    ode_system_valid = False
                    validation_errors.append(
                        f"{llm_field}: missing or not a supported candidate expression/list"
                    )

            # 2) Constant columns (the boundary constant g): auto-filled, not from LLM.
            for func_name in self.const_cols:
                code, n_params = terms_to_function_code(
                    ["1"], func_name, self.dim, self.max_params
                )
                codes[func_name] = code
                dim_n_params[func_name] = n_params
                term_reasonings[func_name] = ["boundary constant (auto)"]

            if ode_system_valid and len(codes) == len(func_names):
                raw_candidates.append(
                    {
                        "codes": codes,
                        "dim_n_params": dim_n_params,
                        "pair_reasoning": ode_system.get("pair_reasoning", ""),
                        "term_reasonings": term_reasonings,
                    }
                )
            elif validation_errors:
                LOGGER.warning(
                    "Skipping invalid system: %s", "; ".join(validation_errors)
                )

        return {**state, "raw_candidates": raw_candidates}

    def _evaluate_candidates_forward(self, state: GraphState) -> GraphState:
        """Evaluate candidate systems by forward-solving the PDE.

        For each candidate we compile the 'x0_t' forcing function, fit (theta, g)
        via the configured forward-like fitter and score the resulting u. Both
        x0_t and x1_t dims share that single
        system-level u-MSE (scores["train"]) so the same system wins both dims in
        select_best; dim_params hold theta (x0_t) and [g] (x1_t). The full
        forward scores dict is stashed on the candidate for the final u-MSE
        score_dict in select_best.
        """
        raw_candidates = state["raw_candidates"]
        func_names = self.get_func_names()
        # Forcing column is the LLM field column (x0_t); boundary column (x1_t)
        # is the auto constant. Fall back to sorted func_names if needed.
        forcing_col = self.llm_field_to_col.get("f", func_names[0])
        boundary_col = self.const_cols[0] if self.const_cols else (
            func_names[1] if len(func_names) > 1 else func_names[0]
        )

        evaluated_candidates = []
        for ode_system in raw_candidates:
            codes = ode_system.get("codes", {})
            dim_n_params = ode_system.get("dim_n_params", {})
            code_str = codes.get(forcing_col, "")
            n_params = dim_n_params.get(forcing_col, self.max_params)

            dim_scores = {}
            dim_params = {}
            dim_opt_methods = {}
            dim_opt_details = {}
            forward_scores = None
            joint_params = None
            try:
                f_func = make_function_from_code(code_str, forcing_col)
                result = self.forward_fitter.fit_and_score(f_func, n_params)
                forward_scores = result["scores"]
                theta = result["theta"]
                g = result["g"]
                joint_params = result.get("joint_params")
                joint_opt_details = result.get("joint_opt_details", {})
                train_mse = forward_scores.get("train", float("inf"))
                if train_mse is None:
                    train_mse = float("inf")
                # Both dims share the system-level u-MSE.
                dim_scores[forcing_col] = train_mse
                dim_scores[boundary_col] = train_mse
                dim_params[forcing_col] = np.asarray(theta, dtype=float)
                dim_params[boundary_col] = np.asarray([g], dtype=float)
                method_name = (
                    "joint_forward_bilevel"
                    if self.eval_mode == "joint_forward"
                    else "forward_lstsq"
                )
                dim_opt_methods[forcing_col] = method_name
                dim_opt_methods[boundary_col] = method_name
                dim_opt_details[forcing_col] = joint_opt_details
                dim_opt_details[boundary_col] = joint_opt_details
            except Exception as e:
                LOGGER.exception(
                    "Forward evaluation failed for candidate: %s", e
                )
                dim_scores[forcing_col] = float("inf")
                dim_scores[boundary_col] = float("inf")
                dim_params[forcing_col] = np.ones(n_params)
                dim_params[boundary_col] = np.ones(1)
                dim_opt_methods[forcing_col] = "error"
                dim_opt_methods[boundary_col] = "error"
                dim_opt_details[forcing_col] = {"error": str(e)}
                dim_opt_details[boundary_col] = {"error": str(e)}

            evaluated_candidates.append(
                {
                    "codes": codes,
                    "dim_scores": dim_scores,
                    "dim_params": dim_params,
                    "dim_opt_methods": dim_opt_methods,
                    "dim_opt_details": dim_opt_details,
                    "forward_scores": forward_scores,
                    "joint_params": joint_params,
                    "pair_reasoning": ode_system.get("pair_reasoning", ""),
                    "term_reasonings": ode_system.get("term_reasonings", {}),
                }
            )

        return {**state, "evaluated_candidates": evaluated_candidates}

    @safe_node
    def evaluate_candidates(self, state: GraphState) -> GraphState:
        """Evaluate all system pairs using DE and/or BFGS (fully parallelized)."""
        from multiprocessing import Pool, cpu_count

        if self.eval_mode in {"forward", "joint_forward"}:
            return self._evaluate_candidates_forward(state)

        raw_candidates = state["raw_candidates"]
        func_names = self.get_func_names()
        target_cols = self.get_target_cols()
        use_de = state.get("use_differential_evolution", False)

        df_train_dict = self.df_train.to_dict()
        n_workers = PARALLEL_N_JOBS if PARALLEL_N_JOBS > 0 else cpu_count()

        eval_tasks = []
        task_map = []

        for ode_system_idx, ode_system in enumerate(raw_candidates):
            codes = ode_system["codes"]
            dim_n_params = ode_system.get("dim_n_params", {})
            for i, func_name in enumerate(func_names):
                code_str = codes.get(func_name, "")
                if not code_str:
                    continue
                n_params = dim_n_params.get(func_name, self.max_params)

                if i >= len(target_cols):
                    target_col = func_name
                else:
                    target_col = target_cols[i]
                if target_col not in self.df_train.columns:
                    LOGGER.warning("Target column %s not found, skipping", target_col)
                    continue

                y_true = self.df_train[target_col].values.astype(np.float32)
                args = (
                    code_str,
                    func_name,
                    df_train_dict,
                    y_true,
                    n_params,
                    use_de,
                    self.de_tolerance,
                    self.bfgs_tolerance,
                    {"code": code_str},
                )
                eval_tasks.append(args)
                task_map.append((ode_system_idx, func_name))

        if eval_tasks:
            with Pool(processes=n_workers) as pool:
                results = pool.map(_evaluate_single_candidate, eval_tasks)
        else:
            results = []

        ode_system_results = {
            i: {
                "dim_scores": {},
                "dim_params": {},
                "dim_codes": {},
                "dim_opt_methods": {},
            }
            for i in range(len(raw_candidates))
        }

        for (ode_system_idx, func_name), result in zip(task_map, results):
            n_params = (
                raw_candidates[ode_system_idx]
                .get("dim_n_params", {})
                .get(func_name, self.max_params)
            )
            ode_system_results[ode_system_idx]["dim_scores"][func_name] = result.get(
                "score", float("inf")
            )
            ode_system_results[ode_system_idx]["dim_params"][func_name] = result.get(
                "optimized_params", np.ones(n_params)
            )
            ode_system_results[ode_system_idx]["dim_codes"][func_name] = result.get(
                "code", ""
            )
            ode_system_results[ode_system_idx]["dim_opt_methods"][func_name] = (
                result.get("optimization_method", "unknown")
            )
            if "opt_details" in result:
                if "dim_opt_details" not in ode_system_results[ode_system_idx]:
                    ode_system_results[ode_system_idx]["dim_opt_details"] = {}
                ode_system_results[ode_system_idx]["dim_opt_details"][func_name] = (
                    result["opt_details"]
                )

        evaluated_candidates = []
        for ode_system_idx, ode_system in enumerate(raw_candidates):
            pr = ode_system_results[ode_system_idx]
            evaluated_candidates.append(
                {
                    "codes": ode_system.get("codes", {}),
                    "dim_scores": pr["dim_scores"],
                    "dim_params": pr["dim_params"],
                    "dim_opt_methods": pr["dim_opt_methods"],
                    "dim_opt_details": pr.get("dim_opt_details", {}),
                    "pair_reasoning": ode_system.get("pair_reasoning", ""),
                    "term_reasonings": ode_system.get("term_reasonings", {}),
                }
            )

        return {**state, "evaluated_candidates": evaluated_candidates}

    def _forward_score_dict(
        self,
        new_best_ode_system: dict,
        evaluated_candidates: List[Dict[str, Any]],
        func_names: List[str],
    ) -> Dict[str, List[float]]:
        """Build the returned score dict (u-MSE) for forward mode.

        Both dims of the composite global best share the same system u-MSE, so
        the winning system is the evaluated candidate whose dim_scores match the
        composite. We report that candidate's forward_scores (train/test_id/
        test_ood u-MSE) as a per-dim list, matching the shape produced by
        calculate_scores. If no match is found, fall back to the composite
        dim_scores so the report is still populated.
        """
        composite_scores = new_best_ode_system.get("dim_scores", {})

        winning = None
        for cand in evaluated_candidates:
            cand_scores = cand.get("dim_scores", {})
            if all(
                fn in cand_scores
                and fn in composite_scores
                and np.isclose(
                    cand_scores[fn], composite_scores[fn], rtol=0.0, atol=0.0
                )
                for fn in func_names
            ):
                if cand.get("forward_scores") is not None:
                    winning = cand
                    break

        n_dims = len(func_names)
        if winning is not None:
            fs = winning["forward_scores"]
            train = fs.get("train")
            test_id = fs.get("test_id", train)
            test_ood = fs.get("test_ood")
        else:
            # Fallback: use the composite per-dim best score (already u-MSE).
            best_val = min(
                (composite_scores.get(fn, float("inf")) for fn in func_names),
                default=float("inf"),
            )
            train = best_val
            test_id = best_val
            test_ood = None

        def _as_list(value):
            v = float("inf") if value is None else float(value)
            return [v for _ in range(n_dims)]

        return {
            "train": _as_list(train),
            "test_id": _as_list(test_id),
            "test_ood": _as_list(test_ood),
        }

    @safe_node
    def select_best(self, state: GraphState) -> GraphState:
        """Select best system using Composite Best strategy (per-dimension)."""
        import copy

        evaluated_candidates = state.get("evaluated_candidates", [])
        func_names = self.get_func_names()
        prev_best_ode_system = state.get("best_ode_system")
        current_iter = state.get("current_iteration", 0)
        best_iteration_per_dim = (state.get("best_iteration_per_dim") or {}).copy()

        if not evaluated_candidates:
            return state

        # 1. Initialize new_best_ode_system from previous best if exists.
        if prev_best_ode_system:
            new_best_ode_system = copy.deepcopy(prev_best_ode_system)
        else:
            new_best_ode_system = {
                "codes": {},
                "dim_scores": {},
                "dim_params": {},
                "dim_opt_methods": {},
                "dim_opt_details": {},
                "joint_params": None,
                "pair_reasoning": "Composite of best equations found so far.",
                "term_reasonings": {},
                "source_iteration_per_dim": {},
            }
        new_best_ode_system.setdefault("source_iteration_per_dim", {})
        for dim_name, iteration in best_iteration_per_dim.items():
            new_best_ode_system["source_iteration_per_dim"].setdefault(
                dim_name, iteration
            )

        # 2. Per-dimension: keep the absolute best equation found so far.
        for func_name in func_names:
            prev_dim_best_score = new_best_ode_system["dim_scores"].get(
                func_name, float("inf")
            )
            current_dim_best_score = prev_dim_best_score
            best_offer_cand = None

            for cand in evaluated_candidates:
                score = cand.get("dim_scores", {}).get(func_name, float("inf"))
                if score < current_dim_best_score:
                    current_dim_best_score = score
                    best_offer_cand = cand

            if best_offer_cand:
                if should_log_score_improvement(
                    prev_dim_best_score, current_dim_best_score
                ):
                    LOGGER.info(
                        "[Global Best Update] %s MSE improved: %.12e -> %.12e",
                        func_name,
                        prev_dim_best_score,
                        current_dim_best_score,
                    )
                new_best_ode_system["codes"][func_name] = best_offer_cand["codes"].get(
                    func_name, ""
                )
                new_best_ode_system["dim_scores"][func_name] = current_dim_best_score
                new_best_ode_system["dim_params"][func_name] = best_offer_cand[
                    "dim_params"
                ].get(func_name, [])
                new_best_ode_system["dim_opt_methods"][func_name] = best_offer_cand[
                    "dim_opt_methods"
                ].get(func_name, "unknown")

                if "dim_opt_details" in best_offer_cand:
                    if "dim_opt_details" not in new_best_ode_system:
                        new_best_ode_system["dim_opt_details"] = {}
                    new_best_ode_system["dim_opt_details"][func_name] = best_offer_cand[
                        "dim_opt_details"
                    ].get(func_name, {})

                if "term_reasonings" in best_offer_cand:
                    if "term_reasonings" not in new_best_ode_system:
                        new_best_ode_system["term_reasonings"] = {}
                    new_best_ode_system["term_reasonings"][func_name] = best_offer_cand[
                        "term_reasonings"
                    ].get(func_name, [])
                if best_offer_cand.get("joint_params") is not None:
                    new_best_ode_system["joint_params"] = best_offer_cand.get(
                        "joint_params"
                    )
                new_best_ode_system["source_iteration_per_dim"][func_name] = current_iter
                best_iteration_per_dim[func_name] = current_iter

        # 3. Batch best (best of current generation) for observation / next prompt.
        batch_best_ode_system = {
            "codes": {},
            "dim_scores": {},
            "dim_params": {},
            "dim_opt_methods": {},
            "dim_opt_details": {},
            "joint_params": None,
            "term_reasonings": {},
            "source_iteration_per_dim": {},
        }
        for func_name in func_names:
            best_score = float("inf")
            best_cand = None
            for cand in evaluated_candidates:
                score = cand.get("dim_scores", {}).get(func_name, float("inf"))
                if score < best_score:
                    best_score = score
                    best_cand = cand
            if best_cand:
                batch_best_ode_system["codes"][func_name] = best_cand["codes"].get(
                    func_name, ""
                )
                batch_best_ode_system["dim_scores"][func_name] = best_score
                batch_best_ode_system["dim_params"][func_name] = best_cand[
                    "dim_params"
                ].get(func_name, [])
                batch_best_ode_system["dim_opt_methods"][func_name] = best_cand[
                    "dim_opt_methods"
                ].get(func_name, "unknown")
                if "dim_opt_details" in best_cand:
                    if "dim_opt_details" not in batch_best_ode_system:
                        batch_best_ode_system["dim_opt_details"] = {}
                    batch_best_ode_system["dim_opt_details"][func_name] = best_cand[
                        "dim_opt_details"
                    ].get(func_name, {})
                if "term_reasonings" in best_cand:
                    if "term_reasonings" not in batch_best_ode_system:
                        batch_best_ode_system["term_reasonings"] = {}
                    batch_best_ode_system["term_reasonings"][func_name] = best_cand[
                        "term_reasonings"
                    ].get(func_name, [])
                if best_cand.get("joint_params") is not None:
                    batch_best_ode_system["joint_params"] = best_cand.get(
                        "joint_params"
                    )
                batch_best_ode_system["source_iteration_per_dim"][func_name] = current_iter

        # Build func_list, params_list, generated_code from the composite global best.
        final_func_list = []
        final_params_list = []
        final_code_list = []
        for func_name in func_names:
            code = new_best_ode_system["codes"].get(func_name, "")
            params = new_best_ode_system["dim_params"].get(
                func_name, np.ones(self.max_params)
            )
            final_code_list.append(code)
            final_params_list.append(params)
            if code:
                final_func_list.append(make_function_from_code(code, func_name))
            else:
                final_func_list.append(None)

        if self.eval_mode in {"forward", "joint_forward"}:
            # In forward mode the composite per-dim scores ARE the system-level
            # u-MSE, so the returned score dict must report u-MSE (not residual).
            # Find the evaluated candidate whose dim_scores match the composite
            # winner and use its stashed forward_scores.
            score_dict = self._forward_score_dict(
                new_best_ode_system, evaluated_candidates, func_names
            )
        else:
            df_dict = {
                "train": self.df_train,
                "test_id": self.df_test_id,
                "test_ood": self.df_test_ood,
            }
            target_cols = self.get_target_cols()
            score_dict = calculate_scores(
                func_list=final_func_list,
                params_list=final_params_list,
                df_dict=df_dict,
                dt_cols=target_cols,
            )

        selected_state = {
            **state,
            "func_list": final_func_list,
            "params_list": final_params_list,
            "generated_code": final_code_list,
            "score": score_dict,
            "best_ode_system": new_best_ode_system,
            "current_ode_system": batch_best_ode_system,
            "previous_generation_ode_system": prev_best_ode_system,
            "best_iteration_per_dim": best_iteration_per_dim,
        }
        if self.post_select_best_hook is not None:
            return self.post_select_best_hook(self, state, selected_state)
        return selected_state

    def check_error_and_route(self, state: GraphState) -> str:
        """Check if error occurred and route to restart or continue."""
        if state.get("error_occurred", False):
            return "restart"
        return "continue"

    @safe_node
    def update_global_best(self, state: GraphState) -> GraphState:
        """Update Global Best system per dimension based on MSE scores."""
        import copy

        current_ode_system = state.get("current_ode_system")
        best_ode_system = state.get("best_ode_system")

        if not current_ode_system:
            return state

        if best_ode_system is None:
            new_best_ode_system = copy.deepcopy(current_ode_system)
            best_iteration_per_dim = {}
            current_iter = state.get("current_iteration", 0)
            new_best_ode_system.setdefault("source_iteration_per_dim", {})
            if "dim_scores" in new_best_ode_system:
                for dim in new_best_ode_system["dim_scores"]:
                    source_iter = new_best_ode_system["source_iteration_per_dim"].get(
                        dim, current_iter
                    )
                    best_iteration_per_dim[dim] = source_iter
                    new_best_ode_system["source_iteration_per_dim"][dim] = source_iter
        else:
            new_best_ode_system = copy.deepcopy(best_ode_system)
            best_iteration_per_dim = (state.get("best_iteration_per_dim") or {}).copy()
            current_iter = state.get("current_iteration", 0)
            new_best_ode_system.setdefault("source_iteration_per_dim", {})
            for dim_name, iteration in best_iteration_per_dim.items():
                new_best_ode_system["source_iteration_per_dim"].setdefault(
                    dim_name, iteration
                )

            curr_scores = current_ode_system.get("dim_scores", {})
            best_scores = new_best_ode_system.get("dim_scores", {})

            for dim_name, curr_mse in curr_scores.items():
                best_mse = best_scores.get(dim_name, float("inf"))
                if curr_mse < best_mse:
                    if should_log_score_improvement(best_mse, curr_mse):
                        LOGGER.info(
                            "[Global Best Update] %s MSE improved: "
                            "%.12e -> %.12e (Iter %s)",
                            dim_name,
                            best_mse,
                            curr_mse,
                            current_iter,
                        )
                    new_best_ode_system["dim_scores"][dim_name] = curr_mse
                    if (
                        "codes" in current_ode_system
                        and dim_name in current_ode_system["codes"]
                    ):
                        new_best_ode_system["codes"][dim_name] = current_ode_system[
                            "codes"
                        ][dim_name]
                    if (
                        "dim_params" in current_ode_system
                        and dim_name in current_ode_system["dim_params"]
                    ):
                        new_best_ode_system["dim_params"][dim_name] = (
                            current_ode_system["dim_params"][dim_name]
                        )
                    source_iter = (
                        current_ode_system.get("source_iteration_per_dim") or {}
                    ).get(dim_name, current_iter)
                    best_iteration_per_dim[dim_name] = source_iter
                    new_best_ode_system["source_iteration_per_dim"][
                        dim_name
                    ] = source_iter

        return {
            **state,
            "best_ode_system": new_best_ode_system,
            "best_iteration_per_dim": best_iteration_per_dim,
        }

    def link_nodes(self):
        """Link nodes in the state graph (Sampler-only, no Scientist)."""
        if hasattr(self, "graph") and len(self.graph.nodes) > 0:
            self.graph = StateGraph(GraphState)

        self.graph.add_node("make_func_list", self.make_func_list)
        self.graph.add_node("make_prompt", self.make_prompt)
        sampler_node = self.sampler
        if self.sampler_node is not None:
            def injected_sampler_node(state: GraphState) -> GraphState:
                return self.sampler_node(self, state)

            sampler_node = injected_sampler_node
        self.graph.add_node("sampler", sampler_node)
        self.graph.add_node("parse_candidates", self.parse_candidates)
        self.graph.add_node("evaluate_candidates", self.evaluate_candidates)
        self.graph.add_node("select_best", self.select_best)
        self.graph.add_node("update_global_best", self.update_global_best)

        # Connect edges
        self.graph.add_edge(START, "make_func_list")

        self.graph.add_conditional_edges(
            "make_func_list",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "make_prompt"},
        )
        self.graph.add_conditional_edges(
            "make_prompt",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "sampler"},
        )
        self.graph.add_conditional_edges(
            "sampler",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "parse_candidates"},
        )
        self.graph.add_conditional_edges(
            "parse_candidates",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "evaluate_candidates"},
        )
        self.graph.add_conditional_edges(
            "evaluate_candidates",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "select_best"},
        )
        self.graph.add_conditional_edges(
            "select_best",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": "update_global_best"},
        )
        self.graph.add_conditional_edges(
            "update_global_best",
            self.check_error_and_route,
            {"restart": "make_func_list", "continue": END},
        )

        self.app = self.graph.compile()
        return self.app
