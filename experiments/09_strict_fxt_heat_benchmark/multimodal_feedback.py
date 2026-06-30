#!/usr/bin/env python3
"""Two-image multimodal feedback protocol for the strict f(t,x) heat suite.

The sampler-facing image contract is intentionally narrow:
1. observed/true solution ``u(t,x)`` heatmap;
2. previous-iteration best ``f_hat(t,x)`` heatmap.

No true f/q heatmaps, formulas, coefficients, candidate-u/error panels, PINN
panels, derivative panels, or additional images are emitted.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

STRICT_VERSION = "strict_fxt_heat_v1"
DEFAULT_SUITE_ROOT = Path(__file__).resolve().parent / "suite_v1"
DEFAULT_OUTPUT_SUBDIR = "multimodal_feedback"
ALLOWED_IMAGE_KINDS = ("observed_u", "previous_f_hat")
FORBIDDEN_IMAGE_KINDS = (
    "true_f",
    "true_q",
    "oracle_derivative",
    "oracle_derivatives",
    "candidate_u",
    "candidate_error",
    "error_panel",
    "pinn_derivative",
    "derivative_panel",
    "formula_panel",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _to_rgb_heatmap(values: np.ndarray, *, diverging: bool = False) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if diverging:
        scale = float(np.max(np.abs(arr)))
        norm = np.full_like(arr, 0.5, dtype=float) if scale <= 1e-20 else 0.5 + 0.5 * np.clip(arr / scale, -1.0, 1.0)
    else:
        lo = float(np.min(arr))
        hi = float(np.max(arr))
        norm = np.full_like(arr, 0.5, dtype=float) if hi - lo <= 1e-20 else np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    # Dependency-free blue-white-red style ramp.
    r = np.clip(255.0 * norm, 0, 255).astype(np.uint8)
    b = np.clip(255.0 * (1.0 - norm), 0, 255).astype(np.uint8)
    g = np.clip(255.0 * (1.0 - np.abs(2.0 * norm - 1.0)), 0, 255).astype(np.uint8)
    if float(np.max(arr) - np.min(arr)) <= 1e-20:
        r[:, :] = 235
        g[:, :] = 235
        b[:, :] = 235
    return np.stack([r, g, b], axis=-1)


def write_heatmap_png(path: Path, values: np.ndarray, *, diverging: bool = False, min_pixels: int = 256) -> None:
    """Write a simple RGB PNG heatmap without optional image dependencies."""

    rgb = _to_rgb_heatmap(values, diverging=diverging)
    h, w, _ = rgb.shape
    scale = max(1, int(math.ceil(float(min_pixels) / max(h, w))))
    if scale > 1:
        rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    png = b"\x89PNG\r\n\x1a\n"
    png += _png_chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += _png_chunk(b"IDAT", zlib.compress(raw, level=9))
    png += _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _observed_u_candidate_seed_previous_f_hat(u: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Candidate-like previous f_hat seed from observed u only, never true f/q."""

    u_t = np.gradient(np.asarray(u, dtype=float), np.asarray(t, dtype=float), axis=0, edge_order=2)
    centered = u_t - float(np.mean(u_t))
    scale = float(np.max(np.abs(centered)))
    if scale <= 1e-20:
        return np.zeros_like(u, dtype=float)
    return centered / scale


def _load_observed_npz(npz_path: Path) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as raw:
        return npz_path.stem, np.asarray(raw["t"], dtype=float), np.asarray(raw["x"], dtype=float), np.asarray(raw["u"], dtype=float)


def generate_feedback(
    suite_root: Path = DEFAULT_SUITE_ROOT,
    *,
    output_dir: Path | None = None,
    iterations: int = 2,
    max_cases: int | None = None,
    update_suite_summary: bool = True,
) -> dict[str, Any]:
    suite_root = Path(suite_root)
    output_dir = Path(output_dir) if output_dir is not None else suite_root / DEFAULT_OUTPUT_SUBDIR
    npz_paths = sorted((suite_root / "npz").glob("*.npz"))
    if max_cases is not None:
        npz_paths = npz_paths[: int(max_cases)]
    if not npz_paths:
        raise FileNotFoundError(f"no suite NPZ files under {suite_root / 'npz'}")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    calls: list[dict[str, Any]] = []
    for npz_path in npz_paths:
        case, t, _x, u = _load_observed_npz(npz_path)
        seeded_previous = _observed_u_candidate_seed_previous_f_hat(u, t)
        for iteration in range(1, iterations + 1):
            case_dir = output_dir / case
            observed_path = case_dir / f"iter_{iteration:03d}_observed_u.png"
            previous_path = case_dir / f"iter_{iteration:03d}_previous_f_hat.png"
            previous = np.zeros_like(u, dtype=float) if iteration == 1 else seeded_previous
            write_heatmap_png(observed_path, u, diverging=False)
            write_heatmap_png(previous_path, previous, diverging=True)
            calls.append(
                {
                    "case": case,
                    "iteration": iteration,
                    "images": [
                        {
                            "kind": "observed_u",
                            "path": _display_path(observed_path, suite_root),
                            "source": "observed_true_solution_u",
                            "contains_true_f": False,
                            "contains_true_q": False,
                            "contains_formula": False,
                            "contains_coefficients": False,
                            "contains_derivative_panel": False,
                        },
                        {
                            "kind": "previous_f_hat",
                            "path": _display_path(previous_path, suite_root),
                            "source": "blank_baseline" if iteration == 1 else "previous_iteration_best_f_hat_from_observed_u_candidate_seed",
                            "previous_iteration": None if iteration == 1 else iteration - 1,
                            "blank_baseline": iteration == 1,
                            "candidate_derived": iteration > 1,
                            "contains_true_f": False,
                            "contains_true_q": False,
                            "contains_formula": False,
                            "contains_coefficients": False,
                            "contains_derivative_panel": False,
                        },
                    ],
                }
            )

    manifest = {
        "strict_version": STRICT_VERSION,
        "generated_at": _utc_now(),
        "suite_root": str(suite_root),
        "protocol": "two_image_previous_iteration_best_f_hat",
        "strict_two_image_feedback": True,
        "allowed_image_kinds": list(ALLOWED_IMAGE_KINDS),
        "required_image_kinds_per_call": list(ALLOWED_IMAGE_KINDS),
        "forbidden_image_kinds": list(FORBIDDEN_IMAGE_KINDS),
        "truth_u_allowed": True,
        "true_f_or_q_images_allowed": False,
        "formula_or_coefficients_allowed": False,
        "candidate_u_error_or_derivative_panels_allowed": False,
        "calls": calls,
    }
    _write_json(output_dir / "manifest.json", manifest)

    if update_suite_summary:
        summary_path = suite_root / "summary.json"
        suite_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        suite_summary["sampler_feedback_manifest"] = _display_path(output_dir / "manifest.json", suite_root)
        suite_summary["sampler_feedback_protocol"] = "two_image_previous_iteration_best_f_hat"
        suite_summary["strict_two_image_feedback"] = True
        suite_summary["sampler_feedback_allowed_image_kinds"] = list(ALLOWED_IMAGE_KINDS)
        suite_summary["sampler_feedback_forbidden_image_kinds"] = list(FORBIDDEN_IMAGE_KINDS)
        _write_json(summary_path, suite_summary)
    return manifest


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, default=DEFAULT_SUITE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--no-update-suite-summary", action="store_true")
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = generate_feedback(
        args.suite_root,
        output_dir=args.output_dir,
        iterations=args.iterations,
        max_cases=args.max_cases,
        update_suite_summary=not args.no_update_suite_summary,
    )
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(args.suite_root) / DEFAULT_OUTPUT_SUBDIR
    print(
        json.dumps(
            _json_safe(
                {
                    "ok": True,
                    "manifest_path": str(out_dir / "manifest.json"),
                    "call_count": len(manifest["calls"]),
                    "allowed_image_kinds": manifest["allowed_image_kinds"],
                    "strict_two_image_feedback": manifest["strict_two_image_feedback"],
                }
            ),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
