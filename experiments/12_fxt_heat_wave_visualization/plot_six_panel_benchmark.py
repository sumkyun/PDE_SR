#!/usr/bin/env python3
"""Standalone six-panel visualization for the strict f(t,x) heat+wave benchmark.

Default usage:
    python experiments/12_fxt_heat_wave_visualization/plot_six_panel_benchmark.py \
      --suite-root experiments/10_strict_fxt_heat_wave_100_benchmark/suite_v1 \
      --results-root experiments/11_fxt_heat_wave_100_experiments/results_v1 \
      --output-dir experiments/12_fxt_heat_wave_visualization/outputs \
      --arm generic_library_ridge \
      --representative-8

The default ``generic_library_ridge`` arm is a baseline stand-in loaded from
``generic_library_ridge__f_hat``.  Actual LLM-generated arms can also be plotted
when their ``{arm}__f_hat`` arrays are present in the per-case prediction NPZs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
import numpy as np  # noqa: E402

Array = np.ndarray
PANEL_ORDER = ("u_ground", "u_zero", "u_ground-u_zero", "f", "f_llm", "u_llm")
EXPECTED_REPRESENTATIVE_8 = (
    "HFXTW_0001",
    "HFXTW_0002",
    "HFXTW_0003",
    "HFXTW_0004",
    "WFXTW_0001",
    "WFXTW_0002",
    "WFXTW_0003",
    "WFXTW_0004",
)
FAMILIES = ("polynomial", "fourier", "localized", "mixed")
KINDS = ("heat", "wave")
DEFAULT_HEAT_PARITY_TOL = 1.0e-9
DEFAULT_WAVE_PARITY_TOL = 5.0e-2
CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class CaseData:
    case_id: str
    t: Array
    x: Array
    u_ground: Array
    u_zero: Array
    f: Array
    f_llm: Array
    metadata: dict[str, Any]
    prediction_path: Path
    suite_path: Path


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def f_llm_label_for_arm(arm: str) -> str:
    """Return an honest label for the plotted f_llm prediction arm."""
    normalized = arm.lower()
    if normalized == "generic_library_ridge":
        return f"{arm} baseline stand-in; not real LLM"
    if "llm" in normalized or "openrouter" in normalized:
        return f"{arm} actual LLM-guided prediction"
    return f"{arm} prediction"


def _case_records(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ValueError("results manifest must contain a 'cases' list")
    return [dict(c) for c in cases]


def validate_case_id(case_id: str) -> str:
    """Validate a case ID before using it in suite/prediction paths or output filenames."""
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case_id must be a non-empty safe identifier")
    if case_id != case_id.strip():
        raise ValueError("case_id must not contain leading or trailing whitespace")
    if not CASE_ID_PATTERN.fullmatch(case_id):
        raise ValueError("case_id must contain only ASCII letters, digits, '_' or '-'")
    case_path = Path(case_id)
    separators = {os.sep, os.altsep, "/", "\\"}
    if case_path.is_absolute() or any(sep and sep in case_id for sep in separators):
        raise ValueError("case_id must not be absolute or contain path separators")
    if case_id in {".", ".."} or "." in case_path.parts or ".." in case_path.parts:
        raise ValueError("case_id must not contain traversal components")
    if case_path.name != case_id:
        raise ValueError("case_id must be a simple identifier, not a path")
    return case_id


def select_representative_8(results_root: Path) -> list[str]:
    """Return first case per (equation_kind, source_family), validating the fixture IDs."""
    manifest = _read_json(results_root / "manifest.json")
    cases = _case_records(manifest)
    selected: list[str] = []
    for kind in KINDS:
        for family in FAMILIES:
            match = next(
                (
                    c
                    for c in cases
                    if c.get("equation_kind") == kind
                    and (c.get("source_family") or c.get("family_bucket")) == family
                ),
                None,
            )
            if match is None:
                raise ValueError(f"no manifest case for ({kind}, {family})")
            selected.append(validate_case_id(str(match["case_id"])))
    if tuple(selected) != EXPECTED_REPRESENTATIVE_8:
        raise ValueError(
            "representative-8 fixture mismatch: "
            f"got {selected}, expected {list(EXPECTED_REPRESENTATIVE_8)}"
        )
    return selected


def select_all_cases(results_root: Path) -> list[str]:
    manifest = _read_json(results_root / "manifest.json")
    return [validate_case_id(str(c["case_id"])) for c in _case_records(manifest)]


def _parse_case_ids(values: Sequence[str] | None) -> list[str]:
    out: list[str] = []
    for value in values or []:
        for part in value.split(","):
            case_id = part.strip()
            if case_id:
                out.append(case_id)
    return out


def metadata_scalar_to_json(value: Any) -> dict[str, Any]:
    if isinstance(value, np.ndarray):
        value = value.item() if value.shape == () else value.tolist()
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(str(value))


def _finite_2d(name: str, arr: Array, shape: tuple[int, int]) -> Array:
    arr = np.asarray(arr, dtype=float)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def load_case_data(suite_root: Path, results_root: Path, case_id: str, arm: str) -> CaseData:
    """Load suite truth and prediction arrays read-only and validate required keys/shapes."""
    case_id = validate_case_id(case_id)
    suite_path = suite_root / "npz" / f"{case_id}.npz"
    pred_path = results_root / "per_case_predictions" / f"{case_id}.npz"
    pred_key = f"{arm}__f_hat"
    required_suite = {"t", "x", "u_forced", "u_zero", "f", "metadata_json"}
    if not suite_path.exists():
        raise FileNotFoundError(suite_path)
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    with np.load(suite_path, allow_pickle=False) as suite_npz:
        missing = required_suite.difference(suite_npz.files)
        if missing:
            raise KeyError(f"{suite_path} missing suite keys: {sorted(missing)}")
        t = np.asarray(suite_npz["t"], dtype=float)
        x = np.asarray(suite_npz["x"], dtype=float)
        if t.ndim != 1 or x.ndim != 1 or t.size < 2 or x.size < 3:
            raise ValueError(f"invalid grid for {case_id}: t{t.shape}, x{x.shape}")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(x))):
            raise ValueError(f"non-finite grid for {case_id}")
        shape = (int(t.size), int(x.size))
        u_ground = _finite_2d("u_forced", suite_npz["u_forced"], shape)
        u_zero = _finite_2d("u_zero", suite_npz["u_zero"], shape)
        f = _finite_2d("f", suite_npz["f"], shape)
        metadata = metadata_scalar_to_json(suite_npz["metadata_json"])
    with np.load(pred_path, allow_pickle=False) as pred_npz:
        if pred_key not in pred_npz.files:
            raise KeyError(f"{pred_path} missing prediction key {pred_key!r}")
        f_llm = _finite_2d(pred_key, pred_npz[pred_key], (int(t.size), int(x.size)))
    return CaseData(
        case_id=case_id,
        t=t,
        x=x,
        u_ground=u_ground,
        u_zero=u_zero,
        f=f,
        f_llm=f_llm,
        metadata=metadata,
        prediction_path=pred_path,
        suite_path=suite_path,
    )


def global_color_normalization(arrays: Iterable[Array]) -> tuple[Normalize, float, float]:
    """Return a single page-level Normalize spanning every finite value in arrays."""
    finite_parts = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=float).ravel()
        finite = flat[np.isfinite(flat)]
        if finite.size:
            finite_parts.append(finite)
    if not finite_parts:
        raise ValueError("cannot normalize empty/non-finite arrays")
    values = np.concatenate(finite_parts)
    vmin = float(np.min(values))
    vmax = float(np.max(values))
    if not math.isfinite(vmin) or not math.isfinite(vmax):
        raise ValueError("non-finite color limits")
    if vmin == vmax:
        pad = max(1.0e-12, abs(vmin) * 1.0e-6, 1.0e-6)
        vmin -= pad
        vmax += pad
    return Normalize(vmin=vmin, vmax=vmax), vmin, vmax


def _initial_profiles(seed: int, x: Array, equation_kind: str) -> tuple[Array, Array]:
    """Local copy of benchmark generator initial profiles."""
    rng = np.random.default_rng(seed)
    envelope = x * (1.0 - x)
    phase1 = rng.uniform(0.0, 2.0 * math.pi)
    phase2 = rng.uniform(0.0, 2.0 * math.pi)
    amp = 0.18 if equation_kind == "heat" else 0.14
    u0 = amp * envelope * (
        np.sin(math.pi * x + phase1)
        + 0.55 * np.sin(2.0 * math.pi * x + phase2)
        + 0.25 * np.cos(3.0 * math.pi * x + 0.5 * phase1)
    )
    v0 = 0.06 * envelope * (
        np.cos(math.pi * x + phase2) + 0.35 * np.sin(2.0 * math.pi * x + phase1)
    )
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    u0[0] = u0[-1] = 0.0
    v0[0] = v0[-1] = 0.0
    if equation_kind == "heat":
        v0[:] = 0.0
    return u0, v0


def _laplacian_matrix(nx: int, dx: float) -> Array:
    n = nx - 2
    mat = np.zeros((n, n), dtype=float)
    diag = -2.0 / (dx * dx)
    off = 1.0 / (dx * dx)
    for i in range(n):
        mat[i, i] = diag
        if i > 0:
            mat[i, i - 1] = off
        if i + 1 < n:
            mat[i, i + 1] = off
    return mat


def _params(metadata: Mapping[str, Any]) -> tuple[str, int, float, float, float]:
    kind = str(metadata["equation_kind"])
    params = metadata.get("parameters", {})
    seed = int(params.get("initial_condition_seed", metadata.get("seed")))
    alpha = float(params.get("alpha", metadata.get("alpha")))
    beta = float(params.get("beta", metadata.get("beta")))
    gamma = float(params.get("gamma", metadata.get("gamma")))
    return kind, seed, alpha, beta, gamma


def solve_heat_from_discrete_forcing(t: Array, x: Array, f_hat: Array, metadata: Mapping[str, Any]) -> Array:
    """Forward heat solve with discrete forcing; matches generator implicit-step semantics."""
    kind, seed, alpha, beta, gamma = _params(metadata)
    if kind != "heat":
        raise ValueError(f"solve_heat_from_discrete_forcing got equation_kind={kind!r}")
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    f_hat = _finite_2d("f_hat", f_hat, (int(t.size), int(x.size)))
    dx = float(x[1] - x[0])
    lap = _laplacian_matrix(x.size, dx)
    identity = np.eye(x.size - 2, dtype=float)
    linear = alpha * lap + beta * identity
    u0, _ = _initial_profiles(seed, x, kind)
    state = u0[1:-1].copy()
    u = np.zeros((t.size, x.size), dtype=float)
    u[0] = u0
    q_hat = gamma * np.array(f_hat, dtype=float, copy=True)
    for i in range(t.size - 1):
        h = float(t[i + 1] - t[i])
        rhs = state + h * q_hat[i + 1, 1:-1]
        lhs = identity - h * linear
        state = np.linalg.solve(lhs, rhs)
        u[i + 1, 1:-1] = state
    u[:, 0] = 0.0
    u[:, -1] = 0.0
    return u


def _interp_rows(values: Array, t: Array, time_value: float) -> Array:
    if time_value <= float(t[0]):
        return values[0]
    if time_value >= float(t[-1]):
        return values[-1]
    j = int(np.searchsorted(t, time_value, side="right") - 1)
    j = max(0, min(j, t.size - 2))
    denom = float(t[j + 1] - t[j])
    weight = 0.0 if denom == 0.0 else (float(time_value) - float(t[j])) / denom
    return (1.0 - weight) * values[j] + weight * values[j + 1]


def solve_wave_from_discrete_forcing(
    t: Array, x: Array, f_hat: Array, metadata: Mapping[str, Any], *, substeps: int = 5
) -> Array:
    """Forward wave solve using velocity-Verlet and linear interpolation of discrete forcing.

    The benchmark generator evaluates its closed-form source at substep times. For stored
    discrete ``f``/``f_hat`` arrays this helper uses linear time interpolation, so true-f
    parity is intentionally checked with a looser documented tolerance.
    """
    kind, seed, alpha, beta, gamma = _params(metadata)
    if kind != "wave":
        raise ValueError(f"solve_wave_from_discrete_forcing got equation_kind={kind!r}")
    if int(substeps) < 1:
        raise ValueError("substeps must be >= 1")
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    f_hat = _finite_2d("f_hat", f_hat, (int(t.size), int(x.size)))
    dx = float(x[1] - x[0])
    u0, v0 = _initial_profiles(seed, x, kind)
    u_int = u0[1:-1].copy()
    v_int = v0[1:-1].copy()
    q_hat = gamma * np.array(f_hat, dtype=float, copy=True)
    u = np.zeros((t.size, x.size), dtype=float)
    u[0] = u0

    def accel(state: Array, time_value: float) -> Array:
        full = np.zeros(x.size, dtype=float)
        full[1:-1] = state
        uxx_int = (full[2:] - 2.0 * full[1:-1] + full[:-2]) / (dx * dx)
        src = _interp_rows(q_hat, t, time_value)[1:-1]
        return alpha * uxx_int + beta * state + src

    current_time = float(t[0])
    for i in range(t.size - 1):
        snapshot_dt = float(t[i + 1] - t[i])
        dt = snapshot_dt / int(substeps)
        for _ in range(int(substeps)):
            a0 = accel(u_int, current_time)
            v_half = v_int + 0.5 * dt * a0
            u_next = u_int + dt * v_half
            current_time += dt
            a1 = accel(u_next, current_time)
            v_int = v_half + 0.5 * dt * a1
            u_int = u_next
        u[i + 1, 1:-1] = u_int
    u[:, 0] = 0.0
    u[:, -1] = 0.0
    return u


def solve_from_discrete_forcing(
    t: Array, x: Array, f_hat: Array, metadata: Mapping[str, Any], *, wave_substeps: int
) -> Array:
    kind = str(metadata["equation_kind"])
    if kind == "heat":
        return solve_heat_from_discrete_forcing(t, x, f_hat, metadata)
    if kind == "wave":
        return solve_wave_from_discrete_forcing(t, x, f_hat, metadata, substeps=wave_substeps)
    raise ValueError(f"unsupported equation_kind {kind!r}")


def _relative_l2(a: Array, b: Array) -> float:
    aa = np.asarray(a, dtype=float)
    bb = np.asarray(b, dtype=float)
    denom = max(float(np.linalg.norm(bb.ravel())), 1.0e-12)
    return float(np.linalg.norm((aa - bb).ravel()) / denom)


def parity_check_case(case: CaseData, *, wave_substeps: int) -> dict[str, Any]:
    """Solve from true stored f and compare with u_forced for one heat/wave parity fixture."""
    kind = str(case.metadata["equation_kind"])
    tol = DEFAULT_HEAT_PARITY_TOL if kind == "heat" else DEFAULT_WAVE_PARITY_TOL
    u_recomputed = solve_from_discrete_forcing(case.t, case.x, case.f, case.metadata, wave_substeps=wave_substeps)
    rel_l2 = _relative_l2(u_recomputed, case.u_ground)
    boundary_max_abs = float(max(np.max(np.abs(u_recomputed[:, 0])), np.max(np.abs(u_recomputed[:, -1]))))
    finite = bool(np.all(np.isfinite(u_recomputed)))
    passed = finite and boundary_max_abs <= 1.0e-12 and rel_l2 <= tol
    note = (
        "heat uses generator implicit snapshot forcing; strict tolerance"
        if kind == "heat"
        else "wave uses linear interpolation of stored discrete f at Verlet substeps; tolerance <=5e-2"
    )
    return {
        "case_id": case.case_id,
        "equation_kind": kind,
        "relative_l2": rel_l2,
        "tolerance": tol,
        "finite": finite,
        "boundary_max_abs": boundary_max_abs,
        "passed": passed,
        "note": note,
    }


def _is_relative_to(path: Path, parent: Path) -> bool:
    return path.is_relative_to(parent)


def validate_pdf_name(pdf_name: str) -> str:
    """Validate that a requested PDF output name is a simple filename only."""
    if not isinstance(pdf_name, str) or not pdf_name:
        raise ValueError("pdf_name must be a non-empty simple filename")
    if pdf_name in {".", ".."}:
        raise ValueError("pdf_name must be a simple filename, not '.' or '..'")
    pdf_path = Path(pdf_name)
    if pdf_path.is_absolute():
        raise ValueError("pdf_name must be a simple filename, not an absolute path")
    separators = {os.sep, os.altsep, "/", "\\"}
    if any(sep and sep in pdf_name for sep in separators):
        raise ValueError("pdf_name must be a simple filename without path separators")
    if ".." in pdf_path.parts:
        raise ValueError("pdf_name must not contain '..'")
    if pdf_path.name != pdf_name:
        raise ValueError("pdf_name must be a simple filename")
    return pdf_name


def confined_output_paths(output_dir: Path, pdf_name: str) -> tuple[Path, Path]:
    """Return output paths after proving the PDF and metadata stay under output_dir."""
    safe_pdf_name = validate_pdf_name(pdf_name)
    output_root = output_dir.resolve()
    pdf_path = (output_root / safe_pdf_name).resolve()
    metadata_path = (output_root / f"{Path(safe_pdf_name).stem}_metadata.json").resolve()
    if not _is_relative_to(pdf_path, output_root):
        raise ValueError("resolved PDF path escapes output_dir")
    if not _is_relative_to(metadata_path, output_root):
        raise ValueError("resolved metadata path escapes output_dir")
    return pdf_path, metadata_path


def confined_png_path(output_root: Path, case_id: str) -> Path:
    """Return a case PNG path after proving it stays under output_dir."""
    safe_case_id = validate_case_id(case_id)
    output_root = output_root.resolve()
    png_path = (output_root / f"{safe_case_id}_six_panel.png").resolve()
    if not _is_relative_to(png_path, output_root):
        raise ValueError("resolved PNG path escapes output_dir")
    return png_path


def validate_output_dir(output_dir: Path, suite_root: Path, results_root: Path) -> Path:
    """Resolve output_dir and reject writing inside benchmark input roots."""
    output_root = output_dir.resolve()
    suite_resolved = suite_root.resolve()
    results_resolved = results_root.resolve()
    if _is_relative_to(output_root, suite_resolved):
        raise ValueError("output_dir must not be inside suite_root")
    if _is_relative_to(output_root, results_resolved):
        raise ValueError("output_dir must not be inside results_root")
    return output_root


def render_case_page(
    case: CaseData,
    u_llm: Array,
    *,
    arm: str,
    pdf: PdfPages | None = None,
    png_path: Path | None = None,
) -> dict[str, Any]:
    """Render one 2x3 page with one shared normalization, colormap, and colorbar."""
    diff = np.array(case.u_ground - case.u_zero, dtype=float, copy=True)
    panels: list[tuple[str, Array]] = [
        ("u_ground", case.u_ground),
        ("u_zero", case.u_zero),
        ("u_ground-u_zero", diff),
        ("f", case.f),
        (f"f_llm ({f_llm_label_for_arm(arm)})", case.f_llm),
        ("u_llm", u_llm),
    ]
    norm, vmin, vmax = global_color_normalization(arr for _, arr in panels)
    cmap_name = "viridis"
    cmap = plt.get_cmap(cmap_name)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)
    extent = [float(case.x[0]), float(case.x[-1]), float(case.t[-1]), float(case.t[0])]
    for ax, (label, arr) in zip(axes.flat, panels):
        ax.imshow(np.asarray(arr, dtype=float), aspect="auto", extent=extent, norm=norm, cmap=cmap)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("t")
    family = case.metadata.get("source_family") or case.metadata.get("family_bucket")
    kind = case.metadata.get("equation_kind")
    fig.suptitle(
        f"{case.case_id} | PDE={kind} | family={family} | arm={arm} | GLOBAL color scale across all six panels",
        fontsize=12,
    )
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.88, label="shared numeric value")
    if png_path is not None:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=180)
    if pdf is not None:
        pdf.savefig(fig)
    plt.close(fig)
    return {
        "case_id": case.case_id,
        "panel_order": list(PANEL_ORDER),
        "colormap": cmap_name,
        "vmin": vmin,
        "vmax": vmax,
        "normalization": "matplotlib.colors.Normalize shared by all six panels on this page",
        "png_path": str(png_path) if png_path is not None else None,
    }


def generate_six_panel_benchmark(
    *,
    suite_root: Path,
    results_root: Path,
    output_dir: Path,
    arm: str,
    case_ids: Sequence[str],
    pdf_name: str,
    save_png: bool,
    wave_substeps: int,
    no_parity_check: bool = False,
) -> dict[str, Any]:
    """Load, solve, render, and write PDF plus metadata JSON confined to output_dir."""
    output_root = validate_output_dir(output_dir, suite_root, results_root)
    pdf_path, metadata_path = confined_output_paths(output_root, pdf_name)
    safe_case_ids = [validate_case_id(str(cid)) for cid in case_ids]
    output_root.mkdir(parents=True, exist_ok=True)
    loaded = [load_case_data(suite_root, results_root, cid, arm) for cid in safe_case_ids]
    parity_results: list[dict[str, Any]] = []
    if not no_parity_check:
        for kind in KINDS:
            match = next((c for c in loaded if c.metadata.get("equation_kind") == kind), None)
            if match is not None:
                result = parity_check_case(match, wave_substeps=wave_substeps)
                parity_results.append(result)
                if not result["passed"]:
                    raise RuntimeError(f"parity check failed: {result}")
    pages: list[dict[str, Any]] = []
    with PdfPages(pdf_path) as pdf:
        for case in loaded:
            u_llm = solve_from_discrete_forcing(
                case.t, case.x, case.f_llm, case.metadata, wave_substeps=wave_substeps
            )
            if not np.all(np.isfinite(u_llm)):
                raise ValueError(f"u_llm contains non-finite values for {case.case_id}")
            png_path = confined_png_path(output_root, case.case_id) if save_png else None
            pages.append(render_case_page(case, u_llm, arm=arm, pdf=pdf, png_path=png_path))
    metadata = {
        "selected_case_ids": safe_case_ids,
        "panel_order": list(PANEL_ORDER),
        "arm": arm,
        "f_llm_label": f_llm_label_for_arm(arm),
        "wave_substeps": int(wave_substeps),
        "color_scale_contract": "one page-level shared Normalize, same colormap, same vmin/vmax, one shared colorbar",
        "pages": pages,
        "parity_checks": parity_results,
        "outputs": {"pdf": str(pdf_path), "metadata_json": str(metadata_path)},
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def choose_case_ids(args: argparse.Namespace) -> list[str]:
    explicit = _parse_case_ids(args.case_id)
    modes = int(bool(args.representative_8)) + int(bool(args.all_cases)) + int(bool(explicit))
    if modes != 1:
        raise SystemExit("choose exactly one of --representative-8, --all-cases, or --case-id")
    if args.representative_8:
        return select_representative_8(args.results_root)
    if args.all_cases:
        return select_all_cases(args.results_root)
    return [validate_case_id(case_id) for case_id in explicit]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--arm", default="generic_library_ridge")
    parser.add_argument("--representative-8", action="store_true")
    parser.add_argument("--case-id", action="append", help="repeatable or comma-separated case IDs")
    parser.add_argument("--all-cases", action="store_true")
    parser.add_argument("--pdf-name", default="six_panel_benchmark.pdf")
    parser.add_argument("--save-png", action="store_true")
    parser.add_argument("--wave-substeps", type=int, default=5)
    parser.add_argument("--no-parity-check", action="store_true", help="skip cheap true-f parity checks")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        case_ids = choose_case_ids(args)
        metadata = generate_six_panel_benchmark(
            suite_root=args.suite_root,
            results_root=args.results_root,
            output_dir=args.output_dir,
            arm=args.arm,
            case_ids=case_ids,
            pdf_name=args.pdf_name,
            save_png=args.save_png,
            wave_substeps=args.wave_substeps,
            no_parity_check=args.no_parity_check,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"pdf": metadata["outputs"]["pdf"], "metadata_json": metadata["outputs"]["metadata_json"], "cases": case_ids}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
