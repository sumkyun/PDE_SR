#!/usr/bin/env python3
"""Generate presentation figures for representative 06_large_pde cases.

Each figure uses the presentation-oriented contract requested by the experiment
owner:

Top row:
  1. saved/ground-truth u(t,x)
  2. forward-solved u(t,x) using the LLM fitted source/boundary expression
  3. LLM fitted effective source term, or g(t) for boundary cases

Bottom row:
  4. u_forward - u_truth
  5. fitted source/g residual against metadata truth
  6. direct PDE residual, or left-boundary residual for g(t)
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
try:
    import numpy as np
except ModuleNotFoundError:  # allow system Python + repo venv packages
    site_packages = REPO_ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if site_packages.exists():
        sys.path.append(str(site_packages))
    import numpy as np

REPORT_DIR = ROOT / "outputs" / "reports"
FIG_DIR = ROOT / "figures" / "representative_settings"
SUMMARY_PATH = ROOT / "representative_experiment_settings_summary.json"

PANEL_W = 540
PANEL_H = 350
TITLE_H = 160
MARGIN = 28
GAP = 24


CASES = [
    {
        "slug": "01_fx_highres_fail",
        "title": "f(x) high-res fail",
        "selection_role": "f(x) high-resolution failure",
        "data_root": ROOT / "data" / "01_high_resolution_id01",
        "problem": "ID_01",
        "summary": REPORT_DIR / "01_high_resolution_id01_ID_01_evolve_summary.json",
        "prompt": REPORT_DIR / "01_high_resolution_id01_ID_01_evolve_iter01_prompt.txt",
        "target_kind": "fx",
    },
    {
        "slug": "02_fx_validation_pass",
        "title": "f(x) validation pass",
        "selection_role": "f(x) validation success",
        "data_root": ROOT / "data" / "02_validation_06_24",
        "problem": "ID_01",
        "summary": REPORT_DIR / "02_validation_06_24_ID_01_evolve_summary.json",
        "prompt": REPORT_DIR / "02_validation_06_24_ID_01_evolve_iter01_prompt.txt",
        "target_kind": "fx",
    },
    {
        "slug": "03_fxt_easy_pass",
        "title": "easy f(x,t) pass",
        "selection_role": "easy f(x,t) success",
        "data_root": ROOT / "data" / "03_validation_06_24_regenerated",
        "problem": "ID_01",
        "summary": REPORT_DIR / "03_validation_06_24_regenerated_ID_01_evolve_fxt_summary.json",
        "prompt": REPORT_DIR / "03_validation_06_24_regenerated_ID_01_evolve_fxt_iter01_prompt.txt",
        "target_kind": "fxt",
    },
    {
        "slug": "04_gt_pass",
        "title": "g(t) boundary pass",
        "selection_role": "g(t) success",
        "data_root": ROOT / "data" / "04_validation_06_24_g",
        "problem": "ID_02",
        "summary": REPORT_DIR / "ID_02_evolve_gt_summary.json",
        "prompt": REPORT_DIR / "ID_02_evolve_gt_iter01_prompt.txt",
        "target_kind": "gt",
    },
    {
        "slug": "05_strict_fxt_pass",
        "title": "strict f(x,t) pass",
        "selection_role": "strict f(x,t) success",
        "data_root": ROOT / "data" / "05_fxt_benchmark_ladder",
        "problem": "ID_01",
        "summary": REPORT_DIR / "ID_01_evolve_fxt_summary.json",
        "prompt": REPORT_DIR / "ID_01_evolve_fxt_iter01_prompt.txt",
        "target_kind": "fxt",
    },
    {
        "slug": "06_strict_fxt_fail",
        "title": "strict f(x,t) fail",
        "selection_role": "strict f(x,t) failure",
        "data_root": ROOT / "data" / "05_fxt_benchmark_ladder",
        "problem": "ID_04",
        "summary": REPORT_DIR / "ID_04_evolve_fxt_summary.json",
        "prompt": REPORT_DIR / "ID_04_evolve_fxt_iter01_prompt.txt",
        "target_kind": "fxt",
    },
    {
        "slug": "07_hard_fxt_50iter_fail",
        "title": "hard f(x,t) 50-run fail",
        "selection_role": "hard f(x,t) failure after full 50 iterations",
        "data_root": ROOT / "data" / "05_fxt_benchmark_ladder",
        "problem": "ID_08",
        "summary": REPORT_DIR / "ID_08_evolve_fxt_summary.json",
        "prompt": REPORT_DIR / "ID_08_evolve_fxt_iter01_prompt.txt",
        "target_kind": "fxt",
    },
]


def _load_font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


TITLE_FONT = _load_font(42, bold=True)
SUBTITLE_FONT = _load_font(26)
PANEL_FONT = _load_font(31, bold=True)
AXIS_FONT = _load_font(24)
STAT_FONT = _load_font(21)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def csv_base(data_root: Path, problem: str) -> Path:
    legacy = data_root / "2D" / problem
    if legacy.exists():
        return legacy
    return data_root / "csv" / problem


def read_grid(data_root: Path, problem: str, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    path = csv_base(data_root, problem) / f"{field}.csv"
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        header = next(reader)
        xs = np.asarray([float(x) for x in header[1:]], dtype=float)
        times: list[float] = []
        rows: list[list[float]] = []
        for row in reader:
            times.append(float(row[0]))
            rows.append([float(v) for v in row[1:]])
    return np.asarray(times, dtype=float), xs, np.asarray(rows, dtype=float)


def truth_expr(meta: dict[str, Any], target_kind: str) -> str:
    if target_kind == "gt":
        return str((meta.get("left_forcing") or {}).get("python") or "0")
    return str(((meta.get("f") or {}).get("python") or (meta.get("forcing_term") or {}).get("python") or "0"))


def best_attempt(summary: dict[str, Any]) -> dict[str, Any]:
    best = summary.get("best_attempt") or {}
    if best:
        return best
    attempts = summary.get("attempts") or []
    if attempts:
        def score(item: dict[str, Any]) -> float:
            ev = item.get("evaluation") or (((item.get("fit") or {}).get("best") or {}).get("evaluation") or {})
            return float(ev.get("combined_residual_mse", ev.get("pde_residual_mse", math.inf)))
        return min(attempts, key=score)
    return {}


def candidate_and_eval(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    best = best_attempt(summary)
    fit_best = (best.get("fit") or {}).get("best") or {}
    candidate = best.get("candidate") or fit_best.get("fitted_candidate") or {}
    evaluation = best.get("evaluation") or fit_best.get("evaluation") or {}
    acceptance = fit_best.get("acceptance") or {}
    return best, candidate, evaluation, acceptance


def eval_expr(expr: str, *, x: Any, t: Any) -> np.ndarray:
    env = {
        "x": x,
        "t": t,
        "pi": math.pi,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "pow": np.power,
        "np": np,
    }
    out = eval(expr, {"__builtins__": {}}, env)  # noqa: S307 - local experiment expressions only.
    return np.asarray(out, dtype=float)


def broadcast_to_grid(value: Any, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.shape == ():
        arr = np.full(shape, float(arr), dtype=float)
    return np.broadcast_to(arr, shape).astype(float, copy=False)


def source_field(expr: str, times: np.ndarray, xs: np.ndarray, target_kind: str) -> np.ndarray:
    tt, xx = np.meshgrid(times, xs, indexing="ij")
    if target_kind == "gt":
        values = eval_expr(expr, x=np.zeros_like(times), t=times)
        return np.broadcast_to(np.asarray(values, dtype=float)[:, None], (len(times), len(xs)))
    return broadcast_to_grid(eval_expr(expr, x=xx, t=tt), (len(times), len(xs)))


def is_dirichlet_zero(meta: dict[str, Any]) -> bool:
    return bool(meta.get("benchmark_suite") == "05_fxt_benchmark_ladder")


def enforce_boundary(
    u: np.ndarray,
    *,
    dx: float,
    t: float,
    meta: dict[str, Any],
    target_kind: str,
    g_func: Callable[[float], float] | None,
) -> None:
    if is_dirichlet_zero(meta):
        u[0] = 0.0
        u[-1] = 0.0
        return
    params = meta.get("parameters") or {}
    s_left = float(params.get("s_left", 1.0))
    s_right = float(params.get("s_right", 1.0))
    lam_left = float(params.get("lambda_left", 1.0))
    lam_right = float(params.get("lambda_right", 1.0))
    if target_kind == "gt" and g_func is not None:
        g_left = float(g_func(t))
    else:
        g_left = float(params.get("g_left", 0.0))
    g_right = float(params.get("g_right", 0.0))

    left_den = s_left - dx * lam_left
    right_den = s_right + dx * lam_right
    if abs(left_den) < 1e-12 or abs(right_den) < 1e-12:
        return
    u[0] = (s_left * u[1] - dx * g_left) / left_den
    u[-1] = (s_right * u[-2] + dx * g_right) / right_den


def forward_solve(
    *,
    meta: dict[str, Any],
    target_kind: str,
    times: np.ndarray,
    xs: np.ndarray,
    u0: np.ndarray,
    coeffs: dict[str, float],
    fitted_expr: str,
) -> tuple[np.ndarray, str]:
    dx = float(xs[1] - xs[0])
    td = meta.get("time_domain") or {}
    meta_dt = float(td.get("dt") or min(np.diff(times)))
    alpha = float(coeffs.get("alpha", coeffs.get("u_xx", (meta.get("parameters") or {}).get("alpha", 0.01))))
    beta = float(coeffs.get("beta", coeffs.get("u", (meta.get("parameters") or {}).get("beta", 0.03))))
    source_coeff = float(coeffs.get("source", 0.0))
    stable_dt = 0.45 * dx * dx / max(abs(alpha), 1e-12)
    base_dt = min(meta_dt, stable_dt)

    if target_kind == "gt":
        def g_func(t_scalar: float) -> float:
            return float(np.asarray(eval_expr(fitted_expr, x=0.0, t=t_scalar)))
    else:
        g_func = None

    def effective_source(x_vec: np.ndarray, t_scalar: float) -> np.ndarray:
        if target_kind == "gt":
            return np.zeros_like(x_vec, dtype=float)
        vals = eval_expr(fitted_expr, x=x_vec, t=np.full_like(x_vec, t_scalar, dtype=float))
        vals = np.broadcast_to(np.asarray(vals, dtype=float), x_vec.shape)
        return source_coeff * vals

    u = np.asarray(u0, dtype=float).copy()
    out = np.empty((len(times), len(xs)), dtype=float)
    current_t = float(times[0])
    enforce_boundary(u, dx=dx, t=current_t, meta=meta, target_kind=target_kind, g_func=g_func)
    out[0] = u.copy()

    for save_idx in range(1, len(times)):
        target_t = float(times[save_idx])
        delta = target_t - current_t
        n_steps = max(1, int(math.ceil(delta / base_dt)))
        dt = delta / n_steps
        for _ in range(n_steps):
            enforce_boundary(u, dx=dx, t=current_t, meta=meta, target_kind=target_kind, g_func=g_func)
            lap = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
            src = effective_source(xs[1:-1], current_t)
            u[1:-1] = u[1:-1] + dt * (alpha * lap + beta * u[1:-1] + src)
            current_t += dt
            enforce_boundary(u, dx=dx, t=current_t, meta=meta, target_kind=target_kind, g_func=g_func)
            if (not np.all(np.isfinite(u))) or float(np.max(np.abs(u))) > 1e4:
                clipped = np.nan_to_num(u, nan=0.0, posinf=1e4, neginf=-1e4)
                clipped = np.clip(clipped, -1e4, 1e4)
                out[save_idx:] = clipped
                return out, f"forward_solve=unstable/clipped near t={current_t:.4g}"
        out[save_idx] = u.copy()
    return out, "forward_solve=ok"


def direct_residual(
    *,
    target_kind: str,
    meta: dict[str, Any],
    u: np.ndarray,
    u_t: np.ndarray,
    u_x: np.ndarray,
    u_xx: np.ndarray,
    fitted_effective: np.ndarray,
    fitted_expr: str,
    coeffs: dict[str, float],
    times: np.ndarray,
    xs: np.ndarray,
) -> np.ndarray:
    if target_kind == "gt":
        alpha = float(coeffs.get("alpha", (meta.get("parameters") or {}).get("alpha", 0.01)))
        beta = float(coeffs.get("beta", (meta.get("parameters") or {}).get("beta", 0.03)))
        g_fit = source_field(fitted_expr, times, xs, target_kind="gt")[:, 0]
        left_trace = u[:, 0] + u_x[:, 0]
        boundary_residual = left_trace - g_fit
        return np.broadcast_to(boundary_residual[:, None], u.shape)
    alpha = float(coeffs.get("u_xx", (meta.get("parameters") or {}).get("alpha", 0.01)))
    beta = float(coeffs.get("u", (meta.get("parameters") or {}).get("beta", 0.03)))
    return u_t - (alpha * u_xx + beta * u + fitted_effective)


def scale_bounds(arrays: list[np.ndarray], *, symmetric: bool = False) -> tuple[float, float]:
    data = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    data = data[np.isfinite(data)]
    if data.size == 0:
        return -1.0, 1.0
    if symmetric:
        m = float(np.max(np.abs(data)))
        if m == 0:
            m = 1.0
        return -m, m
    lo = float(np.min(data))
    hi = float(np.max(data))
    if lo == hi:
        pad = max(abs(lo), 1.0) * 0.1
        return lo - pad, hi + pad
    return lo, hi


def colorize(v: float, lo: float, hi: float) -> tuple[int, int, int]:
    if not math.isfinite(v):
        return 0, 0, 0
    z = max(0.0, min(1.0, (v - lo) / max(hi - lo, 1e-30)))
    if z < 0.5:
        a = z / 0.5
        return int(40 + a * 215), int(80 + a * 175), 255
    a = (z - 0.5) / 0.5
    return 255, int(255 - a * 215), int(255 - a * 215)


def heatmap(arr: np.ndarray, width: int, height: int, *, bounds: tuple[float, float]) -> Image.Image:
    data = np.asarray(arr, dtype=float)
    rows, cols = data.shape
    lo, hi = bounds
    img = Image.new("RGB", (width, height), "white")
    pix = img.load()
    for y in range(height):
        i = min(rows - 1, int(y * rows / height))
        for x in range(width):
            j = min(cols - 1, int(x * cols / width))
            pix[x, y] = colorize(float(data[i, j]), lo, hi)
    return img


def draw_case_figure(case: dict[str, Any]) -> dict[str, Any]:
    data_root: Path = case["data_root"]
    problem: str = case["problem"]
    target_kind: str = case["target_kind"]
    meta = read_json(data_root / "json" / f"{problem}.json")
    summary = read_json(case["summary"])
    best, candidate, evaluation, acceptance = candidate_and_eval(summary)
    fitted_expr = str(candidate.get("expression") or evaluation.get("expression") or "0")
    coeffs = evaluation.get("pde_coefficients") or ((candidate.get("pde_fit") or {}).get("coefficients")) or {}

    times, xs, u_truth = read_grid(data_root, problem, "u")
    _, _, u_t = read_grid(data_root, problem, "u_t")
    _, _, u_x = read_grid(data_root, problem, "u_x")
    _, _, u_xx = read_grid(data_root, problem, "u_xx")
    expr_truth = truth_expr(meta, target_kind)

    truth_raw = source_field(expr_truth, times, xs, target_kind)
    fitted_raw = source_field(fitted_expr, times, xs, target_kind)
    if target_kind == "gt":
        truth_effective = truth_raw
        fitted_effective = fitted_raw
        third_label = "LLM g(t)"
        fifth_label = "g residual"
        sixth_label = "BC residual"
    else:
        gamma = float((meta.get("parameters") or {}).get("gamma", 1.0))
        source_coeff = float(coeffs.get("source", gamma))
        truth_effective = gamma * truth_raw
        fitted_effective = source_coeff * fitted_raw
        third_label = "LLM source"
        fifth_label = "source residual"
        sixth_label = "PDE residual"

    try:
        u_sim, solve_note = forward_solve(
            meta=meta,
            target_kind=target_kind,
            times=times,
            xs=xs,
            u0=u_truth[0],
            coeffs={str(k): float(v) for k, v in coeffs.items()},
            fitted_expr=fitted_expr,
        )
    except Exception as exc:  # keep presentation generation robust; make failure visible.
        u_sim = np.full_like(u_truth, np.nan)
        solve_note = f"forward_solve=failed: {exc}"

    u_residual = u_sim - u_truth
    source_residual = fitted_effective - truth_effective
    residual = direct_residual(
        target_kind=target_kind,
        meta=meta,
        u=u_truth,
        u_t=u_t,
        u_x=u_x,
        u_xx=u_xx,
        fitted_effective=fitted_effective,
        fitted_expr=fitted_expr,
        coeffs={str(k): float(v) for k, v in coeffs.items()},
        times=times,
        xs=xs,
    )

    truth_u_bounds = scale_bounds([u_truth])
    sim_finite = u_sim[np.isfinite(u_sim)]
    truth_finite = u_truth[np.isfinite(u_truth)]
    if sim_finite.size and truth_finite.size:
        sim_max = float(np.max(np.abs(sim_finite)))
        truth_max = max(float(np.max(np.abs(truth_finite))), 1e-12)
        u_bounds = scale_bounds([u_truth, u_sim]) if sim_max <= 20.0 * truth_max else truth_u_bounds
    else:
        u_bounds = truth_u_bounds

    panels = [
        {"label": "truth u", "array": u_truth, "bounds": u_bounds},
        {"label": "LLM-solved u", "array": u_sim, "bounds": u_bounds},
        {"label": third_label, "array": fitted_effective, "bounds": scale_bounds([truth_effective, fitted_effective])},
        {"label": "u residual", "array": u_residual, "bounds": scale_bounds([u_residual], symmetric=True)},
        {"label": fifth_label, "array": source_residual, "bounds": scale_bounds([source_residual], symmetric=True)},
        {"label": sixth_label, "array": residual, "bounds": scale_bounds([residual], symmetric=True)},
    ]

    full_w = MARGIN * 2 + PANEL_W * 3 + GAP * 2
    full_h = TITLE_H + MARGIN * 2 + PANEL_H * 2 + GAP
    canvas = Image.new("RGB", (full_w, full_h), "white")
    draw = ImageDraw.Draw(canvas)
    title = f"{case['title']} - {data_root.name}/{problem}"
    draw.text((MARGIN, 10), title, fill=(0, 0, 0), font=TITLE_FONT)
    draw.text(
        (MARGIN, 62),
        f"top: truth u | solved u from LLM f/g | LLM f/g, bottom: residuals | grid={len(times)}x{len(xs)}",
        fill=(45, 45, 45),
        font=SUBTITLE_FONT,
    )
    draw.text(
        (MARGIN, 103),
        "축: 가로=x(공간, 0→1), 세로=t(시간, 위→아래) | 색: 파랑=낮은 값, 흰색=중간, 빨강=높은 값",
        fill=(20, 20, 20),
        font=AXIS_FONT,
    )
    draw.text(
        (MARGIN, 133),
        f"식: {fitted_expr[:120]}" + ("..." if len(fitted_expr) > 120 else ""),
        fill=(20, 20, 20),
        font=STAT_FONT,
    )

    for idx, panel in enumerate(panels):
        row = idx // 3
        col = idx % 3
        x0 = MARGIN + col * (PANEL_W + GAP)
        y0 = TITLE_H + MARGIN + row * (PANEL_H + GAP)
        arr = np.asarray(panel["array"], dtype=float)
        draw.rectangle([x0 - 1, y0 - 1, x0 + PANEL_W, y0 + PANEL_H], outline=(200, 200, 200))
        draw.text((x0, y0 - 43), str(panel["label"]), fill=(0, 0, 0), font=PANEL_FONT)
        hm_h = PANEL_H - 78
        canvas.paste(heatmap(arr, PANEL_W, hm_h, bounds=panel["bounds"]), (x0, y0))
        finite = arr[np.isfinite(arr)]
        lo = float(np.min(finite)) if finite.size else math.nan
        hi = float(np.max(finite)) if finite.size else math.nan
        draw.text((x0 + 8, y0 + hm_h + 6), "x: 공간좌표,  y: 시간", fill=(30, 30, 30), font=AXIS_FONT)
        draw.text((x0 + 8, y0 + hm_h + 42), f"min={lo:.3g}   max={hi:.3g}", fill=(40, 40, 40), font=STAT_FONT)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{case['slug']}.png"
    canvas.save(out)

    time_domain = meta.get("time_domain") or {}
    save_interval = time_domain.get("save_interval")
    if save_interval is None and len(times) > 1:
        save_interval = float(times[1] - times[0])
    prompt_text = case["prompt"].read_text(encoding="utf-8", errors="replace") if case["prompt"].exists() else ""
    u_rmse = float(np.sqrt(np.nanmean(np.square(u_residual))))
    source_rmse = float(np.sqrt(np.nanmean(np.square(source_residual))))
    return {
        "slug": case["slug"],
        "title": case["title"],
        "selection_role": case["selection_role"],
        "target_kind": target_kind,
        "data_root": str(data_root.relative_to(ROOT)),
        "problem": problem,
        "figure": str(out.relative_to(ROOT)),
        "figure_contract": ["truth u", "forward u from LLM f/g", "LLM f/g", "u residual", "f/g residual", "PDE or boundary residual"],
        "forward_solve_note": solve_note,
        "forward_u_rmse": u_rmse,
        "f_or_g_effective_residual_rmse": source_rmse,
        "metadata": rel(data_root / "json" / f"{problem}.json"),
        "summary": rel(case["summary"]),
        "prompt": rel(case["prompt"]),
        "grid_shape": [int(len(times)), int(len(xs))],
        "t_range": [float(times[0]), float(times[-1])],
        "x_range": [float(xs[0]), float(xs[-1])],
        "save_interval": save_interval,
        "metadata_dt": time_domain.get("dt"),
        "metadata_Nx": time_domain.get("Nx"),
        "truth_expression": expr_truth,
        "fitted_expression": fitted_expr,
        "equation": (meta.get("equation") or {}).get("python"),
        "parameters": meta.get("parameters"),
        "initial_condition": meta.get("initial_condition"),
        "boundary_conditions": meta.get("boundary_conditions"),
        "model": summary.get("model"),
        "iterations_run": summary.get("iterations_run"),
        "best_iteration": best.get("iteration"),
        "stopped_early": summary.get("stopped_early"),
        "valid_fit_attempts": summary.get("valid_fit_attempts"),
        "prompt_leakage_check": summary.get("prompt_leakage_check"),
        "pass": evaluation.get("pass", acceptance.get("pass")),
        "pde_residual_max_abs": evaluation.get("pde_residual_max_abs"),
        "pde_residual_mean_abs": evaluation.get("pde_residual_mean_abs"),
        "pde_ut_nmse_raw": evaluation.get("pde_ut_nmse_raw"),
        "left_boundary_residual_max_abs": evaluation.get("left_boundary_residual_max_abs"),
        "pde_coefficients": coeffs,
        "llm_input_summary": {
            "prompt_chars": len(prompt_text),
            "first_line": prompt_text.splitlines()[0] if prompt_text else None,
            "contains_allowed_primitives": "allowed_primitives" in prompt_text,
            "contains_raw_csv_names": any(name in prompt_text for name in ["u.csv", "u_t.csv", "u_x.csv", "u_xx.csv"]),
            "contains_truth_expression": expr_truth in prompt_text if expr_truth else False,
        },
    }


def main() -> None:
    summaries = [draw_case_figure(case) for case in CASES]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps({"cases": summaries}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(SUMMARY_PATH), "figures": [s["figure"] for s in summaries]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
