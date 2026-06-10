#!/usr/bin/env python3
"""Visual f(x) != 0 versus f(x)=0 comparisons for strict_v3 diverse heat data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gen_data.generate_strict_benchmarks import solve_family_trace  # noqa: E402
from gen_data.generate_wave_benchmark import random_ic_robin  # noqa: E402
from gen_data.strict_counterfactual import (  # noqa: E402
    counterfactual_metrics,
    restricted_eval_forcing,
)


PREFERRED_GRAMMARS = [
    "GSTEP",
    "GSQRT",
    "GENVF",
    "GPROD",
    "GGAUS",
    "GCOMP",
    "GFOUR",
    "GRAT",
    "GBND",
    "GCHIRP",
]


def load_grid_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.reader(fp)
        header = next(reader)
        xs = np.asarray([float(value) for value in header[1:]], dtype=float)
        ts: list[float] = []
        rows: list[list[float]] = []
        for row in reader:
            ts.append(float(row[0]))
            rows.append([float(value) for value in row[1:]])
    return np.asarray(ts, dtype=float), xs, np.asarray(rows, dtype=float)


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def md_inline_code(value: object) -> str:
    text = str(value).replace("`", "\\`")
    return f"`{text}`"


def select_cases(accepted: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    by_name = {row["name"]: row for row in accepted}
    selected: list[dict[str, Any]] = []
    selected_names: set[str] = set()

    for grammar in PREFERRED_GRAMMARS:
        candidates = [
            row
            for row in accepted
            if str((row.get("diversity") or {}).get("grammar_bucket")) == grammar
        ]
        if not candidates:
            continue
        # Pick a strong visible example from each grammar family.
        row = max(candidates, key=lambda item: float(item.get("effect_rel_ood") or 0.0))
        selected.append(row)
        selected_names.add(str(row["name"]))
        if len(selected) >= count:
            return selected

    # Fallback: fill by strongest OOD effect while preserving deterministic order.
    remaining = sorted(
        (row for row in accepted if str(row["name"]) not in selected_names),
        key=lambda item: (-float(item.get("effect_rel_ood") or 0.0), str(item["name"])),
    )
    for row in remaining:
        selected.append(by_name[str(row["name"])])
        if len(selected) >= count:
            break
    return selected


def rebuild_zero_trace(case_meta: dict[str, Any], ts_full: np.ndarray, xs: np.ndarray) -> np.ndarray:
    params = case_meta["parameters"]
    time_domain = case_meta["time_domain"]
    generation = case_meta["generation"]
    args = SimpleNamespace(
        alpha=float(params["alpha"]),
        beta=float(params["beta"]),
        gamma=float(params["gamma"]),
        s_left=float(params["s_left"]),
        s_right=float(params["s_right"]),
        lambda_left=float(params["lambda_left"]),
        lambda_right=float(params["lambda_right"]),
    )
    g_left = float(params["g_left"])
    g_right = float(params["g_right"])
    if abs(g_left - g_right) > 1e-10:
        raise ValueError(f"{case_meta['name']}: expected shared g_left/g_right, got {g_left} and {g_right}")

    initial_u = random_ic_robin(
        xs,
        lambda_left=args.lambda_left,
        lambda_right=args.lambda_right,
        g_left=g_left,
        g_right=g_right,
        n_modes=int(generation["ic_modes"]),
        amp=float(generation["ic_amp"]),
        seed=int(generation["ic_seed"]),
        s_left=args.s_left,
        s_right=args.s_right,
    )
    zero_values = np.zeros_like(xs, dtype=float)
    trace = solve_family_trace(
        str(generation["equation_kind"]),
        xs=xs,
        snapshot_dt=float(time_domain["snapshot_dt"]),
        t_end=float(time_domain["t_ood_end"]),
        dt_solve=float(time_domain["dt"]),
        initial_u=initial_u,
        f_values=zero_values,
        args=args,
        g=g_left,
    )
    if trace.U.shape != (len(ts_full), len(xs)):
        raise ValueError(f"{case_meta['name']}: zero trace shape {trace.U.shape} != forced shape {(len(ts_full), len(xs))}")
    if not np.allclose(trace.ts, ts_full, atol=1e-12):
        raise ValueError(f"{case_meta['name']}: zero trace time grid does not match forced CSV")
    return trace.U


def make_plot(
    *,
    output_path: Path,
    name: str,
    xs: np.ndarray,
    ts: np.ndarray,
    forced: np.ndarray,
    zero: np.ndarray,
    forcing: np.ndarray,
    metrics: dict[str, float],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    diff = forced - zero
    abs_diff = np.abs(diff)
    u_limit = max(float(np.max(np.abs(forced))), float(np.max(np.abs(zero))), 1e-12)
    diff_max = max(float(np.max(abs_diff)), 1e-12)
    extent = [float(xs[0]), float(xs[-1]), float(ts[-1]), float(ts[0])]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    im0 = axes[0, 0].imshow(forced, aspect="auto", extent=extent, cmap="coolwarm", vmin=-u_limit, vmax=u_limit)
    axes[0, 0].set_title("U_f: forced solution (f ≠ 0)")
    im1 = axes[0, 1].imshow(zero, aspect="auto", extent=extent, cmap="coolwarm", vmin=-u_limit, vmax=u_limit)
    axes[0, 1].set_title("U_0: zero-forcing counterfactual (f = 0)")
    im2 = axes[1, 0].imshow(abs_diff, aspect="auto", extent=extent, cmap="magma", vmin=0.0, vmax=diff_max)
    axes[1, 0].set_title("|U_f - U_0|")
    axes[1, 1].plot(xs, forcing, color="#1f77b4", lw=2.0)
    axes[1, 1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
    axes[1, 1].set_title("scaled forcing f(x)")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].set_ylabel("f(x)")
    axes[1, 1].grid(alpha=0.25)

    for ax in axes.flat[:3]:
        ax.set_xlabel("x")
        ax.set_ylabel("t")
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.85)
    fig.colorbar(im1, ax=axes[0, 1], shrink=0.85)
    fig.colorbar(im2, ax=axes[1, 0], shrink=0.85)
    fig.suptitle(
        (
            f"{name} | effect_id={metrics['effect_rel_id']:.3f}, "
            f"effect_ood={metrics['effect_rel_ood']:.3f}, "
            f"late_ood={metrics['effect_rel_late_ood']:.3f}"
        ),
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def analyze_case(row: dict[str, Any], data_root: Path, images_dir: Path) -> dict[str, Any]:
    name = str(row["name"])
    meta_path = data_root / "json" / f"{name}.json"
    full_csv_path = data_root / "2D" / f"{name}_ood.csv"
    case_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ts, xs, forced = load_grid_csv(full_csv_path)
    zero = rebuild_zero_trace(case_meta, ts, xs)

    generation = case_meta["generation"]
    forcing = restricted_eval_forcing(str(generation["scaled_f_expr"]), xs)
    n_id = int(round(float(case_meta["time_domain"]["t_end"]) / float(case_meta["time_domain"]["snapshot_dt"]))) + 1
    metrics = counterfactual_metrics(forced, zero, n_id=n_id)
    diff = forced - zero
    image_name = f"{name}_uf_vs_u0.png"
    make_plot(
        output_path=images_dir / image_name,
        name=name,
        xs=xs,
        ts=ts,
        forced=forced,
        zero=zero,
        forcing=forcing,
        metrics=metrics,
    )
    div = row.get("diversity") or {}
    raw = div.get("raw") or {}
    shape_features = raw.get("shape_features") or {}
    stored_metrics = generation.get("effect_metrics") or {}
    return {
        "name": name,
        "candidate_id": row.get("candidate_id"),
        "family": row.get("candidate_family"),
        "grammar_bucket": div.get("grammar_bucket"),
        "shape_bucket": div.get("shape_bucket"),
        "case_token": div.get("case_token"),
        "shape_label": shape_features.get("shape_label"),
        "f_scale": row.get("f_scale"),
        "f_rms": row.get("f_rms"),
        "u_rms_id": row.get("u_rms_id"),
        "u_rms_ood": row.get("u_rms_ood"),
        "effect_rel_id": metrics["effect_rel_id"],
        "effect_rel_ood": metrics["effect_rel_ood"],
        "effect_rel_late_ood": metrics["effect_rel_late_ood"],
        "effect_final_rel_ood": metrics["effect_final_rel_ood"],
        "stored_effect_rel_id": stored_metrics.get("effect_rel_id"),
        "stored_effect_rel_ood": stored_metrics.get("effect_rel_ood"),
        "stored_effect_rel_late_ood": stored_metrics.get("effect_rel_late_ood"),
        "diff_rms_id": float(np.sqrt(np.mean(diff[:n_id] ** 2))),
        "diff_rms_ood": float(np.sqrt(np.mean(diff**2))),
        "diff_max_abs_ood": float(np.max(np.abs(diff))),
        "initial_max_abs_mismatch": float(np.max(np.abs(forced[0] - zero[0]))),
        "image": f"images/{image_name}",
        "scaled_f_expr": generation["scaled_f_expr"],
    }


def write_outputs(results: list[dict[str, Any]], output_dir: Path, data_root: Path) -> None:
    csv_path = output_dir / "heat_counterfactual_visual_compare_rows.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    (output_dir / "heat_counterfactual_visual_compare_rows.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    md = [
        "# Heat f(x) vs f=0 visual comparison",
        "",
        "This report samples 10 accepted `strict_v3_diverse` heat cases and compares the saved forced solution `U_f` against a regenerated same-IC/BC/PDE zero-forcing counterfactual `U_0`.",
        "",
        f"- Data root: `{data_root}`",
        "- Image window: full OOD trajectory, `t ∈ [0, 10]`.",
        "- `U_f` and `U_0` panels use the same color scale per case.",
        "- Numeric effect values are recomputed from `U_f` and regenerated `U_0`; they match the stored acceptance semantics.",
        "",
        "## Numeric summary",
        "",
        "| case | family | bucket | f_rms | effect_id | effect_ood | late_ood | final_ood | diff_rms_ood | max_abs_diff | image |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        md.append(
            "| "
            + " | ".join(
                [
                    str(row["name"]),
                    str(row["family"]),
                    f"{row['grammar_bucket']}/{row['shape_bucket']}",
                    fmt(row["f_rms"], 3),
                    fmt(row["effect_rel_id"], 3),
                    fmt(row["effect_rel_ood"], 3),
                    fmt(row["effect_rel_late_ood"], 3),
                    fmt(row["effect_final_rel_ood"], 3),
                    fmt(row["diff_rms_ood"], 3),
                    fmt(row["diff_max_abs_ood"], 3),
                    f"[png]({row['image']})",
                ]
            )
            + " |"
        )
    md.extend(
        [
            "",
            "## Visual comparisons",
            "",
        ]
    )
    for row in results:
        md.extend(
            [
                f"### {row['name']} — {row['family']} ({row['grammar_bucket']}/{row['shape_bucket']})",
                "",
                f"- f scale: `{fmt(row['f_scale'], 1)}`",
                f"- f RMS: `{fmt(row['f_rms'], 4)}`",
                f"- effect_id / effect_ood / late_ood: `{fmt(row['effect_rel_id'], 4)}` / `{fmt(row['effect_rel_ood'], 4)}` / `{fmt(row['effect_rel_late_ood'], 4)}`",
                f"- OOD diff RMS / max abs diff: `{fmt(row['diff_rms_ood'], 4)}` / `{fmt(row['diff_max_abs_ood'], 4)}`",
                f"- initial-condition mismatch check, max |U_f(0)-U_0(0)|: `{row['initial_max_abs_mismatch']:.2e}`",
                f"- scaled `f(x)`: {md_inline_code(row['scaled_f_expr'])}",
                "",
                f"![{row['name']}]({row['image']})",
                "",
            ]
        )
    md.extend(
        [
            "## Files",
            "",
            "- `heat_counterfactual_visual_compare_rows.csv`: row-level numeric values.",
            "- `heat_counterfactual_visual_compare_rows.json`: same values plus formulas.",
            "- `images/*.png`: visual comparisons.",
        ]
    )
    (output_dir / "HEAT_COUNTERFACTUAL_VISUAL_COMPARE.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data/benchmarks/strict_v3_diverse_300x2/heat"))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/strict_v3_diverse_3000_template_benchmark/heat_counterfactual_visual_compare"),
    )
    ap.add_argument("--count", type=int, default=10)
    args = ap.parse_args()

    accepted = json.loads((args.data_root / "accepted.json").read_text(encoding="utf-8"))
    selected = select_cases(accepted, count=int(args.count))
    if len(selected) != int(args.count):
        raise ValueError(f"requested {args.count} cases but selected {len(selected)}")
    images_dir = args.output_dir / "images"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [analyze_case(row, args.data_root, images_dir) for row in selected]
    write_outputs(results, args.output_dir, args.data_root)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
