#!/usr/bin/env python3
"""Visual f(x) != 0 versus f(x)=0 comparisons for strict_v3 diverse heat data."""

from __future__ import annotations

import argparse
import csv
import json
import re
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


EFFECT_SCORE_KEYS = ("effect_rel_ood", "effect_rel_late_ood", "effect_final_rel_ood")


def find_korean_font() -> Path | None:
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnGraphic.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def configure_matplotlib_korean_font() -> None:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = find_korean_font()
    if font_path is None:
        return
    font_manager.fontManager.addfont(str(font_path))
    font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False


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
    return f"{float(value):.{digits}e}"


def md_inline_code(value: object) -> str:
    text = str(value).replace("`", "\\`")
    return f"`{text}`"


def md_table_cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def readable_formula(expr: object) -> str:
    """Return a display-only f(x) formula with less numeric noise.

    The exact generated expression remains in ``scaled_f_expr`` in the JSON/CSV
    outputs.  This version is for the human-facing Markdown/PDF report.
    """

    text = str(expr)
    leading_product = re.match(
        r"^\(([-+]?\d+(?:\.\d+)?)\)\*\(\(([-+]?\d+(?:\.\d+)?)\)\*\((.*)\)\)$",
        text,
    )
    if leading_product:
        a, b, body = leading_product.groups()
        text = f"({float(a) * float(b):.2f})*({body})"

    number = re.compile(r"(?<![A-Za-z_0-9.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)

    def repl(match: re.Match[str]) -> str:
        # Keep structural integer powers readable, e.g. ``(x - 0.50)**4``.
        # Other numeric literals in displayed formulas are user-facing
        # constants/parameters and should be rounded to two decimals.
        if match.start() >= 2 and text[match.start() - 2 : match.start()] == "**":
            return match.group(0)
        token = match.group(0)
        value = float(token)
        return f"{value:.2f}"

    return number.sub(repl, text)


def effect_score(row: dict[str, Any]) -> float:
    """Score how strongly the saved forced heat solution differs from f=0."""

    return float(sum(float(row.get(key) or 0.0) for key in EFFECT_SCORE_KEYS))


def select_cases(accepted: list[dict[str, Any]], count: int, evolution_num: int) -> list[dict[str, Any]]:
    """Review the top ``evolution_num`` effect candidates and report the strongest.

    This report is not an external LLM evolution run.  The user-facing
    ``evolution_num`` is recorded as the selection budget: rank all 300 heat
    cases by forced-vs-zero effect, review the top N, then draw the top
    ``count`` cases from that reviewed pool.
    """

    reviewed_count = max(int(evolution_num), int(count))
    ranked = sorted(
        accepted,
        key=lambda item: (-effect_score(item), -float(item.get("effect_rel_ood") or 0.0), str(item["name"])),
    )
    selected: list[dict[str, Any]] = []
    for rank, row in enumerate(ranked[:reviewed_count], start=1):
        if len(selected) >= count:
            break
        annotated = dict(row)
        annotated["selection_rank"] = rank
        annotated["selection_score"] = effect_score(row)
        annotated["candidate_review_count"] = reviewed_count
        annotated["evolution_num"] = int(evolution_num)
        annotated["selection_policy"] = "top_effect_score_from_evolution_budget"
        selected.append(annotated)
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

    configure_matplotlib_korean_font()
    diff = forced - zero
    abs_diff = np.abs(diff)
    u_limit = max(float(np.max(np.abs(forced))), float(np.max(np.abs(zero))), 1e-12)
    diff_max = max(float(np.max(abs_diff)), 1e-12)
    extent = [float(xs[0]), float(xs[-1]), float(ts[-1]), float(ts[0])]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    im0 = axes[0, 0].imshow(forced, aspect="auto", extent=extent, cmap="coolwarm", vmin=-u_limit, vmax=u_limit)
    axes[0, 0].set_title("U_f: 외력이 있는 해 (f ≠ 0)")
    im1 = axes[0, 1].imshow(zero, aspect="auto", extent=extent, cmap="coolwarm", vmin=-u_limit, vmax=u_limit)
    axes[0, 1].set_title("U_0: 외력을 제거한 비교 해 (f = 0)")
    im2 = axes[1, 0].imshow(abs_diff, aspect="auto", extent=extent, cmap="magma", vmin=0.0, vmax=diff_max)
    axes[1, 0].set_title("|U_f - U_0|: 두 해의 차이")
    axes[1, 1].plot(xs, forcing, color="#1f77b4", lw=2.0)
    axes[1, 1].axhline(0.0, color="black", lw=0.8, alpha=0.6)
    axes[1, 1].set_title("사용한 외력 함수 f(x)")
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
            f"{name} | ID 차이={fmt(metrics['effect_rel_id'], 2)}, "
            f"전체 차이={fmt(metrics['effect_rel_ood'], 2)}, "
            f"후반 차이={fmt(metrics['effect_rel_late_ood'], 2)}"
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
        "selection_rank": row.get("selection_rank"),
        "selection_score": row.get("selection_score"),
        "candidate_review_count": row.get("candidate_review_count"),
        "evolution_num": row.get("evolution_num"),
        "selection_policy": row.get("selection_policy"),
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
        "display_f_expr": readable_formula(generation["scaled_f_expr"]),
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
        "# Heat 데이터: f(x)를 넣었을 때와 f=0일 때의 차이 비교",
        "",
        "이 문서는 생성된 heat 데이터 300개를 `f(x)≠0` 해와 `f(x)=0` counterfactual 해의 차이로 정렬한 뒤, 차이가 가장 극심한 케이스를 골라 눈으로 확인하기 위한 보고서입니다.",
        "",
        f"- 진화/검토 예산: `{int(results[0].get('evolution_num') or len(results))}`",
        f"- 실제 검토 후보 수: `{int(results[0].get('candidate_review_count') or len(results))}` / 300",
        f"- 최종 그림 수: `{len(results)}`",
        "- 선택 점수: `effect_ood + late_ood + final_ood`입니다. 즉 전체 시간, 후반 시간, 마지막 시간에서 `U_f`와 `U_0`가 크게 갈라지는 케이스를 우선했습니다.",
        "",
        "비교 방법은 단순합니다. 같은 초기조건, 같은 경계조건, 같은 PDE 설정을 그대로 두고, 아래 두 경우만 비교했습니다.",
        "",
        "- `U_f`: 생성된 외력 함수 `f(x)`를 넣어서 푼 해입니다. 즉 `f ≠ 0`인 원래 데이터입니다.",
        "- `U_0`: 외력만 제거해서 `f(x)=0`으로 다시 푼 비교용 해입니다.",
        "- 두 그림이 확실히 다르면, 이 데이터에서는 `f(x)`가 PDE 해에 실제로 의미 있는 변화를 만든다는 뜻입니다.",
        "",
        f"- 데이터 위치: `{data_root}`",
        "- 그림 범위: 전체 시간 구간 `t ∈ [0, 10]`입니다.",
        "- 각 케이스에서 `U_f`와 `U_0`는 같은 색 범위를 써서 바로 비교할 수 있게 했습니다.",
        "- `U_0`는 파일에 저장돼 있던 것이 아니라, 저장된 metadata의 같은 초기조건/경계조건/PDE/grid로 다시 계산했습니다.",
        "",
        "## 이름과 약어 뜻",
        "",
        "- `PDE`: partial differential equation, 즉 편미분방정식입니다. 여기서는 heat equation 데이터를 뜻합니다.",
        "- `u(t, x)`: 시간 `t`, 공간 위치 `x`에서의 해 값입니다.",
        "- `케이스`: 한 개의 생성 샘플입니다. 예를 들어 `HSTRICTV3D_GSTEPSMIX_0071` 같은 이름은 샘플을 구분하기 위한 ID입니다.",
        "- `함수 종류`: `smooth_step_combo`, `gaussian_mixture`처럼 외력 함수 `f(x)`를 만든 내부 family 이름입니다.",
        "- `버킷`: `GSTEP/SMIX`처럼 benchmark가 다양하게 섞였는지 확인하기 위한 내부 분류입니다. 앞쪽은 symbolic grammar, 뒤쪽은 함수 모양/위치 분류입니다.",
        "- `외력 스케일 배수`: 생성 후 외력 효과가 충분히 커지도록 `f(x)` 전체에 곱한 배수입니다.",
        "- 각 케이스의 수식은 읽기 쉽게 표시용으로 소수 둘째 자리까지 반올림했습니다. 정확한 원식은 JSON 파일의 `scaled_f_expr`에 남겨두었습니다.",
        "",
        "## 그림 읽는 법",
        "",
        "각 케이스의 그림은 네 칸입니다.",
        "",
        "1. 왼쪽 위 `U_f`: 외력 `f(x)`를 넣었을 때의 해입니다.",
        "2. 오른쪽 위 `U_0`: 외력을 0으로 없앴을 때의 해입니다.",
        "3. 왼쪽 아래 `|U_f - U_0|`: 두 해가 얼마나 다른지 절댓값으로 표시한 그림입니다. 밝을수록 차이가 큽니다.",
        "4. 오른쪽 아래 `f(x)`: 그 케이스에서 실제로 사용한 외력 함수의 x 방향 모양입니다.",
        "",
        "여기서 `x`는 공간 위치, `t`는 시간입니다. Heat equation은 시간에 따라 공간 분포 `u(t, x)`가 변하므로, 위 그림들은 `u(t, x)`를 시간-공간 heatmap으로 보여줍니다.",
        "",
        "## 지표 뜻",
        "",
        "| 지표 | 뜻 | 어떻게 해석하면 되는가 |",
        "| --- | --- | --- |",
        "| `f_rms` | 외력 함수 `f(x)`의 평균적인 크기입니다. RMS는 root mean square입니다. | 값이 클수록 외력 자체의 크기가 큽니다. 단, 해가 얼마나 달라지는지는 PDE/경계/위치에 따라 달라질 수 있습니다. |",
        "| `effect_id` | 학습/기본 시간 구간인 `t ∈ [0, 1]`에서 `U_f`와 `U_0`의 상대 차이입니다. | `0.0000e+00`이면 차이가 없고, 클수록 외력이 초반 해를 많이 바꿉니다. 이 데이터 생성에서는 최소 `3.0000e-01` 이상을 요구했습니다. |",
        "| `effect_ood` | 전체 시간 구간 `t ∈ [0, 10]`에서 `U_f`와 `U_0`의 상대 차이입니다. | OOD는 더 긴 시간까지 본다는 뜻입니다. 값이 `1.0000e+00` 근처거나 그 이상이면 두 해가 매우 다르다고 보면 됩니다. |",
        "| `late_ood` | OOD 구간의 후반부에서 본 상대 차이입니다. | 시간이 지난 뒤에도 외력 효과가 사라지지 않는지 보는 지표입니다. 이 데이터 생성에서는 최소 `2.5000e-01` 이상을 요구했습니다. |",
        "| `final_ood` | 마지막 시간 slice, 즉 `t=10`에서만 본 상대 차이입니다. | 마지막 순간에 두 해가 얼마나 다른지 보여줍니다. |",
        "| `diff_rms_ood` | 전체 시간 구간에서 `U_f - U_0` 차이의 RMS 크기입니다. | 해 값 단위로 본 평균적인 차이입니다. |",
        "| `max_abs_diff` | 전체 시간 구간에서 `|U_f - U_0|`의 최댓값입니다. | 가장 크게 벌어진 지점의 차이입니다. |",
        "| `initial-condition mismatch` | `t=0`에서 두 해가 같은 초기조건에서 시작했는지 확인한 값입니다. | `1.0000e-15` 수준이면 수치 오차만 있고 같은 초기조건이라고 보면 됩니다. |",
        "",
        "상대 차이 지표들은 모두 대략 `||U_f - U_0|| / max(||U_f||, ||U_0||)` 형태입니다. 그래서 `0.0000e+00`이면 동일, `3.0000e-01`이면 꽤 보이는 차이, `1.0000e+00` 근처 이상이면 두 해가 매우 다르다는 식으로 읽으면 됩니다.",
        "",
        "## 수치 요약",
        "",
        "| 순위 | 케이스 | 함수 종류 | 버킷 | 선택 점수 | f RMS | ID 차이 | 전체 차이 | 후반 차이 | 마지막 차이 | 평균 차이 | 최대 차이 | 그림 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in results:
        md.append(
            "| "
            + " | ".join(
                [
                    str(row["selection_rank"]),
                    md_table_cell(row["name"]),
                    md_table_cell(row["family"]),
                    md_table_cell(f"{row['grammar_bucket']}/{row['shape_bucket']}"),
                    fmt(row["selection_score"], 4),
                    fmt(row["f_rms"], 4),
                    fmt(row["effect_rel_id"], 4),
                    fmt(row["effect_rel_ood"], 4),
                    fmt(row["effect_rel_late_ood"], 4),
                    fmt(row["effect_final_rel_ood"], 4),
                    fmt(row["diff_rms_ood"], 4),
                    fmt(row["diff_max_abs_ood"], 4),
                    f"[png]({row['image']})",
                ]
            )
            + " |"
        )
    md.extend(
        [
            "",
            "## 케이스별 그림과 사용한 f(x) 식",
            "",
        ]
    )
    for row in results:
        md.extend(
            [
                f"### {row['name']} — {row['family']} ({row['grammar_bucket']}/{row['shape_bucket']})",
                "",
                f"- 선택 순위 / 선택 점수: `{row['selection_rank']}` / `{fmt(row['selection_score'], 4)}`",
                f"- 외력 스케일 배수: `{fmt(row['f_scale'], 4)}`",
                f"- 외력 RMS 크기: `{fmt(row['f_rms'], 4)}`",
                f"- ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: `{fmt(row['effect_rel_id'], 4)}` / `{fmt(row['effect_rel_ood'], 4)}` / `{fmt(row['effect_rel_late_ood'], 4)}`",
                f"- 전체 구간 평균 차이 / 최대 차이: `{fmt(row['diff_rms_ood'], 4)}` / `{fmt(row['diff_max_abs_ood'], 4)}`",
                f"- 초기조건 동일성 확인, max |U_f(0)-U_0(0)|: `{fmt(row['initial_max_abs_mismatch'], 4)}`",
                f"- 실제 사용한 `f(x)` 식(표시용 반올림): {md_inline_code(row['display_f_expr'])}",
                "",
                f"![{row['name']}]({row['image']})",
                "",
            ]
        )
    md.extend(
        [
            "## 생성 파일",
            "",
            "- `heat_counterfactual_visual_compare_rows.csv`: 케이스별 수치값 표입니다.",
            "- `heat_counterfactual_visual_compare_rows.json`: 같은 내용과 수식을 JSON으로 저장한 파일입니다.",
            "- `images/*.png`: 케이스별 비교 그림입니다.",
            "- `004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.pdf`: 이 보고서를 PDF로 묶은 파일입니다.",
        ]
    )
    (output_dir / "004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data/benchmarks/strict_v3_diverse_300x2/heat"))
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/03_strict_v3_diverse_3000_template_benchmark/004_heat_counterfactual_visual_compare"),
    )
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument(
        "--evolution-num",
        type=int,
        default=50,
        help="Effect-ranked candidate review budget; top count cases are drawn from the top N.",
    )
    args = ap.parse_args()

    accepted = json.loads((args.data_root / "accepted.json").read_text(encoding="utf-8"))
    selected = select_cases(accepted, count=int(args.count), evolution_num=int(args.evolution_num))
    if len(selected) != int(args.count):
        raise ValueError(f"requested {args.count} cases but selected {len(selected)}")
    images_dir = args.output_dir / "images"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    for stale_image in images_dir.glob("*_uf_vs_u0.png"):
        stale_image.unlink()
    results = [analyze_case(row, args.data_root, images_dir) for row in selected]
    write_outputs(results, args.output_dir, args.data_root)
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
