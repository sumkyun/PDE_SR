#!/usr/bin/env python3
"""Plot all heat f-recovery rows whose dictionary NMSE is below a threshold."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.strict_v3_diverse_3000_template_benchmark.heat_recovery_audit import (
    corr,
    eval_expr,
    make_dictionary,
    nmse,
)


def find_korean_font() -> Path | None:
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnGraphic.ttf"),
    ]
    return next((path for path in candidates if path.exists()), None)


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


def fmt(value: float | int | None, digits: int = 6) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


def md_table_cell(value: object) -> str:
    return str(value).replace("|", "\\|")


def readable_formula(expr: object) -> str:
    """Display-only formula: combine leading scale and round numeric constants."""

    text = str(expr).replace("np.", "")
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


def wrap_formula(expr: str, width: int = 140) -> str:
    return "\n".join(
        textwrap.wrap(expr, width=width, break_long_words=False, break_on_hyphens=False)
    )


def load_sr_training_target(data_root: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the exact x grid/target used by the dictionary recovery audit."""

    path = data_root / "sr" / name / f"{name}_train.csv"
    xs: list[float] = []
    ys: list[float] = []
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            xs.append(float(row["x0"]))
            ys.append(float(row["x0_t"]))
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    order = np.argsort(x)
    return x[order], y[order]


def dictionary_predict_with_intercept(
    x: np.ndarray,
    y: np.ndarray,
    *,
    top_k: int,
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    """Replicate ``dictionary_predict`` but keep the intercept for display."""

    terms = make_dictionary()
    basis = []
    kept = []
    for term_id, expr in terms:
        try:
            v = eval_expr(expr, x)
        except Exception:
            continue
        if np.all(np.isfinite(v)) and float(np.std(v)) > 1e-12:
            basis.append(v)
            kept.append((term_id, expr))
    b_matrix = np.vstack(basis).T
    y_centered = y - float(np.mean(y))
    scores = []
    for j in range(b_matrix.shape[1]):
        b_col = b_matrix[:, j] - float(np.mean(b_matrix[:, j]))
        denom = float(np.linalg.norm(b_col) * np.linalg.norm(y_centered))
        scores.append(0.0 if denom <= 0 else abs(float(np.dot(b_col, y_centered) / denom)))
    order = np.argsort(-np.asarray(scores))[:top_k]
    x_matrix = np.column_stack([np.ones_like(x), b_matrix[:, order]])
    coeffs, *_ = np.linalg.lstsq(x_matrix, y, rcond=1e-10)
    pred = x_matrix @ coeffs
    selected = []
    for coeff, idx in zip(coeffs[1:], order):
        term_id, expr = kept[int(idx)]
        selected.append(
            {
                "term_id": term_id,
                "expr": expr,
                "coeff": float(coeff),
                "rank_score": float(scores[int(idx)]),
            }
        )
    return pred, float(coeffs[0]), selected


def proposal_expr_with_intercept(intercept: float, selected: list[dict[str, Any]]) -> str:
    terms = [f"({intercept:.8g})"]
    terms.extend(f"({term['coeff']:.8g})*({term['expr']})" for term in selected)
    return " + ".join(terms)


def select_rows(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    selected = [
        row
        for row in rows
        if float(row.get("dictionary_nmse_vs_true") or math.inf) <= threshold
    ]
    return sorted(selected, key=lambda row: (float(row["dictionary_nmse_vs_true"]), str(row["name"])))


def plot_case(row: dict[str, Any], xs: np.ndarray, true_f: np.ndarray, pred_f: np.ndarray, output_path: Path) -> dict[str, float]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_matplotlib_korean_font()

    err = pred_f - true_f
    row_nmse = nmse(pred_f, true_f)
    row_corr = corr(pred_f, true_f)
    y_limit = max(float(np.max(np.abs(true_f))), float(np.max(np.abs(pred_f))), 1e-12) * 1.08
    e_limit = max(float(np.max(np.abs(err))), 1e-12) * 1.08

    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True, constrained_layout=True)
    axes[0].plot(xs, true_f, lw=2.4, label="정답 f(x)", color="#1f77b4")
    axes[0].plot(xs, pred_f, lw=1.8, label="제안 f(x)", color="#ff7f0e", linestyle="--")
    axes[0].set_ylabel("f(x)")
    axes[0].set_ylim(-y_limit, y_limit)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    axes[1].plot(xs, err, lw=1.8, label="오차 = 제안 - 정답", color="#d62728")
    axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.65)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("오차")
    axes[1].set_ylim(-e_limit, e_limit)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    fig.suptitle(
        (
            f"{row['name']} | NMSE={fmt(row_nmse, 3)}, sqrt(NMSE)={fmt(math.sqrt(row_nmse or 0.0), 3)}, "
            f"corr={fmt(row_corr, 4)}"
        ),
        fontsize=13,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=145)
    plt.close(fig)
    return {
        "recomputed_nmse": float(row_nmse if row_nmse is not None else math.nan),
        "recomputed_sqrt_nmse": float(math.sqrt(row_nmse) if row_nmse is not None else math.nan),
        "recomputed_corr": float(row_corr if row_corr is not None else math.nan),
        "max_abs_error": float(np.max(np.abs(err))),
        "true_f_rms": float(np.sqrt(np.mean(true_f * true_f))),
        "error_rms": float(np.sqrt(np.mean(err * err))),
    }


def write_report(
    selected: list[dict[str, Any]],
    output_dir: Path,
    *,
    threshold: float,
    source_rows_path: Path,
    data_root: Path,
) -> None:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for stale in images_dir.glob("*_true_vs_proposal.png"):
        stale.unlink()
    report_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(selected, start=1):
        image_name = f"{idx:02d}_{row['name']}_true_vs_proposal.png"
        xs, sr_target = load_sr_training_target(data_root, str(row["name"]))
        true_f = eval_expr(str(row["true_f_expr"]), xs)
        pred_f, intercept, selected_terms = dictionary_predict_with_intercept(xs, sr_target, top_k=12)
        metrics = plot_case(row, xs, true_f, pred_f, images_dir / image_name)
        proposal_with_intercept = proposal_expr_with_intercept(intercept, selected_terms)
        selected_terms_text = " ; ".join(str(term["expr"]) for term in selected_terms)
        selected_terms_display = " ; ".join(readable_formula(str(term["expr"])) for term in selected_terms)
        report_rows.append(
            {
                "rank": idx,
                "name": row["name"],
                "candidate_id": row.get("candidate_id"),
                "family": row.get("family"),
                "case_token": row.get("case_token"),
                "status": row.get("status"),
                "dictionary_nmse_vs_true": float(row["dictionary_nmse_vs_true"]),
                "sqrt_nmse": math.sqrt(float(row["dictionary_nmse_vs_true"])),
                "dictionary_corr_vs_true": float(row["dictionary_corr_vs_true"]),
                "structure_recall": float(row["structure_recall"]),
                "symbol_recall": float(row["symbol_recall"]),
                "missing_required_structure": row.get("missing_required_structure", ""),
                "missing_symbols": row.get("missing_symbols", ""),
                "selected_terms": selected_terms_text,
                "selected_terms_display": selected_terms_display,
                "true_f_expr": row["true_f_expr"],
                "proposal_expr_without_intercept_from_source": row["proposal_expr"],
                "proposal_intercept": intercept,
                "proposal_expr": proposal_with_intercept,
                "true_f_expr_display": readable_formula(row["true_f_expr"]),
                "proposal_expr_display": readable_formula(proposal_with_intercept),
                "image": f"images/{image_name}",
                **metrics,
            }
        )

    csv_path = output_dir / "heat_f_recovery_nmse_le_1e-6_rows.csv"
    json_path = output_dir / "heat_f_recovery_nmse_le_1e-6_rows.json"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(report_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report_rows)
    json_path.write_text(json.dumps(report_rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    status_counts = Counter(str(row["status"]) for row in report_rows)
    family_counts = Counter(str(row["family"]) for row in report_rows)

    md: list[str] = [
        "# Heat f 복원: NMSE <= 1e-6 케이스 전체 그래프",
        "",
        f"이 보고서는 `{source_rows_path}`에서 `dictionary_nmse_vs_true <= {threshold:.4e}`인 케이스만 전부 모아 그린 것입니다.",
        "",
        f"- 선택된 케이스: {len(report_rows)} / 300",
        f"- 데이터 위치: `{data_root}`",
        "- 그림: 파란 실선은 정답 `f(x)`, 주황 점선은 dictionary proposal의 `f(x)`입니다.",
        "- 아래 오차 그래프는 `proposal - true`입니다.",
        "- 주의: 원본 `heat_symbol_structure_rows.json`의 `proposal_expr` 문자열에는 least-squares 절편(intercept)이 빠져 있습니다. 이 보고서는 dictionary fit을 재실행해서 절편까지 포함한 실제 예측값을 그렸습니다.",
        "- 수식 안의 숫자는 표시용으로 소수 둘째 자리까지 반올림했고, 수치 지표는 scientific notation으로 적었습니다.",
        "",
        "## 지표 뜻",
        "",
        "- `NMSE`: `sum((f_pred - f_true)^2) / sum(f_true^2)`입니다. raw MSE가 아니라 정규화된 오차입니다.",
        "- `sqrt(NMSE)`: 정규화 RMSE처럼 읽으면 됩니다. 예를 들어 NMSE가 `1.0000e-06`이면 RMS 오차가 정답 RMS의 약 `1.0000e-03` 수준입니다.",
        "- `corr`: 정답 `f(x)`와 제안 `f(x)`의 상관계수입니다. 모양이 비슷하면 높지만, 수식 심볼/파라미터가 맞았다는 뜻은 아닙니다.",
        "- `structure recall`, `symbol recall`: 수식 구조/심볼이 얼마나 포함됐는지 보는 진단값입니다. 숫자 그래프가 좋아도 이 값이 낮으면 수식 복원은 실패한 것입니다.",
        "",
        "중요: 이 30개는 숫자 NMSE 기준으로 제일 좋은 축에 속하는 케이스만 모은 것입니다. 이 목록에 들어왔다고 해서 수식 자체를 정확히 찾았다는 뜻은 아닙니다.",
        "",
        "## 요약",
        "",
        f"- status counts: `{dict(status_counts)}`",
        f"- family counts: `{dict(family_counts)}`",
        "",
        "| # | 케이스 | family | status | NMSE | sqrt(NMSE) | corr | structure recall | symbol recall | 그림 |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    for row in report_rows:
        md.append(
            "| "
            + " | ".join(
                [
                    str(row["rank"]),
                    md_table_cell(row["name"]),
                    md_table_cell(row["family"]),
                    md_table_cell(row["status"]),
                    fmt(row["dictionary_nmse_vs_true"], 4),
                    fmt(row["sqrt_nmse"], 4),
                    fmt(row["dictionary_corr_vs_true"], 7),
                    fmt(row["structure_recall"], 3),
                    fmt(row["symbol_recall"], 3),
                    f"[png]({row['image']})",
                ]
            )
            + " |"
        )

    md.extend(["", "## 케이스별 그래프", ""])
    for row in report_rows:
        md.extend(
            [
                f"### {row['rank']:02d}. {row['name']} — {row['family']}",
                "",
                f"- status: `{row['status']}`",
                f"- NMSE / sqrt(NMSE) / corr: `{fmt(row['dictionary_nmse_vs_true'], 6)}` / `{fmt(row['sqrt_nmse'], 6)}` / `{fmt(row['dictionary_corr_vs_true'], 8)}`",
                f"- structure recall / symbol recall: `{fmt(row['structure_recall'], 4)}` / `{fmt(row['symbol_recall'], 4)}`",
                f"- missing required structure: `{row['missing_required_structure'] or '없음'}`",
                f"- missing symbols: `{row['missing_symbols'] or '없음'}`",
                "",
                f"![{row['name']}]({row['image']})",
                "",
                "정답 f(x), 표시용 반올림:",
                "",
                "```text",
                wrap_formula(str(row["true_f_expr_display"])),
                "```",
                "",
                "dictionary proposal f(x), 표시용 반올림:",
                "",
                "```text",
                wrap_formula(str(row["proposal_expr_display"])),
                "```",
                "",
                "선택된 dictionary terms:",
                "",
                "```text",
                wrap_formula(str(row["selected_terms_display"]), width=160),
                "```",
                "",
            ]
        )

    md.extend(
        [
            "## 생성 파일",
            "",
            "- `heat_f_recovery_nmse_le_1e-6_rows.csv`: 선택된 30개 케이스의 수치/수식/이미지 경로.",
            "- `heat_f_recovery_nmse_le_1e-6_rows.json`: 같은 내용의 JSON.",
            "- `images/*.png`: 케이스별 정답 f(x) vs proposal f(x) 그래프.",
            "- `005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.pdf`: 이 보고서를 PDF로 묶은 파일입니다.",
        ]
    )

    (output_dir / "005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.md").write_text(
        "\n".join(md) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-rows",
        type=Path,
        default=Path(
            "experiments/strict_v3_diverse_3000_template_benchmark/"
            "002_heat_symbol_structure_diagnostic/heat_symbol_structure_rows.json"
        ),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/benchmarks/strict_v3_diverse_300x2/heat"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "experiments/strict_v3_diverse_3000_template_benchmark/"
            "005_heat_f_recovery_nmse_le_1e-6_visuals"
        ),
    )
    parser.add_argument("--threshold", type=float, default=1e-6)
    args = parser.parse_args()

    rows = json.loads(args.source_rows.read_text(encoding="utf-8"))
    selected = select_rows(rows, float(args.threshold))
    if not selected:
        raise ValueError(f"no rows found with dictionary_nmse_vs_true <= {args.threshold:g}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_report(
        selected,
        args.output_dir,
        threshold=float(args.threshold),
        source_rows_path=args.source_rows,
        data_root=args.data_root,
    )
    print(
        json.dumps(
            {
                "threshold": float(args.threshold),
                "selected": len(selected),
                "output_dir": str(args.output_dir),
                "markdown": str(args.output_dir / "005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
