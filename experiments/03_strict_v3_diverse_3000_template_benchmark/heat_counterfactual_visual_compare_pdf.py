#!/usr/bin/env python3
"""Export the heat f-vs-zero visual comparison report to a Korean PDF."""

from __future__ import annotations

import argparse
import html
import json
import textwrap
from pathlib import Path
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def fmt(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}e}"


def font_paths() -> tuple[Path, Path]:
    regular_candidates = [
        Path("/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnGraphic.ttf"),
    ]
    bold_candidates = [
        Path("/usr/share/fonts/truetype/unfonts-core/UnDotumBold.ttf"),
        Path("/usr/share/fonts/truetype/unfonts-core/UnGraphicBold.ttf"),
    ]
    regular = next((path for path in regular_candidates if path.exists()), None)
    bold = next((path for path in bold_candidates if path.exists()), None)
    if regular is None or bold is None:
        raise FileNotFoundError("Korean TTF font not found under /usr/share/fonts/truetype/unfonts-core")
    return regular, bold


def register_korean_fonts() -> str:
    regular, bold = font_paths()
    pdfmetrics.registerFont(TTFont("KoreanDotum", str(regular)))
    pdfmetrics.registerFont(TTFont("KoreanDotumBold", str(bold)))
    pdfmetrics.registerFontFamily(
        "KoreanDotum",
        normal="KoreanDotum",
        bold="KoreanDotumBold",
        italic="KoreanDotum",
        boldItalic="KoreanDotumBold",
    )
    return "KoreanDotum"


def para(styles: dict[str, ParagraphStyle], text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, styles[style])


def formula_para(styles: dict[str, ParagraphStyle], formula: object) -> Paragraph:
    wrapped = "<br/>".join(
        html.escape(part)
        for part in textwrap.wrap(
            str(formula),
            width=118,
            break_long_words=False,
            break_on_hyphens=False,
        )
    )
    return Paragraph(wrapped, styles["Formula"])


def scaled_image(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        width_px, height_px = im.size
    ratio = min(max_w / width_px, max_h / height_px)
    return Image(str(path), width=width_px * ratio, height=height_px * ratio)


def build_styles(font_name: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "Title": ParagraphStyle(
            "KoreanTitle",
            parent=base["Title"],
            fontName=font_name,
            fontSize=19,
            leading=24,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "Heading1": ParagraphStyle(
            "KoreanHeading1",
            parent=base["Heading1"],
            fontName=font_name,
            fontSize=14,
            leading=18,
            spaceBefore=8,
            spaceAfter=5,
        ),
        "Heading2": ParagraphStyle(
            "KoreanHeading2",
            parent=base["Heading2"],
            fontName=font_name,
            fontSize=12,
            leading=15,
            spaceBefore=6,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "KoreanBody",
            parent=base["BodyText"],
            fontName=font_name,
            fontSize=9.5,
            leading=13,
            spaceAfter=3,
        ),
        "Small": ParagraphStyle(
            "KoreanSmall",
            parent=base["BodyText"],
            fontName=font_name,
            fontSize=8.1,
            leading=10.8,
            spaceAfter=2,
        ),
        "Tiny": ParagraphStyle(
            "KoreanTiny",
            parent=base["BodyText"],
            fontName=font_name,
            fontSize=6.9,
            leading=8.4,
        ),
        "Formula": ParagraphStyle(
            "Formula",
            parent=base["BodyText"],
            fontName="Courier",
            fontSize=6.7,
            leading=8.3,
            leftIndent=7,
            rightIndent=7,
            backColor=colors.HexColor("#f4f4f4"),
            borderPadding=4,
            spaceAfter=5,
        ),
    }


def numeric_summary_table(rows: list[dict[str, Any]], font_name: str) -> Table:
    data = [[
        "케이스",
        "함수 종류",
        "버킷",
        "순위",
        "선택 점수",
        "f RMS",
        "ID 차이",
        "전체 차이",
        "후반 차이",
        "마지막",
        "평균 차이",
        "최대 차이",
    ]]
    for row in rows:
        data.append(
            [
                str(row["name"]).replace("HSTRICTV3D_", ""),
                str(row["family"]),
                f"{row['grammar_bucket']}/{row['shape_bucket']}",
                str(row.get("selection_rank") or ""),
                fmt(row.get("selection_score"), 3),
                fmt(row["f_rms"], 3),
                fmt(row["effect_rel_id"], 3),
                fmt(row["effect_rel_ood"], 3),
                fmt(row["effect_rel_late_ood"], 3),
                fmt(row["effect_final_rel_ood"], 3),
                fmt(row["diff_rms_ood"], 3),
                fmt(row["diff_max_abs_ood"], 3),
            ]
        )
    table = Table(
        data,
        repeatRows=1,
        colWidths=[32 * mm, 27 * mm, 20 * mm, 10 * mm, 18 * mm, 17 * mm, 17 * mm, 18 * mm, 17 * mm, 17 * mm, 19 * mm, 19 * mm],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9eaf7")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), font_name),
                ("FONTNAME", (0, 1), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("LEADING", (0, 0), (-1, -1), 8.0),
                ("ALIGN", (3, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def build_pdf(report_dir: Path, output: Path) -> None:
    rows_path = report_dir / "heat_counterfactual_visual_compare_rows.json"
    markdown_path = report_dir / "004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.md"
    rows: list[dict[str, Any]] = json.loads(rows_path.read_text(encoding="utf-8"))

    font_name = register_korean_fonts()
    styles = build_styles(font_name)
    page_w, page_h = landscape(A4)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=landscape(A4),
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="Heat 데이터 f(x) 효과 비교",
        author="PDESR strict_v3_diverse experiment",
    )
    usable_w = page_w - doc.leftMargin - doc.rightMargin
    usable_h = page_h - doc.topMargin - doc.bottomMargin

    story = [
        para(styles, "Heat 데이터: f(x)를 넣었을 때와 f=0일 때의 차이 비교", "Title"),
        para(styles, f"원본 MD: <font name='Courier'>{html.escape(str(markdown_path))}</font>", "Small"),
        para(
            styles,
            "이 PDF는 생성된 heat 데이터 300개 중 10개를 골라, 외력 함수 <b>f(x)</b>가 PDE 해를 실제로 얼마나 바꾸는지 보여주는 설명형 보고서입니다.",
        ),
        para(
            styles,
            f"선택 방식: 300개를 effect_ood + late_ood + final_ood로 정렬하고, 진화/검토 예산 {int(rows[0].get('evolution_num') or len(rows))}개 후보 중 최상위 {len(rows)}개를 그렸습니다.",
        ),
        para(
            styles,
            "같은 초기조건, 같은 경계조건, 같은 PDE 설정에서 외력만 두 가지로 바꿔 비교했습니다: <b>U_f</b>는 외력 f(x)를 넣은 원래 해이고, <b>U_0</b>는 외력을 0으로 제거해 다시 계산한 비교용 해입니다.",
        ),
        Spacer(1, 4),
        para(styles, "이름과 약어 뜻", "Heading1"),
        para(styles, "• PDE: partial differential equation, 즉 편미분방정식입니다. 여기서는 heat equation 데이터를 뜻합니다.", "Body"),
        para(styles, "• u(t, x): 시간 t, 공간 위치 x에서의 해 값입니다.", "Body"),
        para(styles, "• 케이스: 한 개의 생성 샘플입니다. HSTRICTV3D_... 같은 이름은 샘플을 구분하기 위한 ID입니다.", "Body"),
        para(styles, "• 함수 종류: smooth_step_combo, gaussian_mixture처럼 외력 함수 f(x)를 만든 내부 family 이름입니다.", "Body"),
        para(styles, "• 버킷: GSTEP/SMIX처럼 benchmark가 다양하게 섞였는지 확인하기 위한 내부 분류입니다. 앞쪽은 symbolic grammar, 뒤쪽은 함수 모양/위치 분류입니다.", "Body"),
        para(styles, "• 외력 스케일 배수: 생성 후 외력 효과가 충분히 커지도록 f(x) 전체에 곱한 배수입니다.", "Body"),
        para(styles, "• 각 케이스의 수식은 읽기 쉽게 표시용으로 소수 둘째 자리까지 반올림했습니다. 정확한 원식은 JSON 파일의 scaled_f_expr에 남겨두었습니다.", "Body"),
        Spacer(1, 4),
        para(styles, "변수와 그림 읽는 법", "Heading1"),
        para(styles, "• x: 공간 위치입니다. 이 데이터에서는 0부터 1까지의 1차원 공간입니다.", "Body"),
        para(styles, "• t: 시간입니다. 그림은 전체 시간 구간 t ∈ [0, 10]을 보여줍니다.", "Body"),
        para(styles, "• U_f: f(x)를 넣고 푼 해입니다. 즉 외력이 있는 경우입니다.", "Body"),
        para(styles, "• U_0: f(x)=0으로 두고 다시 푼 해입니다. 초기조건과 경계조건은 U_f와 같습니다.", "Body"),
        para(styles, "• |U_f - U_0|: 두 해가 얼마나 다른지 절댓값으로 표시한 그림입니다. 밝을수록 차이가 큽니다.", "Body"),
        Spacer(1, 4),
        para(styles, "지표 뜻", "Heading1"),
        para(styles, "• f RMS: 외력 함수 f(x)의 평균적인 크기입니다. RMS는 root mean square입니다.", "Body"),
        para(styles, "• ID 차이(effect_id): 기본 시간 구간 t ∈ [0, 1]에서 U_f와 U_0가 얼마나 다른지 본 상대 차이입니다. 이 데이터는 최소 3.0000e-01 이상을 요구했습니다.", "Body"),
        para(styles, "• 전체 차이(effect_ood): 전체 시간 구간 t ∈ [0, 10]에서 본 상대 차이입니다. 값이 1.0000e+00 근처거나 그 이상이면 두 해가 매우 다릅니다.", "Body"),
        para(styles, "• 후반 차이(late_ood): 긴 시간 구간의 후반부에서 본 상대 차이입니다. 시간이 지난 뒤에도 외력 효과가 남아있는지 확인합니다.", "Body"),
        para(styles, "• 마지막 차이(final_ood): 마지막 시간 t=10에서만 본 상대 차이입니다.", "Body"),
        para(styles, "• 평균 차이(diff_rms_ood): 전체 시간 구간에서 U_f - U_0 차이의 RMS 크기입니다.", "Body"),
        para(styles, "• 최대 차이(max_abs_diff): 전체 시간 구간에서 가장 크게 벌어진 지점의 차이입니다.", "Body"),
        para(styles, "상대 차이 지표는 대략 ||U_f - U_0|| / max(||U_f||, ||U_0||) 형태입니다. 0.0000e+00이면 같고, 커질수록 외력 때문에 해가 많이 달라진 것입니다.", "Body"),
        Spacer(1, 6),
        para(styles, "수치 요약", "Heading1"),
        numeric_summary_table(rows, font_name),
        PageBreak(),
    ]

    for idx, row in enumerate(rows, start=1):
        story.extend(
            [
                para(styles, f"{idx}. {row['name']} — {row['family']} ({row['grammar_bucket']}/{row['shape_bucket']})", "Heading1"),
                para(styles, f"• 선택 순위 / 선택 점수: {row.get('selection_rank')} / {fmt(row.get('selection_score'), 4)}", "Small"),
                para(styles, f"• 외력 스케일 배수: {fmt(row['f_scale'], 4)}", "Small"),
                para(styles, f"• 외력 RMS 크기: {fmt(row['f_rms'], 4)}", "Small"),
                para(
                    styles,
                    "• ID 차이 / 전체 OOD 차이 / 후반 OOD 차이: "
                    f"{fmt(row['effect_rel_id'], 4)} / {fmt(row['effect_rel_ood'], 4)} / {fmt(row['effect_rel_late_ood'], 4)}",
                    "Small",
                ),
                para(
                    styles,
                    f"• 전체 구간 평균 차이 / 최대 차이: {fmt(row['diff_rms_ood'], 4)} / {fmt(row['diff_max_abs_ood'], 4)}",
                    "Small",
                ),
                para(
                    styles,
                    f"• 초기조건 동일성 확인 max |U_f(0)-U_0(0)|: {fmt(row['initial_max_abs_mismatch'], 4)}",
                    "Small",
                ),
                para(styles, "실제 사용한 f(x) 식(표시용 반올림):", "Small"),
                formula_para(styles, row.get("display_f_expr", row["scaled_f_expr"])),
                scaled_image(report_dir / row["image"], max_w=usable_w, max_h=usable_h - 82 * mm),
            ]
        )
        if idx != len(rows):
            story.append(PageBreak())

    def add_page_number(canvas, doc_obj) -> None:
        canvas.saveState()
        canvas.setFont(font_name, 8)
        canvas.setFillColor(colors.grey)
        canvas.drawRightString(page_w - 12 * mm, 7 * mm, f"{doc_obj.page}쪽")
        canvas.restoreState()

    output.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("experiments/03_strict_v3_diverse_3000_template_benchmark/004_heat_counterfactual_visual_compare"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.report_dir / "004_HEAT_COUNTERFACTUAL_VISUAL_COMPARE.pdf"
    build_pdf(args.report_dir, output)
    print(output)


if __name__ == "__main__":
    main()
