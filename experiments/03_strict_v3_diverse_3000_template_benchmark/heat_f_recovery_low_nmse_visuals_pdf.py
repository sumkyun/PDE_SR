#!/usr/bin/env python3
"""Export the low-NMSE heat f-recovery visual report to a Korean PDF."""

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


def fmt(value: float | int | None, digits: int = 4) -> str:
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
            fontSize=13,
            leading=17,
            spaceBefore=6,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "KoreanBody",
            parent=base["BodyText"],
            fontName=font_name,
            fontSize=9,
            leading=12,
            spaceAfter=3,
        ),
        "Small": ParagraphStyle(
            "KoreanSmall",
            parent=base["BodyText"],
            fontName=font_name,
            fontSize=7.8,
            leading=10.2,
            spaceAfter=2,
        ),
        "Formula": ParagraphStyle(
            "Formula",
            parent=base["BodyText"],
            fontName="Courier",
            fontSize=5.9,
            leading=7.2,
            leftIndent=6,
            rightIndent=6,
            backColor=colors.HexColor("#f4f4f4"),
            borderPadding=3,
            spaceAfter=4,
        ),
    }


def para(styles: dict[str, ParagraphStyle], text: str, style: str = "Body") -> Paragraph:
    return Paragraph(text, styles[style])


def formula_para(styles: dict[str, ParagraphStyle], formula: object, width: int = 118) -> Paragraph:
    wrapped = "<br/>".join(
        html.escape(part)
        for part in textwrap.wrap(
            str(formula),
            width=width,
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


def summary_table(rows: list[dict[str, Any]], font_name: str) -> Table:
    data = [[
        "#",
        "케이스",
        "family",
        "status",
        "NMSE",
        "sqrt",
        "corr",
        "struct",
        "symbol",
    ]]
    for row in rows:
        data.append(
            [
                str(row["rank"]),
                str(row["name"]).replace("HSTRICTV3D_", ""),
                str(row["family"]),
                str(row["status"]),
                fmt(row["dictionary_nmse_vs_true"], 4),
                fmt(row["sqrt_nmse"], 4),
                fmt(row["dictionary_corr_vs_true"], 6),
                fmt(row["structure_recall"], 3),
                fmt(row["symbol_recall"], 3),
            ]
        )
    table = Table(
        data,
        repeatRows=1,
        colWidths=[8 * mm, 36 * mm, 33 * mm, 36 * mm, 20 * mm, 18 * mm, 18 * mm, 15 * mm, 15 * mm],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9eaf7")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 5.9),
                ("LEADING", (0, 0), (-1, -1), 7.2),
                ("ALIGN", (4, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def build_pdf(report_dir: Path, output: Path) -> None:
    rows_path = report_dir / "heat_f_recovery_nmse_le_1e-6_rows.json"
    markdown_path = report_dir / "005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.md"
    rows: list[dict[str, Any]] = json.loads(rows_path.read_text(encoding="utf-8"))

    font_name = register_korean_fonts()
    styles = build_styles(font_name)
    page_w, page_h = landscape(A4)
    doc = SimpleDocTemplate(
        str(output),
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=10 * mm,
        bottomMargin=10 * mm,
        title="Heat f 복원 NMSE <= 1e-6 그래프",
        author="PDESR strict_v3_diverse experiment",
    )
    usable_w = page_w - doc.leftMargin - doc.rightMargin
    usable_h = page_h - doc.topMargin - doc.bottomMargin

    story = [
        para(styles, "Heat f 복원: NMSE <= 1e-6 케이스 전체 그래프", "Title"),
        para(styles, f"원본 MD: <font name='Courier'>{html.escape(str(markdown_path))}</font>", "Small"),
        para(styles, f"선택된 케이스: <b>{len(rows)} / 300</b>. 파란 실선은 정답 f(x), 주황 점선은 dictionary proposal f(x)입니다."),
        para(styles, "아래 오차 그래프는 proposal - true입니다. NMSE는 raw MSE가 아니라 sum((f_pred-f_true)^2)/sum(f_true^2)입니다."),
        para(styles, "주의: 원본 structure diagnostic의 proposal_expr 문자열에는 least-squares 절편(intercept)이 빠져 있습니다. 이 PDF는 dictionary fit을 재실행해 절편까지 포함한 실제 예측값으로 만든 JSON/그림을 사용합니다."),
        Spacer(1, 4),
        para(styles, "수치 요약", "Heading1"),
        summary_table(rows, font_name),
        PageBreak(),
    ]

    for idx, row in enumerate(rows, start=1):
        story.extend(
            [
                para(styles, f"{idx:02d}. {row['name']} — {row['family']}", "Heading1"),
                para(
                    styles,
                    " / ".join(
                        [
                            f"NMSE={fmt(row['dictionary_nmse_vs_true'], 6)}",
                            f"sqrt(NMSE)={fmt(row['sqrt_nmse'], 6)}",
                            f"corr={fmt(row['dictionary_corr_vs_true'], 8)}",
                            f"structure={fmt(row['structure_recall'], 4)}",
                            f"symbol={fmt(row['symbol_recall'], 4)}",
                        ]
                    ),
                    "Small",
                ),
                para(
                    styles,
                    f"status={html.escape(str(row['status']))}, missing structure={html.escape(str(row.get('missing_required_structure') or '없음'))}, missing symbols={html.escape(str(row.get('missing_symbols') or '없음'))}",
                    "Small",
                ),
                scaled_image(report_dir / row["image"], max_w=usable_w, max_h=usable_h - 70 * mm),
                para(styles, "정답 f(x), 표시용 반올림:", "Small"),
                formula_para(styles, row["true_f_expr_display"], width=132),
                para(styles, "dictionary proposal f(x), 표시용 반올림:", "Small"),
                formula_para(styles, row["proposal_expr_display"], width=132),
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
        default=Path(
            "experiments/03_strict_v3_diverse_3000_template_benchmark/"
            "005_heat_f_recovery_nmse_le_1e-6_visuals"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.report_dir / "005_HEAT_F_RECOVERY_NMSE_LE_1E-6_VISUALS.pdf"
    build_pdf(args.report_dir, output)
    print(output)


if __name__ == "__main__":
    main()
