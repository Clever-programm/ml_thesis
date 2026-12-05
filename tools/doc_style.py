"""Сборка пояснительной записки в стилях бланка work_blank_fulltime.docx."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "work_blank_fulltime.docx"
MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def new_document() -> Document:
    document = Document(str(TEMPLATE))
    body = document.element.body
    children = list(body)
    for child in children:
        if child.tag.endswith("sectPr"):
            continue
        if child is children[0] and child.tag.endswith("tbl"):
            continue
        body.remove(child)
    return document


def add_paragraph(document: Document, text: str = "", style: str = "_Абзац") -> Paragraph:
    paragraph = document.add_paragraph(text, style=style)
    return paragraph


def add_heading1(document: Document, text: str) -> Paragraph:
    document.add_page_break()
    return add_paragraph(document, text, "_Заг1")


def add_heading2(document: Document, text: str) -> Paragraph:
    return add_paragraph(document, text, "_Заг2")


def blank(document: Document) -> None:
    add_paragraph(document, "", "_Абзац")


def add_figure(document: Document, image: Path, caption: str, width_cm: float = 15.5) -> None:
    blank(document)
    picture = add_paragraph(document, "", "_Рис")
    picture.add_run().add_picture(str(image), width=Cm(width_cm))
    caption_paragraph = add_paragraph(document, caption, "_Рис")
    for run in caption_paragraph.runs:
        run.font.size = Pt(14)
    blank(document)


def _clear_borders(cell) -> None:
    borders = parse_xml(
        f'<w:tcBorders xmlns:w="{W_NS}">'
        '<w:top w:val="nil"/><w:left w:val="nil"/>'
        '<w:bottom w:val="nil"/><w:right w:val="nil"/>'
        "</w:tcBorders>"
    )
    cell._tc.get_or_add_tcPr().append(borders)


def add_formula(document: Document, omml_body: str, number: str) -> None:
    blank(document)
    table = document.add_table(rows=1, cols=2)
    table.autofit = False
    table.columns[0].width = Cm(14.2)
    table.columns[1].width = Cm(2.2)
    left, right = table.rows[0].cells
    _clear_borders(left)
    _clear_borders(right)
    left_p = left.paragraphs[0]
    left_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    left_p._p.append(
        parse_xml(
            f'<m:oMathPara xmlns:m="{MATH_NS}"><m:oMath>{omml_body}</m:oMath></m:oMathPara>'
        )
    )
    right_p = right.paragraphs[0]
    right_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = right_p.add_run(number)
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)
    blank(document)


def math_run(text: str) -> str:
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f'<m:r><m:t xml:space="preserve">{safe}</m:t></m:r>'


def math_sub(base: str, sub: str) -> str:
    return (
        "<m:sSub><m:e>"
        + math_run(base)
        + "</m:e><m:sub>"
        + math_run(sub)
        + "</m:sub></m:sSub>"
    )


def add_where(document: Document, lines: list[tuple[str, str]]) -> None:
    for index, (symbol, description) in enumerate(lines):
        paragraph = add_paragraph(document, "", "_Абзац")
        paragraph.paragraph_format.first_line_indent = Cm(0)
        prefix = "где\t" if index == 0 else "\t"
        run = paragraph.add_run(prefix + symbol + " – " + description)
        run.font.name = "Times New Roman"
        run.font.size = Pt(14)


def shade_header(cell) -> None:
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:shd xmlns:w="{W_NS}" w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
        )
    )


def set_run_font(run, name: str, size_pt: float, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.bold = bold
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = parse_xml(f'<w:rFonts xmlns:w="{W_NS}"/>')
        r_pr.append(r_fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        r_fonts.set(qn(attr), name)


def fill_cell(cell, text: str, size: float = 12, center: bool = False, bold: bool = False, mono: bool = False) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run(text)
    set_run_font(run, "Courier New" if mono else "Times New Roman", size, bold)


def add_table(document: Document, number: str, title: str, headers: list[str], rows: list[list[str]], mono_cols: set[int] | None = None) -> None:
    blank(document)
    number_p = add_paragraph(document, f"Таблица {number}", "_Рис")
    number_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    add_paragraph(document, title, "_Рис")
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        fill_cell(table.rows[0].cells[index], header, size=12, center=True, bold=True)
        shade_header(table.rows[0].cells[index])
    mono_cols = mono_cols or set()
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            fill_cell(cells[index], value, size=11, center=index not in mono_cols, mono=index in mono_cols)
    blank(document)


def add_code_table(document: Document, number: str, title: str, lines: list[str], cell: str = "1") -> None:
    """Таблица исходного кода со столбцами C и R, как в бланке."""
    chunk = 35
    for part, start in enumerate(range(0, len(lines), chunk)):
        piece = lines[start : start + chunk]
        blank(document)
        if part == 0:
            number_p = add_paragraph(document, f"Таблица {number}", "_Рис")
            number_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            add_paragraph(document, title, "_Рис")
        else:
            cont = add_paragraph(document, f"Продолжение таблицы {number}", "_Рис")
            for run in cont.runs:
                run.italic = True
        table = document.add_table(rows=1, cols=3)
        table.style = "Table Grid"
        table.autofit = False
        widths = (Cm(1.3), Cm(1.3), Cm(13.8))
        for index, header in enumerate(("C", "R", "Исходный код – Python")):
            fill_cell(table.rows[0].cells[index], header, size=11, center=True, bold=True)
            shade_header(table.rows[0].cells[index])
            table.rows[0].cells[index].width = widths[index]
        for offset, line in enumerate(piece, start=start + 1):
            cells = table.add_row().cells
            fill_cell(cells[0], cell, size=10, center=True, mono=True)
            fill_cell(cells[1], str(offset), size=10, center=True, mono=True)
            fill_cell(cells[2], line if line else " ", size=9, mono=True)
            for cell_obj, width in zip(cells, widths):
                cell_obj.width = width
        blank(document)


def comma(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def percent(value: float) -> str:
    return comma(value * 100.0, 1)


def plural(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 14:
        word = many
    else:
        tail = n_abs % 10
        word = one if tail == 1 else few if 2 <= tail <= 4 else many
    return f"{n} {word}"


def add_toc(document: Document) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)
    begin = paragraph.add_run()
    begin._r.append(parse_xml(f'<w:fldChar xmlns:w="{W_NS}" w:fldCharType="begin"/>'))
    instr = paragraph.add_run()
    instr._r.append(
        parse_xml(
            f'<w:instrText xmlns:w="{W_NS}" xml:space="preserve"> TOC \\o "1-2" \\h \\z \\u </w:instrText>'
        )
    )
    separate = paragraph.add_run()
    separate._r.append(parse_xml(f'<w:fldChar xmlns:w="{W_NS}" w:fldCharType="separate"/>'))
    paragraph.add_run("Оглавление обновляется при открытии документа.")
    end = paragraph.add_run()
    end._r.append(parse_xml(f'<w:fldChar xmlns:w="{W_NS}" w:fldCharType="end"/>'))


def extract_def(path: Path, name: str) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"def {name}") or line.startswith(f"class {name}"))
    end = start + 1
    while end < len(lines) and not (lines[end].startswith("def ") or lines[end].startswith("class ")):
        end += 1
    return lines[start:end]


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def slice_lines(path: Path, start: int, end: int) -> list[str]:
    return read_lines(path)[start - 1 : end]
