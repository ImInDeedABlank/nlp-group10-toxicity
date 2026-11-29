"""Build Group10_Appendix.docx from Group10_Appendix.md.

The Markdown file is the single source of the appendix text; this script only
converts the small Markdown subset used there (title, headings, paragraphs,
bullets and pipe tables) to Word. Run it with the bundled Python that has
python-docx installed:

    C:\\Users\\ammar\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\
        python\\python.exe submission/appendix/build_appendix_docx.py

The output uses one font family (Calibri) for the whole document and A4 pages
with 2 cm margins. Re-running the script overwrites the DOCX from the MD, so the
two deliverables cannot drift apart.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
MD_PATH = HERE / "Group10_Appendix.md"
DOCX_PATH = HERE / "Group10_Appendix.docx"

FONT = "Calibri"
BODY_PT = 9.5
TABLE_PT = 8.0


def _set_run_font(run, size: float | None = None, bold: bool | None = None) -> None:
    run.font.name = FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _style_font(style, size: float, bold: bool = False) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), FONT)


def _add_runs(paragraph, text: str, size: float = BODY_PT) -> None:
    """Render **bold** and `code` spans; code keeps the same font family."""
    for token in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            _set_run_font(run, size, bold=True)
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            _set_run_font(run, size, bold=False)
        else:
            run = paragraph.add_run(token)
            _set_run_font(run, size, bold=False)


def _shade_cell(cell, fill: str = "E8E8E8") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _cell_text(cell, text: str, size: float, bold: bool) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1.0
    for token in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            run = paragraph.add_run(token[2:-2])
            _set_run_font(run, size, bold=True)
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            _set_run_font(run, size, bold=bold)
        else:
            run = paragraph.add_run(token)
            _set_run_font(run, size, bold=bold)


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for index, text in enumerate(header):
        cell = table.rows[0].cells[index]
        _cell_text(cell, text, TABLE_PT, bold=True)
        _shade_cell(cell)
    for row in body:
        cells = table.add_row().cells
        for index, text in enumerate(row):
            _cell_text(cells[index], text, TABLE_PT, bold=False)
    # Keep the header row on page breaks and stop rows splitting mid-cell.
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    header_tr_pr = table.rows[0]._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    header_tr_pr.append(tbl_header)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(1)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.line_spacing = 0.7


def _is_separator_row(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _add_page_number_footer(section) -> None:
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run("NLP Group 10 - Section 9MA1 - Team Appendix - page ")
    _set_run_font(run, 8)
    run2 = paragraph.add_run()
    _set_run_font(run2, 8)
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    run2._element.append(field_begin)
    run2._element.append(instr)
    run2._element.append(field_end)


def build() -> None:
    lines = MD_PATH.read_text(encoding="utf-8").splitlines()

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attr, Cm(2.0))

    _style_font(doc.styles["Normal"], BODY_PT)
    _style_font(doc.styles["Heading 1"], 12.0, bold=True)
    _style_font(doc.styles["Heading 2"], 10.0, bold=True)
    _style_font(doc.styles["List Bullet"], BODY_PT)
    doc.styles["Normal"].paragraph_format.space_after = Pt(2.5)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.0
    doc.styles["Heading 1"].paragraph_format.space_before = Pt(7)
    doc.styles["Heading 1"].paragraph_format.space_after = Pt(2)
    doc.styles["Heading 2"].paragraph_format.space_before = Pt(3)
    doc.styles["Heading 2"].paragraph_format.space_after = Pt(1)

    doc.core_properties.title = "Team Appendix - NLP Group 10"
    doc.core_properties.subject = "Natural Language Processing, Section 9MA1, Group 10"

    _add_page_number_footer(section)

    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()
        if not stripped:
            index += 1
            continue

        if stripped.startswith("|"):
            rows: list[list[str]] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                candidate = lines[index].strip()
                if not _is_separator_row(candidate):
                    rows.append(_split_row(candidate))
                index += 1
            _add_table(doc, rows)
            continue

        if stripped.startswith("# "):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(2)
            run = paragraph.add_run(stripped[2:])
            _set_run_font(run, 15, bold=True)
            index += 1
            continue

        if stripped.startswith("## "):
            paragraph = doc.add_paragraph(style="Heading 1")
            _add_runs(paragraph, stripped[3:], size=12.0)
            index += 1
            continue

        if stripped.startswith("### "):
            paragraph = doc.add_paragraph(style="Heading 2")
            _add_runs(paragraph, stripped[4:], size=10.0)
            index += 1
            continue

        if stripped.startswith("- "):
            paragraph = doc.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.space_after = Pt(1)
            _add_runs(paragraph, stripped[2:])
            index += 1
            continue

        paragraph = doc.add_paragraph(style="Normal")
        _add_runs(paragraph, stripped)
        index += 1

    doc.save(DOCX_PATH)
    print(f"wrote {DOCX_PATH}")


if __name__ == "__main__":
    build()
