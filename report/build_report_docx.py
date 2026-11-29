#!/usr/bin/env python3
"""Build report/Group10_Report.docx from the print markdown source.

The print source is report/report_print.md, a compressed (page-limit) and
placeholder-free version of report/report.md.  report.md itself is never
modified by this script; it is only the prose origin of report_print.md.

Pipeline:
    python build_report_docx.py            # DOCX + PDF via Word COM
    python build_report_docx.py --no-pdf   # DOCX only

Format: A4, 2 cm margins, single column, Calibri 10.5 pt body, bold 12-14 pt
headings, numbered table captions above the table ("Table N. ...") and figure
captions below the figure ("Figure N. ..."), page number in the footer.

Markdown subset understood by the renderer (see report_print.md):
    ## Section heading            -> Heading 1
    ### Subsection heading       -> Heading 2
    **Table N.** caption         -> caption paragraph, must sit directly
                                    above a pipe table
    | a | b |                    -> real Word table (9 pt)
    ![Figure N. caption](path)   -> centred image with caption below
    - item / 1. item             -> bullet / numbered list item
    **bold** `code` *italic* [text](url) and <url>
    blank line separates blocks

Run with the bundled Python that carries python-docx:
C:\\Users\\ammar\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

# ---------------------------------------------------------------------------
# Fixed facts and layout constants
# ---------------------------------------------------------------------------

TITLE = "Multi-Label Toxicity Classification on Jigsaw Wikipedia Talk Comments"
COURSE = "Natural Language Processing - Course Project"
TERM = "Academic Year 2026-2027, First Semester"
SECTION = "Section 9MA1"
GROUP = "Group 10"
REPO_URL = "https://github.com/ImInDeedABlank/nlp-group10-toxicity"
REPO_LABEL = "github.com/ImInDeedABlank/nlp-group10-toxicity"
DATE = "29 November 2026"
MEMBERS = [
    ("Saleh Alnabbat", "2230002430"),
    ("Mahdi Alkhamis", "2230006859"),
    ("Ammar Bunajmah", "2230006622"),
]
ROLES = ("data pipeline and splits (S. Alnabbat); Method 1 (M. Alkhamis); "
         "Method 2 and evaluation (A. Bunajmah).")

BODY_FONT = "Calibri"
CODE_FONT = "Consolas"
BODY_PT = 10.5
TABLE_PT = 9.0
CAPTION_PT = 9.0
TITLE_PT = 17.0
HEADING1_PT = 13.0
HEADING2_PT = 12.0

PAGE_W = 21.0
PAGE_H = 29.7
MARGIN = 2.0
TEXT_W = PAGE_W - 2 * MARGIN  # 17 cm usable width

# Figure widths in cm, keyed by file name, tuned to keep the report short.
FIGURE_WIDTH_CM = {
    "f1_comparison.png": 11.5,
    "roc_curves.png": 11.5,
    "confusion_tfidf.png": 10.0,
    "confusion_bert.png": 11.5,
}
DEFAULT_FIGURE_WIDTH_CM = 12.0

EN_DASH = "\u2013"
BULLET = "\u2022"


def escape(text: str) -> str:
    """Escape a string for a PowerShell double-quoted literal."""
    return text.replace("`", "``").replace('"', '`"').replace("$", "`$")


# ---------------------------------------------------------------------------
# Low-level OOXML helpers
# ---------------------------------------------------------------------------

def set_run_font(run, name=BODY_FONT, size=BODY_PT, bold=None, italic=None,
                 color=None):
    run.font.name = name
    run.font.size = Pt(size)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def set_style_font(style, name, size, bold=None):
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), name)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]


def add_bottom_border(paragraph, size=6, color="808080"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(size))
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    pbdr.append(bottom)
    ppr.append(pbdr)


def add_hyperlink(paragraph, url, label, size=9.5):
    part = paragraph.part
    r_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    new_run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        rfonts.set(qn(attr), BODY_FONT)
    rpr.append(rfonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F4E79")
    rpr.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.append(underline)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rpr.append(sz)
    new_run.append(rpr)
    text = OxmlElement("w:t")
    text.set(qn("xml:space"), "preserve")
    text.text = label
    new_run.append(text)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_page_field(paragraph):
    """Insert a PAGE field so Word writes the current page number."""
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "1"
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(placeholder)
    run._r.append(fld_end)
    set_run_font(run, size=9)


def set_table_borders(table, color="A6A6A6"):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tbl_pr.append(borders)


def set_table_cell_margins(table, top=6, bottom=6, left=55, right=55):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("left", left), ("bottom", bottom),
                      ("right", right)):
        el = OxmlElement("w:" + side)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tbl_pr.append(mar)


def set_table_fixed_layout(table):
    tbl_pr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tbl_pr.append(layout)


def mark_row_cant_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant = OxmlElement("w:cantSplit")
    tr_pr.append(cant)


def mark_row_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    tr_pr.append(header)


def shade_cell(cell, fill="F2F2F2"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


# ---------------------------------------------------------------------------
# Inline markdown rendering
# ---------------------------------------------------------------------------

INLINE_RE = re.compile(
    r"(?P<bold>\*\*.+?\*\*)"
    r"|(?P<code>`[^`]+`)"
    r"|(?P<italic>\*[^*\n]+\*)"
    r"|(?P<link>\[[^\]]+\]\([^)]+\))"
    r"|(?P<auto><https?://[^>\s]+>)"
)


def add_inline(paragraph, text, size=BODY_PT, bold_all=False, color=None):
    """Render inline markdown into runs of an existing paragraph."""
    pos = 0
    for match in INLINE_RE.finditer(text):
        if match.start() > pos:
            run = paragraph.add_run(text[pos:match.start()])
            set_run_font(run, size=size, bold=True if bold_all else None,
                         color=color)
        token = match.group(0)
        if match.group("bold"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size=size, bold=True, color=color)
        elif match.group("code"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, name=CODE_FONT, size=size - 0.7, color=color)
        elif match.group("italic"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size=size, italic=True, color=color)
        elif match.group("link"):
            label, url = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token).groups()
            add_hyperlink(paragraph, url, label, size=size)
        elif match.group("auto"):
            url = token[1:-1]
            add_hyperlink(paragraph, url, url, size=size)
        pos = match.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size=size, bold=True if bold_all else None,
                     color=color)
    return paragraph


# ---------------------------------------------------------------------------
# Block parsing
# ---------------------------------------------------------------------------

SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")


def split_table_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def is_numeric(text):
    text = text.strip().replace("**", "").replace("`", "")
    if text in ("-", "n/a", "N/A", "yes", "no", "none", ""):
        return False
    return bool(re.fullmatch(r"[-+]?[0-9][0-9.,%eE+\-\s/]*", text))


def render_caption(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_inline(p, text, size=CAPTION_PT)
    return p


def render_table(doc, lines):
    rows = [split_table_row(line) for line in lines]
    if len(rows) >= 2 and SEP_RE.match(lines[1]):
        header, body = rows[0], rows[2:]
    else:
        header, body = rows[0], rows[1:]
    ncols = max(len(r) for r in rows)
    header += [""] * (ncols - len(header))
    body = [r + [""] * (ncols - len(r)) for r in body]

    table = doc.add_table(rows=len(body) + 1, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_fixed_layout(table)
    set_table_borders(table)
    set_table_cell_margins(table)

    # Column widths from the longest cell, clamped, normalised to page width.
    weights = []
    for i in range(ncols):
        body_longest = max((len(r[i].replace("**", "").replace("`", ""))
                            for r in body), default=0)
        header_len = min(len(header[i]), 12)
        weights.append(min(max(body_longest, 6, header_len), 44))
    total = float(sum(weights))
    widths = [max(1.5, TEXT_W * w / total) for w in weights]
    # Renormalise after the minimum-width clamp.
    scale = TEXT_W / sum(widths)
    widths = [w * scale for w in widths]

    numeric_col = [
        all(is_numeric(r[i]) for r in body if r[i].strip())
        and any(r[i].strip() for r in body)
        for i in range(ncols)
    ]

    all_rows = [header] + body
    for ri, cells in enumerate(all_rows):
        row = table.rows[ri]
        mark_row_cant_split(row)
        if ri == 0:
            mark_row_header(row)
        for ci, text in enumerate(cells):
            cell = row.cells[ci]
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 0.95
            if ri == 0:
                p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if numeric_col[ci]
                               else WD_ALIGN_PARAGRAPH.LEFT)
                shade_cell(cell)
            elif numeric_col[ci]:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            add_inline(p, text, size=TABLE_PT, bold_all=(ri == 0))
            for run in p.runs:
                set_run_font(run, name=run.font.name or BODY_FONT,
                             size=TABLE_PT,
                             bold=(True if ri == 0 else run.font.bold))
    # A little air below each table (5 pt exact, small paragraph mark).
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(4)
    ppr = spacer._p.get_or_add_pPr()
    mark_rpr = ppr.find(qn("w:rPr"))
    if mark_rpr is None:
        mark_rpr = OxmlElement("w:rPr")
        ppr.insert(0, mark_rpr)
    mark_sz = OxmlElement("w:sz")
    mark_sz.set(qn("w:val"), "8")
    mark_rpr.append(mark_sz)
    return table


def render_figure(doc, base_dir, caption_text, target):
    target_path = (base_dir / target).resolve()
    if not target_path.exists():
        raise SystemExit("figure not found: %s" % target_path)
    width_cm = FIGURE_WIDTH_CM.get(target_path.name, DEFAULT_FIGURE_WIDTH_CM)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(target_path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.line_spacing = 1.0
    label_match = re.match(r"^(Figure \d+\.)\s*(.*)$", caption_text)
    if label_match:
        set_run_font(cap.add_run(label_match.group(1) + " "), size=CAPTION_PT,
                     bold=True)
        add_inline(cap, label_match.group(2), size=CAPTION_PT)
    else:
        add_inline(cap, caption_text, size=CAPTION_PT)
    return p


def render_list_item(doc, text, numbered, number):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.space_after = Pt(1.5)
    p.paragraph_format.line_spacing = 1.0
    marker = ("%d. " % number) if numbered else (BULLET + "  ")
    set_run_font(p.add_run(marker), size=BODY_PT)
    add_inline(p, text)
    return p


def render_paragraph(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(1.8)
    p.paragraph_format.line_spacing = 0.95
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if re.match(r"^\[\d+\]", text):
        p.paragraph_format.space_after = Pt(1)
    add_inline(p, text)
    return p


def build_body(doc, md_text, base_dir):
    lines = md_text.splitlines()
    i = 0
    list_counter = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            list_counter = 0
            continue

        # Section / subsection headings.
        if stripped.startswith("### "):
            p = doc.add_paragraph(style="Heading 2")
            add_inline(p, stripped[4:], size=HEADING2_PT)
            for run in p.runs:
                set_run_font(run, size=HEADING2_PT, bold=True)
            i += 1
            continue
        if stripped.startswith("## "):
            p = doc.add_paragraph(style="Heading 1")
            add_inline(p, stripped[3:], size=HEADING1_PT)
            for run in p.runs:
                set_run_font(run, size=HEADING1_PT, bold=True)
            i += 1
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            add_inline(p, stripped[2:], size=HEADING1_PT)
            i += 1
            continue

        # Figure: ![Figure N. caption](relative/path.png)
        m = re.fullmatch(r"!\[(.+?)\]\((.+?)\)\s*", stripped)
        if m:
            render_figure(doc, base_dir, m.group(1), m.group(2))
            i += 1
            continue

        # Table caption followed directly by a pipe table.
        m = re.fullmatch(r"\*\*Table (\d+)\.\*\*\s*(.+)", stripped)
        if m and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            render_caption(doc, stripped)
            i += 1
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            render_table(doc, table_lines)
            continue

        # Pipe table without a caption: still render it (should not happen).
        if stripped.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            render_table(doc, table_lines)
            continue

        # Lists.
        m = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if m:
            list_counter = int(m.group(1))
            render_list_item(doc, m.group(2), True, list_counter)
            i += 1
            continue
        if stripped.startswith("- "):
            render_list_item(doc, stripped[2:], False, 0)
            i += 1
            continue

        # Ordinary paragraph (join wrapped lines until a blank line/block).
        para = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (not nxt or nxt.startswith("## ") or nxt.startswith("### ")
                    or nxt.startswith("|") or nxt.startswith("![")
                    or nxt.startswith("- ")
                    or re.match(r"^\d+\.\s", nxt)
                    or re.fullmatch(r"\*\*Table \d+\.\*\*\s*.+", nxt)):
                break
            para.append(nxt)
            i += 1
        render_paragraph(doc, " ".join(para))


# ---------------------------------------------------------------------------
# Document scaffolding
# ---------------------------------------------------------------------------

def setup_styles(doc):
    normal = doc.styles["Normal"]
    set_style_font(normal, BODY_FONT, BODY_PT)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(1.8)
    pf.line_spacing = 0.95

    h1 = doc.styles["Heading 1"]
    set_style_font(h1, BODY_FONT, HEADING1_PT, bold=True)
    h1.font.color.rgb = RGBColor(0, 0, 0)
    h1.paragraph_format.space_before = Pt(4)
    h1.paragraph_format.space_after = Pt(2)
    h1.paragraph_format.keep_with_next = True

    h2 = doc.styles["Heading 2"]
    set_style_font(h2, BODY_FONT, HEADING2_PT, bold=True)
    h2.font.color.rgb = RGBColor(0, 0, 0)
    h2.paragraph_format.space_before = Pt(3.5)
    h2.paragraph_format.space_after = Pt(1.5)
    h2.paragraph_format.keep_with_next = True

    title = doc.styles["Title"]
    set_style_font(title, BODY_FONT, TITLE_PT, bold=True)
    title.font.color.rgb = RGBColor(0, 0, 0)


def setup_page(doc):
    sec = doc.sections[0]
    sec.page_width = Cm(PAGE_W)
    sec.page_height = Cm(PAGE_H)
    sec.left_margin = Cm(MARGIN)
    sec.right_margin = Cm(MARGIN)
    sec.top_margin = Cm(MARGIN)
    sec.bottom_margin = Cm(MARGIN)
    sec.header_distance = Cm(1.0)
    sec.footer_distance = Cm(1.0)

    footer = sec.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    add_page_field(p)


def add_title_block(doc):
    p = doc.add_paragraph(style="Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(5)
    run = p.add_run(TITLE)
    set_run_font(run, size=TITLE_PT, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(COURSE)
    set_run_font(run, size=11.5, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("%s  |  %s  |  %s" % (TERM, SECTION, GROUP))
    set_run_font(run, size=10.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    add_bottom_border(p, size=8, color="7F7F7F")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(1)
    p.add_run()
    p.runs[0].text = ""
    for idx, (name, sid) in enumerate(MEMBERS):
        if idx:
            sep = p.add_run("   |   ")
            set_run_font(sep, size=10.5, color=RGBColor(0x7F, 0x7F, 0x7F))
        run = p.add_run("%s (%s)" % (name, sid))
        set_run_font(run, size=10.5, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("Contribution: " + ROLES)
    set_run_font(run, size=9.5, italic=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("Repository: ")
    set_run_font(run, size=9.5)
    add_hyperlink(p, REPO_URL, REPO_LABEL, size=9.5)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(DATE)
    set_run_font(run, size=10.5)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    add_bottom_border(p, size=8, color="7F7F7F")
    set_run_font(p.add_run(""), size=2)


# ---------------------------------------------------------------------------
# PDF export through Microsoft Word COM (no pandoc / LibreOffice here)
# ---------------------------------------------------------------------------

def export_pdf(docx_path: Path, pdf_path: Path) -> int:
    script = """
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$pages = 0
try {
  $doc = $word.Documents.Open("%(docx)s", $false, $true)
  $doc.ExportAsFixedFormat("%(pdf)s", 17)
  $pages = $doc.ComputeStatistics(2)
  $doc.Close($false)
  Write-Output ("PAGES=" + $pages)
} finally {
  $word.Quit()
  [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
""" % {"docx": escape(str(docx_path)), "pdf": escape(str(pdf_path))}
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False,
                                     encoding="utf-8") as handle:
        handle.write(script)
        script_path = handle.name
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", script_path],
            capture_output=True, text=True, timeout=180,
        )
    finally:
        Path(script_path).unlink(missing_ok=True)
    if result.returncode != 0:
        raise SystemExit("Word COM export failed:\n%s\n%s"
                         % (result.stdout, result.stderr))
    match = re.search(r"PAGES=(\d+)", result.stdout)
    if not match:
        raise SystemExit("could not read page count from Word:\n" + result.stdout)
    return int(match.group(1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="report_print.md",
                        help="markdown print source inside report/")
    parser.add_argument("--no-pdf", action="store_true",
                        help="build the DOCX only, skip Word/PDF export")
    args = parser.parse_args(argv)

    report_dir = Path(__file__).resolve().parent
    repo_root = report_dir.parent
    source = report_dir / args.source
    if not source.exists():
        raise SystemExit("print source missing: %s" % source)
    docx_path = report_dir / "Group10_Report.docx"
    pdf_path = report_dir / "Group10_Report.pdf"

    doc = Document()
    setup_styles(doc)
    setup_page(doc)
    add_title_block(doc)
    build_body(doc, source.read_text(encoding="utf-8"), repo_root)

    props = doc.core_properties
    props.title = TITLE
    props.author = "Group 10 - Saleh Alnabbat, Mahdi Alkhamis, Ammar Bunajmah"
    props.subject = "NLP course project report, Section 9MA1, Group 10"
    props.comments = "Built by report/build_report_docx.py from " + args.source

    doc.save(str(docx_path))
    print("wrote %s (%d bytes)" % (docx_path, docx_path.stat().st_size))

    if args.no_pdf:
        return 0
    pages = export_pdf(docx_path, pdf_path)
    print("wrote %s (%d bytes)" % (pdf_path, pdf_path.stat().st_size))
    print("Word page count: %d" % pages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
