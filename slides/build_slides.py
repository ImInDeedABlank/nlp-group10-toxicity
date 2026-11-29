#!/usr/bin/env python3
"""Build ``slides/Group10_Slides.pptx`` and ``slides/speaker_notes.md``.

This script is the single source of truth for the deck: slide text, speaker
script and the numbers that may be quoted.  Running it again regenerates both
files, so the PPTX is reproducible from this file plus the committed data.

Run it with the interpreter that has python-pptx 1.0.2 installed:

    C:\\Users\\ammar\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe slides/build_slides.py

Numbers policy
--------------
Every *performance* number written into the deck is read from
``results/final_test.json`` (headline metrics, per-label F1 and n).  The
probability values quoted on the slide-7 error cards are checked against
``results/errors.md`` at build time.  The task brief also allows the dataset
facts requested on the data slide (143,364 / 15,930 / 63,928, threat ~0.3%, the
disclosed 32-row test/train overlap and the Method 2 provenance date); those are
read from ``data/stats.json``, ``results/bert_test.json`` and
``tests/test_data.py`` so they cannot drift.
The build asserts the expected values, so editing a result file without
updating this deck fails loudly instead of printing a stale slide.

Design: white background, one dark-teal accent, thin title bar, at most four
short bullets per slide, one footer line ``Prepared and presented by <name>``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
SLIDES_DIR = ROOT / "slides"
FIGURES = ROOT / "figures"
PPTX_PATH = SLIDES_DIR / "Group10_Slides.pptx"
NOTES_PATH = SLIDES_DIR / "speaker_notes.md"

# --------------------------------------------------------------------------- #
# Design tokens
# --------------------------------------------------------------------------- #
SLIDE_W_IN = 13.3333
SLIDE_H_IN = 7.5

ACCENT = RGBColor(0x0F, 0x5C, 0x5C)        # dark teal - the only accent colour
ACCENT_DARK = RGBColor(0x09, 0x3F, 0x3F)
TINT = RGBColor(0xE9, 0xF2, 0xF2)          # 8% tint of the accent
INK = RGBColor(0x1E, 0x2B, 0x2B)
MUTED = RGBColor(0x5E, 0x6E, 0x6E)
RULE = RGBColor(0xD6, 0xE1, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

MEMBERS = [
    ("Saleh Alnabbat", "2230002430"),
    ("Mahdi Alkhamis", "2230006859"),
    ("Ammar Bunajmah", "2230006622"),
]


# --------------------------------------------------------------------------- #
# Numbers: read from the committed result files, then assert them
# --------------------------------------------------------------------------- #
def load_numbers() -> dict:
    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))

    final = read(ROOT / "results" / "final_test.json")
    bert = read(ROOT / "results" / "bert_test.json")
    stats = read(ROOT / "data" / "stats.json")

    m1 = final["methods"]["tfidf_logreg"]["metrics"]
    m2 = final["methods"]["bert_frozen"]["metrics"]

    # Headline values the brief allows us to quote (4 dp).
    headline = {
        "macro_f1": (m1["macro_f1"], m2["macro_f1"]),
        "accuracy": (m1["accuracy"], m2["accuracy"]),
        "micro_f1": (m1["micro_f1"], m2["micro_f1"]),
        "mean_roc_auc": (m1["mean_roc_auc"], m2["mean_roc_auc"]),
    }
    expected = {
        "macro_f1": ("0.5521", "0.5832"),
        "accuracy": ("0.8708", "0.8686"),
        "micro_f1": ("0.6365", "0.6572"),
        "mean_roc_auc": ("0.9746", "0.9845"),
    }
    for key, (a, b) in headline.items():
        got = (f"{a:.4f}", f"{b:.4f}")
        assert got == expected[key], f"{key}: result files say {got}, deck expects {expected[key]}"

    # Per-label F1 deltas (Method 2 - Method 1) from the full-precision F1
    # values, rounded once at 3 dp for display, then pinned to the brief.  The
    # rounding order matters for identity_hate: 0.5047 -> 0.5905 is +0.086 in
    # final_test.json's per_label_delta, while subtracting the already-rounded
    # 3-dp values would display one thousandth less.
    delta_expected = {
        "identity_hate": ("0.086", "Method 2"),
        "severe_toxic": ("0.067", "Method 2"),
        "obscene": ("-0.023", "Method 1"),
        "threat": ("0.001", "tie"),
    }
    deltas = {}
    for label, (_text, leader) in delta_expected.items():
        raw = m2["per_label"][label]["f1"] - m1["per_label"][label]["f1"]
        delta = round(raw, 3)
        assert f"{delta:+.3f}" == f"{float(delta_expected[label][0]):+.3f}", (
            f"{label}: computed delta {delta:+.3f} does not match the brief"
        )
        # per_label_delta stores Method 1 - Method 2, so the sign is opposite.
        pinned = round(-final["per_label_delta"][label]["f1"], 3)
        assert pinned == delta, (
            f"{label}: per_label_delta says {pinned:+.3f}, computed {delta:+.3f}"
        )
        deltas[label] = (delta, leader)

    n = int(final["n"])
    assert n == 63_928, f"final_test.json n={n}, expected 63,928"
    assert int(m1["n"]) == int(m2["n"]) == n

    n_train = int(stats["split"]["train_rows"])
    n_dev = int(stats["split"]["dev_rows"])
    run_cfg = bert["config"]["original_run_config"]
    assert (n_train, n_dev, n) == (int(run_cfg["n_train"]), int(run_cfg["n_dev"]), int(run_cfg["n_test"]))
    assert (n_train, n_dev, n) == (143_364, 15_930, 63_928)

    threat_pct = float(stats["full_train"]["per_label"]["threat"]["pct"])
    assert f"{threat_pct:.1f}" == "0.3", f"threat prevalence {threat_pct} does not round to 0.3%"

    # The overlap is asserted by tests/test_data.py; read the constant so it
    # cannot silently drift away from the slides.
    test_data_src = (ROOT / "tests" / "test_data.py").read_text(encoding="utf-8")
    assert 'EXPECTED_TEST_OVERLAP = {"train": 30, "dev": 2}' in test_data_src
    overlap_train, overlap_dev = 30, 2
    overlap_total = overlap_train + overlap_dev
    assert overlap_total == 32

    original_date = str(bert["config"]["original_created_at"])[:10]
    assert original_date == "2026-11-26"

    # Slide 7 quotes two cases from the reproducible export.  Pin the ids, gold
    # and predicted labels and every probability shown on the cards so a card
    # cannot drift away from results/errors.md.
    errors_md = (ROOT / "results" / "errors.md").read_text(encoding="utf-8")
    for case_id, tokens in {
        "a448568aa783a5d7": (
            "- **gold labels:** `toxic`, `threat`, `insult`",
            "- **predicted labels (frozen DistilBERT):** `toxic`, `insult`",
            "- **predicted labels (TF-IDF + LR):** `toxic`, `obscene`, `insult`",
            "0.0048",
            "0.0057",
            "0.3709",
        ),
        "cfa08645911b219b": (
            "- **gold labels:** none",
            "- **predicted labels (frozen DistilBERT):** `toxic`, `threat`",
            "- **predicted labels (TF-IDF + LR):** `toxic`",
            "0.7509",
            "0.8931",
            "0.6510",
            "0.0557",
        ),
    }.items():
        start = errors_md.find(case_id)
        assert start != -1, f"results/errors.md is missing case {case_id}"
        end = errors_md.find("\n## ", start)
        block = errors_md[start:end if end != -1 else len(errors_md)]
        for token in tokens:
            assert token in block, (
                f"case {case_id}: results/errors.md no longer contains {token!r}"
            )

    return {
        "m1": m1,
        "m2": m2,
        "headline": {k: tuple(f"{v:.4f}" for v in pair) for k, pair in headline.items()},
        "deltas": deltas,
        "n": n,
        "n_train": n_train,
        "n_dev": n_dev,
        "threat_pct": threat_pct,
        "overlap_total": overlap_total,
        "overlap_train": overlap_train,
        "overlap_dev": overlap_dev,
        "original_date": original_date,
    }


# --------------------------------------------------------------------------- #
# Low-level drawing helpers
# --------------------------------------------------------------------------- #
def _set_run(run, size: float, bold: bool, color: RGBColor, italic: bool = False) -> None:
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def _bullet(paragraph, char: str = "\u25AA") -> None:
    """Give one paragraph a small accent square bullet, aligned to a hanging indent."""
    p_pr = paragraph._p.get_or_add_pPr()
    p_pr.set("marL", str(int(Inches(0.27))))
    p_pr.set("indent", str(int(-Inches(0.27))))
    bu_clr = etree.SubElement(p_pr, qn("a:buClr"))
    clr = etree.SubElement(bu_clr, qn("a:srgbClr"))
    clr.set("val", "0F5C5C")
    bu_sz = etree.SubElement(p_pr, qn("a:buSzPct"))
    bu_sz.set("val", "80000")
    bu_font = etree.SubElement(p_pr, qn("a:buFont"))
    bu_font.set("typeface", "Arial")
    bu_char = etree.SubElement(p_pr, qn("a:buChar"))
    bu_char.set("char", char)


def add_rect(slide, left, top, width, height, fill, shape=MSO_SHAPE.RECTANGLE, line=None, radius=None):
    shp = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            shp.adjustments[0] = radius
        except (IndexError, ValueError):
            pass
    return shp


def add_line(slide, x1, y1, x2, y2, color=RULE, width=0.75):
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    return conn


def add_text(
    slide,
    text,
    left,
    top,
    width,
    height,
    size=14,
    bold=False,
    color=INK,
    italic=False,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    spacing=1.0,
):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = anchor
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        run = p.add_run()
        run.text = line
        _set_run(run, size, bold, color, italic)
    return box


def add_bullets(slide, items, left, top, width, height, size=15, color=INK, space_after=13, spacing=1.02):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0)
    tf.margin_top = tf.margin_bottom = Inches(0)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        _bullet(p)
        run = p.add_run()
        run.text = item
        _set_run(run, size, False, color)
    return box


def add_para(
    tf,
    text,
    size=11,
    color=INK,
    bold=False,
    italic=False,
    space_before=0,
    space_after=0,
    first=False,
    align=PP_ALIGN.LEFT,
    spacing=1.0,
):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.line_spacing = spacing
    if space_before:
        p.space_before = Pt(space_before)
    if space_after:
        p.space_after = Pt(space_after)
    run = p.add_run()
    run.text = text
    _set_run(run, size, bold, color, italic)
    return p


def add_card(slide, left, top, width, height, fill=TINT):
    shp = add_rect(slide, left, top, width, height, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.18)
    tf.margin_top = tf.margin_bottom = Inches(0.14)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    return tf


def _paint_cell(cell, fill: RGBColor, border: RGBColor = RULE) -> None:
    """Explicit cell fill + thin borders, written in the tcPr schema order.

    python-pptx does not expose cell borders, and the default table style draws
    white separators that vanish on our white body rows.  Writing ``lnL/lnR/lnT/
    lnB`` before the ``solidFill`` keeps the XML valid (borders must precede the
    fill in ``a:tcPr``).
    """
    tc_pr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB", "a:solidFill"):
        for element in tc_pr.findall(qn(tag)):
            tc_pr.remove(element)
    for index, tag in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        line = etree.Element(qn(tag))
        line.set("w", str(int(0.75 * 12700)))
        line.set("cap", "flat")
        line.set("cmpd", "sng")
        line.set("algn", "ctr")
        solid = etree.SubElement(line, qn("a:solidFill"))
        color = etree.SubElement(solid, qn("a:srgbClr"))
        color.set("val", str(border))
        dash = etree.SubElement(line, qn("a:prstDash"))
        dash.set("val", "solid")
        tc_pr.insert(index, line)
    solid = etree.SubElement(tc_pr, qn("a:solidFill"))
    color = etree.SubElement(solid, qn("a:srgbClr"))
    color.set("val", str(fill))


def add_table(
    slide,
    rows,
    left,
    top,
    width,
    col_widths,
    row_height=0.48,
    font_size=12,
    header_size=10.5,
    center_from_col=1,
):
    n_rows, n_cols = len(rows), len(rows[0])
    frame = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_height * n_rows)
    )
    table = frame.table
    table.first_row = False
    table.horz_banding = False
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)
    for r in range(n_rows):
        table.rows[r].height = Inches(row_height)
        for c in range(n_cols):
            cell = table.cell(r, c)
            if r == 0:
                _paint_cell(cell, ACCENT)
            elif r % 2 == 1:
                _paint_cell(cell, TINT)
            else:
                _paint_cell(cell, WHITE)
            cell.margin_left = cell.margin_right = Inches(0.10)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c < center_from_col else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(rows[r][c])
            _set_run(
                run,
                header_size if r == 0 else font_size,
                r == 0,
                WHITE if r == 0 else INK,
            )
    return table


def add_picture_with_caption(slide, filename, left, top, width, caption):
    pic = slide.shapes.add_picture(str(FIGURES / filename), Inches(left), Inches(top), width=Inches(width))
    pic.shadow.inherit = False
    pic_height = pic.height / 914400.0
    add_text(slide, caption, left, top + pic_height + 0.10, width, 0.3, size=9.5, color=MUTED, italic=True)
    return pic


# --------------------------------------------------------------------------- #
# Slide chrome
# --------------------------------------------------------------------------- #
def new_slide(prs, title: str, kicker: str, speaker: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank layout
    background = slide.background
    background.fill.solid()
    background.fill.fore_color.rgb = WHITE

    # Thin title bar across the top.
    add_rect(slide, 0, 0, SLIDE_W_IN, 0.09, ACCENT)
    # Kicker (slide number + section) above the title.
    add_text(slide, kicker, 0.6, 0.30, 10.0, 0.28, size=10.5, bold=True, color=ACCENT)
    # Title.
    add_text(slide, title, 0.6, 0.53, 12.13, 0.62, size=28, bold=True, color=INK)
    # Thin rule under the title block.
    add_line(slide, 0.6, 1.22, 12.73, 1.22, RULE, 0.75)

    # Footer: exactly one line, the owner of the slide.
    add_line(slide, 0.6, 6.95, 12.73, 6.95, RULE, 0.75)
    add_text(slide, f"Prepared and presented by {speaker}", 0.6, 7.04, 9.0, 0.28, size=10, color=MUTED)
    return slide


# --------------------------------------------------------------------------- #
# Slide bodies
# --------------------------------------------------------------------------- #
def slide_title(prs, meta):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = WHITE

    add_rect(slide, 0, 0, SLIDE_W_IN, 0.09, ACCENT)
    add_text(slide, meta["kicker"], 0.8, 0.48, 11.7, 0.3, size=11, bold=True, color=ACCENT)
    add_text(
        slide,
        "Multi-label toxicity classification\non Jigsaw Wikipedia comments",
        0.8,
        1.05,
        11.7,
        1.55,
        size=38,
        bold=True,
        color=INK,
        spacing=0.98,
    )
    add_rect(slide, 0.8, 2.92, 2.4, 0.06, ACCENT)
    add_text(
        slide,
        "Six independent labels  \u00b7  two methods  \u00b7  one frozen test set",
        0.8,
        3.10,
        11.7,
        0.4,
        size=18,
        color=ACCENT,
    )

    for i, (name, student_id) in enumerate(MEMBERS):
        left = 0.8 + i * 3.95
        add_text(slide, name, left, 3.82, 3.7, 0.32, size=14, bold=True, color=INK)
        add_text(slide, f"ID {student_id}", left, 4.15, 3.7, 0.28, size=11, color=MUTED)

    question = (
        "RQ1 \u2014 on the same 63,928 frozen test rows, with thresholds tuned on dev, "
        "how do TF-IDF + logistic regression and a fine-tuned DistilBERT compare "
        "on six-label toxicity detection?"
    )
    box = add_rect(slide, 0.8, 4.95, 11.73, 1.05, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.25)
    tf.margin_top = tf.margin_bottom = Inches(0.1)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    add_para(tf, question, size=14, color=INK, italic=True, first=True)

    add_line(slide, 0.8, 6.95, 12.53, 6.95, RULE, 0.75)
    add_text(slide, f"Prepared and presented by {meta['speaker']}", 0.8, 7.04, 9.0, 0.28, size=10, color=MUTED)
    return slide


def slide_problem(prs, meta):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    add_bullets(
        slide,
        [
            "Moderation teams see far more comments than any person can read \u2014 "
            "the realistic job is triage, not a final verdict.",
            "Six independent binary labels: toxic, severe_toxic, obscene, threat, "
            "insult, identity_hate.",
            "One comment can carry several labels at once \u2014 or none at all.",
            "Severe imbalance: threat is only about 0.3% of comments, so a model "
            "can look accurate while ignoring it.",
        ],
        0.6,
        1.55,
        8.4,
        5.1,
        size=18,
        space_after=34,
    )
    tf = add_card(slide, 9.55, 2.05, 3.15, 2.75)
    add_para(tf, "0.3%", size=50, color=ACCENT, bold=True, align=PP_ALIGN.CENTER, first=True)
    add_para(
        tf,
        "of comments carry the threat label",
        size=12.5,
        color=MUTED,
        align=PP_ALIGN.CENTER,
        space_before=6,
    )
    band = add_rect(slide, 0.6, 5.95, 12.13, 0.78, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.18)
    btf = band.text_frame
    btf.word_wrap = True
    btf.margin_left = btf.margin_right = Inches(0.25)
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    add_para(
        btf,
        "The rare labels are the ones that matter \u2014 which is why macro-F1 is the headline.",
        size=16,
        color=ACCENT,
        bold=True,
        align=PP_ALIGN.CENTER,
        first=True,
    )
    return slide


def slide_data(prs, meta, nums):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    add_bullets(
        slide,
        [
            "Jigsaw Toxic Comment Classification Challenge: Wikipedia talk-page "
            "comments, six binary labels.",
            "Cleaning: URLs \u2192 __url__, IP addresses \u2192 __ip__, whitespace "
            "normalised, exact duplicate texts dropped.",
            "Split: 143,364 train / 15,930 dev / 63,928 test, stratified on "
            "any-toxic with seed 42.",
            "Disclosed overlap: 32 test texts also occur in train/dev \u2014 official "
            "split kept, no test label used for fitting or tuning.",
        ],
        0.6,
        1.55,
        7.65,
        5.1,
        size=17,
        space_after=26,
    )
    add_table(
        slide,
        [
            ["Split", "Rows"],
            ["train", f"{nums['n_train']:,}"],
            ["dev", f"{nums['n_dev']:,}"],
            ["test", f"{nums['n']:,}"],
        ],
        8.65,
        1.75,
        4.05,
        [1.75, 2.30],
        row_height=0.55,
        font_size=13.5,
        header_size=11,
    )
    add_text(
        slide,
        "One canonical split \u2014 the test rows are scored once.",
        8.65,
        4.38,
        4.05,
        0.3,
        size=9.5,
        color=MUTED,
        italic=True,
    )
    tf = add_card(slide, 8.65, 4.95, 4.05, 1.25)
    add_para(
        tf,
        "Test rows are scored once, after every model and threshold decision is frozen.",
        size=11,
        color=INK,
        first=True,
    )
    return slide


def slide_methods(prs, meta):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    add_bullets(
        slide,
        [
            "Method 1 \u2014 TF-IDF over 1\u20132-word n-grams + one logistic regression "
            "per label; CPU-only and inspectable.",
            "Method 2 \u2014 fine-tuned distilbert-base-uncased; six logits through "
            "one shared output head.",
            "One protocol \u2014 same frozen rows, same metric code, per-label "
            "thresholds tuned on the 15,930-row dev split.",
            "Provenance \u2014 Method 2 is frozen and re-scored, not retrained: "
            "probabilities date from 2026-11-26 and no training code runs here.",
        ],
        0.6,
        1.55,
        8.1,
        5.1,
        size=17.5,
        space_after=28,
    )
    tf = add_card(slide, 8.9, 2.20, 3.8, 2.90, fill=ACCENT)
    add_para(tf, "NOT RETRAINED", size=13, color=WHITE, bold=True, first=True)
    add_para(
        tf,
        "Method 2 = frozen DistilBERT probabilities from 2026-11-26, re-scored "
        "on CPU from the saved arrays.",
        size=11.5,
        color=WHITE,
        space_before=9,
    )
    add_para(
        tf,
        "No Trainer, no gradient step, no GPU code in this repository.",
        size=11.5,
        color=WHITE,
        space_before=9,
    )
    add_para(
        tf,
        "The reported Method 2 scores belong to that 2026-11-26 model, not to a "
        "model trained for this submission.",
        size=11.5,
        color=WHITE,
        space_before=9,
    )
    return slide


def slide_results(prs, meta, nums):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    h = nums["headline"]
    add_table(
        slide,
        [
            ["Test metric", "Method 1\nTF-IDF + LR", "Method 2\nDistilBERT"],
            ["Macro-F1", h["macro_f1"][0], h["macro_f1"][1]],
            ["Subset accuracy", h["accuracy"][0], h["accuracy"][1]],
            ["Micro-F1", h["micro_f1"][0], h["micro_f1"][1]],
            ["Mean ROC-AUC", h["mean_roc_auc"][0], h["mean_roc_auc"][1]],
        ],
        0.6,
        1.55,
        6.1,
        [2.6, 1.75, 1.75],
        row_height=0.52,
        font_size=13,
        header_size=10.5,
    )
    add_bullets(
        slide,
        [
            "Method 2 leads macro-F1, micro-F1 and mean ROC-AUC.",
            "Method 1 leads subset accuracy, but the margin is small \u2014 "
            "the ranking depends on the metric.",
        ],
        0.6,
        4.35,
        6.0,
        2.2,
        size=14,
        space_after=14,
    )
    add_picture_with_caption(
        slide,
        "f1_comparison.png",
        6.95,
        1.70,
        5.78,
        "Figure 1 \u2014 per-label F1 on the test split (Method 1 vs Method 2).",
    )
    return slide


def slide_per_label(prs, meta, nums):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    order = ["identity_hate", "severe_toxic", "obscene", "threat"]
    rows = [["Label", "\u0394 F1 (Method 2 \u2212 Method 1)", "Leads"]]
    for label in order:
        delta, leader = nums["deltas"][label]
        rows.append([label, f"{delta:+.3f}", leader])
    add_table(slide, rows, 0.6, 1.55, 6.1, [2.5, 2.2, 1.4], row_height=0.52, font_size=13, header_size=10)
    add_bullets(
        slide,
        [
            "Method 2 wins the rare labels: identity_hate +0.086 and "
            "severe_toxic +0.067 F1.",
            "Method 1 keeps obscene (\u22120.023) \u2014 profanity is mostly lexical, "
            "so precision drives the gap.",
            "threat is a near-tie (+0.001) and the weakest label for both methods.",
        ],
        0.6,
        4.45,
        6.0,
        2.2,
        size=14.5,
        space_after=14,
    )
    add_picture_with_caption(
        slide,
        "roc_curves.png",
        6.85,
        1.55,
        5.85,
        "Figure 2 \u2014 per-label ROC curves, threshold-free (Method 1 vs Method 2).",
    )
    return slide


def slide_errors(prs, meta):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])

    def case_card(left, top, width, height, header, case_id, gold, quote, preds, why):
        tf = add_card(slide, left, top, width, height)
        add_para(tf, header, size=12, color=ACCENT, bold=True, first=True)
        add_para(tf, f"id {case_id}  \u00b7  gold: {gold}", size=10, color=MUTED, space_before=3)
        add_para(tf, quote, size=12.5, color=INK, italic=True, space_before=7)
        add_para(tf, preds, size=11, color=INK, space_before=7)
        add_para(tf, why, size=11, color=MUTED, italic=True, space_before=6)

    case_card(
        0.6,
        1.55,
        6.25,
        2.15,
        "CASE 10 \u00b7 THREAT \u2014 SHARED FALSE NEGATIVE",
        "a448568aa783a5d7",
        "toxic, threat, insult",
        "\u201c\u2026if someone is arguing a FACT, smack them upside the head\u2026\u201d",
        "DistilBERT \u2192 toxic, insult   \u00b7   TF-IDF \u2192 toxic, obscene, insult",
        "Why: both miss threat (0.0048 BERT, 0.0057 TF-IDF) \u2014 an idiom, not "
        "a stated threat; TF-IDF also fires obscene at 0.3709.",
    )
    case_card(
        0.6,
        3.90,
        6.25,
        2.20,
        "CASE 9 \u00b7 THREAT \u2014 METHOD 2 FALSE POSITIVE",
        "cfa08645911b219b",
        "none",
        "\u201cI want to kill you off my Screen Name.\u201d",
        "DistilBERT \u2192 toxic 0.8931, threat 0.7509   \u00b7   "
        "TF-IDF \u2192 toxic 0.6510, threat off 0.0557",
        "Why: the \u201ckill you\u201d idiom is aimed at a pop-up, not a person "
        "\u2014 the transformer over-reads it.",
    )

    add_picture_with_caption(
        slide,
        "confusion_bert.png",
        7.05,
        1.55,
        5.68,
        "Figure 3 \u2014 Method 2 per-label confusion matrices on the test split.",
    )
    tf = add_card(slide, 7.05, 5.55, 5.68, 0.85)
    add_para(
        tf,
        "Pattern: indirect threats missed  \u00b7  figurative \u201ckill\u201d over-read",
        size=11,
        color=INK,
        first=True,
        align=PP_ALIGN.CENTER,
    )
    return slide


def slide_conclusion(prs, meta):
    slide = new_slide(prs, meta["title"], meta["kicker"], meta["speaker"])
    add_bullets(
        slide,
        [
            "Method 2 ahead on macro-F1 0.5832 vs 0.5521 and on ROC-AUC "
            "0.9845 vs 0.9746.",
            "Method 1 ahead on subset accuracy 0.8708 vs 0.8686 \u2014 close enough "
            "to call a tie.",
            "Gains concentrate on the rare labels: identity_hate +0.086 and "
            "severe_toxic +0.067 F1.",
            "Limits: Method 2 re-scored, 32-row test overlap, noisy labels, "
            "one split.",
        ],
        0.6,
        1.55,
        7.7,
        5.1,
        size=17,
        space_after=24,
    )
    tf = add_card(slide, 8.65, 1.65, 3.95, 2.65)
    add_para(tf, "LIVE DEMO \u2014 0:30, IN THIS SLIDE", size=13, color=ACCENT, bold=True, first=True)
    add_para(
        tf,
        "notebooks/Group10_NLP.ipynb \u2192 section 6, Try it",
        size=11,
        color=INK,
        space_before=8,
    )
    add_para(
        tf,
        "Loads the saved Method 1 TF-IDF model and labels three new comments.",
        size=11,
        color=INK,
        space_before=8,
    )
    add_para(
        tf,
        "Empty input shows the friendly message \u201cType a comment first \u2014 "
        "the box is empty.\u201d instead of a traceback.",
        size=11,
        color=MUTED,
        italic=True,
        space_before=8,
    )
    add_para(tf, "Saleh drives the demo \u2014 0:30.", size=11, color=ACCENT, bold=True, space_before=9)
    band = add_rect(slide, 0.6, 5.72, 12.13, 0.82, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.18)
    btf = band.text_frame
    btf.word_wrap = True
    btf.margin_left = btf.margin_right = Inches(0.2)
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    add_para(
        btf,
        "Thank you \u2014 questions welcome.",
        size=18,
        color=ACCENT,
        bold=True,
        align=PP_ALIGN.CENTER,
        first=True,
    )
    return slide


# --------------------------------------------------------------------------- #
# Slide metadata, script and durations (single source for deck + notes)
# --------------------------------------------------------------------------- #
SLIDES = [
    dict(
        num=1,
        title="Multi-label toxicity classification on Jigsaw comments",
        kicker="GROUP 10  \u00b7  SECTION 9MA1  \u00b7  NLP COURSE PROJECT 2026\u20132027",
        speaker="Saleh Alnabbat",
        seconds=45,
        numbers=[],
        key=(
            "On exactly the same frozen test rows, with thresholds tuned only on "
            "dev, how do TF-IDF + logistic regression and a fine-tuned DistilBERT "
            "compare across six independent toxicity labels?"
        ),
        script=(
            "Good morning everyone. We are Group 10 from section 9MA1. I am Saleh "
            "Alnabbat, and with me are Mahdi Alkhamis and Ammar Bunajmah. Our "
            "project compares two very different ways to flag toxic comments: a "
            "classical TF-IDF plus logistic-regression baseline, and a fine-tuned "
            "DistilBERT. Our question is simple. On exactly the same frozen test "
            "rows, with decision thresholds tuned on a dev split, how do the two "
            "methods compare across six independent toxicity labels? In the next "
            "twelve minutes we will walk through the data, the protocol, the "
            "results and the errors, and then we will run the demo live."
        ),
        cue=(
            "Hold on the title slide; names, IDs and the research question are on "
            "screen. Advance when you say \u201cwalk through the data\u201d."
        ),
    ),
    dict(
        num=2,
        title="The problem: six decisions on one comment",
        kicker="02  \u00b7  THE PROBLEM AND USERS",
        speaker="Saleh Alnabbat",
        seconds=75,
        numbers=["threat \u2248 0.3% of comments"],
        key=(
            "Macro-F1 is the headline because threat is only about 0.3% of "
            "comments, so a model can look accurate overall while ignoring the "
            "label that matters most for safety."
        ),
        script=(
            "Why does this matter? Platforms receive far more comments than any "
            "human moderation team can read, so the realistic job for a model is "
            "triage: decide which comments deserve a human review. That is why we "
            "treat toxicity as six independent binary decisions: toxic, "
            "severe_toxic, obscene, threat, insult and identity_hate. A comment can "
            "carry several labels at once, or none at all. Most comments are clean, "
            "which makes a naive model that predicts \u201cfine\u201d for everything "
            "look good on accuracy. The distribution is also severely imbalanced: "
            "threat is only about 0.3 percent of comments. So a model can be very "
            "accurate overall and still be useless on the label that matters most "
            "for safety. That is why macro-F1 is our headline metric: it gives every "
            "label equal weight, and it makes failures on the rare labels visible "
            "instead of hiding them behind the clean majority. Our users are "
            "moderators, and for them a missed threat is the expensive error."
        ),
        cue="Point at the 0.3% card when you say \u201cthreat is only about 0.3 percent\u201d.",
    ),
    dict(
        num=3,
        title="Data: one canonical split, test sealed",
        kicker="03  \u00b7  DATA AND LEAKAGE CONTROL",
        speaker="Saleh Alnabbat",
        seconds=90,
        numbers=[
            "143,364 train rows",
            "15,930 dev rows",
            "63,928 test rows",
            "32 test texts also in train/dev (30 train + 2 dev)",
        ],
        key=(
            "The test split is sealed \u2014 no test label is used for fitting or "
            "tuning \u2014 and the only cross-split overlap is the disclosed 32 "
            "test texts."
        ),
        script=(
            "The data are the Jigsaw Toxic Comment Classification Challenge: "
            "Wikipedia talk-page comments, each labelled on the six targets. We "
            "build one canonical split and never touch it again. Cleaning is "
            "applied identically to train and test: URLs become a __url__ token, "
            "validated IP addresses become __ip__, whitespace is normalised, and "
            "exact duplicate texts inside a file are dropped. Handles are "
            "deliberately not masked and case is preserved, because the frozen "
            "DistilBERT run consumed case-preserving text and both methods must see "
            "the same input. The result is 143,364 training rows, 15,930 dev rows "
            "and 63,928 test rows. The dev split is stratified on any-toxic with "
            "seed 42, and the test split is sealed: no test label is used for "
            "fitting or for tuning. One honest disclosure: 32 test texts also "
            "appear in the training pool, 30 in train and 2 in dev. We keep the "
            "official split for comparability, and our tests assert those exact "
            "counts. At this scale the overlap cannot overturn the comparison, but "
            "it does mean the test score is not a perfectly clean estimate of "
            "generalisation."
        ),
        cue="Point at the split table for the three row counts, then at the disclosure bullet.",
    ),
    dict(
        num=4,
        title="Two methods, one evaluation protocol",
        kicker="04  \u00b7  METHODS AND PROTOCOL",
        speaker="Mahdi Alkhamis",
        seconds=120,
        numbers=["15,930 dev rows (thresholds tuned on dev)", "2026-11-26 (Method 2 original run date)"],
        key=(
            "Method 2 was not retrained for this submission: we only re-score the "
            "frozen 2026-11-26 probabilities on CPU."
        ),
        script=(
            "Now the two methods. Method 1 is deliberately simple and cheap. We "
            "turn each comment into TF-IDF features over one- and two-word "
            "n-grams, and fit one logistic regression per label. It runs on a CPU, "
            "it is reproducible, and every decision can be traced back to n-grams, "
            "which is exactly what we want from a baseline. Method 2 is contextual: "
            "a distilbert-base-uncased encoder with six logits through one shared "
            "output head, so all six decisions share one representation of the "
            "whole comment. Both methods use the same per-label threshold grid, "
            "tuned once on the 15,930-row dev split to maximise per-label F1, then "
            "frozen for the test run. And here is the sentence you should remember "
            "from this slide: Method 2 was not retrained for this submission. The "
            "fine-tuned DistilBERT probabilities date from the twenty-sixth of "
            "November and come from the same authors' earlier Deep Learning course "
            "project. What we do here is re-score those frozen arrays on a CPU. "
            "There is no Trainer, no model dot train, no gradient step and no GPU "
            "code in this repository. So the comparison is between two saved "
            "systems under one protocol, not an architecture ablation. That is "
            "still a valid comparison because both were scored on the same rows "
            "with the same metric code, but we will not claim that a newly trained "
            "transformer would show the same gap."
        ),
        cue=(
            "Point at the dark \u201cNOT RETRAINED\u201d card when you say the key "
            "sentence; slow down for that line."
        ),
    ),
    dict(
        num=5,
        title="Results on 63,928 identical test rows",
        kicker="05  \u00b7  RESULTS",
        speaker="Mahdi Alkhamis",
        seconds=120,
        numbers=[
            "macro-F1 0.5521 vs 0.5832",
            "subset accuracy 0.8708 vs 0.8686",
            "micro-F1 0.6365 vs 0.6572",
            "mean ROC-AUC 0.9746 vs 0.9845",
            "n = 63,928 test rows",
        ],
        key=(
            "Method 2 wins macro-F1, micro-F1 and ROC-AUC, while Method 1 wins "
            "subset accuracy \u2014 so the ranking depends on which error you care "
            "about."
        ),
        script=(
            "Here is the headline. Both methods are scored on exactly the same "
            "63,928 test rows, and the test labels were touched once, for this "
            "single scoring pass. On macro-F1, Method 2 is ahead: 0.5832 against "
            "0.5521. It also leads on micro-F1, 0.6572 against 0.6365, and on mean "
            "ROC-AUC, 0.9845 against 0.9746. So the ranking survives both the "
            "choice of F1 aggregation and the removal of thresholding for ROC-AUC. "
            "Subset accuracy points the other way, by a small margin: Method 1 is "
            "right on 87.08 percent of rows and Method 2 on 86.86 percent. The "
            "reason is the operating point, not the representation. Method 2 fires "
            "more labels per row; on a clean comment, one extra false positive "
            "fails the whole row under subset accuracy, while under the per-label "
            "reading it costs only one of six decisions. So which method is better "
            "depends on which error is expensive. If missing a rare toxicity is "
            "the dangerous error, macro-F1 is the right headline and Method 2 wins "
            "it. If a false alarm on an acceptable comment is the dangerous error, "
            "Method 1's small accuracy edge should be called a tie rather than a "
            "win, because we do not report confidence intervals. The chart on the "
            "right shows the per-label F1 picture behind these aggregates."
        ),
        cue=(
            "Read the macro-F1 row first; point at the figure when you say \u201cper-label "
            "F1 picture\u201d."
        ),
    ),
    dict(
        num=6,
        title="Rare labels separate the methods",
        kicker="06  \u00b7  PER-LABEL BEHAVIOUR",
        speaker="Ammar Bunajmah",
        seconds=105,
        numbers=[
            "identity_hate F1 \u0394 +0.086",
            "severe_toxic F1 \u0394 +0.067",
            "obscene F1 \u0394 \u22120.023",
            "threat F1 \u0394 +0.001",
        ],
        key=(
            "Method 2 gains most where positives are rarest \u2014 identity_hate "
            "+0.086 and severe_toxic +0.067 \u2014 while Method 1 keeps a small "
            "precision-driven edge on obscene."
        ),
        script=(
            "Macro-F1 hides a lot, so let us open it up. The overall gap is not "
            "spread evenly across the six labels. Method 2 gains most where "
            "positives are rarest. On identity_hate it gains 0.086 F1, and almost "
            "all of that is recall: Method 1 misses far more identity_hate "
            "positives than Method 2 does. On severe_toxic it gains 0.067 F1, "
            "again the rare-positive label where the lexical baseline has the "
            "least evidence per class. Method 1 keeps one label: obscene, by 0.023 "
            "F1, and that gain is driven by precision. That makes sense, because "
            "profanity is largely a lexical phenomenon. The bag-of-words model "
            "fires on the word, while the transformer also sees the word being "
            "quoted or discussed, so it produces more false positives. threat is a "
            "near-tie at 0.001, and it is the weakest label for both methods: "
            "indirect phrasing means neither representation resolves it. The ROC "
            "curves on the right make the same point without any threshold: "
            "ranking quality is better for Method 2 on most labels, and the two "
            "curves are closest on obscene and threat."
        ),
        cue="Point at the delta table, then at the ROC curves when you say \u201cwithout any threshold\u201d.",
    ),
    dict(
        num=7,
        title="Error analysis: what the models get wrong",
        kicker="07  \u00b7  ERROR ANALYSIS",
        speaker="Ammar Bunajmah",
        seconds=90,
        numbers=[
            "Case 10: threat 0.0048 BERT / 0.0057 TF-IDF; TF-IDF obscene 0.3709",
            "Case 9: BERT toxic 0.8931, threat 0.7509; TF-IDF toxic 0.6510, threat 0.0557",
        ],
        key=(
            "Both cases are threat errors: an indirect threat that both methods "
            "miss, and a figurative \u201ckill\u201d that Method 2 over-reads \u2014 "
            "the same label failing in opposite directions."
        ),
        script=(
            "Numbers only get us so far, so here are two real test cases from our "
            "error export, both on threat, the rarest label. Case 10 is a shared "
            "false negative. The comment is generic advice: if someone is arguing a "
            "fact, smack them upside the head and call them an idiot. The gold "
            "labels are toxic, threat and insult. Both methods miss threat: "
            "DistilBERT puts it at 0.0048 and TF-IDF at 0.0057, far below either "
            "method's threat threshold, so this is a representation failure, not a "
            "tuning mistake. TF-IDF also fires obscene at 0.3709, an extra false "
            "positive. The violence is an idiom inside a conditional, so both "
            "models read the row as name-calling rather than as an endorsement of "
            "violence. Case 9 is a Method 2 false positive. The comment says I want "
            "to kill you off my Screen Name. The gold label set is empty: the anger "
            "is aimed at a pop-up that interferes with the space bar, not at a "
            "person. DistilBERT fires toxic at 0.8931 and threat at 0.7509, well "
            "above its threat threshold. TF-IDF also fires toxic at 0.6510 but keeps "
            "threat off at 0.0557. So the same label fails in opposite directions: "
            "the baseline under-reads an indirect threat, while the transformer "
            "over-reads a figurative kill. That is also why we do not claim the "
            "rare-label scores are stable; a handful of decisions can move them."
        ),
        cue=(
            "Point at Case 10 first, then Case 9; the confusion grid on the right "
            "is Method 2's."
        ),
    ),
    dict(
        num=8,
        title="Takeaway and live demo",
        kicker="08  \u00b7  CONCLUSION AND DEMO",
        speaker="Ammar Bunajmah",
        seconds=75,
        numbers=[
            "macro-F1 0.5832 vs 0.5521",
            "subset accuracy 0.8708 vs 0.8686",
            "identity_hate +0.086, severe_toxic +0.067 F1",
            "32-row test overlap",
        ],
        key=(
            "Under one frozen protocol, DistilBERT is the better system on "
            "macro-F1 and on the rare labels, while TF-IDF is slightly ahead on "
            "subset accuracy and far cheaper \u2014 and the demo is a saved "
            "Method 1 model, not a retrained one."
        ),
        script=(
            "To conclude. Under one frozen split and one scoring protocol, the "
            "fine-tuned DistilBERT is the better system on macro-F1, 0.5832 "
            "against 0.5521, and it gains most on the rare labels that moderators "
            "care about: identity_hate plus 0.086 and severe_toxic plus 0.067. The "
            "TF-IDF baseline is slightly ahead on subset accuracy, 0.8708 against "
            "0.8686, and it is far cheaper to run, so the honest reading is that "
            "the ranking depends on which error you care about. We are explicit "
            "about the limits: Method 2 is re-scored, not retrained; 32 test texts "
            "overlap the training pool; labels are noisy; and this is one split "
            "with no confidence intervals. Finally, the live demo is the last part "
            "of this slide's one minute fifteen: Saleh will open the Try-it section "
            "of the notebook, which loads our saved TF-IDF model and classifies new "
            "comments live. If you type nothing, it shows a friendly message "
            "instead of a traceback. Thank you, and we are happy to take questions."
        ),
        cue=(
            "Spend about 0:30 on the takeaway, then hand over: \u201cSaleh will "
            "drive the demo.\u201d The demo runs about 0:30 and is inside this "
            "slide's 1:15. Do not describe BERT inference \u2014 the demo is "
            "Method 1 only."
        ),
    ),
]


def build_deck(nums):
    prs = Presentation()
    prs.slide_width = Emu(12192000)   # 13.333 in, 16:9
    prs.slide_height = Emu(6858000)   # 7.5 in

    cp = prs.core_properties
    cp.title = "Group 10 \u2014 Multi-label toxicity classification on Jigsaw comments"
    cp.author = "Group 10: Saleh Alnabbat, Mahdi Alkhamis, Ammar Bunajmah"
    cp.subject = "NLP course project, section 9MA1, 2026\u20132027"
    cp.comments = "Generated by slides/build_slides.py \u2014 regenerate rather than edit by hand."
    cp.created = datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc)
    cp.modified = datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc)

    builders = [
        lambda p, m: slide_title(p, m),
        lambda p, m: slide_problem(p, m),
        lambda p, m: slide_data(p, m, nums),
        lambda p, m: slide_methods(p, m),
        lambda p, m: slide_results(p, m, nums),
        lambda p, m: slide_per_label(p, m, nums),
        lambda p, m: slide_errors(p, m),
        lambda p, m: slide_conclusion(p, m),
    ]
    for meta, build in zip(SLIDES, builders):
        build(prs, meta)

    # Put the spoken script into each slide's notes pane as well.
    for meta, slide in zip(SLIDES, prs.slides):
        notes = [
            f"{meta['speaker']}  \u00b7  {meta['seconds'] // 60}:{meta['seconds'] % 60:02d}",
            "",
            f"Key sentence: {meta['key']}",
            "",
            meta["script"],
            "",
            f"Numbers allowed on this slide: {', '.join(meta['numbers']) if meta['numbers'] else 'none'}.",
            f"Cue: {meta['cue']}",
        ]
        slide.notes_slide.notes_text_frame.text = "\n".join(notes)

    prs.save(PPTX_PATH)
    return prs


# --------------------------------------------------------------------------- #
# speaker_notes.md
# --------------------------------------------------------------------------- #
def mmss(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


NUMBER_SOURCES = [
    (
        "macro-F1: 0.5521 (Method 1) / 0.5832 (Method 2)",
        "results/final_test.json \u2192 methods.tfidf_logreg.metrics.macro_f1, "
        "methods.bert_frozen.metrics.macro_f1",
    ),
    (
        "subset accuracy: 0.8708 (Method 1) / 0.8686 (Method 2)",
        "results/final_test.json \u2192 methods.*.metrics.accuracy",
    ),
    (
        "micro-F1: 0.6365 (Method 1) / 0.6572 (Method 2)",
        "results/final_test.json \u2192 methods.*.metrics.micro_f1",
    ),
    (
        "mean ROC-AUC: 0.9746 (Method 1) / 0.9845 (Method 2)",
        "results/final_test.json \u2192 methods.*.metrics.mean_roc_auc",
    ),
    (
        "per-label F1 changes, Method 2 \u2212 Method 1: identity_hate +0.086, "
        "severe_toxic +0.067, obscene \u22120.023, threat +0.001",
        "results/final_test.json \u2192 methods.*.metrics.per_label.*.f1 (rounded "
        "once at 3 dp); cross-checked against per_label_delta",
    ),
    (
        "error-case probabilities on slide 7: Case 10 threat 0.0048 "
        "(DistilBERT) / 0.0057 (TF-IDF), TF-IDF obscene 0.3709; Case 9 "
        "DistilBERT toxic 0.8931 and threat 0.7509, TF-IDF toxic 0.6510 and "
        "threat 0.0557",
        "results/errors.md \u2192 Case 10 and Case 9 per-label probability tables; "
        "cross-checked against docs/errors/saleh.md and docs/errors/ammar.md",
    ),
    (
        "n = 63,928 test rows",
        "results/final_test.json \u2192 n (and methods.*.metrics.n)",
    ),
    (
        "15,930 dev rows \u2014 thresholds tuned on dev",
        "results/bert_test.json \u2192 config.original_run_config.n_dev; "
        "data/stats.json \u2192 split.dev_rows",
    ),
    (
        "143,364 train rows",
        "results/bert_test.json \u2192 config.original_run_config.n_train; "
        "data/stats.json \u2192 split.train_rows",
    ),
    (
        "threat \u2248 0.3% of comments",
        "data/stats.json \u2192 full_train.per_label.threat.pct (rounds to 0.3% at one decimal)",
    ),
    (
        "32 test texts overlap the training pool (30 train + 2 dev)",
        "tests/test_data.py \u2192 EXPECTED_TEST_OVERLAP; report/report.md \u00a7IV-E",
    ),
    (
        "2026-11-26 \u2014 date of the original Method 2 run",
        "results/bert_test.json \u2192 config.original_created_at; report/report.md \u00a7V-C",
    ),
]


def write_notes(nums):
    total = sum(s["seconds"] for s in SLIDES)
    assert total == 720, f"durations sum to {total}s, expected 720s (12:00)"

    lines = [
        "# Speaker notes \u2014 Group 10, Section 9MA1",
        "",
        "**Deck:** `slides/Group10_Slides.pptx` \u2014 exactly 8 slides, 16:9 white theme.",
        "**Talk:** multi-label toxicity classification on Jigsaw Wikipedia talk comments.",
        f"**Clock:** the eight slide talks below sum to **{mmss(total)}** exactly, "
        "and that total **includes** the live Try-it demo: it is part of slide 8's "
        "1:15 (about 0:30 takeaway + about 0:30 demo).",
        "",
        "## 1. Timing plan (sums to 12 minutes, demo included)",
        "",
        "| # | Slide | Speaker | Duration | Running total |",
        "|---|---|---|---:|---:|",
    ]
    running = 0
    for meta in SLIDES:
        running += meta["seconds"]
        lines.append(
            f"| {meta['num']} | {meta['title']} | {meta['speaker']} | "
            f"{mmss(meta['seconds'])} | {mmss(running)} |"
        )
    lines += [
        "",
        f"**Total: {mmss(total)}**, which **includes** the live demo inside slide 8 "
        "(about 0:30 takeaway + about 0:30 demo, inside that slide's 1:15). "
        "Saleh Alnabbat 3:30 \u00b7 Mahdi Alkhamis 4:00 \u00b7 Ammar Bunajmah 4:30. "
        "Every member speaks.",
        "",
        "## 2. Numbers we are allowed to quote",
        "",
        "Every performance number below is read at build time from "
        "`results/final_test.json`, except the slide-7 error-case probabilities, "
        "which are pinned to `results/errors.md`; the data facts are the ones the "
        "brief allows and are read from `data/stats.json`, `results/bert_test.json` "
        "and `tests/test_data.py`. Nothing is quoted from a terminal log, and no "
        "other metric, probability or row count appears in the talk.",
        "",
        "| Number | Source |",
        "|---|---|",
    ]
    for number, source in NUMBER_SOURCES:
        lines.append(f"| {number} | `{source}` |")
    lines += [
        "",
        "## 3. Per-slide script",
        "",
    ]
    for meta in SLIDES:
        lines += [
            f"### Slide {meta['num']} \u2014 {meta['title']}",
            "",
            f"**Speaker:** {meta['speaker']}  \u00b7  **Duration:** {mmss(meta['seconds'])}  "
            f"·  **Cumulative after this slide:** "
            f"{mmss(sum(s['seconds'] for s in SLIDES if s['num'] <= meta['num']))}",
            "",
            f"**Key sentence (must be said):** \u201c{meta['key']}\u201d",
            "",
            "**Numbers on this slide:** "
            + (", ".join(meta["numbers"]) if meta["numbers"] else "none (title / no numbers)"),
            "",
            "**Script (spoken):**",
            "",
            f"> {meta['script']}",
            "",
            f"**Cue:** {meta['cue']}",
            "",
        ]
    lines += [
        "## 4. The live demo (inside slide 8 \u2014 counted in the 12 minutes)",
        "",
        "**When:** slide 8, \u201cTakeaway and live demo\u201d, 1:15 in total: about "
        "0:30 of takeaway from Ammar, then about 0:30 of live demo driven by Saleh. "
        "The demo is part of the 12:00, not an extra slot after it.",
        "",
        "**Who:** Saleh Alnabbat, who built the Try-it section.",
        "",
        "**What actually happens:**",
        "",
        "- Open `notebooks/Group10_NLP.ipynb`, section 6, **Try it**.",
        "- The cell loads the saved Method 1 artifact `artifacts/tfidf_lr.joblib` "
        "with `src.inference.Predictor`. The artifact already contains the fitted "
        "TF-IDF vectoriser, the logistic-regression weights and the six dev-tuned "
        "thresholds; the notebook does not retrain anything.",
        "- It classifies three new comments that were never in any split and "
        "prints, for each label, the probability and whether that label is on.",
        "- It also demonstrates empty and whitespace-only input: instead of a "
        "traceback the notebook shows the friendly message "
        "\u201cType a comment first \u2014 the box is empty.\u201d",
        "",
        "**Do not claim:** no DistilBERT inference is shown, no model is trained "
        "live, and the demo does not call the test set. It is a saved Method 1 "
        "model predicting new text.",
        "",
        "## 5. Rebuilding this deck",
        "",
        "```powershell",
        "& \"C:\\Users\\ammar\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe\" "
        "slides/build_slides.py",
        "```",
        "",
        "The script regenerates `slides/Group10_Slides.pptx` **and** this file from "
        "`results/final_test.json` and the other committed result files, and fails "
        "loudly if a number no longer matches the deck.",
        "",
    ]
    NOTES_PATH.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Verification: reopen the saved deck and prove the acceptance criteria
# --------------------------------------------------------------------------- #
def verify(prs, nums):
    reopened = Presentation(PPTX_PATH)
    assert len(reopened.slides) == 8, f"expected 8 slides, found {len(reopened.slides)}"
    assert (reopened.slide_width, reopened.slide_height) == (12192000, 6858000), "not 16:9"

    problems = []
    summary = []
    expected_pictures = {5: 1, 6: 1, 7: 1}
    for index, slide in enumerate(reopened.slides, start=1):
        texts = []
        pictures = 0
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
            if shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                pictures += 1
            if shape.left is not None and shape.width is not None:
                right = shape.left + shape.width
                bottom = shape.top + shape.height
                if shape.left < 0 or shape.top < 0 or right > reopened.slide_width + 5000 \
                        or bottom > reopened.slide_height + 5000:
                    problems.append(
                        f"slide {index}: '{shape.shape_type}' shape out of bounds "
                        f"(right={right}, bottom={bottom})"
                    )
        footer = [t for t in texts if t.startswith("Prepared and presented by ")]
        assert len(footer) == 1, f"slide {index}: expected exactly one owner footer, found {footer}"
        assert footer[0] == f"Prepared and presented by {SLIDES[index - 1]['speaker']}"
        if index in expected_pictures:
            assert pictures >= 1, f"slide {index}: expected a figure, found none"
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        assert len(notes.split()) > 30, f"slide {index}: speaker notes missing from the notes pane"
        title = slide.shapes[2].text_frame.text if len(slide.shapes) > 2 else ""
        summary.append((index, SLIDES[index - 1]["title"], footer[0], pictures, len(notes.split())))

    assert not problems, "; ".join(problems)

    print(f"PPTX: {PPTX_PATH}")
    print(f"  slides: {len(reopened.slides)} | canvas: 16:9 "
          f"({reopened.slide_width} x {reopened.slide_height} EMU)")
    for index, title, footer, pictures, words in summary:
        print(f"  slide {index}: {title}")
        print(f"           {footer} | pictures: {pictures} | notes words: {words}")
    print(f"  embedded figures: slide 5 f1_comparison.png, slide 6 roc_curves.png, "
          f"slide 7 confusion_bert.png")
    print(f"  durations: {sum(s['seconds'] for s in SLIDES)}s = "
          f"{mmss(sum(s['seconds'] for s in SLIDES))}")
    print(f"NOTES: {NOTES_PATH}")
    return summary


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    nums = load_numbers()
    prs = build_deck(nums)
    verify(prs, nums)
    write_notes(nums)
    print("OK: deck and speaker notes rebuilt from the committed results.")


if __name__ == "__main__":
    main()
