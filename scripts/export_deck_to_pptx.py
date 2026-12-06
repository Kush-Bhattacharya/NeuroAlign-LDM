"""Export outputs/standalone_defense_deck/index.html (27 slides) into a native 16:9 PPTX."""

from __future__ import annotations

import html as html_lib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import PATHS


DECK_DIR = PATHS.outputs / "standalone_defense_deck"
INDEX_PATH = DECK_DIR / "index.html"
OUT_PPTX = DECK_DIR / "NeuroAlign_LDM_Defense_Deck.pptx"

FORBIDDEN_REGEX = re.compile(
    r"\bVRAM\b|6\s*GB|5\.20\s*GB|3\.93\s*GB|2\.91\s*GB|2\.78\s*GB|2\.64\s*GB|"
    r"2\.45\s*GB|1\.79\s*GB|0\.98\s*GB|0\.81\s*GB|0\.38\s*GB|0\.19\s*GB|"
    r"48\s*GB|RTX\s*4050|\bWDDM\b|laptop\s+GPU|consumer\s+GPU|"
    r"hardware\s+ceiling|hardware\s+discipline",
    re.IGNORECASE,
)

# Color palette synchronized with index.html
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_NAVY_SOFT = RGBColor(0x1E, 0x29, 0x3B)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_TEAL = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_DARK = RGBColor(0x13, 0x4E, 0x4A)
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
C_TEAL_BORDER = RGBColor(0x99, 0xF6, 0xE4)
C_INDIGO = RGBColor(0x43, 0x38, 0xCA)
C_INDIGO_DARK = RGBColor(0x37, 0x30, 0xA3)
C_INDIGO_BG = RGBColor(0xEE, 0xF2, 0xFF)
C_INDIGO_BORDER = RGBColor(0xC7, 0xD2, 0xFE)
C_SKY = RGBColor(0x02, 0x84, 0xC7)
C_SKY_TEXT = RGBColor(0x03, 0x69, 0xA1)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_AMBER_TEXT = RGBColor(0x7C, 0x2D, 0x12)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
C_AMBER_BORDER = RGBColor(0xFD, 0xE6, 0x8A)
C_SLATE_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_LIGHT_BORDER = RGBColor(0xE2, 0xE8, 0xF0)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TAG_BLUE = RGBColor(0x93, 0xC5, 0xFD)
C_PILL_BG = RGBColor(0x1E, 0x29, 0x3B)
C_HEADER_SUB = RGBColor(0xCB, 0xD5, 0xE1)

FONT_HEADING = "Georgia"
FONT_BODY = "Times New Roman"
FONT_CODE = "Consolas"

SLIDE_W = 13.333
SLIDE_H = 7.500


def extract_slides_from_html(index_path: Path) -> List[Dict[str, Any]]:
    """Evaluate `const SLIDES = [...]` via Node to extract exact slide definitions."""
    node_script = (
        "const fs = require('fs');\n"
        f"const html = fs.readFileSync({json.dumps(str(index_path))}, 'utf8');\n"
        "const m = html.match(/const SLIDES = (\\[[\\s\\S]*?\\n\\]);/);\n"
        "if (!m) throw new Error('Could not locate const SLIDES');\n"
        "const slides = eval(m[1]);\n"
        "console.log(JSON.stringify(slides));\n"
    )
    res = subprocess.run(["node", "-e", node_script], capture_output=True, text=True, check=True)
    slides = json.loads(res.stdout)
    assert len(slides) == 27, f"Expected 27 slides, got {len(slides)}"
    return slides


def plain_text(snippet: str) -> str:
    """Convert inline HTML text snippet into plain normalized text for width/height estimation."""
    no_tags = re.sub(r"<[^>]+>", "", snippet)
    txt = html_lib.unescape(no_tags).replace("\xa0", " ")
    return re.sub(r"\s+", " ", txt).strip()


TOKEN_RE = re.compile(r"(</?(?:b|i|code|sub|sup)>)", re.IGNORECASE)


def add_rich_runs(
    p,
    snippet: str,
    font_name: str = FONT_BODY,
    font_size_pt: float = 10.5,
    base_color: RGBColor = C_NAVY_SOFT,
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    """Parse lightweight HTML (<b>, <i>, <code>, <sub>, <sup>) into native PPTX runs."""
    bold = base_bold
    italic = base_italic
    code = False
    sub = False
    sup = False

    parts = TOKEN_RE.split(snippet)
    for tok in parts:
        low = tok.lower()
        if low == "<b>":
            bold = True
        elif low == "</b>":
            bold = base_bold
        elif low == "<i>":
            italic = True
        elif low == "</i>":
            italic = base_italic
        elif low == "<code>":
            code = True
        elif low == "</code>":
            code = False
        elif low == "<sub>":
            sub = True
        elif low == "</sub>":
            sub = False
        elif low == "<sup>":
            sup = True
        elif low == "</sup>":
            sup = False
        else:
            clean = html_lib.unescape(tok).replace("\xa0", " ")
            if not clean:
                continue
            run = p.add_run()
            run.text = clean
            f = run.font
            f.name = FONT_CODE if code else font_name
            size = font_size_pt * (0.90 if code else (0.76 if (sub or sup) else 1.0))
            f.size = Pt(round(size, 1))
            f.bold = bold
            f.italic = italic
            f.color.rgb = C_INDIGO_DARK if code else base_color
            if sup:
                run._r.get_or_add_rPr().set("baseline", "30000")
            elif sub:
                run._r.get_or_add_rPr().set("baseline", "-22000")


def _set_cell_margins(tf, l: float = 0.14, r: float = 0.14, t: float = 0.09, b: float = 0.09) -> None:
    tf.margin_left = Inches(l)
    tf.margin_right = Inches(r)
    tf.margin_top = Inches(t)
    tf.margin_bottom = Inches(b)
    tf.word_wrap = True


def _add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: RGBColor,
    border_color: RGBColor = C_BORDER,
    accent_color: Optional[RGBColor] = None,
    accent_side: str = "left",
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    card = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(0.9)
    card.shadow.inherit = False

    if accent_color is not None:
        if accent_side == "left":
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.01), Inches(y + 0.03), Inches(0.055), Inches(max(0.08, h - 0.06)))
        else:
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.03), Inches(y + 0.01), Inches(max(0.10, w - 0.06)), Inches(0.045))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()
        bar.shadow.inherit = False
    return card


def _add_textbox(slide, x: float, y: float, w: float, h: float, v_anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.vertical_anchor = v_anchor
    _set_cell_margins(tf, 0.16, 0.12, 0.07, 0.07)
    return tb, tf


def _est_lines(text_len: int, width_in: float, font_pt: float, is_heading: bool = False) -> int:
    avg_char_in = (font_pt / 72.0) * (0.50 if is_heading else 0.45)
    chars_per_line = max(18, int(width_in / max(0.05, avg_char_in)))
    return max(1, math.ceil(text_len / chars_per_line))


def _est_card_height(card_spec: Dict[str, Any], card_w: float, scale: float, line_mult: float, pad_v: float) -> float:
    inner_w = card_w - 0.30
    base_pt = 10.6 * scale
    line_h_in = (base_pt * line_mult) / 72.0
    h = 2.0 * pad_v

    kind = card_spec["kind"]
    if kind == "intuition":
        n = _est_lines(len(plain_text(card_spec["text"])), inner_w, 11.0 * scale)
        h += n * ((11.0 * scale * line_mult) / 72.0)
    elif kind == "stop":
        n = _est_lines(len(plain_text(card_spec["text"])), inner_w, 10.4 * scale)
        h += n * ((10.4 * scale * line_mult) / 72.0)
    elif kind == "concept":
        h += 0.22  # label
        for b in card_spec["bullets"]:
            n = _est_lines(len(plain_text(b)) + 3, inner_w - 0.15, base_pt)
            h += n * line_h_in + 0.045 * scale
    elif kind == "proof":
        h += 0.22  # label
        for b in card_spec["bullets"]:
            n = _est_lines(len(plain_text(b)) + 3, inner_w - 0.15, base_pt)
            h += n * line_h_in + 0.045 * scale
    elif kind == "math":
        h += 0.22  # label
        eq_pt = 11.2 * scale
        n_eq = _est_lines(len(plain_text(card_spec["eq"])), inner_w - 0.18, eq_pt)
        h += n_eq * ((eq_pt * 1.25) / 72.0) + 0.13
        v_pt = 9.8 * scale
        for sym, desc in card_spec["vars"]:
            n_v = _est_lines(len(plain_text(sym)) + len(plain_text(desc)) + 4, inner_w - 0.06, v_pt)
            h += n_v * ((v_pt * (line_mult - 0.04)) / 72.0) + 0.035 * scale
    return h


def _add_header(slide, act: str, title: str, slide_num: int, total_slides: int = 27) -> None:
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(SLIDE_W), Inches(0.72))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.fill.background()
    hdr.shadow.inherit = False

    rule = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.71), Inches(SLIDE_W), Inches(0.035))
    rule.fill.solid()
    rule.fill.fore_color.rgb = C_INDIGO
    rule.line.fill.background()
    rule.shadow.inherit = False

    tb, tf = _add_textbox(slide, 0.26, 0.04, 11.15, 0.64, MSO_ANCHOR.MIDDLE)
    _set_cell_margins(tf, 0.08, 0.08, 0.02, 0.02)
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = act.upper()
    r1.font.name = FONT_HEADING
    r1.font.size = Pt(8.5)
    r1.font.bold = True
    r1.font.color.rgb = C_TAG_BLUE

    p2 = tf.add_paragraph()
    p2.space_before = Pt(1.5)
    r2 = p2.add_run()
    r2.text = title
    r2.font.name = FONT_HEADING
    r2.font.size = Pt(17.0 if len(title) > 64 else 18.5)
    r2.font.bold = True
    r2.font.color.rgb = C_SLATE_BG

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(11.68), Inches(0.18), Inches(1.36), Inches(0.36))
    pill.adjustments[0] = 0.5
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_PILL_BG
    pill.line.color.rgb = RGBColor(0x47, 0x55, 0x69)
    pill.line.width = Pt(0.8)
    pill.shadow.inherit = False
    ptf = pill.text_frame
    _set_cell_margins(ptf, 0.04, 0.04, 0.01, 0.01)
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    rr = pp.add_run()
    rr.text = f"Slide {slide_num:02d} / {total_slides}"
    rr.font.name = FONT_HEADING
    rr.font.size = Pt(9.5)
    rr.font.bold = True
    rr.font.color.rgb = C_HEADER_SUB


def _estimate_glossary_height(glossary: List[List[str]], acronyms: str, col_w: float) -> Tuple[float, float]:
    """Return (height_in, font_pt) for the bottom-right Glossary card."""
    inner_w = col_w - 0.30
    font_pt = 8.8
    lines = 0
    for term, desc in glossary:
        lines += _est_lines(len(plain_text(term)) + len(plain_text(desc)) + 2, inner_w, font_pt)
    if acronyms:
        lines += _est_lines(len("Acronyms: " + plain_text(acronyms)) + 6, inner_w, 8.2)
    h = 0.28 + lines * ((font_pt * 1.26) / 72.0) + (0.20 if acronyms else 0.08)
    return min(1.62, max(0.92, h)), font_pt


def _draw_glossary(slide, x: float, y: float, w: float, h: float, glossary: List[List[str]], acronyms: str, font_pt: float) -> None:
    _add_card(slide, x, y, w, h, C_TEAL_BG, border_color=C_TEAL_BORDER, accent_color=C_TEAL, accent_side="top")
    _, tf = _add_textbox(slide, x, y + 0.04, w, h - 0.06, MSO_ANCHOR.TOP)
    _set_cell_margins(tf, 0.14, 0.12, 0.06, 0.05)

    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = "GLOSSARY"
    r0.font.name = FONT_HEADING
    r0.font.size = Pt(8.5)
    r0.font.bold = True
    r0.font.color.rgb = C_TEAL

    for term, desc in glossary:
        p = tf.add_paragraph()
        p.space_before = Pt(2.0)
        p.line_spacing = 1.16
        add_rich_runs(p, f"<b>{term}:</b> {desc}", FONT_BODY, font_pt, C_TEAL_DARK)

    if acronyms:
        pa = tf.add_paragraph()
        pa.space_before = Pt(3.5)
        pa.line_spacing = 1.14
        add_rich_runs(pa, f"<b>Acronyms:</b> {acronyms}", FONT_BODY, max(7.8, font_pt - 0.8), C_MUTED)


def _draw_figure_slot(slide, fig_dict: Dict[str, Any], x: float, y: float, w: float, h: float, img_ar: Optional[float] = None) -> None:
    """Draw a white-framed figure slot with aspect-preserved PNG + discreet Georgia caption footer."""
    sub = fig_dict.get("sub", "")
    sub_h = 0.30 if (sub and len(sub) < 105) else (0.42 if sub else 0.0)
    _add_card(slide, x, y, w, h, C_WHITE, border_color=C_BORDER, accent_color=None, rounded=True)

    asset_rel = fig_dict.get("asset", "")
    asset_path = DECK_DIR / asset_rel if asset_rel else None
    if asset_path and asset_path.is_file():
        pad_x = 0.08
        pad_y = 0.07
        box_w = max(0.20, w - 2 * pad_x)
        box_h = max(0.20, h - sub_h - 2 * pad_y)
        if img_ar is None:
            with Image.open(asset_path) as im:
                pw, ph = im.size
                img_ar = pw / max(1, ph)
        if box_w / max(1e-4, box_h) > img_ar:
            draw_h = box_h
            draw_w = draw_h * img_ar
        else:
            draw_w = box_w
            draw_h = draw_w / max(1e-4, img_ar)
        draw_x = x + pad_x + (box_w - draw_w) / 2.0
        draw_y = y + pad_y + (box_h - draw_h) / 2.0
        slide.shapes.add_picture(str(asset_path), Inches(draw_x), Inches(draw_y), Inches(draw_w), Inches(draw_h))

    if sub:
        sep = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.02), Inches(y + h - sub_h), Inches(w - 0.04), Inches(0.012))
        sep.fill.solid()
        sep.fill.fore_color.rgb = C_LIGHT_BORDER
        sep.line.fill.background()
        sep.shadow.inherit = False

        _, tf = _add_textbox(slide, x, y + h - sub_h + 0.01, w, sub_h - 0.02, MSO_ANCHOR.MIDDLE)
        _set_cell_margins(tf, 0.10, 0.10, 0.02, 0.02)
        p = tf.paragraphs[0]
        p.line_spacing = 1.12
        add_rich_runs(p, sub, FONT_HEADING, 8.2, C_MUTED, base_italic=True)


def _figure_ars(figures: List[Dict[str, Any]]) -> List[float]:
    ars: List[float] = []
    for f in figures:
        p = DECK_DIR / f.get("asset", "")
        if p.is_file():
            with Image.open(p) as im:
                ars.append(im.size[0] / max(1, im.size[1]))
        else:
            ars.append(1.6)
    return ars


def _draw_right_visuals(
    slide,
    layout: str,
    figures: List[Dict[str, Any]],
    x: float,
    y_top: float,
    w: float,
    y_bottom: float,
) -> float:
    """Layout 1-3 figures cleanly inside [y_top, y_bottom], returning actual bottom y used."""
    avail_h = max(1.0, y_bottom - y_top)
    ars = _figure_ars(figures)
    gap = 0.12
    n = len(figures)

    if n == 1:
        sub_h = 0.34 if figures[0].get("sub") else 0.0
        needed_h = (w - 0.16) / max(0.3, ars[0]) + sub_h + 0.14
        if avail_h - needed_h > 0.55:
            slot_h = max(1.8, min(avail_h, needed_h))
            slot_y = y_top + (avail_h - slot_h) * 0.42
            _draw_figure_slot(slide, figures[0], x, slot_y, w, slot_h, ars[0])
            return slot_y + slot_h
        _draw_figure_slot(slide, figures[0], x, y_top, w, avail_h, ars[0])
        return y_top + avail_h

    if n == 2:
        # Upgrade side-by-side ultra-wide pairs (e.g. Slide 20) to full-width stacked
        stack = (layout == "count-2-stack") or (ars[0] >= 1.85 and ars[1] >= 1.85)
        if stack:
            h1 = (avail_h - gap) * 0.50
            h2 = avail_h - gap - h1
            _draw_figure_slot(slide, figures[0], x, y_top, w, h1, ars[0])
            _draw_figure_slot(slide, figures[1], x, y_top + h1 + gap, w, h2, ars[1])
            return y_top + avail_h

        # Asymmetric portrait + landscape handling (Slides 21 & 25)
        if ars[0] <= 0.85 and ars[1] >= 1.45:
            w1 = (w - gap) * 0.41
            w2 = w - gap - w1
            _draw_figure_slot(slide, figures[0], x, y_top, w1, avail_h, ars[0])
            need2 = min(avail_h, (w2 - 0.16) / ars[1] + 0.50)
            y2 = y_top + (avail_h - need2) / 2.0
            _draw_figure_slot(slide, figures[1], x + w1 + gap, y2, w2, need2, ars[1])
            return y_top + avail_h

        if ars[0] >= 1.45 and ars[1] <= 0.85:
            w1 = (w - gap) * 0.59
            w2 = w - gap - w1
            need1 = min(avail_h, (w1 - 0.16) / ars[0] + 0.50)
            y1 = y_top + (avail_h - need1) / 2.0
            _draw_figure_slot(slide, figures[0], x, y1, w1, need1, ars[0])
            _draw_figure_slot(slide, figures[1], x + w1 + gap, y_top, w2, avail_h, ars[1])
            return y_top + avail_h

        w1 = (w - gap) * 0.50
        _draw_figure_slot(slide, figures[0], x, y_top, w1, avail_h, ars[0])
        _draw_figure_slot(slide, figures[1], x + w1 + gap, y_top, w - gap - w1, avail_h, ars[1])
        return y_top + avail_h

    if n >= 3:
        if ars[0] <= 0.85:  # Portrait Left (Slide 23)
            w_l = (w - gap) * 0.44
            w_r = w - gap - w_l
            h_top = (avail_h - gap) * 0.50
            h_bot = avail_h - gap - h_top
            _draw_figure_slot(slide, figures[0], x, y_top, w_l, avail_h, ars[0])
            _draw_figure_slot(slide, figures[1], x + w_l + gap, y_top, w_r, h_top, ars[1])
            _draw_figure_slot(slide, figures[2], x + w_l + gap, y_top + h_top + gap, w_r, h_bot, ars[2])
            return y_top + avail_h

        if ars[2] <= 0.85:  # Portrait Right (Slides 15 & 26)
            w_l = (w - gap) * 0.56
            w_r = w - gap - w_l
            h_top = (avail_h - gap) * 0.50
            h_bot = avail_h - gap - h_top
            _draw_figure_slot(slide, figures[0], x, y_top, w_l, h_top, ars[0])
            _draw_figure_slot(slide, figures[1], x, y_top + h_top + gap, w_l, h_bot, ars[1])
            _draw_figure_slot(slide, figures[2], x + w_l + gap, y_top, w_r, avail_h, ars[2])
            return y_top + avail_h

        # Standard count-3: full-width top + 2 bottom (Slides 22 & 24)
        h_top = (avail_h - gap) * 0.52
        h_bot = avail_h - gap - h_top
        w_half = (w - gap) * 0.50
        _draw_figure_slot(slide, figures[0], x, y_top, w, h_top, ars[0])
        _draw_figure_slot(slide, figures[1], x, y_top + h_top + gap, w_half, h_bot, ars[1])
        _draw_figure_slot(slide, figures[2], x + w_half + gap, y_top + h_top + gap, w - gap - w_half, h_bot, ars[2])
        return y_top + avail_h

    return y_top


def _render_cover_slide(prs: Presentation, s: Dict[str, Any], slide_idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_WHITE
    _add_header(slide, s["act"], "Academic Project Defense", slide_idx + 1, 27)

    # Left column
    lx, lw = 0.48, 5.75
    _, tf_ey = _add_textbox(slide, lx, 1.05, lw, 0.28)
    _set_cell_margins(tf_ey, 0, 0, 0, 0)
    p = tf_ey.paragraphs[0]
    add_rich_runs(p, "VISUAL NEUROSCIENCE & GENERATIVE AI", FONT_HEADING, 10.0, C_TEAL, base_bold=True)

    _, tf_ti = _add_textbox(slide, lx, 1.38, lw, 0.72)
    _set_cell_margins(tf_ti, 0, 0, 0, 0)
    p = tf_ti.paragraphs[0]
    add_rich_runs(p, s["title"], FONT_HEADING, 34.0, C_NAVY, base_bold=True)

    _, tf_sub = _add_textbox(slide, lx, 2.15, lw, 0.78)
    _set_cell_margins(tf_sub, 0, 0, 0, 0)
    p = tf_sub.paragraphs[0]
    p.line_spacing = 1.25
    add_rich_runs(p, s["subtitle"], FONT_BODY, 14.5, C_SLATE)

    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(lx), Inches(3.04), Inches(0.80), Inches(0.05))
    div.fill.solid()
    div.fill.fore_color.rgb = C_INDIGO
    div.line.fill.background()
    div.shadow.inherit = False

    q_h = 1.48
    _add_card(slide, lx, 3.28, lw, q_h, C_INDIGO_BG, border_color=C_INDIGO_BORDER, accent_color=C_INDIGO, accent_side="left")
    _, tf_q = _add_textbox(slide, lx + 0.08, 3.30, lw - 0.14, q_h - 0.04, MSO_ANCHOR.MIDDLE)
    _set_cell_margins(tf_q, 0.14, 0.12, 0.06, 0.06)
    pq = tf_q.paragraphs[0]
    pq.line_spacing = 1.28
    add_rich_runs(pq, s["coverQuestion"], FONT_BODY, 11.8, C_NAVY)

    py = 4.98
    for pil in s.get("pillars", []):
        _add_card(slide, lx, py, min(lw, 4.95), 0.36, C_WHITE, border_color=C_BORDER, rounded=True)
        _, tf_p = _add_textbox(slide, lx, py, min(lw, 4.95), 0.36, MSO_ANCHOR.MIDDLE)
        _set_cell_margins(tf_p, 0.14, 0.10, 0.02, 0.02)
        add_rich_runs(tf_p.paragraphs[0], pil, FONT_HEADING, 9.5, C_NAVY_SOFT, base_bold=True)
        py += 0.46

    # Right column
    rx, rw = 6.45, 6.50
    gl_h, gl_pt = _estimate_glossary_height(s.get("glossary", []), s.get("acronyms", ""), rw)
    gl_y = SLIDE_H - 0.25 - gl_h
    _draw_right_visuals(slide, "count-1", s["figures"], rx, 0.90, rw, gl_y - 0.14)
    _draw_glossary(slide, rx, gl_y, rw, gl_h, s.get("glossary", []), s.get("acronyms", ""), gl_pt)

    _write_speaker_notes(slide, s)


def _build_left_cards_spec(s: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    if s.get("intuition"):
        specs.append({"kind": "intuition", "text": s["intuition"]})
    if s.get("mathEq"):
        specs.append({"kind": "math", "eq": s["mathEq"], "vars": s.get("vars", [])})
    elif s.get("conceptBullets"):
        specs.append({"kind": "concept", "label": s.get("conceptLabel", "Core Mechanism"), "bullets": s["conceptBullets"]})
    if s.get("proof"):
        specs.append({"kind": "proof", "bullets": s["proof"]})
    if s.get("stop"):
        specs.append({"kind": "stop", "text": s["stop"]})
    return specs


def _render_standard_slide(prs: Presentation, s: Dict[str, Any], slide_idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_WHITE
    _add_header(slide, s["act"], s["title"], slide_idx + 1, 27)

    # Right column (figures + glossary)
    rx, rw = 6.26, 6.72
    gl_h, gl_pt = _estimate_glossary_height(s.get("glossary", []), s.get("acronyms", ""), rw)
    gl_y = SLIDE_H - 0.22 - gl_h
    _draw_right_visuals(slide, s.get("layout", "count-1"), s["figures"], rx, 0.88, rw, gl_y - 0.12)
    _draw_glossary(slide, rx, gl_y, rw, gl_h, s.get("glossary", []), s.get("acronyms", ""), gl_pt)

    # Left column adaptive density + airy whitespace spacing
    lx, lw = 0.34, 5.72
    y_start = 0.88
    avail_h = SLIDE_H - 0.22 - y_start  # 6.40 in
    specs = _build_left_cards_spec(s)

    best = None
    # Search comfortable scales downward from slightly roomy -> baseline -> compact fit
    candidates = [
        (1.06, 1.34, 0.11, 0.14),
        (1.00, 1.28, 0.09, 0.12),
        (0.95, 1.24, 0.08, 0.10),
        (0.90, 1.20, 0.075, 0.09),
        (0.85, 1.18, 0.07, 0.08),
        (0.80, 1.15, 0.06, 0.07),
        (0.75, 1.12, 0.055, 0.06),
    ]
    for scale, line_m, pad_v, gap in candidates:
        hs = [_est_card_height(sp, lw, scale, line_m, pad_v) for sp in specs]
        total = sum(hs) + gap * max(0, len(specs) - 1)
        if total <= avail_h:
            best = (scale, line_m, pad_v, gap, hs, total)
            break
    if best is None:
        scale, line_m, pad_v, gap = 0.72, 1.10, 0.05, 0.05
        hs = [_est_card_height(sp, lw, scale, line_m, pad_v) for sp in specs]
        ratio = (avail_h - gap * max(0, len(specs) - 1)) / max(0.5, sum(hs))
        hs = [h * ratio for h in hs]
        total = avail_h
    else:
        scale, line_m, pad_v, gap, hs, total = best

    # Distribute substantial spare whitespace ONLY on sparse slides into breathing gap (never stretch card height!)
    free = max(0.0, avail_h - total)
    if free > 0.25 and len(specs) > 1:
        extra_gap = min(0.24, (free * 0.70) / (len(specs) - 1))
        gap = gap + extra_gap
        total = sum(hs) + gap * (len(specs) - 1)
        free = max(0.0, avail_h - total)

    cur_y = y_start + (free * 0.35 if free > 0.28 else 0.0)
    base_pt = round(10.6 * scale, 1)

    for sp, ch in zip(specs, hs):
        kind = sp["kind"]
        if kind == "intuition":
            _add_card(slide, lx, cur_y, lw, ch, C_SLATE_BG, C_BORDER, C_INDIGO, "left")
            _, tf = _add_textbox(slide, lx + 0.06, cur_y, lw - 0.10, ch, MSO_ANCHOR.MIDDLE)
            _set_cell_margins(tf, 0.12, 0.10, pad_v, pad_v)
            p = tf.paragraphs[0]
            p.line_spacing = line_m
            add_rich_runs(p, sp["text"], FONT_BODY, round(11.0 * scale, 1), C_NAVY_SOFT)

        elif kind == "stop":
            _add_card(slide, lx, cur_y, lw, ch, C_AMBER_BG, C_AMBER_BORDER, C_AMBER, "left")
            _, tf = _add_textbox(slide, lx + 0.06, cur_y, lw - 0.10, ch, MSO_ANCHOR.MIDDLE)
            _set_cell_margins(tf, 0.12, 0.10, pad_v, pad_v)
            p = tf.paragraphs[0]
            p.line_spacing = line_m
            add_rich_runs(p, sp["text"], FONT_BODY, round(10.4 * scale, 1), C_AMBER_TEXT, base_bold=True, base_italic=True)

        elif kind in ("concept", "proof"):
            acc = C_TEAL if kind == "concept" else C_SKY
            hdr_col = C_TEAL if kind == "concept" else C_SKY_TEXT
            bg_col = C_WHITE if kind == "concept" else C_SLATE_BG
            lbl = sp["label"] if kind == "concept" else "Key Evidence & Decision"
            _add_card(slide, lx, cur_y, lw, ch, bg_col, C_BORDER, acc, "left")
            _, tf = _add_textbox(slide, lx + 0.06, cur_y, lw - 0.10, ch, MSO_ANCHOR.MIDDLE)
            _set_cell_margins(tf, 0.12, 0.10, pad_v, pad_v)
            p0 = tf.paragraphs[0]
            add_rich_runs(p0, lbl.upper(), FONT_HEADING, round(8.2 * min(1.05, scale), 1), hdr_col, base_bold=True)
            for b in sp["bullets"]:
                pb = tf.add_paragraph()
                pb.space_before = Pt(round(2.6 * scale, 1))
                pb.line_spacing = line_m - 0.04
                add_rich_runs(pb, "•  " + b, FONT_BODY, base_pt, C_NAVY_SOFT)

        elif kind == "math":
            _add_card(slide, lx, cur_y, lw, ch, C_WHITE, C_BORDER, C_NAVY, "left")
            _, tf = _add_textbox(slide, lx + 0.06, cur_y, lw - 0.10, ch, MSO_ANCHOR.MIDDLE)
            _set_cell_margins(tf, 0.12, 0.10, pad_v, pad_v)
            p0 = tf.paragraphs[0]
            add_rich_runs(p0, "MATHEMATICAL MECHANISM (WHAT EACH TERM SOLVES)", FONT_HEADING, round(8.2 * min(1.05, scale), 1), C_NAVY, base_bold=True)

            peq = tf.add_paragraph()
            peq.alignment = PP_ALIGN.CENTER
            peq.space_before = Pt(3.0)
            peq.space_after = Pt(3.5)
            peq.line_spacing = 1.15
            add_rich_runs(peq, sp["eq"], FONT_BODY, round(11.2 * scale, 1), C_NAVY, base_bold=True)

            for sym, desc in sp["vars"]:
                pv = tf.add_paragraph()
                pv.space_before = Pt(round(2.0 * scale, 1))
                pv.line_spacing = max(1.08, line_m - 0.08)
                add_rich_runs(pv, f"<code>[{sym}]</code>  {desc}", FONT_BODY, round(9.6 * scale, 1), C_SLATE)

        cur_y += ch + gap

    _write_speaker_notes(slide, s)


def _write_speaker_notes(slide, s: Dict[str, Any]) -> None:
    notes = s.get("notes") or {}
    if not notes:
        return
    parts = [f"Target Pace: {s.get('time', '1:00')}"]
    for label, key in (
        ("OPENING", "open"),
        ("EXPLANATION", "explain"),
        ("VISUAL WALKTHROUGH", "graph"),
        ("BRIDGE TO NEXT SLIDE", "bridge"),
    ):
        val = notes.get(key)
        if val:
            parts.append(f"[{label}]\n{val}")
    if s.get("isGame"):
        pass
    elif any(f.get("isGame") for f in s.get("figures", [])):
        parts.append("[INTERACTIVE DEMO]\nLaunch rsvp_panel_game.html inside this standalone_defense_deck folder.")
    slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def verify_pptx(pptx_path: Path) -> None:
    """Validate slide count, embedded pictures, speaker notes, and zero-VRAM compliance."""
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 27, f"Expected 27 slides in PPTX, found {len(prs.slides)}"

    n_pics = 0
    n_notes = 0
    hits: List[Tuple[int, str, List[str]]] = []

    for idx, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.shape_type == 13:  # PICTURE
                n_pics += 1
            if sh.has_text_frame:
                txt = sh.text_frame.text
                m = FORBIDDEN_REGEX.findall(txt)
                if m:
                    hits.append((idx, "slide_shape", m))
        if sl.has_notes_slide:
            ntxt = sl.notes_slide.notes_text_frame.text
            if ntxt.strip():
                n_notes += 1
            m = FORBIDDEN_REGEX.findall(ntxt)
            if m:
                hits.append((idx, "speaker_notes", m))

    assert not hits, f"ZERO-VRAM PPTX AUDIT FAILED: {hits}"
    assert n_pics >= 40, f"Expected >= 40 embedded images across 27 slides, found {n_pics}"
    assert n_notes == 27, f"Expected speaker notes on all 27 slides, found {n_notes}"

    size_mb = pptx_path.stat().st_size / (1024.0 * 1024.0)
    print(f"PPTX VERIFICATION PASSED: {pptx_path}")
    print(f"  Slides        : {len(prs.slides)} / 27")
    print(f"  Images        : {n_pics} embedded figures")
    print(f"  Speaker Notes : {n_notes} / 27 populated")
    print(f"  Zero-VRAM Hits: 0 (shapes + speaker notes)")
    print(f"  File Size     : {size_mb:.2f} MB")


def main() -> None:
    slides = extract_slides_from_html(INDEX_PATH)
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    for idx, s in enumerate(slides):
        if s.get("isCover"):
            _render_cover_slide(prs, s, idx)
        else:
            _render_standard_slide(prs, s, idx)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    verify_pptx(OUT_PPTX)


if __name__ == "__main__":
    main()
