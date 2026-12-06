"""Step 2 (Track 3b): Pure-Python CPU export of slides.pptx, report.docx, & report.pdf.

Consumes exact dynamic content from build_presentation.py (zero hardcoded numbers).
Uses python-pptx (16:9), python-docx, reportlab, and pypdf for verification.
"""

import html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor as DocxRGB
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptxIn, Pt as PptxPt
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.utils.paths import PATHS


# ---------------------------------------------------------------------------
# Helpers: aspect-ratio image fitting & markdown table/inline parsing
# ---------------------------------------------------------------------------

def _fit_image_inches(img_path: Path, max_w: float, max_h: float) -> Tuple[float, float]:
    """Return `(w_in, h_in)` preserving exact aspect ratio inside `(max_w, max_h)`."""
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    aspect = float(w_px) / max(float(h_px), 1.0)
    w_in = max_w
    h_in = w_in / aspect
    if h_in > max_h:
        h_in = max_h
        w_in = h_in * aspect
    return w_in, h_in


def _parse_md_table(lines: List[str]) -> Tuple[List[str], List[List[str]]]:
    """Parse Markdown pipe table lines into `(headers, rows)`."""
    clean = [ln.strip() for ln in lines if ln.strip().startswith("|")]
    if len(clean) < 2:
        return [], []
    split_row = lambda ln: [c.strip() for c in ln.strip("|").split("|")]
    headers = split_row(clean[0])
    # Skip separator row clean[1]
    rows = [split_row(ln) for ln in clean[2:]]
    return headers, rows


def _extract_png_from_visual(visual_str: str) -> Optional[Path]:
    m = re.search(r"(outputs/[^\s&`]+\.png)", visual_str)
    if not m:
        return None
    p = PATHS.root / m.group(1)
    return p if p.is_file() else None


def _strip_md_markup(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text


def _inline_to_rl_xml(text: str) -> str:
    """Convert markdown inline **bold**, *italic*, `code` to safe ReportLab Paragraph XML."""
    tokens = re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)", text)
    parts: List[str] = []
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("`") and tok.endswith("`"):
            parts.append(f"<font name='Courier' size='8.5' color='#0f172a'>{html.escape(tok[1:-1])}</font>")
        elif tok.startswith("**") and tok.endswith("**"):
            parts.append(f"<b>{html.escape(tok[2:-2])}</b>")
        elif tok.startswith("*") and tok.endswith("*"):
            parts.append(f"<i>{html.escape(tok[1:-1])}</i>")
        else:
            parts.append(html.escape(tok))
    return "".join(parts)


# ---------------------------------------------------------------------------
# 1. PowerPoint 16:9 Deck (outputs/presentation/slides.pptx)
# ---------------------------------------------------------------------------

def export_slides_pptx(slides_list: List[Dict[str, Any]], out_path: Path) -> Dict[str, Any]:
    """Render 16:9 PowerPoint deck directly from structured slide definitions."""
    prs = Presentation()
    prs.slide_width = PptxIn(13.333)
    prs.slide_height = PptxIn(7.5)
    blank_layout = prs.slide_layouts[6]

    NAVY = PptxRGB(0x0F, 0x17, 0x2A)
    SLATE_DARK = PptxRGB(0x1E, 0x29, 0x3B)
    SLATE_MUTED = PptxRGB(0x47, 0x55, 0x69)
    BG_LIGHT = PptxRGB(0xF8, 0xFA, 0xFC)
    CYAN = PptxRGB(0x02, 0x84, 0xC7)
    CYAN_BRIGHT = PptxRGB(0x38, 0xBD, 0xF8)
    WHITE = PptxRGB(0xFF, 0xFF, 0xFF)
    BORDER = PptxRGB(0xCB, 0xD5, 0xE1)

    total_main = len(slides_list) - 1
    notes_count = 0
    imgs_embedded = 0

    for idx, s in enumerate(slides_list):
        slide = prs.slides.add_slide(blank_layout)
        is_title_slide = idx == 0
        is_backup = idx == len(slides_list) - 1
        title_clean = re.sub(r"^##\s*", "", s["hdr"])

        # Background fill
        bg = slide.background
        bg_fill = bg.fill
        bg_fill.solid()
        bg_fill.fore_color.rgb = NAVY if is_title_slide else BG_LIGHT

        if is_title_slide:
            # Left cyan stripe
            bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxIn(0.45), PptxIn(0.65), PptxIn(0.10), PptxIn(1.35))
            bar.fill.solid(); bar.fill.fore_color.rgb = CYAN_BRIGHT; bar.line.fill.background()

            tb = slide.shapes.add_textbox(PptxIn(0.72), PptxIn(0.62), PptxIn(6.05), PptxIn(1.75))
            tf = tb.text_frame; tf.word_wrap = True
            p0 = tf.paragraphs[0]
            p0.text = title_clean
            p0.font.name = "Calibri"; p0.font.size = PptxPt(28); p0.font.bold = True; p0.font.color.rgb = WHITE

            p_sub = tf.add_paragraph()
            p_sub.text = "Multi-Subject Visual Decoding · Calibrated Rectified Flow Prior · Locked Test Audit"
            p_sub.space_before = PptxPt(10)
            p_sub.font.name = "Calibri"; p_sub.font.size = PptxPt(14); p_sub.font.color.rgb = CYAN_BRIGHT

            # Summary bullets card
            card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptxIn(0.45), PptxIn(2.65), PptxIn(6.25), PptxIn(3.95))
            card.fill.solid(); card.fill.fore_color.rgb = PptxRGB(0x18, 0x22, 0x35)
            card.line.color.rgb = CYAN_BRIGHT; card.line.width = PptxPt(1.2)

            btb = slide.shapes.add_textbox(PptxIn(0.65), PptxIn(2.85), PptxIn(5.85), PptxIn(3.55))
            btf = btb.text_frame; btf.word_wrap = True
            for bi, b in enumerate(s["bullets"]):
                p = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
                p.text = f"•  {b}"
                p.space_after = PptxPt(14)
                p.font.name = "Calibri"; p.font.size = PptxPt(16); p.font.color.rgb = WHITE

            fig_p = _extract_png_from_visual(s["visual"])
            if fig_p is not None:
                wi, hi = _fit_image_inches(fig_p, 5.95, 5.95)
                x0 = 6.95 + (5.95 - wi) / 2.0
                y0 = 0.65 + (5.95 - hi) / 2.0
                slide.shapes.add_picture(str(fig_p), PptxIn(x0), PptxIn(y0), width=PptxIn(wi), height=PptxIn(hi))
                imgs_embedded += 1
        else:
            # Top dark-navy academic header bar
            hdr_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxIn(0), PptxIn(0), PptxIn(13.333), PptxIn(0.95))
            hdr_bar.fill.solid(); hdr_bar.fill.fore_color.rgb = NAVY; hdr_bar.line.fill.background()

            acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxIn(0), PptxIn(0), PptxIn(0.14), PptxIn(0.95))
            acc.fill.solid(); acc.fill.fore_color.rgb = CYAN_BRIGHT; acc.line.fill.background()

            htb = slide.shapes.add_textbox(PptxIn(0.35), PptxIn(0.14), PptxIn(11.35), PptxIn(0.72))
            htf = htb.text_frame; htf.word_wrap = True
            hp = htf.paragraphs[0]
            hp.text = title_clean
            hp.font.name = "Calibri"; hp.font.size = PptxPt(19); hp.font.bold = True; hp.font.color.rgb = WHITE

            # Slide number pill
            pill_lbl = "BACKUP" if is_backup else f"{idx + 1} / {total_main}"
            ptb = slide.shapes.add_textbox(PptxIn(11.80), PptxIn(0.26), PptxIn(1.25), PptxIn(0.42))
            pp = ptb.text_frame.paragraphs[0]
            pp.alignment = PP_ALIGN.RIGHT
            pp.text = pill_lbl
            pp.font.name = "Calibri"; pp.font.size = PptxPt(12); pp.font.bold = True; pp.font.color.rgb = CYAN_BRIGHT

            top_y = 1.15
            has_table = "table" in s and s["table"]
            if has_table:
                hdrs, rows = _parse_md_table(s["table"].splitlines())
                if hdrs and rows:
                    ncols = len(hdrs)
                    nrows = len(rows) + 1
                    tbl_h = min(2.75, 0.36 * nrows)
                    tshape = slide.shapes.add_table(nrows, ncols, PptxIn(0.45), PptxIn(top_y), PptxIn(6.25), PptxIn(tbl_h))
                    tbl = tshape.table
                    for ci, htxt in enumerate(hdrs):
                        cell = tbl.cell(0, ci)
                        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
                        p = cell.text_frame.paragraphs[0]
                        p.text = _strip_md_markup(htxt)
                        p.font.name = "Calibri"; p.font.size = PptxPt(9.5); p.font.bold = True; p.font.color.rgb = WHITE
                    for ri, rvals in enumerate(rows):
                        for ci, ctxt in enumerate(rvals[:ncols]):
                            cell = tbl.cell(ri + 1, ci)
                            cell.fill.solid()
                            cell.fill.fore_color.rgb = PptxRGB(0xEC, 0xF2, 0xF8) if ri % 2 == 1 else WHITE
                            p = cell.text_frame.paragraphs[0]
                            # Strip long bracketed paths cleanly for slide table legibility
                            short_c = re.sub(r"\[[^\]]+\]", "", ctxt).strip()
                            p.text = _strip_md_markup(short_c)
                            p.font.name = "Calibri"; p.font.size = PptxPt(9.0); p.font.color.rgb = SLATE_DARK
                    top_y += tbl_h + 0.18

            # Left bullets box
            btb = slide.shapes.add_textbox(PptxIn(0.45), PptxIn(top_y), PptxIn(6.25), PptxIn(6.90 - top_y))
            btf = btb.text_frame; btf.word_wrap = True
            b_size = PptxPt(13) if has_table else PptxPt(15.5)
            for bi, b in enumerate(s["bullets"]):
                p = btf.paragraphs[0] if bi == 0 else btf.add_paragraph()
                p.space_after = PptxPt(8 if has_table else 12)
                if ":" in b and len(b.split(":", 1)[0]) <= 30:
                    head, tail = b.split(":", 1)
                    r1 = p.add_run(); r1.text = f"▪  {head}:"; r1.font.name = "Calibri"; r1.font.size = b_size; r1.font.bold = True; r1.font.color.rgb = CYAN
                    r2 = p.add_run(); r2.text = tail; r2.font.name = "Calibri"; r2.font.size = b_size; r2.font.color.rgb = SLATE_DARK
                else:
                    r1 = p.add_run(); r1.text = f"▪  {b}"; r1.font.name = "Calibri"; r1.font.size = b_size; r1.font.color.rgb = SLATE_DARK

            # Right panel figure card preserving aspect ratio cleanly
            fig_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, PptxIn(6.90), PptxIn(1.15), PptxIn(6.05), PptxIn(5.45))
            fig_box.fill.solid(); fig_box.fill.fore_color.rgb = WHITE
            fig_box.line.color.rgb = BORDER; fig_box.line.width = PptxPt(1.0)

            fig_p = _extract_png_from_visual(s["visual"])
            if fig_p is not None:
                wi, hi = _fit_image_inches(fig_p, 5.80, 5.15)
                x0 = 6.90 + (6.05 - wi) / 2.0
                y0 = 1.22 + (5.25 - hi) / 2.0
                slide.shapes.add_picture(str(fig_p), PptxIn(x0), PptxIn(y0), width=PptxIn(wi), height=PptxIn(hi))
                imgs_embedded += 1

            ctb = slide.shapes.add_textbox(PptxIn(6.90), PptxIn(6.64), PptxIn(6.05), PptxIn(0.35))
            cp = ctb.text_frame.paragraphs[0]
            cp.alignment = PP_ALIGN.CENTER
            cp.text = f"Visual: {s['visual']}"
            cp.font.name = "Consolas"; cp.font.size = PptxPt(8.5); cp.font.color.rgb = SLATE_MUTED

            # Footer rule & text
            fline = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, PptxIn(0.45), PptxIn(7.08), PptxIn(12.45), PptxIn(0.015))
            fline.fill.solid(); fline.fill.fore_color.rgb = BORDER; fline.line.fill.background()

            ftb = slide.shapes.add_textbox(PptxIn(0.45), PptxIn(7.12), PptxIn(12.45), PptxIn(0.30))
            fp = ftb.text_frame.paragraphs[0]
            fp.text = "NeuroAlign-LDM · Recorded THINGS-EEG2 · Zero Test Leakage · Strictly Non-Circular Evaluation"
            fp.font.name = "Calibri"; fp.font.size = PptxPt(9.5); fp.font.color.rgb = SLATE_MUTED

        # Inject exact Speaker Notes
        notes_tf = slide.notes_slide.notes_text_frame
        notes_tf.text = s["notes"]
        if s["notes"].strip():
            notes_count += 1

    prs.save(str(out_path))
    return {
        "n_slides": len(prs.slides),
        "notes_populated": notes_count,
        "images_embedded": imgs_embedded,
        "size_mb": round(out_path.stat().st_size / (1024**2), 3),
    }


# ---------------------------------------------------------------------------
# 2. Word Report (.docx via python-docx)
# ---------------------------------------------------------------------------

def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table: Any, color_hex: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color_hex}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="0F172A"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_inline_runs_docx(paragraph: Any, text: str, base_pt: float = 10.0, base_color: DocxRGB = DocxRGB(0x1E, 0x29, 0x3B)) -> None:
    tokens = re.split(r"(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"; r.font.size = Pt(max(base_pt - 1.0, 7.5)); r.font.color.rgb = DocxRGB(0x0F, 0x17, 0x2A)
        elif tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True; r.font.size = Pt(base_pt); r.font.color.rgb = base_color
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            r.italic = True; r.font.size = Pt(base_pt); r.font.color.rgb = base_color
        else:
            r = paragraph.add_run(tok)
            r.font.size = Pt(base_pt); r.font.color.rgb = base_color


def _add_page_number_footer(section: Any) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r0 = p.add_run("NeuroAlign-LDM Technical Report  |  Page ")
    r0.font.size = Pt(8.5); r0.font.color.rgb = DocxRGB(0x64, 0x74, 0x8B)
    for fld in ("PAGE", "NUMPAGES"):
        if fld == "NUMPAGES":
            rm = p.add_run(" of ")
            rm.font.size = Pt(8.5); rm.font.color.rgb = DocxRGB(0x64, 0x74, 0x8B)
        r_fld = p.add_run()
        r_fld.font.size = Pt(8.5); r_fld.font.color.rgb = DocxRGB(0x64, 0x74, 0x8B)
        fc1 = OxmlElement("w:fldChar"); fc1.set(qn("w:fldCharType"), "begin")
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {fld} "
        fc2 = OxmlElement("w:fldChar"); fc2.set(qn("w:fldCharType"), "end")
        r_fld._r.append(fc1); r_fld._r.append(it); r_fld._r.append(fc2)


def _split_markdown_blocks(md_text: str) -> List[Tuple[str, Any]]:
    """Parse structured Markdown document into typed blocks for clean DOCX & PDF rendering."""
    blocks: List[Tuple[str, Any]] = []
    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("# "):
            blocks.append(("h1", s[2:].strip())); i += 1
        elif s.startswith("## "):
            blocks.append(("h2", s[3:].strip())); i += 1
        elif s.startswith("### "):
            blocks.append(("h3", s[4:].strip())); i += 1
        elif s.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", s)
            if m:
                blocks.append(("image", (m.group(1), m.group(2))))
            i += 1
        elif s.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            hdrs, rows = _parse_md_table(tlines)
            if hdrs:
                blocks.append(("table", (hdrs, rows)))
        elif re.match(r"^(\d+\.|-)\s+", s):
            items = []
            while i < len(lines) and re.match(r"^(\d+\.|-)\s+", lines[i].strip()):
                items.append(lines[i].strip())
                i += 1
            blocks.append(("list", items))
        else:
            plines = [s]
            i += 1
            while i < len(lines):
                nx = lines[i].strip()
                if not nx or nx == "---" or nx.startswith("#") or nx.startswith("|") or nx.startswith("![") or re.match(r"^(\d+\.|-)\s+", nx):
                    break
                plines.append(nx)
                i += 1
            blocks.append(("para", " ".join(plines)))
    return blocks


def export_report_docx(report_md: str, out_path: Path, report_dir: Path) -> Dict[str, Any]:
    """Render styled Word academic report directly from report.md."""
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5); sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.65); sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.70); sec.right_margin = Inches(0.70)
    _add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)

    blocks = _split_markdown_blocks(report_md)
    img_count = 0
    tbl_count = 0
    fig_idx = 0

    for kind, data in blocks:
        if kind == "h1":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(data)
            r.bold = True; r.font.size = Pt(17); r.font.color.rgb = DocxRGB(0x0F, 0x17, 0x2A)
        elif kind == "h2":
            if data.startswith("Appendix"):
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            pPr = p._p.get_or_add_pPr()
            pPr.append(parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="CBD5E1"/></w:pBdr>'))
            r = p.add_run(data)
            r.bold = True; r.font.size = Pt(13); r.font.color.rgb = DocxRGB(0x02, 0x84, 0xC7)
        elif kind == "h3":
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(data)
            r.bold = True; r.font.size = Pt(11); r.font.color.rgb = DocxRGB(0x0F, 0x17, 0x2A)
        elif kind == "para":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4.5)
            p.paragraph_format.line_spacing = 1.12
            _add_inline_runs_docx(p, data, base_pt=10.0)
        elif kind == "list":
            for item in data:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.22)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.line_spacing = 1.1
                _add_inline_runs_docx(p, item, base_pt=9.5)
        elif kind == "table":
            hdrs, rows = data
            tbl = doc.add_table(rows=len(rows) + 1, cols=len(hdrs))
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(tbl)
            for ci, htxt in enumerate(hdrs):
                cell = tbl.cell(0, ci)
                _set_cell_shading(cell, "0F172A")
                cp = cell.paragraphs[0]
                cp.paragraph_format.space_before = Pt(2); cp.paragraph_format.space_after = Pt(2)
                r = cp.add_run(_strip_md_markup(htxt))
                r.bold = True; r.font.size = Pt(8.0); r.font.color.rgb = DocxRGB(0xFF, 0xFF, 0xFF)
            for ri, rvals in enumerate(rows):
                for ci, ctxt in enumerate(rvals[: len(hdrs)]):
                    cell = tbl.cell(ri + 1, ci)
                    if ri % 2 == 1:
                        _set_cell_shading(cell, "F1F5F9")
                    cp = cell.paragraphs[0]
                    cp.paragraph_format.space_before = Pt(1.5); cp.paragraph_format.space_after = Pt(1.5)
                    _add_inline_runs_docx(cp, ctxt, base_pt=7.8)
            sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(3)
            tbl_count += 1
        elif kind == "image":
            cap, rel = data
            img_p = (report_dir / rel).resolve()
            if img_p.is_file():
                fig_idx += 1
                wi, hi = _fit_image_inches(img_p, 6.4, 3.6)
                ip = doc.add_paragraph(); ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
                ip.paragraph_format.space_before = Pt(4); ip.paragraph_format.space_after = Pt(2)
                ip.add_run().add_picture(str(img_p), width=Inches(wi), height=Inches(hi))
                cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(5)
                rc = cp.add_run(f"Figure {fig_idx}: {cap}")
                rc.italic = True; rc.font.size = Pt(8.5); rc.font.color.rgb = DocxRGB(0x47, 0x55, 0x69)
                img_count += 1

    doc.save(str(out_path))
    return {
        "paragraphs": len(doc.paragraphs),
        "tables": tbl_count,
        "images": img_count,
        "size_mb": round(out_path.stat().st_size / (1024**2), 3),
    }


# ---------------------------------------------------------------------------
# 3. Academic Report PDF (.pdf via pure-Python ReportLab + PyPDF verification)
# ---------------------------------------------------------------------------

def export_report_pdf(report_md: str, out_path: Path, report_dir: Path) -> Dict[str, Any]:
    """Compile report.pdf strictly with ReportLab (zero external DLL/browser reliance)."""
    styles = getSampleStyleSheet()
    st_h1 = ParagraphStyle("H1", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15, leading=18, textColor=colors.HexColor("#0f172a"), spaceAfter=5)
    st_h2 = ParagraphStyle("H2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=colors.HexColor("#0284c7"), spaceBefore=7, spaceAfter=3)
    st_h3 = ParagraphStyle("H3", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=9.8, leading=12, textColor=colors.HexColor("#0f172a"), spaceBefore=5, spaceAfter=2)
    st_body = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=11.6, textColor=colors.HexColor("#1e293b"), spaceAfter=3.5)
    st_list = ParagraphStyle("Lst", parent=st_body, leftIndent=12, spaceAfter=2)
    st_cap = ParagraphStyle("Cap", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.8, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=4)
    st_th = ParagraphStyle("TH", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=6.8, leading=8.5, textColor=colors.white)
    st_td = ParagraphStyle("TD", parent=styles["Normal"], fontName="Helvetica", fontSize=6.6, leading=8.4, textColor=colors.HexColor("#1e293b"))

    def _on_page(canvas: Any, doc_obj: Any) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
        canvas.setLineWidth(0.6)
        canvas.line(0.55 * inch, 0.52 * inch, 7.95 * inch, 0.52 * inch)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(0.55 * inch, 0.36 * inch, "NeuroAlign-LDM Technical Report · Recorded THINGS-EEG2 · Zero Test Leakage")
        canvas.drawRightString(7.95 * inch, 0.36 * inch, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.62 * inch,
    )
    avail_w = 7.40 * inch
    blocks = _split_markdown_blocks(report_md)
    story: List[Any] = []
    fig_idx = 0
    main_body_end_note = False

    for kind, data in blocks:
        if kind == "h1":
            story.append(Paragraph(_inline_to_rl_xml(data), st_h1))
        elif kind == "h2":
            if data.startswith("Appendix") and not main_body_end_note:
                main_body_end_note = True
                story.append(Spacer(1, 4))
            story.append(KeepTogether([
                Paragraph(_inline_to_rl_xml(data), st_h2),
                HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceAfter=3),
            ]))
        elif kind == "h3":
            story.append(Paragraph(_inline_to_rl_xml(data), st_h3))
        elif kind == "para":
            story.append(Paragraph(_inline_to_rl_xml(data), st_body))
        elif kind == "list":
            for item in data:
                story.append(Paragraph(_inline_to_rl_xml(item), st_list))
        elif kind == "table":
            hdrs, rows = data
            ncols = len(hdrs)
            tdata = [[Paragraph(html.escape(_strip_md_markup(h)), st_th) for h in hdrs]]
            for rv in rows:
                padded = rv[:ncols] + [""] * max(0, ncols - len(rv))
                tdata.append([Paragraph(_inline_to_rl_xml(c), st_td) for c in padded])
            col_w = avail_w / max(ncols, 1)
            t = Table(tdata, colWidths=[col_w] * ncols, repeatRows=1)
            tstyle = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.0),
            ]
            for ri in range(1, len(tdata)):
                if ri % 2 == 0:
                    tstyle.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#f1f5f9")))
            t.setStyle(TableStyle(tstyle))
            story.append(t)
            story.append(Spacer(1, 4))
        elif kind == "image":
            cap, rel = data
            img_p = (report_dir / rel).resolve()
            if img_p.is_file():
                fig_idx += 1
                wi, hi = _fit_image_inches(img_p, 6.5, 2.35)
                story.append(KeepTogether([
                    RLImage(str(img_p), width=wi * inch, height=hi * inch),
                    Paragraph(f"Figure {fig_idx}: {html.escape(cap)}", st_cap),
                ]))

    doc.build(story, onFirstPage=_on_page, onLaterPages=_on_page)

    reader = PdfReader(str(out_path))
    n_pages = len(reader.pages)
    # Identify page where Appendix begins cleanly
    app_page = None
    for pi, pg in enumerate(reader.pages, start=1):
        txt = pg.extract_text() or ""
        if "Appendix" in txt and app_page is None:
            app_page = pi
    return {
        "n_pages_total": n_pages,
        "main_body_end_page": (app_page - 1) if app_page and app_page > 1 else n_pages,
        "size_mb": round(out_path.stat().st_size / (1024**2), 3),
        "page1_chars": len(reader.pages[0].extract_text() or ""),
    }


def export_all_documents(
    slides_list: List[Dict[str, Any]],
    report_md: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Compile slides.pptx, report.docx, and report.pdf and return verification stats."""
    pptx_stats = export_slides_pptx(slides_list, out_dir / "slides.pptx")
    docx_stats = export_report_docx(report_md, out_dir / "report.docx", out_dir)
    pdf_stats = export_report_pdf(report_md, out_dir / "report.pdf", out_dir)
    return {"pptx": pptx_stats, "docx": docx_stats, "pdf": pdf_stats}
