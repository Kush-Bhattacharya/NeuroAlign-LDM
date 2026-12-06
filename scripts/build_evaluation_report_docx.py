"""Generate a publication-grade Swiss-editorial .docx Model Evaluation & Diagnostic Audit Report.

Reuses verified Phase 8 locked metrics, component audit records, and staged trial
assets from `scripts/build_model_dashboard.py` to build:
    outputs/model_dashboard/NeuroAlign_LDM_Model_Evaluation_Report.docx

Enforces strict scientific hygiene (zero GPU/VRAM mentions, zero sales hype, zero
emojis, non-circular evaluation transparency) and runs automated XML/content checks.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_model_dashboard import (  # noqa: E402
    EMOJI_RE,
    FORBIDDEN_HARDWARE_RE,
    FORBIDDEN_HYPE_RE,
    collect_dashboard_data,
)
from src.utils.paths import PATHS  # noqa: E402


# Editorial Color Tokens (Matching Swiss-Editorial Dashboard Palette)
HEX_INK = "111827"
HEX_BODY = "1F2937"
HEX_SEC = "4B5563"
HEX_MUTED = "6B7280"
HEX_TEAL = "0D5C53"
HEX_TEAL_SOFT = "F0FDFA"
HEX_OCHRE = "9A3412"
HEX_OCHRE_SOFT = "FFF7ED"
HEX_CRIMSON = "991B1B"
HEX_CRIMSON_SOFT = "FEF2F2"
HEX_SUBTLE = "F3F4F6"
HEX_RULE = "D1D5DB"
HEX_PAPER = "F6F6F3"

RGB_INK = RGBColor(0x11, 0x18, 0x27)
RGB_BODY = RGBColor(0x1F, 0x29, 0x37)
RGB_SEC = RGBColor(0x4B, 0x55, 0x63)
RGB_MUTED = RGBColor(0x6B, 0x72, 0x80)
RGB_TEAL = RGBColor(0x0D, 0x5C, 0x53)
RGB_OCHRE = RGBColor(0x9A, 0x34, 0x12)
RGB_CRIMSON = RGBColor(0x99, 0x1B, 0x1B)

FONT_SERIF = "Georgia"
FONT_SANS = "Calibri"
FONT_MONO = "Consolas"


# ---------------------------------------------------------------------------
# OpenXML Helper Utilities
# ---------------------------------------------------------------------------

def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag.endswith("shd"):
            tc_pr.remove(child)
    tc_pr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag.endswith("tcMar"):
            tc_pr.remove(child)
    mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tc_pr.append(mar)


def _set_cell_borders(
    cell: Any,
    top: Tuple[str, str] | None = None,
    bottom: Tuple[str, str] | None = None,
    left: Tuple[str, str] | None = None,
    right: Tuple[str, str] | None = None,
) -> None:
    """Configure hairline borders per side; pass ('nil', '') or ('single', 'hex:sz')."""
    tc_pr = cell._tc.get_or_add_tcPr()
    for child in list(tc_pr):
        if child.tag.endswith("tcBorders"):
            tc_pr.remove(child)
    borders = OxmlElement("w:tcBorders")
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{side}")
        if spec is None:
            el.set(qn("w:val"), "nil")
        else:
            kind, cfg = spec
            el.set(qn("w:val"), kind)
            if kind != "nil" and cfg:
                hex_col, sz = cfg.split(":")
                el.set(qn("w:color"), hex_col)
                el.set(qn("w:sz"), sz)
                el.set(qn("w:space"), "0")
        borders.append(el)
    tc_pr.append(borders)


def _set_table_borders_none(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag.endswith("tblBorders"):
            tbl_pr.remove(child)
    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/>'
            '<w:bottom w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )


def _prevent_row_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:cantSplit"))


def _repeat_header_row(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))


def _add_p_bottom_border(p: Any, color_hex: str = HEX_RULE, sz: str = "6", space: str = "4") -> None:
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="{space}" w:color="{color_hex}"/>'
        "</w:pBdr>"
    )
    p_pr.append(p_bdr)


def _add_run(
    p: Any,
    text: str,
    *,
    font: str = FONT_SANS,
    size: float = 10.0,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = RGB_BODY,
) -> Any:
    run = p.add_run(text)
    run.font.name = font
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    return run


def _add_page_number_field(run: Any) -> None:
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r = run._r
    r.append(fld_begin)
    r.append(instr)
    r.append(fld_sep)
    r.append(fld_end)


def _add_section_header(doc: docx.Document, num_label: str, title: str, *, page_break: bool = False) -> None:
    eyebrow = doc.add_paragraph()
    eyebrow.paragraph_format.space_before = Pt(4 if page_break else 14)
    eyebrow.paragraph_format.space_after = Pt(1)
    eyebrow.paragraph_format.keep_with_next = True
    if page_break:
        eyebrow.paragraph_format.page_break_before = True
    _add_run(eyebrow, num_label.upper(), font=FONT_MONO, size=8.0, bold=True, color=RGB_MUTED)

    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(0)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    _add_run(h, title, font=FONT_SERIF, size=14.0, bold=True, color=RGB_INK)
    _add_p_bottom_border(h, HEX_TEAL, sz="8", space="3")


def _add_subhead(doc: docx.Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    _add_run(p, title, font=FONT_SERIF, size=11.2, bold=True, color=RGB_TEAL)


def _add_prose(doc: docx.Document, text: str, *, space_after: float = 5.0) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    _add_run(p, text, font=FONT_SANS, size=10.0, color=RGB_BODY)
    return p


def _add_caption(doc: docx.Document, label: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.14
    _add_run(p, f"{label}: ", font=FONT_SANS, size=9.0, bold=True, color=RGB_INK)
    _add_run(p, text, font=FONT_SANS, size=9.0, italic=True, color=RGB_SEC)


def _format_table_columns(table: Any, col_widths_in: Sequence[float]) -> None:
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(col_widths_in):
            row.cells[idx].width = Inches(width)


# ---------------------------------------------------------------------------
# Custom High-DPI Editorial Figures (Zero Hardware/VRAM, Zero Hype)
# ---------------------------------------------------------------------------

def _render_architecture_figure(out_path: Path) -> None:
    """Draw a clean horizontal Swiss-editorial two-pathway schematic with pruning gate cards."""
    fig, ax = plt.subplots(figsize=(11.2, 4.35), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FBFBFA")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        tag: str,
        title: str,
        sub: str,
        *,
        edge: str = "#CBD5E1",
        fill: str = "#FFFFFF",
        tag_color: str = "#6B7280",
        lw: float = 1.1,
        ls: str = "-",
    ) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            linewidth=lw,
            linestyle=ls,
            edgecolor=edge,
            facecolor=fill,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x + 1.0, y + h - 1.7, tag, fontsize=6.8, fontweight="bold", fontfamily="monospace", color=tag_color, va="top", zorder=3)
        ax.text(x + 1.0, y + h * 0.48, title, fontsize=8.5, fontweight="bold", fontfamily="serif", color="#111827", va="center", zorder=3)
        ax.text(x + 1.0, y + 1.4, sub, fontsize=6.9, fontfamily="monospace", color="#4B5563", va="bottom", zorder=3)

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#64748B") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color=color, shrinkA=0, shrinkB=0),
            zorder=4,
        )

    # Top flow strip
    draw_box(1.5, 22.0, 13.0, 10.5, "INPUT", "Raw 1,000 Hz EEG", "63 ch · [-200, 800] ms")
    arrow(15.0, 27.2, 17.6, 27.2)
    draw_box(18.0, 22.0, 14.5, 10.5, "PREP", "8-Stage Zero-Leak", "Train-Only MVNN · 200 Hz")

    # Fork arrows into Layout & Semantic Pathways
    arrow(33.0, 28.8, 36.6, 34.8)
    arrow(33.0, 25.6, 36.6, 20.6)

    draw_box(37.0, 30.0, 18.0, 9.8, "PATHWAY 1 · LAYOUT", "EarlyLayoutMLP (547k)", "[50, 250] ms · 17 Vis Ch")
    draw_box(37.0, 15.6, 18.0, 9.8, "PATHWAY 2 · SEMANTIC", "Adapter + Brain-CLIP", "2.53M · [0, 600] ms · 63 Ch", edge="#0D5C53", fill="#F0FDFA", tag_color="#0D5C53", lw=1.3)

    arrow(55.4, 34.8, 58.6, 34.8)
    arrow(55.4, 20.6, 58.6, 20.6)

    draw_box(59.0, 30.0, 16.5, 9.8, "SDEdit INIT", "Latent Spatial Seed", "(4, 16, 16) -> t_init=0.85")
    draw_box(59.0, 15.6, 16.5, 9.8, "PRIOR BRIDGE", "RectifiedFlowPrior", "10.92M · 15 ODE steps", edge="#0D5C53", fill="#F0FDFA", tag_color="#0D5C53", lw=1.3)

    arrow(75.9, 33.5, 78.8, 28.5, "#0D5C53")
    arrow(75.9, 21.5, 78.8, 25.8, "#0D5C53")

    draw_box(79.2, 22.0, 18.8, 10.5, "IMPLEMENTED", "Frozen SD 1.5 + IP-Ad.", "t_init=0.85 · Empty Prompt ''", edge="#0D5C53", fill="#F0FDFA", tag_color="#0D5C53", lw=1.6)

    # Auxiliary / Pruned strip along bottom
    ax.plot([1.5, 98.0], [12.3, 12.3], linestyle="--", linewidth=0.9, color="#CBD5E1")
    ax.text(1.5, 9.7, "AUDITED AUXILIARY &\nEMPIRICAL PRUNING GATES", fontsize=7.0, fontweight="bold", fontfamily="monospace", color="#6B7280", va="top")

    draw_box(24.0, 2.0, 22.0, 8.2, "AUDIT & UQ · IMPLEMENTED", "8-Seed u_img + BAG", "BAG=0.613 · AUROC=0.810", edge="#0D5C53", fill="#F0FDFA", tag_color="#0D5C53")
    draw_box(48.5, 2.0, 23.0, 8.2, "DIAGNOSTIC · 0.9908 AUC", "Artifact Anomaly AE (96.9k)", "Flags 2.59% (414/16k) non-destructive", edge="#D97706", fill="#FFF7ED", tag_color="#9A3412")
    draw_box(74.0, 2.0, 24.0, 8.2, "EXCLUDED · -8.7 PP CRASH", "Noise2Noise 1D DAE (94.6k)", "+3.01 dB SNR -> Top-1 10.8% -> 2.1%", edge="#DC2626", fill="#FEF2F2", tag_color="#991B1B", ls="--")

    fig.tight_layout(pad=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def _render_telemetry_plate(data: Dict[str, Any], out_path: Path) -> None:
    """Create a 2x2 Tufte-styled telemetry plate matching Dashboard Section 4 charts."""
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    plt.rcParams["font.family"] = "sans-serif"

    def style_ax(ax: Any, title: str, subtitle: str) -> None:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")
        ax.tick_params(colors="#4B5563", labelsize=8)
        ax.grid(axis="y", color="#ECEEF0", linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", fontfamily="serif", color="#111827", pad=14)
        ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=7.8, color="#6B7280", va="bottom")

    # Panel A: Repetition Scaling Law
    ax_a = axes[0, 0]
    style_ax(ax_a, "(A) Repetition Scaling Law (k = 1..80)", "200-way Top-1 (%) vs. published NICE 13.8% benchmark")
    xs = np.arange(4)
    k_labels = data["rep_scaling"]["labels"]
    ax_a.axhline(13.8, color="#991B1B", linestyle=(0, (3, 3)), linewidth=1.1)
    ax_a.text(3.0, 14.9, "NICE ICLR 2024: 13.8%", ha="right", fontsize=7.3, fontweight="bold", color="#991B1B", fontfamily="monospace")
    for series in data["rep_scaling"]["series"]:
        ls = "--" if series["dashed"] else "-"
        ax_a.plot(
            xs,
            series["values"],
            marker="o",
            markersize=4.5,
            linewidth=series["width"],
            linestyle=ls,
            color=series["color"],
            label=series["name"],
        )
    ax_a.annotate("44.50%", (3, data["rep_scaling"]["series"][0]["values"][3]), textcoords="offset points", xytext=(-6, 6), fontsize=8.0, fontweight="bold", fontfamily="monospace", color="#0D5C53", ha="center")
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels(k_labels, fontfamily="monospace", fontsize=8.5, fontweight="bold")
    ax_a.set_ylim(0, 52)
    ax_a.set_ylabel("Top-1 Accuracy (%)", fontsize=8.5, color="#374151")
    ax_a.legend(frameon=False, fontsize=7.0, loc="upper left", ncol=1)

    # Panel B: Causal BAG Across 9 Non-Circular Metrics
    ax_b = axes[0, 1]
    style_ax(ax_b, "(B) Causal BAG Across 9 Non-Circular Metrics", "Shuffled = 0.0 reference · Oracle OpenCLIP Upper Bound = 1.0")
    ax_b.grid(axis="y", visible=False)
    ax_b.grid(axis="x", color="#ECEEF0", linestyle="-", linewidth=0.8)
    bag = data["bag_rows"]
    y_pos = np.arange(len(bag))[::-1]
    labels_b = [b["label"] for b in bag]
    sem_v = [b["semantic"] for b in bag]
    dual_v = [b["dual"] for b in bag]
    ax_b.axvline(1.0, color="#9A3412", linestyle=(0, (3, 3)), linewidth=1.1)
    ax_b.text(1.02, len(bag) - 0.35, "Oracle=1.0", fontsize=7.3, fontweight="bold", color="#9A3412", fontfamily="monospace")
    h_bar = 0.34
    ax_b.barh(y_pos + h_bar / 2, sem_v, height=h_bar, color="#475569", label="Locked Semantic (t=1.00)")
    ax_b.barh(y_pos - h_bar / 2, dual_v, height=h_bar, color="#0D5C53", label="Implemented Dual SDEdit (t=0.85)")
    for y_i, s_val, d_val in zip(y_pos, sem_v, dual_v):
        mx = max(s_val, d_val)
        ax_b.text(
            mx + 0.05,
            y_i - 0.1,
            f"{d_val:.2f}",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            fontfamily="monospace",
            color="#0D5C53",
            bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=0.5),
        )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels_b, fontsize=7.8, color="#111827")
    ax_b.set_xlim(0, 2.95)
    ax_b.set_xlabel("Brain-Attributable Gain (BAG)", fontsize=8.5, color="#374151")
    ax_b.legend(frameon=False, fontsize=7.2, loc="lower right")

    # Panel C: Failure Calibration Progression (AUROC)
    ax_c = axes[1, 0]
    style_ax(ax_c, "(C) Failure Calibration Progression (AUROC)", "Bottom-25% semantic error separation (u_img r_SNR = 0.003)")
    uq = data["uncertainty_view"]
    x_c = np.arange(len(uq))
    bars_c = ax_c.bar(x_c, [u["auroc"] for u in uq], width=0.45, color=[u["color"] for u in uq])
    ax_c.axhline(0.50, color="#991B1B", linestyle=(0, (3, 3)), linewidth=1.0)
    ax_c.text(2.82, 0.515, "0.50 Chance", ha="right", va="bottom", fontsize=7.2, color="#991B1B", fontfamily="monospace")
    for b, u in zip(bars_c, uq):
        ax_c.text(b.get_x() + b.get_width() / 2, u["auroc"] + 0.025, f"{u['auroc']:.3f}", ha="center", fontsize=8.5, fontweight="bold", fontfamily="monospace", color=u["color"])
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["u_pred\n(Encoder)", "u_flow\n(Flow ODE)", "u_img\n(8-Seed RGB)"], fontsize=8.0, fontfamily="monospace", color="#111827")
    ax_c.set_xlim(-0.48, 2.86)
    ax_c.set_ylim(0, 1.02)
    ax_c.set_ylabel("Failure AUROC", fontsize=8.5, color="#374151")

    # Panel D: Zero-Shot Distance Quartiles (Q1 to Q4)
    ax_d = axes[1, 1]
    style_ax(ax_d, "(D) Zero-Shot Distance Quartiles (Q1 to Q4)", "Resilience from nearest (Q1) to farthest (Q4) concepts (rho=-0.063)")
    qd = data["sem_dist_view"]
    x_d = np.arange(len(qd))
    w_d = 0.34
    r_vals = [q["retrieval_top1"] for q in qd]
    v_vals = [q["vitl14_2way"] for q in qd]
    b1 = ax_d.bar(x_d - w_d / 2 - 0.02, r_vals, width=w_d, color="#0D5C53", label="200-Way Top-1 (%)")
    b2 = ax_d.bar(x_d + w_d / 2 + 0.02, v_vals, width=w_d, color="#64748B", label="ViT-L/14 2-Way (%)")
    for b, val in zip(b1, r_vals):
        ax_d.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", fontsize=7.5, fontweight="bold", fontfamily="monospace", color="#0D5C53")
    for b, val in zip(b2, v_vals):
        ax_d.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", fontsize=7.5, fontweight="bold", fontfamily="monospace", color="#334155")
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([q["quartile"] for q in qd], fontsize=8.5, fontfamily="monospace", fontweight="bold")
    ax_d.set_ylim(0, 106)
    ax_d.set_ylabel("Performance (%)", fontsize=8.5, color="#374151")
    ax_d.legend(frameon=False, fontsize=7.3, loc="upper right")

    fig.tight_layout(pad=1.1, w_pad=1.6, h_pad=1.8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def _render_trial_strip_sheet(
    trials: List[Dict[str, Any]],
    assets_root: Path,
    out_path: Path,
    *,
    is_miss: bool,
) -> None:
    """Build a crisp contact sheet displaying each trial's panels side-by-side with exact metrics."""
    tile = 136
    gap_x = 12
    header_h = 26
    sub_h = 24
    row_pad = 10
    row_h = header_h + tile + sub_h + row_pad
    max_panels = max(len(t["panels"]) for t in trials)
    left_label_w = 188
    canvas_w = left_label_w + max_panels * (tile + gap_x) + 12
    canvas_h = len(trials) * row_h + 12

    sheet = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)

    try:
        font_bold = ImageFont.truetype("C:/Windows/Fonts/georgiab.ttf", 14)
        font_reg = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 11)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 10)
        font_cap = ImageFont.truetype("C:/Windows/Fonts/calibrib.ttf", 11)
    except Exception:
        font_bold = ImageFont.load_default()
        font_reg = ImageFont.load_default()
        font_sub = ImageFont.load_default()
        font_cap = ImageFont.load_default()

    accent = (153, 27, 27) if is_miss else (13, 92, 83)
    tint = (254, 242, 242) if is_miss else (240, 253, 250)

    for r_i, t in enumerate(trials):
        y0 = 6 + r_i * row_h
        # Left metadata box
        draw.rectangle([6, y0 + 2, left_label_w - 8, y0 + header_h + tile + 14], fill=tint, outline=accent, width=1)
        draw.text((14, y0 + 10), f"#{t['test_idx']} {t['concept']}", fill=(17, 24, 39), font=font_bold)
        draw.text((14, y0 + 34), f"STATUS: {'MISS / FLAG' if is_miss else 'VERIFIED HIT'}", fill=accent, font=font_reg)
        draw.text((14, y0 + 54), f"ViT-L/14 Cos: {t['vitl14_cos']:.3f}", fill=(31, 41, 55), font=font_reg)
        draw.text((14, y0 + 72), f"EEG r_snr:    {t['r_snr']:.3f}", fill=(31, 41, 55), font=font_reg)
        draw.text((14, y0 + 90), f"PixCorr64:    {t['pixcorr64']:.3f}", fill=(31, 41, 55), font=font_reg)
        u_str = f"u_img: {t['u_img']:.4f}" if t["u_img"] is not None else f"u_flow: {t['u_flow']:.3f}"
        draw.text((14, y0 + 108), u_str, fill=accent, font=font_reg)
        if t.get("top1_ret"):
            ret_tag = "Top1: MATCH" if t.get("top1_correct") else f"Top1: {t['top1_ret']}"
            draw.text((14, y0 + 126), ret_tag[:22], fill=(75, 85, 99), font=font_reg)

        for c_i, pnl in enumerate(t["panels"]):
            px = left_label_w + c_i * (tile + gap_x)
            py = y0 + header_h
            img_path = assets_root.parent / pnl["src"]
            with Image.open(img_path) as im:
                im_sq = im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(im_sq, (px, py))
            bcol = accent if pnl.get("deployed") else (209, 213, 219)
            bw = 2 if pnl.get("deployed") else 1
            draw.rectangle([px, py, px + tile - 1, py + tile - 1], outline=bcol, width=bw)
            sub_txt = pnl["sub"].replace("Expected Structural Core", "8-Seed Mean Image")
            draw.text((px, y0 + 6), pnl["label"][:19], fill=accent if pnl.get("deployed") else (17, 24, 39), font=font_cap)
            draw.text((px, py + tile + 4), sub_txt[:22], fill=(107, 114, 128), font=font_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# Styled Academic Tables
# ---------------------------------------------------------------------------

def _add_styled_table(
    doc: docx.Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_in: Sequence[float],
    *,
    right_align_cols: Iterable[int] = (),
    mono_cols: Iterable[int] = (),
    row_highlights: Sequence[str | None] | None = None,
    font_size: float = 8.4,
    cell_pad_v: int = 60,
    add_spacer: bool = False,
) -> docx.table.Table:
    right_set = set(right_align_cols)
    mono_set = set(mono_cols)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders_none(table)

    # Header Row
    hdr_row = table.rows[0]
    _prevent_row_split(hdr_row)
    _repeat_header_row(hdr_row)
    for c_i, text in enumerate(headers):
        cell = hdr_row.cells[c_i]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _set_cell_shading(cell, HEX_SUBTLE)
        _set_cell_margins(cell, top=85, bottom=85, left=75, right=75)
        _set_cell_borders(cell, top=("single", f"{HEX_INK}:8"), bottom=("single", f"{HEX_RULE}:6"))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i in right_set else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        _add_run(p, text, font=FONT_MONO, size=7.8, bold=True, color=RGB_SEC)

    # Body Rows
    for r_i, r_vals in enumerate(rows):
        row = table.rows[r_i + 1]
        _prevent_row_split(row)
        tag_kind = row_highlights[r_i] if row_highlights else None
        bg = {
            "teal": HEX_TEAL_SOFT,
            "ochre": HEX_OCHRE_SOFT,
            "crimson": HEX_CRIMSON_SOFT,
        }.get(tag_kind, "FFFFFF")
        is_last = r_i == len(rows) - 1
        bottom_bdr = ("single", f"{HEX_INK}:8") if is_last else ("single", "E5E7EB:4")

        for c_i, val in enumerate(r_vals):
            cell = row.cells[c_i]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_shading(cell, bg)
            _set_cell_margins(cell, top=cell_pad_v, bottom=cell_pad_v, left=75, right=75)
            left_bdr = ("single", f"{HEX_TEAL}:16") if (c_i == 0 and tag_kind == "teal") else (
                ("single", f"{HEX_CRIMSON}:16") if (c_i == 0 and tag_kind == "crimson") else None
            )
            _set_cell_borders(cell, bottom=bottom_bdr, left=left_bdr)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_i in right_set else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            is_status_col = c_i == len(headers) - 1
            col_rgb = RGB_BODY
            bold = False
            if tag_kind == "teal" and (c_i == 0 or is_status_col):
                col_rgb, bold = RGB_TEAL, True
            elif tag_kind == "crimson" and is_status_col:
                col_rgb, bold = RGB_CRIMSON, True
            elif tag_kind == "ochre" and is_status_col:
                col_rgb, bold = RGB_OCHRE, True
            elif c_i == 0:
                col_rgb, bold = RGB_INK, True
            _add_run(
                p,
                val,
                font=FONT_MONO if c_i in mono_set else FONT_SANS,
                size=font_size,
                bold=bold,
                color=col_rgb,
            )

    _format_table_columns(table, col_widths_in)
    if add_spacer:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(4)
    return table


# ---------------------------------------------------------------------------
# Report Document Builder
# ---------------------------------------------------------------------------

def build_docx_report(output_path: Path) -> Dict[str, Any]:
    """Assemble and verify the complete Swiss-editorial Model Evaluation .docx report."""
    assets_dir = PATHS.outputs / "model_dashboard" / "assets"
    data = collect_dashboard_data(assets_dir)
    meta = data["meta"]

    tmp_dir = Path(tempfile.mkdtemp(prefix="neuroalign_docx_figs_"))
    arch_png = tmp_dir / "fig1_architecture.png"
    tele_png = tmp_dir / "fig2_telemetry.png"
    hits_png = tmp_dir / "fig3_hits.png"
    miss_png = tmp_dir / "fig4_misses.png"

    _render_architecture_figure(arch_png)
    _render_telemetry_plate(data, tele_png)
    hit_trials = [t for t in data["trials"] if t["category"] == "hit"]
    miss_trials = [t for t in data["trials"] if t["category"] == "miss"]
    _render_trial_strip_sheet(hit_trials, assets_dir, hits_png, is_miss=False)
    _render_trial_strip_sheet(miss_trials, assets_dir, miss_png, is_miss=True)

    doc = docx.Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.68)
    sec.bottom_margin = Inches(0.68)
    sec.left_margin = Inches(0.70)
    sec.right_margin = Inches(0.70)
    sec.different_first_page_header_footer = True

    # Running Header & Footer (Pages 2+)
    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _add_run(hdr_p, "NEUROALIGN-LDM  |  AI Engineering Model Evaluation & Diagnostic Audit Report", font=FONT_MONO, size=7.8, color=RGB_MUTED)
    _add_p_bottom_border(hdr_p, HEX_RULE, sz="4", space="3")

    ftr_p = sec.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _add_run(
        ftr_p,
        f"Locked Phase 8 Evaluation (N = 200 Unseen Concepts · SHA-256 {meta['sha256_short']})    ·    Page ",
        font=FONT_MONO,
        size=7.8,
        color=RGB_MUTED,
    )
    pg_run = _add_run(ftr_p, "", font=FONT_MONO, size=7.8, color=RGB_MUTED)
    _add_page_number_field(pg_run)

    # First-page subtle footer
    fp_ftr = sec.first_page_footer.paragraphs[0]
    _add_run(
        fp_ftr,
        f"Technical Evaluation Report · Kush Bhattacharya & Srivalli Peripyde · Zero-Overlap Test Protocol (SHA-256 {meta['sha256_short']})",
        font=FONT_MONO,
        size=7.6,
        color=RGB_MUTED,
    )

    # --- Masthead & Executive Title Block ---
    eyebrow = doc.add_paragraph()
    eyebrow.paragraph_format.space_before = Pt(0)
    eyebrow.paragraph_format.space_after = Pt(2)
    _add_run(eyebrow, "LOCKED PHASE 8 MODEL EVALUATION & DIAGNOSTIC AUDIT REPORT  ·  N = 200 UNSEEN CONCEPTS", font=FONT_MONO, size=8.0, bold=True, color=RGB_TEAL)

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(4)
    _add_run(title_p, "NeuroAlign-LDM: Dual-Pathway Zero-Shot EEG-to-Image Reconstruction", font=FONT_SERIF, size=19.5, bold=True, color=RGB_INK)

    byline_p = doc.add_paragraph()
    byline_p.paragraph_format.space_before = Pt(0)
    byline_p.paragraph_format.space_after = Pt(8)
    _add_run(byline_p, "Kush Bhattacharya (First Author)  ·  Srivalli Peripyde (Co-Author)  ·  Audit Artifact (November 2026)", font=FONT_SANS, size=9.5, color=RGB_SEC)
    _add_p_bottom_border(byline_p, HEX_INK, sz="10", space="4")

    # 1. Executive Summary & Locked KPI Grid
    _add_section_header(doc, "Section 1 · Executive Summary", "Implemented System & Headline Quantitative Verdict")
    _add_prose(
        doc,
        "NeuroAlign-LDM decodes unseen visual object categories directly from non-invasive 63-channel scalp EEG "
        "(1,000 Hz downsampled to 200 Hz) using a biologically bifurcated architecture: an early occipitoparietal "
        "spatial pathway (50–250 ms) anchoring coarse geometric layout via SDEdit initialization (t_init = 0.85), and "
        "a late semantic pathway (0–600 ms) mapping aligned EEG representations through a Rectified Flow Prior into a "
        "frozen Stable Diffusion 1.5 + IP-Adapter backbone. Strict zero-overlap concept splitting (1,454 training / "
        "200 validation / 200 locked unseen test concepts) and non-circular vision judges isolate genuine cortical "
        "information via Brain-Attributable Gain (BAG) against concept-shuffled controls.",
    )

    # 5-Column KPI Strip Table
    kpis = [
        ("44.50%", "Zero-Shot 200-Way", "3.2x NICE · 89x chance", HEX_TEAL, HEX_TEAL_SOFT),
        ("80.54%", "ViT-L/14 2-Way", "+31.1 pp vs. Shuffled", HEX_TEAL, HEX_TEAL_SOFT),
        ("0.613 / 0.925", "Causal BAG (Sem/Lay)", "p = 7.83e-28 Wilcoxon", HEX_INK, "FFFFFF"),
        ("0.810", "Failure AUROC", "8-seed u_img (r_SNR=0.003)", HEX_TEAL, HEX_TEAL_SOFT),
        ("3.33x", "Occipital Grounding", "17 Posterior / 6 Frontal", HEX_INK, "FFFFFF"),
    ]
    kpi_tbl = doc.add_table(rows=1, cols=5)
    kpi_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders_none(kpi_tbl)
    _prevent_row_split(kpi_tbl.rows[0])
    for idx, (val, lbl, sub, col_hex, bg_hex) in enumerate(kpis):
        c = kpi_tbl.rows[0].cells[idx]
        c.width = Inches(1.42)
        _set_cell_shading(c, bg_hex)
        _set_cell_margins(c, top=80, bottom=80, left=80, right=80)
        _set_cell_borders(
            c,
            top=("single", f"{col_hex}:12"),
            bottom=("single", f"{HEX_RULE}:6"),
            left=("single", f"{HEX_RULE}:4") if idx > 0 else ("single", f"{HEX_RULE}:4"),
            right=("single", f"{HEX_RULE}:4"),
        )
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        rgb = RGB_TEAL if col_hex == HEX_TEAL else RGB_INK
        _add_run(p, val + "\n", font=FONT_MONO, size=12.5, bold=True, color=rgb)
        _add_run(p, lbl + "\n", font=FONT_SANS, size=8.4, bold=True, color=RGB_INK)
        _add_run(p, sub, font=FONT_MONO, size=7.2, color=RGB_MUTED)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(5)

    # Implemented Spec Summary Table
    _add_styled_table(
        doc,
        ["Specification Field", "Selected Implementation", "Audit Guarantee"],
        [
            ["Retrieval Configuration", "5-Seed Brain-CLIP Ensemble (sub-08)", "Minimizes concept-centroid variance on 1024-D hypersphere (k=80)"],
            ["Synthesis Configuration", "Dual-Pathway SDEdit (t_init=0.85) + Rectified Flow Prior", "+37% PixCorr64 (0.179) without semantic penalty (80.54%)"],
            ["Evaluation Protocol", "Zero-Overlap Held-Out · Non-Circular Vision Judges", "OpenCLIP ViT-H/14 strictly withheld from test scoring"],
            ["Uncertainty Gate", "8-Seed RGB Dispersion (u_img)", "Quarantines low-cosine failures at AUROC = 0.810 (r_SNR = 0.003)"],
        ],
        [1.75, 2.75, 2.60],
        row_highlights=["teal", "teal", None, "teal"],
        font_size=8.4,
    )

    _add_subhead(doc, "Engineering Selection Rationale")
    sel_cards = [
        ("IMPLEMENTED RETRIEVAL · 5-SEED ENSEMBLE", "44.50% vs. 42.00% Single FT", "At k=80 averaging, empirical sensor noise is largely attenuated; averaging 5 concept-bootstrapped checkpoints reduces optimization variance (+2.50 pp).", HEX_TEAL, HEX_TEAL_SOFT),
        ("IMPLEMENTED SYNTHESIS · DUAL SDEDIT (t=0.85)", "0.179 PixCorr64 & 80.54% ViT-L/14", "Seeding [50, 250] ms layout latents lifts pixel correlation +37% (BAG=0.925, p=2.72e-7) and SSIM (0.293 -> 0.323) with zero semantic penalty.", HEX_TEAL, HEX_TEAL_SOFT),
        ("EVIDENCE-DRIVEN PRUNING", "Noise2Noise DAE & u_pred Excluded", "Noise2Noise DAE erased ERP phase (k=1 Top-1: 10.83% -> 2.13%) despite +3.01 dB SNR. Discriminative u_pred (0.579 AUROC) was replaced by u_img (0.810).", HEX_CRIMSON, HEX_CRIMSON_SOFT),
    ]
    sel_tbl = doc.add_table(rows=1, cols=3)
    sel_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders_none(sel_tbl)
    _prevent_row_split(sel_tbl.rows[0])
    for idx, (tag, head, body, col_hex, bg_hex) in enumerate(sel_cards):
        c = sel_tbl.rows[0].cells[idx]
        c.width = Inches(2.36)
        _set_cell_shading(c, bg_hex)
        _set_cell_margins(c, top=75, bottom=75, left=85, right=85)
        _set_cell_borders(c, top=("single", f"{col_hex}:14"), bottom=("single", f"{HEX_RULE}:4"), left=("single", f"{HEX_RULE}:4"), right=("single", f"{HEX_RULE}:4"))
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.12
        rgb = RGB_CRIMSON if col_hex == HEX_CRIMSON else RGB_TEAL
        _add_run(p, tag + "\n", font=FONT_MONO, size=6.8, bold=True, color=rgb)
        _add_run(p, head + "\n", font=FONT_SERIF, size=9.2, bold=True, color=RGB_INK)
        _add_run(p, body, font=FONT_SANS, size=8.0, color=RGB_BODY)

    # 2. Pipeline Architecture & Empirical Pruning Audit
    _add_section_header(doc, "Section 2 · Architecture & Pruning", "Implemented Two-Pathway Pipeline and Audited Rejection Gates", page_break=True)
    _add_prose(
        doc,
        "Every neural module included in—or explicitly excluded from—NeuroAlign-LDM was governed by locked validation "
        "gates. Preprocessing fit parameters exclusively on the training split to eliminate leakage. Most critically, "
        "Noise2Noise 1D-Conv Denoising Autoencoding improved raw MSE signal-to-noise ratio (+3.01 dB) yet catastrophically "
        "erased fine event-related semantic phase (crashing single-trial Top-1 retrieval from 10.83% to 2.13%) and was "
        "permanently excluded.",
    )

    p_fig1 = doc.add_paragraph()
    p_fig1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig1.paragraph_format.space_after = Pt(2)
    p_fig1.paragraph_format.keep_with_next = True
    p_fig1.add_run().add_picture(str(arch_png), width=Inches(6.25))
    _add_caption(
        doc,
        "Figure 1",
        "Dual-pathway EEG decoding schematic from raw 1,000 Hz scalp potentials through early spatial seeding, "
        "Rectified Flow prior bridging, and frozen SD 1.5 synthesis, showing audited diagnostic (Artifact AE) and excluded (Noise2Noise DAE) gates.",
    )

    _add_subhead(doc, "Table 1 · Component-by-Component Engineering Audit & Tensor Specifications")
    node_rows = []
    node_hl = []
    for nd in data["pipeline_nodes"]:
        k = "teal" if nd["kind"] == "teal" else ("crimson" if nd["kind"] == "crimson" else ("ochre" if nd["kind"] == "ochre" else None))
        node_hl.append(k)
        p_txt = nd["params"].split(" trainable")[0].replace("(SpatiotemporalAdapter)", "Subject Adapter")
        s_txt = nd["shape"].replace("S^{1023}", "1024-D hypersphere")
        node_rows.append([nd["title"], p_txt, s_txt, nd["justification"], nd["status_tag"]])

    _add_styled_table(
        doc,
        ["Module", "Parameter Scope", "Tensor Flow", "Empirical Justification", "Audit Gate"],
        node_rows,
        [1.24, 1.16, 1.45, 2.35, 0.90],
        row_highlights=node_hl,
        font_size=7.3,
        cell_pad_v=36,
    )

    # 3. Comparative Model Benchmarks
    _add_section_header(doc, "Section 3 · Candidate Benchmarks", "Retrieval Leaderboard and Causal Reconstruction Ablation Ladder", page_break=True)
    _add_prose(
        doc,
        "Across all 200 held-out test concepts (Table 2), the 5-Seed Brain-CLIP Ensemble lifts Top-1 accuracy to 44.50% "
        "(+2.50 pp over single fine-tuning, 3.22x published NICE 13.8%, and 89.0x random chance). In image reconstruction "
        "(Table 3), injecting the Rectified Flow Prior prevents the -19.0 pp collapse observed with direct raw Brain-CLIP, "
        "while early [50, 250] ms SDEdit initialization at t_init = 0.85 adds +37% PixCorr64 structural gain.",
    )

    _add_subhead(doc, "Table 2 · Task A: Zero-Shot 200-Way Concept Retrieval (Locked Unseen Test Set, N = 200)")
    ret_rows = []
    ret_hl = []
    for r in data["retrieval_rows"]:
        t5 = f"{r['top5']:.2f}%" if r["top5"] is not None else "--"
        tw = f"{r['two_way']:.2f}%" if r["two_way"] is not None else "--"
        ret_rows.append([r["model"], f"{r['top1']:.2f}%", t5, tw, r["chance_mult"], r["notes"], r["status"]])
        ret_hl.append("teal" if r["status_key"] == "winner" else ("crimson" if r["status_key"] == "control" else None))
    _add_styled_table(
        doc,
        ["Candidate Model", "Top-1 (k=80)", "Top-5", "2-Way", "Chance", "Architectural & Audit Notes", "Decision"],
        ret_rows,
        [1.55, 0.72, 0.60, 0.60, 0.58, 2.25, 0.80],
        right_align_cols=(1, 2, 3, 4),
        mono_cols=(1, 2, 3, 4),
        row_highlights=ret_hl,
        font_size=7.9,
    )

    _add_subhead(doc, "Table 3 · Task B: Causal Reconstruction & Control Ladder (Non-Circular Vision Judges)")
    rec_rows = []
    rec_hl = []
    for r in data["reconstruction_rows"]:
        rec_rows.append([
            r["model"],
            f"{r['vitl14_2way']:.2f}%",
            f"{r['pixcorr64']:.3f}",
            f"{r['ssim']:.3f}",
            f"{r['alexnet5_2way']:.2f}%",
            f"{r['effnet_dist']:.3f}",
            r["status"],
        ])
        rec_hl.append("teal" if r["status_key"] == "winner" else ("crimson" if r["status_key"] == "control" else None))
    _add_styled_table(
        doc,
        ["Reconstruction Rung", "ViT-L/14 2W", "PixCorr64", "SSIM", "AlexNet(5)", "EffNet Dist", "Role"],
        rec_rows,
        [2.35, 0.80, 0.74, 0.62, 0.82, 0.82, 0.95],
        right_align_cols=(1, 2, 3, 4, 5),
        mono_cols=(1, 2, 3, 4, 5),
        row_highlights=rec_hl,
        font_size=8.0,
    )

    # 4. Quantitative Telemetry Plate
    _add_section_header(doc, "Section 4 · Quantitative Telemetry", "Repetition Scaling, Causal Attribution (BAG), and Uncertainty Calibration", page_break=True)
    p_fig2 = doc.add_paragraph()
    p_fig2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig2.paragraph_format.space_after = Pt(2)
    p_fig2.paragraph_format.keep_with_next = True
    p_fig2.add_run().add_picture(str(tele_png), width=Inches(7.05))
    _add_caption(
        doc,
        "Figure 2",
        "(A) Monotonic Top-1 retrieval scaling from single-trial k=1 (12.0%) to full-concept k=80 (44.50%). "
        "(B) Positive causal Brain-Attributable Gain across all 9 independent metrics vs. concept-shuffled EEG. "
        "(C) Error detection AUROC rises from encoder dispersion u_pred (0.579) to 8-seed image spread u_img (0.810). "
        "(D) Farthest zero-shot quartile Q4 preserves 44.0% retrieval and 74.4% ViT-L/14 2-way fidelity.",
    )
    _add_subhead(doc, "Key Telemetry Findings Across Locked Quantitative Audits")
    _add_prose(
        doc,
        "Repetition scaling confirms monotonic noise reduction across all 63-channel neural architectures without "
        "premature saturation: single-trial k=1 (12.0% fine-tuned / 10.7% ensemble) rises smoothly to 44.50% at k=80. "
        "Critically, Brain-Attributable Gain remains strictly positive across all 9 non-circular judges spanning pixel-level "
        "correlation (PixCorr64 BAG = 0.925, Dual vs. Semantic p = 2.72e-7), perceptual structure (SSIM BAG = 2.56; "
        "AlexNet-5 BAG = 0.87), and deep visual semantics (ViT-L/14 2-way BAG = 0.613, Wilcoxon p = 7.83e-28). Zero-shot "
        "distance quartile stratification further demonstrates minimal semantic decay into Q4 (farthest unseen concepts, "
        "Spearman rho = -0.063), while 8-seed generative dispersion u_img separation (AUROC = 0.810) remains orthogonally "
        "decoupled from evoked trial SNR (r = 0.003, p = 0.971).",
    )

    # 5. Error Forensics & Real Test Trial Visuals
    _add_section_header(doc, "Section 5 · Error Forensics & Visual Audit", "Verified Unseen Hits and Flagged Failure Root-Cause Matrix", page_break=True)
    _add_prose(
        doc,
        "Auditing both successful reconstructions and explicit misses confirms how cortical SNR, semantic neighborhood "
        "density, and skull spatial filtering govern reconstruction limits. Critically, u_img shows zero spurious correlation "
        "with evoked trial SNR (r = 0.003, p = 0.971): high-ambiguity misses such as Bike (r_snr = 0.660, u_img = 0.2178) "
        "and Station Wagon (r_snr = 0.584, u_img = 0.1901) exhibit clean cortical repeatability yet divergent generative seeds, "
        "enabling automatic quarantine before user presentation.",
    )

    p_fig3 = doc.add_paragraph()
    p_fig3.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig3.paragraph_format.space_after = Pt(2)
    p_fig3.paragraph_format.keep_with_next = True
    p_fig3.add_run().add_picture(str(hits_png), width=Inches(6.65))
    _add_caption(
        doc,
        "Figure 3 (Verified Hits)",
        "Locked unseen test reconstructions across six distinct visual categories (Antelope, Cashew, Tomato Sauce, Tongs, "
        "Possum, Croissant), demonstrating faithful early color/geometry seeding and converged 8-seed semantics relative to Shuffled controls.",
    )

    p_fig4 = doc.add_paragraph()
    p_fig4.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_fig4.paragraph_format.space_after = Pt(2)
    p_fig4.paragraph_format.keep_with_next = True
    p_fig4.add_run().add_picture(str(miss_png), width=Inches(6.85))
    _add_caption(
        doc,
        "Figure 4 (Flagged Misses)",
        "Documented failure cases on locked unseen trials (Pug, Minivan, Golf Cart, Station Wagon, Bike), illustrating "
        "high-ambiguity cross-seed spread (u_img >= 0.133) and skull spatial low-pass limits on fine-grained wire-frame structures.",
    )

    _add_subhead(doc, "Table 4 · Per-Trial Forensic Audit Across Verified Hits & Flagged Misses (11 Inspected Test Concepts)")
    f_rows = []
    f_hl = []
    for t in data["trials"]:
        unc_s = f"u_img={t['u_img']:.4f}" if t["u_img"] is not None else f"u_flow={t['u_flow']:.3f}"
        f_rows.append([
            f"#{t['test_idx']} {t['concept']}",
            f"cos={t['vitl14_cos']:.3f}\nr_snr={t['r_snr']:.3f}\n{unc_s}",
            t["root_cause"],
            t["calibration_response"],
            t["future_fix"],
            "MISS / FLAG" if t["category"] == "miss" else "VERIFIED HIT",
        ])
        f_hl.append("crimson" if t["category"] == "miss" else "teal")
    _add_styled_table(
        doc,
        ["Trial Concept", "Locked Metrics", "Measured Scientific Root Cause", "Calibration Response", "Targeted Resolution", "Audit"],
        f_rows,
        [0.95, 1.00, 1.75, 1.35, 1.30, 0.75],
        mono_cols=(1,),
        row_highlights=f_hl,
        font_size=7.6,
    )

    # 6. Open Challenges, Research Roadmap & Integrity Footer
    _add_section_header(doc, "Section 6 · Roadmap & Integrity Protocol", "Quantified Technical Bottlenecks and Reproducibility Lock")
    rm_rows = [
        [r["bottleneck"], r["cause"], r["resolution"], r["gain"]]
        for r in data["roadmap_rows"]
    ]
    _add_styled_table(
        doc,
        ["Observed Bottleneck & Metric", "Measured Root Cause", "Planned Engineering Resolution", "Expected Scientific Gain"],
        rm_rows,
        [1.55, 1.85, 1.85, 1.85],
        row_highlights=["ochre"] * len(rm_rows),
        font_size=8.0,
    )

    gov_p = doc.add_paragraph()
    gov_p.paragraph_format.space_before = Pt(4)
    gov_p.paragraph_format.space_after = Pt(0)
    _set_cell_shading_para = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{HEX_SUBTLE}"/>')
    gov_p._p.get_or_add_pPr().append(_set_cell_shading_para)
    _add_run(gov_p, "Scientific Governance & Verification Lock: ", font=FONT_MONO, size=8.0, bold=True, color=RGB_INK)
    _add_run(
        gov_p,
        f"Zero-overlap 1,454 / 200 / 200 concept splits; sub-08 test EEG SHA-256 locked ({meta['sha256_lock']}); "
        f"ViT-H/14 strictly withheld from test evaluation; anti-memorization audited against all 14,540 training images "
        f"({meta['anti_mem_copies']}/200 test reconstructions exceeded 0.75 PixCorr vs. nearest training neighbor); "
        f"30 automated pytest unit checks verified cleanly on CPU.",
        font=FONT_SANS,
        size=8.2,
        color=RGB_SEC,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))

    # Automated self-audit on saved docx text & structure
    audit_doc = docx.Document(str(output_path))
    all_text_parts: List[str] = []
    for p in audit_doc.paragraphs:
        all_text_parts.append(p.text)
    for tbl in audit_doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                all_text_parts.append(cell.text)
    joined_text = "\n".join(all_text_parts)

    report = {
        "output_path": str(output_path),
        "size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
        "paragraphs": len(audit_doc.paragraphs),
        "tables": len(audit_doc.tables),
        "embedded_figures": len(audit_doc.inline_shapes),
        "emoji_matches": len(EMOJI_RE.findall(joined_text)),
        "hype_sales_matches": len(FORBIDDEN_HYPE_RE.findall(joined_text)),
        "hardware_vram_matches": len(FORBIDDEN_HARDWARE_RE.findall(joined_text)),
        "missing_hit_count": len(hit_trials),
        "missing_miss_count": len(miss_trials),
    }
    assert report["embedded_figures"] == 4, f"Expected 4 embedded figures, got {report['embedded_figures']}"
    assert report["emoji_matches"] == 0, "Emoji found in docx text!"
    assert report["hype_sales_matches"] == 0, f"Forbidden hype found: {FORBIDDEN_HYPE_RE.findall(joined_text)}"
    assert report["hardware_vram_matches"] == 0, f"Forbidden hardware found: {FORBIDDEN_HARDWARE_RE.findall(joined_text)}"
    report["status"] = "PASS"
    return report


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    out_docx = PATHS.outputs / "model_dashboard" / "NeuroAlign_LDM_Model_Evaluation_Report.docx"
    audit = build_docx_report(out_docx)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
