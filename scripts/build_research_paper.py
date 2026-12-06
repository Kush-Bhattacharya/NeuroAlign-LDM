"""Compile upgraded NeuroAlign-LDM Working Paper into .tex, .bib, .pdf, .docx, .md, and paper_verification.md."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor as DocxRGB
from PIL import Image
from pypdf import PdfReader

from scripts.paper_content_part1 import build_part1_blocks
from scripts.paper_content_part2 import build_part2_blocks
from scripts.paper_equations import EQUATION_REGISTRY, render_all_equations
from scripts.paper_references import (
    CITE_TAG_RE,
    REF_TAG_RE,
    REFS_BY_KEY,
    REFS_LIST,
    SELF_CITATION_APA,
    SELF_CITATION_BIBTEX,
    format_plain_reference,
    write_bibtex,
)
from src.utils.paths import PATHS

PAPER_DIR = PATHS.outputs / "research_paper"
PAPER_TITLE = (
    "NeuroAlign-LDM: Decoding Unseen Visual Concepts from 63-Channel Scalp EEG "
    "with Causal Controls and Calibrated Uncertainty"
)
RUNNING_HEADER = "NeuroAlign-LDM \u00b7 Working Paper"
WORKING_BANNER = "Working Paper \u00b7 Preprint (November 2026)"
AUTHORS_HEADER = "Kush Bhattacharya\u00b9\u207a*  \u00b7  Srivalli Peripyde\u00b9"
AFFILIATION_NOTE = (
    "\u00b9 Independent Neural Engineering & Machine Learning Research Group [Editable Institutional Affiliation]. "
    "*Corresponding Author: kush.bhattacharya@example.edu (Editable Email Placeholder)."
)
EXPECTED_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"

RICH_TOKEN_RE = re.compile(
    r"(\[(?:citep?|citet|cite):[a-zA-Z0-9_,]+\]|\[ref:[a-zA-Z0-9_]+\]|\^\{[^}]+\}|_\{[^}]+\})"
)


def _find_edge_binary() -> str:
    for candidate in (
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\EdgeCore\158.0.4370.45\msedge.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise RuntimeError("Microsoft Edge headless binary not found for HTML->PDF print compilation.")


def _fit_inches(img_path: Path, max_w: float, max_h: float) -> Tuple[float, float]:
    with Image.open(img_path) as im:
        w, h = im.size
    asp = float(w) / max(float(h), 1.0)
    w_in = max_w
    h_in = w_in / asp
    if h_in > max_h:
        h_in = max_h
        w_in = h_in * asp
    return w_in, h_in


def _compact_pdf_image(img_path: Path, cache_dir: Path) -> Path:
    """Convert large (>400 KB) figure PNGs to crisp q=92 RGB JPEG inside cache_dir for portable PDF size."""
    if img_path.stat().st_size < 400_000:
        return img_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_jpg = cache_dir / f"{img_path.stem}_{abs(hash(str(img_path))) % 100000}.jpg"
    if not out_jpg.is_file():
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.width > 1800:
                nh = max(1, int(round(rgb.height * (1800.0 / rgb.width))))
                rgb = rgb.resize((1800, nh), Image.BICUBIC)
            rgb.save(out_jpg, format="JPEG", quality=92, optimize=True)
    return out_jpg


def _build_ref_index(blocks: List[Dict[str, Any]]) -> Tuple[Dict[str, str], Dict[str, int]]:
    """Assign deterministic display labels for every section, figure, table, equation, and algorithm."""
    labels: Dict[str, str] = {}
    eq_map: Dict[str, int] = {eq_id: num for num, eq_id, _, _ in EQUATION_REGISTRY}
    for eq_id, num in eq_map.items():
        labels[eq_id] = f"Equation ({num})"

    sec_n = 0
    sub_n = 0
    subsub_n = 0
    app_idx = 0
    fig_idx = 0
    tbl_idx = 0
    in_app = False

    for b in blocks:
        tp = b["type"]
        bid = b.get("id", "")
        if tp == "h1":
            txt = b["text"]
            if txt.startswith("Appendix "):
                in_app = True
                app_letter = txt.split(":")[0].replace("Appendix ", "").strip()
                if bid:
                    labels[bid] = f"Appendix {app_letter}"
                app_idx += 1
            elif bid and re.match(r"^\d+\.", txt):
                sec_n = int(txt.split(".")[0])
                sub_n = 0
                labels[bid] = f"Section {sec_n}"
            elif bid:
                labels[bid] = txt
        elif tp == "h2":
            m = re.match(r"^(\d+\.\d+)", b["text"])
            if m and bid:
                labels[bid] = f"Section {m.group(1)}"
        elif tp == "h3":
            m = re.match(r"^(\d+\.\d+\.\d+)", b["text"])
            if m and bid:
                labels[bid] = f"Section {m.group(1)}"
        elif tp == "fig":
            fig_idx += 1
            if bid:
                labels[bid] = f"Figure {fig_idx}"
        elif tp == "table":
            tbl_idx += 1
            if bid:
                labels[bid] = f"Table {tbl_idx}"
        elif tp == "algorithm":
            if bid:
                labels[bid] = f"Algorithm {b['num']}"

    # Extra semantic alias labels used inside bullets/prose
    if "sec_contrib" in labels:
        labels.setdefault("sec_contrib_list", labels["sec_contrib"])
    if "sec_four_laws" in labels:
        labels.setdefault("sec_four_laws_list", labels["sec_four_laws"])
    return labels, eq_map


def _tokenize(text: str) -> List[Tuple[str, str]]:
    """Split text cleanly into `(kind, value)` tokens without mangling nested tags."""
    out: List[Tuple[str, str]] = []
    pos = 0
    for m in RICH_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append(("plain", text[pos:m.start()]))
        tok = m.group(0)
        if tok.startswith("[citet:"):
            out.append(("citet", tok[7:-1]))
        elif tok.startswith("[cite:") or tok.startswith("[citep:"):
            inner = tok.split(":", 1)[1][:-1]
            out.append(("cite", inner))
        elif tok.startswith("[ref:"):
            out.append(("ref", tok[5:-1]))
        elif tok.startswith("^{"):
            out.append(("sup", tok[2:-1]))
        else:
            out.append(("sub", tok[2:-1]))
        pos = m.end()
    if pos < len(text):
        out.append(("plain", text[pos:]))
    return out


def _escape_tex_plain(val: str) -> str:
    t = val.replace("\\", "\\textbackslash{}")
    for ch, rep in [("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_")]:
        t = t.replace(ch, rep)
    for u, lx in [
        ("μ", r"\(\mu\)"), ("µ", r"\(\mu\)"), ("Σ", r"\(\Sigma\)"), ("τ", r"\(\tau\)"),
        ("λ", r"\(\lambda\)"), ("ρ", r"\(\rho\)"), ("α", r"\(\alpha\)"), ("ε", r"\(\epsilon\)"),
        ("θ", r"\(\theta\)"), ("σ", r"\(\sigma\)"), ("φ", r"\(\phi\)"), ("±", r"\(\pm\)"),
        ("×", r"\(\times\)"), ("≤", r"\(\le\)"), ("≥", r"\(\ge\)"), ("≈", r"\(\approx\)"),
        ("≠", r"\(\neq\)"), ("→", r"\(\rightarrow\)"), ("<-", r"\(\leftarrow\)"),
        ("-> ", r"\(\rightarrow\) "), ("->", r"\(\rightarrow\)"),
        ("↑", r"\(\uparrow\)"), ("↓", r"\(\downarrow\)"),
        ("–", "--"), ("—", "---"), ("·", r"\(\cdot\)"),
    ]:
        t = t.replace(u, lx)
    return t


def _to_tex(text: str) -> str:
    buf: List[str] = []
    for kind, val in _tokenize(text):
        if kind == "plain":
            buf.append(_escape_tex_plain(val))
        elif kind == "sup":
            buf.append(f"$^{{{val}}}$")
        elif kind == "sub":
            buf.append(f"$_{{{val}}}$")
        elif kind == "citet":
            keys = ",".join(k.strip() for k in val.split(",") if k.strip())
            buf.append(rf"\citet{{{keys}}}")
        elif kind == "cite":
            keys = ",".join(k.strip() for k in val.split(",") if k.strip())
            buf.append(rf"\citep{{{keys}}}")
        elif kind == "ref":
            buf.append(rf"\Cref{{{val}}}")
    return "".join(buf)


def _to_html_rich(text: str, ref_labels: Dict[str, str]) -> str:
    buf: List[str] = []
    for kind, val in _tokenize(text):
        if kind == "plain":
            esc = (
                html.escape(val, quote=False)
                .replace("-&gt;", "&rarr;")
                .replace("&lt;-", "&larr;")
                .replace("--", "&ndash;")
            )
            buf.append(esc)
        elif kind == "sup":
            buf.append(f"<sup>{html.escape(val, quote=False)}</sup>")
        elif kind == "sub":
            buf.append(f"<sub>{html.escape(val, quote=False)}</sub>")
        elif kind == "citet":
            k = val.split(",")[0].strip()
            r = REFS_BY_KEY[k]
            buf.append(f'<a class="cite-link" href="#ref-{k}">{html.escape(r["short"])} ({r["year"]})</a>')
        elif kind == "cite":
            links = []
            for k in [x.strip() for x in val.split(",") if x.strip()]:
                r = REFS_BY_KEY[k]
                links.append(f'<a class="cite-link" href="#ref-{k}">{html.escape(r["short"])}, {r["year"]}</a>')
            buf.append("(" + "; ".join(links) + ")")
        elif kind == "ref":
            lbl = ref_labels[val]
            buf.append(f'<a class="xref-link" href="#{val}">{html.escape(lbl)}</a>')
    return "".join(buf)


def _to_plain_tokens(text: str, ref_labels: Dict[str, str]) -> List[Tuple[str, str]]:
    """Resolve citations & cross-refs while keeping `sup`/`sub` spans cleanly for DOCX/Markdown."""
    out: List[Tuple[str, str]] = []
    for kind, val in _tokenize(text):
        if kind == "plain":
            out.append(("plain", val.replace("->", "\u2192").replace("<-", "\u2190")))
        elif kind in ("sup", "sub"):
            out.append((kind, val))
        elif kind == "citet":
            k = val.split(",")[0].strip()
            r = REFS_BY_KEY[k]
            out.append(("plain", f"{r['short']} ({r['year']})"))
        elif kind == "cite":
            parts = [f"{REFS_BY_KEY[k.strip()]['short']}, {REFS_BY_KEY[k.strip()]['year']}" for k in val.split(",") if k.strip()]
            out.append(("plain", "(" + "; ".join(parts) + ")"))
        elif kind == "ref":
            out.append(("plain", ref_labels[val]))
    return out


def _to_md_text(text: str, ref_labels: Dict[str, str]) -> str:
    return "".join(val if kind == "plain" else f"{'^' if kind == 'sup' else '_'}{val}" for kind, val in _to_plain_tokens(text, ref_labels))


# ===========================================================================
# 1. VERIFIED PREPRINT LATEX (.tex) EXPORT (READY FOR PDFLATEX / OVERLEAF)
# ===========================================================================
def write_tex(blocks: List[Dict[str, Any]], out_tex: Path) -> None:
    eq_map = {eq_id: (num, tex) for num, eq_id, tex, _ in EQUATION_REGISTRY}
    lines: List[str] = [
        r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage[margin=0.92in]{geometry}",
        r"\usepackage{newtxtext,newtxmath}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage{microtype}",
        r"\usepackage{amsmath,amssymb,booktabs,graphicx,array,enumitem}",
        r"\usepackage[table]{xcolor}",
        r"\usepackage[round,authoryear]{natbib}",
        r"\usepackage[ruled,vlined,linesnumbered]{algorithm2e}",
        r"\usepackage{fancyhdr,setspace}",
        r"\usepackage[colorlinks=true,linkcolor=NavyBlue,citecolor=NavyBlue,urlcolor=NavyBlue]{hyperref}",
        r"\usepackage[capitalize,nameinlink]{cleveref}",
        r"\definecolor{NavyBlue}{HTML}{1E3A8A}",
        r"\setstretch{1.12}",
        r"\setlength{\parskip}{5pt}",
        r"\pagestyle{fancy}",
        r"\fancyhf{}",
        r"\lhead{\small\textsc{Working Paper \cdot\ Preprint (November 2026)}}",
        r"\rhead{\small\textit{NeuroAlign-LDM \cdot\ Working Paper}}",
        r"\cfoot{\small\thepage}",
        r"",
        r"% --- Editable Affiliation & Correspondence Metadata ---",
        r"% Affiliation placeholder: replace \affilnote below with full university/department address.",
        rf"\title{{\vspace{{-1.2em}}\textbf{{{_to_tex(PAPER_TITLE)}}}}}",
        r"\author{Kush Bhattacharya$^{1,*}$ \and Srivalli Peripyde$^{1}$}",
        r"\date{\small $^{1}$Department of Computer Science \& Computational Neuroscience [Editable Affiliation Placeholder] \\ \texttt{*kush.bhattacharya@example.edu} \quad|\quad Working Paper \cdot\ Preprint (November 2026)}",
        r"\begin{document}",
        r"\maketitle",
        r"\thispagestyle{plain}",
        "",
    ]

    in_appendix = False
    for b in blocks:
        tp = b["type"]
        bid = b.get("id", "")
        if tp == "abstract":
            lines.append(r"\begin{abstract}")
            for head, body in b["parts"]:
                lines.append(rf"\noindent\textbf{{{_to_tex(head)}}} {_to_tex(body)}\par")
            lines.append(r"\end{abstract}")
            lines.append(r"\noindent\textbf{Keywords:} Brain-Computer Interface, Electroencephalography (EEG), Visual Decoding, Latent Diffusion Models, Rectified Flow Matching, Causal Attribution, Uncertainty Calibration.\par")
            lines.append("")
        elif tp == "h1":
            txt = b["text"]
            if txt in ("References",):
                lines.append(r"\bibliographystyle{plainnat}")
                lines.append(r"\bibliography{references}")
                lines.append("")
                continue
            if txt.startswith("Appendix "):
                if not in_appendix:
                    lines.append(r"\appendix")
                    in_appendix = True
                clean_title = txt.split(":", 1)[1].strip() if ":" in txt else txt
                lines.append(rf"\section{{{_to_tex(clean_title)}}}\label{{{bid}}}")
            elif re.match(r"^\d+\.\s+", txt):
                clean_title = re.sub(r"^\d+\.\s+", "", txt)
                lines.append(rf"\section{{{_to_tex(clean_title)}}}\label{{{bid}}}")
            else:
                lines.append(rf"\section*{{{_to_tex(txt)}}}\label{{{bid}}}")
        elif tp == "h2":
            clean_title = re.sub(r"^\d+\.\d+\s+", "", b["text"])
            lines.append(rf"\subsection{{{_to_tex(clean_title)}}}\label{{{bid}}}")
        elif tp == "h3":
            clean_title = re.sub(r"^\d+\.\d+\.\d+\s+", "", b["text"])
            lines.append(rf"\subsubsection{{{_to_tex(clean_title)}}}\label{{{bid}}}")
        elif tp == "p":
            lines.append(_to_tex(b["text"]) + "\n")
        elif tp == "bullets":
            lines.append(r"\begin{itemize}[leftmargin=1.4em,itemsep=3pt]")
            for head, body in b["items"]:
                lines.append(rf"  \item \textbf{{{_to_tex(head)}}} {_to_tex(body)}")
            lines.append(r"\end{itemize}")
        elif tp == "eq":
            _, tex = eq_map[b["id"]]
            lines.append(r"\begin{equation}\label{" + b["id"] + "}")
            lines.append(tex)
            lines.append(r"\end{equation}")
        elif tp == "algorithm":
            lines.append(r"\begin{algorithm}[htbp]")
            lines.append(r"\DontPrintSemicolon")
            lines.append(rf"\caption{{{_to_tex(b['title'])}}}\label{{{bid}}}")
            lines.append(rf"\KwIn{{{_to_tex(b['inputs'])}}}")
            lines.append(rf"\KwOut{{{_to_tex(b['outputs'])}}}")
            for st in b["steps"]:
                lines.append(_to_tex(st) + r"\;")
            lines.append(r"\end{algorithm}")
        elif tp == "fig":
            rel = Path(b["path"]).as_posix()
            lines.append(r"\begin{figure}[htbp]")
            lines.append(r"\centering")
            lines.append(rf"\includegraphics[width=0.92\textwidth]{{../../{rel}}}")
            lines.append(rf"\caption{{\textbf{{{_to_tex(b['headline'])}}} {_to_tex(b['visual_key'])} {_to_tex(b['takeaway'])}}}\label{{{bid}}}")
            lines.append(r"\end{figure}")
        elif tp == "table":
            ncols = len(b["headers"])
            spec = "p{0.26\\textwidth} " + " ".join(["c"] * (ncols - 1)) if ncols > 4 else "l " + " ".join(["c"] * (ncols - 1))
            bold_set = set(b.get("bold_rows", []))
            lines.append(r"\begin{table}[htbp]")
            lines.append(r"\centering\footnotesize")
            lines.append(rf"\caption{{{_to_tex(b['caption'])}}}\label{{{bid}}}")
            lines.append(rf"\begin{{tabular}}{{{spec}}}")
            lines.append(r"\toprule")
            lines.append(" & ".join(rf"\textbf{{{_to_tex(h)}}}" for h in b["headers"]) + r" \\")
            lines.append(r"\midrule")
            for r_i, row in enumerate(b["rows"]):
                if r_i in bold_set:
                    lines.append(" & ".join(rf"\textbf{{{_to_tex(c)}}}" for c in row) + r" \\")
                else:
                    lines.append(" & ".join(_to_tex(c) for c in row) + r" \\")
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}")
            lines.append(r"\end{table}")
        elif tp == "citation_box":
            lines.append(r"\noindent\textbf{APA Citation:} " + _to_tex(SELF_CITATION_APA) + r"\par")
            lines.append(r"\begin{verbatim}")
            lines.append(SELF_CITATION_BIBTEX)
            lines.append(r"\end{verbatim}")

    lines.append(r"\end{document}")
    out_tex.write_text("\n".join(lines), encoding="utf-8")


# ===========================================================================
# 2. PUBLICATION-GRADE PREPRINT HTML + EDGE PRINT PDF (.pdf)
# ===========================================================================
def write_preprint_pdf(
    blocks: List[Dict[str, Any]],
    eq_imgs: Dict[str, Path],
    ref_labels: Dict[str, str],
    out_html: Path,
    out_pdf: Path,
) -> None:
    eq_map = {eq_id: num for num, eq_id, _, _ in EQUATION_REGISTRY}
    ref_num_map = {r["key"]: i + 1 for i, r in enumerate(REFS_LIST)}

    body_html: List[str] = [
        '<header class="paper-header">',
        f'  <div class="preprint-banner">{html.escape(WORKING_BANNER)}</div>',
        f'  <h1 class="paper-title">{html.escape(PAPER_TITLE)}</h1>',
        '  <div class="author-row">',
        '    <span class="author-name">Kush Bhattacharya<sup>1,*</sup></span>',
        '    <span class="author-sep">&nbsp;&middot;&nbsp;</span>',
        '    <span class="author-name">Srivalli Peripyde<sup>1</sup></span>',
        '  </div>',
        '  <div class="affil-line"><sup>1</sup>Computational Visual Neuroscience &amp; Machine Learning Group [Editable Affiliation] &nbsp;|&nbsp; <sup>*</sup>Correspondence: <code>kush.bhattacharya@example.edu</code></div>',
        '</header>',
    ]

    fig_idx = 0
    tbl_idx = 0
    for b in blocks:
        tp = b["type"]
        bid = b.get("id", "")
        if tp == "abstract":
            parts_html = "".join(
                f'<p><strong>{html.escape(h)}</strong> {_to_html_rich(body, ref_labels)}</p>'
                for h, body in b["parts"]
            )
            body_html.append(
                f'<section class="abstract-box" id="{bid}">'
                f'  <div class="abs-title">Abstract</div>'
                f'  {parts_html}'
                f'  <div class="keywords-row"><strong>Keywords:</strong> Brain-Computer Interface &middot; 63-Channel Scalp EEG &middot; Zero-Shot Visual Decoding &middot; Rectified Flow Matching &middot; Latent Diffusion &middot; Causal Attribution (BAG) &middot; Uncertainty Calibration</div>'
                f'</section>'
            )
        elif tp == "h1":
            body_html.append(f'<h2 class="sec-h1" id="{bid}">{html.escape(b["text"])}</h2>')
        elif tp == "h2":
            body_html.append(f'<h3 class="sec-h2" id="{bid}">{html.escape(b["text"])}</h3>')
        elif tp == "h3":
            body_html.append(f'<h4 class="sec-h3" id="{bid}">{html.escape(b["text"])}</h4>')
        elif tp == "p":
            body_html.append(f'<p class="body-p">{_to_html_rich(b["text"], ref_labels)}</p>')
        elif tp == "bullets":
            lis = "".join(
                f'<li><strong>{_to_html_rich(head, ref_labels)}</strong> {_to_html_rich(body, ref_labels)}</li>'
                for head, body in b["items"]
            )
            body_html.append(f'<ul class="paper-list" id="{bid}">{lis}</ul>')
        elif tp == "eq":
            num = eq_map[b["id"]]
            eq_uri = eq_imgs[b["id"]].resolve().as_uri()
            body_html.append(
                f'<div class="eq-row" id="{b["id"]}">'
                f'  <div class="eq-img-wrap"><img src="{eq_uri}" alt="Equation {num}"/></div>'
                f'  <div class="eq-num">({num})</div>'
                f'</div>'
            )
        elif tp == "algorithm":
            steps_html = "".join(
                f'<div class="alg-line"><span class="alg-ln">{i}</span><span>{_to_html_rich(st, ref_labels)}</span></div>'
                for i, st in enumerate(b["steps"], 1)
            )
            body_html.append(
                f'<div class="alg-box" id="{bid}">'
                f'  <div class="alg-head"><strong>Algorithm {b["num"]}:</strong> {_to_html_rich(b["title"], ref_labels)}</div>'
                f'  <div class="alg-io"><strong>Input:</strong> {_to_html_rich(b["inputs"], ref_labels)}<br/><strong>Output:</strong> {_to_html_rich(b["outputs"], ref_labels)}</div>'
                f'  <div class="alg-body">{steps_html}</div>'
                f'</div>'
            )
        elif tp == "fig":
            fig_idx += 1
            fp = _compact_pdf_image(PATHS.root / b["path"], PAPER_DIR / "pdf_img_cache")
            img_uri = fp.resolve().as_uri()
            body_html.append(
                f'<figure class="paper-fig" id="{bid}">'
                f'  <img src="{img_uri}" alt="Figure {fig_idx}"/>'
                f'  <figcaption><strong>Figure {fig_idx}.</strong> <strong>{_to_html_rich(b["headline"], ref_labels)}</strong> '
                f'{_to_html_rich(b["visual_key"], ref_labels)} {_to_html_rich(b["takeaway"], ref_labels)}</figcaption>'
                f'</figure>'
            )
        elif tp == "table":
            tbl_idx += 1
            bold_set = set(b.get("bold_rows", []))
            ths = "".join(f"<th>{_to_html_rich(h, ref_labels)}</th>" for h in b["headers"])
            trs = []
            for r_i, row in enumerate(b["rows"]):
                cls = ' class="winner-row"' if r_i in bold_set else ""
                tds = "".join(f"<td>{_to_html_rich(c, ref_labels)}</td>" for c in row)
                trs.append(f"<tr{cls}>{tds}</tr>")
            body_html.append(
                f'<div class="table-block" id="{bid}">'
                f'  <div class="tbl-caption"><strong>Table {tbl_idx}.</strong> {_to_html_rich(b["caption"], ref_labels)}</div>'
                f'  <table class="booktabs"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'
                f'</div>'
            )
        elif tp == "citation_box":
            body_html.append(
                f'<div class="cite-card" id="{bid}">'
                f'  <div class="cite-row"><strong>APA Format:</strong> {html.escape(SELF_CITATION_APA)}</div>'
                f'  <div class="cite-row" style="margin-top:6px;"><strong>BibTeX Entry:</strong></div>'
                f'  <pre class="bibtex-pre">{html.escape(SELF_CITATION_BIBTEX)}</pre>'
                f'</div>'
            )
        elif tp == "references_list":
            ref_items = []
            for i, ref in enumerate(REFS_LIST, 1):
                ref_items.append(f'<div class="ref-item" id="ref-{ref["key"]}"><span class="ref-num">[{i}]</span> {html.escape(format_plain_reference(ref))}</div>')
            body_html.append(f'<div class="ref-list" id="{bid}">{"".join(ref_items)}</div>')

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(PAPER_TITLE)}</title>
<style>
  @page {{
    size: A4;
    margin: 0.90in 0.88in 0.92in 0.88in;
    @top-left {{
      content: "Working Paper · Preprint (Nov 2026)";
      font-family: "Times New Roman", Times, serif;
      font-size: 8.5pt;
      color: #475569;
    }}
    @top-right {{
      content: "NeuroAlign-LDM · Working Paper";
      font-family: "Times New Roman", Times, serif;
      font-size: 8.5pt;
      font-style: italic;
      color: #475569;
    }}
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, serif;
      font-size: 9.5pt;
      color: #0F172A;
    }}
  }}
  @page :first {{
    @top-left {{ content: none; }}
    @top-right {{ content: none; }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 10.5pt;
    line-height: 1.42;
    color: #0F172A;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  a {{
    color: #1E3A8A;
    text-decoration: none;
  }}
  .paper-header {{
    text-align: center;
    border-top: 2.5px solid #0F172A;
    border-bottom: 1.2px solid #0F172A;
    padding: 12px 0 10px;
    margin-bottom: 14px;
  }}
  .preprint-banner {{
    font-size: 8.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #1E3A8A;
    margin-bottom: 6px;
  }}
  .paper-title {{
    font-size: 15.5pt;
    font-weight: 700;
    line-height: 1.25;
    margin: 0 0 8px;
    color: #0F172A;
  }}
  .author-row {{
    font-size: 11.5pt;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .affil-line {{
    font-size: 9pt;
    color: #334155;
  }}
  .abstract-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 3px solid #1E3A8A;
    padding: 10px 14px;
    margin-bottom: 14px;
    text-align: justify;
  }}
  .abs-title {{
    font-size: 10.5pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    text-align: center;
    margin-bottom: 6px;
  }}
  .abstract-box p {{
    margin: 0 0 5px;
    font-size: 9.8pt;
    line-height: 1.38;
  }}
  .keywords-row {{
    margin-top: 6px;
    padding-top: 5px;
    border-top: 1px solid #E2E8F0;
    font-size: 9pt;
    color: #334155;
  }}
  h2.sec-h1 {{
    font-size: 12.5pt;
    font-weight: 700;
    color: #0F172A;
    border-bottom: 0.8px solid #CBD5E1;
    padding-bottom: 2px;
    margin: 14px 0 6px;
    break-after: avoid;
  }}
  h3.sec-h2 {{
    font-size: 11pt;
    font-weight: 700;
    color: #0F172A;
    margin: 10px 0 4px;
    break-after: avoid;
  }}
  h4.sec-h3 {{
    font-size: 10.5pt;
    font-weight: 700;
    font-style: italic;
    color: #1E293B;
    margin: 8px 0 3px;
    break-after: avoid;
  }}
  p.body-p {{
    margin: 0 0 6px;
    text-align: justify;
    hyphens: auto;
  }}
  ul.paper-list {{
    margin: 4px 0 8px;
    padding-left: 18px;
  }}
  ul.paper-list li {{
    margin-bottom: 4px;
    text-align: justify;
  }}
  .eq-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 6px 0;
    break-inside: avoid;
  }}
  .eq-img-wrap {{
    flex: 1;
    text-align: center;
  }}
  .eq-img-wrap img {{
    max-width: 90%;
    max-height: 54px;
    height: auto;
  }}
  .eq-num {{
    width: 36px;
    text-align: right;
    font-size: 10pt;
  }}
  .alg-box {{
    border-top: 1.8px solid #0F172A;
    border-bottom: 1.5px solid #0F172A;
    background: #F8FAFC;
    margin: 9px 0;
    padding: 6px 10px;
    break-inside: avoid;
    font-size: 9.2pt;
  }}
  .alg-head {{
    border-bottom: 1px solid #475569;
    padding-bottom: 3px;
    margin-bottom: 4px;
    font-size: 9.8pt;
  }}
  .alg-io {{
    margin-bottom: 4px;
    color: #1E293B;
    line-height: 1.32;
  }}
  .alg-body {{
    font-family: "Times New Roman", serif;
    line-height: 1.36;
  }}
  .alg-line {{
    display: flex;
    gap: 8px;
  }}
  .alg-ln {{
    width: 16px;
    text-align: right;
    color: #64748B;
    font-size: 8.2pt;
    flex-shrink: 0;
  }}
  figure.paper-fig {{
    margin: 9px auto;
    text-align: center;
    break-inside: avoid;
  }}
  figure.paper-fig img {{
    max-width: 95%;
    max-height: 3.45in;
    width: auto;
    height: auto;
    display: block;
    margin: 0 auto 4px;
  }}
  figure.paper-fig figcaption {{
    font-size: 9pt;
    line-height: 1.34;
    text-align: justify;
    color: #1E293B;
  }}
  .table-block {{
    margin: 9px 0;
    break-inside: avoid;
  }}
  .tbl-caption {{
    font-size: 9.2pt;
    margin-bottom: 4px;
    text-align: justify;
  }}
  table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    line-height: 1.28;
  }}
  table.booktabs thead th {{
    border-top: 1.5px solid #0F172A;
    border-bottom: 0.9px solid #334155;
    padding: 4px 5px;
    text-align: left;
    font-weight: 700;
    background: #F8FAFC;
  }}
  table.booktabs tbody td {{
    padding: 3.5px 5px;
    vertical-align: top;
  }}
  table.booktabs tbody tr:last-child td {{
    border-bottom: 1.5px solid #0F172A;
  }}
  table.booktabs tbody tr.winner-row td {{
    font-weight: 700;
    background: #F0FDFA;
  }}
  .cite-card {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    padding: 9px 12px;
    border-radius: 4px;
    font-size: 9.2pt;
    margin: 6px 0 12px;
    break-inside: avoid;
  }}
  pre.bibtex-pre {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8pt;
    line-height: 1.3;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    padding: 7px 9px;
    margin: 4px 0 0;
    white-space: pre-wrap;
  }}
  .ref-list {{
    font-size: 8.9pt;
    line-height: 1.34;
  }}
  .ref-item {{
    padding-left: 24px;
    text-indent: -24px;
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  .ref-num {{ font-weight: 700; color: #1E3A8A; }}
</style>
</head>
<body>
{"".join(body_html)}
</body>
</html>"""

    out_html.write_text(full_html, encoding="utf-8")
    edge = _find_edge_binary()
    scratch_ud = Path(tempfile.mkdtemp(prefix="edge_pdf_"))
    try:
        res = subprocess.run(
            [
                edge,
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={scratch_ud}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={out_pdf}",
                out_html.resolve().as_uri(),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if res.returncode != 0 or not out_pdf.is_file() or out_pdf.stat().st_size < 10_000:
            raise RuntimeError(f"Edge print-to-pdf failed: rc={res.returncode} stderr={res.stderr}")
    finally:
        shutil.rmtree(scratch_ud, ignore_errors=True)


# ===========================================================================
# 3. MICROSOFT WORD (.docx) — STRICT TIMES NEW ROMAN 12 PT + BOOKTABS
# ===========================================================================
def _set_cell_border(cell: Any, **edges: Dict[str, Any]) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for edge, spec in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), spec.get("val", "single"))
        if spec.get("val") != "none":
            el.set(qn("w:sz"), str(spec.get("sz", 4)))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), spec.get("color", "000000"))
        tcBorders.append(el)


def _add_page_number_field(run: Any) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2); run._r.append(fldChar3)


def _smart_col_widths(headers: List[str], rows: List[List[str]], total_w: float) -> List[float]:
    max_lens = []
    for c_i, h in enumerate(headers):
        col_items = [len(h)] + [len(str(r[c_i])) for r in rows]
        max_lens.append(min(max(max(col_items), 6), 44))
    s = float(sum(max_lens))
    return [total_w * (ml / s) for ml in max_lens]


def _append_docx_runs(p: Any, text: str, ref_labels: Dict[str, str], size_pt: float = 12.0, bold: bool = False) -> None:
    for tok_type, tok_val in _to_plain_tokens(text, ref_labels):
        r = p.add_run(tok_val)
        r.font.name = "Times New Roman"
        r.font.size = Pt(size_pt)
        r.font.bold = bold
        if tok_type == "sup":
            r.font.superscript = True
        elif tok_type == "sub":
            r.font.subscript = True


def write_docx(
    blocks: List[Dict[str, Any]],
    eq_imgs: Dict[str, Path],
    ref_labels: Dict[str, str],
    out_docx: Path,
) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27)
    sec.page_height = Inches(11.69)
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1.0)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DocxRGB(0x00, 0x00, 0x00)

    hdr_p = sec.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hdr_p.add_run(RUNNING_HEADER)
    hr.font.name = "Times New Roman"; hr.font.size = Pt(10); hr.font.italic = True; hr.font.color.rgb = DocxRGB(0x55, 0x55, 0x55)

    for ftr in (sec.first_page_footer, sec.footer):
        fp = ftr.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run(); fr.font.name = "Times New Roman"; fr.font.size = Pt(10)
        _add_page_number_field(fr)

    # Working Paper Title Block
    bp = doc.add_paragraph(); bp.alignment = WD_ALIGN_PARAGRAPH.CENTER; bp.paragraph_format.space_after = Pt(4)
    br = bp.add_run(WORKING_BANNER); br.font.name = "Times New Roman"; br.font.size = Pt(10); br.font.bold = True

    tp = doc.add_paragraph(); tp.alignment = WD_ALIGN_PARAGRAPH.CENTER; tp.paragraph_format.space_after = Pt(6)
    tr = tp.add_run(PAPER_TITLE); tr.font.name = "Times New Roman"; tr.font.size = Pt(15); tr.font.bold = True

    ap = doc.add_paragraph(); ap.alignment = WD_ALIGN_PARAGRAPH.CENTER; ap.paragraph_format.space_after = Pt(4)
    ar = ap.add_run("Kush Bhattacharya (First & Corresponding Author)  ·  Srivalli Peripyde (Co-Author)")
    ar.font.name = "Times New Roman"; ar.font.size = Pt(12); ar.font.bold = True

    afp = doc.add_paragraph(); afp.alignment = WD_ALIGN_PARAGRAPH.CENTER; afp.paragraph_format.space_after = Pt(12)
    afr = afp.add_run("[Editable Institutional Affiliation] | Correspondence: kush.bhattacharya@example.edu")
    afr.font.name = "Times New Roman"; afr.font.size = Pt(10); afr.font.italic = True

    eq_map = {eq_id: num for num, eq_id, _, _ in EQUATION_REGISTRY}
    fig_idx = 0
    tbl_idx = 0

    for b in blocks:
        kind = b["type"]
        if kind == "abstract":
            ah = doc.add_paragraph(); ah.paragraph_format.keep_with_next = True; ah.paragraph_format.space_after = Pt(4)
            ahr = ah.add_run("Abstract"); ahr.font.name = "Times New Roman"; ahr.font.size = Pt(14); ahr.font.bold = True
            for head, body in b["parts"]:
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(6)
                _append_docx_runs(p, head + " ", ref_labels, 12.0, bold=True)
                _append_docx_runs(p, body, ref_labels, 12.0, bold=False)
        elif kind in ("h1", "h2", "h3"):
            p = doc.add_paragraph(); p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(12 if kind == "h1" else 8); p.paragraph_format.space_after = Pt(4)
            r = p.add_run(b["text"]); r.font.name = "Times New Roman"; r.font.size = Pt(14 if kind == "h1" else 12)
            r.font.bold = True; r.font.italic = (kind == "h3")
        elif kind == "p":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(6)
            _append_docx_runs(p, b["text"], ref_labels, 12.0, bold=False)
        elif kind == "bullets":
            for head, body in b["items"]:
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.left_indent = Inches(0.25)
                p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(4)
                _append_docx_runs(p, "\u2022 " + head + " ", ref_labels, 12.0, bold=True)
                _append_docx_runs(p, body, ref_labels, 12.0, bold=False)
        elif kind == "eq":
            num = eq_map[b["id"]]
            eq_png = eq_imgs[b["id"]]
            w_in, h_in = _fit_inches(eq_png, max_w=5.1, max_h=0.95)
            et = doc.add_table(rows=1, cols=2); et.alignment = WD_TABLE_ALIGNMENT.CENTER; et.autofit = False
            et.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            c0, c1 = et.cell(0, 0), et.cell(0, 1)
            c0.width = Inches(5.52); c1.width = Inches(0.75)
            for cell in (c0, c1):
                _set_cell_border(cell, top={"val": "none"}, bottom={"val": "none"}, left={"val": "none"}, right={"val": "none"})
            p0 = c0.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.CENTER; p0.paragraph_format.space_after = Pt(2)
            p0.add_run().add_picture(str(eq_png), width=Inches(w_in), height=Inches(h_in))
            p1 = c1.paragraphs[0]; p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT; p1.paragraph_format.space_after = Pt(2)
            r1 = p1.add_run(f"({num})"); r1.font.name = "Times New Roman"; r1.font.size = Pt(12)
        elif kind == "algorithm":
            at = doc.add_table(rows=3, cols=1); at.alignment = WD_TABLE_ALIGNMENT.CENTER; at.autofit = False
            col_w = Inches(6.27)
            for row_idx, txt_row in enumerate([
                f"Algorithm {b['num']}: {b['title']}",
                f"Input: {b['inputs']}\nOutput: {b['outputs']}",
                "\n".join(f"{i}. {st}" for i, st in enumerate(b["steps"], 1)),
            ]):
                at.rows[row_idx]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
                c = at.cell(row_idx, 0); c.width = col_w
                top_b = {"val": "single", "sz": 12, "color": "0F172A"} if row_idx == 0 else {"val": "none"}
                bot_b = {"val": "single", "sz": 6, "color": "334155"} if row_idx == 0 else ({"val": "single", "sz": 12, "color": "0F172A"} if row_idx == 2 else {"val": "none"})
                _set_cell_border(c, top=top_b, bottom=bot_b, left={"val": "none"}, right={"val": "none"})
                cp = c.paragraphs[0]; cp.paragraph_format.space_before = Pt(3); cp.paragraph_format.space_after = Pt(3)
                _append_docx_runs(cp, txt_row, ref_labels, 10.0, bold=(row_idx == 0))
            sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
        elif kind == "fig":
            fig_idx += 1
            fp = PATHS.root / b["path"]
            w_in, h_in = _fit_inches(fp, max_w=6.10, max_h=4.15)
            ip = doc.add_paragraph(); ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
            ip.paragraph_format.keep_with_next = True; ip.paragraph_format.space_before = Pt(6); ip.paragraph_format.space_after = Pt(3)
            ip.add_run().add_picture(str(fp), width=Inches(w_in), height=Inches(h_in))
            cp = doc.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; cp.paragraph_format.space_after = Pt(8)
            cr1 = cp.add_run(f"Figure {fig_idx}. "); cr1.font.name = "Times New Roman"; cr1.font.size = Pt(10); cr1.font.bold = True
            _append_docx_runs(cp, b["caption"], ref_labels, 10.0, bold=False)
        elif kind == "table":
            tbl_idx += 1
            tp_cap = doc.add_paragraph(); tp_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            tp_cap.paragraph_format.keep_with_next = True; tp_cap.paragraph_format.space_before = Pt(6); tp_cap.paragraph_format.space_after = Pt(3)
            r_t1 = tp_cap.add_run(f"Table {tbl_idx}. "); r_t1.font.name = "Times New Roman"; r_t1.font.size = Pt(10); r_t1.font.bold = True
            _append_docx_runs(tp_cap, b["caption"], ref_labels, 10.0, bold=False)
            headers, rows = b["headers"], b["rows"]
            bold_set = {x + 1 for x in b.get("bold_rows", [])}
            t = doc.add_table(rows=len(rows) + 1, cols=len(headers)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
            col_ws = _smart_col_widths(headers, rows, 6.27)
            for r_i, row_vals in enumerate([headers] + rows):
                trPr = t.rows[r_i]._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:cantSplit"))
                if r_i == 0:
                    trPr.append(OxmlElement("w:tblHeader"))
                for c_i, val in enumerate(row_vals):
                    cell = t.cell(r_i, c_i); cell.width = Inches(col_ws[c_i])
                    borders: Dict[str, Any] = {"left": {"val": "none"}, "right": {"val": "none"}}
                    borders["top"] = {"val": "single", "sz": 12, "color": "0F172A"} if r_i == 0 else {"val": "none"}
                    borders["bottom"] = {"val": "single", "sz": 6, "color": "334155"} if r_i == 0 else ({"val": "single", "sz": 12, "color": "0F172A"} if r_i == len(rows) else {"val": "none"})
                    _set_cell_border(cell, **borders)
                    p = cell.paragraphs[0]; p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2)
                    _append_docx_runs(p, val, ref_labels, 10.0, bold=(r_i == 0 or r_i in bold_set))
            sp = doc.add_paragraph(); sp.paragraph_format.space_after = Pt(4)
        elif kind == "citation_box":
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.line_spacing = 1.15; p.paragraph_format.space_after = Pt(6)
            _append_docx_runs(p, "APA Citation: " + SELF_CITATION_APA, ref_labels, 12.0, bold=False)
            pb = doc.add_paragraph(); pb.alignment = WD_ALIGN_PARAGRAPH.LEFT; pb.paragraph_format.space_after = Pt(6)
            rb = pb.add_run(SELF_CITATION_BIBTEX); rb.font.name = "Times New Roman"; rb.font.size = Pt(10)
        elif kind == "references_list":
            for i, ref in enumerate(REFS_LIST, 1):
                rp = doc.add_paragraph(); rp.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; rp.paragraph_format.line_spacing = 1.15; rp.paragraph_format.space_after = Pt(4)
                _append_docx_runs(rp, f"[{i}] {format_plain_reference(ref)}", ref_labels, 12.0, bold=False)

    doc.save(out_docx)


# ===========================================================================
# 4. MARKDOWN (.md) EXPORT
# ===========================================================================
def write_md(blocks: List[Dict[str, Any]], ref_labels: Dict[str, str], out_md: Path) -> None:
    eq_map = {eq_id: (num, tex) for num, eq_id, tex, _ in EQUATION_REGISTRY}
    lines = [
        f"# {PAPER_TITLE}",
        "",
        f"*{WORKING_BANNER}*",
        "",
        f"**Authors:** {AUTHORS_HEADER}",
        f"*{AFFILIATION_NOTE}*",
        "",
    ]
    fig_idx = 0
    tbl_idx = 0
    for b in blocks:
        tp = b["type"]
        if tp == "abstract":
            lines.extend(["## Abstract", ""])
            for h_p, b_p in b["parts"]:
                lines.append(f"**{h_p}** {_to_md_text(b_p, ref_labels)}")
                lines.append("")
        elif tp == "h1":
            lines.extend([f"## {b['text']}", ""])
        elif tp == "h2":
            lines.extend([f"### {b['text']}", ""])
        elif tp == "h3":
            lines.extend([f"#### {b['text']}", ""])
        elif tp == "p":
            lines.extend([_to_md_text(b["text"], ref_labels), ""])
        elif tp == "bullets":
            for head, body in b["items"]:
                lines.append(f"- **{head}** {_to_md_text(body, ref_labels)}")
            lines.append("")
        elif tp == "eq":
            num, tex = eq_map[b["id"]]
            lines.extend([f"$$ {tex} \\tag{{{num}}} $$", ""])
        elif tp == "algorithm":
            lines.append(f"> **Algorithm {b['num']}: {_to_md_text(b['title'], ref_labels)}**")
            lines.append(f"> - **Input:** {_to_md_text(b['inputs'], ref_labels)}")
            lines.append(f"> - **Output:** {_to_md_text(b['outputs'], ref_labels)}")
            for i, st in enumerate(b["steps"], 1):
                lines.append(f"> {i}. {_to_md_text(st, ref_labels)}")
            lines.append("")
        elif tp == "fig":
            fig_idx += 1
            lines.extend([
                f"![Figure {fig_idx}](../../{b['path']})",
                f"**Figure {fig_idx}.** **{_to_md_text(b['headline'], ref_labels)}** {_to_md_text(b['visual_key'], ref_labels)} {_to_md_text(b['takeaway'], ref_labels)}",
                "",
            ])
        elif tp == "table":
            tbl_idx += 1
            lines.append(f"**Table {tbl_idx}.** {_to_md_text(b['caption'], ref_labels)}")
            lines.append("| " + " | ".join(_to_md_text(h, ref_labels) for h in b["headers"]) + " |")
            lines.append("| " + " | ".join("---" for _ in b["headers"]) + " |")
            for row in b["rows"]:
                lines.append("| " + " | ".join(_to_md_text(c, ref_labels) for c in row) + " |")
            lines.append("")
        elif tp == "citation_box":
            lines.extend(["**APA:** " + SELF_CITATION_APA, "", "```bibtex", SELF_CITATION_BIBTEX, "```", ""])
        elif tp == "references_list":
            for i, ref in enumerate(REFS_LIST, 1):
                lines.append(f"[{i}] {format_plain_reference(ref)}")
            lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")


# ===========================================================================
# 5. AUTOMATED VERIFICATION AUDIT (CITATIONS, REFS, FIGURES, AUTHORS, SHA-256)
# ===========================================================================
def run_verification(
    blocks: List[Dict[str, Any]],
    ref_labels: Dict[str, str],
    out_tex: Path,
    out_bib: Path,
    out_pdf: Path,
    out_docx: Path,
    out_md: Path,
    out_ver: Path,
) -> None:
    # 1. Gather all citation and cross-reference tokens across all content blocks
    all_raw_texts: List[str] = []
    for b in blocks:
        tp = b["type"]
        if tp == "abstract":
            all_raw_texts.extend(body for _, body in b["parts"])
        elif tp in ("p",):
            all_raw_texts.append(b["text"])
        elif tp == "bullets":
            all_raw_texts.extend(f"{h} {bd}" for h, bd in b["items"])
        elif tp == "fig":
            all_raw_texts.append(b["caption"])
        elif tp == "table":
            all_raw_texts.append(b["caption"])
            for r in b["rows"]:
                all_raw_texts.extend(r)
        elif tp == "algorithm":
            all_raw_texts.extend([b["title"], b["inputs"], b["outputs"]] + b["steps"])

    joined_raw = "\n".join(all_raw_texts)
    cited_keys: Set[str] = set()
    for m in CITE_TAG_RE.finditer(joined_raw):
        for k in m.group(2).split(","):
            if k.strip():
                cited_keys.add(k.strip())

    bib_keys = {r["key"] for r in REFS_LIST}
    missing_in_bib = sorted(cited_keys - bib_keys)
    uncited_in_bib = sorted(bib_keys - cited_keys)

    ref_keys_used = {m.group(1) for m in REF_TAG_RE.finditer(joined_raw)}
    missing_xrefs = sorted(ref_keys_used - set(ref_labels.keys()))

    # 2. Validate TeX labels vs refs
    tex_txt = out_tex.read_text(encoding="utf-8")
    tex_labels = set(re.findall(r"\\label\{([^}]+)\}", tex_txt))
    tex_crefs = set(re.findall(r"\\Cref\{([^}]+)\}", tex_txt))
    # Map list alias if needed
    missing_tex_labels = sorted(tex_crefs - tex_labels)

    # 3. Font & Raw LaTeX Audit on DOCX and PDF
    doc = Document(out_docx)
    non_tnr = []
    body_runs_checked = 0
    for p in doc.paragraphs:
        if p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY and p.text and not p.text.startswith("Figure ") and not p.text.startswith("Table "):
            for r in p.runs:
                if r.text.strip():
                    body_runs_checked += 1
                    if r.font.name != "Times New Roman" or (r.font.size and abs(r.font.size.pt - 12.0) > 0.1):
                        non_tnr.append((p.text[:40], r.font.name, r.font.size.pt if r.font.size else None))

    docx_txt = "\n".join(p.text for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                docx_txt += "\n" + c.text

    reader = PdfReader(str(out_pdf))
    pdf_pages = len(reader.pages)
    pdf_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages)

    forbidden_tokens = [r"\frac", r"\sqrt", r"\Sigma", r"\mathbb", r"\mathcal", r"\text{", "$$", "^{", "_{", "[?]", "??", "[cite:", "[citet:", "[ref:"]
    docx_hits = [tok for tok in forbidden_tokens if tok in docx_txt]
    pdf_hits = [tok for tok in forbidden_tokens if tok in pdf_txt]

    # 4. Figure completeness
    fig_paths = [b["path"] for b in blocks if b["type"] == "fig"]
    missing_figs = [fp for fp in fig_paths if not (PATHS.root / fp).is_file()]

    # 5. Authorship presence across all deliverables
    author_ok = all(
        "Kush Bhattacharya" in txt and "Srivalli Peripyde" in txt and "bhattacharya2026neuroalign" in txt
        for txt in (tex_txt, pdf_txt, docx_txt, out_md.read_text(encoding="utf-8"))
    )

    # 6. SHA-256 test lock audit
    sha_live = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    sha_ok = (sha_live == EXPECTED_SHA256)

    tbl_count = sum(1 for b in blocks if b["type"] == "table")
    eq_count = sum(1 for b in blocks if b["type"] == "eq")
    alg_count = sum(1 for b in blocks if b["type"] == "algorithm")

    ver_lines = [
        "# NeuroAlign-LDM Working Paper Automated Verification Report",
        "",
        f"- **Author & Self-Citation Audit (`Kush Bhattacharya`, `Srivalli Peripyde`, `bhattacharya2026neuroalign`)**: {'PASS' if author_ok else 'FAIL'}",
        f"- **BibTeX Bijection Audit ({len(cited_keys)}/{len(bib_keys)} cited)**: Missing={len(missing_in_bib)}, Uncited={len(uncited_in_bib)} -> {'PASS' if not missing_in_bib and not uncited_in_bib else f'FAIL missing={missing_in_bib} uncited={uncited_in_bib}'}",
        f"- **Cross-Reference Audit ({len(ref_keys_used)} HTML/MD refs, {len(tex_crefs)} LaTeX Crefs)**: {'PASS (0 undefined ??)' if not missing_xrefs and not missing_tex_labels else f'FAIL {missing_xrefs} / {missing_tex_labels}'}",
        f"- **Font Audit (.docx justified body runs = {body_runs_checked})**: {'PASS (100% Times New Roman, 12 pt)' if not non_tnr else f'FAIL: {non_tnr[:5]}'}",
        f"- **Raw LaTeX / Broken-Ref Audit (.docx & .pdf)**: {'PASS (0 stray tokens)' if not docx_hits and not pdf_hits else f'FAIL docx={docx_hits} pdf={pdf_hits}'}",
        f"- **Figure Completeness Audit ({len(fig_paths)} embedded figures)**: {'PASS (0 missing)' if not missing_figs else f'FAIL: {missing_figs}'}",
        f"- **sub-08/test_eeg.npy SHA-256 Lock**: `{sha_live}` ({'MATCH' if sha_ok else 'MISMATCH'})",
        "",
        "## Output Summary & Metrics",
        "| Deliverable | Path | Size (MB) | Details |",
        "|---|---|---|---|",
        f"| Master Preprint LaTeX | `{out_tex.relative_to(PATHS.root)}` | {out_tex.stat().st_size / 1e6:.2f} | `11pt`, `newtxtext`, `natbib`, `algorithm2e`, `cleveref` |",
        f"| BibTeX Database | `{out_bib.relative_to(PATHS.root)}` | {out_bib.stat().st_size / 1e6:.3f} | {len(bib_keys)} verified references (100% cited) |",
        f"| Preprint PDF | `{out_pdf.relative_to(PATHS.root)}` | {out_pdf.stat().st_size / 1e6:.2f} | {pdf_pages} pages, TNR/STIX, {len(fig_paths)} figs, {tbl_count} tables, {alg_count} algs |",
        f"| Word Manuscript | `{out_docx.relative_to(PATHS.root)}` | {out_docx.stat().st_size / 1e6:.2f} | Times New Roman 12 pt, {eq_count} STIX eqs |",
        f"| Markdown Mirror | `{out_md.relative_to(PATHS.root)}` | {out_md.stat().st_size / 1e6:.2f} | Full markdown mirror |",
    ]
    out_ver.write_text("\n".join(ver_lines) + "\n", encoding="utf-8")

    assert not missing_in_bib, f"Missing BibTeX keys: {missing_in_bib}"
    assert not uncited_in_bib, f"Uncited BibTeX keys: {uncited_in_bib}"
    assert not missing_xrefs, f"Missing cross-ref targets: {missing_xrefs}"
    assert not missing_tex_labels, f"Missing LaTeX labels: {missing_tex_labels}"
    assert not non_tnr, f"DOCX font audit failed: {non_tnr[:5]}"
    assert not docx_hits, f"DOCX stray token audit failed: {docx_hits}"
    assert not pdf_hits, f"PDF stray token audit failed: {pdf_hits}"
    assert not missing_figs, f"Missing figures: {missing_figs}"
    assert author_ok, "Author or BibTeX self-citation verification failed."
    assert sha_ok, f"SHA-256 mismatch: {sha_live}"

    summary = {
        "pages": pdf_pages,
        "citations_verified": f"{len(cited_keys)}/{len(bib_keys)}",
        "figures_verified": len(fig_paths),
        "tables_verified": tbl_count,
        "equations_verified": eq_count,
        "algorithms_verified": alg_count,
        "pdf_path": str(out_pdf),
        "tex_path": str(out_tex),
        "bib_path": str(out_bib),
        "status": "PASS",
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    eq_imgs = render_all_equations()
    blocks = build_part1_blocks() + build_part2_blocks()
    ref_labels, _ = _build_ref_index(blocks)

    out_bib = PAPER_DIR / "references.bib"
    out_tex_wp = PAPER_DIR / "neuroalign_ldm_working_paper.tex"
    out_html_wp = PAPER_DIR / "neuroalign_ldm_working_paper_print.html"
    out_pdf_wp = PAPER_DIR / "neuroalign_ldm_working_paper.pdf"

    out_tex_legacy = PAPER_DIR / "NeuroAlign_LDM_Paper.tex"
    out_pdf_legacy = PAPER_DIR / "NeuroAlign_LDM_Paper.pdf"
    out_docx = PAPER_DIR / "NeuroAlign_LDM_Paper.docx"
    out_md = PAPER_DIR / "NeuroAlign_LDM_Paper.md"
    out_ver = PAPER_DIR / "paper_verification.md"

    write_bibtex(out_bib)
    write_tex(blocks, out_tex_wp)
    shutil.copy2(out_tex_wp, out_tex_legacy)

    write_preprint_pdf(blocks, eq_imgs, ref_labels, out_html_wp, out_pdf_wp)
    shutil.copy2(out_pdf_wp, out_pdf_legacy)

    write_docx(blocks, eq_imgs, ref_labels, out_docx)
    write_md(blocks, ref_labels, out_md)
    run_verification(blocks, ref_labels, out_tex_wp, out_bib, out_pdf_wp, out_docx, out_md, out_ver)


if __name__ == "__main__":
    main()
