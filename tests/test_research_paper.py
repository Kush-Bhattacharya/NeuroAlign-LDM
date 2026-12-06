"""Verification tests for the chronological NeuroAlign-LDM Research Paper deliverables."""

from __future__ import annotations

import hashlib
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pypdf import PdfReader

from src.utils.paths import PATHS

PAPER_DIR = PATHS.outputs / "research_paper"
EXPECTED_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


def test_five_conceptual_diagrams_exist() -> None:
    d = PAPER_DIR / "generated_diagrams"
    for name in (
        "fig01_neuro_visual_cascade.png",
        "fig02_rsvp_data_collection.png",
        "fig03_eeg_preprocessing_pipeline.png",
        "fig04_neuroalign_master_architecture.png",
        "fig05_chronological_engineering_timeline.png",
    ):
        p = d / name
        assert p.is_file() and p.stat().st_size > 10_000, f"Missing or invalid diagram {p}"


def test_all_manuscript_deliverables_and_typography() -> None:
    for fn in (
        "NeuroAlign_LDM_Paper.tex",
        "NeuroAlign_LDM_Paper.docx",
        "NeuroAlign_LDM_Paper.pdf",
        "NeuroAlign_LDM_Paper.md",
        "paper_verification.md",
    ):
        assert (PAPER_DIR / fn).is_file(), f"Missing deliverable {fn}"

    doc = Document(PAPER_DIR / "NeuroAlign_LDM_Paper.docx")
    for p in doc.paragraphs:
        if p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY and p.text and not p.text.startswith("Figure ") and not p.text.startswith("Table "):
            for r in p.runs:
                if r.text.strip():
                    assert r.font.name == "Times New Roman"
                    assert r.font.size and abs(r.font.size.pt - 12.0) < 0.1

    docx_txt = "\n".join(p.text for p in doc.paragraphs)
    reader = PdfReader(str(PAPER_DIR / "NeuroAlign_LDM_Paper.pdf"))
    assert len(reader.pages) >= 12
    pdf_txt = "\n".join((pg.extract_text() or "") for pg in reader.pages)

    for forbidden in (r"\frac", r"\sqrt", r"\Sigma", r"\mathbb", r"\mathcal", r"\text{", "$$", "^{", "_{"):
        assert forbidden not in docx_txt, f"Stray token {forbidden} in DOCX"
        assert forbidden not in pdf_txt, f"Stray token {forbidden} in PDF"


def test_sha256_locked_test_untouched() -> None:
    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_SHA256
