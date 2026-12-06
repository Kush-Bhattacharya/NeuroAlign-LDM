"""Build @valli 23-slide main deck + 6 backup slides (slides.md & 16:9 slides.pptx) inside outputs/valli_presentation/."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from scripts.valli_style import (
    EXPECTED_TEST_SHA256,
    VALLI_DEMO_DIR,
    VALLI_FIG_DIR,
    VALLI_ROOT,
    load_json,
    metric_dir,
)
from src.utils.paths import PATHS

C_BLUE = RGBColor(0x00, 0x72, 0xB2)
C_GREEN = RGBColor(0x00, 0x9E, 0x73)
C_PURPLE = RGBColor(0xCC, 0x79, 0xA7)
C_ORANGE = RGBColor(0xE6, 0x9F, 0x00)
C_RED = RGBColor(0xD5, 0x5E, 0x00)
C_GREY = RGBColor(0x66, 0x66, 0x66)
C_DARK = RGBColor(0x1A, 0x1A, 0x1A)
C_LIGHT_BG = RGBColor(0xF5, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _add_bg_and_header(slide: Any, title: str, subtitle: str = "", badge: str = "", accent: RGBColor = C_BLUE) -> None:
    # White background rectangle
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid(); bg.fill.fore_color.rgb = C_WHITE; bg.line.fill.background()

    # Thin Okabe-Ito top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), Inches(10.6), Inches(0.85))
    tf = tb.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = title
    r.font.name = "Arial"; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = C_DARK
    if subtitle:
        p2 = tf.add_paragraph()
        r2 = p2.add_run(); r2.text = subtitle
        r2.font.name = "Arial"; r2.font.size = Pt(14); r2.font.color.rgb = C_GREY

    if badge:
        bt = slide.shapes.add_textbox(Inches(11.15), Inches(0.20), Inches(1.75), Inches(0.42))
        btf = bt.text_frame
        bp = btf.paragraphs[0]; bp.alignment = PP_ALIGN.RIGHT
        br = bp.add_run(); br.text = badge
        br.font.name = "Arial"; br.font.size = Pt(12); br.font.bold = True; br.font.color.rgb = accent


def _add_bullets(slide: Any, left: float, top: float, w: float, h: float, bullets: List[str], font_pt: int = 16) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, text in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        r = p.add_run(); r.text = f"\u2022 {text}"
        r.font.name = "Arial"; r.font.size = Pt(font_pt); r.font.color.rgb = C_DARK


def _add_table(slide: Any, left: float, top: float, w: float, h: float, headers: List[str], rows: List[List[str]], font_pt: int = 13) -> None:
    n_r, n_c = len(rows) + 1, len(headers)
    shape = slide.shapes.add_table(n_r, n_c, Inches(left), Inches(top), Inches(w), Inches(h))
    tbl = shape.table
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = C_BLUE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        r = p.add_run(); r.text = htxt
        r.font.name = "Arial"; r.font.size = Pt(font_pt); r.font.bold = True; r.font.color.rgb = C_WHITE
    for i, rdata in enumerate(rows):
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid(); cell.fill.fore_color.rgb = C_LIGHT_BG if i % 2 == 1 else C_WHITE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            r = p.add_run(); r.text = val
            r.font.name = "Arial"; r.font.size = Pt(font_pt); r.font.bold = (j == 0); r.font.color.rgb = C_DARK


def _add_fig(slide: Any, png_name: str, left: float, top: float, w: Optional[float] = None, h: Optional[float] = None) -> None:
    p = VALLI_FIG_DIR / png_name
    assert p.is_file(), f"Missing figure PNG: {p}"
    kwargs: Dict[str, Any] = {}
    if w is not None:
        kwargs["width"] = Inches(w)
    if h is not None:
        kwargs["height"] = Inches(h)
    slide.shapes.add_picture(str(p), Inches(left), Inches(top), **kwargs)


def _add_link_button(slide: Any, left: float, top: float, w: float, h: float, label: str, target_rel: str, fill: RGBColor = C_BLUE) -> None:
    btn = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    btn.fill.solid(); btn.fill.fore_color.rgb = fill; btn.line.fill.background()
    tf = btn.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    r.font.name = "Arial"; r.font.size = Pt(15); r.font.bold = True; r.font.color.rgb = C_WHITE
    r.hyperlink.address = target_rel


def _add_card(slide: Any, left: float, top: float, w: float, h: float, heading: str, body: str, border: RGBColor = C_BLUE) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = C_LIGHT_BG
    box.line.color.rgb = border; box.line.width = Pt(1.5)
    tf = box.text_frame; tf.word_wrap = True; tf.margin_left = Inches(0.16); tf.margin_right = Inches(0.16); tf.margin_top = Inches(0.14)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = heading
    r.font.name = "Arial"; r.font.size = Pt(16); r.font.bold = True; r.font.color.rgb = border
    p2 = tf.add_paragraph(); p2.space_before = Pt(6)
    r2 = p2.add_run(); r2.text = body
    r2.font.name = "Arial"; r2.font.size = Pt(14); r2.font.color.rgb = C_DARK


def _set_notes(slide: Any, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def build_all() -> None:
    p3 = metric_dir("sub-08_phase3_audit.json")
    p4c = metric_dir("sub-08_phase4c_brain_clip.json")
    p5u = metric_dir("phase5_unified_val.json")
    p5l = metric_dir("phase5_loso_val.json")
    p7v = metric_dir("phase7_val_sweep.json")
    p8r = metric_dir("phase8_test_retrieval_biology.json")
    p8l = metric_dir("phase8_test_reconstruction_ladder.json")
    p8u = metric_dir("phase8_test_uncertainty_memorization.json")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    md_slides: List[Dict[str, Any]] = []

    def new_slide(num: str, title: str, bullets: List[str], notes: str, subtitle: str = "", accent: RGBColor = C_BLUE) -> Any:
        s = prs.slides.add_slide(blank)
        _add_bg_and_header(s, title, subtitle=subtitle, badge=f"Slide {num}", accent=accent)
        _set_notes(s, notes)
        md_slides.append({"num": num, "title": title, "subtitle": subtitle, "bullets": bullets, "notes": notes})
        return s

    # 1. Title
    s1 = new_slide("1", "NeuroAlign-LDM: Turning Brain Signals Back into Images", [], "Introduce the two-pathway EEG-to-image decoder and strict honesty controls.", subtitle="Non-invasive THINGS-EEG2 decoding on a 6 GB laptop GPU | Team Presentation (Nov 2026)")
    _add_bullets(s1, 0.55, 1.25, 12.2, 1.35, [
        "Decodes 200 unseen object concepts from scalp EEG alone (k=80 test).",
        "Two EEG windows feed frozen Stable Diffusion 1.5 without text prompts.",
        "Measured with independent scorers, fake-EEG controls, and Brain-Attributable Gain (BAG).",
    ], font_pt=16)
    _add_fig(s1, "hero_strip.png", 0.45, 2.95, w=12.4)

    # 2. Interactive Game
    s2 = new_slide("2", "Can You Tell What a Person Saw from Brainwaves?", [
        "Audience plays 5 real unseen THINGS-EEG2 test rounds.",
        "Each round shows ERP (averaged brain response) and 170 ms topomap.",
        "Includes at least one honest miss where visually close distractors win.",
    ], "Run game.html interactively: compare audience intuition against Brain-CLIP.")
    _add_bullets(s2, 0.55, 1.3, 12.0, 2.0, md_slides[-1]["bullets"], font_pt=17)
    _add_link_button(s2, 0.55, 3.6, 5.2, 0.9, "Open Interactive Game (./demo_bundle/game.html)", "./demo_bundle/game.html", C_GREEN)
    _add_fig(s2, "D3_sample_strip_erp.png", 6.1, 3.25, w=6.8)

    # 3. Project Question
    s3 = new_slide("3", "How Much of a Seen Image Can Scalp EEG Recover Honestly?", [
        "Q1 Time: Which EEG windows carry layout versus object meaning?",
        "Q2 Generalise: Does decoding transfer to unseen concepts and people?",
        "Q3 Honesty: How much comes from the brain versus diffusion guesswork?",
    ], "We do not ask whether the AI can draw a nice picture. It always can. We ask whether the picture came from the brain.")
    _add_card(s3, 0.55, 1.30, 12.2, 1.55, "Core Research Question", "Can scalp EEG be mapped into a frozen latent diffusion model to reconstruct seen photos, while separating brain signal from generator hallucination?", C_BLUE)
    _add_card(s3, 0.55, 3.30, 3.85, 2.75, "1. When (Clock)", "Isolate early layout (50-250 ms) from late meaning (0-600 ms / 150-350 ms probe).", C_GREEN)
    _add_card(s3, 4.75, 3.30, 3.85, 2.75, "2. Generalise (Two Heads)", "Zero-overlap 200 unseen concepts plus leave-one-subject-out transfer.", C_BLUE)
    _add_card(s3, 8.95, 3.30, 3.85, 2.75, "3. Honesty (Balance Scale)", "Score with unseen backbones, shuffled controls, and BAG causality.", C_PURPLE)

    # 4. Purpose & Goals
    s4 = new_slide("4", "Cheap, Fast Brain Decoding Measured Without Fooling Ourselves", [
        "Decode: identify which of 200 unseen concepts a person viewed.",
        "Reconstruct: guide frozen SD 1.5 using EEG alone, empty prompt.",
        "Measure: use independent metrics, fake controls, and Brain-Attributable Gain.",
        "Deploy: train under 4 GB VRAM with an offline demo.",
    ], "If decoding is to help patients one day, we first need to trust the numbers.")
    tiles = [
        ("1. Decode", "200-way unseen retrieval\n44.5% test k=80 (89x chance)\n(chance = 0.5%)", C_BLUE),
        ("2. Reconstruct", "Frozen SD 1.5 + IP-Adapter\nEarly SDEdit layout\nZero text prompts", C_GREEN),
        ("3. Measure", "OpenAI ViT-L/14, AlexNet,\nInception, EffNet, ResNet-50\nBAG causality score", C_PURPLE),
        ("4. Deploy", "3.93 GB peak on RTX 4050\nRuns on 6 GB GPU\nSingle-file HTML offline demo", C_ORANGE),
    ]
    for ti, (h, b, col) in enumerate(tiles):
        _add_card(s4, 0.55 + ti * 3.12, 2.2, 2.95, 3.6, h, b, col)

    # 5. Dataset Divider
    s5 = new_slide("5", "Dataset: THINGS-EEG2 (Gifford et al., NeuroImage 2022)", [
        "10 healthy adults viewed 16,740 natural object photos at 5 Hz.",
        "Fixed public 200-concept test split enables direct benchmark comparisons.",
    ], "Visual divider introducing the THINGS-EEG2 stimulus database.")
    _add_fig(s5, "stimuli_mosaic_12.png", 0.55, 1.35, w=12.2)

    # 6. Dataset Purpose & Collection
    s6 = new_slide("6", "10 People Watched 16,740 Photos at 5 Images per Second", [
        "10 participants, 4 sessions each, 63 channels at 1,000 Hz.",
        "RSVP (rapid serial presentation): 100 ms image, 100 ms blank.",
        "Catch trials with event code 99999 dropped cleanly before splitting.",
        "Fine 5 ms timing lets early layout separate from late meaning.",
    ], "Notice neighbour photos enter +200/+400 ms inside a 1-second epoch.")
    _add_bullets(s6, 0.55, 1.25, 12.2, 1.8, md_slides[-1]["bullets"], font_pt=15)
    _add_fig(s6, "D1_rsvp_timeline.png", 0.55, 3.15, w=12.2)

    # 7. Dataset Contents
    s7 = new_slide("7", "From Raw Recordings to Concept-Disjoint Clean Tensors", [
        "Train (1,454 concepts), Val (200), Test (200) share zero concepts.",
        "Formats: float16 mmap .npy EEG, .jpg photos, splits.json caches.",
    ], "Unit tests verify zero concept overlap and SHA-256 locks sub-08 test EEG.")
    _add_table(s7, 0.55, 1.25, 12.2, 1.9,
               ["Split", "Concepts", "Unique Images", "Repeats/Image", "Our Role"],
               [["Train", "1,454", "14,540", "4", "Fit all models & MVNN"],
                ["Validation", "200", "2,000", "4", "Tune & lock settings"],
                ["Test (official)", "200", "200", "80", "SHA-256 locked; one final run"]], font_pt=13)
    _add_fig(s7, "D2_data_flow.png", 0.55, 3.30, w=12.2)

    # 8. Related Work
    s8 = new_slide("8", "We Built on Six Key fMRI and EEG Papers", [
        "Adapted two-pathway layout+meaning and diffusion prior from fMRI.",
        "Matched NICE (13.8% 200-way test) and added leak/honesty controls.",
    ], "Tools: SD 1.5, IP-Adapter, SDEdit, Rectified Flow, OpenCLIP, MVNN, Noise2Noise.")
    _add_table(s8, 0.55, 1.20, 12.2, 2.8,
               ["Work", "What It Does", "What We Took"],
               [["Takagi & Nishimoto (CVPR 2023)", "Early vs higher fMRI cortex to SD", "Two-pathway layout + meaning"],
                ["Ozcelik Brain-Diffuser (2023)", "VDVAE coarse image refined by SD", "Brain-made SDEdit start latent"],
                ["MindEye / MindEye2 (2023-24)", "Brain->CLIP + prior + subject adapters", "Flow prior & subject adapters"],
                ["Song et al. NICE (ICLR 2024)", "EEG contrastive 200-way THINGS benchmark", "13.8% test benchmark gate"],
                ["Li et al. ATM (NeurIPS 2024)", "EEG encoder + IP-Adapter paths", "IP-Adapter semantic routing"],
                ["Bai DreamDiffusion (2023)", "EEG->SD on block-design EEG", "Strict leak & shuffle controls"]], font_pt=11)
    _add_fig(s8, "R1_related_work_timeline.png", 0.85, 4.15, w=11.6)

    # 9. Why Not fMRI
    s9 = new_slide("9", "Why EEG Instead of fMRI? EEG Sees Millisecond Timing", [
        "fMRI spatial resolution is higher, but 1-2 s blood delay blends events.",
        "EEG resolves 5 ms steps needed to separate early vs late visual streams.",
    ], "We accept lower spatial fidelity from EEG and quantify it honestly.")
    _add_table(s9, 0.85, 1.8, 11.6, 4.0,
               ["Dimension", "EEG (Our Choice)", "fMRI"],
               [["Time Resolution", "1 ms native (5 ms bins @ 200 Hz)", "1-2 s hemodynamic lag"],
                ["Spatial Detail", "Low (skull volume conduction)", "High (millimetre voxels)"],
                ["Cost & Portability", "Low cost, headset / clinical cap", "Fixed multi-million MRI scanner"],
                ["Fits Our Question?", "YES: separates 50-250 ms vs >150 ms", "NO: too slow for 100 ms cascades"],
                ["Data Shape", "Compact 63 x 200 tensor per trial", "Large 3D whole-brain volumes"]], font_pt=15)

    # 10. EDA Discussion
    s10 = new_slide("10", "The Cleaned Signal Is Real, Visual, and Well Timed", [
        "Gate B passed 4/4 tests on sub-08 before training neural models.",
        "Pre-stimulus sits at 0.50% chance; visual decoding rises after +80 ms.",
        "17 posterior channels beat all-63 Ridge (9.0% vs 6.0%, test k=80 diagnostic).",
        "Brightness-only floor stays at 0.5% chance (200-way).",
    ], "Note: Phase 3 17-ch Ridge probe on test k=80 was a one-off biological diagnostic; no hyperparameter came from test.")
    _add_fig(s10, "E1_biological_validity.png", 0.45, 1.25, w=9.2)
    _add_bullets(s10, 9.8, 1.35, 3.2, 5.2, md_slides[-1]["bullets"], font_pt=14)

    # 11. EDA Decisions
    s11 = new_slide("11", "The Data Chose Our Preprocessing and Window Settings", [
        "ICA and -200..0 ms baseline lift genuine split-half noise ceiling (0.392).",
        "No-MVNN ceiling (0.751) is inflated by raw cross-channel covariance.",
        "RSVP k+1 image leaks >350 ms, capping late probe window at 350 ms.",
        "Strong channel correlation (|offdiag|=0.025 vs 0.001) justifies 1-3M encoders.",
    ], "We did not guess our time windows from papers; early & late overlap across the N170 peak.")
    _add_table(s11, 0.55, 1.25, 12.2, 2.35,
               ["Audit Test", "Verified Result (sub-08)", "Locked Decision"],
               [["ICA blink removal", "0.392 default > 0.374 no-ICA peak r_sb", "FastICA ON (1-3 components)"],
                ["Baseline (-200..0 ms)", "0.392 default > 0.370 no-baseline peak", "Baseline correction ON"],
                ["MVNN whitening", "0.751 raw cov inflation -> 0.392 whitened", "Train-only Ledoit-Wolf MVNN"],
                ["Sliding & RSVP probes", "Signal >80 ms; k+1 overlap after 350 ms", "Early 50-250 ms; probe cap 350 ms"]], font_pt=11)
    _add_fig(s11, "E2_noise_ceiling_and_corr.png", 0.55, 3.75, w=12.2)

    # 12. Pipeline Divider
    s12 = new_slide("12", "Our Pipeline: 8 Phases, 5 Hard Quality Gates", [
        "Every phase ended with a quantitative pass/fail check before unlocking the next.",
        "Optional fMRI teacher was skipped cleanly (no fMRI files needed or used).",
    ], "Overview divider into methodology.")
    _add_card(s12, 1.5, 2.4, 10.3, 2.8, "Discipline-First Design", "Phase 1 (Setup + Gate A) -> Phase 2-3 (Clean EEG + Gate B) -> Phase 4 (Pilot + Gate C) -> Phase 5 (10 Subjects) -> Phase 6 (Flow Prior + Gate D) -> Phase 7 (Val Sweep + Gate E) -> Phase 8 (One-Shot Test Lock).", C_BLUE)

    # 13. Phases
    s13 = new_slide("13", "Each Phase Passed a Gate Before Unlocking the Next Stage", [
        "Gate A: 3/3 leak tests; SD 1.5 bench 2.27 GB / 2.90 s/img (bs=2).",
        "Phase 6 trained 10.9M Rectified Flow on 581,600 noise-injected pairs.",
        "Gate E locked w_prior=1.5, w_sd=7.0, t_init=1.00 / 0.85 on Val-50 only.",
    ], "Corrected exact repo logs: 581,600 pairs (10 x 14,540 x 4) and 2.27-2.78 GB SD 1.5 benchmark VRAM.")
    _add_fig(s13, "P1_eight_phase_flow.png", 0.45, 1.25, w=12.4)

    # 14. Flow Diagram
    s14 = new_slide("14", "Two Pathways: Early EEG -> Layout, Late Brain-CLIP -> Meaning", [
        "Left lane: 17 posterior ch (50-250 ms) predict PCA-256 VAE layout (92.6% var).",
        "Right lane: Brain-CLIP (all 63 ch, 0-600 ms [40:160]) + Flow Prior (norm ~22.2).",
        "Both meet inside frozen SD 1.5 U-Net + IP-Adapter with empty text.",
    ], "Code verification confirmed Brain-CLIP consumes the full 0-600 ms window [40:160], while EarlyLayoutMLP uses 50-250 ms.")
    _add_fig(s14, "P2_test_architecture.png", 0.45, 1.25, w=12.4)

    # 15. Live Demo
    s15 = new_slide("15", "Live Interactive Explorer: Every Knob and Every Control", [
        "32 held-out sub-08 test trials with 200-way retrieval rank printed live.",
        "Sliders: CFG w_sd (1.5..7.0) and EEG repetitions k (1, 4, 16, 80).",
        "Toggles: Pathway (Dual / Semantic / No-Prior / Layout) + Honesty BAG + 12-Step tour.",
    ], "Launch ./demo_bundle/demo_panel.html or Streamlit app/valli_demo.py.")
    _add_bullets(s15, 0.55, 1.3, 6.2, 2.8, md_slides[-1]["bullets"], font_pt=16)
    _add_link_button(s15, 0.55, 4.4, 5.6, 0.9, "Open Offline Demo Panel (./demo_bundle/demo_panel.html)", "./demo_bundle/demo_panel.html", C_BLUE)
    _add_fig(s15, "B17_ambiguity_variance_maps.png", 6.8, 1.4, w=6.1)

    # 16. Results Divider
    s16 = new_slide("16", "Analysis & Results: Validation to One-Shot Locked Test", [
        "Zero weights or settings changed after opening sub-08/test_eeg.npy.",
        "Next three slides cover retrieval, scaling, reconstruction, and honesty BAG.",
    ], "Results section divider.")
    _add_card(s16, 1.5, 2.3, 10.3, 2.9, "Locked One-Shot Test Highlights (200 Unseen Concepts, chance = 0.5%)", "Retrieval: 42.0% Top-1 (FT) & 44.5% (5-Ensemble) at k=80 (3x NICE 13.8%).\nGeneration: 80.5% ViT-L/14 2-way, 92.3% AlexNet(5) 2-way (chance = 50%).\nAttribution: BAG = 0.613 (ViT-L 2-way), Dual PixCorr64 BAG = 0.925 (p = 2.7e-7).", C_GREEN)

    # 17. Results 1: Decoding
    s17 = new_slide("17", "EEG Picks the Right Concept ~60x (Val) to 89x (Test) Above Chance", [
        "Val k=4: Pilot 21.7% -> Unified 29.7% -> Fine-tuned 30.0% (chance 0.5%).",
        "Test k=80: sub-08 42.0% FT / 44.5% Ensemble; 10-sub mean 31.8% vs NICE 13.8%.",
        "Closest test quartile Q1 scores 54.0% Top-1 / 89.9% ViT-L 2-way.",
    ], "Remember 29.7%/30.0% are validation k=4; fair test-to-test comparison with NICE (13.8%, k=80) is our 42.0%-44.5% test k=80.")
    _add_fig(s17, "A1_retrieval_scaling.png", 0.45, 1.25, w=12.4)

    # 18. Results 2: Scaling & LOSO
    s18 = new_slide("18", "More People Help Every Subject; New People Need >= 50 Calibration Trials", [
        "Multi-subject training raises sub-08 val k=4 by +8 pts (10-sub mean 22.65%).",
        "Held-out sub-10 decodes zero-shot at 10.75% val (21.5x chance; 12.0% test k=80).",
        "Few-shot K=20 dips (7.36% val) due to overfitting; K>=50 recovers, K=200 hits 12.88%.",
    ], "Training across 10 people lifts clean subjects substantially, while a new subject needs at least 50 trials for stable adaptation.")
    _add_fig(s18, "A2_subject_scaling_loso.png", 0.45, 1.25, w=12.4)

    # 19. Results 3: Generation & Honesty
    s19 = new_slide("19", "Reconstructions Follow the Brain, Proven by Non-Circular BAG", [
        "Dual SDEdit (t=0.85) lifts PixCorr64 (0.131 -> 0.179) while keeping 80.5% ViT-L 2-way.",
        "Shuffled & Noise controls stay near 50% 2-way chance; BAG ViT-L = 0.613 (p=7.8e-28).",
        "Nearest-train checks show novel synthesis (11/200 near-copies >0.75 PixCorr).",
    ], "Left grid shows 6 unseen test concepts with an explicit honest failure case; right panels quantify BAG and independent metrics.")
    _add_fig(s19, "A3_reconstruction_grid.png", 0.45, 1.25, w=5.6)
    _add_fig(s19, "A4_bag_and_metrics.png", 6.2, 1.65, w=6.7)

    # 20. Milestones & Novelty
    s20 = new_slide("20", "Six Contributions, Five Quality Gates Passed Under 4 GB VRAM", [
        "1. Data-driven time split: 50-250 ms layout + 0-600 ms Brain-CLIP.",
        "2. Brain-Attributable Gain (BAG): causal attribution vs shuffled & oracle.",
        "3. Strictly non-circular eval across 8 independent metrics.",
        "4. Noise-trained 10.9M Flow Prior preserving norm ~22.2.",
        "5. Dual uncertainty: ensemble u_pred + 8-seed u_img (0.810 failure AUROC).",
    ], "Peak test VRAM was 3.93 GB; zero unit tests failed across 22 phase tests + test lock verified.")
    _add_bullets(s20, 0.55, 1.3, 6.2, 5.4, md_slides[-1]["bullets"] + ["6. Leak-proof SHA-256 test protocol & offline HTML demo."], font_pt=14)
    _add_fig(s20, "M1_gate_timeline.png", 6.85, 1.4, w=6.0)

    # 21. Applications
    s21 = new_slide("21", "Applications: From Immediate Research Auditing to Long-Term Clinical BCI", [
        "Near-term use: neuroscience timing assay, hallucination auditing, outreach.",
        "Ethics: brain data is intimate—requires consent, local compute, right to delete.",
    ], "Keep clear boundary between validated passive research tools now and future mental-imagery clinical BCI.")
    _add_table(s21, 0.55, 1.45, 12.2, 4.3,
               ["Horizon", "Research & Engineering", "People & Clinic"],
               [["Now (Validated)", "Visual latency assay (early layout vs late meaning); BAG auditing of brain-AI decoders for hallucination.", "Interactive zero-GPU outreach & teaching demo (game.html + demo_panel.html)."],
                ["Later (Future R&D)", "Objective visual-cortex diagnostic checks (agnosia / stroke recovery) paired with uncertainty flags.", "Assistive communication BCI for locked-in patients (requires imagined speech/vision & wearable dry EEG)."]], font_pt=14)
    _add_card(s21, 0.55, 6.0, 12.2, 0.9, "Neuroethics Commitment", "Raw EEG is biometric and private: production systems require explicit consent, strict on-device processing, and immediate deletion rights.", C_RED)

    # 22. Future Scope
    s22 = new_slide("22", "Next Steps: Human Study, fMRI Teacher, Imagery & Foundation EEG", [
        "Next: run human perceptual matching study and A/B test optional fMRI teacher.",
        "Expand: mental imagery decoding and 8-16 channel real-time headsets.",
        "Rethink: learn soft attention windows end-to-end; fix K=20 calibration dip.",
    ], "Clear 3-column roadmap beyond the locked Phase 8 deliverable.")
    cols22 = [
        ("Next (Immediate)", "- Human 2AFC perceptual evaluation on test outputs.\n- A/B test optional fMRI teacher.\n- Release offline team reproducibility archive.", C_BLUE),
        ("Expand (New Modalities)", "- Decode mental imagery and memory recall.\n- Real-time low-channel (8-16 ch) wearables.\n- Newer SDXL / video diffusion backbones.", C_GREEN),
        ("Rethink (Architecture)", "- Learn temporal attention instead of fixed cuts.\n- Cross-dataset EEG foundation pretraining.\n- Robust few-shot adapter below K=20.", C_PURPLE),
    ]
    for ci, (h, b, col) in enumerate(cols22):
        _add_card(s22, 0.55 + ci * 4.15, 1.65, 3.9, 4.6, h, b, col)

    # 23. Q&A
    s23 = new_slide("23", "Questions & Open Discussion", [
        "All code, metrics, figures, and offline demo/game run with zero GPU.",
        "sub-08/test_eeg.npy SHA-256 verified unchanged end-to-end.",
    ], "Keep hero visual and offer live clicks into demo_panel.html or game.html during Q&A.")
    _add_fig(s23, "hero_strip.png", 0.45, 1.45, w=12.4)
    _add_link_button(s23, 2.2, 5.75, 4.2, 0.85, "Launch Demo Panel", "./demo_bundle/demo_panel.html", C_BLUE)
    _add_link_button(s23, 6.9, 5.75, 4.2, 0.85, "Launch Brain Game", "./demo_bundle/game.html", C_GREEN)

    # ---------------- BACKUP SLIDES (B1 - B6) ----------------
    b1 = new_slide("Backup-1", "Master 10-Rung Progressive Ablation Table (Test N=200)", [
        "Full progression from Early Layout VAE -> Brain-CLIP -> Flow Prior -> Dual SDEdit -> Controls.",
    ], "Reference table for panel questions on individual component contributions.")
    _add_fig(b1, "B18_master_ablation_table.png", 0.45, 1.35, w=12.4)

    b2 = new_slide("Backup-2", "Phase 4 Loss Ablation, Layout PCA-256, and Denoiser Audit", [
        "Masked InfoNCE + 0.1 cosine won (21.73%); N2N denoiser degraded Top-1 and was excluded.",
    ], "Details on Phase 4 architectural & objective selection.")
    _add_fig(b2, "B4_loss_ablation.png", 0.45, 1.35, w=6.0)
    _add_fig(b2, "B10_denoiser_and_anomaly.png", 6.75, 1.35, w=6.0)

    b3 = new_slide("Backup-3", "Biological Saliency, Occlusion, Rank, and Shuffled Controls", [
        "100-400 ms occlusion causes largest retrieval drop; posterior saliency dominates 2.32x-3.33x.",
    ], "Biological plausibility checks from Gate C.")
    _add_fig(b3, "B6_saliency_and_occlusion.png", 0.45, 1.4, w=7.2)
    _add_fig(b3, "B7_effective_rank.png", 7.85, 1.4, w=5.0)

    b4 = new_slide("Backup-4", "Flow Prior Norm Restoration, Obedience, and Val-50 1D Sweeps", [
        "15-step Rectified Flow restores ~22.2 norm; B15 shows measured 1D validation slices.",
    ], "Phase 6-7 prior & hyperparameter lock justification without inventing off-axis grid points.")
    _add_fig(b4, "B12_flow_norm_restoration.png", 0.45, 1.35, w=5.4)
    _add_fig(b4, "B15_val_sweep_1d_slices.png", 6.0, 1.45, w=6.9)

    b5 = new_slide("Backup-5", "Uncertainty Calibration & Anti-Memorization Checks", [
        "8-seed u_img achieves 0.810 failure AUROC; nearest-train comparison rules out blind copying.",
    ], "Phase 8 reliability & memorization evidence.")
    _add_fig(b5, "B16_uncertainty_and_snr.png", 0.45, 1.45, w=6.1)
    _add_fig(b5, "B9_nearest_train_memorization.png", 6.75, 1.45, w=6.1)

    b6 = new_slide("Backup-6", "Glossary of Key Terms & Chance Baselines", [
        "Quick reference definitions for non-EEG and non-ML panelists.",
    ], "Keep visible if questions ask for metric definitions.")
    _add_table(b6, 0.55, 1.35, 12.2, 5.2,
               ["Term", "Plain-English Definition"],
               [["ERP", "Event-Related Potential: EEG voltage waveform averaged across stimulus repeats."],
                ["MVNN", "Multivariate Noise Normalization: Ledoit-Wolf noise covariance whitening fit on train only."],
                ["RSVP", "Rapid Serial Visual Presentation: 100 ms image + 100 ms blank (5 Hz stream)."],
                ["Rectified Flow", "15-step ODE moving unit Brain-CLIP embeddings onto real OpenCLIP ViT-H/14 norm (~22.2)."],
                ["SDEdit", "Start diffusion denoising from a noisy EEG-predicted 4x16x16 VAE layout at t_init=0.85."],
                ["BAG(M)", "Brain-Attributable Gain: (M_real - M_shuffled) / (M_oracle - M_shuffled)."],
                ["Chance Baselines", "200-way = 0.5%, 50-way = 2.0%, 2-way pairwise = 50.0%."]], font_pt=13)

    out_pptx = VALLI_ROOT / "slides.pptx"
    prs.save(out_pptx)

    # Write companion slides.md
    md_lines = [
        "# NeuroAlign-LDM — 23-Slide Presentation Deck + 6 Backup Slides",
        "",
        "Generated strictly from verified repository logs (`outputs/metrics/*.json`, `configs/*.yaml`, audit bundles) under `outputs/valli_presentation/`.",
        "",
    ]
    for sl in md_slides:
        md_lines.append(f"## Slide {sl['num']}: {sl['title']}")
        if sl["subtitle"]:
            md_lines.append(f"*{sl['subtitle']}*")
        md_lines.append("")
        for b in sl["bullets"]:
            md_lines.append(f"- {b}")
        md_lines.append("")
        md_lines.append(f"> **Say:** {sl['notes']}")
        md_lines.append("")
    out_md = VALLI_ROOT / "slides.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_TEST_SHA256, f"test_eeg SHA256 changed: {sha}"
    print(f"Saved {out_pptx} ({len(prs.slides)} slides, {out_pptx.stat().st_size / 1e6:.2f} MB) and {out_md}")


if __name__ == "__main__":
    build_all()
