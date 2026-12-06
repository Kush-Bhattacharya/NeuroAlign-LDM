"""Generate 5 publication-grade 300-DPI conceptual diagrams for the NeuroAlign-LDM Research Paper."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.utils.paths import PATHS

OUT_DIR = PATHS.outputs / "research_paper" / "generated_diagrams"

# Colorblind-safe academic palette specified for paper conceptual schematics
PAL = {
    "navy": "#0F172A",
    "teal": "#0F766E",
    "indigo": "#4338CA",
    "slate": "#475569",
    "amber": "#D97706",
    "navy_bg": "#F1F5F9",
    "teal_bg": "#CCFBF1",
    "indigo_bg": "#EEF2FF",
    "amber_bg": "#FEF3C7",
    "slate_bg": "#F8FAFC",
    "border": "#334155",
    "muted": "#64748B",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": PAL["navy"],
            "axes.edgecolor": PAL["slate"],
        }
    )


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    fc: str = "#F8FAFC",
    ec: str = "#0F172A",
    lw: float = 1.6,
    title_fs: float = 10.5,
    body_fs: float = 8.8,
    ls: str = "-",
    title_col: str = "#0F172A",
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=body_fs, color=PAL["navy"])
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=title_col)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, label: str = "", col: str = "#334155", ls: str = "-") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.40", color=col, lw=1.6, linestyle=ls),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.14, label, ha="center", va="bottom", fontsize=8.3, color=PAL["slate"], bbox=dict(fc="white", ec="none", pad=1.0))


def _save(fig: plt.Figure, filename: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Anatomical & Temporal Human Visual Processing Cascade (0-600 ms)
# ---------------------------------------------------------------------------
def build_fig01_visual_cascade() -> Path:
    fig = plt.figure(figsize=(13.2, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.55, 1.0], wspace=0.10)

    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title("Human Cortical Visual Processing Cascade & Dual-Pathway EEG Mapping (0–600 ms)", fontsize=13.5, fontweight="bold", pad=10)

    stages = [
        (0.2, 4.9, 2.6, 2.3, "0–50 ms\nRetina → LGN", "Phototransduction &\nthalamic relay\n(pre-cortical)", PAL["slate_bg"], PAL["slate"]),
        (3.2, 4.9, 2.7, 2.3, "60–100 ms (P100)\nPrimary V1", "O1, Oz, O2 occipital\nRetinotopic edges, contrast\n(peak 110 ms)", PAL["teal_bg"], PAL["teal"]),
        (6.3, 4.9, 2.6, 2.3, "100–150 ms\nV2 / V3 / V4", "Contours, curvature,\ntexture & figure-ground\nsilhouette", PAL["teal_bg"], PAL["teal"]),
        (9.3, 4.9, 2.8, 2.3, "150–350 ms (N170)\nVentral 'What'", "PO7/8, P7/8, IT cortex\nFFA, PPA, EBA categories\n(peak 175 ms)", PAL["indigo_bg"], PAL["indigo"]),
        (12.4, 4.9, 2.6, 2.3, "300–600 ms (P300)\nCentral-Parietal", "Cz, Pz, CP1, CP2\nConceptual integration &\nrecognition", PAL["amber_bg"], PAL["amber"]),
    ]
    for x, y, w, h, tit, bod, fc, ec in stages:
        _box(ax, x, y, w, h, tit, bod, fc=fc, ec=ec, title_fs=9.6, body_fs=7.9)
    for x1, x2 in [(2.84, 3.16), (5.94, 6.26), (8.94, 9.26), (12.14, 12.36)]:
        _arrow(ax, x1, 6.05, x2, 6.05)

    # Brackets & pathway mapping cleanly separated horizontally
    ax.plot([3.2, 8.9], [4.25, 4.25], color=PAL["teal"], lw=2.5)
    ax.plot([3.2, 3.2], [4.25, 4.82], color=PAL["teal"], lw=2.0)
    ax.plot([8.9, 8.9], [4.25, 4.82], color=PAL["teal"], lw=2.0)
    _box(
        ax, 0.3, 1.35, 6.8, 2.05,
        "Early Structural Layout Pathway ([50, 250] ms)",
        "17 posterior visual channels → EarlyLayoutMLP (547k)\n→ PCA-256 → SD-VAE 4×16×16 anchor (SDEdit t_init = 0.85)",
        fc=PAL["teal_bg"], ec=PAL["teal"], title_fs=9.8, body_fs=8.4,
    )
    _arrow(ax, 5.2, 4.25, 4.0, 3.46, "coarse geometry", col=PAL["teal"])

    ax.plot([9.3, 15.0], [4.25, 4.25], color=PAL["indigo"], lw=2.5)
    ax.plot([9.3, 9.3], [4.25, 4.82], color=PAL["indigo"], lw=2.0)
    ax.plot([15.0, 15.0], [4.25, 4.82], color=PAL["indigo"], lw=2.0)
    _box(
        ax, 7.6, 1.35, 7.4, 2.05,
        "Late Semantic Brain-CLIP Pathway ([0, 600] ms)",
        "All 63 ch [40:160] → Spatiotemporal Adapter + Brain-CLIP (2.53M)\n→ Rectified Flow Prior (10.92M) → IP-Adapter guidance",
        fc=PAL["indigo_bg"], ec=PAL["indigo"], title_fs=9.8, body_fs=8.4,
    )
    _arrow(ax, 12.1, 4.25, 11.4, 3.46, "concept identity", col=PAL["indigo"])
    ax.text(0.3, 0.45, "Note: Early [50, 250] ms & Late [150, 350] ms probes overlap across N170, bridging silhouette layout to semantic identity.", fontsize=8.8, color=PAL["slate"], style="italic")

    # Right panel: Stylized 4-zone scalp cap schematic
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(-1.45, 1.45)
    ax2.set_ylim(-1.6, 1.55)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("63-Ch Scalp Zones", fontsize=12.5, fontweight="bold", pad=10)

    head = mpatches.Circle((0, 0), 1.05, facecolor="#FFFFFF", edgecolor=PAL["navy"], lw=2.2)
    ax2.add_patch(head)
    nose = mpatches.Polygon([[-0.12, 1.04], [0, 1.20], [0.12, 1.04]], closed=True, facecolor="white", edgecolor=PAL["navy"], lw=2.0)
    ax2.add_patch(nose)
    ax2.add_patch(mpatches.Ellipse((-1.08, 0), 0.12, 0.32, fc="white", ec=PAL["navy"], lw=1.6))
    ax2.add_patch(mpatches.Ellipse((1.08, 0), 0.12, 0.32, fc="white", ec=PAL["navy"], lw=1.6))

    zones = [
        (0.0, 0.66, 0.72, 0.36, "Frontal (EOG Risk)\nFp1, Fp2, Fz, F3/4", PAL["amber_bg"], PAL["amber"]),
        (0.0, 0.05, 0.86, 0.42, "Central-Parietal\nCz, Pz, CP1/CP2", PAL["slate_bg"], PAL["slate"]),
        (0.0, -0.43, 0.96, 0.34, "Parieto-Occipital\nPO7/8, PO3/4, P7/8", PAL["indigo_bg"], PAL["indigo"]),
        (0.0, -0.80, 0.68, 0.25, "Occipital V1\nO1, Oz, O2", PAL["teal_bg"], PAL["teal"]),
    ]
    for cx, cy, ew, eh, lbl, fc, ec in zones:
        ax2.add_patch(mpatches.Ellipse((cx, cy), ew * 1.4, eh * 1.15, fc=fc, ec=ec, lw=1.6, alpha=0.92))
        ax2.text(cx, cy, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=PAL["navy"])
    ax2.text(0, -1.35, "Top view (nose up, standard_1005)", ha="center", va="center", fontsize=8.8, color=PAL["slate"])

    return _save(fig, "fig01_neuro_visual_cascade.png")


# ---------------------------------------------------------------------------
# Figure 2: THINGS-EEG2 RSVP Protocol & Epoching Diagram (Gifford et al., 2022)
# ---------------------------------------------------------------------------
def build_fig02_rsvp_protocol() -> Path:
    fig, ax = plt.subplots(figsize=(12.6, 5.8))
    ax.set_xlim(-0.3, 14.5)
    ax.set_ylim(-0.3, 6.9)
    ax.axis("off")
    ax.set_title("THINGS-EEG2 Rapid Serial Visual Presentation (RSVP) & Trial Epoching (Gifford et al., 2022)", fontsize=13.5, fontweight="bold", pad=10)

    # Top row: single 20-image burst sequence (~7,500 ms total)
    _box(ax, 0.2, 3.6, 1.8, 2.2, "Pre-Burst\nBlank", "750 ms gray\n+ fixation bull's-eye", fc=PAL["slate_bg"], ec=PAL["slate"], title_fs=10.0)
    burst = mpatches.FancyBboxPatch((2.3, 3.4), 7.6, 2.6, boxstyle="round,pad=0.05,rounding_size=0.14", fc="#FFFFFF", ec=PAL["navy"], lw=2.0)
    ax.add_patch(burst)
    ax.text(6.1, 5.75, "4,000 ms 5 Hz RSVP Burst: 20 Images × (100 ms ON + 100 ms Blank ISI = 200 ms SOA)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PAL["navy"])

    tiles = [
        (2.5, "Img 1\n100ms", PAL["teal_bg"], PAL["teal"]),
        (3.5, "Blank\n100ms", "#F1F5F9", PAL["slate"]),
        (4.5, "Img 2\n100ms", PAL["teal_bg"], PAL["teal"]),
        (5.5, "...", "#FFFFFF", PAL["muted"]),
        (6.4, "Catch*\n99999", PAL["amber_bg"], PAL["amber"]),
        (7.4, "Blank\n100ms", "#F1F5F9", PAL["slate"]),
        (8.4, "Img 20\n100ms", PAL["indigo_bg"], PAL["indigo"]),
    ]
    for tx, tlbl, tfc, tec in tiles:
        _box(ax, tx, 3.95, 0.88, 1.35, tlbl, fc=tfc, ec=tec, lw=1.2, title_fs=8.5)
    ax.text(6.1, 3.62, "Central bull's-eye gaze anchor overlaid on all frames | *Catch code 99999 dropped cleanly", ha="center", va="center", fontsize=8.3, color=PAL["slate"])

    _box(ax, 10.2, 3.6, 1.7, 2.2, "Post-Burst\nBlank", "750 ms gray\nbuffer", fc=PAL["slate_bg"], ec=PAL["slate"], title_fs=10.0)
    _box(ax, 12.2, 3.6, 2.1, 2.2, "Blink & Response\nWindow (2,000 ms)", "'Blink first, then\npress YES / NO'", fc=PAL["amber_bg"], ec=PAL["amber"], title_fs=9.6)

    for x1, x2 in [(2.04, 2.26), (9.94, 10.16), (11.94, 12.16)]:
        _arrow(ax, x1, 4.70, x2, 4.70)

    # Bottom: Epoching & SNR scaling callout (with clean STIX mathtext, zero missing glyphs)
    ax.annotate("", xy=(4.9, 2.75), xytext=(4.9, 3.36), arrowprops=dict(arrowstyle="->", color=PAL["indigo"], lw=2.0, ls="--"))
    _box(
        ax, 0.2, 0.25, 14.1, 2.4,
        "1,000 ms Epoch Slicing Around Each Non-Catch Trigger → SNR Averaging Physics",
        "Epoch Span: -200 ms Baseline (pre-stim calibration) to +800 ms Post-Onset → Resampled 1,000 → 200 Hz (63 × 200 tensor)\n"
        "Train Split: 1,454 concepts (14,540 imgs × R=4 reps) | Val Split: 200 concepts (2,000 imgs × R=4) | Test Split: 200 unseen concepts × R=80\n"
        r"Total: 82,160 trials/subject across 4 sessions | Evoked SNR scales as $\mathrm{SNR} \propto \sqrt{R}$ (motivating sub-averaging $k \in \{1,2,3,4\}$)",
        fc=PAL["navy_bg"], ec=PAL["navy"], title_fs=10.8, body_fs=9.2,
    )
    return _save(fig, "fig02_rsvp_data_collection.png")


# ---------------------------------------------------------------------------
# Figure 3: Zero-Leakage 8-Stage Raw EEG Preprocessing Architecture
# ---------------------------------------------------------------------------
def build_fig03_preprocessing_pipeline() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    ax.set_title("Zero-Leakage 8-Stage Raw 63-Channel EEG Preprocessing Architecture (sub-01 to sub-10)", fontsize=13.5, fontweight="bold", pad=10)

    # Row 1 (Stages 1-4 left to right)
    _box(ax, 0.2, 4.9, 3.0, 1.9, "Stage 1: Raw & Units", "sub-XX (~12 GB, 1,000 Hz)\nµV → V check (std > 1e-2)\nstandard_1005 montage", fc=PAL["slate_bg"], ec=PAL["navy"])
    _box(ax, 3.7, 4.9, 3.0, 1.9, "Stage 2: Notch Filter", "Zero-phase notch at\n50 Hz & 100 Hz\n(European mains + harmonic)", fc=PAL["teal_bg"], ec=PAL["teal"])
    _box(ax, 7.2, 4.9, 3.2, 1.9, "Stage 3: 0.1–40 Hz FIR", "Zero-phase band-pass\napplied BEFORE resampling\n(anti-alias & EMG removal)", fc=PAL["teal_bg"], ec=PAL["teal"])
    _box(ax, 10.9, 4.9, 3.3, 1.9, "Stage 4: Bad-Ch & CAR", "Flag >4× or <0.1× std ch\nSpherical spline interp\nCommon Average Ref (CAR)", fc=PAL["indigo_bg"], ec=PAL["indigo"])

    for x1, x2 in [(3.24, 3.66), (6.74, 7.16), (10.44, 10.86)]:
        _arrow(ax, x1, 5.85, x2, 5.85)

    # Side branch: pre_ica_sample.npy
    _box(ax, 10.9, 2.75, 3.3, 1.45, "Side Branch: Blink Cache", "pre_ica_sample.npy (≤500\nhigh-frontal-var epochs)\nFor Anomaly AE real-blink eval", fc=PAL["amber_bg"], ec=PAL["amber"], title_fs=9.6, body_fs=8.4)
    _arrow(ax, 12.55, 4.86, 12.55, 4.26, col=PAL["amber"], ls="--")

    # Row 2 (Stages 5-8 right to left or clean top-to-bottom wrap: Stages 5 -> 8 left to right)
    ax.plot([10.9, 10.3, 10.3, 0.2, 0.2], [5.3, 5.3, 4.5, 4.5, 2.65], color=PAL["slate"], lw=1.4, ls="--")
    _arrow(ax, 0.2, 2.7, 0.2, 2.26, col=PAL["slate"])

    _box(ax, 0.2, 0.4, 3.1, 1.85, "Stage 5: Guarded FastICA", "20 comps on 1 Hz HP copy\nReject frontal Fp1/Fp2 links\nCapped at 1–3 components", fc=PAL["indigo_bg"], ec=PAL["indigo"])
    _box(ax, 3.7, 0.4, 3.2, 1.85, "Stage 6: Epoch & 200 Hz", "Slice [-0.2,+0.8] s; drop 99999\nSubtract [-0.2, 0.0] s baseline\nResample 1,000→200 Hz (63×200)", fc=PAL["teal_bg"], ec=PAL["teal"])
    _box(ax, 7.3, 0.4, 3.5, 1.85, "Stage 7: Train-Only MVNN", "LedoitWolf Σ_s fit STRICTLY on\n1,454 train concepts per session\nΣ^(-1/2) (eig_floor=1e-5) on all", fc=PAL["navy_bg"], ec=PAL["navy"])
    _box(ax, 11.2, 0.4, 3.0, 1.85, "Stage 8: Tensors (~1.6 GB)", "train (14540,4,63,200) fp16\nval (2000,4,63,200) fp32\ntest (200,80,63,200) SHA lock", fc=PAL["teal_bg"], ec=PAL["teal"])

    for x1, x2 in [(3.34, 3.66), (6.94, 7.26), (10.84, 11.16)]:
        _arrow(ax, x1, 1.32, x2, 1.32)

    return _save(fig, "fig03_eeg_preprocessing_pipeline.png")


# ---------------------------------------------------------------------------
# Figure 4: Complete Dual-Pathway NeuroAlign-LDM System Architecture
# ---------------------------------------------------------------------------
def build_fig04_master_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(13.0, 7.0))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.set_title("NeuroAlign-LDM Master Dual-Pathway Architecture, Tensor Shapes & Honesty Audit", fontsize=14.0, fontweight="bold", pad=10)

    # Input EEG
    _box(ax, 0.25, 3.6, 2.1, 1.9, "MVNN EEG Epoch", "Shape: (63, 200)\n200 Hz (-200..800 ms)\nSub-avg (k=1..4/80)", fc=PAL["slate_bg"], ec=PAL["navy"])

    # Top hygiene branch (wider box so long Check G text fits comfortably inside)
    _box(ax, 2.8, 6.7, 6.2, 1.5, "Hygiene Audit Branch (Diagnostic Only)", "Anomaly AE (96.9k): 0.9908 AUC blink detection\nN2N DAE (+3.01 dB SNR): EXCLUDED from Brain-CLIP (Check G)", fc=PAL["amber_bg"], ec=PAL["amber"], ls="--", title_fs=10.0, body_fs=8.5)
    _arrow(ax, 1.3, 5.55, 2.75, 7.2, col=PAL["amber"], ls="--")

    # Early structural pathway (middle-upper)
    _box(ax, 2.8, 4.45, 2.4, 1.5, "Early Layout Slice", "17 posterior ch\n[50, 250] ms -> (17, 40)", fc=PAL["teal_bg"], ec=PAL["teal"])
    _box(ax, 5.7, 4.45, 2.7, 1.5, "EarlyLayoutMLP", "547k params -> PCA-256\n-> (4, 16, 16) latent", fc=PAL["teal_bg"], ec=PAL["teal"])
    _box(ax, 8.9, 4.45, 2.4, 1.5, "SDEdit Init Latent", "Upsample (4, 64, 64)\n×0.18215; t_init=0.85/1.0", fc=PAL["teal_bg"], ec=PAL["teal"])
    _arrow(ax, 2.39, 4.85, 2.76, 5.15, col=PAL["teal"])
    _arrow(ax, 5.24, 5.20, 5.66, 5.20, col=PAL["teal"])
    _arrow(ax, 8.44, 5.20, 8.86, 5.20, "4x16x16", col=PAL["teal"])

    # Late semantic pathway (lower)
    _box(ax, 2.8, 1.85, 2.4, 1.65, "Full Post-Stim EEG", "All 63 ch [40:160]\n[0, 600] ms -> (63, 120)", fc=PAL["indigo_bg"], ec=PAL["indigo"])
    _box(ax, 5.65, 1.85, 2.75, 1.65, "Adapter + Brain-CLIP", "4.3k Adapter + 2.53M Net\nmasked_cos0.1 -> unit (1024,)\n(+ 5-Seed Ensemble)", fc=PAL["indigo_bg"], ec=PAL["indigo"])
    _box(ax, 8.85, 1.85, 2.65, 1.65, "RectifiedFlowPrior", "10.92M params, 15-step ODE\nσ=0.0212, w=1.5, sph k=8\nscale=1.4414 -> norm ~22.2", fc=PAL["indigo_bg"], ec=PAL["indigo"])
    _arrow(ax, 2.39, 4.10, 2.76, 2.70, col=PAL["indigo"])
    _arrow(ax, 5.24, 2.68, 5.61, 2.68, "63x120", col=PAL["indigo"])
    _arrow(ax, 8.44, 2.68, 8.81, 2.68, "c_eeg", col=PAL["indigo"])

    # Frozen generator + ambiguity (shifted slightly right for label clearance)
    _box(ax, 12.4, 3.05, 3.4, 2.35, "Frozen SD 1.5 + IP-Adapter", "Empty text '', fp16, w_sd=7.0\nip_scale=1.0, 25 DDIM steps\n2.78 GB (val) / 3.93 GB (test)\n-> 512×512 Image + 8-Seed u_img", fc=PAL["slate_bg"], ec=PAL["navy"], title_fs=10.2, body_fs=8.5)
    _arrow(ax, 11.34, 5.15, 12.36, 4.55, "z_t0", col=PAL["teal"])
    _arrow(ax, 11.54, 2.70, 12.36, 3.85, "z_raw (1024)", col=PAL["indigo"])

    # Evaluation box at bottom
    _box(ax, 2.8, 0.25, 12.9, 1.15, "Strictly Non-Circular Evaluation & Causal Attribution (Zero Eval on OpenCLIP ViT-H/14)", "Metrics: PixCorr, SSIM, OpenAI ViT-L/14, Inception-v3, AlexNet(2/5), EffNet-B1, ResNet50_V2  |  Controls: Real vs Shuffled vs Noise vs Oracle -> BAG(M)", fc=PAL["navy_bg"], ec=PAL["navy"], title_fs=10.0, body_fs=8.7)
    _arrow(ax, 13.9, 3.01, 13.9, 1.44, col=PAL["navy"])
    _arrow(ax, 7.0, 1.81, 7.0, 1.44, "u_pred / 200-way", col=PAL["indigo"])

    return _save(fig, "fig04_neuroalign_master_architecture.png")


# ---------------------------------------------------------------------------
# Figure 5: Chronological Engineering Timeline, Gates A-E & RTX 4050 VRAM
# ---------------------------------------------------------------------------
def build_fig05_chronological_timeline() -> Path:
    fig = plt.figure(figsize=(12.2, 6.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.38)

    # Top panel: Chronological timeline
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(-0.4, 8.4)
    ax1.set_ylim(-1.4, 1.6)
    ax1.axis("off")
    ax1.set_title("Chronological Engineering Evolution: Proposal → Phases 1–8 & Quality Gates A–E", fontsize=13.5, fontweight="bold")
    ax1.plot([0, 8], [0, 0], color=PAL["navy"], lw=2.5)

    nodes = [
        (0, "Proposal\n100Hz ViT-B", "Upgraded to raw\n1000→200Hz ViT-H", PAL["slate"]),
        (1, "Phase 1\nGate A", "1,454/200/200 splits\nVAE bs=32→8 (37×)", PAL["teal"]),
        (2, "Phase 2\n8-Stg Prep", "Train-only MVNN\npre_ica saved", PAL["teal"]),
        (3, "Phase 3\nGate B", "r_SB=0.392 @ 175ms\nICA & Base locked", PAL["indigo"]),
        (4, "Phase 4\nGate C (8/8)", "Pilot 21.73% val\nDAE excluded", PAL["indigo"]),
        (5, "Phase 5\n10-Sub + Ens", "Sub-08 30.0% FT\nLatin O(N) sampler", PAL["indigo"]),
        (6, "Phase 6\nGate D", "581.6k pairs prior\nv_θ > z1 explosion", PAL["amber"]),
        (7, "Phase 7\nGate E", "Val-50 sweep only\nw=1.5/7.0, t=0.85/1", PAL["teal"]),
        (8, "Phase 8\nLocked Test", "SHA-256 unchanged\nBAG & HTML bundle", PAL["navy"]),
    ]
    for x, head, note, col in nodes:
        ax1.scatter([x], [0], s=180, color=col, edgecolor="white", lw=1.5, zorder=5)
        above = (x % 2 == 0)
        ax1.text(x, 0.25 if above else -0.28, head, ha="center", va="bottom" if above else "top", fontsize=9.2, fontweight="bold", color=col)
        ax1.text(x, -0.28 if above else 0.25, note, ha="center", va="top" if above else "bottom", fontsize=8.0, color=PAL["slate"])

    # Bottom panel: Verified Peak GPU VRAM across phases
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    phases = ["Ph1 Bench\n(Offload)", "Ph4A\nHygiene", "Ph4C\nBrainCLIP", "Ph4B\nLayout", "Ph5\nEnsemble", "Ph1/7\nSD1.5 (GPU)", "Ph5\nUnified", "Ph6\nPrior", "Ph8\nLocked Test"]
    vrams = [1.79, 0.19, 0.38, 0.81, 0.98, 2.78, 2.64, 2.91, 3.93]
    cols = [PAL["slate"], PAL["teal"], PAL["indigo"], PAL["teal"], PAL["indigo"], PAL["amber"], PAL["indigo"], PAL["amber"], PAL["navy"]]
    bars = ax2.bar(phases, vrams, color=cols, edgecolor="#1E293B", lw=0.9, width=0.58)
    ax2.axhline(5.20, color="#DC2626", ls="--", lw=1.8, label="WDDM Strict Safe Cap (5.20 GB)")
    ax2.axhline(6.00, color="#0F172A", ls="-", lw=1.4, label="RTX 4050 Hardware Limit (6.00 GB)")
    for b, v in zip(bars, vrams):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0, 6.55)
    ax2.set_ylabel("Peak GPU VRAM (GB)", fontsize=10.5, fontweight="bold")
    ax2.set_title("Measured RTX 4050 Peak VRAM Stays Well Below Safety Caps Across All Phases", fontsize=12.0, fontweight="bold")
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=9.0)
    ax2.tick_params(axis="x", labelsize=8.8)

    return _save(fig, "fig05_chronological_engineering_timeline.png")


def main() -> None:
    _configure_style()
    paths = [
        build_fig01_visual_cascade(),
        build_fig02_rsvp_protocol(),
        build_fig03_preprocessing_pipeline(),
        build_fig04_master_architecture(),
        build_fig05_chronological_timeline(),
    ]
    for p in paths:
        assert p.is_file() and p.stat().st_size > 10_000, f"Invalid diagram {p}"
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
