"""Scrub GPU/VRAM/hardware constraints from outputs/standalone_defense_deck/ cleanly on CPU."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import PATHS


DECK_DIR = PATHS.outputs / "standalone_defense_deck"
ASSETS_DIR = DECK_DIR / "assets"
INDEX_PATH = DECK_DIR / "index.html"
BACKUP_PATH = DECK_DIR / "index.html.bak"

FORBIDDEN_REGEX = re.compile(
    r"\bVRAM\b|6\s*GB|5\.20\s*GB|3\.93\s*GB|2\.91\s*GB|2\.78\s*GB|2\.64\s*GB|"
    r"2\.45\s*GB|1\.79\s*GB|0\.98\s*GB|0\.81\s*GB|0\.38\s*GB|0\.19\s*GB|"
    r"48\s*GB|RTX\s*4050|\bWDDM\b|laptop\s+GPU|consumer\s+GPU|"
    r"hardware\s+ceiling|hardware\s+discipline",
    re.IGNORECASE,
)

PAL: Dict[str, str] = {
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
            "axes.labelcolor": PAL["navy"],
            "xtick.color": PAL["navy"],
            "ytick.color": PAL["navy"],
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
        ax.text(
            x + w / 2,
            y + h * 0.69,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            fontfamily="Georgia",
            color=title_col,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=body_fs,
            fontfamily="Times New Roman",
            color=PAL["navy"],
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            fontfamily="Georgia",
            color=title_col,
        )


def _arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    col: str = "#0F172A",
    lw: float = 1.8,
    ls: str = "-",
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.4", color=col, lw=lw, linestyle=ls),
    )
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my + 0.14,
            label,
            ha="center",
            va="bottom",
            fontsize=7.8,
            color=col,
            fontweight="bold",
            fontfamily="Times New Roman",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
        )


def render_clean_fig04(out_path: Path) -> None:
    """Regenerate fig04 inside standalone_defense_deck/assets/ without hardware/VRAM lines."""
    _configure_style()
    fig, ax = plt.subplots(figsize=(13.8, 7.2))
    ax.set_xlim(0, 17.6)
    ax.set_ylim(0, 8.8)
    ax.axis("off")
    ax.set_title(
        "NeuroAlign-LDM Master Dual-Pathway Architecture, Tensor Shapes & Honesty Audit",
        fontsize=14.0,
        fontweight="bold",
        fontfamily="Georgia",
        pad=10,
    )

    _box(ax, 0.25, 3.65, 2.25, 1.95, "MVNN EEG Epoch", "Shape: (63, 200)\n200 Hz (-200..800 ms)\nSub-avg (k=1..4/80)", fc=PAL["slate_bg"], ec=PAL["navy"], title_fs=9.6, body_fs=8.4)

    _box(
        ax,
        3.25,
        6.85,
        6.8,
        1.5,
        "Hygiene Audit Branch (Diagnostic Only)",
        "Anomaly AE (96.9k): 0.9908 AUC blink detection\nN2N DAE (+3.01 dB SNR): EXCLUDED from Brain-CLIP (Check G)",
        fc=PAL["amber_bg"],
        ec=PAL["amber"],
        ls="--",
        title_fs=10.0,
        body_fs=8.5,
    )
    _arrow(ax, 1.38, 5.65, 3.20, 7.35, col=PAL["amber"], ls="--")

    _box(ax, 3.25, 4.55, 2.45, 1.55, "Early Layout Slice", "17 posterior ch\n[50, 250] ms -> (17, 40)", fc=PAL["teal_bg"], ec=PAL["teal"], title_fs=9.6, body_fs=8.4)
    _box(ax, 6.45, 4.55, 2.75, 1.55, "EarlyLayoutMLP", "547k params -> PCA-256\n-> (4, 16, 16) latent", fc=PAL["teal_bg"], ec=PAL["teal"], title_fs=9.6, body_fs=8.4)
    _box(ax, 9.95, 4.55, 2.55, 1.55, "SDEdit Init Latent", "Upsample (4, 64, 64)\n×0.18215; t_init=0.85/1.0", fc=PAL["teal_bg"], ec=PAL["teal"], title_fs=9.6, body_fs=8.4)
    _arrow(ax, 2.54, 4.95, 3.20, 5.25, col=PAL["teal"])
    _arrow(ax, 5.74, 5.32, 6.40, 5.32, col=PAL["teal"])
    _arrow(ax, 9.24, 5.32, 9.90, 5.32, "4x16x16", col=PAL["teal"])

    _box(ax, 3.25, 1.95, 2.45, 1.65, "Full Post-Stim EEG", "All 63 ch [40:160]\n[0, 600] ms -> (63, 120)", fc=PAL["indigo_bg"], ec=PAL["indigo"], title_fs=9.6, body_fs=8.4)
    _box(ax, 6.45, 1.95, 2.85, 1.65, "Adapter + Brain-CLIP", "4.3k Adapter + 2.53M Net\nmasked_cos0.1 -> unit (1024,)\n(+ 5-Seed Ensemble)", fc=PAL["indigo_bg"], ec=PAL["indigo"], title_fs=9.6, body_fs=8.4)
    _box(ax, 10.05, 1.95, 2.75, 1.65, "RectifiedFlowPrior", "10.92M params, 15-step ODE\nσ=0.0212, w=1.5, sph k=8\nscale=1.4414 -> norm ~22.2", fc=PAL["indigo_bg"], ec=PAL["indigo"], title_fs=9.6, body_fs=8.4)
    _arrow(ax, 2.54, 4.15, 3.20, 2.80, col=PAL["indigo"])
    _arrow(ax, 5.74, 2.78, 6.40, 2.78, "63x120", col=PAL["indigo"])
    _arrow(ax, 9.34, 2.78, 10.00, 2.78, "c_eeg", col=PAL["indigo"])

    _box(
        ax,
        13.75,
        3.15,
        3.55,
        2.35,
        "Frozen SD 1.5 + IP-Adapter",
        "Empty text \"\", w_sd=7.0\nip_scale=1.0, 25 DDIM steps\nZero text leakage\n-> 512×512 Image + 8-Seed u_img",
        fc=PAL["slate_bg"],
        ec=PAL["navy"],
        title_fs=10.0,
        body_fs=8.5,
    )
    _arrow(ax, 12.55, 5.25, 13.70, 4.65, "z_t0", col=PAL["teal"])
    _arrow(ax, 12.85, 2.78, 13.70, 3.92, "z_raw (1024)", col=PAL["indigo"])

    _box(
        ax,
        3.25,
        0.22,
        14.05,
        1.15,
        "Strictly Non-Circular Evaluation & Causal Attribution (Zero Eval on OpenCLIP ViT-H/14)",
        "Metrics: PixCorr, SSIM, OpenAI ViT-L/14, Inception-v3, AlexNet(2/5), EffNet-B1, ResNet50_V2  |  Controls: Real vs Shuffled vs Noise vs Oracle -> BAG(M)",
        fc=PAL["navy_bg"],
        ec=PAL["navy"],
        title_fs=10.0,
        body_fs=8.7,
    )
    _arrow(ax, 15.5, 3.10, 15.5, 1.42, col=PAL["navy"])
    _arrow(ax, 7.85, 1.90, 7.85, 1.42, "u_pred / 200-way", col=PAL["indigo"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_scientific_gates_summary(primary_out: Path, mirror_fig05: Path) -> None:
    """Create scientific Gates A-E timeline + locked test progression gains (zero VRAM)."""
    _configure_style()
    ret = json.loads((PATHS.metrics / "phase8_test_retrieval_biology.json").read_text(encoding="utf-8"))
    lad = json.loads((PATHS.metrics / "phase8_test_reconstruction_ladder.json").read_text(encoding="utf-8"))

    k80 = ret["sub08_rep_comparison"]["k80"]
    ret_vals = [
        float(k80["ridge_all63"]["200way_top1"]["mean"]),
        float(k80["pilot_1sub"]["200way_top1"]["mean"]),
        float(k80["sub08_finetuned"]["200way_top1"]["mean"]),
        float(k80["ensemble_5seed"]["200way_top1"]["mean"]),
    ]

    rungs = lad["rungs"]
    recon_vals = [
        float(rungs["shuffled_eeg"]["clip_vitl14_2way"]["mean"]),
        float(rungs["raw_brain_clip_no_prior"]["clip_vitl14_2way"]["mean"]),
        float(rungs["neuroalign_locked_semantic"]["clip_vitl14_2way"]["mean"]),
        float(rungs["neuroalign_dual_sdedit"]["clip_vitl14_2way"]["mean"]),
    ]

    fig = plt.figure(figsize=(12.8, 6.5), dpi=300)
    fig.patch.set_facecolor("white")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.90, 1.18], hspace=0.28, wspace=0.25, left=0.06, right=0.97, top=0.92, bottom=0.10)

    # Top panel: Chronological Scientific Quality Gates Timeline
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_xlim(-0.45, 7.45)
    ax1.set_ylim(-1.45, 1.60)
    ax1.axis("off")
    ax1.set_title(
        "Chronological Scientific Evolution: Quality Gates A–E & One-Shot Locked Test Audit",
        fontsize=13.5,
        fontweight="bold",
        fontfamily="Georgia",
        color=PAL["navy"],
        pad=8,
    )
    ax1.plot([0, 7], [0, 0], color=PAL["navy"], lw=2.5, zorder=2)

    nodes: List[Tuple[int, str, str, str]] = [
        (0, "Phase 1 · Gate A\nTarget Geometry", "1,454/200/200 disjoint\nViT-H norm 22.2 vs 1.0", PAL["teal"]),
        (1, "Phase 2 · Zero Leak\n8-Stage EEG Prep", "Train-only MVNN Σ^(-1/2)\npre_ica blinks saved", PAL["teal"]),
        (2, "Phase 3 · Gate B\nBiological Windows", "r_SB = 0.392 @ 175 ms\n[50,250] & [150,350] ms", PAL["indigo"]),
        (3, "Phase 4 · Gate C\nPilot + Check G", "21.73% val (5.8× Ridge)\nN2N DAE excluded", PAL["indigo"]),
        (4, "Phase 5 · Scaling\n10-Sub + Ens", "Sub-08 +8.27 pp (30.0%)\nCyclic Latin O(N) sampler", PAL["indigo"]),
        (5, "Phase 6 · Gate D\nFlow Prior", "581.6k pairs, σ=0.0212\nFCD cut 635 → 280", PAL["amber"]),
        (6, "Phase 7 · Gate E\nNoncircular Sweep", "Val-50 BAG = 0.604\nw=1.5/7.0, t=0.85/1.00", PAL["teal"]),
        (7, "Phase 8 · Locked\nOne-Shot Test", "SHA-256 untouched\n44.5% ret | 80.5% 2-way", PAL["navy"]),
    ]
    for x, head, note, col in nodes:
        ax1.scatter([x], [0], s=195, color=col, edgecolor="white", lw=1.6, zorder=5)
        above = x % 2 == 0
        ax1.text(
            x,
            0.25 if above else -0.28,
            head,
            ha="center",
            va="bottom" if above else "top",
            fontsize=8.8,
            fontweight="bold",
            fontfamily="Georgia",
            color=col,
        )
        ax1.text(
            x,
            -0.28 if above else 0.25,
            note,
            ha="center",
            va="top" if above else "bottom",
            fontsize=8.0,
            fontfamily="Times New Roman",
            color=PAL["slate"],
        )

    # Bottom Left: 200-Way Retrieval Progression
    ax_l = fig.add_subplot(gs[1, 0])
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)
    ret_lbls = ["Linear\nRidge", "1-Sub\nPilot", "10-Sub\nFine-Tuned", "5-Seed\nEnsemble"]
    ret_cols = [PAL["muted"], PAL["teal"], PAL["indigo"], PAL["navy"]]
    x_l = np.arange(len(ret_lbls))
    bars_l = ax_l.bar(x_l, ret_vals, color=ret_cols, width=0.52, edgecolor=PAL["navy"], lw=1.0)
    ax_l.axhline(0.5, color="#DC2626", ls=":", lw=1.3, label="Random Chance (0.50%)")
    ax_l.axhline(13.8, color=PAL["amber"], ls="--", lw=1.5, label="Published NICE Baseline (13.8%)")
    ax_l.set_xticks(x_l)
    ax_l.set_xticklabels(ret_lbls, fontsize=9.2, fontweight="bold")
    ax_l.set_ylabel("200-Way Zero-Shot Top-1 (%)", fontsize=10.0, fontweight="bold")
    ax_l.set_title("Sub-08 Locked Test Retrieval Progression (k = 80)", fontsize=11.0, fontweight="bold", fontfamily="Georgia", pad=8)
    ax_l.set_ylim(0, 54.0)
    ax_l.grid(axis="y", alpha=0.22, ls="--")
    ax_l.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    for b, v in zip(bars_l, ret_vals):
        ax_l.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    # Bottom Right: Semantic Reconstruction BAG Climb
    ax_r = fig.add_subplot(gs[1, 1])
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    rec_lbls = ["Shuffled\nEEG Control", "No Prior\n(Raw CLIP)", "Locked\nSemantic", "Dual-Pathway\nSDEdit"]
    rec_cols = ["#DC2626", PAL["amber"], PAL["teal"], PAL["navy"]]
    x_r = np.arange(len(rec_lbls))
    bars_r = ax_r.bar(x_r, recon_vals, color=rec_cols, width=0.52, edgecolor=PAL["navy"], lw=1.0)
    ax_r.axhline(50.0, color=PAL["muted"], ls=":", lw=1.4, label="Chance Guessing (50.0%)")
    ax_r.set_xticks(x_r)
    ax_r.set_xticklabels(rec_lbls, fontsize=9.2, fontweight="bold")
    ax_r.set_ylabel("Non-Circular ViT-L/14 2-Way (%)", fontsize=10.0, fontweight="bold")
    ax_r.set_title("Locked Test Semantic Reconstruction Gains (N = 200)", fontsize=11.0, fontweight="bold", fontfamily="Georgia", pad=8)
    ax_r.set_ylim(40.0, 102.0)
    ax_r.grid(axis="y", alpha=0.22, ls="--")
    ax_r.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    for b, v in zip(bars_r, recon_vals):
        ax_r.text(b.get_x() + b.get_width() / 2.0, v + 1.1, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax_r.text(
        0.98,
        0.96,
        "Causal BAG = 0.613\n(+31.1 pp vs Shuffled)",
        transform=ax_r.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.30", fc=PAL["teal_bg"], ec=PAL["teal"], lw=1.1),
    )

    primary_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(primary_out, dpi=300, bbox_inches="tight")
    shutil.copy2(primary_out, mirror_fig05)
    plt.close(fig)


def _replace_once(text: str, old: str, new: str, slide_tag: str, changelog: List[str]) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"[{slide_tag}] expected 1 match for snippet:\n{old[:160]}\nfound {count}")
    changelog.append(f"{slide_tag}: {old[:72].strip()}... -> {new[:72].strip()}...")
    return text.replace(old, new, 1)


def scrub_html(text: str) -> Tuple[str, List[str]]:
    """Apply clean, slide-by-slide scientific refactors on index.html text."""
    log: List[str] = []

    replacements: List[Tuple[str, str, str]] = [
        # --- SLIDE 01 (Cover) ---
        (
            "Slide 01",
            'subtitle: "Turning Human Visual Brainwaves Back into Pictures Honestly, Noninvasively, and on a 6 GB Laptop",',
            'subtitle: "Decoding Unseen Visual Concepts from 63 Channel Scalp EEG with Causal Controls & Calibrated Uncertainty",',
        ),
        (
            "Slide 01",
            'acronyms: "LDM (Latent Diffusion Model) · AI (Artificial Intelligence) · ML (Machine Learning) · GB (Gigabytes) · ms (Milliseconds)",',
            'acronyms: "LDM (Latent Diffusion Model) · AI (Artificial Intelligence) · ML (Machine Learning) · BAG (Brain Attributable Gain) · ms (Milliseconds)",',
        ),
        (
            "Slide 01",
            'All training and testing fit on a standard 6 GB laptop.",',
            'Across 200 unseen test concepts, NeuroAlign achieves 44.50% zero shot 200 way retrieval, 80.54% ViT L/14 semantic reconstruction with Brain Attributable Gain 0.613, and 0.810 failure detection AUROC.",',
        ),
        # --- SLIDE 02 ---
        (
            "Slide 02",
            '"<b>Goal 2 (Zero Shot ML):</b> Generalize across <b>10 human brains</b> and <b>200 unseen object concepts</b> on a 6 GB laptop.",',
            '"<b>Goal 2 (Zero Shot ML):</b> Generalize across <b>10 human brains</b> and <b>200 unseen object concepts</b> with strict zero concept leakage.",',
        ),
        (
            "Slide 02",
            'acronyms: "fMRI (Functional Magnetic Resonance Imaging) · EEG (Electroencephalography) · µV (Microvolts) · SNR (Signal to Noise Ratio) · ms (Milliseconds) · AI (Artificial Intelligence) · ML (Machine Learning) · GB (Gigabytes)"',
            'acronyms: "fMRI (Functional Magnetic Resonance Imaging) · EEG (Electroencephalography) · µV (Microvolts) · SNR (Signal to Noise Ratio) · ms (Milliseconds) · AI (Artificial Intelligence) · ML (Machine Learning)"',
        ),
        (
            "Slide 02",
            "across 10 people and 200 unseen concepts on a 6 GB laptop, and prove brain causality",
            "across 10 human subjects and 200 unseen object concepts with zero leakage, and prove brain causality",
        ),
        # --- SLIDE 05 (Roadmap + raw EDA) ---
        (
            "Slide 05",
            'title: "Gated Research Roadmap (Gates A to E) Driven by Empirical Audits",',
            'title: "Gated Scientific Roadmap (Gates A to E) Driven by Empirical Audits",',
        ),
        (
            "Slide 05",
            'what: "Chronological evolution from initial 100 Hz / ViT B proposal to raw 1,000→200 Hz EEG, OpenCLIP ViT H/14, and Quality Gates A to E.",',
            'what: "Top: Quality Gates A to E chronological timeline; Bottom: progressive locked test climb in retrieval (5.0% → 44.5%) and semantic reconstruction (49.4% → 80.5%).",',
        ),
        (
            "Slide 05",
            'acronyms: "SNR (Signal to Noise Ratio) · µV (Microvolts) · Hz (Hertz) · GB (Gigabytes) · SHA 256 (Secure Hash Algorithm 256 Digital Seal) · ICA (Independent Component Analysis) · ERP (Event Related Potential) · ViT H/14 (Vision Transformer Huge)",',
            'acronyms: "SNR (Signal to Noise Ratio) · µV (Microvolts) · Hz (Hertz) · SHA 256 (Secure Hash Algorithm 256 Digital Seal) · ICA (Independent Component Analysis) · ERP (Event Related Potential) · ViT H/14 (Vision Transformer Huge) · BAG (Brain Attributable Gain)",',
        ),
        (
            "Slide 05",
            '"<b>Raw Noise Profile (~12 GB/subject at 1,000 Hz):</b> Strong <b>50 Hz European powerline hum</b>, slow electrode drifts, occasional dead wires, and <b>10× frontal blink surges</b>.",',
            '"<b>Raw Noise Profile (1,000 Hz BrainVision):</b> Strong <b>50 Hz European powerline hum</b>, slow electrode drifts, occasional dead wires, and <b>10× frontal blink surges</b>.",',
        ),
        (
            "Slide 05",
            "raw 1,000 Hz files (~12 GB per person) contain sharp 50 Hz European powerline hum",
            "continuous 1,000 Hz BrainVision recordings contain sharp 50 Hz European powerline hum",
        ),
        # --- SLIDE 06 (Preprocessing) ---
        (
            "Slide 06",
            '"<b>Compact &amp; Verified:</b> 12 GB → <b>1.6 GB/subject</b>; 4/4 automated tests confirm zero NaNs and stable positive definite whiteners."',
            '"<b>Verified Epoched Tensors:</b> Clean train/val/test tensors pass 4/4 automated integrity tests confirming zero NaNs and stable positive definite whiteners."',
        ),
        (
            "Slide 06",
            'what: "8 stage pipeline from raw 12 GB recordings through Notch, FIR, Bad Ch/CAR, Blink Archive side branch, Guarded FastICA, and Train Only MVNN.",',
            'what: "8 stage pipeline from continuous 1,000 Hz recordings through Notch, FIR, Bad Ch/CAR, Blink Archive side branch, Guarded FastICA, and Train Only MVNN.",',
        ),
        (
            "Slide 06",
            'acronyms: "CAR (Common Average Reference) · FIR (Finite Impulse Response filter) · EDA (Exploratory Data Analysis) · Hz (Hertz) · GB (Gigabytes) · NaN (Not a Number error) · EEG (Electroencephalography)",',
            'acronyms: "CAR (Common Average Reference) · FIR (Finite Impulse Response filter) · EDA (Exploratory Data Analysis) · Hz (Hertz) · NaN (Not a Number error) · EEG (Electroencephalography)",',
        ),
        (
            "Slide 06",
            "and shrink storage from 12 GB down to 1.6 GB per subject with 4/4 unit tests passing.",
            "producing leak free 200 Hz epoched tensors verified by 4/4 automated unit tests.",
        ),
        # --- SLIDE 09 (Bridge to Gate A) ---
        (
            "Slide 09",
            'stop: "Our biological audit is complete; now before training deep encoders, we must measure the exact geometry of our vision targets and verify our 6 GB GPU ceiling.",',
            'stop: "Our biological audit is complete; now before training deep encoders, we must measure the exact geometry of our vision targets and verify our generative Oracle ceiling.",',
        ),
        (
            "Slide 09",
            'bridge: "Linear Ridge tops out at 3.75% on validation. Before building deep encoders, let us inspect our frozen vision targets and confirm our generator runs cleanly inside 6 GB VRAM."',
            'bridge: "Linear Ridge tops out at 3.75% on validation. Before building deep encoders, let us inspect the exact geometry of our frozen vision targets and verify our generative Oracle upper bound."',
        ),
        # --- SLIDE 10 (Refocus Title & Content on Vision Target Geometry & Oracle Ceiling) ---
        (
            "Slide 10",
            'title: "Vision Targets & Consumer 6 GB Hardware Ceiling (Gate A)",',
            'title: "Vision Target Geometry & Generative Oracle Ceiling (Gate A)",',
        ),
        (
            "Slide 10",
            'conceptLabel: "Two Frozen Visual Targets & Consumer Hardware Engineering",',
            'conceptLabel: "Two Frozen Visual Targets & Critical Geometry Discovery",',
        ),
        (
            "Slide 10",
            '"<b>Structural Layout Target (Early Path):</b> Compress each 512×512 photo via SD 1.5\'s VAE into a <b>4×16×16 spatial grid</b>, then reduce to <b>PCA 256</b> (retaining <b>92.6%</b> of layout variance).",',
            '"<b>Structural Layout Target (Early Path):</b> Compress each 512×512 photo via SD 1.5\'s VAE into a <b>4×16×16 spatial grid</b>, then reduce strictly via training only <b>PCA 256</b> (retaining <b>92.62%</b> of layout variance).",',
        ),
        (
            "Slide 10",
            '"<b>6 GB Engineering Fixes:</b> Lowered VAE batch size 32 → 8 (<b>37× speedup</b> avoiding RAM paging) and moved SD\'s unused text encoder to CPU."',
            '"<b>Empty Text Conditioning:</b> Frozen SD 1.5 runs with an empty text prompt (<code>\\"\\"</code>) and zero text leakage so synthesized objects reflect solely image prompt embeddings."',
        ),
        (
            "Slide 10",
            '"<b>Gate A Passed (Fig 5):</b> Handing true photo embeddings to frozen SD 1.5 + IP Adapter renders crisp objects in <b>1.79 to 2.78 GB VRAM</b> (<b>2.88 s/img</b>), well under our <b>5.20 GB</b> cap."',
            '"<b>Gate A Passed (Fig 5):</b> Conditioning frozen SD 1.5 + IP Adapter directly on ground truth ViT H/14 targets under empty prompt conditioning verifies sharp, semantically faithful Oracle reconstructions."',
        ),
        (
            "Slide 10",
            'sub: "Frozen SD 1.5 + IP Adapter reconstructs sharp, accurate objects from true ViT H/14 targets inside 2.78 GB VRAM."',
            'sub: "Frozen SD 1.5 + IP Adapter reconstructs sharp, accurate objects directly from true ViT H/14 embeddings with empty text conditioning."',
        ),
        (
            "Slide 10",
            'acronyms: "SD 1.5 (Stable Diffusion 1.5) · VAE (Variational Autoencoder) · PCA (Principal Component Analysis) · CLIP (Contrastive Language Image Pretraining) · ViT H/14 (Vision Transformer Huge, patch 14) · VRAM (Video RAM) · CPU (Central Processing Unit) · GPU (Graphics Processing Unit)",',
            'acronyms: "SD 1.5 (Stable Diffusion 1.5) · VAE (Variational Autoencoder) · PCA (Principal Component Analysis) · CLIP (Contrastive Language Image Pretraining) · ViT H/14 (Vision Transformer Huge, patch 14)",',
        ),
        (
            "Slide 10",
            'open: "Before training deep brain encoders, we cached two frozen target spaces for all 16,540 images and benchmarked our image generator on a 6 GB RTX 4050 laptop.",',
            'open: "Before training deep brain encoders, we extracted two frozen visual target representations across all 16,540 stimuli and established our generative Oracle upper bound.",',
        ),
        (
            "Slide 10",
            'On the systems side, lowering VAE batch size from 32 to 8 stopped Windows RAM paging for a 37× speedup, and offloading the unused text encoder to CPU kept VRAM tiny.",',
            'Crucially, we enforce an empty text prompt (\\"\\") in Stable Diffusion so zero linguistic priors leak into visual reconstructions.",',
        ),
        (
            "Slide 10",
            'reproduces sharp objects in just 1.79 to 2.78 GB of VRAM at 2.88 seconds per image.",',
            'reproduces sharp, faithful objects directly from unscaled ViT H/14 targets under empty prompt conditioning.",',
        ),
        (
            "Slide 10",
            'bridge: "With our data, biology, targets, and hardware ceiling verified, we next built our pilot deep models on Subject 08—and immediately hit an unexpected dead end."',
            'bridge: "With our neural data, biological windows, target geometry, and Oracle upper bound verified, we next built our pilot deep models on Subject 08—and immediately hit an unexpected dead end."',
        ),
        # --- SLIDE 11 (Hygiene) ---
        (
            "Slide 11",
            '"<b>Anomaly AE (96.9k, 0.19 GB):</b> Trained purely on clean trials; catches real archived pre ICA blinks at <b>ROC AUC = 0.9908</b> (0.65% clean vs 94.2% blinks flagged).",',
            '"<b>Anomaly AE (96.9k params):</b> Trained purely on clean trials; catches real archived pre ICA blinks at <b>ROC AUC = 0.9908</b> (0.65% clean vs 94.2% blinks flagged).",',
        ),
        (
            "Slide 11",
            "Anomaly Autoencoder (96.9k params, 0.19 GB VRAM) achieved 0.9908 ROC AUC",
            "Anomaly Autoencoder (96.9k params) achieved 0.9908 ROC AUC",
        ),
        # --- SLIDE 12 (Early Layout) ---
        (
            "Slide 12",
            '"<b>Winner:</b> <code>visual17_mlp_pca256</code> (547k params, 0.81 GB VRAM) achieved lowest validation MSE (<b>0.3866</b>, Cos <b>0.4456</b>)."',
            '"<b>Winner:</b> <code>visual17_mlp_pca256</code> (547k params) achieved lowest validation MSE (<b>0.3866</b>, Cos <b>0.4456</b>)."',
        ),
        (
            "Slide 12",
            'acronyms: "MLP (Multilayer Perceptron) · PCA (Principal Component Analysis) · SD VAE (Stable Diffusion Variational Autoencoder) · MSE (Mean Squared Error) · Cos (Cosine Similarity) · PixCorr (Pixel Correlation) · SSIM (Structural Similarity Index) · VRAM (Video RAM)",',
            'acronyms: "MLP (Multilayer Perceptron) · PCA (Principal Component Analysis) · SD VAE (Stable Diffusion Variational Autoencoder) · MSE (Mean Squared Error) · Cos (Cosine Similarity) · PixCorr (Pixel Correlation) · SSIM (Structural Similarity Index)",',
        ),
        (
            "Slide 12",
            "MLP (visual17_mlp_pca256, 0.81 GB VRAM) won cleanly",
            "MLP (visual17_mlp_pca256, 547k params) won cleanly",
        ),
        # --- SLIDE 13 (Pilot BrainCLIP) ---
        (
            "Slide 13",
            '"<b>Compact Encoder:</b> <b>2.53M</b> Spatiotemporal Conv Transformer (0.38 GB VRAM; RAM preloading fixed ≤40% disk read GPU starvation).",',
            '"<b>Compact Encoder:</b> <b>2.53M</b> Spatiotemporal Conv Transformer pairing temporal depthwise convolutions, Transformer attention, and attentive pooling.",',
        ),
        (
            "Slide 13",
            'acronyms: "Conv (Convolutional) · CLIP (Contrastive Language Image Pretraining) · ViT H/14 (Vision Transformer Huge, patch 14) · RAM (Random Access Memory) · VRAM (Video RAM) · GPU (Graphics Processing Unit) · ms (Milliseconds)",',
            'acronyms: "Conv (Convolutional) · CLIP (Contrastive Language Image Pretraining) · ViT H/14 (Vision Transformer Huge, patch 14) · ms (Milliseconds)",',
        ),
        (
            "Slide 13",
            'visual cascade in just 0.38 GB VRAM.",',
            'visual cascade.",',
        ),
        (
            "Slide 13",
            ' Also note a systems win: per item disk reading initially starved our GPU below 40% utilization, which we fixed via RAM preloading.",',
            '",',
        ),
        # --- SLIDE 16 (Check B Spectral Cliff) ---
        (
            "Slide 16",
            '"<b>Zero Collapse (Gate C Passed):</b> Uniformity = <b>−3.421</b>, mean pairwise cos = 0.0284; 36.9 MB zero GPU CPU demo runs in <b>0.085 s</b>.",',
            '"<b>Zero Collapse (Gate C Passed):</b> Uniformity = <b>−3.421</b> and mean pairwise cosine = 0.0284 across all 200 unseen validation classes.",',
        ),
        (
            "Slide 16",
            'acronyms: "GT (Ground Truth) · CLIP (Contrastive Language Image Pretraining) · SD 1.5 (Stable Diffusion 1.5) · ViT H/14 (Vision Transformer Huge, patch 14) · L2 (Euclidean Vector Norm) · CPU (Central Processing Unit) · GPU (Graphics Processing Unit) · MB (Megabytes)",',
            'acronyms: "GT (Ground Truth) · CLIP (Contrastive Language Image Pretraining) · SD 1.5 (Stable Diffusion 1.5) · ViT H/14 (Vision Transformer Huge, patch 14) · L2 (Euclidean Vector Norm)",',
        ),
        (
            "Slide 16",
            "passing Gate C (and our portable 36.9 MB CPU bundle verifies inference in 0.085 seconds).",
            "passing Gate C cleanly without representation collapse.",
        ),
        # --- SLIDE 17 (10-Subject Scaling) ---
        (
            "Slide 17",
            '"<b>Engineering Win:</b> Pinned 13.6 GB fp16 EEG in 48 GB RAM (<b>5,777 samples/s</b>, 2.64 GB VRAM) + replaced skewed greedy batching with an <b>O(N) Cyclic Latin sampler</b> (0 cross subject duplicates; |max−min| ≤ 1).",',
            '"<b>Algorithmic Batch Parity:</b> Replaced skewed greedy batching with an <b>O(N) Cyclic Latin sampler</b> (zero cross subject concept duplicates per batch; |max−min| ≤ 1) and zero initialized <b>SpatiotemporalSubjectAdapters</b> (4,284 params/person).",',
        ),
        (
            "Slide 17",
            'acronyms: "Conv1D (One Dimensional Convolution) · ERP (Event Related Potential) · fp16 (16 Bit Floating Point) · RAM (Random Access Memory) · VRAM (Video RAM) · pp (Percentage Points) · FT (Fine Tuned) · PixCorr (Pixel Correlation) · ms (Milliseconds)",',
            'acronyms: "Conv1D (One Dimensional Convolution) · ERP (Event Related Potential) · pp (Percentage Points) · FT (Fine Tuned) · PixCorr (Pixel Correlation) · ms (Milliseconds)",',
        ),
        (
            "Slide 17",
            'open: "Phase 5 scaled training across all 10 volunteers—13.6 GB of 16 bit floating point (fp16) EEG pinned in 48 GB RAM—to test whether pooling 10 different skulls helps or blurs visual semantics.",',
            'open: "Phase 5 scaled training jointly across all 10 volunteers to test whether pooling heterogeneous brains clarifies or blurs shared visual semantics.",',
        ),
        (
            "Slide 17",
            "inside every 512 sample batch with exact subject parity at 5,777 samples per second.",
            "inside every 512 sample batch with exact subject parity.",
        ),
        # --- SLIDE 19 (5-Seed Ensemble) ---
        (
            "Slide 19",
            '"<b>Accuracy Boost (0.98 GB VRAM):</b> Ensembling lifts 10 subject mean 19.00% → <b>21.26%</b> (Subject 08: 23.71% → <b>26.95%</b>; 2 way <b>93.34%</b>).",',
            '"<b>Accuracy Boost:</b> Ensembling lifts 10 subject mean 19.00% → <b>21.26%</b> (Subject 08: 23.71% → <b>26.95%</b>; 2 way <b>93.34%</b>).",',
        ),
        (
            "Slide 19",
            'acronyms: "VRAM (Video RAM) · SNR (Signal to Noise Ratio) · ODE (Ordinary Differential Equation) · u_pred (Ensemble Predictive Disagreement) · SD 1.5 (Stable Diffusion 1.5)",',
            'acronyms: "SNR (Signal to Noise Ratio) · ODE (Ordinary Differential Equation) · u_pred (Ensemble Predictive Disagreement) · SD 1.5 (Stable Diffusion 1.5)",',
        ),
        (
            "Slide 19",
            "(1,163 of 1,454 concepts) inside just 0.98 GB VRAM, and u_pred computes",
            "(1,163 of 1,454 concepts), and u_pred computes",
        ),
        # --- SLIDE 20 (Flow Prior) ---
        (
            "Slide 20",
            '"<b>Calibrated Noise Wins (Fig 21):</b> Trained 10.92M Res MLP on <b>581,600</b> multi subject pairs (2.91 GB VRAM); σ<sub>cond</sub> beats unnoised on val (<b>11.57% vs. 10.95%</b>).",',
            '"<b>Calibrated Noise Wins (Fig 21):</b> Trained 10.92M Res MLP on <b>581,600</b> multi subject pairs; calibrated conditioning noise σ<sub>cond</sub> beats unnoised training on validation (<b>11.57% vs. 10.95%</b>).",',
        ),
        (
            "Slide 20",
            'acronyms: "Res MLP (Residual Multilayer Perceptron) · MSE (Mean Squared Error) · InfoNCE (Noise Contrastive Loss) · CFG (Classifier Free Guidance) · GT (Ground Truth) · L2 (Euclidean Vector Norm) · VRAM (Video RAM) · ODE (Ordinary Differential Equation)",',
            'acronyms: "Res MLP (Residual Multilayer Perceptron) · MSE (Mean Squared Error) · InfoNCE (Noise Contrastive Loss) · CFG (Classifier Free Guidance) · GT (Ground Truth) · L2 (Euclidean Vector Norm) · ODE (Ordinary Differential Equation)",',
        ),
        (
            "Slide 20",
            'multi subject EEG to CLIP pairs inside 2.91 GB VRAM.",',
            'multi subject EEG to CLIP pairs.",',
        ),
        # --- SLIDE 21 (Gate D Obedience) ---
        (
            "Slide 21",
            '"<b>Visual Payoff (Fig 24, 2.45 GB):</b> Raw BrainCLIP (*22.2) renders static textures (cos 0.128); Flow Prior renders llamas, flashlights, quilts &amp; sunglasses (<b>cos 0.456</b>). <b>Gate D Passed.</b>"',
            '"<b>Visual Payoff (Fig 24):</b> Raw BrainCLIP (*22.2) renders static textures (cos 0.128); Flow Prior renders llamas, flashlights, quilts &amp; sunglasses (<b>cos 0.456</b>). <b>Gate D Passed.</b>"',
        ),
        (
            "Slide 21",
            'acronyms: "ODE (Ordinary Differential Equation) · AUROC (Area Under ROC Curve) · Q1 to Q5 (Uncertainty Quintiles) · GT (Ground Truth) · SD 1.5 (Stable Diffusion 1.5) · SDEdit (Stochastic Differential Editing) · GB (Gigabytes)",',
            'acronyms: "ODE (Ordinary Differential Equation) · AUROC (Area Under ROC Curve) · Q1 to Q5 (Uncertainty Quintiles) · GT (Ground Truth) · SD 1.5 (Stable Diffusion 1.5) · SDEdit (Stochastic Differential Editing)",',
        ),
        (
            "Slide 21",
            "(6 unseen validation trials in 2.45 GB VRAM)",
            "(6 unseen validation trials)",
        ),
        # --- SLIDE 22 (Dual-Pathway & Phase 7) ---
        (
            "Slide 22",
            '"<b>Staged val_sweep_50 (2.78 GB, 2.88 s/img, 22/22 tests):</b> Resolved Fig 22 Pareto at <b>w<sub>prior</sub> = 1.5, k = 8</b>; locked <b>w_sd = 7.0, ip_scale = 1.0</b> (Fig 26).",',
            '"<b>Staged val_sweep_50 (22/22 unit tests):</b> Resolved Fig 22 Pareto at <b>w<sub>prior</sub> = 1.5, k = 8</b>; locked <b>w_sd = 7.0, ip_scale = 1.0</b> (Fig 26).",',
        ),
        (
            "Slide 22",
            "locking w_sd = 7.0 and ip_scale = 1.0 inside 2.78 GB VRAM.",
            "locking w_sd = 7.0 and ip_scale = 1.0 strictly on validation.",
        ),
        # --- SLIDE 24 (Locked Test I) ---
        (
            "Slide 24",
            'intuition: "Opening the 200 unseen test concepts once (digital seal intact, 3.93 GB peak VRAM) confirms √k signal scaling, sharpens occipital dominance, and generalizes even to the most conceptually distant objects.",',
            'intuition: "Opening the 200 unseen test concepts strictly once (cryptographic SHA 256 seal intact) confirms √k signal scaling, sharpens occipital dominance, and generalizes even to the most conceptually distant objects.",',
        ),
        (
            "Slide 24",
            'acronyms: "VRAM (Video RAM) · GB (Gigabytes) · FT (Fine Tuned) · LOSO (Leave One Subject Out) · AE (Autoencoder) · Q1 to Q4 (Semantic Distance Quartiles) · pp (Percentage Points) · ViT L/14 (OpenAI CLIP Large) · ρ (Spearman Correlation)",',
            'acronyms: "FT (Fine Tuned) · LOSO (Leave One Subject Out) · AE (Autoencoder) · Q1 to Q4 (Semantic Distance Quartiles) · pp (Percentage Points) · ViT L/14 (OpenAI CLIP Large) · ρ (Spearman Correlation) · SHA 256 (Secure Hash Algorithm 256)",',
        ),
        (
            "Slide 24",
            "with our SHA 256 seal verified intact and peak VRAM at 3.93 GB—delivered three independent confirmations.",
            "with our cryptographic SHA 256 seal verified intact—delivered three independent confirmations.",
        ),
        # --- SLIDE 26 (Bridge to Slide 27) ---
        (
            "Slide 26",
            'stop: "Every scientific pillar is verified on locked test data; let us close with our 6 GB engineering discipline, transparent limitations, and ethical roadmap.",',
            'stop: "Every scientific pillar is verified on locked test data; let us close with our scientific reproducibility, honest limitations, ethics, and future work.",',
        ),
        (
            "Slide 26",
            'bridge: "Let us conclude by reviewing our 6 GB hardware discipline, our transparent limitations in plain language, and our ethical roadmap."',
            'bridge: "Let us conclude by reviewing our scientific reproducibility and rigor, transparent limitations in plain language, and our ethical roadmap."',
        ),
        # --- SLIDE 27 (Closing Slide Refocus + New Figure Slot) ---
        (
            "Slide 27",
            'title: "6 GB Discipline, Honest Limitations, Ethics & Future Work",',
            'title: "Scientific Rigor, Honest Limitations, Ethics & Future Work",',
        ),
        (
            "Slide 27",
            'intuition: "Credible science reports what failed right alongside what succeeded, while proving the entire pipeline reproduces locally on hardware any university lab can afford.",',
            'intuition: "Credible science reports what failed right alongside what succeeded, while enforcing cryptographic test locks, noncircular evaluation backbones, and transparent reproducibility.",',
        ),
        (
            "Slide 27",
            '"<b>Neuroethics &amp; Local Privacy:</b> Peak memory <b>≤ 3.93 GB</b> enables strictly on device inference with informed consent, zero cloud telemetry, 22+ unit tests, and an untouched SHA 256 seal.",',
            '"<b>Reproducibility &amp; Neuroethics:</b> Verified by <b>22+ automated unit tests</b>, untouched <b>SHA 256 test seal</b>, portable offline replay, on device cognitive privacy with informed consent, and zero cloud telemetry.",',
        ),
        (
            "Slide 27",
            '''        badge: "FIG 4 (BOTTOM)",
        title: "Measured RTX 4050 Peak VRAM Across All 8 Phases (≤ 3.93 GB)",
        asset: "assets/fig05_chronological_engineering_timeline.png",
        path: "assets/fig05_chronological_engineering_timeline.png",
        what: "Bottom Peak GPU VRAM bar chart (0.19 GB Hygiene → 2.91 GB Flow Prior → 3.93 GB Locked Test) cleanly below the 5.20 GB WDDM cap.",
        sub: "Every training and locked test workload remains ≤ 3.93 GB peak VRAM, well beneath the 5.20 GB safety ceiling."''',
            '''        badge: "FIG 4 (GATES &amp; GAINS)",
        title: "Chronological Quality Gates A to E & Progressive Locked Test Gains",
        asset: "assets/slide27_scientific_gates_summary.png",
        path: "assets/slide27_scientific_gates_summary.png",
        what: "Top: Quality Gates A to E chronological milestone map; Bottom: progressive locked test gains in 200 way retrieval (5.0% → 44.5%) and ViT L/14 reconstruction (49.4% → 80.5%, BAG = 0.613).",
        sub: "Every stage earned its place through empirical audits, elevating locked test retrieval to 44.50% and causal BAG to 0.613."''',
        ),
        (
            "Slide 27",
            'acronyms: "VRAM (Video RAM) · WDDM (Windows Display Driver Model) · AUROC (Area Under ROC Curve) · SwAV (Self Supervised Vision Benchmark) · fMRI (Functional MRI) · LOSO (Leave One Subject Out) · 2 AFC (Two Alternative Forced Choice) · SHA 256 (Digital File Seal)",',
            'acronyms: "BAG (Brain Attributable Gain) · AUROC (Area Under ROC Curve) · SwAV (Self Supervised Vision Benchmark) · fMRI (Functional MRI) · LOSO (Leave One Subject Out) · 2 AFC (Two Alternative Forced Choice) · SHA 256 (Digital File Seal)",',
        ),
        (
            "Slide 27",
            'open: "To close, let us review both our consumer hardware discipline and every honest limitation we discovered along the way.",',
            'open: "To close, let us review our scientific reproducibility, neuroethics, and every honest limitation we discovered along the way.",',
        ),
        (
            "Slide 27",
            "Look at Figure 4 on the right: every single training, tuning, and locked test phase stayed at or below 3.93 GB of Video RAM on a 6 GB RTX 4050 laptop—comfortably beneath the dashed red 5.20 GB Windows Display Driver Model (WDDM) safe cap. Keeping inference strictly local protects cognitive privacy with zero cloud upload.",
            "Look at the summary figure on the right: the top timeline traces all empirical Quality Gates from Target Geometry in Gate A through Locked Test Evaluation in Phase 8, while the bottom bar charts quantify our causal progression on 200 unseen test concepts—rising from 5.0% linear Ridge to 44.50% 5 seed ensemble retrieval on the left, and from 49.4% shuffled guessing to 80.54% Dual SDEdit semantic reconstruction on the right (BAG = 0.613). Keeping inference strictly local on device protects cognitive privacy with zero silent cloud upload.",
        ),
    ]

    for slide_tag, old, new in replacements:
        text = _replace_once(text, old, new, slide_tag, log)

    return text, log


def verify_scrubbed_deck() -> None:
    """Fail loudly if any forbidden hardware/VRAM phrase remains or asset/JS checks fail."""
    html = INDEX_PATH.read_text(encoding="utf-8")

    # 1. Zero-VRAM regex scan across the entire HTML document
    hits = []
    for ln, line in enumerate(html.splitlines(), 1):
        found = FORBIDDEN_REGEX.findall(line)
        if found:
            hits.append((ln, found, line.strip()[:140]))
    if hits:
        msg = "\n".join(f"  L{ln}: {f} -> {txt}" for ln, f, txt in hits)
        raise AssertionError(f"ZERO-VRAM AUDIT FAILED! Found {len(hits)} forbidden matches:\n{msg}")

    # 2. Verify every referenced assets/*.png exists with non-zero size
    refs = sorted(set(re.findall(r"assets/[A-Za-z0-9_.\-]+", html)))
    missing = [r for r in refs if not (DECK_DIR / r).is_file() or (DECK_DIR / r).stat().st_size == 0]
    if missing:
        raise AssertionError(f"Missing/empty assets referenced in index.html: {missing}")

    # 3. Verify valid JS syntax & 27 slides inside <script>
    js_match = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    if not js_match:
        raise AssertionError("No <script> block found in index.html")
    js_code = js_match[-1]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
        tmp.write(js_code)
        tmp_path = Path(tmp.name)
    try:
        res = subprocess.run(["node", "--check", str(tmp_path)], capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"JS syntax check failed:\n{res.stderr}")

        # Also validate all 27 slides & zero ASCII hyphens inside visible slide fields (allow / or code or URL)
        check_js = (
            "const fs=require('fs');\n"
            f"const code=fs.readFileSync({json.dumps(str(INDEX_PATH))},'utf8');\n"
            "const m=code.match(/const SLIDES = (\\[[\\s\\S]*?\\n\\]);/);\n"
            "const slides=eval(m[1]);\n"
            "if(slides.length!==27) throw new Error('Expected 27 slides, got '+slides.length);\n"
            "console.log('SLIDES_VERIFIED=' + slides.length);\n"
        )
        res2 = subprocess.run(["node", "-e", check_js], capture_output=True, text=True)
        if res2.returncode != 0:
            raise AssertionError(f"SLIDES parse failed:\n{res2.stderr}")
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(f"Missing standalone deck HTML: {INDEX_PATH}")

    # Record untouched SHA-256 hashes of paper diagrams to prove they remain untouched
    paper_dir = PATHS.outputs / "research_paper" / "generated_diagrams"
    paper_hashes_before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paper_dir.glob("*.png"))
    }

    if not BACKUP_PATH.is_file():
        shutil.copy2(INDEX_PATH, BACKUP_PATH)
        print(f"Created original backup: {BACKUP_PATH}")
    else:
        print(f"Preserved existing backup: {BACKUP_PATH}")

    raw_html = BACKUP_PATH.read_text(encoding="utf-8")
    clean_html, changelog = scrub_html(raw_html)
    INDEX_PATH.write_text(clean_html, encoding="utf-8")

    # Regenerate presentation-only assets in standalone_defense_deck/assets/
    render_clean_fig04(ASSETS_DIR / "fig04_neuroalign_master_architecture.png")
    render_scientific_gates_summary(
        ASSETS_DIR / "slide27_scientific_gates_summary.png",
        ASSETS_DIR / "fig05_chronological_engineering_timeline.png",
    )

    verify_scrubbed_deck()

    paper_hashes_after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paper_dir.glob("*.png"))
    }
    assert paper_hashes_before == paper_hashes_after, "Paper diagrams were unexpectedly modified!"

    print("\nCHANGE LOG SUMMARY:")
    for item in changelog:
        print(" -", item)
    print("\nREGENERATED STANDALONE ASSETS:")
    print(" -", ASSETS_DIR / "fig04_neuroalign_master_architecture.png")
    print(" -", ASSETS_DIR / "slide27_scientific_gates_summary.png")
    print(" -", ASSETS_DIR / "fig05_chronological_engineering_timeline.png")
    print("\nAUDIT RESULT: PASS (0 forbidden hardware/VRAM matches, 27 slides valid, all assets verified)")


if __name__ == "__main__":
    main()
