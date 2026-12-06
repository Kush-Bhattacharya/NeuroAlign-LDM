"""Part 1 figures: Dataset (D1-D3, mosaic), Related (R1), EDA (E1, E2), Pipeline (P1, P2), Milestones (M1), Hero."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image

from scripts.valli_style import (
    OKABE,
    NumberRegistry,
    add_panel_letter,
    load_json,
    metric_dir,
    save_fig,
    style_ax,
)
from src.eval.stage1_audit import ERP_POSTERIOR_CHS, SFREQ, TIMES_MS, _split_half_ceiling
from src.utils.paths import PATHS


def _concept_label(raw: str) -> str:
    return raw.split("_", 1)[1].replace("_", " ") if "_" in raw else raw


def build_stimuli_mosaic_and_hero(reg: NumberRegistry) -> None:
    """Create 12-image THINGS-EEG2 stimulus mosaic (Slide 5) and hero strip (Slides 1 & 23)."""
    splits = load_json(PATHS.splits)
    val_paths = splits["val"]["image_paths"]
    rng = np.random.default_rng(7)
    pick_indices = sorted(rng.choice(len(val_paths), size=12, replace=False).tolist())

    fig, axes = plt.subplots(2, 6, figsize=(13.33, 5.2))
    fig.suptitle("THINGS-EEG2 Validation Stimuli (12 Unseen Concepts)", fontsize=18, fontweight="bold", y=0.98)
    for ax, idx in zip(axes.flat, pick_indices):
        im = Image.open(PATHS.imgs / val_paths[idx]).convert("RGB").resize((224, 224), Image.BICUBIC)
        ax.imshow(im)
        concept_raw = Path(val_paths[idx]).parent.name
        ax.set_title(_concept_label(concept_raw), fontsize=12, fontweight="bold", pad=4)
        ax.axis("off")
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    save_fig(fig, "stimuli_mosaic_12")
    reg.log("stimuli_mosaic_12", "n_concepts_shown", 12, "data/targets/splits.json", "Fixed-seed validation sample")

    # Hero strip for Slides 1 & 23 using a real showcase test trial (00002_antelope, index 1)
    test_idx = 1
    test_meta = np.load(PATHS.imgs / "image_metadata.npy", allow_pickle=True).item()
    concept = test_meta["test_img_concepts"][test_idx]
    gt_file = PATHS.imgs / "test_images" / concept / test_meta["test_img_files"][test_idx]
    recon_file = PATHS.outputs / "reconstructions" / "test_locked" / "neuroalign_locked_semantic" / f"img_{test_idx:03d}.png"
    dual_file = PATHS.outputs / "reconstructions" / "test_locked" / "neuroalign_dual_sdedit" / f"img_{test_idx:03d}.png"

    with np.load(PATHS.demo_cache / "demo_metadata.npz") as meta:
        erp = meta["erp_post5_32"][0]
        times = meta["times_ms"]

    fig = plt.figure(figsize=(13.33, 4.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.35, 1.0, 1.0], wspace=0.20)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(Image.open(gt_file).convert("RGB").resize((320, 320), Image.BICUBIC))
    ax0.set_title(f"1. Seen Photo\n({_concept_label(concept)})", fontsize=14, fontweight="bold")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 1])
    style_ax(ax1)
    ax1.axvspan(50, 250, color=OKABE["early"], alpha=0.16, label="Early 50-250 ms")
    ax1.axvspan(150, 350, color=OKABE["late"], alpha=0.16, label="Late 150-350 ms")
    ax1.plot(times, erp, color=OKABE["real"], lw=2.2)
    ax1.axvline(0, color="#333333", ls="--", lw=1.0)
    ax1.set_title("2. Posterior EEG (k=80)", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Whitened Amp (a.u.)")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none", fontsize=12)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(Image.open(recon_file).convert("RGB").resize((320, 320), Image.BICUBIC))
    ax2.set_title("3. Semantic Prior\n(t_init = 1.00)", fontsize=14, fontweight="bold", color=OKABE["real"])
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 3])
    ax3.imshow(Image.open(dual_file).convert("RGB").resize((320, 320), Image.BICUBIC))
    ax3.set_title("4. Dual-Pathway\n(t_init = 0.85)", fontsize=14, fontweight="bold", color=OKABE["early"])
    ax3.axis("off")

    save_fig(fig, "hero_strip")
    reg.log("hero_strip", "showcase_concept", concept, "outputs/demo_cache/demo_index.json", "Unseen test idx 1")


def build_d1_rsvp_timeline(reg: NumberRegistry) -> None:
    """D1: THINGS-EEG2 RSVP paradigm (-200 to +800 ms epoch vs 5 Hz neighbours)."""
    fig, ax = plt.subplots(figsize=(13.33, 5.2))
    ax.set_xlim(-240, 860)
    ax.set_ylim(-1.3, 2.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("Time Relative to Target Photo Onset (ms)", fontsize=14, fontweight="bold")
    ax.set_title("RSVP Presents 5 Photos/s, Creating Neighbour Overlap Beyond 350 ms", fontsize=17, fontweight="bold", pad=14)

    # Shade neighbouring images inside epoch bracket (100..800ms overlap regions)
    ax.axvspan(100, 350, color=OKABE["late"], alpha=0.12, label="Late Meaning Window (150-350 ms cutoff)")
    ax.axvspan(350, 800, color=OKABE["noise"], alpha=0.14, label="Strong Subsequent-Photo Overlap (>350 ms)")

    events = [(-200, "k - 1\nPhoto", "#999999"), (0, "Target k\nPhoto", OKABE["real"]), (200, "k + 1\nPhoto", OKABE["early"]), (400, "k + 2\nPhoto", OKABE["noise"]), (600, "k + 3\nPhoto", OKABE["noise"])]
    for start_t, label, col in events:
        rect = mpatches.Rectangle((start_t, 0.75), 100, 0.85, facecolor=col, edgecolor="#1A1A1A", lw=1.2, alpha=0.90 if start_t == 0 else 0.78)
        ax.add_patch(rect)
        ax.text(start_t + 50, 1.18, f"{label}\n100 ms ON", ha="center", va="center", color="white" if start_t == 0 else "#1A1A1A", fontsize=11.5, fontweight="bold")
        blank = mpatches.Rectangle((start_t + 100, 0.75), 100, 0.85, facecolor="#EEEEEE", edgecolor="#BBBBBB", lw=1.0, hatch="///")
        ax.add_patch(blank)
        ax.text(start_t + 150, 1.18, "Blank\n100 ms", ha="center", va="center", color="#555555", fontsize=11.5)

    # Epoch bracket below
    ax.plot([-200, 800], [0.18, 0.18], color="#1A1A1A", lw=2.4)
    for t in (-200, 0, 800):
        ax.plot([t, t], [0.05, 0.31], color="#1A1A1A", lw=2.2)
    ax.text(300, -0.18, "Extracted EEG Epoch: -200 to +800 ms (200 samples @ 200 Hz)", ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(0, 1.78, "Stimulus onset (0 ms)", ha="center", va="bottom", fontsize=13, fontweight="bold", color=OKABE["real"])
    ax.annotate("", xy=(0, 1.65), xytext=(0, 1.76), arrowprops=dict(arrowstyle="->", color=OKABE["real"], lw=2))

    # Highlight early & late bands near axis
    ax.add_patch(mpatches.Rectangle((50, -0.75), 200, 0.30, facecolor=OKABE["early"], alpha=0.45, edgecolor=OKABE["early"]))
    ax.text(150, -0.60, "Early Layout (50-250 ms)", ha="center", va="center", fontsize=12, fontweight="bold")
    ax.add_patch(mpatches.Rectangle((150, -1.12), 200, 0.30, facecolor=OKABE["late"], alpha=0.45, edgecolor=OKABE["late"]))
    ax.text(250, -0.97, "Late Probe Cutoff (150-350 ms); Brain-CLIP 0-600 ms", ha="center", va="center", fontsize=12, fontweight="bold")

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=12)
    save_fig(fig, "D1_rsvp_timeline")
    reg.log("D1", "stimulus_on_blank_ms", "100 ms ON / 100 ms blank (5 Hz)", "configs/preprocess.yaml", "Gifford et al. 2022")


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, subtitle: str, kind: str = "frozen") -> None:
    if kind == "trained":
        fc, ec = OKABE["train_fill"], OKABE["train_edge"]
    elif kind == "data":
        fc, ec = "#F7F9F9", "#555555"
    else:
        fc, ec = OKABE["frozen_fill"], OKABE["frozen_edge"]
    patch = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", facecolor=fc, edgecolor=ec, lw=1.8)
    ax.add_patch(patch)
    badge = "* " if kind == "frozen" else ""
    ax.text(x + w / 2, y + h * 0.62, f"{badge}{title}", ha="center", va="center", fontsize=13, fontweight="bold", color="#1A1A1A")
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=12, color="#333333")


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, label: str = "") -> None:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.40", lw=1.8, color="#333333"))
    if label:
        ax.text(
            (x1 + x2) / 2,
            (y1 + y2) / 2 - 0.16,
            label,
            ha="center",
            va="top",
            fontsize=11.5,
            color="#333333",
            bbox=dict(fc="white", ec="none", pad=1.2),
        )


def build_d2_data_flow(reg: NumberRegistry) -> None:
    """D2: Parallel EEG tensor pipeline and cached image targets with exact tensor shapes."""
    fig, ax = plt.subplots(figsize=(13.33, 5.5))
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    ax.set_title("Data Flow Turns Raw 1,000 Hz EEG and Photos into Aligned Cached Tensors", fontsize=16, fontweight="bold", pad=8)

    # Top lane: EEG
    _draw_box(ax, 0.3, 3.8, 2.5, 1.4, "Raw EEG .npy", "63 ch @ 1,000 Hz\n~82k trials / subj", "data")
    _draw_box(ax, 4.1, 3.8, 2.9, 1.4, "Clean Epochs", "Notch, 0.1-40 Hz\nICA + CAR + MVNN", "data")
    _draw_box(ax, 8.6, 3.8, 6.1, 1.4, "Concept-Disjoint Tensors (float16)", "Train (14540,4,63,200) | Val (2000,4,63,200)\nTest (200,80,63,200) - Locked SHA-256", "trained")
    _draw_arrow(ax, 2.85, 4.5, 4.05, 4.5, "downsample")
    _draw_arrow(ax, 7.05, 4.5, 8.55, 4.5, "63x200 @ 200Hz")

    # Bottom lane: Photos
    _draw_box(ax, 0.3, 0.9, 2.5, 1.4, "THINGS Photos", "500 x 500 .jpg\n1,854 concepts", "data")
    _draw_box(ax, 4.1, 1.70, 3.7, 1.25, "OpenCLIP ViT-H/14", "Frozen teacher (*)", "frozen")
    _draw_box(ax, 4.1, 0.20, 3.7, 1.25, "SD 1.5 VAE Encoder", "Frozen teacher (*)", "frozen")
    _draw_box(ax, 9.2, 1.70, 5.5, 1.25, "CLIP Target Cache", "(N, 1024) raw | norm 22.2 +/- 1.15", "data")
    _draw_box(ax, 9.2, 0.20, 5.5, 1.25, "Layout Latent Cache", "(N, 4, 16, 16) | PCA-256: 92.6% var", "data")
    _draw_arrow(ax, 2.85, 1.9, 4.05, 2.3)
    _draw_arrow(ax, 2.85, 1.3, 4.05, 0.80)
    _draw_arrow(ax, 7.85, 2.3, 9.15, 2.3, "1024-d")
    _draw_arrow(ax, 7.85, 0.80, 9.15, 0.80, "4x16x16")

    ax.text(0.3, 5.85, "* Grey boxes = frozen pretrained models | Blue boxes = fitted/split project tensors", fontsize=12, color="#555555")
    save_fig(fig, "D2_data_flow")
    reg.log("D2", "splits_counts", "1,454 train / 200 val / 200 test concepts", "data/targets/splits.json")


def build_d3_sample_strip_erp(reg: NumberRegistry) -> None:
    """D3: Six unseen stimuli plus real sub-08 posterior ERP under the first concept."""
    meta = np.load(PATHS.demo_cache / "demo_metadata.npz")
    idx_data = load_json(PATHS.demo_cache / "demo_index.json")
    chosen = idx_data["trials"][:6]
    times = meta["times_ms"]
    erp0 = meta["erp_post5_32"][0]

    fig = plt.figure(figsize=(13.33, 5.3))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.05, 1.1], hspace=0.42, wspace=0.20)
    fig.suptitle("Data = Stimulus Image Paired with Brain Response (Held-Out Test)", fontsize=16, fontweight="bold", y=0.98)

    for c_i, t in enumerate(chosen):
        ax = fig.add_subplot(gs[0, c_i])
        gt_img = PATHS.demo_cache / "trials" / t["folder"] / "gt.webp"
        ax.imshow(Image.open(gt_img).convert("RGB").resize((224, 224), Image.BICUBIC))
        ax.set_title(_concept_label(t["concept"]), fontsize=12, fontweight="bold")
        ax.axis("off")

    ax_erp = fig.add_subplot(gs[1, :])
    style_ax(ax_erp)
    ax_erp.axvspan(50, 250, color=OKABE["early"], alpha=0.14, label="Early window (50-250 ms)")
    ax_erp.axvspan(150, 350, color=OKABE["late"], alpha=0.14, label="Late semantic window (150-350 ms)")
    ax_erp.axvline(0, color="#333333", ls="--", lw=1.1)
    ax_erp.axhline(0, color="#999999", ls=":", lw=1.0)
    ax_erp.plot(times, erp0, color=OKABE["real"], lw=2.3, label=f"Posterior-5 ERP ({_concept_label(chosen[0]['concept'])}, k=80)")
    ax_erp.set_xlabel("Time (ms)")
    ax_erp.set_ylabel("MVNN Amplitude (a.u.)")
    ax_erp.set_title(f"sub-08 Posterior Response (O1/Oz/O2/PO7/PO8) for '{_concept_label(chosen[0]['concept'])}'", fontsize=14, fontweight="bold")
    ax_erp.legend(loc="upper right", ncol=3, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=12)
    save_fig(fig, "D3_sample_strip_erp")
    reg.log("D3", "concepts", ", ".join(t["concept"] for t in chosen), "outputs/demo_cache/demo_index.json")


def build_r1_timeline(reg: NumberRegistry) -> None:
    """R1: 2022-2024 fMRI (top track) vs EEG (bottom track) converging into NeuroAlign-LDM."""
    fig, ax = plt.subplots(figsize=(13.33, 5.2))
    ax.set_xlim(2021.7, 2026.9)
    ax.set_ylim(-0.3, 3.2)
    ax.axis("off")
    ax.set_title("NeuroAlign-LDM Bridges Two-Pathway fMRI Ideas with Honest EEG Decoding", fontsize=16, fontweight="bold", pad=10)

    # Tracks
    ax.plot([2022.0, 2025.8], [2.25, 2.25], color="#999999", lw=3)
    ax.plot([2022.0, 2025.8], [0.75, 0.75], color=OKABE["real"], lw=3)
    ax.text(2021.75, 2.25, "fMRI\nTrack", ha="left", va="center", fontsize=13, fontweight="bold", color="#555555")
    ax.text(2021.75, 0.75, "EEG\nTrack", ha="left", va="center", fontsize=13, fontweight="bold", color=OKABE["real"])

    fmri_nodes = [
        (2023.1, "Takagi & Nishimoto\nCVPR 2023\n(Two-pathway SD)"),
        (2023.5, "Ozcelik & VanRullen\nBrain-Diffuser 2023\n(SDEdit layout start)"),
        (2024.3, "Scotti et al.\nMindEye / MindEye2\n(Prior + per-subj)"),
    ]
    eeg_nodes = [
        (2023.2, "Bai et al.\nDreamDiffusion 2023\n(Leak warning)"),
        (2024.1, "Song et al.\nNICE ICLR 2024\n(13.8% 200-way gate)"),
        (2024.8, "Li et al.\nATM NeurIPS 2024\n(IP-Adapter EEG)"),
    ]
    for x, lbl in fmri_nodes:
        ax.scatter([x], [2.25], s=180, color="#666666", zorder=5)
        ax.text(x, 2.45, lbl, ha="center", va="bottom", fontsize=12, bbox=dict(boxstyle="round,pad=0.35", fc="#EAECEE", ec="#7F8C8D"))
    for x, lbl in eeg_nodes:
        ax.scatter([x], [0.75], s=180, color=OKABE["real"], zorder=5)
        ax.text(x, 0.52, lbl, ha="center", va="top", fontsize=12, bbox=dict(boxstyle="round,pad=0.35", fc="#D6EAF8", ec=OKABE["real"]))

    # Our node
    ox, oy = 2026.05, 1.50
    ax.scatter([ox], [oy], s=260, color=OKABE["early"], zorder=6)
    ax.text(ox + 0.08, oy, "NeuroAlign-LDM (2026)\nTime-split EEG + Flow Prior\nNon-circular + BAG audit", ha="left", va="center", fontsize=13, fontweight="bold", bbox=dict(boxstyle="round,pad=0.45", fc="#E8F8F5", ec=OKABE["early"], lw=2))
    for sx, sy in [(2023.5, 2.25), (2024.3, 2.25), (2024.8, 0.75)]:
        ax.annotate("", xy=(ox - 0.06, oy), xytext=(sx + 0.05, sy), arrowprops=dict(arrowstyle="-|>", lw=1.6, ls="--", color="#555555"))

    save_fig(fig, "R1_related_work_timeline")
    reg.log("R1", "nice_benchmark_top1", "13.8% 200-way test", "Song et al., ICLR 2024 (THINGS-EEG2)")


def build_e1_and_e2_eda(reg: NumberRegistry) -> None:
    """E1 (4-panel biological validity) & E2 (noise ceiling variants + 63x63 correlation vs Gaussian)."""
    p3 = metric_dir("sub-08_phase3_audit.json")
    ch_names = load_json(PATHS.processed / "sub-08" / "ch_names.json")
    test_eeg = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    grand_erp = np.mean(test_eeg, axis=(0, 1))
    gfp = np.std(grand_erp, axis=0)
    post_idx = [ch_names.index(c) for c in ERP_POSTERIOR_CHS]
    post_mean = np.mean(grand_erp[post_idx], axis=0)

    # ---------------- Figure E1: 4 panels ----------------
    fig = plt.figure(figsize=(13.33, 7.3))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)

    # Panel A: ERP + GFP
    axA = fig.add_subplot(gs[0, 0])
    style_ax(axA)
    add_panel_letter(axA, "A")
    l1 = axA.plot(TIMES_MS, post_mean, color=OKABE["real"], lw=2.3, label="Posterior-5 ERP")
    axA.axvline(0, color="#333333", ls="--", lw=1.0)
    axA.axhline(0, color="#AAAAAA", ls=":", lw=0.9)
    axA2 = axA.twinx()
    axA2.spines["top"].set_visible(False)
    l2 = axA2.plot(TIMES_MS, gfp, color=OKABE["noise"], lw=2.0, ls="-.", label="Global Field Power")
    axA2.set_ylabel("GFP (a.u.)", fontsize=13, color=OKABE["noise"])
    axA2.tick_params(axis="y", colors=OKABE["noise"], labelsize=12)
    # Mark P100 & N170 cleanly outside signal clutter
    t100_i = int(np.argmin(np.abs(TIMES_MS - 100)))
    t170_i = int(np.argmin(np.abs(TIMES_MS - 170)))
    axA.annotate("P100", xy=(100, post_mean[t100_i]), xytext=(35, 0.20), arrowprops=dict(arrowstyle="->", color="#222"), fontsize=12, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1))
    axA.annotate("N170", xy=(170, post_mean[t170_i]), xytext=(215, -0.175), arrowprops=dict(arrowstyle="->", color="#222"), fontsize=12, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1))
    axA.set_ylim(-0.22, 0.25)
    axA.set_title("Visual P100 & N170 Evoked Peaks", fontsize=14, fontweight="bold")
    axA.set_xlabel("Time (ms)")
    axA.set_ylabel("ERP Amp (a.u.)")
    lines = l1 + l2
    axA.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, facecolor="white", fontsize=11.5)

    # Panel B: 4 topomaps at 0, 100, 170, 300 ms
    axB_host = fig.add_subplot(gs[0, 1])
    axB_host.axis("off")
    add_panel_letter(axB_host, "B", x=-0.04, y=1.07)
    axB_host.set_title("Occipital Visual Topography (Shared Scale)", fontsize=14, fontweight="bold", pad=18)
    sub_gs = gs[0, 1].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.14], wspace=0.10)
    info = mne.create_info(ch_names=ch_names, sfreq=SFREQ, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    t_marks = [0, 100, 170, 300]
    t_idxs = [int(np.argmin(np.abs(TIMES_MS - t))) for t in t_marks]
    vmax = float(max(np.max(np.abs(grand_erp[:, i])) for i in t_idxs))
    last_im = None
    for idx_i, (t_ms, ti) in enumerate(zip(t_marks, t_idxs)):
        axt = fig.add_subplot(sub_gs[0, idx_i])
        last_im, _ = mne.viz.plot_topomap(grand_erp[:, ti], info, axes=axt, show=False, cmap="RdBu_r", vlim=(-vmax, vmax), contours=4)
        axt.set_title(f"{t_ms} ms", fontsize=12, fontweight="bold")
    cax = fig.add_subplot(sub_gs[0, 4])
    cb = plt.colorbar(last_im, cax=cax)
    cb.ax.tick_params(labelsize=11)

    # Panel C: Sliding 50 ms Ridge probe accuracy over time
    axC = fig.add_subplot(gs[1, 0])
    style_ax(axC)
    add_panel_letter(axC, "C")
    wins = p3["probe_a_sliding"]["windows"]
    t_mids = [w["t_mid_ms"] for w in wins]
    acc_k80 = [w["clip_test_k80"]["top1"] for w in wins]
    acc_k4 = [w["clip_val_k4"]["top1"] for w in wins]
    axC.axvspan(50, 250, color=OKABE["early"], alpha=0.18, label="Early (50-250 ms)")
    axC.axvspan(150, 350, color=OKABE["late"], alpha=0.18, label="Late (150-350 ms)")
    axC.plot(t_mids, acc_k80, "-o", color=OKABE["real"], lw=2.3, ms=5, label="Ridge 50ms (test k=80)")
    axC.plot(t_mids, acc_k4, "--s", color=OKABE["sky"], lw=1.8, ms=4, label="Ridge 50ms (val k=4)")
    axC.axhline(0.5, color="#888888", ls=":", lw=1.5, label="Chance = 0.5% (200-way)")
    axC.axvline(0, color="#333333", ls="--", lw=1.0)
    axC.set_ylim(0.35, 3.25)
    axC.set_title("Decoding Sits at Chance Until +80 ms", fontsize=14, fontweight="bold")
    axC.set_xlabel("Window Midpoint (ms)")
    axC.set_ylabel("200-Way Top-1 (%)")
    axC.legend(loc="upper right", frameon=True, facecolor="white", fontsize=10.5)

    # Panel D: Channel & brightness check (17 vs 63 vs brightness floor)
    axD = fig.add_subplot(gs[1, 1])
    style_ax(axD)
    add_panel_letter(axD, "D")
    pc = p3["probe_c_channels_and_lum"]
    cats = ["17 Posterior\n(test k=80)", "All 63 Ch\n(test k=80)", "Brightness Floor\n(test, no EEG)"]
    vals = [pc["visual_17ch"]["test_k80"]["top1"], pc["all_63ch"]["test_k80"]["top1"], pc["lum_contrast_only"]["test"]["top1"]]
    cols = [OKABE["real"], OKABE["sky"], OKABE["shuffled"]]
    bars = axD.bar(cats, vals, color=cols, width=0.55, edgecolor="#1A1A1A", lw=1.0)
    axD.axhline(0.5, color="#888888", ls=":", lw=1.5, label="Chance (0.5%)")
    for b, v in zip(bars, vals):
        axD.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}%", ha="center", va="bottom", fontsize=13, fontweight="bold")
    axD.set_ylim(0, max(vals) + 2.5)
    axD.set_title("Visual Cortex Drives Decoding, Not Luminance", fontsize=14, fontweight="bold")
    axD.set_ylabel("200-Way Top-1 Accuracy (%)")
    axD.legend(loc="upper right", frameon=True, facecolor="white", fontsize=12)

    save_fig(fig, "E1_biological_validity")
    reg.log("E1", "channel_check_test_k80", f"17ch={vals[0]}%, 63ch={vals[1]}%, lum={vals[2]}%", "outputs/metrics/sub-08_phase3_audit.json", "One-off Phase 3 Ridge diagnostic")

    # ---------------- Figure E2: 2 panels (Noise ceiling variants + 63x63 corr) ----------------
    fig2, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.33, 4.9), gridspec_kw={"width_ratios": [1.45, 1.0, 1.0], "wspace": 0.30})
    style_ax(ax1)
    add_panel_letter(ax1, "A")
    variant_specs = [
        ("Default (ICA + Base + MVNN)", test_eeg, OKABE["real"], "-"),
        ("No ICA", np.load(PATHS.processed / "sub-08" / "audit_variants" / "no_ica" / "test_eeg.npy", mmap_mode="r"), OKABE["late"], "--"),
        ("No Baseline", np.load(PATHS.processed / "sub-08" / "audit_variants" / "no_baseline" / "test_eeg.npy", mmap_mode="r"), OKABE["early"], "-."),
        ("No MVNN (cov artifact)", np.load(PATHS.processed / "sub-08" / "audit_variants" / "no_mvnn" / "test_eeg.npy", mmap_mode="r"), OKABE["noise"], ":"),
    ]
    for label, arr, col, ls in variant_specs:
        mu_c, _ = _split_half_ceiling(arr, n_splits=10, seed=42)
        ax1.plot(TIMES_MS, mu_c, color=col, ls=ls, lw=2.2, label=f"{label} (pk={mu_c.max():.2f})")
    ax1.axvline(0, color="#333333", ls="--", lw=1.0)
    ax1.axhline(0, color="#888888", ls=":", lw=1.2)
    ax1.set_title("Preprocessing Split-Half Ceiling", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Spearman-Brown r")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=11)

    # Panel B: 63x63 channel correlation vs Gaussian noise matrix on shared [-0.3, 1.0] scale
    add_panel_letter(ax2, "B")
    val_eeg = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
    x_flat = np.asarray(val_eeg[:500, 0, :, :], dtype=np.float32).transpose(1, 0, 2).reshape(63, -1)
    corr_eeg = np.corrcoef(x_flat)
    rng = np.random.default_rng(42)
    corr_gauss = np.corrcoef(rng.standard_normal(x_flat.shape, dtype=np.float32))
    ax2.imshow(corr_eeg, cmap="RdBu_r", vmin=-0.35, vmax=1.0, aspect="auto")
    ax2.set_title("Real EEG 63x63 Corr\n(|offdiag|={:.3f})".format(p3["manifold"]["eeg_offdiag_mean_abs_corr"]), fontsize=13, fontweight="bold")
    ax2.set_xlabel("Channel Index")
    ax2.set_ylabel("Channel Index")

    im3 = ax3.imshow(corr_gauss, cmap="RdBu_r", vmin=-0.35, vmax=1.0, aspect="auto")
    ax3.set_title("Gaussian Noise 63x63\n(|offdiag|={:.4f})".format(p3["manifold"]["gaussian_offdiag_mean_abs_corr"]), fontsize=13, fontweight="bold")
    ax3.set_xlabel("Channel Index")
    cb3 = plt.colorbar(im3, ax=[ax2, ax3], fraction=0.028, pad=0.03)
    cb3.set_label("Pearson r", fontsize=12)
    save_fig(fig2, "E2_noise_ceiling_and_corr")
    reg.log("E2", "noise_ceiling_peaks", f"default={p3['noise_ceiling']['default']['peak_r_sb']:.4f}, no_ica={p3['noise_ceiling']['no_ica']['peak_r_sb']:.4f}, no_base={p3['noise_ceiling']['no_baseline']['peak_r_sb']:.4f}, no_mvnn={p3['noise_ceiling']['no_mvnn']['peak_r_sb']:.4f}", "outputs/metrics/sub-08_phase3_audit.json")


def build_p1_p2_m1(reg: NumberRegistry) -> None:
    """P1 (8 phases + Gates A-E), P2 (test-time architecture with true 0-600ms BrainCLIP slice), M1 (gate timeline)."""
    # ---------------- P1: 8-phase flow, 2 rows of 4 ----------------
    fig, ax = plt.subplots(figsize=(13.33, 6.8))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    ax.set_title("8-Phase Pipeline Passed 5 Hard Gates Before Touching Locked Test Data", fontsize=16, fontweight="bold", pad=10)

    phases = [
        (0.4, 4.9, "1. Setup & Targets", "Disjoint 1454/200/200\nOpenCLIP 1024-d & VAE\nSD1.5: 2.27GB, 2.9s/img", "frozen", "Gate A\n3/3 tests", 7.65),
        (4.3, 4.9, "2. Clean EEG (sub-08)", "0.1-40 Hz, FastICA\n-200..800 ms @ 200 Hz\nTrain-only MVNN", "data", None, 7.65),
        (8.2, 4.9, "3. Signal Audit", "ERP, GFP, Topomaps\nSplit-half ceiling\n4 RidgeCV probes", "data", "Gate B\n4/4 tests", 7.65),
        (12.1, 4.9, "4. Pilot (sub-08)", "Brain-CLIP (21.73% k=4)\nEarly layout MLP/Ridge\n8/8 Pilot Audit", "trained", "Gate C\n>13.8%", 7.65),
        (0.4, 1.4, "5. Scale 10 Subjects", "Per-subject adapter\nSub-08 29.68% | LOSO\n5-model ensemble", "trained", None, 0.65),
        (4.3, 1.4, "6. Flow Prior", "Rectified Flow (10.9M)\n581,600 noise pairs\nNorm ~22.2 preserved", "trained", "Gate D\n18/18 tests", 0.65),
        (8.2, 1.4, "7. Val Gen & Lock", "Val-50 sweep only\nIndependent scorers\nw=7.0, t=1.00 / 0.85", "trained", "Gate E\n22/22 tests", 0.65),
        (12.1, 1.4, "8. Test Once & Demo", "Locked 200 concepts\nBAG controls & SNR\nOffline HTML + game", "trained", "Final\nLocked SHA", 0.65),
    ]
    for x, y, title, sub, kind, gate, gy in phases:
        _draw_box(ax, x, y, 3.2, 2.0, title, sub, kind=kind)
        if gate:
            gx = x + 1.6
            diam = mpatches.RegularPolygon((gx, gy), numVertices=4, radius=0.48, facecolor="#FEF5E7", edgecolor=OKABE["red"], lw=1.8)
            ax.add_patch(diam)
            ax.text(gx, gy, gate, ha="center", va="center", fontsize=10, fontweight="bold", color=OKABE["red"])

    for x1, y1, x2, y2 in [(3.65, 5.9, 4.25, 5.9), (7.55, 5.9, 8.15, 5.9), (11.45, 5.9, 12.05, 5.9), (3.65, 2.4, 4.25, 2.4), (7.55, 2.4, 8.15, 2.4), (11.45, 2.4, 12.05, 2.4)]:
        _draw_arrow(ax, x1, y1, x2, y2)
    ax.plot([13.7, 13.7, 2.0, 2.0], [4.85, 4.15, 4.15, 3.50], color="#555555", ls="--", lw=1.6)
    ax.annotate("", xy=(2.0, 3.45), xytext=(2.0, 3.70), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.6, color="#555555"))
    save_fig(fig, "P1_eight_phase_flow")
    reg.log("P1", "phase6_pairs_and_gate_a", "581,600 pairs; Gate A 2.267 GB / 2.90 s/img (bs=2)", "src/train/train_flow_prior.py & phase7_val_sweep.json")

    # ---------------- P2: Test-time two-pathway architecture ----------------
    fig2, ax2 = plt.subplots(figsize=(13.33, 5.8))
    ax2.set_xlim(0, 16.2)
    ax2.set_ylim(0, 6.8)
    ax2.axis("off")
    ax2.set_title("Test-Time Dual Pathway: Early Layout SDEdit + Late Brain-CLIP Semantic Prior", fontsize=16, fontweight="bold", pad=10)

    _draw_box(ax2, 0.3, 2.5, 2.2, 1.7, "Clean EEG", "63 x 200 @ 200Hz\n-200..800 ms", "data")
    # Early lane
    _draw_box(ax2, 3.6, 4.4, 2.7, 1.4, "Early Slice", "17 posterior ch\n50-250 ms (17 x 40)", "data")
    _draw_box(ax2, 6.9, 4.4, 2.7, 1.4, "Layout MLP", "Predicts PCA-256\n-> 4x16x16 latent", "trained")
    _draw_box(ax2, 10.3, 4.4, 2.3, 1.4, "SDEdit Init", "Upsample 4x64x64\nt_init = 0.85", "data")
    # Late lane (checked against configs/stage_brain_clip.yaml -> 0-600 ms [40:160], all 63 ch!)
    _draw_box(ax2, 3.6, 0.9, 2.7, 1.4, "Full Post-Stim", "All 63 ch, 0-600 ms\n[40:160] (63 x 120)", "data")
    _draw_box(ax2, 6.9, 0.9, 2.7, 1.4, "Brain-CLIP", "Adapter + Transformer\n-> 1024-d unit vec", "trained")
    _draw_box(ax2, 10.3, 0.9, 2.3, 1.4, "Flow Prior", "15-step ODE (10.9M)\n-> raw norm ~22.2", "trained")
    # Merge into frozen SD 1.5
    _draw_box(ax2, 13.5, 2.4, 2.3, 1.9, "SD 1.5 U-Net\n+ IP-Adapter", "Frozen (*), w=7.0\n-> 512x512 RGB", "frozen")

    _draw_arrow(ax2, 2.55, 3.6, 3.55, 5.0, "50-250ms")
    _draw_arrow(ax2, 2.55, 3.0, 3.55, 1.6, "0-600ms")
    _draw_arrow(ax2, 6.35, 5.1, 6.85, 5.1)
    _draw_arrow(ax2, 9.65, 5.1, 10.25, 5.1)
    _draw_arrow(ax2, 6.35, 1.6, 6.85, 1.6)
    _draw_arrow(ax2, 9.65, 1.6, 10.25, 1.6, "1024-d")
    _draw_arrow(ax2, 12.65, 5.1, 13.45, 3.7, "z_t0")
    _draw_arrow(ax2, 12.65, 1.6, 13.45, 2.9, "CLIP")
    ax2.text(0.3, 0.2, "Code check (stage_brain_clip.yaml): Brain-CLIP consumes all 63 ch over 0-600 ms [40:160]; empty SD text prompt.", fontsize=12, color="#555555")
    save_fig(fig2, "P2_test_architecture")
    reg.log("P2", "brain_clip_slice", "all63 x [40:160] (0-600 ms, 120 samples)", "configs/stage_brain_clip.yaml")

    # ---------------- M1: Gate timeline ----------------
    fig3, ax3 = plt.subplots(figsize=(7.2, 5.0))
    ax3.set_xlim(-0.5, 6.5)
    ax3.set_ylim(-1.6, 1.8)
    ax3.axis("off")
    ax3.set_title("All 5 Gates + Final Test Lock Passed <= 3.93 GB VRAM", fontsize=15, fontweight="bold")
    ax3.plot([0, 6], [0, 0], color="#444444", lw=2.5)
    gates = [
        (0, "Gate A", "Setup", "3/3 tests\n2.27 GB", OKABE["real"]),
        (1, "Gate B", "Audit", "0.5% pre-0\n4/4 tests", OKABE["real"]),
        (2, "Gate C", "Pilot", "21.73% val\n8/8 audit", OKABE["real"]),
        (3, "Phase 5", "10-Sub", "29.68% val\n15/15 tests", OKABE["early"]),
        (4, "Gate D", "Prior", "Norm 22.2\n18/18 tests", OKABE["early"]),
        (5, "Gate E", "Gen", "2.78 GB pk\n22/22 tests", OKABE["early"]),
        (6, "Phase 8", "Test", "42.0% FT\nBAG 0.613", OKABE["late"]),
    ]
    for x, gname, ph, note, col in gates:
        ax3.scatter([x], [0], s=260, marker="D", color=col, edgecolor="#1A1A1A", lw=1.4, zorder=5)
        ax3.text(x, 0.42 if x % 2 == 0 else -0.45, f"{gname}\n({ph})", ha="center", va="bottom" if x % 2 == 0 else "top", fontsize=12, fontweight="bold", color=col)
        ax3.text(x, -0.42 if x % 2 == 0 else 0.45, note, ha="center", va="top" if x % 2 == 0 else "bottom", fontsize=11, color="#222222")
    save_fig(fig3, "M1_gate_timeline")
    reg.log("M1", "phase8_peak_vram", "3.93 GB", "outputs/metrics/phase8_test_reconstruction_ladder.json")
