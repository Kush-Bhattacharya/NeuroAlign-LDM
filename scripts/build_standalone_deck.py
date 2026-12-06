"""Build 100% self-contained, CPU-only standalone defense presentation deck."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image
from scipy.signal import welch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.paths import PATHS


EXPECTED_TEST_EEG_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"

PAL: Dict[str, str] = {
    "navy": "#0F172A",
    "teal": "#0F766E",
    "indigo": "#3730A3",
    "indigo_mid": "#4338CA",
    "amber": "#D97706",
    "red": "#DC2626",
    "slate": "#475569",
    "muted": "#64748B",
    "bg_slate": "#F8FAFC",
    "bg_navy": "#F1F5F9",
    "bg_teal": "#F0FDFA",
    "bg_indigo": "#EEF2FF",
    "bg_red": "#FEF2F2",
    "bg_amber": "#FFFBEB",
    "border": "#CBD5E1",
}

ASSET_SEARCH_DIRS: Tuple[Path, ...] = (
    PATHS.outputs / "research_paper" / "generated_diagrams",
    PATHS.figures,
    PATHS.outputs / "pilot_bundle_sub08_phase1_to_4" / "figures",
    PATHS.outputs / "pilot_bundle_phase6_flow_prior" / "figures",
    PATHS.outputs / "final_bundle_phase8_test" / "figures",
)

EXISTING_FIGURES: Tuple[str, ...] = (
    "fig01_neuro_visual_cascade.png",
    "fig02_rsvp_data_collection.png",
    "fig03_eeg_preprocessing_pipeline.png",
    "fig04_neuroalign_master_architecture.png",
    "fig05_chronological_engineering_timeline.png",
    "phase1_oracle_benchmark.png",
    "sub-08_phase3_erp_topomaps.png",
    "sub-08_phase3_noise_ceiling.png",
    "sub-08_phase3_manifold.png",
    "sub-08_phase3_sliding_ridge.png",
    "sub-08_phase4b_layout_val.png",
    "sub-08_phase4c_learning_curves.png",
    "check_a_saliency_occlusion.png",
    "check_b_geometry_rank.png",
    "check_d_rep_scaling.png",
    "check_e_semantic_distance.png",
    "check_h_val_retrieval_showcase.png",
    "phase5_unified_learning_curves.png",
    "phase5_loso_calibration_curve.png",
    "phase5_ensemble_uncertainty_val.png",
    "phase6_flow_prior_learning_curves.png",
    "check3_norm_rank_restoration.png",
    "check5_prior_uncertainty.png",
    "check6_val_prior_sd15_smoke.png",
    "phase7_sdedit_tinit_sweep.png",
    "phase7_cfg_sweep.png",
    "phase7_val_attribution_grid.png",
    "phase7_val_ambiguity_maps.png",
    "phase7_uncertainty_downstream.png",
    "phase8_test_rep_sweep.png",
    "phase8_test_scalp_saliency.png",
    "phase8_test_semantic_distance.png",
    "phase8_test_hero_grid.png",
    "phase8_test_bag_summary.png",
    "phase8_test_ambiguity_maps.png",
    "phase8_test_uncertainty_snr.png",
    "phase8_test_memorization_check.png",
)


def _setup_mpl() -> None:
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


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _make_mne_info(ch_names: Sequence[str]) -> mne.Info:
    info = mne.create_info(ch_names=list(ch_names), sfreq=200.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    return info


def _draw_topomap(
    ax: plt.Axes,
    values_63: np.ndarray,
    info: mne.Info,
    vmax: float | None = None,
    outline_color: str = "#0F172A",
) -> None:
    v = float(vmax) if vmax is not None else max(float(np.max(np.abs(values_63))), 1e-4)
    mne.viz.plot_topomap(
        values_63,
        info,
        axes=ax,
        show=False,
        cmap="RdBu_r",
        vlim=(-v, v),
        contours=5,
        outlines="head",
        sphere=None,
    )
    for line in ax.lines:
        line.set_color(outline_color)
        line.set_linewidth(1.25)
    for coll in ax.collections:
        if hasattr(coll, "set_edgecolor"):
            pass


def _nice_concept_name(concept_id: str) -> str:
    raw = concept_id.split("_", 1)[1] if "_" in concept_id else concept_id
    return raw.replace("_", " ").title()


def render_slide01_welcome_triptych(out_path: Path) -> None:
    """Render 3-row visual overview: Seen Photo -> 170 ms Scalp Activity -> Reconstructed Image."""
    _setup_mpl()
    demo_index = json.loads((PATHS.demo_cache / "demo_index.json").read_text(encoding="utf-8"))
    trials_by_folder = {t["folder"]: t for t in demo_index["trials"]}
    meta = np.load(PATHS.demo_cache / "demo_metadata.npz", allow_pickle=True)
    ch_names = [str(c) for c in meta["ch_names"]]
    info = _make_mne_info(ch_names)
    topos = meta["topo_170ms_32"]
    erps = meta["erp_post5_32"]
    times_ms = meta["times_ms"]

    chosen_folders = [
        "trial_001_00002_antelope",
        "trial_090_00091_hamburger",
        "trial_124_00125_orange",
    ]
    chosen = [trials_by_folder[f] for f in chosen_folders]
    vmax = max(float(np.max(np.abs(topos[t["local_idx"]]))) for t in chosen)

    fig = plt.figure(figsize=(13.2, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "From Human Vision to Unseen Image Reconstruction (Locked Test, Subject 08)",
        fontsize=15.5,
        fontweight="bold",
        color=PAL["navy"],
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        "Three held-out zero-shot test stimuli (never seen during training) decoded solely from 63-channel scalp EEG (k = 80 reps)",
        ha="center",
        va="center",
        fontsize=10.5,
        color=PAL["slate"],
    )

    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        width_ratios=[1.15, 1.0, 1.0, 1.0],
        height_ratios=[1.0, 0.96, 1.0],
        left=0.03,
        right=0.97,
        top=0.885,
        bottom=0.05,
        wspace=0.14,
        hspace=0.22,
    )

    row_labels = [
        ("ROW 1", "Seen Photograph\n(Unseen Test GT)", "200 held-out THINGS\nconcepts (zero overlap)", PAL["navy"], PAL["bg_navy"]),
        ("ROW 2", "170 ms Scalp EEG\n(N170 Visual Peak)", "Posterior O1/Oz/O2/PO7/PO8\n+ standard-1005 topomap", PAL["indigo"], PAL["bg_indigo"]),
        ("ROW 3", "NeuroAlign-LDM\nReconstruction", "Dual-pathway SD v1.5\n+ Rectified Flow prior", PAL["teal"], PAL["bg_teal"]),
    ]

    for r_idx, (tag, title, sub, col, bg) in enumerate(row_labels):
        ax_lbl = fig.add_subplot(gs[r_idx, 0])
        ax_lbl.set_xlim(0, 1)
        ax_lbl.set_ylim(0, 1)
        ax_lbl.axis("off")
        card = mpatches.FancyBboxPatch(
            (0.03, 0.06),
            0.94,
            0.88,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=bg,
            edgecolor=col,
            linewidth=1.8,
        )
        ax_lbl.add_patch(card)
        ax_lbl.text(0.50, 0.79, tag, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
        ax_lbl.text(0.50, 0.50, title, ha="center", va="center", fontsize=12.0, fontweight="bold", color=PAL["navy"])
        ax_lbl.text(0.50, 0.19, sub, ha="center", va="center", fontsize=9.0, color=PAL["slate"])

    for c_idx, trial in enumerate(chosen, start=1):
        folder = trial["folder"]
        cname = _nice_concept_name(trial["concept"])
        t_dir = PATHS.demo_cache / "trials" / folder

        # Row 1: GT photo
        ax_gt = fig.add_subplot(gs[0, c_idx])
        ax_gt.imshow(_load_rgb(t_dir / "gt.webp"))
        ax_gt.set_title(f"{cname}", fontsize=12.2, fontweight="bold", color=PAL["navy"], pad=6)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])
        for sp in ax_gt.spines.values():
            sp.set_edgecolor(PAL["navy"])
            sp.set_linewidth(1.6)
        ax_gt.text(
            0.03,
            0.04,
            f"Test #{trial['test_idx']}",
            transform=ax_gt.transAxes,
            fontsize=8.2,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc=PAL["navy"], ec="none", alpha=0.85),
        )

        # Row 2: Topomap + small posterior ERP inset strip
        ax_eeg = fig.add_subplot(gs[1, c_idx])
        ax_eeg.set_facecolor("white")
        # Outer card border
        ax_eeg.set_xticks([])
        ax_eeg.set_yticks([])
        for sp in ax_eeg.spines.values():
            sp.set_edgecolor(PAL["indigo"])
            sp.set_linewidth(1.5)

        topo_sub = ax_eeg.inset_axes([0.16, 0.27, 0.68, 0.56])
        _draw_topomap(topo_sub, topos[trial["local_idx"]], info, vmax=vmax, outline_color=PAL["navy"])
        ax_eeg.text(
            0.50,
            0.91,
            f"170 ms Scalp  |  SNR = {trial['snr_splithalf']:.2f}",
            transform=ax_eeg.transAxes,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=PAL["indigo"],
        )

        erp_sub = ax_eeg.inset_axes([0.08, 0.11, 0.84, 0.16])
        erp_trace = erps[trial["local_idx"]]
        erp_sub.plot(times_ms, erp_trace, color=PAL["indigo"], lw=1.25)
        erp_sub.axvline(170, color=PAL["red"], ls="--", lw=0.9)
        erp_sub.axhline(0, color=PAL["border"], lw=0.6)
        erp_sub.set_xlim(-100, 600)
        erp_sub.set_xticks([0, 170, 400])
        erp_sub.set_xticklabels(["0", "170", "400 ms"], fontsize=6.8, color=PAL["slate"])
        erp_sub.tick_params(axis="x", pad=1, length=2)
        erp_sub.set_yticks([])
        for sp_name in ("top", "right", "left"):
            erp_sub.spines[sp_name].set_visible(False)
        erp_sub.spines["bottom"].set_color(PAL["border"])

        # Row 3: Reconstructed Image
        ax_rec = fig.add_subplot(gs[2, c_idx])
        ax_rec.imshow(_load_rgb(t_dir / "dual_t0.85.webp"))
        ax_rec.set_xticks([])
        ax_rec.set_yticks([])
        for sp in ax_rec.spines.values():
            sp.set_edgecolor(PAL["teal"])
            sp.set_linewidth(2.0)
        ax_rec.set_xlabel(
            f"ViT-L/14 cos = {trial['vitl14_cos']:.3f}   |   $U_{{img}}$ = {trial['u_img']:.3f}",
            fontsize=8.8,
            fontweight="bold",
            color=PAL["teal"],
            labelpad=5,
        )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_slide02_problem_framing(out_path: Path) -> None:
    """Render Top: fMRI vs EEG Physics + Bottom: Real EEG vs Shuffled/Noise Hallucination Trap."""
    _setup_mpl()
    demo_index = json.loads((PATHS.demo_cache / "demo_index.json").read_text(encoding="utf-8"))
    trials = {t["folder"]: t for t in demo_index["trials"]}
    ch_names = json.loads((PATHS.processed / "sub-08" / "ch_names.json").read_text(encoding="utf-8"))
    post_idx = [ch_names.index(c) for c in ("O1", "Oz", "O2", "PO7", "PO8")]

    val_eeg = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
    post_erp = np.asarray(val_eeg[:400], dtype=np.float32).mean(axis=(0, 1))[post_idx].mean(axis=0)
    times_ms = np.arange(200) * 5.0 - 200.0

    fig = plt.figure(figsize=(13.4, 8.6), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Core Challenge: Scalp EEG Physics & The Generative Hallucination Trap",
        fontsize=15.2,
        fontweight="bold",
        color=PAL["navy"],
        y=0.972,
    )

    outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.95, 1.15], left=0.04, right=0.97, top=0.915, bottom=0.05, hspace=0.24
    )

    # TOP HALF: fMRI vs EEG Physics
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.16)

    # Top-Left: fMRI
    ax_fmri = fig.add_subplot(top_gs[0])
    t_sec = np.linspace(0, 14, 300)
    # Canonical double-gamma style hemodynamic response proxy for illustration
    hrf = ((t_sec / 4.8) ** 4.0) * np.exp(-(t_sec - 4.8) / 1.1)
    hrf = hrf / np.max(hrf)
    ax_fmri.plot(t_sec, hrf, color=PAL["indigo"], lw=2.3, label="Slow BOLD Hemodynamic Curve (~5 s peak)")
    ax_fmri.fill_between(t_sec, 0, hrf, color=PAL["indigo"], alpha=0.12)
    ax_fmri.axvspan(0, 0.25, color=PAL["amber"], alpha=0.32, label="Visual Object Perception Window (50-250 ms)")
    ax_fmri.set_title("A1. Hospital fMRI (Slow Hemodynamic BOLD Proxy)", fontsize=11.5, fontweight="bold", color=PAL["navy"], pad=8)
    ax_fmri.set_xlabel("Time after image onset (seconds)", fontsize=9.5)
    ax_fmri.set_ylabel("Normalized Response", fontsize=9.5)
    ax_fmri.set_xlim(0, 14)
    ax_fmri.set_ylim(-0.05, 1.18)
    ax_fmri.grid(alpha=0.25, linestyle="--")
    ax_fmri.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="white")
    ax_fmri.text(
        0.52,
        0.48,
        "Hardware: Shielded 3T/7T MRI scanner\nSpatial res: ~1-3 mm voxels (high)\nTemporal lag: TR ~1-2 s, peak ~5 s\nMisses fast 100-200 ms cortical sweep",
        transform=ax_fmri.transAxes,
        fontsize=8.6,
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", fc=PAL["bg_indigo"], ec=PAL["indigo"], lw=1.1),
    )

    # Top-Right: Scalp EEG (Real Sub-08 Grand Average ERP)
    ax_eeg = fig.add_subplot(top_gs[1])
    ax_eeg.plot(times_ms, post_erp, color=PAL["teal"], lw=2.2, label="Real Sub-08 Posterior ERP (O1/Oz/O2/PO7/PO8)")
    ax_eeg.axvspan(50, 250, color=PAL["teal"], alpha=0.12, label="Peak Visual Window [50, 250] ms")
    ax_eeg.axvline(0, color=PAL["slate"], ls=":", lw=1.1)
    ax_eeg.axvline(100, color=PAL["amber"], ls="--", lw=1.2)
    ax_eeg.axvline(170, color=PAL["red"], ls="--", lw=1.2)
    p100_y = float(post_erp[np.argmin(np.abs(times_ms - 100))])
    n170_y = float(post_erp[np.argmin(np.abs(times_ms - 170))])
    ax_eeg.scatter([100, 170], [p100_y, n170_y], color=[PAL["amber"], PAL["red"]], s=44, zorder=5)
    ax_eeg.annotate(
        "P1 (~100 ms)\nLow-level edges",
        xy=(100, p100_y),
        xytext=(-86, 0.23),
        fontsize=8.2,
        fontweight="bold",
        color=PAL["amber"],
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["amber"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["amber"], lw=1.2),
    )
    ax_eeg.annotate(
        "170 ms Visual Peak\nObject recognition",
        xy=(170, n170_y),
        xytext=(240, -0.215),
        fontsize=8.2,
        fontweight="bold",
        color=PAL["red"],
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["red"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.2),
    )
    ax_eeg.set_title("A2. Wearable 63-Ch Scalp EEG (Millisecond Neural Timing)", fontsize=11.5, fontweight="bold", color=PAL["navy"], pad=8)
    ax_eeg.set_xlabel("Time after stimulus onset (ms)", fontsize=9.5)
    ax_eeg.set_ylabel("Standardized Amplitude (z)", fontsize=9.5)
    ax_eeg.set_xlim(-100, 600)
    ax_eeg.set_ylim(-0.245, 0.345)
    ax_eeg.grid(alpha=0.25, linestyle="--")
    ax_eeg.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # BOTTOM HALF: Real vs Shuffled vs Noise Hallucination Trap
    bot_gs = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=outer[1], width_ratios=[1.1, 1.0, 1.0, 1.0, 1.0], wspace=0.12, hspace=0.22)
    ex_folders = ["trial_001_00002_antelope", "trial_090_00091_hamburger"]
    col_specs = [
        ("Seen Photo (GT)", "gt.webp", PAL["navy"]),
        ("Real EEG (NeuroAlign)", "dual_t0.85.webp", PAL["teal"]),
        ("Shuffled EEG Control", "shuffled.webp", PAL["red"]),
        ("Gaussian Noise Control", "noise.webp", PAL["amber"]),
    ]

    for r_i, folder in enumerate(ex_folders):
        tr = trials[folder]
        t_dir = PATHS.demo_cache / "trials" / folder
        ax_info = fig.add_subplot(bot_gs[r_i, 0])
        ax_info.axis("off")
        box_col = PAL["bg_navy"] if r_i == 0 else PAL["bg_teal"]
        ax_info.add_patch(
            mpatches.FancyBboxPatch(
                (0.02, 0.06), 0.94, 0.88, boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=box_col, edgecolor=PAL["navy"], lw=1.4
            )
        )
        cname = _nice_concept_name(tr["concept"])
        ax_info.text(0.5, 0.68, f"B{r_i+1}. Unseen Test:\n{cname}", ha="center", va="center", fontsize=10.8, fontweight="bold", color=PAL["navy"])
        ax_info.text(0.5, 0.28, f"Real ViT-L/14 = {tr['vitl14_cos']:.3f}\nShuffled/Noise look sharp\nbut FAIL concept alignment!", ha="center", va="center", fontsize=8.4, color=PAL["slate"])

        for c_i, (col_title, fname, col_hex) in enumerate(col_specs, start=1):
            ax_im = fig.add_subplot(bot_gs[r_i, c_i])
            ax_im.imshow(_load_rgb(t_dir / fname))
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            if r_i == 0:
                ax_im.set_title(col_title, fontsize=10.2, fontweight="bold", color=col_hex, pad=5)
            is_trap = fname in ("shuffled.webp", "noise.webp")
            for sp in ax_im.spines.values():
                sp.set_edgecolor(col_hex)
                sp.set_linewidth(2.0 if not is_trap else 1.8)
                sp.set_linestyle("--" if is_trap else "-")
            if is_trap and r_i == 1:
                ax_im.set_xlabel("Hallucinated texture!", fontsize=8.2, fontweight="bold", color=col_hex, labelpad=4)

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_slide03_game_preview(out_path: Path) -> None:
    """Render dark-slate interactive RSVP panelist game preview card matching rsvp_panel_game.html."""
    _setup_mpl()
    ch_names = json.loads((PATHS.processed / "sub-08" / "ch_names.json").read_text(encoding="utf-8"))
    fp_idx = [ch_names.index("Fp1"), ch_names.index("Fp2")]
    pre_ica = np.load(PATHS.processed / "sub-08" / "pre_ica_sample.npy", mmap_mode="r")
    fp_pre = np.asarray(pre_ica[:, fp_idx, :161], dtype=np.float32).mean(axis=1)
    blink_ep = int(np.argmax(np.max(fp_pre[:, 75:125], axis=1)))
    clean_ep = int(np.argmin(np.max(np.abs(fp_pre), axis=1)))
    times_pre = np.arange(161) * 5.0 - 200.0

    demo_index = json.loads((PATHS.demo_cache / "demo_index.json").read_text(encoding="utf-8"))
    ant_trial = demo_index["trials"][0]
    meta = np.load(PATHS.demo_cache / "demo_metadata.npz", allow_pickle=True)
    erp_ant = meta["erp_post5_32"][0, :161]
    topo_ant = meta["topo_170ms_32"][0]
    info = _make_mne_info([str(c) for c in meta["ch_names"]])

    rsvp_paths = [
        ("Airplane", PATHS.imgs / "training_images/00010_airplane/airplane_01b.jpg"),
        ("TARGET: Dog (#13/20)", PATHS.imgs / "training_images/00432_dog/dog_01b.jpg"),
        ("Coffee", PATHS.imgs / "training_images/00331_coffee/coffee_01b.jpg"),
    ]

    fig = plt.figure(figsize=(13.6, 6.2), dpi=300)
    dark_bg = "#0F172A"
    card_bg = "#1E293B"
    fig.patch.set_facecolor(dark_bg)

    fig.text(
        0.025,
        0.925,
        "INTERACTIVE PANELIST CHALLENGE  |  rsvp_panel_game.html (60-Second Live Experience)",
        fontsize=13.5,
        fontweight="bold",
        color="#38BDF8",
    )
    fig.text(
        0.025,
        0.870,
        "Gifford et al. (2022) Exact 5 Hz THINGS-EEG2 Protocol  •  Zero GPU  •  Zero Server  •  Runs in Adjacent Browser Tab",
        fontsize=9.6,
        color="#CBD5E1",
    )

    gs = gridspec.GridSpec(
        1, 4, figure=fig, width_ratios=[0.78, 1.25, 1.05, 1.25], left=0.025, right=0.975, top=0.80, bottom=0.08, wspace=0.14
    )

    # Stage 1: Fixation
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(card_bg)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for sp in ax1.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.5)
    ax1.text(0.5, 0.90, "1. FIXATION", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#38BDF8")
    ax1.text(0.5, 0.80, "750 ms gray screen", ha="center", va="center", fontsize=8.8, color="#94A3B8")
    gray_box = mpatches.FancyBboxPatch((0.18, 0.24), 0.64, 0.44, boxstyle="round,pad=0.02,rounding_size=0.04", facecolor="#64748B", edgecolor="#94A3B8", lw=1.2)
    ax1.add_patch(gray_box)
    ax1.text(0.5, 0.46, "+", ha="center", va="center", fontsize=28, fontweight="bold", color="#DC2626")
    ax1.text(0.5, 0.11, "Hold gaze & do NOT\nblink during stream", ha="center", va="center", fontsize=8.5, color="#E2E8F0")

    # Stage 2: 5 Hz RSVP Stream
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(card_bg)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for sp in ax2.spines.values():
        sp.set_edgecolor("#14B8A6")
        sp.set_linewidth(1.8)
    ax2.text(0.5, 0.90, "2. 5 Hz RSVP STREAM", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#2DD4BF")
    ax2.text(0.5, 0.80, "20 images x (100 ms ON / 100 ms OFF)", ha="center", va="center", fontsize=8.6, color="#CBD5E1")

    strip_coords = [(0.05, 0.28, 0.27, 0.40), (0.35, 0.25, 0.30, 0.46), (0.68, 0.28, 0.27, 0.40)]
    for i, ((lbl, pth), rect) in enumerate(zip(rsvp_paths, strip_coords)):
        ins = ax2.inset_axes(rect)
        ins.imshow(_load_rgb(pth))
        ins.plot([128], [128], marker="+", markersize=9, color="#DC2626", mew=2.0)
        ins.set_xlim(0, 256)
        ins.set_ylim(256, 0)
        ins.set_xticks([])
        ins.set_yticks([])
        is_tgt = i == 1
        for sp in ins.spines.values():
            sp.set_edgecolor("#F59E0B" if is_tgt else "#475569")
            sp.set_linewidth(2.5 if is_tgt else 1.1)
        ins.set_xlabel(lbl, fontsize=7.6 if is_tgt else 7.4, fontweight="bold" if is_tgt else "normal",
                       color="#FBBF24" if is_tgt else "#94A3B8", labelpad=3)
    ax2.text(0.5, 0.08, "Can you catch the Dog in 100 ms?\n4.0 s total stream across 2 rounds", ha="center", va="center", fontsize=8.4, color="#E2E8F0")

    # Stage 3: Response & Blink (Real pre_ica_sample Fp1/Fp2)
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor(card_bg)
    ax3.set_xticks([])
    ax3.set_yticks([])
    for sp in ax3.spines.values():
        sp.set_edgecolor("#F59E0B")
        sp.set_linewidth(1.6)
    ax3.text(0.5, 0.90, "3. BLINK & YES / NO", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#FBBF24", transform=ax3.transAxes)
    ax3.text(0.5, 0.80, "2,000 ms break + toggle real blink", ha="center", va="center", fontsize=8.5, color="#CBD5E1", transform=ax3.transAxes)

    ins_blink = ax3.inset_axes([0.14, 0.28, 0.78, 0.42])
    ins_blink.set_facecolor("#0F172A")
    ins_blink.plot(times_pre, fp_pre[blink_ep], color="#F87171", lw=1.4, label=f"Blink #{blink_ep}")
    ins_blink.plot(times_pre, fp_pre[clean_ep], color="#2DD4BF", lw=1.1, label="Clean")
    ins_blink.set_xlim(-100, 600)
    ins_blink.tick_params(colors="#94A3B8", labelsize=7.0)
    for sp_n in ("top", "right"):
        ins_blink.spines[sp_n].set_visible(False)
    for sp_n in ("bottom", "left"):
        ins_blink.spines[sp_n].set_color("#475569")
    ins_blink.legend(loc="upper right", fontsize=7.0, facecolor="#1E293B", edgecolor="#475569", labelcolor="#E2E8F0")
    ax3.text(0.5, 0.11, "Frontal blink surge vs\n[Y] YES  /  [N] NO response", ha="center", va="center", fontsize=8.4, color="#E2E8F0", transform=ax3.transAxes)

    # Stage 4: 20x Slow-Motion Subject 08 Replay
    ax4 = fig.add_subplot(gs[3])
    ax4.set_facecolor(card_bg)
    ax4.set_xticks([])
    ax4.set_yticks([])
    for sp in ax4.spines.values():
        sp.set_edgecolor("#818CF8")
        sp.set_linewidth(1.8)
    ax4.text(0.5, 0.90, "4. 20x SLOW-MO REPLAY", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#A5B4FC", transform=ax4.transAxes)
    ax4.text(0.5, 0.80, "Real Sub-08 ERP + Unseen Decode", ha="center", va="center", fontsize=8.5, color="#CBD5E1", transform=ax4.transAxes)

    ins_erp4 = ax4.inset_axes([0.10, 0.50, 0.82, 0.23])
    ins_erp4.set_facecolor("#0F172A")
    ins_erp4.plot(times_pre, erp_ant, color="#38BDF8", lw=1.3)
    ins_erp4.axvline(170, color="#F43F5E", ls="--", lw=1.0)
    ins_erp4.set_xlim(-100, 600)
    ins_erp4.set_xticks([0, 170, 500])
    ins_erp4.set_xticklabels(["0", "170", "500ms"], fontsize=6.8, color="#94A3B8")
    ins_erp4.tick_params(axis="x", pad=2)
    ins_erp4.set_yticks([])
    for sp_n in ("top", "right", "left"):
        ins_erp4.spines[sp_n].set_visible(False)

    ins_topo4 = ax4.inset_axes([0.06, 0.04, 0.40, 0.31])
    _draw_topomap(ins_topo4, topo_ant, info, outline_color="#E2E8F0")
    ins_topo4.set_title("170 ms Scalp", fontsize=7.6, color="#CBD5E1", pad=3)

    ins_rec4 = ax4.inset_axes([0.52, 0.04, 0.40, 0.31])
    ins_rec4.imshow(_load_rgb(PATHS.demo_cache / "trials" / ant_trial["folder"] / "dual_t0.85.webp"))
    ins_rec4.set_xticks([])
    ins_rec4.set_yticks([])
    for sp in ins_rec4.spines.values():
        sp.set_edgecolor("#2DD4BF")
        sp.set_linewidth(1.4)
    ins_rec4.set_title("Antelope (k=80)", fontsize=7.6, color="#2DD4BF", pad=3)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=dark_bg)
    plt.close(fig)


def render_slide05_raw_eda(out_path: Path) -> None:
    """Render 3-panel Phase 2/3 EDA: Pre-ICA Blink vs Posterior ERP, PSD + Passband, Concept Split."""
    _setup_mpl()
    sub_dir = PATHS.processed / "sub-08"
    ch_names = json.loads((sub_dir / "ch_names.json").read_text(encoding="utf-8"))
    fp1, fp2 = ch_names.index("Fp1"), ch_names.index("Fp2")
    post_idx = [ch_names.index(c) for c in ("O1", "Oz", "O2", "PO7", "PO8")]

    pre_ica = np.load(sub_dir / "pre_ica_sample.npy", mmap_mode="r")
    val_eeg = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    splits = json.loads(PATHS.splits.read_text(encoding="utf-8"))

    fp_pre = np.asarray(pre_ica[:, [fp1, fp2], :], dtype=np.float32).mean(axis=1)
    blink_ep = int(np.argmax(np.max(fp_pre[:, 75:125], axis=1)))
    clean_val_post = np.asarray(val_eeg[:400], dtype=np.float32).mean(axis=(0, 1))[post_idx].mean(axis=0)
    clean_val_fp = np.asarray(val_eeg[:400], dtype=np.float32).mean(axis=(0, 1))[[fp1, fp2]].mean(axis=0)
    times_ms = np.arange(200) * 5.0 - 200.0

    # Real Welch PSDs computed directly from pre_ica (Fp1) & val_eeg (Oz)
    f_hz, p_pre_fp = welch(np.asarray(pre_ica[:, fp1, :], dtype=np.float32), fs=200.0, nperseg=200)
    _, p_pre_oz = welch(np.asarray(pre_ica[:, ch_names.index("Oz"), :], dtype=np.float32), fs=200.0, nperseg=200)
    val_oz = np.asarray(val_eeg[:300, :, ch_names.index("Oz"), :], dtype=np.float32).reshape(-1, 200)
    _, p_val_oz = welch(val_oz, fs=200.0, nperseg=200)

    p_pre_fp_db = 10.0 * np.log10(np.maximum(p_pre_fp.mean(axis=0), 1e-15))
    p_pre_oz_db = 10.0 * np.log10(np.maximum(p_pre_oz.mean(axis=0), 1e-15))
    p_val_oz_db = 10.0 * np.log10(np.maximum(p_val_oz.mean(axis=0), 1e-15))

    fig = plt.figure(figsize=(14.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Raw & Cached Subject-08 Signal Diagnostics & Zero-Shot Split Design",
        fontsize=14.2,
        fontweight="bold",
        color=PAL["navy"],
        y=0.975,
    )

    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.05, 0.95], left=0.055, right=0.975, top=0.84, bottom=0.14, wspace=0.28)

    # Panel A: Pre-ICA Frontal Blink vs Post-ICA Posterior ERP
    ax_a = fig.add_subplot(gs[0])
    ax_a.plot(times_ms, fp_pre[blink_ep], color=PAL["red"], lw=1.7, label=f"Pre-ICA Blink Fp1/Fp2 (#{blink_ep})")
    ax_a.plot(times_ms, clean_val_post, color=PAL["teal"], lw=1.8, label="Post-ICA Visual ERP (O1/Oz/O2/PO7/PO8)")
    ax_a.plot(times_ms, clean_val_fp, color=PAL["slate"], lw=1.1, ls="--", label="Post-ICA Clean Fp1/Fp2")
    peak_x = float(times_ms[np.argmax(np.abs(fp_pre[blink_ep]))])
    peak_y = float(fp_pre[blink_ep][np.argmax(np.abs(fp_pre[blink_ep]))])
    ax_a.annotate(
        f"Blink surge ({peak_y:+.0f} z-MVNN)\n>10x cortical signal!",
        xy=(peak_x, peak_y),
        xytext=(-175, 196),
        fontsize=8.0,
        fontweight="bold",
        color=PAL["red"],
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["red"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.1),
    )
    ax_a.set_title("A. Pre-ICA Blink vs. Clean Visual ERP", fontsize=10.8, fontweight="bold", pad=8)
    ax_a.set_xlabel("Time (ms)", fontsize=9.5)
    ax_a.set_ylabel("MVNN-Normalized Amplitude (z)", fontsize=9.2)
    ax_a.set_xlim(-200, 750)
    ax_a.set_ylim(-68, 228)
    ax_a.grid(alpha=0.25, ls="--")
    ax_a.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white")

    # Panel B: Welch Spectral Profile + 0.1-40 Hz Passband & 50 Hz Notch
    ax_b = fig.add_subplot(gs[1])
    ax_b.axvspan(0.1, 40.0, color=PAL["bg_teal"], alpha=0.85, label="0.1-40 Hz Visual Passband")
    ax_b.axvline(40.0, color=PAL["teal"], ls="--", lw=1.2)
    ax_b.axvline(50.0, color=PAL["red"], ls=":", lw=1.6, label="50 Hz Mains Notch (applied prior)")
    ax_b.plot(f_hz, p_pre_fp_db, color=PAL["red"], lw=1.8, label="Pre-ICA Frontal Fp1 (1-5 Hz excess)")
    ax_b.plot(f_hz, p_pre_oz_db, color=PAL["indigo"], lw=1.4, label="Pre-ICA Occipital Oz")
    ax_b.plot(f_hz, p_val_oz_db, color=PAL["teal"], lw=1.7, label="Clean Val Oz (after ICA)")
    ax_b.set_title("B. Welch PSD: Passband & Blink Energy", fontsize=10.8, fontweight="bold", pad=8)
    ax_b.set_xlabel("Frequency (Hz, 200 Hz fs / 100 Hz Nyquist)", fontsize=9.3)
    ax_b.set_ylabel("Power Spectral Density (dB / Hz)", fontsize=9.2)
    ax_b.set_xlim(0, 100)
    ax_b.grid(alpha=0.25, ls="--")
    ax_b.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white")

    # Panel C: 1,454 / 200 / 200 Zero-Shot Concept Split
    ax_c = fig.add_subplot(gs[2])
    n_tr = len(splits["train_concepts"]) if "train_concepts" in splits else 1454
    n_va = len(splits["val_concepts"]) if "val_concepts" in splits else 200
    n_te = len(splits["test_concepts"]) if "test_concepts" in splits else 200
    labels = ["Locked Test\n(Zero Overlap)", "Validation\n(Model Selection)", "Train\n(Disjoint Pool)"]
    counts = [n_te, n_va, n_tr]
    colors = [PAL["red"], PAL["amber"], PAL["teal"]]
    notes = [
        f"{n_te} concepts | 200 imgs\n80 EEG reps/img\nOne-shot locked eval",
        f"{n_va} concepts | 2,000 imgs\n4 EEG reps/img\nSweep + calibration",
        f"{n_tr} concepts | 14,540 imgs\n4 EEG reps/img\nEncoder & prior fit",
    ]
    y_pos = np.arange(len(labels))
    bars = ax_c.barh(y_pos, counts, color=colors, height=0.56, edgecolor=PAL["navy"], linewidth=1.1)
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax_c.set_xlabel("Unique THINGS Object Concepts (Total = 1,854)", fontsize=9.2)
    ax_c.set_title("C. Zero-Shot Disjoint Concept Split", fontsize=10.8, fontweight="bold", pad=8)
    ax_c.set_xlim(0, max(counts) * 1.62)
    ax_c.grid(axis="x", alpha=0.25, ls="--")
    for bar, note in zip(bars, notes):
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2.0
        ax_c.text(w + 25, y, note, va="center", ha="left", fontsize=7.8, color=PAL["navy"], fontweight="bold")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_slide11_hygiene_checkg(out_path: Path) -> None:
    """Render Phase 4A Hygiene (0.9908 ROC-AUC, +3.01 dB SNR) vs Check G (10.83% -> 2.13% crash)."""
    _setup_mpl()
    hygiene = json.loads((PATHS.metrics / "sub-08_phase4a_hygiene.json").read_text(encoding="utf-8"))
    pilot = json.loads((PATHS.outputs / "pilot_bundle_sub08_phase1_to_4" / "pilot_audit_full.json").read_text(encoding="utf-8"))

    n2n = hygiene["noise2noise_dae"]
    ae = hygiene["artifact_anomaly_ae"]
    cg = pilot["checks"]["check_g"]

    val_scores = np.asarray(ae["val_rep0_scores"], dtype=np.float32)
    thresh = float(ae["threshold_train_q99"])
    auc = float(ae["roc_auc_clean_val_vs_pre_ica"])
    snr_noisy = float(n2n["val_noisy_snr_db"])
    snr_pca = float(n2n["val_pca32_snr_db"])
    snr_dae = float(n2n["val_n2n_dae_snr_db"])
    snr_gain = float(n2n["snr_gain_over_noisy_db"])

    fig = plt.figure(figsize=(13.6, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Phase 4A EEG Hygiene Autoencoders & Check G Downstream Semantic Gate (Subject 08 Val)",
        fontsize=14.0,
        fontweight="bold",
        color=PAL["navy"],
        y=0.975,
    )

    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.08], left=0.055, right=0.975, top=0.84, bottom=0.13, wspace=0.22)
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.15, 0.90], hspace=0.46)

    # Top-Left: Anomaly AE distribution
    ax_l = fig.add_subplot(left_gs[0])
    counts_h, _, _ = ax_l.hist(
        val_scores,
        bins=30,
        color=PAL["teal"],
        alpha=0.82,
        edgecolor="white",
        label=f"Clean Val rep0 (mean={ae['clean_val_rep0_mean_mse']:.3f})",
    )
    ax_l.axvline(thresh, color=PAL["red"], ls="--", lw=1.8, label=f"q99 Threshold = {thresh:.3f}")
    pre_mean = float(ae["pre_ica_blink_mean_mse"])
    ax_l.axvline(pre_mean, color=PAL["amber"], ls="-.", lw=1.8, label=f"Pre-ICA Blink Mean = {pre_mean:.3f}")
    ax_l.set_title("A1. Artifact Anomaly AE (Clean vs. Blinks)", fontsize=10.5, fontweight="bold", pad=6)
    ax_l.set_xlabel("Reconstruction MSE", fontsize=8.8)
    ax_l.set_ylabel("Trials (N = 2,000)", fontsize=8.8)
    ax_l.set_ylim(0, max(counts_h) * 1.42)
    ax_l.tick_params(labelsize=8.2)
    ax_l.grid(alpha=0.22, ls="--")
    ax_l.legend(loc="upper left", fontsize=7.3, frameon=True, facecolor="white")
    ax_l.text(
        0.98,
        0.92,
        f"ROC-AUC = {auc:.4f}\nClean Flag = {ae['clean_val_rep0_flag_rate']*100:.2f}%\nBlink Flag = {ae['pre_ica_blink_flag_rate']*100:.2f}%",
        transform=ax_l.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc=PAL["bg_teal"], ec=PAL["teal"], lw=1.1),
    )

    # Bottom-Left: N2N DAE SNR Improvement
    ax_snr = fig.add_subplot(left_gs[1])
    snr_lbls = ["Raw Noisy\nVal EEG", "PCA-32\nBaseline", "Noise2Noise\nDAE"]
    snr_vals = [snr_noisy, snr_pca, snr_dae]
    snr_cols = [PAL["slate"], PAL["indigo"], PAL["teal"]]
    x_s = np.arange(len(snr_lbls))
    bars_s = ax_snr.bar(x_s, snr_vals, color=snr_cols, width=0.50, edgecolor=PAL["navy"], lw=1.0)
    ax_snr.axhline(0, color=PAL["navy"], lw=0.9)
    ax_snr.set_xticks(x_s)
    ax_snr.set_xticklabels(snr_lbls, fontsize=8.5, fontweight="bold")
    ax_snr.set_ylabel("Waveform SNR (dB)", fontsize=8.8)
    ax_snr.set_title(f"A2. Noise2Noise DAE Denoising Gain (+{snr_gain:.2f} dB over Raw)", fontsize=10.5, fontweight="bold", pad=6)
    ax_snr.set_ylim(min(snr_vals) - 0.85, max(snr_vals) + 1.05)
    ax_snr.tick_params(axis="y", labelsize=8.2)
    ax_snr.grid(axis="y", alpha=0.22, ls="--")
    for b, v in zip(bars_s, snr_vals):
        va = "bottom" if v >= 0 else "top"
        y_txt = v + 0.12 if v >= 0 else v - 0.14
        ax_snr.text(b.get_x() + b.get_width() / 2.0, y_txt, f"{v:+.2f} dB", ha="center", va=va, fontsize=8.2, fontweight="bold")

    # Right Panel: Check G Downstream k=1 200-way retrieval crash
    ax_r = fig.add_subplot(gs[1])
    cats = [
        "Raw MVNN\nEEG (All)",
        "Anomaly AE\nClean (n=1,987)",
        "Anomaly AE\nFlagged (n=13)",
        "N2N DAE\nFiltered (All)",
    ]
    top1 = [
        float(cg["raw_k1_200way"]["top1"]),
        float(cg["anomaly_clean_vs_flagged_k1"]["clean"]["top1_200way"]),
        float(cg["anomaly_clean_vs_flagged_k1"]["flagged"]["top1_200way"]),
        float(cg["n2n_dae_k1_200way"]["top1"]),
    ]
    top5 = [
        float(cg["raw_k1_200way"]["top5"]),
        float(cg["anomaly_clean_vs_flagged_k1"]["clean"]["top5_200way"]),
        float(cg["anomaly_clean_vs_flagged_k1"]["flagged"]["top5_200way"]),
        float(cg["n2n_dae_k1_200way"]["top5"]),
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_r.bar(x - w / 2, top1, width=w, color=PAL["teal"], edgecolor=PAL["navy"], lw=1.0, label="200-Way Top-1 (%)")
    b5 = ax_r.bar(x + w / 2, top5, width=w, color=PAL["indigo"], edgecolor=PAL["navy"], lw=1.0, alpha=0.86, label="200-Way Top-5 (%)")
    ax_r.axhline(0.5, color=PAL["muted"], ls=":", lw=1.2, label="Random Chance (0.50% Top-1)")

    for bar in list(b1) + list(b5):
        h = bar.get_height()
        ax_r.text(bar.get_x() + bar.get_width() / 2.0, h + 0.6, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Highlight crash arrow
    ax_r.annotate(
        f"Semantic Crash!\n{top1[0]:.2f}% -> {top1[3]:.2f}% Top-1\n(N2N DAE excluded!)",
        xy=(x[3] - w / 2, top1[3] + 2.0),
        xytext=(x[2] - 0.15, 22.0),
        fontsize=8.6,
        fontweight="bold",
        color=PAL["red"],
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", fc=PAL["bg_red"], ec=PAL["red"], lw=1.4),
        arrowprops=dict(arrowstyle="->", color=PAL["red"], lw=1.6),
    )

    ax_r.set_xticks(x)
    ax_r.set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    ax_r.set_ylabel("Single-Trial (k = 1) 200-Way Retrieval Accuracy (%)", fontsize=9.5)
    ax_r.set_title("B. Check G Ablation: Waveform Denoising vs. Semantic Decoding", fontsize=11.0, fontweight="bold", pad=8)
    ax_r.set_ylim(0, 38.0)
    ax_r.grid(axis="y", alpha=0.25, ls="--")
    ax_r.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


SERVE_PY_TEMPLATE = '''"""Zero-dependency Wi-Fi presenter & multi-screen sync server for NeuroAlign-LDM."""

from __future__ import annotations

import argparse
from functools import partial
import http.server
import json
from pathlib import Path
import socket
import threading
import webbrowser


SCRIPT_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()
PRESENTATION_STATE = {"idx": 0, "subMode": 0, "ts": 0}


def detect_lan_ip() -> str:
    """Return local Wi-Fi IPv4 address for phone/tablet remote sync, or 127.0.0.1."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        return ip or "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


class DefenseHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler + thread-safe GET/POST /api/state live presenter sync."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep console readable during presentation Q&A
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/state":
            with STATE_LOCK:
                snap = dict(PRESENTATION_STATE)
            self._send_json(snap, status=200)
            return
        if clean_path == "/":
            self.path = "/index.html"
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path != "/api/state":
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            with STATE_LOCK:
                if "idx" in data and isinstance(data["idx"], int):
                    PRESENTATION_STATE["idx"] = max(0, int(data["idx"]))
                if "subMode" in data and isinstance(data["subMode"], int):
                    PRESENTATION_STATE["subMode"] = int(data["subMode"])
                if "ts" in data:
                    PRESENTATION_STATE["ts"] = int(data["ts"])
                snap = dict(PRESENTATION_STATE)
            self._send_json({"ok": True, "state": snap}, status=200)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve NeuroAlign-LDM standalone defense deck.")
    parser.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--no-open", action="store_true", help="Do not launch browser automatically")
    args = parser.parse_args()

    lan_ip = detect_lan_ip()
    handler = partial(DefenseHTTPHandler, directory=str(SCRIPT_DIR))
    server = ReusableThreadingHTTPServer((args.host, args.port), handler)

    local_url = f"http://localhost:{args.port}/"
    proj_url = f"http://localhost:{args.port}/?mode=audience"
    remote_url = f"http://{lan_ip}:{args.port}/?mode=remote"
    game_url = f"http://localhost:{args.port}/rsvp_panel_game.html"

    print("=" * 72)
    print("  NeuroAlign-LDM Standalone Academic Defense Server (Zero-GPU)")
    print("=" * 72)
    print(f"  Serving folder         : {SCRIPT_DIR}")
    print(f"  Laptop Presenter View  : {local_url}")
    print(f"  External Projector     : {proj_url}")
    print(f"  Phone / Tablet Remote  : {remote_url}")
    print(f"  Interactive RSVP Game  : {game_url}")
    print("-" * 72)
    print("  Shortcuts inside Deck  : ArrowLeft/Right, Space, G (Grid), R (Game)")
    print("  Press Ctrl+C in this window to stop the server.")
    print("=" * 72, flush=True)

    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\\nServer stopped cleanly.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
'''


START_BAT_TEMPLATE = """@echo off
title NeuroAlign-LDM Presentation Server
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 serve_presentation.py
) else (
  python serve_presentation.py
)
pause
"""


README_TEMPLATE = """# NeuroAlign-LDM — Standalone Presentation Deck

This folder is **100% self-contained** (`index.html`, `rsvp_panel_game.html`, `assets/`, and `serve_presentation.py`).
You can copy JUST this `standalone_defense_deck/` folder to any USB drive or presentation laptop and run the complete 27-slide academic defense + live panelist game with **zero GPU, zero internet access, and zero third-party Python packages**.

## Quick Launch (Windows / Mac / Linux)

- **Windows Double-Click:** Double-click `START_PRESENTATION.bat`.
- **Any OS Terminal:**
  ```bash
  python serve_presentation.py
  ```
  (Use `--port 8090` if port `8080` is occupied, or `--no-open` if launching headless.)

## Three-Screen Live Sync Architecture (Same Wi-Fi)

When `serve_presentation.py` starts, it prints your exact URLs using your machine's local LAN IP:

1. **Laptop Presenter View (with speaker notes & glossary):**
   `http://localhost:8080/`
2. **External Monitor / Projector (clean audience view):**
   `http://localhost:8080/?mode=audience`
3. **Phone / Tablet Wi-Fi Remote (pocket clicker + condensed notes):**
   `http://<YOUR_LAN_IP>:8080/?mode=remote`
4. **Live Panelist RSVP Experience (adjacent browser tab):**
   `http://localhost:8080/rsvp_panel_game.html`

> **How multi-device sync works:** The deck syncs slide index (`idx`) and mode (`subMode`) across browser tabs on one machine via `BroadcastChannel` + `localStorage`, and across devices on Wi-Fi via `GET / POST /api/state` built into `serve_presentation.py`.

## Keyboard Shortcuts Inside the Deck

- `ArrowRight` / `Space` / `PageDown`: Next slide
- `ArrowLeft` / `PageUp`: Previous slide
- `Home` / `End`: Jump to Slide 1 / Slide 27
- `G`: Toggle 27-slide thumbnail navigator
- `P` / `A` / `M`: Switch Presenter / Audience / Phone Remote view
- `R` (or Slide 3 button): Launch `rsvp_panel_game.html` in an adjacent tab

## Folder Contents

- `index.html`: 27-slide offline academic defense presentation deck
- `rsvp_panel_game.html`: Self-contained 60-second Gifford et al. (2022) THINGS-EEG2 RSVP challenge
- `assets/`: All 42 verified 300-DPI paper diagrams, phase experimental plots, and diagnostic visuals
- `serve_presentation.py`: Zero-dependency Python 3 standard-library HTTP + `/api/state` sync server
- `START_PRESENTATION.bat`: One-click Windows launcher
"""


def _copy_existing_assets(assets_dir: Path) -> List[str]:
    copied: List[str] = []
    for fname in EXISTING_FIGURES:
        found: Path | None = None
        for d in ASSET_SEARCH_DIRS:
            cand = d / fname
            if cand.is_file():
                found = cand
                break
        if found is None:
            raise FileNotFoundError(f"Missing required existing figure across search dirs: {fname}")
        shutil.copy2(found, assets_dir / fname)
        copied.append(fname)
    return copied


def _ensure_index_and_game(deck_dir: Path) -> None:
    index_dst = deck_dir / "index.html"
    if not index_dst.is_file():
        candidates = (
            PATHS.root / "neuroalign_ldm_defense_deck.html",
            PATHS.outputs / "presentation" / "neuroalign_ldm_defense_deck.html",
        )
        src = next((c for c in candidates if c.is_file()), None)
        if src is None:
            raise FileNotFoundError("Neither outputs/standalone_defense_deck/index.html nor neuroalign_ldm_defense_deck.html exists.")
        shutil.copy2(src, index_dst)
        print(f"Copied fallback index.html from {src}")
    else:
        print(f"Preserved existing {index_dst} (no overwrite).")

    game_src = PATHS.outputs / "final_bundle_phase8_test" / "rsvp_panel_game.html"
    if not game_src.is_file():
        raise FileNotFoundError(f"Missing RSVP game HTML: {game_src}")
    shutil.copy2(game_src, deck_dir / "rsvp_panel_game.html")


def verify_deck_and_server(deck_dir: Path, test_port: int = 18089) -> Dict[str, object]:
    """Verify every assets/* reference exists (>0 bytes) and test serve_presentation.py live HTTP sync."""
    html_text = (deck_dir / "index.html").read_text(encoding="utf-8")
    game_text = (deck_dir / "rsvp_panel_game.html").read_text(encoding="utf-8")

    asset_refs = sorted(set(re.findall(r"assets/[A-Za-z0-9_.\-]+", html_text)))
    game_refs = sorted(set(re.findall(r"assets/[A-Za-z0-9_.\-]+", game_text)))
    all_refs = sorted(set(asset_refs + game_refs))

    missing: List[str] = []
    empty: List[str] = []
    for rel in all_refs:
        fpath = deck_dir / rel
        if not fpath.is_file():
            missing.append(rel)
        elif fpath.stat().st_size == 0:
            empty.append(rel)

    if missing or empty:
        raise RuntimeError(f"Asset verification failed! missing={missing}, empty={empty}")

    # Test serve_presentation.py in a CPU subprocess
    proc = subprocess.Popen(
        [sys.executable, str(deck_dir / "serve_presentation.py"), "--port", str(test_port), "--no-open"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{test_port}"
        deadline = time.time() + 10.0
        ready = False
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{base}/api/state", timeout=1.0) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.15)
        if not ready:
            raise RuntimeError("serve_presentation.py failed to start HTTP server in 10s.")

        with urllib.request.urlopen(f"{base}/index.html", timeout=3.0) as r:
            assert r.status == 200 and len(r.read()) > 10000
        with urllib.request.urlopen(f"{base}/rsvp_panel_game.html", timeout=3.0) as r:
            assert r.status == 200 and len(r.read()) > 10000
        with urllib.request.urlopen(f"{base}/assets/fig01_neuro_visual_cascade.png", timeout=3.0) as r:
            assert r.status == 200 and len(r.read()) > 10000

        req = urllib.request.Request(
            f"{base}/api/state",
            data=json.dumps({"idx": 5, "subMode": 1, "ts": 123456}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as r:
            assert r.status == 200
        with urllib.request.urlopen(f"{base}/api/state", timeout=3.0) as r:
            state_back = json.loads(r.read().decode("utf-8"))
        assert state_back["idx"] == 5 and state_back["subMode"] == 1, f"Unexpected state: {state_back}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    total_bytes = sum(p.stat().st_size for p in deck_dir.rglob("*") if p.is_file())
    asset_files = sorted(p.name for p in (deck_dir / "assets").iterdir() if p.is_file())
    test_sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert test_sha == EXPECTED_TEST_EEG_SHA256, f"test_eeg.npy SHA-256 mismatch: {test_sha}"

    return {
        "n_referenced_assets": len(all_refs),
        "n_asset_files": len(asset_files),
        "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "test_eeg_sha256": test_sha,
        "server_roundtrip_state": state_back,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone NeuroAlign-LDM academic defense deck.")
    parser.add_argument("--verify-only", action="store_true", help="Only run verification checks without regenerating PNGs.")
    args = parser.parse_args()

    deck_dir = PATHS.outputs / "standalone_defense_deck"
    assets_dir = deck_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    if not args.verify_only:
        _ensure_index_and_game(deck_dir)
        copied = _copy_existing_assets(assets_dir)
        print(f"Copied {len(copied)} existing figures into {assets_dir}")

        print("Generating 5 custom 300-DPI presentation PNGs on CPU...")
        render_slide01_welcome_triptych(assets_dir / "slide01_welcome_triptych.png")
        render_slide02_problem_framing(assets_dir / "slide02_problem_framing.png")
        render_slide03_game_preview(assets_dir / "slide03_game_preview.png")
        render_slide05_raw_eda(assets_dir / "slide05_raw_eda.png")
        render_slide11_hygiene_checkg(assets_dir / "slide11_hygiene_checkg.png")

        (deck_dir / "serve_presentation.py").write_text(SERVE_PY_TEMPLATE, encoding="utf-8")
        (deck_dir / "START_PRESENTATION.bat").write_text(START_BAT_TEMPLATE, encoding="utf-8")
        (deck_dir / "README_HOW_TO_PRESENT.md").write_text(README_TEMPLATE, encoding="utf-8")
        print("Wrote serve_presentation.py, START_PRESENTATION.bat, and README_HOW_TO_PRESENT.md.")

    summary = verify_deck_and_server(deck_dir)
    print("\nVERIFICATION PASSED:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
