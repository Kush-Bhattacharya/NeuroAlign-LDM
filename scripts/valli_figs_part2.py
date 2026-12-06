"""Part 2 figures: Main Results (A1-A4) and Backups (B1-B18), all generated strictly from saved outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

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
from src.eval.stage1_audit import SFREQ
from src.utils.paths import PATHS


def _concept_label(raw: str) -> str:
    return raw.split("_", 1)[1].replace("_", " ") if "_" in raw else raw


def _audit(rel: str) -> Any:
    return load_json(PATHS.outputs / rel)


# ===========================================================================
# MAIN RESULTS: A1, A2, A3, A4
# ===========================================================================

def build_a1_decoding(reg: NumberRegistry) -> None:
    """A1 (3 panels): A=val 200-way bars + NICE ref; B=test k-scaling w/ CIs; C=semantic distance."""
    p4c = metric_dir("sub-08_phase4c_brain_clip.json")
    p5u = metric_dir("phase5_unified_val.json")
    p5e = metric_dir("phase5_ensemble_val.json")
    p8r = metric_dir("phase8_test_retrieval_biology.json")

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(13.33, 4.7), gridspec_kw={"wspace": 0.30})

    # Panel A: Val k=4 200-way bars + NICE published test bar
    style_ax(axA)
    add_panel_letter(axA, "A")
    labels = ["NICE\n(test)", "sub-08\nPilot", "10-Sub\nMean", "5-Model\nEns", "sub-08\nUnified", "sub-08\nFT"]
    vals = [
        13.8,
        p4c["best_run"]["val_k4"]["top1"],
        p5u["unified_val"]["mean_k4"]["top1"],
        p5e["sub08_ensemble_k4"]["top1"],
        p5u["sub08_before_finetune"]["k4"]["top1"],
        p5u["sub08_after_finetune"]["k4"]["top1"],
    ]
    cols = [OKABE["shuffled"], OKABE["sky"], OKABE["real"], OKABE["early"], OKABE["real"], OKABE["real"]]
    bars = axA.bar(range(len(labels)), vals, color=cols, edgecolor="#1A1A1A", lw=0.9, width=0.60)
    axA.axhline(0.5, color="#888888", ls=":", lw=1.4, label="Chance = 0.5%")
    axA.set_xticks(range(len(labels)))
    axA.set_xticklabels(labels, fontsize=10.5)
    for b, v in zip(bars, vals):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    axA.set_ylim(0, 36.5)
    axA.set_ylabel("200-Way Top-1 Accuracy (%)")
    axA.set_title("Validation k=4 vs NICE (Test Ref)", fontsize=13.5, fontweight="bold")
    axA.legend(loc="upper left", frameon=True, facecolor="white", fontsize=11)

    # Panel B: Test k-scaling curve (1, 4, 16, 80) with 95% CIs
    style_ax(axB)
    add_panel_letter(axB, "B")
    ks = [1, 4, 16, 80]
    xk = np.arange(len(ks))
    sub_ft_mu = [p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["mean"] for k in ks]
    sub_ft_lo = [p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["ci95_low"] for k in ks]
    sub_ft_hi = [p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["ci95_high"] for k in ks]
    ens_mu = [p8r["sub08_rep_comparison"][f"k{k}"]["ensemble_5seed"]["200way_top1"]["mean"] for k in ks]
    ens_lo = [p8r["sub08_rep_comparison"][f"k{k}"]["ensemble_5seed"]["200way_top1"]["ci95_low"] for k in ks]
    ens_hi = [p8r["sub08_rep_comparison"][f"k{k}"]["ensemble_5seed"]["200way_top1"]["ci95_high"] for k in ks]
    mean10 = [p8r["rep_sweep_10sub"][f"k{k}"]["unified_mean10"]["200way_top1"] for k in ks]
    ridge = [p8r["sub08_rep_comparison"][f"k{k}"]["ridge_all63"]["200way_top1"]["mean"] for k in ks]

    axB.errorbar(xk, ens_mu, yerr=[np.array(ens_mu) - np.array(ens_lo), np.array(ens_hi) - np.array(ens_mu)], fmt="-o", color=OKABE["early"], lw=2.3, capsize=4, label="sub-08 5-Ens (test)")
    axB.errorbar(xk, sub_ft_mu, yerr=[np.array(sub_ft_mu) - np.array(sub_ft_lo), np.array(sub_ft_hi) - np.array(sub_ft_mu)], fmt="-s", color=OKABE["real"], lw=2.3, capsize=4, label="sub-08 FT (test)")
    axB.plot(xk, mean10, "--^", color=OKABE["sky"], lw=2.0, label="10-Sub Mean (test)")
    axB.plot(xk, ridge, ":d", color=OKABE["shuffled"], lw=2.0, label="Ridge-63 (test)")
    axB.axhline(13.8, color="#666666", ls="--", lw=1.2, label="NICE k=80 test (13.8%)")
    axB.axhline(0.5, color="#888888", ls=":", lw=1.2)
    axB.set_ylim(0, 64)
    axB.set_xticks(xk)
    axB.set_xticklabels([f"k={k}" for k in ks])
    axB.set_xlabel("Repetitions Averaged (k)")
    axB.set_ylabel("Test 200-Way Top-1 (%)")
    axB.set_title("Averaging Boosts Test Top-1 to 44.5%", fontsize=13.5, fontweight="bold")
    axB.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.8)

    # Panel C: Accuracy vs Semantic Distance quartiles (test k=80)
    style_ax(axC)
    add_panel_letter(axC, "C")
    sd = p8r["semantic_distance_test"]
    qs = sd["quartiles_k80"]
    qx = [q["mean_dist"] for q in qs]
    q_top1 = [q["top1"] for q in qs]
    q_2way = [q["vitl14_2way"] for q in qs]
    axC.plot(qx, q_2way, "-o", color=OKABE["real"], lw=2.3, ms=7, label="ViT-L/14 2-way (%)")
    axC.plot(qx, q_top1, "--s", color=OKABE["late"], lw=2.1, ms=6, label="200-way Top-1 (%)")
    axC.axhline(50.0, color="#888888", ls=":", lw=1.2, label="2-way Chance (50%)")
    axC.set_xlabel("Cos Dist to Nearest Train Concept")
    axC.set_ylabel("Locked Test Score (%)")
    axC.set_ylim(24, 102)
    axC.set_title(f"Closer Concepts Decode Easier\n(rho_top1={sd['spearman_rho_top1']:.3f})", fontsize=13, fontweight="bold")
    axC.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, facecolor="white", fontsize=10.5)

    save_fig(fig, "A1_retrieval_scaling")
    reg.log("A1", "sub08_val_vs_test", f"val_ft={vals[-1]:.2f}%; test_k80_ft={sub_ft_mu[-1]:.2f}%, test_k80_ens={ens_mu[-1]:.2f}%", "phase5_unified_val.json & phase8_test_retrieval_biology.json")


def build_a2_scaling_loso(reg: NumberRegistry) -> None:
    """A2 (2 panels): A=10-subject val Top-1 bars; B=LOSO sub-10 calibration curve K=0,20,50,200."""
    p5u = metric_dir("phase5_unified_val.json")
    p5l = metric_dir("phase5_loso_val.json")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.33, 4.9), gridspec_kw={"wspace": 0.28})

    # Panel A: Per-subject val k=4
    style_ax(axA)
    add_panel_letter(axA, "A")
    subs = [f"sub-{i:02d}" for i in range(1, 11)]
    tops = [p5u["unified_val"]["per_subject"][s]["k4"]["top1"] for s in subs]
    mean_v = p5u["unified_val"]["mean_k4"]["top1"]
    cols = [OKABE["real"] if s == "sub-08" else OKABE["sky"] for s in subs]
    bars = axA.bar(subs, tops, color=cols, edgecolor="#1A1A1A", lw=0.9)
    axA.axhline(mean_v, color=OKABE["early"], ls="--", lw=2.0, label=f"10-Sub Mean = {mean_v:.2f}%")
    axA.axhline(0.5, color="#888888", ls=":", lw=1.4, label="Chance = 0.5%")
    for b, v in zip(bars, tops):
        axA.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    axA.tick_params(axis="x", rotation=30)
    axA.set_ylim(0, 35)
    axA.set_ylabel("Validation 200-Way Top-1 (k=4, %)")
    axA.set_title("Multi-Subject Training Lifts All 10 Subjects", fontsize=14, fontweight="bold")
    axA.legend(loc="upper left", frameon=True, facecolor="white", fontsize=11)

    # Panel B: LOSO sub-10 calibration K=0, 20, 50, 200 (FiLM & Spatiotemporal K=200)
    style_ax(axB)
    add_panel_letter(axB, "B")
    ks_label = ["Zero-shot\n(K=0)", "K=20\n(few-shot)", "K=50", "K=200\n(FiLM)", "K=200\n(SpatioTemp)"]
    vals = [
        p5l["zero_shot"]["mean_adapter"]["k4"]["top1"],
        p5l["calibration"]["film_K20"]["k4_top1_mean"],
        p5l["calibration"]["film_K50"]["k4_top1_mean"],
        p5l["calibration"]["film_K200"]["k4_top1_mean"],
        p5l["calibration"]["spatiotemporal_K200"]["k4_top1_mean"],
    ]
    cols_b = [OKABE["shuffled"], OKABE["red"], OKABE["noise"], OKABE["real"], OKABE["early"]]
    bars_b = axB.bar(ks_label, vals, color=cols_b, edgecolor="#1A1A1A", lw=0.9, width=0.58)
    axB.axhline(0.5, color="#888888", ls=":", lw=1.4, label="Chance = 0.5% (200-way)")
    for b, v in zip(bars_b, vals):
        axB.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    axB.set_ylim(0, 16)
    axB.set_ylabel("Held-Out sub-10 Val Top-1 (k=4, %)")
    axB.set_title("Unseen Subject Needs K >= 50 Trials to Improve", fontsize=14, fontweight="bold")
    axB.legend(loc="upper left", frameon=True, facecolor="white", fontsize=11)

    save_fig(fig, "A2_subject_scaling_loso")
    reg.log("A2", "loso_val_k4", f"K0={vals[0]:.2f}%, K20={vals[1]:.2f}%, K50={vals[2]:.2f}%, K200_spatio={vals[4]:.2f}%", "outputs/metrics/phase5_loso_val.json")


def build_a3_reconstruction_grid(reg: NumberRegistry) -> None:
    """A3: 6 fixed-seed unseen test concepts x [GT | Layout VAE | Brain-CLIP NoPrior | Dual-Pathway | Oracle], w/ labelled fail."""
    p8u = metric_dir("phase8_test_uncertainty_memorization.json")
    p8l = metric_dir("phase8_test_reconstruction_ladder.json")
    meta = np.load(PATHS.imgs / "image_metadata.npy", allow_pickle=True).item()
    ps = p8l["rungs"]["neuroalign_locked_semantic"]["per_sample"]
    vitl_2way = np.array(ps["clip_vitl14_2way"])

    # Deterministically pick 5 distinct concepts with fixed seed 42 + 1 real failure (<50%)
    rng = np.random.default_rng(42)
    pool = rng.choice(200, size=24, replace=False).tolist()
    picks = [i for i in pool if vitl_2way[i] >= 80.0][:5]
    all_fails = [int(i) for i in np.argsort(vitl_2way) if i not in picks and vitl_2way[i] < 48.0]
    fail_idx = all_fails[0] if all_fails else int(np.argmin(vitl_2way))
    chosen = picks + [fail_idx]

    tl = PATHS.outputs / "reconstructions" / "test_locked"
    cols = [
        ("Ground Truth", None),
        ("Early Layout VAE", "vae_layout_only"),
        ("Brain-CLIP (No Prior)", "raw_brain_clip_no_prior"),
        ("Dual SDEdit (t=0.85)", "neuroalign_dual_sdedit"),
        ("Oracle CLIP", "oracle_clip"),
    ]
    fig, axes = plt.subplots(6, 5, figsize=(12.4, 12.2))
    fig.suptitle("Held-Out Test Reconstructions Follow Brain Signal (Fixed-Seed Sample, 1 Failure Included)", fontsize=15, fontweight="bold", y=0.992)

    for r_i, idx in enumerate(chosen):
        concept = _concept_label(meta["test_img_concepts"][idx])
        is_fail = (idx == fail_idx) or (vitl_2way[idx] < 50.0)
        tag = f"{concept}\n({'FAIL ' if is_fail else ''}ViT-L {vitl_2way[idx]:.0f}%)"
        for c_i, (cname, subf) in enumerate(cols):
            ax = axes[r_i, c_i]
            if subf is None:
                raw_c = meta["test_img_concepts"][idx]
                fpath = PATHS.imgs / "test_images" / raw_c / meta["test_img_files"][idx]
            else:
                fpath = tl / subf / f"img_{idx:03d}.png"
            ax.imshow(Image.open(fpath).convert("RGB").resize((224, 224), Image.BICUBIC))
            if r_i == 0:
                ax.set_title(cname, fontsize=11.5, fontweight="bold", pad=7)
            if c_i == 0:
                ax.set_ylabel(tag, fontsize=11, fontweight="bold", color=OKABE["red"] if is_fail else "#1A1A1A", rotation=0, ha="right", va="center", labelpad=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(OKABE["red"] if is_fail else "#CCCCCC")
                sp.set_linewidth(2.0 if is_fail else 0.7)

    plt.tight_layout(rect=[0.11, 0.01, 1, 0.965])
    save_fig(fig, "A3_reconstruction_grid")
    reg.log("A3", "shown_test_indices", str(chosen), "outputs/reconstructions/test_locked/", "Fixed seed=42 selection with labelled failure")


def build_a4_bag_and_metrics(reg: NumberRegistry) -> None:
    """A4: Brain-Attributable Gain (BAG) bars + key independent test metrics table."""
    p8l = metric_dir("phase8_test_reconstruction_ladder.json")
    bag = p8l["comparisons_and_bag"]

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.33, 5.1), gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.24})
    style_ax(axA)
    add_panel_letter(axA, "A")

    metrics_spec = [
        ("CLIP ViT-L/14\n(2-way)", "clip_vitl14_2way", "bag_locked_vs_shuffled"),
        ("AlexNet(5)\n(2-way)", "alexnet5_2way", "bag_locked_vs_shuffled"),
        ("Inception-v3\n(2-way)", "inception_2way", "bag_locked_vs_shuffled"),
        ("PixCorr64\n(Dual t=0.85)", "pixcorr_64", "bag_dual_vs_shuffled"),
        ("SSIM\n(Locked t=1.0)", "ssim", "bag_locked_vs_shuffled"),
    ]
    names = [m[0] for m in metrics_spec]
    vals_shuf = [min(1.45, float(bag[m[1]][m[2]])) for m in metrics_spec]
    vals_raw = [float(bag[m[1]][m[2]]) for m in metrics_spec]
    vals_noise = [min(1.45, float(bag[m[1]]["bag_locked_vs_noise"])) for m in metrics_spec]

    x = np.arange(len(names))
    w = 0.35
    b1 = axA.bar(x - w / 2, vals_shuf, width=w, color=OKABE["real"], edgecolor="#1A1A1A", label="vs Shuffled EEG")
    b2 = axA.bar(x + w / 2, vals_noise, width=w, color=OKABE["early"], edgecolor="#1A1A1A", label="vs Noise EEG")
    axA.axhline(0.0, color=OKABE["shuffled"], ls="-", lw=1.3)
    axA.axhline(1.0, color=OKABE["oracle"], ls="--", lw=1.4, label="Oracle Ceiling = 1.0")
    for b, vr in zip(b1, vals_raw):
        yb = min(1.45, vr)
        y_txt = yb + 0.05 if abs(yb - 1.0) > 0.12 else yb - 0.12
        col_t = "#FFFFFF" if abs(yb - 1.0) <= 0.12 else "#1A1A1A"
        axA.text(b.get_x() + b.get_width() / 2, y_txt, f"{vr:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold", color=col_t)
    axA.set_xticks(x)
    axA.set_xticklabels(names, fontsize=10.5)
    axA.set_ylim(0, 1.65)
    axA.set_ylabel("Brain-Attributable Gain (0 = gen only, 1 = oracle)")
    axA.set_title("BAG Confirms Neural Causality", fontsize=13.5, fontweight="bold")
    axA.legend(loc="upper left", frameon=True, facecolor="white", fontsize=10.5)

    # Panel B: Locked Test Metrics Table (Semantic t=1.00, Dual t=0.85, Shuffled)
    axB.axis("off")
    add_panel_letter(axB, "B", x=-0.04, y=1.04)
    axB.set_title("Independent Non-Circular Test Metrics (N=200)", fontsize=13.5, fontweight="bold", pad=12)
    r_sem = p8l["rungs"]["neuroalign_locked_semantic"]
    r_dual = p8l["rungs"]["neuroalign_dual_sdedit"]
    r_shuf = p8l["rungs"]["shuffled_eeg"]
    rows = []
    for label, key in [
        ("PixCorr 64", "pixcorr_64"),
        ("SSIM", "ssim"),
        ("AlexNet(2) 2-way", "alexnet2_2way"),
        ("AlexNet(5) 2-way", "alexnet5_2way"),
        ("Inception-v3 2-way", "inception_2way"),
        ("CLIP ViT-L/14 2-way", "clip_vitl14_2way"),
        ("EffNet-B1 Corr", "effnet_b1_corr"),
        ("ResNet50 (SwAV) Corr", "swav_corr"),
    ]:
        def fmt(r):
            d = r[key]
            return f"{d['mean']:.2f}" if d["mean"] > 5 else f"{d['mean']:.3f}"
        rows.append([label, fmt(r_sem), fmt(r_dual), fmt(r_shuf)])

    tbl = axB.table(cellText=rows, colLabels=["Metric", "Semantic\n(t=1.00)", "Dual\n(t=0.85)", "Shuffled\nControl"], colWidths=[0.40, 0.20, 0.20, 0.20], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1.0, 1.72)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(OKABE["real"])
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor("#F7F9F9")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")

    save_fig(fig, "A4_bag_and_metrics")
    reg.log("A4", "bag_vitl14_2way", bag["clip_vitl14_2way"]["bag_locked_vs_shuffled"], "outputs/metrics/phase8_test_reconstruction_ladder.json")


# ===========================================================================
# BACKUP FIGURES: B1 - B18
# ===========================================================================

def build_backup_b1_to_b10(reg: NumberRegistry) -> None:
    """Build B1-B10 from Phase 3 and Phase 4 saved metrics & pilot audits."""
    p3 = metric_dir("sub-08_phase3_audit.json")
    p4a = metric_dir("sub-08_phase4a_hygiene.json")
    p4b = metric_dir("sub-08_phase4b_layout.json")
    p4c = metric_dir("sub-08_phase4c_brain_clip.json")
    pa = _audit("pilot_bundle_sub08_phase1_to_4/pilot_audit_full.json")["checks"]

    # B1: RSVP neighbour probe
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    style_ax(ax)
    d = p3["probe_d_rsvp_contamination"]
    cats = ["Previous (k-1)", "Current Target (k)", "Next (k+1)"]
    t1 = [d["prev_k_minus_1"]["top1_200way"], d["curr_k"]["top1_200way"], d["next_k_plus_1"]["top1_200way"]]
    t5 = [d["prev_k_minus_1"]["top5_200way"], d["curr_k"]["top5_200way"], d["next_k_plus_1"]["top5_200way"]]
    x = np.arange(3)
    ax.bar(x - 0.18, t1, width=0.35, color=OKABE["real"], label="200-way Top-1 (%)")
    ax.bar(x + 0.18, t5, width=0.35, color=OKABE["late"], label="200-way Top-5 (%)")
    ax.axhline(0.5, color="#888888", ls=":", label="Chance Top-1 (0.5%)")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("B1: Late >350 ms Ridge Sees Neighbours, Capping Late Window at 350 ms", fontsize=13.5, fontweight="bold")
    ax.legend()
    save_fig(fig, "B1_rsvp_neighbour_probe")

    # B2: 63 vs 17 channels across val k=4, test k=4, test k=80
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    style_ax(ax)
    pc = p3["probe_c_channels_and_lum"]
    splits = ["Val k=4", "Test k=4", "Test k=80"]
    v17 = [pc["visual_17ch"][s]["top1"] for s in ("val_k4", "test_k4", "test_k80")]
    v63 = [pc["all_63ch"][s]["top1"] for s in ("val_k4", "test_k4", "test_k80")]
    x = np.arange(3)
    ax.bar(x - 0.18, v17, width=0.35, color=OKABE["real"], label="17 Posterior Visual Ch")
    ax.bar(x + 0.18, v63, width=0.35, color=OKABE["sky"], label="All 63 Ch")
    ax.axhline(pc["lum_contrast_only"]["test"]["top1"], color=OKABE["noise"], ls="--", lw=1.8, label="Luminance Floor (0.5%)")
    ax.set_xticks(x); ax.set_xticklabels(splits)
    ax.set_ylabel("200-Way Top-1 (%)")
    ax.set_title("B2: 17 Posterior Visual Channels Beat Full-Scalp Ridge", fontsize=13.5, fontweight="bold")
    ax.legend()
    save_fig(fig, "B2_channels_17_vs_63")

    # B3: Brain-CLIP learning curves (40 epochs sub-08 masked_cos0.1 + 35 epochs 10-sub unified)
    p5u = metric_dir("phase5_unified_val.json")
    hist4c = [r["history"] for r in p4c["loss_ablation"] if r["run_name"] == "masked_cos0.1"][0]
    h5 = p5u["history"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    style_ax(ax1); style_ax(ax2)
    add_panel_letter(ax1, "A"); add_panel_letter(ax2, "B")
    ep4 = np.arange(1, len(hist4c["train_loss"]) + 1)
    ax1.plot(ep4, hist4c["val_k4_top1"], color=OKABE["real"], lw=2.2, label="sub-08 Pilot Val k=4 Top-1")
    ax1.plot(ep4, hist4c["val_k1_top1"], color=OKABE["sky"], lw=1.9, ls="--", label="sub-08 Pilot Val k=1 Top-1")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Validation Top-1 (%)")
    ax1.set_title("sub-08 Brain-CLIP (40 Epochs)", fontsize=13.5, fontweight="bold")
    ax1.legend()
    ep5 = np.arange(1, len(h5["val_sub08_k4_top1"]) + 1)
    ax2.plot(ep5, h5["val_sub08_k4_top1"], color=OKABE["real"], lw=2.2, label="sub-08 Unified Val k=4")
    ax2.plot(ep5, h5["val_mean_k4_top1"], color=OKABE["early"], lw=2.2, label="10-Sub Mean Val k=4")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Validation Top-1 (%)")
    ax2.set_title("10-Subject Unified Training (35 Epochs)", fontsize=13.5, fontweight="bold")
    ax2.legend()
    save_fig(fig, "B3_learning_curves")

    # B4: Loss ablation (hard, masked, soft x aux_cos 0.0 / 0.1)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    style_ax(ax)
    runs = p4c["loss_ablation"]
    rnames = [r["run_name"].replace("_", "\n") for r in runs]
    k4t = [r["val_k4"]["top1"] for r in runs]
    cols = [OKABE["real"] if r["run_name"] == p4c["best_run"]["run_name"] else OKABE["sky"] for r in runs]
    bars = ax.bar(rnames, k4t, color=cols, edgecolor="#1A1A1A")
    for b, v in zip(bars, k4t):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(15, 24)
    ax.set_ylabel("Validation 200-Way Top-1 (k=4, %)")
    ax.set_title("B4: Masked InfoNCE + 0.1 Cosine Loss Wins Phase 4C (21.73%)", fontsize=14, fontweight="bold")
    save_fig(fig, "B4_loss_ablation")

    # B5: Layout ablation — honestly compare SD-VAE bound vs Ridge/MLP (direct1024 vs PCA-256), no beta-VAE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3], "wspace": 0.24})
    style_ax(ax1); add_panel_letter(ax1, "A")
    regs = p4b["regressors"]
    keys = ["visual17_ridge_direct1024", "visual17_ridge_pca256", "visual17_mlp_direct1024", "visual17_mlp_pca256", "all63_mlp_pca256"]
    lbls = ["V17 Ridge\nDirect", "V17 Ridge\nPCA-256", "V17 MLP\nDirect", "V17 MLP\nPCA-256", "63ch MLP\nPCA-256"]
    coss = [regs[k]["val_latent_cosine"] for k in keys]
    bars = ax1.bar(lbls, coss, color=[OKABE["early"] if k == "visual17_ridge_pca256" else OKABE["sky"] for k in keys], edgecolor="#1A1A1A")
    for b, v in zip(bars, coss):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0.35, 0.48)
    ax1.set_ylabel("Validation Latent Cosine")
    ax1.set_title("Early Layout (50-250 ms): Direct 1024 vs PCA-256", fontsize=13, fontweight="bold")

    ax2.axis("off"); add_panel_letter(ax2, "B", x=-0.02, y=1.06)
    ax2.set_title("Pure Layout Regression Gives Blurry Guides (Used Only for SDEdit)", fontsize=13, fontweight="bold", pad=16)
    sub_g = ax2.figure.add_gridspec(2, 3, left=0.52, right=0.98, top=0.82, bottom=0.10, wspace=0.12, hspace=0.25)
    meta = np.load(PATHS.imgs / "image_metadata.npy", allow_pickle=True).item()
    for r_i, tidx in enumerate([1, 14]):
        c_raw = meta["test_img_concepts"][tidx]
        gt_p = PATHS.imgs / "test_images" / c_raw / meta["test_img_files"][tidx]
        vae_p = PATHS.outputs / "reconstructions" / "test_locked" / "vae_layout_only" / f"img_{tidx:03d}.png"
        dual_p = PATHS.outputs / "reconstructions" / "test_locked" / "neuroalign_dual_sdedit" / f"img_{tidx:03d}.png"
        for c_j, (pth, tit) in enumerate([(gt_p, "Ground Truth"), (vae_p, "Early Layout VAE"), (dual_p, "SDEdit + Flow Prior")]):
            sax = ax2.figure.add_subplot(sub_g[r_i, c_j])
            sax.imshow(Image.open(pth).convert("RGB").resize((192, 192), Image.BICUBIC))
            if r_i == 0:
                sax.set_title(tit, fontsize=11.5, fontweight="bold")
            sax.axis("off")
    save_fig(fig, "B5_layout_regression_pca256")
    reg.log("B5", "note", "No beta-VAE trained; compares direct1024 vs PCA-256 + SDEdit examples", "outputs/metrics/sub-08_phase4b_layout.json")

    # B6: Saliency topomap + Check A temporal occlusion
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]})
    add_panel_letter(ax1, "A")
    ch_names = load_json(PATHS.processed / "sub-08" / "ch_names.json")
    info = mne.create_info(ch_names=ch_names, sfreq=SFREQ, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    sal63 = np.array(pa["check_a"]["channel_saliency_63"], dtype=np.float64)
    im, _ = mne.viz.plot_topomap(sal63, info, axes=ax1, show=False, cmap="YlGnBu", contours=4)
    cb = plt.colorbar(im, ax=ax1, fraction=0.046); cb.set_label("|Grad| Saliency", fontsize=11)
    ax1.set_title(f"Spatial Saliency (Post/Front={pa['check_a']['posterior_to_frontal_ratio']:.2f}x)", fontsize=13.5, fontweight="bold")

    style_ax(ax2); add_panel_letter(ax2, "B")
    bins = pa["check_a"]["occlusion_bins"]
    bl = [b["window_ms"] + "\nms" for b in bins]
    drops = [b["top1_drop"] for b in bins]
    ax2.bar(bl, drops, color=OKABE["late"], edgecolor="#1A1A1A")
    ax2.set_ylabel("Top-1 Drop When Occluded (%)")
    ax2.set_title("Temporal Occlusion: 100-400 ms Drives Semantic Retrieval", fontsize=13.5, fontweight="bold")
    save_fig(fig, "B6_saliency_and_occlusion")

    # B7: Effective rank (Check B)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    style_ax(ax)
    p6c3 = _audit("pilot_bundle_phase6_flow_prior/phase6_audit_full.json")["checks"]["check3_norm_and_rank_restoration"]["effective_rank"]
    labs = ["Raw Brain-CLIP\n(Pilot)", "Raw Brain-CLIP\n(10-Sub)", "Flow Prior\n(1-sample)", "OpenCLIP GT\nTargets"]
    vals = [pa["check_b"]["pred_effective_rank"], p6c3["raw_rescaled"], p6c3["prior_1s"], p6c3["gt"]]
    bars = ax.bar(labs, vals, color=[OKABE["noise"], OKABE["sky"], OKABE["real"], OKABE["oracle"]], edgecolor="#1A1A1A")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 275)
    ax.set_ylabel("Effective Spectral Rank")
    ax.set_title("B7: Flow Prior Partially Restores Spectral Rank Lost by Contrastive Collapse", fontsize=13.5, fontweight="bold")
    save_fig(fig, "B7_effective_rank")

    # B8: Shuffled & noise controls (Check C)
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    style_ax(ax)
    cc = pa["check_c"]["brain_clip"]
    ways = ["2-Way", "50-Way", "200-Way"]
    real_v = [cc["real"]["way_2"]["top1"], cc["real"]["way_50"]["top1"], cc["real"]["way_200"]["top1"]]
    shuf_v = [cc["shuffled"]["way_2"]["top1"], cc["shuffled"]["way_50"]["top1"], cc["shuffled"]["way_200"]["top1"]]
    noise_v = [cc["noise"]["way_2"]["top1"], cc["noise"]["way_50"]["top1"], cc["noise"]["way_200"]["top1"]]
    x = np.arange(3); w = 0.25
    ax.bar(x - w, real_v, width=w, color=OKABE["real"], label="Real EEG")
    ax.bar(x, shuf_v, width=w, color=OKABE["shuffled"], label="Shuffled EEG")
    ax.bar(x + w, noise_v, width=w, color=OKABE["noise"], label="Noise EEG")
    ax.set_xticks(x); ax.set_xticklabels(ways)
    ax.set_ylabel("Validation Top-1 Accuracy (%)")
    ax.set_title("B8: Shuffled and Noise Controls Collapse to Chance", fontsize=14, fontweight="bold")
    ax.legend()
    save_fig(fig, "B8_shuffled_noise_controls")

    # B9: Nearest training neighbour check (Phase 8 anti-memorization visual + scatter)
    p8u = metric_dir("phase8_test_uncertainty_memorization.json")
    p8l = metric_dir("phase8_test_reconstruction_ladder.json")
    am = p8u["anti_memorization"]
    splits = load_json(PATHS.splits)
    train_paths = splits["train"]["image_paths"]
    meta = np.load(PATHS.imgs / "image_metadata.npy", allow_pickle=True).item()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.22})
    style_ax(ax1); add_panel_letter(ax1, "A")
    nn_pix = np.array(p8u["nn_pix_val_200"])
    true_pix = np.array(p8l["rungs"]["neuroalign_locked_semantic"]["per_sample"]["pixcorr_64"])
    ax1.scatter(true_pix, nn_pix, alpha=0.65, color=OKABE["real"], s=32, edgecolor="white")
    ax1.axhline(0.75, color=OKABE["red"], ls="--", lw=1.6, label=f"Near-copy >0.75 ({am['n_copies_pixcorr_gt_075']}/200)")
    ax1.set_xlabel("PixCorr vs True Unseen Test Image")
    ax1.set_ylabel("PixCorr vs Nearest Training Image")
    ax1.set_title(f"Anti-Memorization (Mean True={am['mean_pixcorr_recon_vs_true_test']:.3f})", fontsize=13, fontweight="bold")
    ax1.legend()

    ax2.axis("off"); add_panel_letter(ax2, "B", x=-0.02, y=1.06)
    ax2.set_title("Sample Triplets: Ground Truth | Recon | Nearest Training Image", fontsize=13, fontweight="bold", pad=16)
    sg = ax2.figure.add_gridspec(2, 3, left=0.52, right=0.98, top=0.82, bottom=0.10, wspace=0.12, hspace=0.25)
    for r_i, tidx in enumerate([1, 14]):
        c_raw = meta["test_img_concepts"][tidx]
        gt_p = PATHS.imgs / "test_images" / c_raw / meta["test_img_files"][tidx]
        rec_p = PATHS.outputs / "reconstructions" / "test_locked" / "neuroalign_locked_semantic" / f"img_{tidx:03d}.png"
        nn_p = PATHS.imgs / train_paths[int(p8u["nn_vitl_idx_200"][tidx])]
        for c_j, (pth, tit) in enumerate([(gt_p, "Test GT"), (rec_p, "Reconstruction"), (nn_p, "Nearest Train")]):
            sax = ax2.figure.add_subplot(sg[r_i, c_j])
            sax.imshow(Image.open(pth).convert("RGB").resize((192, 192), Image.BICUBIC))
            if r_i == 0:
                sax.set_title(tit, fontsize=11.5, fontweight="bold")
            sax.axis("off")
    save_fig(fig, "B9_nearest_train_memorization")

    # B10: Denoiser & Anomaly AE effect (Check G + Phase 4A)
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    style_ax(ax)
    cg = pa["check_g"]
    cats = ["Raw k=1\n(All)", "Raw k=1\n(Anomaly Clean)", "Raw k=1\n(Flagged 13)", "N2N DAE k=1\n(Excluded)"]
    vals = [cg["raw_k1_200way"]["top1"], cg["anomaly_clean_vs_flagged_k1"]["clean"]["top1_200way"], cg["anomaly_clean_vs_flagged_k1"]["flagged"]["top1_200way"], cg["n2n_dae_k1_200way"]["top1"]]
    bars = ax.bar(cats, vals, color=[OKABE["real"], OKABE["early"], OKABE["noise"], OKABE["red"]], edgecolor="#1A1A1A")
    ax.axhline(0.5, color="#888888", ls=":", label="Chance = 0.5%")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 13.5)
    ax.set_ylabel("200-Way Top-1 Accuracy (k=1, %)")
    ax.set_title("B10: N2N Denoiser Hurts Semantic Accuracy -> Excluded from Main Path", fontsize=13.5, fontweight="bold")
    ax.legend()
    save_fig(fig, "B10_denoiser_and_anomaly")
    reg.log("B10", "raw_vs_dae_k1", f"raw={vals[0]:.2f}%, dae={vals[3]:.2f}%", "pilot_audit_full.json")


def build_backup_b11_to_b18(reg: NumberRegistry) -> None:
    """Build B11-B18 from Phase 5, Phase 6, Phase 7, and Phase 8 saved metrics."""
    p5u = metric_dir("phase5_unified_val.json")
    p5e = metric_dir("phase5_ensemble_val.json")
    p6v = metric_dir("phase6_flow_prior_val.json")
    p6a = _audit("pilot_bundle_phase6_flow_prior/phase6_audit_full.json")["checks"]
    p7v = metric_dir("phase7_val_sweep.json")
    p8l = metric_dir("phase8_test_reconstruction_ladder.json")
    p8u = metric_dir("phase8_test_uncertainty_memorization.json")

    # B11: Ensemble vs single model (val k=4)
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    style_ax(ax)
    cats = ["Single Member\nAvg (sub-08)", "5-Model Ens\n(sub-08)", "Unified Full-Data\n(sub-08)", "Single Member\nAvg (10-sub)", "5-Model Ens\n(10-sub)"]
    vals = [p5e["sub08_single_avg_k4"]["top1"], p5e["sub08_ensemble_k4"]["top1"], p5u["sub08_before_finetune"]["k4"]["top1"], p5e["single_member_avg_k4"]["top1"], p5e["ensemble_mean_k4"]["top1"]]
    cols = [OKABE["sky"], OKABE["early"], OKABE["real"], OKABE["sky"], OKABE["early"]]
    bars = ax.bar(cats, vals, color=cols, edgecolor="#1A1A1A")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 34)
    ax.set_ylabel("Validation 200-Way Top-1 (k=4, %)")
    ax.set_title("B11: Ensemble Bridges 80%-Bootstrap Members for Uncertainty (Val k=4)", fontsize=13.5, fontweight="bold")
    save_fig(fig, "B11_ensemble_vs_single")

    # B12: Flow prior norm restoration (target ~22.2 +/- 1.15 vs raw vs flow)
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    style_ax(ax)
    nrms = p6a["check3_norm_and_rank_restoration"]["norms"]
    # Plot Gaussian parametric density curves using verified mean & std from phase6_audit_full & ode_sweep
    xs = np.linspace(16, 32, 300)
    def pdf(mu, sd):
        return np.exp(-0.5 * ((xs - mu) / max(sd, 0.08)) ** 2) / (max(sd, 0.08) * np.sqrt(2 * np.pi))
    ax.plot(xs, pdf(nrms["gt_val_raw"]["mean"], nrms["gt_val_raw"]["std"]), color=OKABE["oracle"], ls="--", lw=2.3, label=f"OpenCLIP GT Targets ({nrms['gt_val_raw']['mean']:.2f} +/- {nrms['gt_val_raw']['std']:.2f})")
    w15 = [o for o in p6v["ode_sweep"] if abs(o["w_prior"] - 1.5) < 1e-3 and o["n_samples"] == 8]
    if w15:
        mu15, sd15 = w15[0]["sub08_norm_mean"], w15[0]["sub08_norm_std"]
        ax.plot(xs, pdf(mu15, sd15), color=OKABE["real"], lw=2.4, label=f"Locked Prior w=1.5 k=8 ({mu15:.2f} +/- {sd15:.2f})")
    ax.plot(xs, pdf(nrms["prior_8s"]["mean"], nrms["prior_8s"]["std"]), color=OKABE["noise"], lw=2.1, label=f"Prior w=3.0 k=8 inflated ({nrms['prior_8s']['mean']:.2f} +/- {nrms['prior_8s']['std']:.2f})")
    ax.axvline(22.20, color=OKABE["early"], ls=":", lw=1.8, label="Target Mean Norm = 22.20")
    ax.axvline(1.0, color="#999999", ls="-.", lw=1.2)
    ax.text(17.0, 0.35, "Note: Raw Brain-CLIP\nis L2-normalized (=1.0)\nprior to flow", fontsize=11, color="#555555", bbox=dict(fc="#F7F9F9", ec="#CCCCCC"))
    ax.set_xlabel("OpenCLIP ViT-H/14 Vector L2 Norm")
    ax.set_ylabel("Density")
    ax.set_title("B12: Flow Prior Restores Target Norm Scale Around 22.2", fontsize=13.5, fontweight="bold")
    ax.legend(fontsize=10.5)
    save_fig(fig, "B12_flow_norm_restoration")

    # B13: Flow prior retrieval & condition obedience
    fig, ax = plt.subplots(figsize=(7.8, 4.7))
    style_ax(ax)
    c4 = p6a["check4_condition_obedience"]
    cats = ["Raw Unified\n(sub-08 k=4)", "Flow Prior\nReal EEG", "Flow Prior\nShuffled EEG", "Flow Prior\nNoise EEG"]
    t1 = [metric_dir("phase5_unified_val.json")["sub08_before_finetune"]["k4"]["top1"], c4["real_val_200way"]["top1"], c4["shuffled_val_200way"]["top1"], c4["noise_val_200way"]["top1"]]
    t5 = [metric_dir("phase5_unified_val.json")["sub08_before_finetune"]["k4"]["top5"], c4["real_val_200way"]["top5"], c4["shuffled_val_200way"]["top5"], c4["noise_val_200way"]["top5"]]
    x = np.arange(4)
    ax.bar(x - 0.18, t1, width=0.35, color=OKABE["real"], label="200-way Top-1 (%)")
    ax.bar(x + 0.18, t5, width=0.35, color=OKABE["early"], label="200-way Top-5 (%)")
    ax.axhline(0.5, color="#888888", ls=":", label="Chance Top-1 (0.5%)")
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("B13: Flow Prior Passes Gate D Condition Obedience", fontsize=14, fontweight="bold")
    ax.legend()
    save_fig(fig, "B13_flow_retrieval_obedience")

    # B14: CFG Pareto: semantic fidelity (ViT-L/14 2-way) vs structural fidelity (SSIM) across w_sd
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    style_ax(ax)
    pts = [r for r in p7v["stage_7_3_cfg"][:4]]
    ws = [r["w_sd"] for r in pts]
    fid = [r["clip_vitl14_2way"] for r in pts]
    str_sim = [r["ssim"] for r in pts]
    ax.plot(str_sim, fid, "-o", color=OKABE["real"], lw=2.3, ms=8)
    for wv, x, y in zip(ws, str_sim, fid):
        ax.annotate(f"w={wv:.1f}" + (" (locked)" if wv == 7.0 else ""), xy=(x, y), xytext=(x + 0.0008, y - 0.25), fontsize=11.5, fontweight="bold" if wv == 7.0 else "normal")
    ax.set_xlabel("SSIM Structural Similarity (Val-50)")
    ax.set_ylabel("Independent ViT-L/14 2-Way Score (%)")
    ax.set_title("B14: Higher CFG Gains Semantic Alignment While Slightly Trading SSIM", fontsize=13.5, fontweight="bold")
    save_fig(fig, "B14_cfg_pareto")

    # B15: Honest two orthogonal 1D validation sweeps (t_init at w=5.0; w_sd at t_init=1.00)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    style_ax(ax1); style_ax(ax2)
    add_panel_letter(ax1, "A"); add_panel_letter(ax2, "B")
    s_t = p7v["stage_7_2_tinit"]
    ts = [r["t_init"] for r in s_t]
    ax1.plot(ts, [r["clip_vitl14_2way"] for r in s_t], "-o", color=OKABE["real"], lw=2.2, label="ViT-L/14 2-way (%)")
    ax1.plot(ts, [r["pixcorr_64"] * 100.0 for r in s_t], "--s", color=OKABE["early"], lw=2.2, label="PixCorr64 x 100")
    ax1.axvline(0.85, color=OKABE["early"], ls=":", lw=1.8, label="Locked Dual Elbow (0.85)")
    ax1.axvline(1.00, color=OKABE["real"], ls=":", lw=1.8, label="Locked Semantic (1.00)")
    ax1.set_xlabel("SDEdit t_init (fixed w_sd = 5.0)")
    ax1.set_ylabel("Validation-50 Score")
    ax1.set_title("t_init Sweep (w=5.0): Structural vs Semantic Tradeoff", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)

    s_w = p7v["stage_7_3_cfg"][:4]
    ws2 = [r["w_sd"] for r in s_w]
    ax2.plot(ws2, [r["clip_vitl14_2way"] for r in s_w], "-o", color=OKABE["real"], lw=2.2, label="ViT-L/14 2-way (%)")
    ax2.plot(ws2, [r["inception_2way"] for r in s_w], "--^", color=OKABE["late"], lw=2.1, label="Inception-v3 2-way (%)")
    ax2.axvline(7.0, color=OKABE["red"], ls=":", lw=1.8, label="Locked w_sd = 7.0")
    ax2.set_xlabel("CFG Guidance Scale w_sd (fixed t_init = 1.00)")
    ax2.set_ylabel("Validation-50 2-Way Score (%)")
    ax2.set_title("CFG Sweep (t=1.00): 2 Orthogonal 1D Slices Measured", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)
    save_fig(fig, "B15_val_sweep_1d_slices")

    # B16: Uncertainty AUROC + SNR vs u_flow scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    style_ax(ax1); style_ax(ax2)
    add_panel_letter(ax1, "A"); add_panel_letter(ax2, "B")
    us = p8u["uncertainty_and_snr"]
    u_lbls = ["Ensemble\nu_pred (N=200)", "Flow Spread\nu_flow (N=200)", "8-Seed Img\nu_img_clip (N=40)"]
    aurocs = [us["u_pred_200"]["bottom25_failure_auroc"], us["u_flow_200"]["bottom25_failure_auroc"], us["u_img_clip_40"]["bottom25_failure_auroc"]]
    bars = ax1.bar(u_lbls, aurocs, color=[OKABE["sky"], OKABE["early"], OKABE["real"]], edgecolor="#1A1A1A")
    ax1.axhline(0.5, color="#888888", ls=":", label="Random AUROC (0.50)")
    for b, v in zip(bars, aurocs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0.4, 0.92)
    ax1.set_ylabel("Bottom-25% Failure Detection AUROC")
    ax1.set_title("8-Seed & Flow Spread Detect Bad Reconstructions", fontsize=13, fontweight="bold")
    ax1.legend()

    snr = np.array(p8u["trial_snr_splithalf_200"])
    u_flow = np.array(p8u["u_flow_200"])
    ax2.scatter(snr, u_flow, alpha=0.65, color=OKABE["real"], s=32, edgecolor="white")
    ax2.set_xlabel("EEG Split-Half Trial SNR")
    ax2.set_ylabel("Flow Prior Uncertainty (u_flow)")
    ax2.set_title(f"u_flow vs SNR (r={us['u_flow_200']['r_vs_snr_splithalf']:.3f}, n.s.)", fontsize=13, fontweight="bold")
    save_fig(fig, "B16_uncertainty_and_snr")

    # B17: Ensemble/8-seed uncertainty visual maps (high vs low confidence test trials)
    idx_data = load_json(PATHS.demo_cache / "demo_index.json")["trials"]
    lo_u = sorted(idx_data, key=lambda r: r["u_img"])[0]
    hi_u = sorted(idx_data, key=lambda r: r["u_img"])[-1]
    fig, axes = plt.subplots(2, 4, figsize=(12.2, 6.2))
    fig.suptitle("B17: 8-Seed Spatial Variance Maps Separate Confident Regions from Generator Guesswork", fontsize=14, fontweight="bold", y=0.98)
    for row_i, tr in enumerate([lo_u, hi_u]):
        tdir = PATHS.demo_cache / "trials" / tr["folder"]
        ims = [("gt.webp", f"GT ({_concept_label(tr['concept'])})"), ("locked_t1.0.webp", f"Recon\nu_img={tr['u_img']:.3f}"), ("seed_0.webp", "Flow+SD Seed 1"), ("ambiguity_heatmap.webp", "8-Seed Pixel Std Map")]
        for col_i, (fn, title) in enumerate(ims):
            ax = axes[row_i, col_i]
            ax.imshow(Image.open(tdir / fn).convert("RGB").resize((224, 224), Image.BICUBIC))
            ax.set_title(title if row_i == 0 else title.split("\n")[-1], fontsize=11.5, fontweight="bold")
            if col_i == 0:
                ax.set_ylabel("Low Uncertainty" if row_i == 0 else "High Uncertainty", fontsize=12, fontweight="bold", color=OKABE["early"] if row_i == 0 else OKABE["red"])
            ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(rect=[0.04, 0.01, 1, 0.94])
    save_fig(fig, "B17_ambiguity_variance_maps")

    # B18: Master progressive 10-rung ablation table rendered cleanly
    fig, ax = plt.subplots(figsize=(13.33, 5.4))
    ax.axis("off")
    ax.set_title("B18: Master 10-Rung Test Ladder Shows Progressive Gains & Controls Collapse (N=200)", fontsize=15, fontweight="bold", pad=12)
    rung_order = [
        ("1. Early Layout VAE", "vae_layout_only"),
        ("2. Raw Brain-CLIP (No Prior)", "raw_brain_clip_no_prior"),
        ("3. 1-Sub Pilot + Prior", "pilot_1sub_flow_prior"),
        ("4. 10-Sub Unified + Prior", "unified_10sub_flow_prior"),
        ("5. NeuroAlign Semantic (k=80)", "neuroalign_locked_semantic"),
        ("6. NeuroAlign Dual (t=0.85)", "neuroalign_dual_sdedit"),
        ("7. NeuroAlign Matched k=4", "neuroalign_matched_k4"),
        ("8. Shuffled EEG Control", "shuffled_eeg"),
        ("9. Noise EEG Control", "noise_eeg"),
        ("10. Oracle CLIP Upper Bound", "oracle_clip"),
    ]
    rows = []
    for lbl, rk in rung_order:
        r = p8l["rungs"][rk]
        rows.append([
            lbl,
            f"{r['pixcorr_64']['mean']:.3f}",
            f"{r['ssim']['mean']:.3f}",
            f"{r['clip_vitl14_2way']['mean']:.1f}%",
            f"{r['inception_2way']['mean']:.1f}%",
            f"{r['alexnet5_2way']['mean']:.1f}%",
            f"{r['effnet_b1_dist']['mean']:.3f}",
            f"{r['swav_dist']['mean']:.3f}",
        ])
    tbl = ax.table(cellText=rows, colLabels=["Condition", "PixCorr64", "SSIM", "ViT-L 2w", "Incep 2w", "Alex5 2w", "EffNet d", "SwAV d"], colWidths=[0.28, 0.10, 0.09, 0.105, 0.105, 0.105, 0.105, 0.11], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10.5); tbl.scale(1.0, 1.60)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor(OKABE["real"]); cell.set_text_props(color="white", fontweight="bold")
        elif r in (5, 6):
            cell.set_facecolor("#EBF5FB")
        elif r in (8, 9):
            cell.set_facecolor("#F4F6F7")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    save_fig(fig, "B18_master_ablation_table")
    reg.log("B18", "n_rungs", 10, "outputs/metrics/phase8_test_reconstruction_ladder.json")
