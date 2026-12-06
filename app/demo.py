"""Phase 8 offline presentation interface: Streamlit app (ERP, Top-5, CFG/Rep sliders, Honesty Toggle)."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from PIL import Image

from src.utils.paths import PATHS


def load_demo_bundle(demo_dir: Optional[Path] = None) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Load offline Phase 8 demo index and precomputed ERP/topomap metadata."""
    base = Path(demo_dir) if demo_dir is not None else PATHS.demo_cache
    index_path = base / "demo_index.json"
    meta_path = base / "demo_metadata.npz"
    if not index_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Offline demo cache missing at {base}. Run src.eval.evaluate_test first.")

    with index_path.open("r", encoding="utf-8") as f:
        index_data = json.load(f)
    with np.load(meta_path, allow_pickle=False) as z:
        meta = {k: z[k] for k in z.files}
    return index_data, meta


def load_phase8_metrics(metrics_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load available Phase 8 JSON metric summaries cleanly."""
    mdir = Path(metrics_dir) if metrics_dir is not None else PATHS.metrics
    out: Dict[str, Dict[str, Any]] = {}
    for key, fname in (
        ("retrieval", "phase8_test_retrieval_biology.json"),
        ("ladder", "phase8_test_reconstruction_ladder.json"),
        ("uncertainty", "phase8_test_uncertainty_memorization.json"),
    ):
        fp = mdir / fname
        if fp.is_file():
            with fp.open("r", encoding="utf-8") as f:
                out[key] = json.load(f)
    return out


def filter_trials(trials: List[Dict[str, Any]], category: str) -> List[Dict[str, Any]]:
    """Filter curated trials by showcase category or CFG availability."""
    if category == "All 32":
        return trials
    if category == "CFG Slider (16)":
        return [t for t in trials if t.get("has_cfg_slider", False)]
    filtered = [t for t in trials if category in t.get("tags", [])]
    return filtered if filtered else trials


def resolve_trial_image_path(
    trial_dir: Path,
    honesty_mode: str,
    pathway: str,
    cfg_scale: float,
    has_cfg_slider: bool,
) -> Tuple[Path, str]:
    """Select the exact offline WebP reconstruction path matching UI toggles."""
    if honesty_mode.startswith("Shuffled"):
        return trial_dir / "shuffled.webp", "Shuffled EEG Control (Exact Derangement)"
    if honesty_mode.startswith("Noise"):
        return trial_dir / "noise.webp", "Gaussian Noise EEG Control (Standardized)"
    if honesty_mode.startswith("Oracle"):
        return trial_dir / "oracle.webp", "Oracle OpenAI/CLIP ViT-H/14 Upper Bound"

    if pathway.startswith("Dual-Pathway"):
        return trial_dir / "dual_t0.85.webp", "NeuroAlign Dual-Pathway SDEdit (t_init=0.85, w_sd=7.0)"
    if pathway.startswith("No-Prior"):
        return trial_dir / "no_prior.webp", "Raw Brain-CLIP SD 1.5 (No Flow Prior)"
    if pathway.startswith("Early Layout"):
        return trial_dir / "layout_vae.webp", "Early Layout VAE Pathway Only (50-250 ms)"

    if has_cfg_slider:
        cfg_file = trial_dir / f"cfg_w{cfg_scale:.1f}.webp"
        if cfg_file.is_file():
            return cfg_file, f"NeuroAlign Semantic Prior (t_init=1.00, w_sd={cfg_scale:.1f})"
    return trial_dir / "locked_t1.0.webp", "NeuroAlign Locked Semantic Prior (t_init=1.00, w_sd=7.0)"


def plot_erp_and_topomap(
    erp_post5: np.ndarray,
    topo_170ms: np.ndarray,
    ch_names: List[str],
    times_ms: np.ndarray,
    concept: str,
) -> plt.Figure:
    """Render Posterior-5 ERP waveform (-200..795 ms) and 170 ms MNE scalp topomap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=130, gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax1.axvspan(50, 250, color="#1f77b4", alpha=0.12, label="Early Layout (50-250 ms)")
    ax1.axvspan(150, 350, color="#ff7f0e", alpha=0.12, label="Late Semantic (150-350 ms)")
    ax1.axvline(0.0, color="black", lw=0.8, ls="--")
    ax1.axhline(0.0, color="gray", lw=0.6)
    ax1.plot(times_ms, erp_post5, color="#1f77b4", lw=1.8)
    ax1.set_title(f"Posterior-5 ERP (O1/Oz/O2/PO7/PO8) — {concept}", fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("Time Relative to Stimulus Onset (ms)")
    ax1.set_ylabel("MVNN Whitened Amplitude")
    ax1.legend(fontsize=7.5, loc="upper right")
    ax1.grid(alpha=0.25)

    info = mne.create_info(ch_names=list(ch_names), sfreq=200.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    mne.viz.plot_topomap(topo_170ms, info, axes=ax2, show=False, cmap="RdBu_r", contours=5)
    ax2.set_title("170 ms Scalp Topomap (N1/P1 Window)", fontsize=9.5, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_top5_retrieval(top5_rows: List[Dict[str, Any]], gt_concept: str, k_reps: int) -> plt.Figure:
    """Plot horizontal bar chart of Top-5 zero-shot 200-way retrieval candidates."""
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=130)
    concepts = [r["concept"] for r in top5_rows]
    scores = [float(r["score"]) for r in top5_rows]
    colors = ["#2ca02c" if c == gt_concept else "#4c78a8" for c in concepts]
    y = np.arange(len(concepts))
    ax.barh(y, scores, color=colors, height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels([f"#{i + 1} {c}" for i, c in enumerate(concepts)], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Cosine Similarity (Brain-CLIP vs. 200 Test Concepts)")
    hit_txt = "HIT in Top-5" if gt_concept in concepts else f"GT: {gt_concept}"
    ax.set_title(f"Zero-Shot 200-Way Retrieval (k={k_reps} reps) — {hit_txt}", fontsize=9.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    return fig


def main() -> None:
    """Run the 100% offline zero-GPU NeuroAlign-LDM Streamlit dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="NeuroAlign-LDM Offline Phase 8 Explorer",
        page_icon="🧠",
        layout="wide",
    )

    st.title("NeuroAlign-LDM — Locked 200-Concept EEG-to-Image Explorer")
    st.caption(
        "100% Offline Zero-GPU Replay (`sub-08`, unseen THINGS-EEG2 test split) | "
        "Frozen Phase 7 hyperparameters (`w_prior=1.5`, `k=8`, `w_sd=7.0`, `t_init=1.00 / 0.85`)."
    )

    try:
        index_data, meta = load_demo_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    metrics_all = load_phase8_metrics()
    trials_all: List[Dict[str, Any]] = index_data["trials"]
    demo_dir = PATHS.demo_cache

    # Sidebar controls
    st.sidebar.header("Decoder Controls")
    cat = st.sidebar.selectbox(
        "Filter Unseen Test Trials",
        ["All 32", "Showcase Hits", "Honest Failures", "High Uncertainty", "CFG Slider (16)"],
    )
    filtered = filter_trials(trials_all, cat)
    label_map = {
        f"[{t['test_idx']:03d}] {t['concept']} ({t['reliability_tier']})": t
        for t in filtered
    }
    chosen_label = st.sidebar.selectbox("Select Test Concept", list(label_map.keys()))
    trial = label_map[chosen_label]

    k_reps = st.sidebar.select_slider("EEG Repetitions Averaged (k)", options=[1, 4, 16, 80], value=80)
    honesty_mode = st.sidebar.radio(
        "Honesty & Attribution Control",
        [
            "Real EEG",
            "Shuffled EEG (Derangement)",
            "Noise EEG (Gaussian)",
            "Oracle CLIP (Upper Bound)",
        ],
    )
    pathway = st.sidebar.radio(
        "Dual-Pathway Architecture (Real EEG)",
        [
            "NeuroAlign Semantic (t_init=1.00)",
            "Dual-Pathway SDEdit (t_init=0.85)",
            "No-Prior Brain-CLIP (Direct)",
            "Early Layout VAE (50-250 ms)",
        ],
    )
    cfg_scale = st.sidebar.select_slider(
        "SD 1.5 CFG Scale (w_sd)",
        options=[1.5, 3.0, 5.0, 7.0],
        value=7.0,
    )

    tab1, tab2 = st.tabs(["Single-Trial Neural Explorer", "Locked 200-Concept Quantitative Audit"])

    with tab1:
        tier = trial["reliability_tier"]
        tier_icon = "🟢" if tier == "High Confidence" else ("🟡" if tier == "Moderate" else "🔴")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Reliability Tier", f"{tier_icon} {tier}")
        c2.metric("8-Seed u_img / u_flow", f"{trial['u_img']:.4f} / {trial['u_flow']:.4f}")
        c3.metric("EEG Split-Half SNR", f"{trial['snr_splithalf']:.3f}")
        c4.metric("OpenAI ViT-L/14 Cos", f"{trial['vitl14_cos']:.3f}")
        c5.metric("PixCorr64 / SSIM", f"{trial['pixcorr64']:.3f} / {trial['ssim']:.3f}")

        tdir = demo_dir / "trials" / trial["folder"]
        recon_path, recon_caption = resolve_trial_image_path(
            tdir, honesty_mode, pathway, float(cfg_scale), bool(trial["has_cfg_slider"])
        )
        if not trial["has_cfg_slider"] and honesty_mode == "Real EEG" and pathway.startswith("NeuroAlign Semantic") and cfg_scale != 7.0:
            st.info("CFG sweep (`1.5..7.0`) is cached for the 16 CFG-slider trials; displaying locked `w_sd=7.0` for this trial.")

        col_gt, col_rec, col_nn = st.columns(3)
        with col_gt:
            st.image(Image.open(tdir / "gt.webp"), caption=f"Ground Truth Unseen Test: {trial['concept']}", use_container_width=True)
        with col_rec:
            st.image(Image.open(recon_path), caption=recon_caption, use_container_width=True)
        with col_nn:
            st.image(
                Image.open(tdir / "nearest_train.webp"),
                caption=f"Nearest Training Neighbor (14,540 imgs) | ViT-L/14 cos = {trial['nearest_train_cos']:.3f}",
                use_container_width=True,
            )

        st.divider()
        col_erp, col_ret = st.columns([1.45, 1.0])
        loc_i = int(trial["local_idx"])
        with col_erp:
            fig_erp = plot_erp_and_topomap(
                meta["erp_post5_32"][loc_i],
                meta["topo_170ms_32"][loc_i],
                meta["ch_names"].tolist(),
                meta["times_ms"],
                trial["concept"],
            )
            st.pyplot(fig_erp)
            plt.close(fig_erp)
        with col_ret:
            top5 = trial["top5_concepts_by_k"][f"k{k_reps}"]
            fig_ret = plot_top5_retrieval(top5, trial["concept"], int(k_reps))
            st.pyplot(fig_ret)
            plt.close(fig_ret)

        st.divider()
        st.subheader("8-Seed Posterior Stochasticity & Spatial Pixel Variance Map")
        scols = st.columns(5)
        for s_i in range(4):
            with scols[s_i]:
                st.image(Image.open(tdir / f"seed_{s_i}.webp"), caption=f"Flow+SD Seed {s_i + 1}", use_container_width=True)
        with scols[4]:
            st.image(
                Image.open(tdir / "ambiguity_heatmap.webp"),
                caption=f"Pixel Ambiguity Heatmap (u_img={trial['u_img']:.4f})",
                use_container_width=True,
            )

    with tab2:
        if "ladder" not in metrics_all or "retrieval" not in metrics_all:
            st.warning("Full Phase 8 metric JSONs not yet available in outputs/metrics/.")
        else:
            ret = metrics_all["retrieval"]
            lad = metrics_all["ladder"]
            unc = metrics_all.get("uncertainty", {})
            rungs = lad["rungs"]
            bag = lad["comparisons_and_bag"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "200-Way Test Top-1 (sub-08 k=80)",
                f"{ret['sub08_rep_comparison']['k80']['sub08_finetuned']['200way_top1']['mean']:.2f}%",
                delta=f"Ensemble: {ret['sub08_rep_comparison']['k80']['ensemble_5seed']['200way_top1']['mean']:.2f}%",
            )
            k2.metric(
                "OpenAI ViT-L/14 2-Way (Semantic)",
                f"{rungs['neuroalign_locked_semantic']['clip_vitl14_2way']['mean']:.2f}%",
                delta=f"BAG={bag['clip_vitl14_2way']['bag_locked_vs_shuffled']:.3f}",
            )
            k3.metric(
                "Inception-v3 2-Way (Semantic)",
                f"{rungs['neuroalign_locked_semantic']['inception_2way']['mean']:.2f}%",
                delta=f"BAG={bag['inception_2way']['bag_locked_vs_shuffled']:.3f}",
            )
            mem = unc.get("anti_memorization", {})
            k4.metric(
                "Copies Mem. Check (PixCorr > 0.75)",
                f"{mem.get('n_copies_pixcorr_gt_075', 0)} / 200",
                delta=f"Max NN Pix={mem.get('max_pixcorr_nearest_train', 0):.3f}",
            )

            st.subheader("Master 10-Condition Progressive Ablation & Attribution Table (N = 200 Test Concepts)")
            table_rows = []
            for r_name in (
                "vae_layout_only",
                "raw_brain_clip_no_prior",
                "pilot_1sub_flow_prior",
                "unified_10sub_flow_prior",
                "neuroalign_locked_semantic",
                "neuroalign_dual_sdedit",
                "neuroalign_matched_k4",
                "shuffled_eeg",
                "noise_eeg",
                "oracle_clip",
            ):
                if r_name not in rungs:
                    continue
                rd = rungs[r_name]
                table_rows.append({
                    "Condition": r_name,
                    "PixCorr64": f"{rd['pixcorr_64']['mean']:.4f}",
                    "SSIM": f"{rd['ssim']['mean']:.4f}",
                    "ViT-L/14 Cos": f"{rd['clip_vitl14_cos']['mean']:.4f}",
                    "ViT-L/14 2-Way (%)": f"{rd['clip_vitl14_2way']['mean']:.2f}",
                    "Inception 2-Way (%)": f"{rd['inception_2way']['mean']:.2f}",
                    "AlexNet(2) 2-Way (%)": f"{rd['alexnet2_2way']['mean']:.2f}",
                    "AlexNet(5) 2-Way (%)": f"{rd['alexnet5_2way']['mean']:.2f}",
                    "EffNet-B1 Dist": f"{rd['effnet_b1_dist']['mean']:.4f}",
                    "ResNetV2 Dist": f"{rd['swav_dist']['mean']:.4f}",
                })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            st.subheader("Publication Figures (Locked Test Audit)")
            for fig_name, cap in (
                ("phase8_test_hero_grid.png", "Master 200-Concept Test Reconstruction Grid (8 Hits + 2 Honest Failures)"),
                ("phase8_test_bag_summary.png", "Brain-Attributable Gain (BAG) Across Independent Evaluators"),
                ("phase8_test_rep_sweep.png", "Zero-Shot Test Scaling Across k = 1, 4, 16, 80 Repetitions"),
                ("phase8_test_scalp_saliency.png", "Test Saliency Scalp Topomap & Posterior-17 vs All-63 Comparison"),
                ("phase8_test_ambiguity_maps.png", "8-Seed Generative Ambiguity Heatmaps (Confident vs Ambiguous)"),
                ("phase8_test_uncertainty_snr.png", "Trial-Level EEG Split-Half SNR vs. Generative Uncertainty"),
                ("phase8_test_memorization_check.png", "Anti-Memorization Check vs. 14,540 Training Images"),
                ("phase8_test_semantic_distance.png", "Zero-Shot Generalization by Semantic Distance Quartile"),
            ):
                fp = PATHS.figures / fig_name
                if fp.is_file():
                    st.image(str(fp), caption=cap, use_container_width=True)


if __name__ == "__main__":
    main()
