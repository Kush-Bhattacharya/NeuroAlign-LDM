"""Offline Streamlit companion matching @valli demo_panel & game layout strictly from precomputed bundle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from PIL import Image

from src.utils.paths import PATHS

VALLI_PRECOMPUTED = PATHS.outputs / "valli_presentation" / "demo_bundle" / "precomputed"


def main() -> None:
    import matplotlib.pyplot as plt
    import streamlit as st

    st.set_page_config(page_title="NeuroAlign-LDM Demo & Game", layout="wide")
    idx_path = VALLI_PRECOMPUTED / "bundle_index.json"
    if not idx_path.is_file():
        st.error(f"Missing precomputed bundle at {VALLI_PRECOMPUTED}. Run scripts/valli_precompute_demo.py first.")
        return

    bundle: Dict[str, Any] = json.loads(idx_path.read_text(encoding="utf-8"))
    trials = bundle["trials"]
    st.title("NeuroAlign-LDM — Held-Out Test Explorer & Brain-Reading Game")
    st.caption(
        "Zero-GPU Offline Replay (32 sub-08 test trials) | "
        "Locked: w_prior=1.5, w_sd=7.0, t_init=1.00 (Semantic) / 0.85 (Dual) | Brain-CLIP 0-600 ms [40:160]."
    )

    tab_exp, tab_hon, tab_walk, tab_game = st.tabs(
        ["Demo Panel", "Honesty & BAG", "Show the Whole Project (12 Steps)", "Game: Can You Read a Brain?"]
    )

    with st.sidebar:
        labels = [f"[{t['test_idx']:03d}] {t['label']} (Rank #{t['rank_200_k80']})" for t in trials]
        sel_idx = st.selectbox("Held-Out Test Trial", range(len(trials)), format_func=lambda i: labels[i])
        w_sd = st.select_slider("CFG Guidance w_sd", options=[1.5, 3.0, 5.0, 7.0], value=7.0)
        k_val = st.select_slider("EEG Repetitions Averaged k", options=[1, 4, 16, 80], value=80)
        pathway = st.radio(
            "Pipeline Pathway",
            ["Dual-Pathway SDEdit (t=0.85)", "Semantic Prior (t=1.00)", "No-Prior Brain-CLIP", "Early Layout VAE (50-250 ms)"],
        )

    tr = trials[sel_idx]
    tdir = VALLI_PRECOMPUTED / "trials" / tr["folder"]

    with tab_exp:
        c1, c2, c3 = st.columns(3)
        c1.image(Image.open(tdir / "gt.png"), caption=f"Ground Truth: {tr['label']}", width=256)
        c2.image(Image.open(tdir / "layout_vae.png"), caption="Early Layout VAE (50-250 ms)", width=256)
        if pathway.startswith("Dual"):
            rimg, rcap = tdir / "dual_t0.85.png", "Dual-Pathway SDEdit (t=0.85, k=80)"
        elif pathway.startswith("No-Prior"):
            rimg, rcap = tdir / "no_prior.png", "No-Prior Brain-CLIP"
        elif pathway.startswith("Early"):
            rimg, rcap = tdir / "layout_vae.png", "Early Layout VAE Only"
        elif k_val == 4:
            rimg, rcap = tdir / "matched_k4.png", "Matched k=4 Semantic Prior (w=7.0)"
        elif tr["has_cfg_slider"]:
            rimg, rcap = tdir / f"cfg_w{w_sd:.1f}.png", f"Semantic Prior (w_sd={w_sd:.1f})"
        else:
            rimg, rcap = tdir / "locked_t1.0.png", "Locked Semantic Prior (w=7.0)"
        c3.image(Image.open(rimg), caption=rcap, width=256)

        col_l, col_r = st.columns([1.4, 1.0])
        with col_l:
            st.image(Image.open(tdir / "erp_plot.png"), caption="Posterior-5 ERP (O1/Oz/O2/PO7/PO8)")
        with col_r:
            st.metric("Reliability", f"{tr['reliability_tier']} (u_img={tr['u_img']:.3f})")
            st.write(f"Top-5 Retrieval (k={k_val}, 200-way rank #{tr['rank_200_k80']}):")
            for r_i, item in enumerate(tr["top5_concepts_by_k"][f"k{k_val}"]):
                st.write(f"#{r_i + 1} {item['concept']} — cos={item['score']:.3f}")
            st.image(Image.open(tdir / "ambiguity_heatmap.png"), caption="8-Seed Spatial Variance Map", width=220)

    with tab_hon:
        st.write("BAG(M) = (M_real - M_shuffled) / (M_oracle - M_shuffled). 0 = generator made it up, 1 = true image embedding ceiling.")
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.image(Image.open(tdir / "dual_t0.85.png"), caption="Real EEG")
        hc2.image(Image.open(tdir / "shuffled.png"), caption="Shuffled EEG")
        hc3.image(Image.open(tdir / "noise.png"), caption="Noise EEG")
        hc4.image(Image.open(tdir / "oracle.png"), caption="Oracle CLIP")
        st.bar_chart(bundle["dataset_bag"])

    with tab_walk:
        step = st.slider("Project Step", 1, 12, 1)
        fig_dir = PATHS.outputs / "valli_presentation" / "figures"
        step_map = {
            1: (tdir / "gt.png", "1. Seen THINGS Test Photo"),
            2: (tdir / "raw_3ch.png", "2. Cleaned EEG Across 3 Occipital Channels"),
            3: (tdir / "erp_plot.png", "3. Posterior-5 Averaged ERP"),
            4: (fig_dir / "P2_test_architecture.png", "4. Dual Time Windows & Architecture"),
            5: (tdir / "topo_170ms.png", "5. 170 ms Visual Scalp Topomap"),
            6: (fig_dir / "B12_flow_norm_restoration.png", "6. Flow Prior Norm Restoration (~22.2)"),
            7: (tdir / "layout_vae.png", "7. Early Layout VAE Start Latent"),
            8: (tdir / "seed_0.png", "8. Diffusion Sampling Seed 1"),
            9: (tdir / "dual_t0.85.png", "9. Final Dual-Pathway Reconstruction"),
            10: (tdir / "ambiguity_heatmap.png", "10. 8-Seed Spatial Variance Map"),
            11: (fig_dir / "A4_bag_and_metrics.png", "11. Brain-Attributable Gain (BAG)"),
            12: (tdir / "nearest_train.png", f"12. Nearest Training Neighbor ({tr['nn_train_concept']})"),
        }
        p, cap = step_map[step]
        st.image(Image.open(p), caption=cap, width=520)

    with tab_game:
        st.write("For the full interactive 5-round scoreboard audience game, open `outputs/valli_presentation/demo_bundle/game.html` in any browser.")
        r_i = st.number_input("Preview Game Round", min_value=1, max_value=len(bundle["game_rounds"]), value=1) - 1
        gr = bundle["game_rounds"][r_i]
        st.write(f"**Trial #{gr['trial_idx']}** — True photo: **{gr['gt_label']}** (200-way rank: #{gr['rank_200_k80']})")
        st.image(Image.open(VALLI_PRECOMPUTED / "trials" / gr["folder"] / "erp_plot.png"), width=560)


if __name__ == "__main__":
    main()
