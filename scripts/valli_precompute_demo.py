"""Prepare precomputed 512x512 trial assets, real ERP/topomaps, and 5-round game data on CPU."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scripts.valli_style import (
    EXPECTED_TEST_SHA256,
    OKABE,
    VALLI_DEMO_DIR,
    VALLI_FIG_DIR,
    apply_paper_style,
    load_json,
    style_ax,
)
from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.stage1_audit import ERP_POSTERIOR_CHS, SFREQ
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.utils.paths import PATHS


def _concept_label(raw: str) -> str:
    return raw.split("_", 1)[1].replace("_", " ") if "_" in raw else raw


def _save_512_png(src_path: Path, dst_path: Path) -> None:
    """Save image strictly as 512x512 RGB PNG."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im.convert("RGB").resize((512, 512), Image.BICUBIC).save(dst_path, format="PNG")


def _encode_b64_webp(src_path: Path, size: int = 256, quality: int = 82) -> str:
    """Encode an image as base64 WebP data URI for compact single-file HTML."""
    buf = io.BytesIO()
    with Image.open(src_path) as im:
        im.convert("RGB").resize((size, size), Image.BICUBIC).save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_erp_plot_png(
    erp_post5: np.ndarray,
    times_ms: np.ndarray,
    concept: str,
    out_png: Path,
) -> None:
    """Render clean Okabe-Ito posterior ERP plot highlighting early (50-250) and late (150-350) windows."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=130)
    style_ax(ax)
    ax.axvspan(50, 250, color=OKABE["early"], alpha=0.18, label="Early Layout (50-250 ms)")
    ax.axvspan(150, 350, color=OKABE["late"], alpha=0.18, label="Late Semantic Check (150-350 ms)")
    ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
    ax.axhline(0.0, color="#999999", ls=":", lw=0.9)
    ax.plot(times_ms, erp_post5, color=OKABE["real"], lw=2.2, label="Posterior-5 Mean (O1/Oz/O2/PO7/PO8)")
    ax.set_xlabel("Time Relative to Onset (ms)", fontsize=12)
    ax.set_ylabel("MVNN Amp (a.u.)", fontsize=12)
    ax.set_title(f"Posterior EEG Response — {_concept_label(concept)} (sub-08, test k=80)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9.5, frameon=True, facecolor="white", ncol=2)
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_topomap_png(
    topo_vec: np.ndarray,
    ch_names: List[str],
    out_png: Path,
    title: str = "170 ms Scalp Topomap",
) -> None:
    """Render flat white-bg MNE scalp topomap at 170 ms."""
    fig, ax = plt.subplots(figsize=(2.8, 2.8), dpi=130)
    info = mne.create_info(ch_names=list(ch_names), sfreq=SFREQ, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    vmax = max(float(np.max(np.abs(topo_vec))), 1e-4)
    mne.viz.plot_topomap(topo_vec, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-vmax, vmax), contours=5)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _render_raw_3ch_png(test_idx: int, out_png: Path) -> None:
    """Render raw post-ICA single-trial 3 posterior channels for Walkthrough step 2."""
    ch_names = load_json(PATHS.processed / "sub-08" / "ch_names.json")
    eeg = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    times = np.arange(200, dtype=np.float64) * 5.0 - 200.0
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=130)
    style_ax(ax)
    for ch, col in zip(["O1", "Oz", "PO8"], [OKABE["real"], OKABE["early"], OKABE["late"]]):
        ci = ch_names.index(ch)
        ax.plot(times, np.asarray(eeg[test_idx, 0, ci, :], dtype=np.float32), lw=1.4, color=col, label=f"{ch} (trial rep 1)")
    ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_xlabel("Time (ms)", fontsize=12)
    ax.set_ylabel("MVNN Amp (a.u.)", fontsize=12)
    ax.set_title("Step 2: Single-Trial Cleaned EEG Across 3 Occipital Channels", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10, ncol=3)
    plt.tight_layout()
    fig.savefig(out_png, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _compute_200way_similarity_matrix(device: torch.device = torch.device("cpu")) -> np.ndarray:
    """Compute real (200, 200) test cosine similarities using frozen sub-08_finetuned.pt on k=80 test EEG."""
    ckpt = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb = BrainCLIP(**ckpt["model_kwargs"]).to(device).eval()
    bb.load_state_dict(ckpt["backbone_state_dict"])
    ad = SpatiotemporalSubjectAdapter(63, 5).to(device).eval()
    ad.load_state_dict(ckpt["adapter_state_dict"])

    ch_idx = resolve_channel_indices("sub-08", "all63")
    mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    avg = np.mean(mmap[:, :, ch_idx, 40:160], axis=1, dtype=np.float32)
    eeg_std = standardize_per_trial_per_channel(avg)
    with torch.inference_mode():
        x = torch.from_numpy(eeg_std).to(device)
        z = F.normalize(bb(ad(x)), dim=-1).cpu().numpy()

    clip_te_norm = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float32)
    clip_te_norm = clip_te_norm / np.clip(np.linalg.norm(clip_te_norm, axis=-1, keepdims=True), 1e-12, None)
    return z @ clip_te_norm.T  # (200, 200)


def main() -> None:
    print("Preparing @valli separate precomputed demo_bundle (CPU, read-only test lock)...")
    demo_index = load_json(PATHS.demo_cache / "demo_index.json")
    splits = load_json(PATHS.splits)
    img_meta = np.load(PATHS.imgs / "image_metadata.npy", allow_pickle=True).item()
    p8u = load_json(PATHS.metrics / "phase8_test_uncertainty_memorization.json")
    p8l = load_json(PATHS.metrics / "phase8_test_reconstruction_ladder.json")
    p8r = load_json(PATHS.metrics / "phase8_test_retrieval_biology.json")
    p7v = load_json(PATHS.metrics / "phase7_val_sweep.json")
    train_paths = splits["train"]["image_paths"]
    test_concepts: List[str] = list(img_meta["test_img_concepts"])
    test_files: List[str] = list(img_meta["test_img_files"])

    with np.load(PATHS.demo_cache / "demo_metadata.npz") as meta_z:
        erp_32 = np.asarray(meta_z["erp_post5_32"])
        topo_32 = np.asarray(meta_z["topo_170ms_32"])
        times_ms = np.asarray(meta_z["times_ms"])
        ch_names = meta_z["ch_names"].tolist()

    sims_200 = _compute_200way_similarity_matrix()
    clip_te_norm = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float32)
    clip_te_norm = clip_te_norm / np.clip(np.linalg.norm(clip_te_norm, axis=-1, keepdims=True), 1e-12, None)
    clip_pairwise = clip_te_norm @ clip_te_norm.T

    pre_dir = VALLI_DEMO_DIR / "precomputed"
    trials_dir = pre_dir / "trials"
    tl = PATHS.outputs / "reconstructions" / "test_locked"
    dc_trials = PATHS.demo_cache / "trials"

    # Build 200-concept thumbnail map for retrieval strips & game
    thumbs_dir = pre_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    concept_thumbs_b64: Dict[str, str] = {}
    for c_raw, f_rel in zip(test_concepts, test_files):
        img_p = PATHS.imgs / "test_images" / c_raw / f_rel
        concept_thumbs_b64[c_raw] = _encode_b64_webp(img_p, size=128, quality=78)

    ps_sem = p8l["rungs"]["neuroalign_locked_semantic"]["per_sample"]
    ps_dual = p8l["rungs"]["neuroalign_dual_sdedit"]["per_sample"]
    ps_shuf = p8l["rungs"]["shuffled_eeg"]["per_sample"]
    ps_orac = p8l["rungs"]["oracle_clip"]["per_sample"]

    enriched_trials: List[Dict[str, Any]] = []
    for idx_i, tr in enumerate(demo_index["trials"]):
        tidx = int(tr["test_idx"])
        folder = tr["folder"]
        out_tdir = trials_dir / folder
        src_dc = dc_trials / folder
        raw_c = test_concepts[tidx]
        gt_orig = PATHS.imgs / "test_images" / raw_c / test_files[tidx]
        nn_train_idx = int(p8u["nn_vitl_idx_200"][tidx])
        nn_orig = PATHS.imgs / train_paths[nn_train_idx]

        # Ensure EVERY canonical image inside precomputed/trials/<folder>/ is 512x512 PNG
        _save_512_png(gt_orig, out_tdir / "gt.png")
        _save_512_png(tl / "neuroalign_locked_semantic" / f"img_{tidx:03d}.png", out_tdir / "locked_t1.0.png")
        _save_512_png(tl / "neuroalign_dual_sdedit" / f"img_{tidx:03d}.png", out_tdir / "dual_t0.85.png")
        _save_512_png(tl / "raw_brain_clip_no_prior" / f"img_{tidx:03d}.png", out_tdir / "no_prior.png")
        _save_512_png(tl / "vae_layout_only" / f"img_{tidx:03d}.png", out_tdir / "layout_vae.png")
        _save_512_png(tl / "neuroalign_matched_k4" / f"img_{tidx:03d}.png", out_tdir / "matched_k4.png")
        _save_512_png(tl / "shuffled_eeg" / f"img_{tidx:03d}.png", out_tdir / "shuffled.png")
        _save_512_png(tl / "noise_eeg" / f"img_{tidx:03d}.png", out_tdir / "noise.png")
        _save_512_png(tl / "oracle_clip" / f"img_{tidx:03d}.png", out_tdir / "oracle.png")
        _save_512_png(nn_orig, out_tdir / "nearest_train.png")
        _save_512_png(src_dc / "ambiguity_heatmap.webp", out_tdir / "ambiguity_heatmap.png")

        # Seed progression images at 512x512 PNG
        seed40_dir = tl / "subset40_8seeds" / f"test_{tidx:03d}"
        for s_i in range(4):
            s_src = (seed40_dir / f"seed_{s_i}.png") if (seed40_dir / f"seed_{s_i}.png").is_file() else (src_dc / f"seed_{s_i}.webp")
            _save_512_png(s_src, out_tdir / f"seed_{s_i}.png")

        if tr["has_cfg_slider"]:
            for wv in (1.5, 3.0, 5.0):
                _save_512_png(tl / "cfg_slider_16" / f"w_{wv:.1f}" / f"test_{tidx:03d}.png", out_tdir / f"cfg_w{wv:.1f}.png")
            _save_512_png(tl / "neuroalign_locked_semantic" / f"img_{tidx:03d}.png", out_tdir / "cfg_w7.0.png")

        # Real ERP, Topomap & Raw 3ch charts for this trial
        erp_png = out_tdir / "erp_plot.png"
        topo_png = out_tdir / "topo_170ms.png"
        raw3_png = out_tdir / "raw_3ch.png"
        _render_erp_plot_png(erp_32[idx_i], times_ms, raw_c, erp_png)
        _render_topomap_png(topo_32[idx_i], ch_names, topo_png)
        _render_raw_3ch_png(tidx, raw3_png)

        # Compute exact 200-way k=80 rank from real Brain-CLIP scores
        row_sims = sims_200[tidx]
        order = np.argsort(-row_sims)
        rank_200 = int(np.where(order == tidx)[0][0]) + 1

        # Trial-level BAG components + dataset-level BAG fallback cleanly packaged
        row_entry = dict(tr)
        row_entry.update(
            {
                "label": _concept_label(raw_c),
                "rank_200_k80": rank_200,
                "nn_train_pixcorr": float(p8u["nn_pix_val_200"][tidx]),
                "nn_train_concept": _concept_label(Path(train_paths[nn_train_idx]).parent.name),
                "metrics_trial": {
                    "sem_vitl_2way": float(ps_sem["clip_vitl14_2way"][tidx]),
                    "dual_vitl_2way": float(ps_dual["clip_vitl14_2way"][tidx]),
                    "shuf_vitl_2way": float(ps_shuf["clip_vitl14_2way"][tidx]),
                    "oracle_vitl_2way": float(ps_orac["clip_vitl14_2way"][tidx]),
                    "sem_pixcorr64": float(ps_sem["pixcorr_64"][tidx]),
                    "dual_pixcorr64": float(ps_dual["pixcorr_64"][tidx]),
                    "sem_ssim": float(ps_sem["ssim"][tidx]),
                    "dual_ssim": float(ps_dual["ssim"][tidx]),
                },
            }
        )
        enriched_trials.append(row_entry)

    # Select 5 fixed-seed rounds for the "Can you read a brain?" game (guarantee >= 1 model miss)
    rng = np.random.default_rng(2026)
    hits = [r for r in enriched_trials if r["rank_200_k80"] == 1]
    misses = [r for r in enriched_trials if r["rank_200_k80"] > 3]
    selected_game_trials = [hits[0], hits[1], misses[0], hits[2], misses[1] if len(misses) > 1 else hits[3]]

    game_rounds: List[Dict[str, Any]] = []
    for r_idx, gtr in enumerate(selected_game_trials):
        tidx = int(gtr["test_idx"])
        # Nearest test concept in OpenCLIP ViT-H/14 cosine space (excluding self)
        c_sims = clip_pairwise[tidx].copy()
        c_sims[tidx] = -999.0
        nearest_idx = int(np.argmax(c_sims))
        # 2 seeded random distractors
        avail = [i for i in range(200) if i not in (tidx, nearest_idx)]
        rand_picks = rng.choice(avail, size=2, replace=False).tolist()
        cand_idxs = [tidx, nearest_idx, int(rand_picks[0]), int(rand_picks[1])]
        cand_roles = ["True Seen Photo", "Nearest CLIP Distractor", "Random Distractor 1", "Random Distractor 2"]
        perm = rng.permutation(4).tolist()
        shuffled_opts = []
        eeg_scores = sims_200[tidx]
        for p_i in perm:
            c_idx = cand_idxs[p_i]
            c_raw = test_concepts[c_idx]
            shuffled_opts.append(
                {
                    "test_idx": c_idx,
                    "concept": c_raw,
                    "label": _concept_label(c_raw),
                    "role": cand_roles[p_i],
                    "is_gt": bool(c_idx == tidx),
                    "model_score": float(eeg_scores[c_idx]),
                    "thumb_b64": concept_thumbs_b64[c_raw],
                }
            )
        # Rank the 4 options by Brain-CLIP score
        ranked_4 = sorted(shuffled_opts, key=lambda o: -o["model_score"])
        model_top_is_gt = bool(ranked_4[0]["is_gt"])
        tdir_rel = trials_dir / gtr["folder"]
        game_rounds.append(
            {
                "round_num": r_idx + 1,
                "trial_idx": tidx,
                "folder": gtr["folder"],
                "gt_label": gtr["label"],
                "rank_200_k80": gtr["rank_200_k80"],
                "model_top_is_gt": model_top_is_gt,
                "erp_b64": _encode_b64_webp(tdir_rel / "erp_plot.png", size=600, quality=85),
                "topo_b64": _encode_b64_webp(tdir_rel / "topo_170ms.png", size=240, quality=85),
                "recon_b64": _encode_b64_webp(tdir_rel / "dual_t0.85.png", size=320, quality=82),
                "options": shuffled_opts,
                "model_ranking": [{"label": o["label"], "score": o["model_score"], "is_gt": o["is_gt"]} for o in ranked_4],
            }
        )

    # Save global metadata & curve references
    bag_comp = p8l["comparisons_and_bag"]
    bundle_meta = {
        "n_trials": len(enriched_trials),
        "cfg_options": [1.5, 3.0, 5.0, 7.0],
        "rep_options": [1, 4, 16, 80],
        "val_cfg_curve": [
            {
                "w_sd": float(r["w_sd"]),
                "vitl14_2way": float(r["clip_vitl14_2way"]),
                "pixcorr64": float(r["pixcorr_64"]),
                "ssim": float(r["ssim"]),
            }
            for r in p7v["stage_7_3_cfg"][:4]
        ],
        "test_k_curve": [
            {
                "k": k,
                "top1": float(p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["mean"]),
                "lo": float(p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["ci95_low"]),
                "hi": float(p8r["sub08_rep_comparison"][f"k{k}"]["sub08_finetuned"]["200way_top1"]["ci95_high"]),
            }
            for k in (1, 4, 16, 80)
        ],
        "dataset_bag": {
            "CLIP ViT-L/14 2-way": float(bag_comp["clip_vitl14_2way"]["bag_locked_vs_shuffled"]),
            "Inception-v3 2-way": float(bag_comp["inception_2way"]["bag_locked_vs_shuffled"]),
            "AlexNet(5) 2-way": float(bag_comp["alexnet5_2way"]["bag_locked_vs_shuffled"]),
            "PixCorr64 (Dual)": float(bag_comp["pixcorr_64"]["bag_dual_vs_shuffled"]),
            "SSIM (Locked)": float(bag_comp["ssim"]["bag_locked_vs_shuffled"]),
        },
        "trials": enriched_trials,
        "game_rounds": game_rounds,
    }
    pre_dir.mkdir(parents=True, exist_ok=True)
    (pre_dir / "bundle_index.json").write_text(json.dumps(bundle_meta, indent=2), encoding="utf-8")

    # Save concept thumbnail map for Streamlit offline use
    (pre_dir / "concept_thumbs.json").write_text(json.dumps(concept_thumbs_b64), encoding="utf-8")

    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_TEST_SHA256, f"test_eeg SHA256 changed: {sha}"
    print(f"Precomputed {len(enriched_trials)} trials (all 512x512 PNG) + 5 game rounds at {pre_dir}")
    print(f"Verified sub-08/test_eeg.npy SHA-256 = {sha}")


if __name__ == "__main__":
    main()
