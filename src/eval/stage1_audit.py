"""Phase 3: Biological Signal Audit & Sanity Probes for preprocessed EEG."""

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

from src.data.preprocess_subject import _filter_interpolate_car, _load_raw_recording
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

SFREQ = 200.0
N_TIMES = 200
TMIN_MS = -200.0
TIMES_MS = np.arange(N_TIMES, dtype=np.float64) * (1000.0 / SFREQ) + TMIN_MS

ERP_POSTERIOR_CHS = ["O1", "Oz", "O2", "PO7", "PO8"]
ERP_TOPOMAP_TIMES_MS = [0.0, 100.0, 170.0, 300.0]

VISUAL_17_CHS = [
    "O1", "Oz", "O2",
    "PO7", "PO3", "POz", "PO4", "PO8",
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
]

RIDGE_ALPHAS = np.logspace(1, 6, 11)


def _load_splits() -> Dict[str, Any]:
    with PATHS.splits.open("r", encoding="utf-8") as f:
        return json.load(f)


def _standardize_trials(x: np.ndarray) -> np.ndarray:
    """Post-averaging per-trial standardization across (channels, time)."""
    x_f = np.asarray(x, dtype=np.float32)
    mean = x_f.mean(axis=(1, 2), keepdims=True)
    std = np.clip(x_f.std(axis=(1, 2), keepdims=True), a_min=1e-6, a_max=None)
    return (x_f - mean) / std


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.clip(norms, a_min=1e-12, a_max=None)


def _retrieval_200way(
    preds: np.ndarray,
    targets: np.ndarray,
    concept_groups: Optional[List[np.ndarray]] = None,
    n_draws: int = 20,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute 200-way Top-1 & Top-5 cosine retrieval accuracy (%)."""
    p_norm = _l2_normalize(np.asarray(preds, dtype=np.float32))
    t_norm = _l2_normalize(np.asarray(targets, dtype=np.float32))

    if concept_groups is None:
        sims = p_norm @ t_norm.T  # (200, 200)
        ranks = np.argsort(-sims, axis=1)
        gt = np.arange(len(targets))[:, None]
        top1 = float(np.mean(ranks[:, 0] == gt[:, 0]) * 100.0)
        top5 = float(np.mean(np.any(ranks[:, :5] == gt, axis=1)) * 100.0)
        cos = float(np.mean(np.sum(p_norm * t_norm, axis=1)))
        return {"top1": top1, "top5": top5, "cosine": cos}

    rng = np.random.default_rng(seed)
    top1_list, top5_list = [], []
    cos = float(np.mean(np.sum(p_norm * t_norm, axis=1)))
    for _ in range(n_draws):
        chosen = np.array([rng.choice(grp) for grp in concept_groups], dtype=np.int64)
        sims = p_norm[chosen] @ t_norm[chosen].T
        ranks = np.argsort(-sims, axis=1)
        gt = np.arange(len(chosen))[:, None]
        top1_list.append(float(np.mean(ranks[:, 0] == gt[:, 0]) * 100.0))
        top5_list.append(float(np.mean(np.any(ranks[:, :5] == gt, axis=1)) * 100.0))

    return {
        "top1": float(np.mean(top1_list)),
        "top5": float(np.mean(top5_list)),
        "cosine": cos,
    }


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _compute_image_lum_contrast(splits: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Compute [mean_luminance, contrast_std] in [0, 1] for train/val/test images."""
    cache_path = PATHS.targets / "image_lum_contrast.npz"
    if cache_path.is_file():
        with np.load(cache_path) as d:
            return {k: d[k] for k in ("train", "val", "test")}

    out: Dict[str, np.ndarray] = {}
    for split_name in ("train", "val", "test"):
        feats = []
        for rel in splits[split_name]["image_paths"]:
            with Image.open(PATHS.imgs / rel) as img:
                arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
                feats.append([float(arr.mean()), float(arr.std())])
        out[split_name] = np.asarray(feats, dtype=np.float32)
    np.savez(cache_path, **out)
    return out


# ---------------------------------------------------------------------------
# 1. Visual ERP, GFP & Scalp Topomaps
# ---------------------------------------------------------------------------

def run_erp_and_topomaps(
    subject: str,
    test_eeg: np.ndarray,
    ch_names: List[str],
    fig_path: Path,
) -> Dict[str, Any]:
    """Compute grand-average ERPs, GFP, and scalp topomaps at 0, 100, 170, 300 ms."""
    grand_erp = np.mean(test_eeg, axis=(0, 1))  # (63, 200)
    gfp = np.std(grand_erp, axis=0)  # (200,)

    info = mne.create_info(ch_names=ch_names, sfreq=SFREQ, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")

    post_idx = [ch_names.index(ch) for ch in ERP_POSTERIOR_CHS]

    fig = plt.figure(figsize=(14, 8), dpi=150)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    ax_erp = fig.add_subplot(gs[0, :2])
    for idx, ch in zip(post_idx, ERP_POSTERIOR_CHS):
        ax_erp.plot(TIMES_MS, grand_erp[idx], lw=1.2, alpha=0.85, label=ch)
    ax_erp.plot(TIMES_MS, np.mean(grand_erp[post_idx], axis=0), color="black", lw=2.0, label="Post Mean")
    for t_ms in ERP_TOPOMAP_TIMES_MS:
        ax_erp.axvline(t_ms, color="gray", ls="--", lw=0.8, alpha=0.7)
    ax_erp.axhline(0.0, color="black", lw=0.6, alpha=0.4)
    ax_erp.set_title(f"{subject} Grand-Average Posterior ERPs (Test 200x80)")
    ax_erp.set_xlabel("Time (ms)")
    ax_erp.set_ylabel("MVNN Amplitude (a.u.)")
    ax_erp.legend(loc="upper right", fontsize=8, ncol=3)

    ax_gfp = fig.add_subplot(gs[0, 2:])
    ax_gfp.plot(TIMES_MS, gfp, color="#1f77b4", lw=2.0)
    ax_gfp.fill_between(TIMES_MS, 0.0, gfp, color="#1f77b4", alpha=0.18)
    for t_ms in ERP_TOPOMAP_TIMES_MS:
        t_i = int(np.argmin(np.abs(TIMES_MS - t_ms)))
        ax_gfp.axvline(t_ms, color="gray", ls="--", lw=0.8, alpha=0.7)
        ax_gfp.plot(TIMES_MS[t_i], gfp[t_i], "ro", ms=5)
    ax_gfp.set_title(f"{subject} Global Field Power (GFP)")
    ax_gfp.set_xlabel("Time (ms)")
    ax_gfp.set_ylabel("GFP (std across 63 ch)")

    vmax = float(np.max(np.abs(grand_erp[:, [int(np.argmin(np.abs(TIMES_MS - t))) for t in ERP_TOPOMAP_TIMES_MS]])))
    for col_i, t_ms in enumerate(ERP_TOPOMAP_TIMES_MS):
        ax_t = fig.add_subplot(gs[1, col_i])
        t_i = int(np.argmin(np.abs(TIMES_MS - t_ms)))
        mne.viz.plot_topomap(
            grand_erp[:, t_i],
            info,
            axes=ax_t,
            show=False,
            vlim=(-vmax, vmax),
            contours=6,
        )
        ax_t.set_title(f"{int(t_ms)} ms (GFP={gfp[t_i]:.3f})")

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    gfp_peak_idx = int(np.argmax(gfp[40:])) + 40
    return {
        "gfp_pre_stim_mean": float(np.mean(gfp[:40])),
        "gfp_post_stim_peak": float(gfp[gfp_peak_idx]),
        "gfp_peak_ms": float(TIMES_MS[gfp_peak_idx]),
        "gfp_at_landmarks_ms": {
            str(int(t)): float(gfp[int(np.argmin(np.abs(TIMES_MS - t)))])
            for t in ERP_TOPOMAP_TIMES_MS
        },
    }


# ---------------------------------------------------------------------------
# 2. Split-Half Noise Ceiling & Preprocessing Ablation
# ---------------------------------------------------------------------------

def _split_half_ceiling(
    test_eeg: np.ndarray,
    n_splits: int = 20,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Spearman-Brown split-half reliability across 20 40-vs-40 splits."""
    rng = np.random.default_rng(seed)
    n_reps = test_eeg.shape[1]
    half = n_reps // 2
    curves = np.zeros((n_splits, N_TIMES), dtype=np.float64)

    for s_i in range(n_splits):
        perm = rng.permutation(n_reps)
        a = np.mean(test_eeg[:, perm[:half], :, :], axis=1)  # (200, 63, 200)
        b = np.mean(test_eeg[:, perm[half : 2 * half], :, :], axis=1)

        a_c = a - np.mean(a, axis=0, keepdims=True)
        b_c = b - np.mean(b, axis=0, keepdims=True)
        num = np.sum(a_c * b_c, axis=0)
        den = np.sqrt(np.sum(a_c ** 2, axis=0) * np.sum(b_c ** 2, axis=0))
        r = num / np.clip(den, a_min=1e-12, a_max=None)
        r_sb = (2.0 * r) / (1.0 + np.maximum(r, -0.95))
        curves[s_i] = np.mean(r_sb, axis=0)

    return np.mean(curves, axis=0), np.std(curves, axis=0)


def run_noise_ceiling(
    subject: str,
    variants_test: Dict[str, np.ndarray],
    fig_path: Path,
) -> Dict[str, Any]:
    """Compute and plot split-half noise ceiling across preprocessing variants."""
    summary: Dict[str, Any] = {}
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)

    colors = {
        "default": "#1f77b4",
        "no_mvnn": "#ff7f0e",
        "no_ica": "#2ca02c",
        "no_baseline": "#d62728",
    }

    for name, arr in variants_test.items():
        mean_c, std_c = _split_half_ceiling(arr)
        peak_idx = int(np.argmax(mean_c[40:])) + 40
        pre_mean = float(np.mean(mean_c[:40]))
        summary[name] = {
            "peak_r_sb": float(mean_c[peak_idx]),
            "peak_ms": float(TIMES_MS[peak_idx]),
            "mean_post0_r_sb": float(np.mean(mean_c[40:])),
            "pre_stim_mean_r_sb": pre_mean,
        }
        col = colors.get(name, None)
        ax.plot(TIMES_MS, mean_c, lw=2.0, color=col, label=f"{name} (peak={mean_c[peak_idx]:.3f} @ {int(TIMES_MS[peak_idx])} ms)")
        ax.fill_between(TIMES_MS, mean_c - std_c, mean_c + std_c, color=col, alpha=0.15)

    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.axhline(0.0, color="gray", lw=0.7)
    ax.set_title(f"{subject} Split-Half Noise Ceiling (20x 40-vs-40 Splits, Spearman-Brown)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Reliability (r_SB)")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.25)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# 3. Manifold & Dimensionality Proof
# ---------------------------------------------------------------------------

def run_manifold_proof(
    subject: str,
    train_avg: np.ndarray,
    ch_names: List[str],
    fig_path: Path,
) -> Dict[str, Any]:
    """Compute spatial correlation vs Gaussian noise, PCA k90/k95, and P100/N170 GMM BIC."""
    # Spatial samples from stimulus window [0, 800 ms] across averaged training trials.
    rng = np.random.default_rng(42)
    sample_trials = rng.choice(len(train_avg), size=min(4000, len(train_avg)), replace=False)
    stim_flat = train_avg[sample_trials, :, 40:].transpose(0, 2, 1).reshape(-1, 63)

    corr_eeg = np.corrcoef(stim_flat, rowvar=False)
    gauss_noise = rng.standard_normal(size=stim_flat.shape, dtype=np.float32)
    corr_noise = np.corrcoef(gauss_noise, rowvar=False)

    tri_idx = np.triu_indices(63, k=1)
    eeg_offdiag_abs = float(np.mean(np.abs(corr_eeg[tri_idx])))
    noise_offdiag_abs = float(np.mean(np.abs(corr_noise[tri_idx])))

    pca = PCA(n_components=63, random_state=42)
    pca.fit(stim_flat)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    k90 = int(np.searchsorted(cum_var, 0.90) + 1)
    k95 = int(np.searchsorted(cum_var, 0.95) + 1)

    # P100 (80-130 ms -> indices 56:66) and N170 (150-200 ms -> indices 70:80) occipital peaks.
    occ_idx = [ch_names.index(ch) for ch in ERP_POSTERIOR_CHS]
    occ_erp = np.mean(train_avg[:, occ_idx, :], axis=1)  # (14540, 200)
    p100_amp = np.max(occ_erp[:, 56:66], axis=1, keepdims=True)
    n170_amp = np.min(occ_erp[:, 70:80], axis=1, keepdims=True)

    ks = [1, 2, 3, 4, 5]
    p100_bics = [float(GaussianMixture(n_components=k, random_state=42).fit(p100_amp).bic(p100_amp)) for k in ks]
    n170_bics = [float(GaussianMixture(n_components=k, random_state=42).fit(n170_amp).bic(n170_amp)) for k in ks]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=150)

    im0 = axes[0, 0].imshow(corr_eeg, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[0, 0].set_title(f"EEG 63x63 Spatial Corr (mean|r|={eeg_offdiag_abs:.3f})")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(corr_noise, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    axes[0, 1].set_title(f"i.i.d. Gaussian Baseline (mean|r|={noise_offdiag_abs:.3f})")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    axes[1, 0].plot(np.arange(1, 64), cum_var * 100.0, lw=2.0, color="#1f77b4")
    axes[1, 0].axhline(90.0, color="orange", ls="--", lw=1.0, label=f"90% (k90={k90})")
    axes[1, 0].axhline(95.0, color="red", ls="--", lw=1.0, label=f"95% (k95={k95})")
    axes[1, 0].axvline(k90, color="orange", ls=":", lw=1.0)
    axes[1, 0].axvline(k95, color="red", ls=":", lw=1.0)
    axes[1, 0].set_title("PCA Cumulative Explained Variance (63 Channels)")
    axes[1, 0].set_xlabel("Components")
    axes[1, 0].set_ylabel("Cumulative Variance (%)")
    axes[1, 0].legend(loc="lower right", fontsize=9)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].plot(ks, p100_bics, "o-", label="P100 (80-130 ms)")
    axes[1, 1].plot(ks, n170_bics, "s-", label="N170 (150-200 ms)")
    axes[1, 1].set_title("1-D GMM BIC Curve on Occipital Peaks")
    axes[1, 1].set_xlabel("Number of Mixture Components (K)")
    axes[1, 1].set_ylabel("BIC (lower is better)")
    axes[1, 1].set_xticks(ks)
    axes[1, 1].legend(loc="best", fontsize=9)
    axes[1, 1].grid(alpha=0.25)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "eeg_offdiag_mean_abs_corr": eeg_offdiag_abs,
        "gaussian_offdiag_mean_abs_corr": noise_offdiag_abs,
        "pca_k90": k90,
        "pca_k95": k95,
        "p100_gmm_best_k": int(ks[int(np.argmin(p100_bics))]),
        "n170_gmm_best_k": int(ks[int(np.argmin(n170_bics))]),
        "p100_bic_by_k": {str(k): b for k, b in zip(ks, p100_bics)},
        "n170_bic_by_k": {str(k): b for k, b in zip(ks, n170_bics)},
    }


# ---------------------------------------------------------------------------
# 4. Four Fast RidgeCV Diagnostic Probes
# ---------------------------------------------------------------------------

def _build_val_concept_groups(splits: Dict[str, Any]) -> List[np.ndarray]:
    """Group the 2,000 val image positions by their 200 concepts for 200-way eval."""
    val_paths: List[str] = splits["val"]["image_paths"]
    groups: Dict[str, List[int]] = {}
    for pos, rel in enumerate(val_paths):
        concept = Path(rel).parent.name
        groups.setdefault(concept, []).append(pos)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]


def _run_probe_a_sliding(
    subject: str,
    train_x: np.ndarray,
    val_x: np.ndarray,
    test4_x: np.ndarray,
    test80_x: np.ndarray,
    clip_train: np.ndarray,
    clip_val: np.ndarray,
    clip_test: np.ndarray,
    lum_targets: Dict[str, np.ndarray],
    val_groups: List[np.ndarray],
    fig_path: Path,
) -> Dict[str, Any]:
    """Probe A: 50 ms sliding RidgeCV for luminance/contrast R^2 and CLIP 200-way retrieval."""
    windows: List[Dict[str, Any]] = []
    step = 10  # 50 ms at 200 Hz

    for w_i in range(20):
        s = w_i * step
        e = s + step
        t_start_ms = float(TIMES_MS[s])
        t_end_ms = t_start_ms + 50.0
        t_mid_ms = t_start_ms + 25.0

        x_tr = train_x[:, :, s:e].reshape(len(train_x), -1)
        x_va = val_x[:, :, s:e].reshape(len(val_x), -1)
        x_t4 = test4_x[:, :, s:e].reshape(len(test4_x), -1)
        x_t80 = test80_x[:, :, s:e].reshape(len(test80_x), -1)

        m_lum = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_tr, lum_targets["train"])
        r2_val = _r2_score(lum_targets["val"], m_lum.predict(x_va))
        r2_t4 = _r2_score(lum_targets["test"], m_lum.predict(x_t4))
        r2_t80 = _r2_score(lum_targets["test"], m_lum.predict(x_t80))

        m_clip = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_tr, clip_train)
        ret_val = _retrieval_200way(m_clip.predict(x_va), clip_val, concept_groups=val_groups)
        ret_t4 = _retrieval_200way(m_clip.predict(x_t4), clip_test)
        ret_t80 = _retrieval_200way(m_clip.predict(x_t80), clip_test)

        windows.append({
            "t_start_ms": t_start_ms,
            "t_end_ms": t_end_ms,
            "t_mid_ms": t_mid_ms,
            "lum_r2_val_k4": r2_val,
            "lum_r2_test_k4": r2_t4,
            "lum_r2_test_k80": r2_t80,
            "clip_val_k4": ret_val,
            "clip_test_k4": ret_t4,
            "clip_test_k80": ret_t80,
        })

    mids = np.array([w["t_mid_ms"] for w in windows])
    r2_val_arr = np.array([w["lum_r2_val_k4"] for w in windows])
    r2_t4_arr = np.array([w["lum_r2_test_k4"] for w in windows])
    top1_val_arr = np.array([w["clip_val_k4"]["top1"] for w in windows])
    top1_t4_arr = np.array([w["clip_test_k4"]["top1"] for w in windows])
    top1_t80_arr = np.array([w["clip_test_k80"]["top1"] for w in windows])
    top5_t80_arr = np.array([w["clip_test_k80"]["top5"] for w in windows])

    # Derive empirical early (luminance) window from Val k=4 (same k=4 SNR as train),
    # and late (semantic CLIP) window from Test k=80 retrieval.
    post_mask = mids >= 0.0
    lum_post = np.where(post_mask & (mids <= 350.0), r2_val_arr, -np.inf)
    lum_peak = float(np.max(lum_post))
    early_hits = [w for w in windows if 0.0 <= w["t_mid_ms"] <= 350.0 and w["lum_r2_val_k4"] >= 0.5 * max(lum_peak, 1e-6)]
    early_window_ms = (
        [float(early_hits[0]["t_start_ms"]), float(early_hits[-1]["t_end_ms"])]
        if early_hits
        else [50.0, 250.0]
    )

    clip_peak = float(np.max(top1_t80_arr[post_mask]))
    late_hits = [w for w in windows if w["t_mid_ms"] >= 0.0 and w["clip_test_k80"]["top1"] >= 0.5 * max(clip_peak, 0.5)]
    late_window_ms = (
        [float(late_hits[0]["t_start_ms"]), float(late_hits[-1]["t_end_ms"])]
        if late_hits
        else [150.0, 350.0]
    )

    pre_mask = mids < 0.0
    pre_clip_top1 = float(np.mean(top1_t80_arr[pre_mask]))
    pre_lum_r2 = float(np.mean(r2_val_arr[pre_mask]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), dpi=150, sharex=True)

    ax1.plot(mids, r2_val_arr, "o-", label="Val k=4 R^2")
    ax1.plot(mids, r2_t4_arr, "s--", label="Test k=4 R^2")
    ax1.axvspan(early_window_ms[0], early_window_ms[1], color="gold", alpha=0.2, label=f"Early window {early_window_ms}")
    ax1.axvline(0.0, color="black", ls="--", lw=0.9)
    ax1.axhline(0.0, color="gray", lw=0.7)
    ax1.set_title(f"{subject} Probe A: Sliding 50 ms RidgeCV — Luminance & Contrast R^2 (k=4 SNR-matched)")
    ax1.set_ylabel("R^2")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.plot(mids, top1_val_arr, "o-", label="Val k=4 Top-1 (%)")
    ax2.plot(mids, top1_t4_arr, "^--", label="Test k=4 Top-1 (%)")
    ax2.plot(mids, top1_t80_arr, "s-", label="Test k=80 Top-1 (%)")
    ax2.plot(mids, top5_t80_arr, "d:", alpha=0.8, label="Test k=80 Top-5 (%)")
    ax2.axvspan(late_window_ms[0], late_window_ms[1], color="skyblue", alpha=0.2, label=f"Late window {late_window_ms}")
    ax2.axvline(0.0, color="black", ls="--", lw=0.9)
    ax2.axhline(0.5, color="gray", ls=":", lw=0.9, label="200-way chance (0.5%)")
    ax2.set_title(f"{subject} Probe A: Sliding 50 ms RidgeCV — 200-Way CLIP Retrieval")
    ax2.set_xlabel("Window Center Time (ms)")
    ax2.set_ylabel("Retrieval Accuracy (%)")
    ax2.legend(loc="upper right", fontsize=8, ncol=2)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "pre_stim_mean_clip_top1_test_k80": pre_clip_top1,
        "pre_stim_mean_lum_r2_val_k4": pre_lum_r2,
        "early_window_ms": early_window_ms,
        "late_window_ms": late_window_ms,
        "peak_lum_r2_val_k4": lum_peak,
        "peak_clip_top1_test_k80": clip_peak,
        "windows": windows,
    }


def _run_probe_b_preproc_lock(
    variants_val: Dict[str, np.ndarray],
    variants_test: Dict[str, np.ndarray],
    clip_val: np.ndarray,
    clip_test: np.ndarray,
    val_groups: List[np.ndarray],
    default_train_x: np.ndarray,
    clip_train: np.ndarray,
) -> Dict[str, Any]:
    """Probe B: Compare 0-600 ms Ridge 200-way retrieval across default, no_mvnn, no_ica, no_baseline.

    Audit variants contain val+test only, so we run a uniform concept-disjoint protocol
    across all 4 variants (5-fold concept-disjoint CV on val for val_k4, and fit on val -> test k=4/80),
    plus full-train (14,540) reference scores for `default`.
    """
    s_idx, e_idx = 40, 160  # 0 to 600 ms
    results: Dict[str, Any] = {}

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    concept_splits = list(kf.split(np.arange(len(val_groups))))

    for name in variants_val:
        va_raw = variants_val[name]
        te_raw = variants_test[name]

        va_x = _standardize_trials(np.mean(va_raw, axis=1))[:, :, s_idx:e_idx].reshape(len(va_raw), -1)
        t4_x = _standardize_trials(np.mean(te_raw[:, :4], axis=1))[:, :, s_idx:e_idx].reshape(len(te_raw), -1)
        t80_x = _standardize_trials(np.mean(te_raw, axis=1))[:, :, s_idx:e_idx].reshape(len(te_raw), -1)

        # Concept-disjoint 5-fold CV on val for val_k4 comparability across all 4 variants.
        oof_preds = np.zeros_like(clip_val)
        for tr_c, va_c in concept_splits:
            tr_pos = np.concatenate([val_groups[c] for c in tr_c])
            va_pos = np.concatenate([val_groups[c] for c in va_c])
            cv_model = RidgeCV(alphas=RIDGE_ALPHAS).fit(va_x[tr_pos], clip_val[tr_pos])
            oof_preds[va_pos] = cv_model.predict(va_x[va_pos])
        val_cv_ret = _retrieval_200way(oof_preds, clip_val, concept_groups=val_groups)

        # Fit on all 2,000 val samples (concept-disjoint from test) -> score test k=4 & k=80.
        m_val = RidgeCV(alphas=RIDGE_ALPHAS).fit(va_x, clip_val)
        t4_ret = _retrieval_200way(m_val.predict(t4_x), clip_test)
        t80_ret = _retrieval_200way(m_val.predict(t80_x), clip_test)

        results[name] = {
            "val_cv_k4": val_cv_ret,
            "test_k4_from_val": t4_ret,
            "test_k80_from_val": t80_ret,
        }

    # Also fit full 14,540-sample default RidgeCV model (shared with Probe C 63-ch).
    tr_x_full = default_train_x[:, :, s_idx:e_idx].reshape(len(default_train_x), -1)
    va_x_def = _standardize_trials(np.mean(variants_val["default"], axis=1))[:, :, s_idx:e_idx].reshape(len(variants_val["default"]), -1)
    t4_x_def = _standardize_trials(np.mean(variants_test["default"][:, :4], axis=1))[:, :, s_idx:e_idx].reshape(len(variants_test["default"]), -1)
    t80_x_def = _standardize_trials(np.mean(variants_test["default"], axis=1))[:, :, s_idx:e_idx].reshape(len(variants_test["default"]), -1)

    m_full = RidgeCV(alphas=RIDGE_ALPHAS).fit(tr_x_full, clip_train)
    results["default_full_train"] = {
        "val_k4": _retrieval_200way(m_full.predict(va_x_def), clip_val, concept_groups=val_groups),
        "test_k4": _retrieval_200way(m_full.predict(t4_x_def), clip_test),
        "test_k80": _retrieval_200way(m_full.predict(t80_x_def), clip_test),
    }

    return results


def _run_probe_c_channels_and_lum(
    ch_names: List[str],
    train_x: np.ndarray,
    val_x: np.ndarray,
    test4_x: np.ndarray,
    test80_x: np.ndarray,
    clip_train: np.ndarray,
    clip_val: np.ndarray,
    clip_test: np.ndarray,
    lum_targets: Dict[str, np.ndarray],
    val_groups: List[np.ndarray],
    ch63_scores: Dict[str, Any],
) -> Dict[str, Any]:
    """Probe C: Compare 63-ch vs 17-posterior-ch RidgeCV + luminance/contrast-only baseline."""
    missing = [ch for ch in VISUAL_17_CHS if ch not in ch_names]
    if missing:
        raise ValueError(f"Missing expected visual channels in ch_names.json: {missing}")
    ch17_idx = [ch_names.index(ch) for ch in VISUAL_17_CHS]

    s_idx, e_idx = 40, 160  # 0-600 ms
    x_tr17 = train_x[:, ch17_idx, s_idx:e_idx].reshape(len(train_x), -1)
    x_va17 = val_x[:, ch17_idx, s_idx:e_idx].reshape(len(val_x), -1)
    x_t4_17 = test4_x[:, ch17_idx, s_idx:e_idx].reshape(len(test4_x), -1)
    x_t80_17 = test80_x[:, ch17_idx, s_idx:e_idx].reshape(len(test80_x), -1)

    m17 = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_tr17, clip_train)
    ch17_scores = {
        "val_k4": _retrieval_200way(m17.predict(x_va17), clip_val, concept_groups=val_groups),
        "test_k4": _retrieval_200way(m17.predict(x_t4_17), clip_test),
        "test_k80": _retrieval_200way(m17.predict(x_t80_17), clip_test),
    }

    m_lum = RidgeCV(alphas=RIDGE_ALPHAS).fit(lum_targets["train"], clip_train)
    lum_only_scores = {
        "val": _retrieval_200way(m_lum.predict(lum_targets["val"]), clip_val, concept_groups=val_groups),
        "test": _retrieval_200way(m_lum.predict(lum_targets["test"]), clip_test),
    }

    return {
        "all_63ch": ch63_scores,
        "visual_17ch": ch17_scores,
        "visual_17ch_names": VISUAL_17_CHS,
        "lum_contrast_only": lum_only_scores,
    }


def _run_probe_d_rsvp_contamination(
    subject: str,
    splits: Dict[str, Any],
    clip_train: np.ndarray,
    clip_val: np.ndarray,
) -> Dict[str, Any]:
    """Probe D: Check k-1, k, and k+1 CLIP prediction in 200-800 ms from chronological ses-01 trials."""
    ses01_path = PATHS.raw_scratch / subject / "ses-01" / "raw_eeg_training.npy"
    if not ses01_path.is_file():
        return {"skipped": True, "reason": f"Missing {ses01_path}"}

    cfg = load_config("preprocess.yaml")
    pre_dir = PATHS.processed / subject
    with np.load(pre_dir / "mvnn_whiteners.npz") as w_npz:
        whitener = w_npz["ses-01"]

    raw, stim, _ = _load_raw_recording(ses01_path, float(cfg["sfreq_raw"]))
    raw, _ = _filter_interpolate_car(raw, cfg)

    catch_code = int(cfg["catch_event_code"])
    nz_pos = np.flatnonzero(stim)
    codes = stim[nz_pos].astype(np.int64)
    keep = codes != catch_code
    nz_pos = nz_pos[keep]
    codes = codes[keep]

    events = np.column_stack([nz_pos, np.zeros_like(nz_pos), codes]).astype(np.int64)
    epochs = mne.Epochs(
        raw,
        events,
        event_id=None,
        tmin=float(cfg["tmin"]),
        tmax=float(cfg["tmax"]),
        baseline=(float(cfg["baseline"][0]), float(cfg["baseline"][1])),
        preload=True,
        verbose=False,
    )
    epochs.resample(float(cfg["sfreq_target"]), verbose=False)
    ep_data = epochs.get_data(copy=False)[:, :, :N_TIMES]
    ep_w = np.einsum("ij,njt->nit", whitener, ep_data, optimize=True)
    ep_std = _standardize_trials(ep_w)

    del raw, epochs, ep_data, ep_w
    gc.collect()

    # Map 0-based original image index -> (split_name, position_in_split, concept).
    idx_lookup: Dict[int, Tuple[str, int, str]] = {}
    for split_name, clip_arr in (("train", clip_train), ("val", clip_val)):
        for pos, (img_idx, rel) in enumerate(zip(splits[split_name]["indices"], splits[split_name]["image_paths"])):
            idx_lookup[int(img_idx)] = (split_name, pos, Path(rel).parent.name)

    def _get_clip(img_idx: int) -> np.ndarray:
        sp, pos, _ = idx_lookup[img_idx]
        return clip_train[pos] if sp == "train" else clip_val[pos]

    # Partition all 1,654 concepts (train + val) 50/50 so k-1, k, k+1 in fit vs eval
    # are 100% concept-disjoint (zero neighbour concept leakage).
    all_concepts = sorted({c for _, _, c in idx_lookup.values()})
    rng_split = np.random.default_rng(42)
    perm_c = rng_split.permutation(all_concepts)
    fit_concept_set = set(perm_c[: len(perm_c) // 2].tolist())

    tr_x_list, tr_y_prev, tr_y_curr, tr_y_next = [], [], [], []
    va_x_list, va_y_prev, va_y_curr, va_y_next = [], [], [], []

    zero_codes = codes - 1
    late_slice = slice(80, 200)  # 200 to 800 ms

    for k in range(1, len(zero_codes) - 1):
        if (nz_pos[k] - nz_pos[k - 1] > 1000) or (nz_pos[k + 1] - nz_pos[k] > 1000):
            continue
        i_prev, i_curr, i_next = int(zero_codes[k - 1]), int(zero_codes[k]), int(zero_codes[k + 1])
        _, _, c_p = idx_lookup[i_prev]
        _, _, c_c = idx_lookup[i_curr]
        _, _, c_n = idx_lookup[i_next]

        # Keep distinct concepts so k-1/k/k+1 targets are not identical concept duplicates.
        if len({c_p, c_c, c_n}) < 3:
            continue

        feat = ep_std[k, :, late_slice].reshape(-1)
        if c_p in fit_concept_set and c_c in fit_concept_set and c_n in fit_concept_set:
            tr_x_list.append(feat)
            tr_y_prev.append(_get_clip(i_prev))
            tr_y_curr.append(_get_clip(i_curr))
            tr_y_next.append(_get_clip(i_next))
        elif c_p not in fit_concept_set and c_c not in fit_concept_set and c_n not in fit_concept_set:
            va_x_list.append(feat)
            va_y_prev.append(_get_clip(i_prev))
            va_y_curr.append(_get_clip(i_curr))
            va_y_next.append(_get_clip(i_next))

    x_tr = np.asarray(tr_x_list, dtype=np.float32)
    x_va = np.asarray(va_x_list, dtype=np.float32)

    out: Dict[str, Any] = {
        "skipped": False,
        "n_train_triplets": int(len(x_tr)),
        "n_val_triplets": int(len(x_va)),
    }
    for label, y_tr_l, y_va_l in (
        ("prev_k_minus_1", tr_y_prev, va_y_prev),
        ("curr_k", tr_y_curr, va_y_curr),
        ("next_k_plus_1", tr_y_next, va_y_next),
    ):
        y_tr = np.asarray(y_tr_l, dtype=np.float32)
        y_va = np.asarray(y_va_l, dtype=np.float32)
        model = RidgeCV(alphas=RIDGE_ALPHAS).fit(x_tr, y_tr)
        preds = model.predict(x_va)
        p_n = _l2_normalize(preds)
        y_n = _l2_normalize(y_va)
        cos = float(np.mean(np.sum(p_n * y_n, axis=1)))

        # 200-way retrieval against full val_concepts pool of size 200 (1 random distractor set per eval).
        rng = np.random.default_rng(42)
        sims = p_n @ y_n.T
        n_pool = min(200, len(y_va))
        top1_hits, top5_hits = [], []
        for idx_i in range(len(y_va)):
            pool = np.delete(np.arange(len(y_va)), idx_i)
            neg = rng.choice(pool, size=n_pool - 1, replace=False)
            cand = np.concatenate([[idx_i], neg])
            order = np.argsort(-sims[idx_i, cand])
            top1_hits.append(order[0] == 0)
            top5_hits.append(0 in order[:5])
        out[label] = {
            "cosine": cos,
            "top1_200way": float(np.mean(top1_hits) * 100.0),
            "top5_200way": float(np.mean(top5_hits) * 100.0),
        }

    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def run_audit(subject: str) -> Dict[str, Any]:
    """Execute the full Phase 3 biological signal audit and sanity probes."""
    set_seed(42)
    sub_dir = PATHS.processed / subject
    if not sub_dir.is_dir():
        raise FileNotFoundError(f"Missing processed subject dir: {sub_dir}")

    with (sub_dir / "ch_names.json").open("r", encoding="utf-8") as f:
        ch_names: List[str] = json.load(f)
    splits = _load_splits()
    val_groups = _build_val_concept_groups(splits)

    train_eeg = np.load(sub_dir / "train_eeg.npy", mmap_mode="r")
    val_eeg = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    test_eeg = np.load(sub_dir / "test_eeg.npy", mmap_mode="r")

    clip_train = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    clip_test = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float32)

    # Post-averaging per-trial standardized EEG.
    train_avg = _standardize_trials(np.mean(train_eeg, axis=1, dtype=np.float32))
    val_avg = _standardize_trials(np.mean(val_eeg, axis=1))
    test4_avg = _standardize_trials(np.mean(test_eeg[:, :4], axis=1))
    test80_avg = _standardize_trials(np.mean(test_eeg, axis=1))

    # Load audit variants if present.
    variants_test: Dict[str, np.ndarray] = {"default": np.asarray(test_eeg, dtype=np.float32)}
    variants_val: Dict[str, np.ndarray] = {"default": np.asarray(val_eeg, dtype=np.float32)}
    audit_dir = sub_dir / "audit_variants"
    for v_name in ("no_mvnn", "no_ica", "no_baseline"):
        v_sub = audit_dir / v_name
        if (v_sub / "test_eeg.npy").is_file() and (v_sub / "val_eeg.npy").is_file():
            variants_test[v_name] = np.load(v_sub / "test_eeg.npy")
            variants_val[v_name] = np.load(v_sub / "val_eeg.npy")

    print(f"[{subject}] 1/4 ERP, GFP & scalp topomaps...")
    erp_metrics = run_erp_and_topomaps(
        subject, variants_test["default"], ch_names, PATHS.figures / f"{subject}_phase3_erp_topomaps.png"
    )

    print(f"[{subject}] 2/4 Split-half noise ceiling & preprocessing ablation...")
    nc_metrics = run_noise_ceiling(
        subject, variants_test, PATHS.figures / f"{subject}_phase3_noise_ceiling.png"
    )

    print(f"[{subject}] 3/4 Manifold & dimensionality proof...")
    manifold_metrics = run_manifold_proof(
        subject, train_avg, ch_names, PATHS.figures / f"{subject}_phase3_manifold.png"
    )

    print(f"[{subject}] 4/4 Running RidgeCV Probes A, B, C, D...")
    lum_targets = _compute_image_lum_contrast(splits)
    probe_a = _run_probe_a_sliding(
        subject,
        train_avg, val_avg, test4_avg, test80_avg,
        clip_train, clip_val, clip_test,
        lum_targets, val_groups,
        PATHS.figures / f"{subject}_phase3_sliding_ridge.png",
    )
    probe_b = _run_probe_b_preproc_lock(
        variants_val, variants_test,
        clip_val, clip_test, val_groups,
        train_avg, clip_train,
    )
    probe_c = _run_probe_c_channels_and_lum(
        ch_names,
        train_avg, val_avg, test4_avg, test80_avg,
        clip_train, clip_val, clip_test,
        lum_targets, val_groups,
        probe_b["default_full_train"],
    )
    probe_d = _run_probe_d_rsvp_contamination(subject, splits, clip_train, clip_val)

    # Lock decisions based on Probe B & noise ceiling.
    def_score = probe_b["default"]["test_k80_from_val"]["top1"]
    no_ica_score = probe_b.get("no_ica", {}).get("test_k80_from_val", {}).get("top1", -1.0)
    no_base_score = probe_b.get("no_baseline", {}).get("test_k80_from_val", {}).get("top1", -1.0)

    use_ica = bool(def_score >= no_ica_score - 0.5)
    use_baseline = bool(def_score >= no_base_score - 0.5)

    audit_summary = {
        "subject": subject,
        "erp_gfp": erp_metrics,
        "noise_ceiling": nc_metrics,
        "noise_ceiling_peak": nc_metrics["default"],
        "manifold": manifold_metrics,
        "probe_a_sliding": probe_a,
        "probe_b_preprocessing_lock": probe_b,
        "probe_c_channels_and_lum": probe_c,
        "probe_d_rsvp_contamination": probe_d,
        "locked_recommendations": {
            "use_ica": use_ica,
            "use_baseline": use_baseline,
            "early_window_ms": probe_a["early_window_ms"],
            "late_window_ms": probe_a["late_window_ms"],
            "ch63_vs_ch17": {
                "ch63_test_k80_top1": probe_c["all_63ch"]["test_k80"]["top1"],
                "ch17_test_k80_top1": probe_c["visual_17ch"]["test_k80"]["top1"],
                "lum_only_test_top1": probe_c["lum_contrast_only"]["test"]["top1"],
            },
            "noise_ceiling_peak": nc_metrics["default"]["peak_r_sb"],
        },
    }

    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / f"{subject}_phase3_audit.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    print(f"\n=== Phase 3 Audit Summary ({subject}) ===")
    print(f"Noise Ceiling Peak (default): r_SB={nc_metrics['default']['peak_r_sb']:.3f} @ {int(nc_metrics['default']['peak_ms'])} ms")
    print(f"Manifold: EEG |r|={manifold_metrics['eeg_offdiag_mean_abs_corr']:.3f} vs Gauss={manifold_metrics['gaussian_offdiag_mean_abs_corr']:.3f}, k90={manifold_metrics['pca_k90']}, k95={manifold_metrics['pca_k95']}")
    print(f"Probe A: pre-0ms Top-1={probe_a['pre_stim_mean_clip_top1_test_k80']:.2f}%, pre-0ms Lum R2={probe_a['pre_stim_mean_lum_r2_val_k4']:.4f}")
    print(f"  Early window: {probe_a['early_window_ms']} ms (peak Val R2={probe_a['peak_lum_r2_val_k4']:.4f})")
    print(f"  Late window : {probe_a['late_window_ms']} ms (peak Top-1={probe_a['peak_clip_top1_test_k80']:.2f}%)")
    print("Probe B (0-600 ms Ridge 200-way Top-1%):")
    for k in ("default", "no_mvnn", "no_ica", "no_baseline"):
        if k in probe_b:
            r = probe_b[k]
            print(f"  {k:12s}: val_cv_k4={r['val_cv_k4']['top1']:.2f}% | test_k4={r['test_k4_from_val']['top1']:.2f}% | test_k80={r['test_k80_from_val']['top1']:.2f}%")
    print(f"Probe C (14,540 train): 63ch test_k80={probe_c['all_63ch']['test_k80']['top1']:.2f}% (Top-5 {probe_c['all_63ch']['test_k80']['top5']:.2f}%) | 17ch test_k80={probe_c['visual_17ch']['test_k80']['top1']:.2f}% (Top-5 {probe_c['visual_17ch']['test_k80']['top5']:.2f}%) | LumOnly={probe_c['lum_contrast_only']['test']['top1']:.2f}%")
    if not probe_d.get("skipped", False):
        print(f"Probe D (ses-01 200-800 ms): prev(k-1)={probe_d['prev_k_minus_1']['top1_200way']:.2f}% | curr(k)={probe_d['curr_k']['top1_200way']:.2f}% | next(k+1)={probe_d['next_k_plus_1']['top1_200way']:.2f}%")
    print(f"Locked settings: use_ica={use_ica}, use_baseline={use_baseline} | Saved to {out_json}")
    return audit_summary


def main() -> None:
    """CLI entry point for Phase 3 biological signal audit."""
    parser = argparse.ArgumentParser(description="Run Phase 3 biological signal audit & RidgeCV probes.")
    parser.add_argument("--subject", type=str, required=True, help="Subject ID (e.g., sub-08).")
    args = parser.parse_args()
    run_audit(subject=args.subject)


if __name__ == "__main__":
    main()
