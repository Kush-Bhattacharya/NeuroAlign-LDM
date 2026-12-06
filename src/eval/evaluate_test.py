"""Phase 8: Locked 200-Concept Test Evaluation (Parts A, B, C) & Demo Cache Generator."""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data.dataloader import VISUAL_17_CHS, resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.bench_sd15 import SD15_REPO
from src.eval.generate_ldm import DualPathwayLDMGenerator
from src.eval.metrics import (
    IndependentImageEvaluator,
    bootstrap_ci,
    compute_bag,
    compute_pixcorr,
    paired_wilcoxon,
)
from src.eval.pilot_full_audit import FRONTAL_6_CHS, _l2_normalize, _nway_retrieval, _sha256_file
from src.models.adapters import FiLMAdapter, LowRankResidualAdapter, SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.models.hygiene_aes import anomaly_summary_dict, score_eeg_anomalies
from src.models.layout_vae import EarlyLayoutMLP
from src.train.train_layout import solve_ridge_gpu
from src.train.train_loso import MeanAdapter
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

LOCKED_SUB08_TEST_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


def _load_test_k_reps(
    subject: str,
    k: int,
    channel_mode: str = "all63",
    time_slice: Tuple[int, int] = (40, 160),
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Load k-rep averaged test EEG for `subject` with strictly post-averaging standardization."""
    ch_idx = resolve_channel_indices(subject, channel_mode)
    t0, t1 = time_slice
    mmap = np.load(PATHS.processed / subject / "test_eeg.npy", mmap_mode="r")
    n_imgs, max_r = mmap.shape[0], mmap.shape[1]
    if k >= max_r or rng is None:
        avg = np.mean(mmap[:, : min(k, max_r)][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
    else:
        avg = np.empty((n_imgs, len(ch_idx), t1 - t0), dtype=np.float32)
        for i in range(n_imgs):
            sel = np.sort(rng.choice(max_r, size=k, replace=False))
            avg[i] = np.mean(mmap[i, sel][:, ch_idx, t0:t1], axis=0, dtype=np.float32)
    return standardize_per_trial_per_channel(avg)


def _eval_test_200_retrieval(
    preds: np.ndarray,
    clip_test_norm: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate 2-way, 50-way, and 200-way retrieval with 95% CIs over the 200 test concepts."""
    p_n = _l2_normalize(np.asarray(preds, dtype=np.float32))
    t_n = _l2_normalize(np.asarray(clip_test_norm, dtype=np.float32))
    sims = p_n @ t_n.T  # (200, 200)
    n = len(sims)
    ranks = np.argsort(-sims, axis=1)

    top1_arr = (ranks[:, 0] == np.arange(n)).astype(np.float64) * 100.0
    top5_arr = np.array([i in ranks[i, :5] for i in range(n)], dtype=np.float64) * 100.0
    cos_arr = np.diag(sims).astype(np.float64)

    # 2-way pairwise win rate per query
    diag = cos_arr[:, None]
    wins_2way = (diag > sims).astype(np.float64)
    np.fill_diagonal(wins_2way, 0.0)
    two_way_arr = (wins_2way.sum(axis=1) / max(n - 1, 1)) * 100.0

    # 50-way accuracy over 20 random distractor draws per query
    rng = np.random.default_rng(seed)
    fifty_arr = np.zeros(n, dtype=np.float64)
    for i in range(n):
        pool = np.delete(np.arange(n), i)
        hits = 0
        for _ in range(20):
            cand = np.concatenate([[i], rng.choice(pool, size=49, replace=False)])
            if int(np.argmax(sims[i, cand])) == 0:
                hits += 1
        fifty_arr[i] = (hits / 20.0) * 100.0

    return {
        "2way_top1": bootstrap_ci(two_way_arr, n_boot=n_boot, seed=seed),
        "50way_top1": bootstrap_ci(fifty_arr, n_boot=n_boot, seed=seed),
        "200way_top1": bootstrap_ci(top1_arr, n_boot=n_boot, seed=seed),
        "200way_top5": bootstrap_ci(top5_arr, n_boot=n_boot, seed=seed),
        "cosine": bootstrap_ci(cos_arr, n_boot=n_boot, seed=seed),
    }


@torch.inference_mode()
def _predict_single_model(
    bb: BrainCLIP,
    ad: nn.Module,
    eeg_np: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    bb.eval()
    ad.eval()
    xb = torch.from_numpy(eeg_np).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return F.normalize(bb(ad(xb)).float(), dim=-1).cpu().numpy()


@torch.inference_mode()
def _predict_ensemble_5(
    subjects: Sequence[str],
    subject: str,
    eeg_np: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(z_ens_norm, u_pred_per_trial)` from the 5 Phase 5 ensemble members."""
    preds_m = []
    for i in range(5):
        ck = torch.load(PATHS.checkpoints / "brain_clip_ensemble" / f"member_{i}.pt", map_location="cpu", weights_only=False)
        s_idx = ck["subjects"].index(subject)
        bb = BrainCLIP(**ck["model_kwargs"]).to(device).eval()
        bb.load_state_dict(ck["backbone_state_dict"])
        ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in ck["subjects"]]).to(device).eval()
        ads.load_state_dict(ck["adapters_state_dict"])
        preds_m.append(_predict_single_model(bb, ads[s_idx], eeg_np, device))
        del bb, ads
    stack = np.stack(preds_m, axis=0)
    z_ens = _l2_normalize(stack.mean(axis=0))
    u_pred = np.mean(1.0 - np.sum(stack * z_ens[None, :, :], axis=-1), axis=0)
    return z_ens, u_pred


@torch.inference_mode()
def _predict_flow_prior_from_cond(
    c_raw: np.ndarray,
    device: torch.device,
    w_prior: float = 1.5,
    n_samples: int = 8,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    ck = torch.load(PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt", map_location="cpu", weights_only=False)
    prior = RectifiedFlowPrior(**ck["model_config"]).to(device).eval()
    prior.load_state_dict(ck["state_dict"])
    inf = ck["locked_inference"]
    cb = torch.from_numpy(c_raw.astype(np.float32)).to(device)
    zm, _, uf = prior.sample_trajectories(
        c_eeg=cb,
        steps=int(inf["ode_steps"]),
        solver=str(inf["solver"]),
        guidance_scale=float(w_prior),
        n_samples=int(n_samples),
        seed=seed,
        cfg_rescale=float(inf.get("cfg_rescale", 0.85)),
    )
    out = (zm.cpu().numpy(), uf.cpu().numpy())
    del prior, cb
    torch.cuda.empty_cache()
    return out


def run_part_a_retrieval_and_biology(device: torch.device) -> Dict[str, Any]:
    """Execute Part A: Locked 200-Concept Retrieval, Rep Sweep, LOSO, Semantic Dist, & Biological Audits."""
    print("\n================ PART A: LOCKED TEST RETRIEVAL & BIOLOGY ================", flush=True)
    cfg_ms = load_config("stage_multisubject.yaml")
    subjects: List[str] = list(cfg_ms["subjects"])

    clip_tr_norm = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_va_norm = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    clip_te_norm = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float32)

    # Load frozen models cleanly
    uni_ckpt = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt", map_location="cpu", weights_only=False)
    bb_uni = BrainCLIP(**uni_ckpt["model_kwargs"]).to(device).eval()
    bb_uni.load_state_dict(uni_ckpt["backbone_state_dict"])
    ads_uni = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
    ads_uni.load_state_dict(uni_ckpt["adapters_state_dict"])

    ft_ckpt = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb_ft = BrainCLIP(**ft_ckpt["model_kwargs"]).to(device).eval()
    bb_ft.load_state_dict(ft_ckpt["backbone_state_dict"])
    ad_ft = SpatiotemporalSubjectAdapter(63, 5).to(device).eval()
    ad_ft.load_state_dict(ft_ckpt["adapter_state_dict"])

    pilot_ckpt = torch.load(PATHS.checkpoints / "brain_clip_pilot" / "sub-08_best.pt", map_location="cpu", weights_only=False)
    bb_pilot = BrainCLIP(**pilot_ckpt["model_config"]).to(device).eval()
    bb_pilot.load_state_dict(pilot_ckpt["state_dict"])

    ens_models: List[Tuple[BrainCLIP, nn.ModuleList]] = []
    for i in range(5):
        ek = torch.load(PATHS.checkpoints / "brain_clip_ensemble" / f"member_{i}.pt", map_location="cpu", weights_only=False)
        bb_e = BrainCLIP(**ek["model_kwargs"]).to(device).eval()
        bb_e.load_state_dict(ek["backbone_state_dict"])
        ads_e = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
        ads_e.load_state_dict(ek["adapters_state_dict"])
        ens_models.append((bb_e, ads_e))

    # Linear Ridge baselines fit strictly on sub-08 train_eeg (k=4) -> clip_tr_norm
    ridge_models: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    alphas = np.asarray([10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0], dtype=np.float32)
    for ch_mode in ("all63", "visual17"):
        ch_idx = resolve_channel_indices("sub-08", ch_mode)
        tr_m = np.load(PATHS.processed / "sub-08" / "train_eeg.npy", mmap_mode="r")
        va_m = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
        x_tr = standardize_per_trial_per_channel(np.mean(tr_m[:, :4][:, :, ch_idx, 40:160], axis=1, dtype=np.float32)).reshape(len(tr_m), -1)
        x_va = standardize_per_trial_per_channel(np.mean(va_m[:, :4][:, :, ch_idx, 40:160], axis=1, dtype=np.float32)).reshape(len(va_m), -1)
        _, coef, intercept, _ = solve_ridge_gpu(x_tr, clip_tr_norm, x_va, clip_va_norm, alphas, device)
        ridge_models[ch_mode] = (coef, intercept)

    # 1. Matched Repetition Sweep k in {1, 4, 16, 80}
    rep_sweep_10sub: Dict[str, Any] = {}
    sub08_rep_comp: Dict[str, Any] = {}

    for k in (1, 4, 16, 80):
        n_draws = 1 if k == 80 else 5
        uni_sub_res: Dict[str, Any] = {}
        ens_sub_res: Dict[str, Any] = {}

        for s_idx, sub in enumerate(subjects):
            draw_metrics_uni, draw_metrics_ens = [], []
            for d_i in range(n_draws):
                rng_d = np.random.default_rng(42 + d_i * 100 + s_idx) if k < 80 else None
                eeg_k = _load_test_k_reps(sub, k=k, channel_mode="all63", rng=rng_d)
                p_u = _predict_single_model(bb_uni, ads_uni[s_idx], eeg_k, device)
                stack_e = np.stack([_predict_single_model(bm, am[s_idx], eeg_k, device) for bm, am in ens_models], axis=0)
                p_e = _l2_normalize(stack_e.mean(axis=0))
                draw_metrics_uni.append(_eval_test_200_retrieval(p_u, clip_te_norm, n_boot=(1000 if d_i == 0 else 200)))
                draw_metrics_ens.append(_eval_test_200_retrieval(p_e, clip_te_norm, n_boot=(1000 if d_i == 0 else 200)))

            def _avg_draws(dlist: List[Dict[str, Any]]) -> Dict[str, Any]:
                out = {}
                for mk in ("2way_top1", "50way_top1", "200way_top1", "200way_top5", "cosine"):
                    out[mk] = {
                        "mean": round(float(np.mean([d[mk]["mean"] for d in dlist])), 3),
                        "ci95_low": dlist[0][mk]["ci95_low"],
                        "ci95_high": dlist[0][mk]["ci95_high"],
                    }
                return out

            uni_sub_res[sub] = _avg_draws(draw_metrics_uni)
            ens_sub_res[sub] = _avg_draws(draw_metrics_ens)

        rep_sweep_10sub[f"k{k}"] = {
            "unified_mean10": {
                mk: round(float(np.mean([uni_sub_res[s][mk]["mean"] for s in subjects])), 3)
                for mk in ("2way_top1", "50way_top1", "200way_top1", "200way_top5", "cosine")
            },
            "ensemble_mean10": {
                mk: round(float(np.mean([ens_sub_res[s][mk]["mean"] for s in subjects])), 3)
                for mk in ("2way_top1", "50way_top1", "200way_top1", "200way_top5", "cosine")
            },
            "unified_per_subject": uni_sub_res,
            "ensemble_per_subject": ens_sub_res,
        }

        # sub-08 detailed model comparison at k (using draw 0 deterministically for Pilot, FT, Prior, Ridge)
        rng08 = np.random.default_rng(42) if k < 80 else None
        eeg08_63 = _load_test_k_reps("sub-08", k=k, channel_mode="all63", rng=rng08)
        rng08_17 = np.random.default_rng(42) if k < 80 else None
        eeg08_17 = _load_test_k_reps("sub-08", k=k, channel_mode="visual17", rng=rng08_17)

        pred_ridge63 = eeg08_63.reshape(len(eeg08_63), -1) @ ridge_models["all63"][0].T + ridge_models["all63"][1]
        pred_ridge17 = eeg08_17.reshape(len(eeg08_17), -1) @ ridge_models["visual17"][0].T + ridge_models["visual17"][1]
        pred_pilot = _predict_single_model(bb_pilot, nn.Identity(), eeg08_63, device)
        pred_ft = _predict_single_model(bb_ft, ad_ft, eeg08_63, device)
        pred_prior, _ = _predict_flow_prior_from_cond(pred_ft, device, w_prior=1.5, n_samples=8, seed=42)

        sub08_rep_comp[f"k{k}"] = {
            "ridge_all63": _eval_test_200_retrieval(pred_ridge63, clip_te_norm),
            "ridge_visual17": _eval_test_200_retrieval(pred_ridge17, clip_te_norm),
            "pilot_1sub": _eval_test_200_retrieval(pred_pilot, clip_te_norm),
            "unified_10sub": uni_sub_res["sub-08"],
            "sub08_finetuned": _eval_test_200_retrieval(pred_ft, clip_te_norm),
            "ensemble_5seed": ens_sub_res["sub-08"],
            "flow_prior_w1.5_k8": _eval_test_200_retrieval(pred_prior, clip_te_norm),
        }
        print(
            f"  [Test k={k:2d}] 10sub Ens={rep_sweep_10sub[f'k{k}']['ensemble_mean10']['200way_top1']:5.2f}% | "
            f"sub08: Ridge63={sub08_rep_comp[f'k{k}']['ridge_all63']['200way_top1']['mean']:5.2f}% | "
            f"Pilot={sub08_rep_comp[f'k{k}']['pilot_1sub']['200way_top1']['mean']:5.2f}% | "
            f"FT={sub08_rep_comp[f'k{k}']['sub08_finetuned']['200way_top1']['mean']:5.2f}% | "
            f"Ens={sub08_rep_comp[f'k{k}']['ensemble_5seed']['200way_top1']['mean']:5.2f}% | "
            f"Prior={sub08_rep_comp[f'k{k}']['flow_prior_w1.5_k8']['200way_top1']['mean']:5.2f}%",
            flush=True,
        )

    # Plot Phase 8 Repetition Scaling Curve
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150)
    ks = [1, 4, 16, 80]
    for label, key, marker, col in (
        ("Linear Ridge (all63)", "ridge_all63", "x", "gray"),
        ("Phase 4 Pilot (1-Sub)", "pilot_1sub", "s", "#ff7f0e"),
        ("Phase 5 Unified (sub-08)", "unified_10sub", "d", "#2ca02c"),
        ("Phase 5 Fine-Tuned (sub-08)", "sub08_finetuned", "^", "#1f77b4"),
        ("Phase 5 5-Seed Ensemble (sub-08)", "ensemble_5seed", "o", "#d62728"),
        ("Phase 6 Flow Prior (w=1.5, k=8)", "flow_prior_w1.5_k8", "*", "#9467bd"),
    ):
        ys = [
            sub08_rep_comp[f"k{k}"][key]["200way_top1"]["mean"]
            for k in ks
        ]
        ax.plot(ks, ys, marker=marker, lw=2.0, color=col, label=label)
    ys_10 = [rep_sweep_10sub[f"k{k}"]["ensemble_mean10"]["200way_top1"] for k in ks]
    ax.plot(ks, ys_10, marker="P", ls="--", lw=2.0, color="black", label="10-Subject Ensemble Mean")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Averaged EEG Repetitions per Test Image (k)")
    ax.set_ylabel("Locked 200-Way Test Top-1 Accuracy (%)")
    ax.set_title("Phase 8: Locked 200-Concept Zero-Shot Test Scaling Across k = 1, 4, 16, 80")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATHS.figures / "phase8_test_rep_sweep.png", bbox_inches="tight")
    plt.close(fig)

    # 2. LOSO sub-10 on Locked Test (frozen 9-sub backbone & frozen K=20, 50, 200 adapters)
    print("\n  [LOSO Locked Test sub-10] Evaluating zero-shot & frozen K-shot adapters...", flush=True)
    loso_dir = PATHS.checkpoints / "loso"
    ck9 = torch.load(loso_dir / "backbone_9sub.pt", map_location="cpu", weights_only=False)
    bb9 = BrainCLIP(**ck9["model_kwargs"]).to(device).eval()
    bb9.load_state_dict(ck9["backbone_state_dict"])
    ads9 = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in ck9["train_subjects"]]).to(device).eval()
    ads9.load_state_dict(ck9["adapters_state_dict"])
    mean_ad9 = MeanAdapter(ads9).to(device).eval()

    loso_test: Dict[str, Any] = {}
    for k_loso in (4, 80):
        eeg10_k = _load_test_k_reps("sub-10", k=k_loso, channel_mode="all63", rng=(np.random.default_rng(42) if k_loso < 80 else None))
        row_l: Dict[str, Any] = {
            "zero_shot_identity": _eval_test_200_retrieval(_predict_single_model(bb9, nn.Identity(), eeg10_k, device), clip_te_norm),
            "zero_shot_mean_adapter": _eval_test_200_retrieval(_predict_single_model(bb9, mean_ad9, eeg10_k, device), clip_te_norm),
        }
        for tag, cls_fn in (
            ("film_K20", lambda: FiLMAdapter(63)),
            ("film_K50", lambda: FiLMAdapter(63)),
            ("film_K200", lambda: FiLMAdapter(63)),
            ("lowrank_K20", lambda: LowRankResidualAdapter(63, rank=4, use_temporal_shift=False)),
            ("lowrank_K50", lambda: LowRankResidualAdapter(63, rank=4, use_temporal_shift=False)),
            ("lowrank_K200", lambda: LowRankResidualAdapter(63, rank=4, use_temporal_shift=False)),
            ("spatiotemporal_K200", lambda: SpatiotemporalSubjectAdapter(63, 5)),
        ):
            ak = torch.load(loso_dir / f"{tag}.pt", map_location="cpu", weights_only=False)
            ad_k = cls_fn().to(device).eval()
            ad_k.load_state_dict(ak["adapter_state_dict"])
            row_l[tag] = _eval_test_200_retrieval(_predict_single_model(bb9, ad_k, eeg10_k, device), clip_te_norm)
        loso_test[f"k{k_loso}"] = row_l
        print(
            f"    sub-10 k={k_loso:2d} | ZeroShot Id={row_l['zero_shot_identity']['200way_top1']['mean']:5.2f}% "
            f"Mean={row_l['zero_shot_mean_adapter']['200way_top1']['mean']:5.2f}% | "
            f"Spatio K200={row_l['spatiotemporal_K200']['200way_top1']['mean']:5.2f}%",
            flush=True,
        )
    del bb9, ads9, mean_ad9

    # 3. Semantic Distance vs Accuracy (200 test concepts)
    eeg08_80 = _load_test_k_reps("sub-08", k=80, channel_mode="all63")
    pred_ft_80 = _predict_single_model(bb_ft, ad_ft, eeg08_80, device)
    sims_80 = _l2_normalize(pred_ft_80) @ clip_te_norm.T
    top1_per_concept = (np.argmax(sims_80, axis=1) == np.arange(200)).astype(np.float64) * 100.0
    ranks_80 = np.argsort(-sims_80, axis=1)
    top5_per_concept = np.array([i in ranks_80[i, :5] for i in range(200)], dtype=np.float64) * 100.0

    # Min cosine distance of each of 200 test concepts to the 14,540 train embeddings
    min_dists_te = 1.0 - np.max(clip_te_norm @ clip_tr_norm.T, axis=1)
    rho_ret, p_ret = spearmanr(min_dists_te, top1_per_concept)
    order_te = np.argsort(min_dists_te)
    sem_quartiles = []
    for qi in range(4):
        q_idx = order_te[qi * 50 : (qi + 1) * 50]
        sem_quartiles.append({
            "quartile": f"Q{qi+1}",
            "mean_dist": round(float(min_dists_te[q_idx].mean()), 4),
            "top1": round(float(top1_per_concept[q_idx].mean()), 2),
            "top5": round(float(top5_per_concept[q_idx].mean()), 2),
        })

    # 4. Biological Audits (63 vs 17 masked, Scalp Saliency Topomap, & Anomaly-AE)
    with (PATHS.processed / "sub-08" / "ch_names.json").open("r", encoding="utf-8") as f:
        ch_names = json.load(f)
    vis17_idx = [ch_names.index(c) for c in VISUAL_17_CHS]
    front6_idx = [ch_names.index(c) for c in FRONTAL_6_CHS if c in ch_names]

    # Posterior-17 preservation test (mask out non-visual17 channels on sub-08_finetuned)
    mask_17 = np.zeros((1, 63, 1), dtype=np.float32)
    mask_17[0, vis17_idx, 0] = 1.0
    pred_ft_17mask_k80 = _predict_single_model(bb_ft, ad_ft, eeg08_80 * mask_17, device)
    eeg08_4 = _load_test_k_reps("sub-08", k=4, channel_mode="all63", rng=np.random.default_rng(42))
    pred_ft_17mask_k4 = _predict_single_model(bb_ft, ad_ft, eeg08_4 * mask_17, device)

    # Spatial gradient saliency over test_eeg (k=80)
    bb_ft.eval()
    ad_ft.eval()
    with torch.enable_grad():
        xb_g = torch.from_numpy(eeg08_80).to(device).requires_grad_(True)
        yb_g = torch.from_numpy(clip_te_norm).to(device)
        z_g = F.normalize(bb_ft(ad_ft(xb_g)), dim=-1)
        loss_g = torch.sum(z_g * yb_g)
        loss_g.backward()
        assert xb_g.grad is not None
        sal_ct = xb_g.grad.detach().abs().float().cpu().numpy().mean(axis=0)  # (63, 120)
        bb_ft.zero_grad(set_to_none=True)
        ad_ft.zero_grad(set_to_none=True)
    ch_sal = sal_ct.mean(axis=1)
    post_mean = float(np.mean(ch_sal[vis17_idx]))
    front_mean = float(np.mean(ch_sal[front6_idx]))
    sal_ratio = post_mean / max(front_mean, 1e-12)

    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    mne.viz.plot_topomap(ch_sal, info, axes=ax1, show=False, cmap="YlOrRd", contours=6)
    ax1.set_title(f"Locked Test (k=80) Scalp Saliency\nPost-17 / Frontal-6 = {sal_ratio:.2f}x")
    ax2.bar(
        ["All-63 FT", "Visual-17 Masked", "Ridge-63", "Ridge-17"],
        [
            sub08_rep_comp["k80"]["sub08_finetuned"]["200way_top1"]["mean"],
            _eval_test_200_retrieval(pred_ft_17mask_k80, clip_te_norm)["200way_top1"]["mean"],
            sub08_rep_comp["k80"]["ridge_all63"]["200way_top1"]["mean"],
            sub08_rep_comp["k80"]["ridge_visual17"]["200way_top1"]["mean"],
        ],
        color=["#1f77b4", "#2ca02c", "#7f7f7f", "#bcbd22"],
    )
    ax2.set_ylabel("Locked 200-Way Test Top-1 (%)")
    ax2.set_title("63-Ch vs. Posterior-17 Channel Comparison (k=80)")
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_scalp_saliency.png", bbox_inches="tight")
    plt.close(fig)

    # Anomaly-AE Audit on all 200 x 80 = 16,000 single test trials
    te_mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    te_all_16k = np.asarray(te_mmap, dtype=np.float32).reshape(-1, 63, 200)
    ae_scores, ae_flags, ae_thresh = score_eeg_anomalies(
        PATHS.checkpoints / "hygiene" / "sub-08_anomaly_ae.pt", te_all_16k, batch_size=512, device="cuda"
    )
    ae_summary = anomaly_summary_dict(ae_scores, ae_flags, ae_thresh)
    flags_2d = ae_flags.reshape(200, 80)

    # k=80 with vs without flagged trials excluded before averaging
    clean_k80 = np.empty((200, 63, 120), dtype=np.float32)
    for i in range(200):
        keep_r = ~flags_2d[i]
        if keep_r.sum() == 0:
            keep_r[:] = True
        clean_k80[i] = np.mean(te_mmap[i, keep_r][:, :, 40:160], axis=0, dtype=np.float32)
    clean_k80 = standardize_per_trial_per_channel(clean_k80)
    ret_clean_k80 = _eval_test_200_retrieval(_predict_single_model(bb_ft, ad_ft, clean_k80, device), clip_te_norm)

    # k=1 rep 0 excluding flagged vs all
    clean_k1_idx = [int(np.flatnonzero(~flags_2d[i])[0]) if (~flags_2d[i]).any() else 0 for i in range(200)]
    clean_k1 = standardize_per_trial_per_channel(
        np.stack([te_mmap[i, clean_k1_idx[i], :, 40:160] for i in range(200)], axis=0).astype(np.float32)
    )
    all_k1_rep0 = standardize_per_trial_per_channel(np.asarray(te_mmap[:, 0, :, 40:160], dtype=np.float32))
    ret_all_k1 = _eval_test_200_retrieval(_predict_single_model(bb_ft, ad_ft, all_k1_rep0, device), clip_te_norm)
    ret_clean_k1 = _eval_test_200_retrieval(_predict_single_model(bb_ft, ad_ft, clean_k1, device), clip_te_norm)

    del bb_uni, ads_uni, bb_ft, ad_ft, bb_pilot, ens_models, te_all_16k
    gc.collect()
    torch.cuda.empty_cache()

    part_a_out = {
        "rep_sweep_10sub": rep_sweep_10sub,
        "sub08_rep_comparison": sub08_rep_comp,
        "loso_sub10_test": loso_test,
        "semantic_distance_test": {
            "spearman_rho_top1": round(float(rho_ret), 4),
            "spearman_p_top1": round(float(p_ret), 5),
            "quartiles_k80": sem_quartiles,
            "min_dists_per_concept": min_dists_te.tolist(),
        },
        "biological_audits_sub08": {
            "visual17_masked_k80": _eval_test_200_retrieval(pred_ft_17mask_k80, clip_te_norm),
            "visual17_masked_k4": _eval_test_200_retrieval(pred_ft_17mask_k4, clip_te_norm),
            "posterior17_mean_saliency": round(post_mean, 6),
            "frontal6_mean_saliency": round(front_mean, 6),
            "posterior_to_frontal_ratio": round(sal_ratio, 3),
            "anomaly_ae_16k": ae_summary,
            "k80_all_top1": sub08_rep_comp["k80"]["sub08_finetuned"]["200way_top1"]["mean"],
            "k80_clean_top1": ret_clean_k80["200way_top1"]["mean"],
            "k1_rep0_all_top1": ret_all_k1["200way_top1"]["mean"],
            "k1_clean_top1": ret_clean_k1["200way_top1"]["mean"],
        },
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    with (PATHS.metrics / "phase8_test_retrieval_biology.json").open("w", encoding="utf-8") as f:
        json.dump(part_a_out, f, indent=2)
    return part_a_out


@torch.inference_mode()
def _predict_sub08_test_layout(k: int = 80) -> np.ndarray:
    ckpt = torch.load(PATHS.checkpoints / "layout" / "sub-08_best_layout.pt", map_location="cpu", weights_only=False)
    t0, t1 = [int(v) for v in ckpt["early_sample_slice"]]
    ch_idx = resolve_channel_indices("sub-08", ckpt["channel_mode"])
    mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    x_raw = np.mean(mmap[:, :k][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
    x_std = standardize_per_trial_per_channel(x_raw).reshape(len(x_raw), -1)
    payload = ckpt["payload"]
    if payload["type"] == "mlp":
        out_dim = 256 if payload["target"] == "pca256" else 1024
        mlp = EarlyLayoutMLP(in_dim=x_std.shape[1], out_dim=out_dim, hidden_dim=512, dropout=0.3).eval()
        mlp.load_state_dict(payload["state_dict"])
        pred = mlp(torch.from_numpy(x_std)).numpy()
    else:
        pred = x_std @ payload["coef"].T + payload["intercept"]
    if payload["target"] == "pca256":
        pca = joblib.load(PATHS.targets / "vae_pca256_model.joblib")
        pred = pca.inverse_transform(pred)
    return pred.reshape(-1, 4, 16, 16).astype(np.float32)


def _render_or_load_condition(
    gen: DualPathwayLDMGenerator,
    cond_name: str,
    out_root: Path,
    embeds: np.ndarray,
    layout_4x16: Optional[np.ndarray],
    t_init: float,
    w_sd: float,
    ip_scale: float,
    norm_mode: str,
    steps: int,
    bs: int,
    seeds: Sequence[int],
) -> Tuple[List[Image.Image], float, float]:
    c_dir = out_root / cond_name
    c_dir.mkdir(parents=True, exist_ok=True)
    expected = [c_dir / f"img_{i:03d}.png" for i in range(len(embeds))]
    if all(p.is_file() for p in expected):
        imgs = [Image.open(p).convert("RGB") for p in expected]
        return imgs, 0.0, 0.0

    imgs, spimg, pv = gen.generate(
        embeds=embeds,
        layout_4x16=layout_4x16,
        t_init=t_init,
        guidance_scale=w_sd,
        ip_adapter_scale=ip_scale,
        norm_mode=norm_mode,
        num_inference_steps=steps,
        batch_size=bs,
        seeds=seeds,
    )
    for im, p in zip(imgs, expected):
        im.save(p, format="PNG")
    return imgs, spimg, pv


@torch.inference_mode()
def _decode_vae_condition(layout_4x16: np.ndarray, out_root: Path, device: torch.device) -> List[Image.Image]:
    c_dir = out_root / "vae_layout_only"
    c_dir.mkdir(parents=True, exist_ok=True)
    expected = [c_dir / f"img_{i:03d}.png" for i in range(len(layout_4x16))]
    if all(p.is_file() for p in expected):
        return [Image.open(p).convert("RGB") for p in expected]

    vae = AutoencoderKL.from_pretrained(SD15_REPO, subfolder="vae", dtype=torch.float16).to(device).eval()
    vae.enable_slicing()
    scale = float(vae.config.scaling_factor)
    z16 = torch.from_numpy(layout_4x16.astype(np.float32)).to(device)
    z64 = F.interpolate(z16, size=(64, 64), mode="bilinear", align_corners=False) / scale
    imgs: List[Image.Image] = []
    for start in range(0, len(z64), 20):
        dec = vae.decode(z64[start : start + 20].to(torch.float16)).sample
        u8 = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        for arr in u8:
            imgs.append(Image.fromarray(arr))
    for im, p in zip(imgs, expected):
        im.save(p, format="PNG")
    del vae
    gc.collect()
    torch.cuda.empty_cache()
    return imgs


def run_part_b_and_c(
    part_a: Dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Execute Part B (200-image Master Attribution Ladder) + Part C (Ambiguity, SNR, Memorization, Demo Cache)."""
    print("\n================ PART B & C: 200-IMAGE TEST LADDER & AUDITS ================", flush=True)
    cfg_gen = load_config("stage_generation_eval.yaml")
    locked = cfg_gen["locked_phase7"]
    w_prior = float(locked["w_prior"])
    n_samples_prior = int(locked["prior_n_samples"])
    norm_mode = str(locked["norm_mode"])
    w_sd = float(locked["guidance_scale"])
    ip_sc = float(locked["ip_adapter_scale"])
    n_steps = int(locked["num_inference_steps"])

    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    gt_rel_paths = list(splits["test"]["image_paths"])
    test_concepts = [Path(p).parent.name for p in gt_rel_paths]
    gt_imgs = [Image.open(PATHS.imgs / p).convert("RGB") for p in gt_rel_paths]
    oracle_embeds = np.load(PATHS.targets / "clip_vith14_test_raw.npy").astype(np.float32)
    clip_te_norm = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float32)

    recon_root = PATHS.reconstructions / "test_locked"
    recon_root.mkdir(parents=True, exist_ok=True)

    # Precompute EEG inputs & CLIP/Prior embeddings cleanly before loading SD 1.5
    eeg_k80 = _load_test_k_reps("sub-08", k=80, channel_mode="all63")
    eeg_k4 = _load_test_k_reps("sub-08", k=4, channel_mode="all63", rng=np.random.default_rng(42))
    perm_shuf = np.roll(np.arange(200), shift=73)  # Exact derangement (zero fixed points)
    eeg_shuf = eeg_k80[perm_shuf]
    rng_n = np.random.default_rng(999)
    eeg_noise = standardize_per_trial_per_channel(rng_n.normal(0.0, 1.0, size=eeg_k80.shape).astype(np.float32))

    layout_k80 = _predict_sub08_test_layout(k=80)

    # Encode via Pilot (1-sub), Unified (10-sub), Finetuned (sub-08), Ensemble u_pred, Shuffled, Noise
    pilot_ck = torch.load(PATHS.checkpoints / "brain_clip_pilot" / "sub-08_best.pt", map_location="cpu", weights_only=False)
    bb_p = BrainCLIP(**pilot_ck["model_config"]).to(device).eval(); bb_p.load_state_dict(pilot_ck["state_dict"])
    c_pilot = _predict_single_model(bb_p, nn.Identity(), eeg_k80, device)
    del bb_p

    uni_ck = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt", map_location="cpu", weights_only=False)
    bb_u = BrainCLIP(**uni_ck["model_kwargs"]).to(device).eval(); bb_u.load_state_dict(uni_ck["backbone_state_dict"])
    ads_u = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in uni_ck["subjects"]]).to(device).eval()
    ads_u.load_state_dict(uni_ck["adapters_state_dict"])
    c_uni = _predict_single_model(bb_u, ads_u[uni_ck["subjects"].index("sub-08")], eeg_k80, device)
    del bb_u, ads_u

    ft_ck = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb_f = BrainCLIP(**ft_ck["model_kwargs"]).to(device).eval(); bb_f.load_state_dict(ft_ck["backbone_state_dict"])
    ad_f = SpatiotemporalSubjectAdapter(63, 5).to(device).eval(); ad_f.load_state_dict(ft_ck["adapter_state_dict"])
    c_ft_80 = _predict_single_model(bb_f, ad_f, eeg_k80, device)
    c_ft_4 = _predict_single_model(bb_f, ad_f, eeg_k4, device)
    c_shuf = _predict_single_model(bb_f, ad_f, eeg_shuf, device)
    c_noise = _predict_single_model(bb_f, ad_f, eeg_noise, device)
    del bb_f, ad_f

    _, u_pred_200 = _predict_ensemble_5(load_config("stage_multisubject.yaml")["subjects"], "sub-08", eeg_k80, device)

    p_pilot, _ = _predict_flow_prior_from_cond(c_pilot, device, w_prior=w_prior, n_samples=n_samples_prior, seed=42)
    p_uni, _ = _predict_flow_prior_from_cond(c_uni, device, w_prior=w_prior, n_samples=n_samples_prior, seed=42)
    p_ft_80, u_flow_200 = _predict_flow_prior_from_cond(c_ft_80, device, w_prior=w_prior, n_samples=n_samples_prior, seed=42)
    p_ft_4, _ = _predict_flow_prior_from_cond(c_ft_4, device, w_prior=w_prior, n_samples=n_samples_prior, seed=142)
    p_shuf, _ = _predict_flow_prior_from_cond(c_shuf, device, w_prior=w_prior, n_samples=n_samples_prior, seed=242)
    p_noise, _ = _predict_flow_prior_from_cond(c_noise, device, w_prior=w_prior, n_samples=n_samples_prior, seed=342)
    gc.collect()
    torch.cuda.empty_cache()

    # Decode Condition 1: vae_layout_only
    cond_imgs: Dict[str, List[Image.Image]] = {}
    cond_imgs["vae_layout_only"] = _decode_vae_condition(layout_k80, recon_root, device)

    # Render Conditions 2..10 sequentially on RTX 4050
    with (PATHS.targets / "clip_vith14_norm_stats.json").open("r", encoding="utf-8") as f:
        target_mean_norm = float(json.load(f)["mean"])
    gen = DualPathwayLDMGenerator(device=device, target_mean_norm=target_mean_norm)
    seeds_200 = [1000 + i for i in range(200)]
    peak_vram_all = 0.0
    speeds: Dict[str, float] = {}

    render_specs = [
        ("raw_brain_clip_no_prior", c_ft_80, None, 1.00, "match_target"),
        ("pilot_1sub_flow_prior", p_pilot, None, 1.00, norm_mode),
        ("unified_10sub_flow_prior", p_uni, None, 1.00, norm_mode),
        ("neuroalign_locked_semantic", p_ft_80, None, 1.00, norm_mode),
        ("neuroalign_dual_sdedit", p_ft_80, layout_k80, 0.85, norm_mode),
        ("neuroalign_matched_k4", p_ft_4, None, 1.00, norm_mode),
        ("shuffled_eeg", p_shuf, None, 1.00, norm_mode),
        ("noise_eeg", p_noise, None, 1.00, norm_mode),
        ("oracle_clip", oracle_embeds, None, 1.00, "raw"),
    ]
    for cname, emb, lay, ti, nm in render_specs:
        print(f"  [Part B Render] {cname:28s} (t_init={ti:.2f}, bs={batch_size})...", flush=True)
        imgs_c, sp_c, pv_c = _render_or_load_condition(
            gen, cname, recon_root, emb, lay, ti, w_sd, ip_sc, nm, n_steps, batch_size, seeds_200
        )
        cond_imgs[cname] = imgs_c
        if pv_c > 0:
            peak_vram_all = max(peak_vram_all, pv_c)
            speeds[cname] = round(sp_c, 3)

    # Part C.1: Stratified test_subset_40 (40 images x 8 seeds + 16 CFG slider)
    min_dists_te = np.asarray(part_a["semantic_distance_test"]["min_dists_per_concept"], dtype=np.float64)
    order_q = np.argsort(min_dists_te)
    sub40_list: List[int] = []
    for qi in range(4):
        q_pool = order_q[qi * 50 : (qi + 1) * 50]
        # Stratify by u_flow inside each semantic quartile -> 10 picks spanning low..high u_flow
        q_sorted_u = q_pool[np.argsort(u_flow_200[q_pool])]
        pick_pos = np.linspace(0, len(q_sorted_u) - 1, 10, dtype=int)
        sub40_list.extend(q_sorted_u[pick_pos].tolist())
    test_subset_40 = sorted(sub40_list)

    print(f"  [Part C] 8-seed ambiguity renders on test_subset_40 (320 images)...", flush=True)
    amb_dir = recon_root / "subset40_8seeds"
    amb_dir.mkdir(parents=True, exist_ok=True)
    sub40_imgs: List[List[Image.Image]] = []
    sub40_varmaps: List[np.ndarray] = []
    u_img_pixstd_40 = np.zeros(len(test_subset_40), dtype=np.float32)

    for pos_i, te_idx in enumerate(test_subset_40):
        t_dir = amb_dir / f"test_{te_idx:03d}"
        t_dir.mkdir(parents=True, exist_ok=True)
        seed_paths = [t_dir / f"seed_{k}.png" for k in range(8)]
        if all(p.is_file() for p in seed_paths):
            ms_imgs = [Image.open(p).convert("RGB") for p in seed_paths]
            arr01 = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in ms_imgs], axis=0)
            vmap = np.mean(np.var(arr01, axis=0), axis=-1)
            pstd = float(np.mean(np.sqrt(np.clip(vmap, 0.0, None))))
        else:
            ms_imgs, vmap, pstd = gen.render_multi_seed(
                embed=p_ft_80[te_idx],
                layout_4x16=None,
                n_seeds=8,
                base_seed=5000 + te_idx * 16,
                t_init=1.00,
                guidance_scale=w_sd,
                ip_adapter_scale=ip_sc,
                norm_mode=norm_mode,
                num_inference_steps=n_steps,
                batch_size=batch_size,
            )
            for im, p in zip(ms_imgs, seed_paths):
                im.save(p, format="PNG")
        sub40_imgs.append(ms_imgs)
        sub40_varmaps.append(vmap)
        u_img_pixstd_40[pos_i] = pstd

    # CFG slider renders (w_sd in [1.5, 3.0, 5.0]) for first 16 of test_subset_40
    cfg16_indices = test_subset_40[:16]
    cfg_dir = recon_root / "cfg_slider_16"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_slider_imgs: Dict[float, List[Image.Image]] = {w_sd: [cond_imgs["neuroalign_locked_semantic"][i] for i in cfg16_indices]}
    for w_cfg in (1.5, 3.0, 5.0):
        w_dir = cfg_dir / f"w_{w_cfg:.1f}"
        w_dir.mkdir(parents=True, exist_ok=True)
        paths_w = [w_dir / f"test_{i:03d}.png" for i in cfg16_indices]
        if all(p.is_file() for p in paths_w):
            cfg_slider_imgs[w_cfg] = [Image.open(p).convert("RGB") for p in paths_w]
        else:
            ims_w, _, pv_w = gen.generate(
                embeds=p_ft_80[cfg16_indices],
                layout_4x16=None,
                t_init=1.00,
                guidance_scale=w_cfg,
                ip_adapter_scale=ip_sc,
                norm_mode=norm_mode,
                num_inference_steps=n_steps,
                batch_size=batch_size,
                seeds=[1000 + i for i in cfg16_indices],
            )
            peak_vram_all = max(peak_vram_all, pv_w)
            for im, p in zip(ims_w, paths_w):
                im.save(p, format="PNG")
            cfg_slider_imgs[w_cfg] = ims_w

    gen.close()

    # Non-Circular Evaluation of ALL 10 rungs across 200 Test Images
    print("[Part B Eval] Scoring all 10 rungs with IndependentImageEvaluator (200 images)...", flush=True)
    evaluator = IndependentImageEvaluator(device=device, batch_size=25)
    gt_feats = evaluator.cache_ground_truth("test200", gt_imgs)

    ladder_eval: Dict[str, Any] = {}
    for cname, ims in cond_imgs.items():
        ladder_eval[cname] = evaluator.evaluate(ims, gt_cache_key="test200", n_boot=1000)

    metric_specs = (
        ("pixcorr_64", False),
        ("pixcorr_425", False),
        ("ssim", False),
        ("clip_vitl14_cos", False),
        ("clip_vitl14_2way", False),
        ("inception_cos", False),
        ("inception_2way", False),
        ("alexnet2_2way", False),
        ("alexnet5_2way", False),
        ("effnet_b1_dist", True),
        ("swav_dist", True),
    )

    comparisons: Dict[str, Any] = {}
    for m_k, lower_better in metric_specs:
        m_lock = ladder_eval["neuroalign_locked_semantic"][m_k]["mean"]
        m_dual = ladder_eval["neuroalign_dual_sdedit"][m_k]["mean"]
        m_shuf = ladder_eval["shuffled_eeg"][m_k]["mean"]
        m_noise = ladder_eval["noise_eeg"][m_k]["mean"]
        m_ora = ladder_eval["oracle_clip"][m_k]["mean"]

        ps_lock = ladder_eval["neuroalign_locked_semantic"]["per_sample"][m_k]
        ps_dual = ladder_eval["neuroalign_dual_sdedit"]["per_sample"][m_k]
        ps_shuf = ladder_eval["shuffled_eeg"]["per_sample"][m_k]
        ps_noise = ladder_eval["noise_eeg"]["per_sample"][m_k]
        ps_raw = ladder_eval["raw_brain_clip_no_prior"]["per_sample"][m_k]
        ps_pilot = ladder_eval["pilot_1sub_flow_prior"]["per_sample"][m_k]

        comparisons[m_k] = {
            "lower_is_better": lower_better,
            "bag_locked_vs_shuffled": round(compute_bag(m_lock, m_shuf, m_ora), 4),
            "bag_locked_vs_noise": round(compute_bag(m_lock, m_noise, m_ora), 4),
            "bag_dual_vs_shuffled": round(compute_bag(m_dual, m_shuf, m_ora), 4),
            "p_locked_vs_shuffled": paired_wilcoxon(ps_lock, ps_shuf),
            "p_locked_vs_noise": paired_wilcoxon(ps_lock, ps_noise),
            "p_locked_vs_raw_no_prior": paired_wilcoxon(ps_lock, ps_raw),
            "p_locked_vs_pilot_1sub": paired_wilcoxon(ps_lock, ps_pilot),
            "p_dual_vs_semantic": paired_wilcoxon(ps_dual, ps_lock),
        }

    # Attach Part A semantic-quartile reconstruction accuracy cleanly
    vitl_cos_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["clip_vitl14_cos"], dtype=np.float64)
    vitl_2way_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["clip_vitl14_2way"], dtype=np.float64)
    order_te = np.argsort(min_dists_te)
    for qi in range(4):
        q_idx = order_te[qi * 50 : (qi + 1) * 50]
        part_a["semantic_distance_test"]["quartiles_k80"][qi]["vitl14_cos"] = round(float(vitl_cos_200[q_idx].mean()), 4)
        part_a["semantic_distance_test"]["quartiles_k80"][qi]["vitl14_2way"] = round(float(vitl_2way_200[q_idx].mean()), 2)
    rho_recon, p_recon = spearmanr(min_dists_te, vitl_cos_200)
    part_a["semantic_distance_test"]["spearman_rho_vitl14_cos"] = round(float(rho_recon), 4)
    part_a["semantic_distance_test"]["spearman_p_vitl14_cos"] = round(float(p_recon), 5)
    with (PATHS.metrics / "phase8_test_retrieval_biology.json").open("w", encoding="utf-8") as f:
        json.dump(part_a, f, indent=2)

    # Plot phase8_test_semantic_distance.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    qs_tbl = part_a["semantic_distance_test"]["quartiles_k80"]
    ax1.bar([q["quartile"] for q in qs_tbl], [q["top1"] for q in qs_tbl], color="#1f77b4", alpha=0.85)
    ax1.set_title(f"200-Way Retrieval by Train-Distance Quartile (rho={part_a['semantic_distance_test']['spearman_rho_top1']:.3f})")
    ax1.set_ylabel("Retrieval Top-1 (%)")
    ax1.grid(axis="y", alpha=0.25)
    ax2.bar([q["quartile"] for q in qs_tbl], [q["vitl14_2way"] for q in qs_tbl], color="#2ca02c", alpha=0.85)
    ax2.set_title(f"OpenAI ViT-L/14 2-Way Recon by Quartile (rho_cos={rho_recon:.3f})")
    ax2.set_ylabel("ViT-L/14 2-Way (%)")
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_semantic_distance.png", bbox_inches="tight")
    plt.close(fig)

    # Plot Horizontal BAG Summary Bar Chart (phase8_test_bag_summary.png)
    bag_keys = [
        ("PixCorr 64x64", "pixcorr_64"),
        ("SSIM", "ssim"),
        ("OpenAI CLIP ViT-L/14 Cos", "clip_vitl14_cos"),
        ("OpenAI CLIP ViT-L/14 2-Way", "clip_vitl14_2way"),
        ("Inception-v3 2-Way", "inception_2way"),
        ("AlexNet(2) 2-Way", "alexnet2_2way"),
        ("AlexNet(5) 2-Way", "alexnet5_2way"),
        ("EfficientNet-B1 (1 - dist)", "effnet_b1_dist"),
        (f"{evaluator.swav_name} (1 - dist)", "swav_dist"),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    y_pos = np.arange(len(bag_keys))
    vals_sem = [comparisons[k]["bag_locked_vs_shuffled"] for _, k in bag_keys]
    vals_dual = [comparisons[k]["bag_dual_vs_shuffled"] for _, k in bag_keys]
    ax.barh(y_pos - 0.18, vals_sem, height=0.35, color="#1f77b4", label="Locked Semantic (t_init=1.00)")
    ax.barh(y_pos + 0.18, vals_dual, height=0.35, color="#ff7f0e", label="Dual-Pathway SDEdit (t_init=0.85)")
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for lbl, _ in bag_keys])
    ax.invert_yaxis()
    ax.set_xlabel("Brain-Attributable Gain BAG = (Real - Shuffled) / (Oracle - Shuffled)")
    ax.set_title("Phase 8: Locked 200-Concept Test BAG Across Independent Metrics")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_bag_summary.png", bbox_inches="tight")
    plt.close(fig)

    # Part B Out: capture actual max allocated/reserved CUDA memory across run if loaded from cache
    if peak_vram_all <= 0.0 and device.type == "cuda":
        peak_vram_all = float(torch.cuda.max_memory_reserved(device) / (1024 ** 3))

    part_b_out = {
        "locked_params": locked,
        "batch_size_used": batch_size,
        "peak_vram_gb": round(peak_vram_all, 3),
        "s_per_img_by_cond": speeds,
        "swav_backbone": evaluator.swav_name,
        "rungs": ladder_eval,
        "comparisons_and_bag": comparisons,
    }
    with (PATHS.metrics / "phase8_test_reconstruction_ladder.json").open("w", encoding="utf-8") as f:
        json.dump(part_b_out, f, indent=2)

    # Part C: 8-Seed ViT-L/14 Spread, Trial-SNR vs Uncertainty Audit, & Anti-Memorization
    flat_40_imgs = [im for sub in sub40_imgs for im in sub]
    evaluator.clip_model.to(device)
    ms_feats = []
    with torch.inference_mode():
        for start in range(0, len(flat_40_imgs), 32):
            c_inp = evaluator.clip_proc(images=flat_40_imgs[start : start + 32], return_tensors="pt")["pixel_values"].to(device)
            ms_feats.append(F.normalize(evaluator.clip_model(pixel_values=c_inp).image_embeds.float(), dim=-1).cpu().numpy())
    evaluator.clip_model.to("cpu")
    torch.cuda.empty_cache()

    ms_feats_arr = np.concatenate(ms_feats, axis=0).reshape(len(test_subset_40), 8, -1)
    u_img_clip_40 = np.zeros(len(test_subset_40), dtype=np.float32)
    for i in range(len(test_subset_40)):
        zm = ms_feats_arr[i]
        zb = zm.mean(axis=0)
        zb = zb / max(float(np.linalg.norm(zb)), 1e-12)
        u_img_clip_40[i] = float(np.mean(1.0 - (zm @ zb)))

    # Per-trial EEG SNR across the 80 repetitions of test_eeg.npy (split-half correlation + 1/rep_var)
    te_mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    trial_snr_invvar = np.zeros(200, dtype=np.float32)
    trial_snr_splithalf = np.zeros(200, dtype=np.float32)
    for i in range(200):
        ep80 = np.asarray(te_mmap[i, :, :, 40:160], dtype=np.float32)  # (80, 63, 120)
        trial_snr_invvar[i] = float(1.0 / (np.var(ep80, axis=0).mean() + 1e-6))
        h1 = ep80[0::2].mean(axis=0).ravel()
        h2 = ep80[1::2].mean(axis=0).ravel()
        trial_snr_splithalf[i] = float(np.corrcoef(h1, h2)[0, 1])

    pix64_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["pixcorr_64"], dtype=np.float64)
    q25_fail_200 = (vitl_cos_200 <= np.quantile(vitl_cos_200, 0.25)).astype(np.int32)
    q25_fail_40 = (vitl_cos_200[test_subset_40] <= np.quantile(vitl_cos_200[test_subset_40], 0.25)).astype(np.int32)

    unc_snr_audit = {
        "u_pred_200": {
            "mean": round(float(u_pred_200.mean()), 4),
            "r_vs_vitl14_cos": round(float(spearmanr(u_pred_200, vitl_cos_200)[0]), 4),
            "p_vs_vitl14_cos": round(float(spearmanr(u_pred_200, vitl_cos_200)[1]), 5),
            "r_vs_snr_splithalf": round(float(spearmanr(u_pred_200, trial_snr_splithalf)[0]), 4),
            "p_vs_snr_splithalf": round(float(spearmanr(u_pred_200, trial_snr_splithalf)[1]), 5),
            "bottom25_failure_auroc": round(float(roc_auc_score(q25_fail_200, u_pred_200)), 4),
        },
        "u_flow_200": {
            "mean": round(float(u_flow_200.mean()), 4),
            "r_vs_vitl14_cos": round(float(spearmanr(u_flow_200, vitl_cos_200)[0]), 4),
            "p_vs_vitl14_cos": round(float(spearmanr(u_flow_200, vitl_cos_200)[1]), 5),
            "r_vs_pixcorr64": round(float(spearmanr(u_flow_200, pix64_200)[0]), 4),
            "r_vs_snr_splithalf": round(float(spearmanr(u_flow_200, trial_snr_splithalf)[0]), 4),
            "p_vs_snr_splithalf": round(float(spearmanr(u_flow_200, trial_snr_splithalf)[1]), 5),
            "r_vs_snr_invvar": round(float(spearmanr(u_flow_200, trial_snr_invvar)[0]), 4),
            "bottom25_failure_auroc": round(float(roc_auc_score(q25_fail_200, u_flow_200)), 4),
        },
        "u_img_clip_40": {
            "mean": round(float(u_img_clip_40.mean()), 4),
            "r_vs_vitl14_cos": round(float(spearmanr(u_img_clip_40, vitl_cos_200[test_subset_40])[0]), 4),
            "p_vs_vitl14_cos": round(float(spearmanr(u_img_clip_40, vitl_cos_200[test_subset_40])[1]), 5),
            "r_vs_snr_splithalf": round(float(spearmanr(u_img_clip_40, trial_snr_splithalf[test_subset_40])[0]), 4),
            "bottom25_failure_auroc": round(float(roc_auc_score(q25_fail_40, u_img_clip_40)), 4),
        },
        "u_img_pixstd_40": {
            "mean": round(float(u_img_pixstd_40.mean()), 4),
            "r_vs_vitl14_cos": round(float(spearmanr(u_img_pixstd_40, vitl_cos_200[test_subset_40])[0]), 4),
            "r_vs_pixcorr64": round(float(spearmanr(u_img_pixstd_40, pix64_200[test_subset_40])[0]), 4),
            "bottom25_failure_auroc": round(float(roc_auc_score(q25_fail_40, u_img_pixstd_40)), 4),
        },
    }

    # Plot phase8_test_uncertainty_snr.png
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=150)
    axes[0].scatter(trial_snr_splithalf, u_flow_200, s=16, alpha=0.65, color="#1f77b4")
    axes[0].set_title(f"EEG Split-Half SNR vs. u_flow\n(r={unc_snr_audit['u_flow_200']['r_vs_snr_splithalf']:.3f}, p={unc_snr_audit['u_flow_200']['p_vs_snr_splithalf']:.3f})")
    axes[0].set_xlabel("Per-Trial Test EEG Split-Half r (80 reps)")
    axes[0].set_ylabel("Flow Prior Dispersion u_flow")
    axes[0].grid(alpha=0.25)

    axes[1].scatter(u_flow_200, vitl_cos_200, s=16, alpha=0.65, color="#ff7f0e")
    axes[1].set_title(f"u_flow vs. Test OpenAI ViT-L/14 Cos\n(r={unc_snr_audit['u_flow_200']['r_vs_vitl14_cos']:.3f}, AUROC={unc_snr_audit['u_flow_200']['bottom25_failure_auroc']:.3f})")
    axes[1].set_xlabel("Flow Prior Dispersion u_flow")
    axes[1].set_ylabel("OpenAI ViT-L/14 Cosine")
    axes[1].grid(alpha=0.25)

    axes[2].scatter(u_img_clip_40, vitl_cos_200[test_subset_40], s=22, alpha=0.75, color="#2ca02c")
    axes[2].set_title(f"8-Seed u_img vs. ViT-L/14 Cos (N=40)\n(r={unc_snr_audit['u_img_clip_40']['r_vs_vitl14_cos']:.3f}, AUROC={unc_snr_audit['u_img_clip_40']['bottom25_failure_auroc']:.3f})")
    axes[2].set_xlabel("8-Seed Image ViT-L/14 Spread u_img")
    axes[2].set_ylabel("OpenAI ViT-L/14 Cosine")
    axes[2].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_uncertainty_snr.png", bbox_inches="tight")
    plt.close(fig)

    # Part C.3: Anti-Memorization Nearest-Training-Neighbor Audit (14,540 train images in OpenAI ViT-L/14 + PixCorr64)
    print("[Part C] Running Anti-Memorization Nearest-Training-Neighbor Audit (14,540 train imgs)...", flush=True)
    tr_cache_path = recon_root / "train14540_vitl14_pix64_cache.npz"
    tr_rel_paths = list(splits["train"]["image_paths"])
    if tr_cache_path.is_file():
        tr_c = np.load(tr_cache_path, allow_pickle=False)
        tr_vitl = tr_c["vitl14"].astype(np.float32)
        tr_pix64_u8 = tr_c["pix64_u8"]
    else:
        evaluator.clip_model.to(device)
        tr_vitl_list = []
        tr_pix64_u8 = np.empty((len(tr_rel_paths), 64, 64, 3), dtype=np.uint8)
        with torch.inference_mode():
            for start in range(0, len(tr_rel_paths), 128):
                chunk_paths = tr_rel_paths[start : start + 128]
                pil_c = [Image.open(PATHS.imgs / rel).convert("RGB") for rel in chunk_paths]
                for j, im in enumerate(pil_c):
                    tr_pix64_u8[start + j] = np.asarray(im.resize((64, 64), Image.BICUBIC), dtype=np.uint8)
                c_inp = evaluator.clip_proc(images=pil_c, return_tensors="pt")["pixel_values"].to(device)
                tr_vitl_list.append(F.normalize(evaluator.clip_model(pixel_values=c_inp).image_embeds.float(), dim=-1).cpu().numpy())
        evaluator.clip_model.to("cpu")
        torch.cuda.empty_cache()
        tr_vitl = np.concatenate(tr_vitl_list, axis=0).astype(np.float32)
        np.savez_compressed(tr_cache_path, vitl14=tr_vitl.astype(np.float16), pix64_u8=tr_pix64_u8)

    # Extract ViT-L/14 + 64x64 for the 200 locked semantic reconstructions
    lock_imgs = cond_imgs["neuroalign_locked_semantic"]
    lock_feats = evaluator.extract_features(lock_imgs)
    rec_vitl = lock_feats["clip_vitl14"].astype(np.float32)
    rec_pix64 = lock_feats["pix64"]  # (200, 64, 64, 3) float32 [0,1]

    # Nearest train neighbor in OpenAI ViT-L/14
    sims_rec_tr = rec_vitl @ tr_vitl.T  # (200, 14540)
    nn_vitl_idx = np.argmax(sims_rec_tr, axis=1)
    nn_vitl_cos = np.max(sims_rec_tr, axis=1)

    # Nearest train neighbor in PixCorr64
    rec_flat = rec_pix64.reshape(200, -1).astype(np.float32)
    rec_flat = rec_flat - rec_flat.mean(axis=1, keepdims=True)
    rec_flat = rec_flat / np.clip(np.linalg.norm(rec_flat, axis=1, keepdims=True), 1e-12, None)

    tr_flat = tr_pix64_u8.reshape(len(tr_pix64_u8), -1).astype(np.float32) / 255.0
    tr_flat = tr_flat - tr_flat.mean(axis=1, keepdims=True)
    tr_flat = tr_flat / np.clip(np.linalg.norm(tr_flat, axis=1, keepdims=True), 1e-12, None)

    pixcorr_mat = rec_flat @ tr_flat.T
    nn_pix_idx = np.argmax(pixcorr_mat, axis=1)
    nn_pix_val = np.max(pixcorr_mat, axis=1)
    true_pix_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["pixcorr_64"], dtype=np.float32)

    memorization_audit = {
        "mean_cos_recon_vs_true_test": round(float(vitl_cos_200.mean()), 4),
        "mean_cos_recon_vs_nearest_train": round(float(nn_vitl_cos.mean()), 4),
        "mean_pixcorr_recon_vs_true_test": round(float(true_pix_200.mean()), 4),
        "mean_pixcorr_recon_vs_nearest_train": round(float(nn_pix_val.mean()), 4),
        "max_pixcorr_nearest_train": round(float(nn_pix_val.max()), 4),
        "n_copies_pixcorr_gt_075": int(np.sum(nn_pix_val > 0.75)),
    }

    # Plot phase8_test_memorization_check.png (6 top test hits: GT Test | Recon | Nearest Train (ViT-L) | Nearest Train (Pix))
    top_mem_idx = np.argsort(-vitl_cos_200)[:6]
    fig, axes = plt.subplots(6, 4, figsize=(10.5, 15.0), dpi=150)
    m_titles = ["Unseen Test GT", "Locked Recon", "Nearest Train (ViT-L/14)", "Nearest Train (PixCorr64)"]
    for r_i, si in enumerate(top_mem_idx):
        nn_v_im = Image.open(PATHS.imgs / tr_rel_paths[int(nn_vitl_idx[si])]).convert("RGB")
        nn_p_im = Image.open(PATHS.imgs / tr_rel_paths[int(nn_pix_idx[si])]).convert("RGB")
        row_ms = [gt_imgs[si], lock_imgs[si], nn_v_im, nn_p_im]
        badges = [
            test_concepts[si],
            f"test_cos={vitl_cos_200[si]:.2f}",
            f"nn_cos={nn_vitl_cos[si]:.2f}",
            f"nn_pix={nn_pix_val[si]:.2f}",
        ]
        for c_i, (im_o, btxt) in enumerate(zip(row_ms, badges)):
            axes[r_i, c_i].imshow(im_o.resize((256, 256)))
            axes[r_i, c_i].axis("off")
            axes[r_i, c_i].text(4, 244, btxt, color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.68, pad=2))
            if r_i == 0:
                axes[r_i, c_i].set_title(m_titles[c_i], fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_memorization_check.png", bbox_inches="tight")
    plt.close(fig)

    # Publication Hero Grid (8 top + 2 honest failures x 7 columns)
    order_200 = np.argsort(-vitl_cos_200)
    hero_idx = np.concatenate([order_200[:8], order_200[-2:]])
    hero_cols = [
        ("Unseen Test GT", gt_imgs),
        ("Oracle CLIP", cond_imgs["oracle_clip"]),
        ("Layout VAE", cond_imgs["vae_layout_only"]),
        ("No-Prior LDM", cond_imgs["raw_brain_clip_no_prior"]),
        ("NeuroAlign Semantic (t=1.0)", cond_imgs["neuroalign_locked_semantic"]),
        ("Dual-Pathway (t=0.85)", cond_imgs["neuroalign_dual_sdedit"]),
        ("Shuffled Control", cond_imgs["shuffled_eeg"]),
    ]
    fig, axes = plt.subplots(10, 7, figsize=(17.5, 24.5), dpi=150)
    for r_i, s_i in enumerate(hero_idx):
        si = int(s_i)
        lbl = f"{test_concepts[si]}\n({'Hit' if r_i < 8 else 'Fail'} | cos={vitl_cos_200[si]:.2f})"
        for c_i, (ctitle, ilist) in enumerate(hero_cols):
            axes[r_i, c_i].imshow(ilist[si].resize((256, 256)))
            axes[r_i, c_i].axis("off")
            if r_i == 0:
                axes[r_i, c_i].set_title(ctitle, fontsize=9.5, fontweight="bold")
            if c_i == 0:
                axes[r_i, c_i].text(4, 242, lbl, color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.68, pad=2))
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_hero_grid.png", bbox_inches="tight")
    plt.close(fig)

    # Publication Ambiguity Panel (3 confident + 3 ambiguous from test_subset_40)
    ord_40 = np.argsort(u_img_clip_40)
    amb_pick = np.concatenate([ord_40[:3], ord_40[-3:]])
    fig, axes = plt.subplots(6, 6, figsize=(15.5, 15.5), dpi=150)
    amb_titles = ["Unseen Test GT", "Seed 1", "Seed 2", "Seed 3", "8-Seed Mean", "Ambiguity Heatmap"]
    for r_i, p40 in enumerate(amb_pick):
        pi = int(p40)
        ti = test_subset_40[pi]
        ms = sub40_imgs[pi]
        mean_arr = np.clip(np.mean([np.asarray(im.resize((256, 256)), dtype=np.float32) / 255.0 for im in ms], axis=0), 0.0, 1.0)
        axes[r_i, 0].imshow(gt_imgs[ti].resize((256, 256)))
        axes[r_i, 0].text(4, 240, f"{test_concepts[ti]}\n({'Confident' if r_i < 3 else 'Ambiguous'})", color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.68, pad=2))
        for k_s in range(3):
            axes[r_i, 1 + k_s].imshow(ms[k_s].resize((256, 256)))
        axes[r_i, 4].imshow(mean_arr)
        axes[r_i, 5].imshow(sub40_varmaps[pi], cmap="inferno")
        axes[r_i, 5].text(
            12, 490,
            f"u_flow={u_flow_200[ti]:.3f} | u_img={u_img_clip_40[pi]:.3f} | r_snr={trial_snr_splithalf[ti]:.2f}",
            color="white", fontsize=7, bbox=dict(facecolor="black", alpha=0.72, pad=2),
        )
        for c_i in range(6):
            axes[r_i, c_i].axis("off")
            if r_i == 0:
                axes[r_i, c_i].set_title(amb_titles[c_i], fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase8_test_ambiguity_maps.png", bbox_inches="tight")
    plt.close(fig)

    part_c_out = {
        "test_subset_40_indices": test_subset_40,
        "cfg_slider_16_indices": cfg16_indices,
        "uncertainty_and_snr": unc_snr_audit,
        "anti_memorization": memorization_audit,
        "u_img_clip_40": u_img_clip_40.tolist(),
        "u_img_pixstd_40": u_img_pixstd_40.tolist(),
        "u_flow_200": u_flow_200.tolist(),
        "u_pred_200": u_pred_200.tolist(),
        "trial_snr_splithalf_200": trial_snr_splithalf.tolist(),
        "nn_vitl_idx_200": nn_vitl_idx.tolist(),
        "nn_vitl_cos_200": nn_vitl_cos.tolist(),
        "nn_pix_val_200": nn_pix_val.tolist(),
    }
    with (PATHS.metrics / "phase8_test_uncertainty_memorization.json").open("w", encoding="utf-8") as f:
        json.dump(part_c_out, f, indent=2)

    # Part D Cache: Populate outputs/demo_cache/ with 32 curated unseen test trials (< 35 MB)
    _populate_demo_cache(
        test_subset_40=test_subset_40,
        cfg16_indices=cfg16_indices,
        test_concepts=test_concepts,
        gt_imgs=gt_imgs,
        cond_imgs=cond_imgs,
        sub40_imgs=sub40_imgs,
        sub40_varmaps=sub40_varmaps,
        cfg_slider_imgs=cfg_slider_imgs,
        tr_rel_paths=tr_rel_paths,
        nn_vitl_idx=nn_vitl_idx,
        nn_vitl_cos=nn_vitl_cos,
        ladder_eval=ladder_eval,
        u_flow_200=u_flow_200,
        u_img_clip_40=u_img_clip_40,
        trial_snr_splithalf=trial_snr_splithalf,
        clip_te_norm=clip_te_norm,
        device=device,
    )

    return part_b_out, part_c_out


@torch.inference_mode()
def _populate_demo_cache(
    test_subset_40: List[int],
    cfg16_indices: List[int],
    test_concepts: List[str],
    gt_imgs: List[Image.Image],
    cond_imgs: Dict[str, List[Image.Image]],
    sub40_imgs: List[List[Image.Image]],
    sub40_varmaps: List[np.ndarray],
    cfg_slider_imgs: Dict[float, List[Image.Image]],
    tr_rel_paths: List[str],
    nn_vitl_idx: np.ndarray,
    nn_vitl_cos: np.ndarray,
    ladder_eval: Dict[str, Any],
    u_flow_200: np.ndarray,
    u_img_clip_40: np.ndarray,
    trial_snr_splithalf: np.ndarray,
    clip_te_norm: np.ndarray,
    device: torch.device,
) -> None:
    """Export 32 curated unseen test trials + precomputed ERPs, top-5 retrievals, & WebP galleries."""
    print("[Part D] Populating offline outputs/demo_cache/ (32 curated test trials)...", flush=True)
    demo_dir = PATHS.demo_cache
    trials_dir = demo_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    # First 16 (with full CFG slider) + 16 spanning hits/failures/high-u from remaining 24 of subset_40
    curated_pos40 = list(range(16)) + list(range(16, 40, 2))[:16]
    if len(curated_pos40) < 32:
        curated_pos40 = list(range(32))
    curated_te_idx = [test_subset_40[p] for p in curated_pos40]

    with (PATHS.processed / "sub-08" / "ch_names.json").open("r", encoding="utf-8") as f:
        ch_names = json.load(f)
    vis17_idx = [ch_names.index(c) for c in VISUAL_17_CHS]
    post5_idx = [ch_names.index(c) for c in ("O1", "Oz", "O2", "PO7", "PO8")]

    # Compute k=1,4,16,80 Top-5 retrieval rankings & ERPs cleanly
    ft_ck = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb = BrainCLIP(**ft_ck["model_kwargs"]).to(device).eval(); bb.load_state_dict(ft_ck["backbone_state_dict"])
    ad = SpatiotemporalSubjectAdapter(63, 5).to(device).eval(); ad.load_state_dict(ft_ck["adapter_state_dict"])

    top5_by_k: Dict[str, np.ndarray] = {}
    top5_scores_by_k: Dict[str, np.ndarray] = {}
    for k in (1, 4, 16, 80):
        ek = _load_test_k_reps("sub-08", k=k, channel_mode="all63", rng=(np.random.default_rng(42) if k < 80 else None))
        pk = _predict_single_model(bb, ad, ek, device)
        sims = pk @ clip_te_norm.T  # (200, 200)
        idx_s = np.argsort(-sims, axis=1)[:, :5]
        scr_s = np.take_along_axis(sims, idx_s, axis=1)
        top5_by_k[f"k{k}"] = idx_s
        top5_scores_by_k[f"k{k}"] = scr_s.astype(np.float32)

    # Full -200..800 ms posterior ERP + channel amplitude for topomap
    te_mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    erp_32 = np.mean(te_mmap[np.asarray(curated_te_idx)], axis=1, dtype=np.float32)  # (32, 63, 200)
    erp_post5_32 = erp_32[:, post5_idx, :].mean(axis=1)  # (32, 200)
    topo_170ms_32 = erp_32[:, :, 74]  # t = 170ms (sample index (0.17+0.20)*200 = 74)

    # Reliability tier from u_flow & u_img
    q33_u, q66_u = float(np.quantile(u_img_clip_40, 0.33)), float(np.quantile(u_img_clip_40, 0.66))

    vitl_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["clip_vitl14_cos"], dtype=np.float32)
    pix_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["pixcorr_64"], dtype=np.float32)
    ssim_200 = np.asarray(ladder_eval["neuroalign_locked_semantic"]["per_sample"]["ssim"], dtype=np.float32)

    cfg16_map = {te_i: idx_c for idx_c, te_i in enumerate(cfg16_indices)}
    index_rows = []
    for loc_i, (p40, ti) in enumerate(zip(curated_pos40, curated_te_idx)):
        folder = f"trial_{ti:03d}_{test_concepts[ti]}"
        tdir = trials_dir / folder
        tdir.mkdir(parents=True, exist_ok=True)

        # Save core pathway images (256x256 WebP)
        im_map = {
            "gt": gt_imgs[ti],
            "oracle": cond_imgs["oracle_clip"][ti],
            "layout_vae": cond_imgs["vae_layout_only"][ti],
            "no_prior": cond_imgs["raw_brain_clip_no_prior"][ti],
            "locked_t1.0": cond_imgs["neuroalign_locked_semantic"][ti],
            "dual_t0.85": cond_imgs["neuroalign_dual_sdedit"][ti],
            "shuffled": cond_imgs["shuffled_eeg"][ti],
            "noise": cond_imgs["noise_eeg"][ti],
            "nearest_train": Image.open(PATHS.imgs / tr_rel_paths[int(nn_vitl_idx[ti])]).convert("RGB"),
        }
        for k_s in range(4):
            im_map[f"seed_{k_s}"] = sub40_imgs[p40][k_s]
        if ti in cfg16_map:
            c16_i = cfg16_map[ti]
            for w_cfg, w_list in cfg_slider_imgs.items():
                im_map[f"cfg_w{w_cfg:.1f}"] = w_list[c16_i]

        for im_key, im_obj in im_map.items():
            im_obj.resize((256, 256), Image.BICUBIC).save(tdir / f"{im_key}.webp", format="WEBP", quality=85)

        hm = sub40_varmaps[p40]
        hm = hm / max(float(hm.max()), 1e-8)
        hm_rgb = (plt.get_cmap("inferno")(hm)[:, :, :3] * 255.0).round().astype(np.uint8)
        Image.fromarray(hm_rgb).resize((256, 256), Image.BICUBIC).save(tdir / "ambiguity_heatmap.webp", format="WEBP", quality=85)

        u_im_v = float(u_img_clip_40[p40])
        tier = "High Confidence" if u_im_v <= q33_u else ("Moderate" if u_im_v <= q66_u else "Low Confidence")

        # Category filter tag
        cat_tags = []
        if vitl_200[ti] >= float(np.quantile(vitl_200, 0.70)):
            cat_tags.append("Showcase Hits")
        if vitl_200[ti] <= float(np.quantile(vitl_200, 0.25)):
            cat_tags.append("Honest Failures")
        if tier == "Low Confidence":
            cat_tags.append("High Uncertainty")

        index_rows.append({
            "local_idx": loc_i,
            "test_idx": int(ti),
            "concept": test_concepts[ti],
            "folder": folder,
            "has_cfg_slider": bool(ti in cfg16_map),
            "tags": cat_tags,
            "reliability_tier": tier,
            "u_flow": round(float(u_flow_200[ti]), 4),
            "u_img": round(u_im_v, 4),
            "snr_splithalf": round(float(trial_snr_splithalf[ti]), 3),
            "vitl14_cos": round(float(vitl_200[ti]), 4),
            "pixcorr64": round(float(pix_200[ti]), 4),
            "ssim": round(float(ssim_200[ti]), 4),
            "nearest_train_cos": round(float(nn_vitl_cos[ti]), 4),
            "top5_concepts_by_k": {
                k_lbl: [
                    {"concept": test_concepts[int(c_i)], "score": round(float(sc_v), 4)}
                    for c_i, sc_v in zip(top5_by_k[k_lbl][ti], top5_scores_by_k[k_lbl][ti])
                ]
                for k_lbl in ("k1", "k4", "k16", "k80")
            },
        })

    np.savez_compressed(
        demo_dir / "demo_metadata.npz",
        curated_te_idx=np.asarray(curated_te_idx, dtype=np.int64),
        erp_post5_32=erp_post5_32.astype(np.float32),
        topo_170ms_32=topo_170ms_32.astype(np.float32),
        ch_names=np.asarray(ch_names),
        times_ms=np.linspace(-200.0, 795.0, 200, dtype=np.float32),
    )
    with (demo_dir / "demo_index.json").open("w", encoding="utf-8") as f:
        json.dump({"n_trials": len(index_rows), "trials": index_rows}, f, indent=2)
    del bb, ad
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Locked 200-Concept Final Test Evaluation.")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 8 test evaluation.")

    # Pre-unlock SHA-256 verification
    pre_sha = _sha256_file(PATHS.processed / "sub-08" / "test_eeg.npy")
    if pre_sha != LOCKED_SUB08_TEST_SHA256:
        raise RuntimeError(f"Pre-unlock SHA-256 mismatch: {pre_sha} != {LOCKED_SUB08_TEST_SHA256}")

    part_a = run_part_a_retrieval_and_biology(device)
    part_b, part_c = run_part_b_and_c(part_a, batch_size=int(args.batch_size), device=device)

    post_sha = _sha256_file(PATHS.processed / "sub-08" / "test_eeg.npy")
    assert post_sha == LOCKED_SUB08_TEST_SHA256
    print(f"\n[Phase 8 Complete] Post-eval test_eeg.npy SHA-256 verified intact: {post_sha}", flush=True)


if __name__ == "__main__":
    main()
