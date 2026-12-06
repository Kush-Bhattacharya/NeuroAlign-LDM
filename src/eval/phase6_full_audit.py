"""Phase 6 Full Theoretical Audit (Gate D - val_eeg.npy ONLY) & Zero-GPU Portable Bundle."""

import argparse
import base64
import gc
import json
import math
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.bench_sd15 import (
    IP_ADAPTER_REPO,
    IP_ADAPTER_WEIGHTS,
    SD15_REPO,
    _patch_batched_ip_adapter_embeds,
    _run_batched_generation,
)
from src.eval.metrics import compute_batch_pixcorr_ssim
from src.eval.pilot_full_audit import (
    _bootstrap_nway_ci,
    _build_val_concept_groups,
    _l2_normalize,
    _nway_retrieval,
    _sha256_file,
)
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.train.train_flow_prior import compute_frechet_clip_distance
from src.train.train_multisubject import preload_val_tensors_all_subjects
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

LOCKED_SUB08_TEST_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


def _eff_rank(mat: np.ndarray) -> Tuple[float, np.ndarray]:
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    p_sv = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    entropy = -float(np.sum(p_sv * np.log(np.clip(p_sv, 1e-12, None))))
    return float(np.exp(entropy)), s


@torch.inference_mode()
def _encode_sub_eeg(
    bb: BrainCLIP,
    ad: nn.Module,
    arr: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    bb.eval()
    ad.eval()
    preds = []
    for start in range(0, len(arr), 512):
        xb = torch.from_numpy(arr[start : start + 512]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds.append(F.normalize(bb(ad(xb)).float(), dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.inference_mode()
def _run_prior_on_cond(
    prior: RectifiedFlowPrior,
    cond_np: np.ndarray,
    steps: int,
    solver: str,
    w_prior: float,
    n_samples: int,
    seed: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    prior.eval()
    mean_list, all_list, u_list = [], [], []
    bs = 512 if n_samples == 1 else 256
    for start in range(0, len(cond_np), bs):
        cb = torch.from_numpy(cond_np[start : start + bs]).to(device)
        zm, za, uf = prior.sample_trajectories(
            c_eeg=cb,
            steps=steps,
            solver=solver,
            guidance_scale=w_prior,
            n_samples=n_samples,
            seed=seed + start,
        )
        mean_list.append(zm.cpu().numpy())
        all_list.append(za.cpu().numpy())
        u_list.append(uf.cpu().numpy())
    return (
        np.concatenate(mean_list, axis=0),
        np.concatenate(all_list, axis=0),
        np.concatenate(u_list, axis=0),
    )


def _norm_summary(arr: np.ndarray) -> Dict[str, float]:
    n = np.linalg.norm(arr.astype(np.float64), axis=-1)
    return {
        "mean": round(float(np.mean(n)), 4),
        "std": round(float(np.std(n)), 4),
        "min": round(float(np.min(n)), 4),
        "max": round(float(np.max(n)), 4),
    }


def _compute_phase5_u_pred_sub08(val_k4_08: np.ndarray, device: torch.device) -> np.ndarray:
    """Compute Phase 5 5-member ensemble predictive disagreement on sub-08 val k=4."""
    preds_m = []
    for i in range(5):
        ck = torch.load(
            PATHS.checkpoints / "brain_clip_ensemble" / f"member_{i}.pt",
            map_location="cpu",
            weights_only=False,
        )
        s_idx = ck["subjects"].index("sub-08")
        bb = BrainCLIP(**ck["model_kwargs"]).to(device).eval()
        bb.load_state_dict(ck["backbone_state_dict"])
        ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in ck["subjects"]]).to(device).eval()
        ads.load_state_dict(ck["adapters_state_dict"])
        preds_m.append(_encode_sub_eeg(bb, ads[s_idx], val_k4_08, device))
        del bb, ads
    stack_m = np.stack(preds_m, axis=0)
    z_ens = _l2_normalize(stack_m.mean(axis=0))
    return np.mean(1.0 - np.sum(stack_m * z_ens[None, :, :], axis=-1), axis=0)


def _run_check6_sd15_visual_smoke(
    sample_indices: np.ndarray,
    splits: Dict[str, Any],
    clip_val_raw: np.ndarray,
    sub08_raw_k4: np.ndarray,
    sub08_prior_k4: np.ndarray,
    fig_path: Path,
) -> Dict[str, Any]:
    """Generate 6 representative val images with GPU-resident SD 1.5 + IP-Adapter (<= 5.0 GB VRAM)."""
    gt_imgs = [
        Image.open(PATHS.imgs / splits["val"]["image_paths"][int(idx)]).convert("RGB")
        for idx in sample_indices
    ]
    oracle_embeds = clip_val_raw[sample_indices].astype(np.float32)
    raw_scaled_embeds = (_l2_normalize(sub08_raw_k4[sample_indices]) * 22.20002555847168).astype(np.float32)
    flow_prior_embeds = sub08_prior_k4[sample_indices].astype(np.float32)

    scheduler = DDIMScheduler.from_pretrained(SD15_REPO, subfolder="scheduler")
    pipe = StableDiffusionPipeline.from_pretrained(
        SD15_REPO,
        scheduler=scheduler,
        dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO,
        subfolder="models",
        weight_name=IP_ADAPTER_WEIGHTS,
        image_encoder_folder=None,
    )
    _patch_batched_ip_adapter_embeds(pipe)
    pipe.vae.enable_slicing()
    pipe.to("cuda")

    with torch.inference_mode():
        base_prompt, base_neg = pipe.encode_prompt(
            prompt="",
            device="cuda",
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt="",
        )
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)

    imgs_oracle, s_ora, v_ora = _run_batched_generation(
        pipe, oracle_embeds, base_prompt, base_neg, batch_size=2, num_inference_steps=25, guidance_scale=5.0
    )
    imgs_raw, s_raw, v_raw = _run_batched_generation(
        pipe, raw_scaled_embeds, base_prompt, base_neg, batch_size=2, num_inference_steps=25, guidance_scale=5.0
    )
    imgs_prior, s_pri, v_pri = _run_batched_generation(
        pipe, flow_prior_embeds, base_prompt, base_neg, batch_size=2, num_inference_steps=25, guidance_scale=5.0
    )
    peak_vram_gb = max(v_ora, v_raw, v_pri)

    # Render 4-column visual panel: Ground Truth | Oracle CLIP | Raw Brain-CLIP (*22.2) | Brain-CLIP + Flow Prior.
    n = len(sample_indices)
    col_titles = [
        "Ground Truth",
        "Oracle CLIP (GT)",
        "Raw Brain-CLIP (*22.2)",
        "Brain-CLIP + Flow Prior",
    ]
    fig, axes = plt.subplots(n, 4, figsize=(11.5, 2.75 * n), dpi=150)
    for r in range(n):
        concept = Path(splits["val"]["image_paths"][int(sample_indices[r])]).parent.name
        row_imgs = [gt_imgs[r], imgs_oracle[r], imgs_raw[r], imgs_prior[r]]
        for c_i, im in enumerate(row_imgs):
            axes[r, c_i].imshow(im.resize((256, 256)))
            axes[r, c_i].axis("off")
            if r == 0:
                axes[r, c_i].set_title(col_titles[c_i], fontsize=10, fontweight="bold")
            if c_i == 0:
                axes[r, c_i].text(
                    4, 244, concept, color="white", fontsize=8,
                    bbox=dict(facecolor="black", alpha=0.65, pad=2),
                )

    plt.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    # Compute pixel/structural sanity stats (64x64) across the 6 val samples.
    def _to_np64(pil_list: List[Image.Image]) -> np.ndarray:
        return np.stack([np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0 for im in pil_list], axis=0)

    gt64 = _to_np64(gt_imgs)
    pix_ora, ssim_ora = compute_batch_pixcorr_ssim(_to_np64(imgs_oracle), gt64)
    pix_raw, ssim_raw = compute_batch_pixcorr_ssim(_to_np64(imgs_raw), gt64)
    pix_pri, ssim_pri = compute_batch_pixcorr_ssim(_to_np64(imgs_prior), gt64)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "sample_indices": sample_indices.tolist(),
        "concepts": [Path(splits["val"]["image_paths"][int(i)]).parent.name for i in sample_indices],
        "peak_vram_gb": round(peak_vram_gb, 3),
        "within_5gb_vram": bool(peak_vram_gb <= 5.0),
        "s_per_img": round((s_ora + s_raw + s_pri) / 3.0, 3),
        "cosine_vs_gt_6": {
            "raw_brain_clip": round(float(np.mean(np.sum(_l2_normalize(raw_scaled_embeds) * _l2_normalize(oracle_embeds), axis=1))), 4),
            "flow_prior": round(float(np.mean(np.sum(_l2_normalize(flow_prior_embeds) * _l2_normalize(oracle_embeds), axis=1))), 4),
        },
        "pixcorr_ssim_64": {
            "oracle": {"pixcorr": round(pix_ora, 4), "ssim": round(ssim_ora, 4)},
            "raw_brain_clip": {"pixcorr": round(pix_raw, 4), "ssim": round(ssim_raw, 4)},
            "flow_prior": {"pixcorr": round(pix_pri, 4), "ssim": round(ssim_pri, 4)},
        },
    }


def _export_portable_bundle(
    bundle_dir: Path,
    subjects: List[str],
    splits: Dict[str, Any],
    clip_val_raw: np.ndarray,
    clip_val_norm: np.ndarray,
    val_k4_08_raw_eeg: np.ndarray,
    val_k1_08_raw_eeg: np.ndarray,
    sub08_uni_raw_k4: np.ndarray,
    sub08_prior_1s_k4: np.ndarray,
    sub08_prior_8s_k4: np.ndarray,
    u_flow_k4: np.ndarray,
    prior_ckpt: Dict[str, Any],
) -> Dict[str, Any]:
    """Package portable CPU models, sample_val_pack_phase6.npz, and run_cpu_demo_phase6.py."""
    portable_dir = bundle_dir / "portable_cpu_models"
    portable_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = bundle_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Copy self-contained CPU checkpoints.
    for src, dst_name in (
        (PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt", "flow_prior_best.pt"),
        (PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt", "unified_best.pt"),
        (PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", "sub-08_finetuned.pt"),
    ):
        ck = torch.load(src, map_location="cpu", weights_only=False)
        torch.save(ck, portable_dir / dst_name)

    # Copy Phase 6 learning curves into bundle/figures
    lc_src = PATHS.figures / "phase6_flow_prior_learning_curves.png"
    if lc_src.exists():
        shutil.copy2(lc_src, fig_dir / "phase6_flow_prior_learning_curves.png")

    # Build 20 representative sub-08 val trials + 200-concept val gallery in sample_val_pack_phase6.npz.
    val_groups, concept_names = _build_val_concept_groups(splits)
    rng = np.random.default_rng(42)
    sample_20_idx = np.array([int(grp[0]) for grp in val_groups[::10][:20]], dtype=np.int64)
    gallery_200_idx = np.array([int(grp[0]) for grp in val_groups], dtype=np.int64)
    _ = rng

    pack_path = bundle_dir / "sample_val_pack_phase6.npz"
    np.savez_compressed(
        pack_path,
        sample_indices=sample_20_idx,
        sample_concepts=np.asarray([Path(splits["val"]["image_paths"][int(i)]).parent.name for i in sample_20_idx]),
        sub08_eeg_k4_20=val_k4_08_raw_eeg[sample_20_idx].astype(np.float16),
        sub08_eeg_k1_20=val_k1_08_raw_eeg[sample_20_idx].astype(np.float16),
        gallery_200_idx=gallery_200_idx,
        gallery_200_concepts=np.asarray(concept_names),
        gallery_200_clip_norm=clip_val_norm[gallery_200_idx].astype(np.float16),
        gallery_200_clip_raw=clip_val_raw[gallery_200_idx].astype(np.float16),
        precomp_raw_200=sub08_uni_raw_k4[gallery_200_idx].astype(np.float16),
        precomp_prior_1s_200=sub08_prior_1s_k4[gallery_200_idx].astype(np.float16),
        precomp_prior_8s_200=sub08_prior_8s_k4[gallery_200_idx].astype(np.float16),
        precomp_u_flow_200=u_flow_k4[gallery_200_idx].astype(np.float32),
    )

    demo_script = bundle_dir / "run_cpu_demo_phase6.py"
    demo_script.write_text(
        '''"""Standalone Zero-GPU CPU Presentation Demo for Phase 6 Rectified Flow Prior."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior


def main() -> None:
    t0 = time.perf_counter()
    bundle = Path(__file__).resolve().parent
    models_dir = bundle / "portable_cpu_models"
    pack = np.load(bundle / "sample_val_pack_phase6.npz", allow_pickle=False)

    uni_ckpt = torch.load(models_dir / "unified_best.pt", map_location="cpu", weights_only=False)
    prior_ckpt = torch.load(models_dir / "flow_prior_best.pt", map_location="cpu", weights_only=False)

    bb = BrainCLIP(**uni_ckpt["model_kwargs"]).eval()
    bb.load_state_dict(uni_ckpt["backbone_state_dict"])
    ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in uni_ckpt["subjects"]]).eval()
    ads.load_state_dict(uni_ckpt["adapters_state_dict"])
    sub08_idx = uni_ckpt["subjects"].index("sub-08")

    prior = RectifiedFlowPrior(**prior_ckpt["model_config"]).eval()
    prior.load_state_dict(prior_ckpt["state_dict"])
    inf_cfg = prior_ckpt["locked_inference"]

    x20 = torch.from_numpy(pack["sub08_eeg_k4_20"].astype(np.float32))
    gallery_norm = pack["gallery_200_clip_norm"].astype(np.float32)
    sample_positions = pack["sample_indices"]
    gallery_indices = pack["gallery_200_idx"]
    # Map each of the 20 samples into its exact concept row inside gallery_200
    pos_map = {int(g): i for i, g in enumerate(gallery_indices)}
    gt_rows = np.array([pos_map[int(s)] for s in sample_positions], dtype=np.int64)

    with torch.no_grad():
        c_eeg = F.normalize(bb(ads[sub08_idx](x20)).float(), dim=-1)
        z_1s, _, _ = prior.sample_trajectories(
            c_eeg,
            steps=int(inf_cfg["ode_steps"]),
            solver=str(inf_cfg["solver"]),
            guidance_scale=float(inf_cfg["w_prior"]),
            n_samples=1,
            seed=42,
        )
        z_8s, _, u_flow = prior.sample_trajectories(
            c_eeg,
            steps=int(inf_cfg["ode_steps"]),
            solver=str(inf_cfg["solver"]),
            guidance_scale=float(inf_cfg["w_prior"]),
            n_samples=8,
            seed=42,
        )

    def _top1_top5(z_arr: np.ndarray) -> tuple[float, float]:
        z_u = z_arr / np.clip(np.linalg.norm(z_arr, axis=-1, keepdims=True), 1e-12, None)
        sims = z_u @ gallery_norm.T
        ranks = np.argsort(-sims, axis=1)
        t1 = float(np.mean(ranks[:, 0] == gt_rows) * 100.0)
        t5 = float(np.mean([gt_rows[i] in ranks[i, :5] for i in range(len(gt_rows))]) * 100.0)
        return t1, t5

    raw_t1, raw_t5 = _top1_top5(c_eeg.numpy())
    p1_t1, p1_t5 = _top1_top5(z_1s.numpy())
    p8_t1, p8_t5 = _top1_top5(z_8s.numpy())

    # Full 200-way retrieval from precomputed 200-concept val gallery inside the NPZ pack
    g_raw = pack["precomp_raw_200"].astype(np.float32)
    g_p1 = pack["precomp_prior_1s_200"].astype(np.float32)
    g_p8 = pack["precomp_prior_8s_200"].astype(np.float32)

    def _full200(z_arr: np.ndarray) -> float:
        z_u = z_arr / np.clip(np.linalg.norm(z_arr, axis=-1, keepdims=True), 1e-12, None)
        sims = z_u @ gallery_norm.T
        return float(np.mean(np.argmax(sims, axis=1) == np.arange(len(gallery_norm))) * 100.0)

    elapsed = time.perf_counter() - t0
    out = {
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_latency_sec": round(elapsed, 3),
        "n_live_eeg_samples": int(len(x20)),
        "ode_settings": inf_cfg,
        "live_20_in_200_gallery": {
            "raw_top1_pct": round(raw_t1, 2),
            "prior_1s_top1_pct": round(p1_t1, 2),
            "prior_8s_top1_pct": round(p8_t1, 2),
            "prior_8s_top5_pct": round(p8_t5, 2),
        },
        "precomp_200way_val": {
            "raw_top1_pct": round(_full200(g_raw), 2),
            "prior_1s_top1_pct": round(_full200(g_p1), 2),
            "prior_8s_top1_pct": round(_full200(g_p8), 2),
        },
        "output_l2_norm": {
            "prior_1s_mean": round(float(z_1s.norm(dim=-1).mean().item()), 3),
            "prior_8s_mean": round(float(z_8s.norm(dim=-1).mean().item()), 3),
            "target_mean_norm": round(float(prior_ckpt["target_norm_stats"]["mean"]), 3),
        },
        "mean_u_flow": round(float(u_flow.mean().item()), 4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    total_bytes = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file())
    return {
        "pack_path": str(pack_path.relative_to(PATHS.root)).replace("\\", "/"),
        "sample_pack_mb": round(pack_path.stat().st_size / (1024**2), 3),
        "demo_script": str(demo_script.relative_to(PATHS.root)).replace("\\", "/"),
        "bundle_size_mb": round(total_bytes / (1024**2), 3),
    }


def _b64_png(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Full Theoretical Audit (Gate D) & Portable Bundle.")
    args = parser.parse_args()
    _ = args

    set_seed(42)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_flow = load_config("stage_flow_prior.yaml")
    cfg_ms = load_config("stage_multisubject.yaml")
    cfg_pp = load_config("preprocess.yaml")
    subjects: List[str] = list(cfg_ms["subjects"])

    # Check 1: Test-set lock & pytest
    sub08_test_sha = _sha256_file(PATHS.processed / "sub-08" / "test_eeg.npy")
    if sub08_test_sha != LOCKED_SUB08_TEST_SHA256:
        raise RuntimeError(f"TEST-SET LOCK VIOLATION: {sub08_test_sha} != {LOCKED_SUB08_TEST_SHA256}")

    pytest_exe = PATHS.root / ".venv" / "Scripts" / "pytest.exe"
    proc = subprocess.run(
        [
            str(pytest_exe),
            "tests/test_splits.py",
            "tests/test_preprocessing.py",
            "tests/test_dataloader.py",
            "tests/test_multisubject.py",
            "tests/test_flow_prior.py",
            "-q",
        ],
        cwd=str(PATHS.root),
        capture_output=True,
        text=True,
    )
    check1 = {
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "sub08_test_eeg_sha256": sub08_test_sha,
        "test_lock_intact": True,
        "pytest_returncode": proc.returncode,
        "pytest_output": proc.stdout.strip(),
    }

    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    clip_val_raw = np.load(PATHS.targets / "clip_vith14_val_raw.npy").astype(np.float32)
    clip_val_norm = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups, _ = _build_val_concept_groups(splits)

    prior_ckpt = torch.load(
        PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    prior = RectifiedFlowPrior(**prior_ckpt["model_config"]).to(device).eval()
    prior.load_state_dict(prior_ckpt["state_dict"])
    inf = prior_ckpt["locked_inference"]
    steps = int(inf["ode_steps"])
    solver = str(inf["solver"])
    w_prior = float(inf["w_prior"])

    uni_ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    bb_uni = BrainCLIP(**uni_ckpt["model_kwargs"]).to(device).eval()
    bb_uni.load_state_dict(uni_ckpt["backbone_state_dict"])
    ads_uni = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
    ads_uni.load_state_dict(uni_ckpt["adapters_state_dict"])

    ft_ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt",
        map_location="cpu",
        weights_only=False,
    )
    bb_ft = BrainCLIP(**ft_ckpt["model_kwargs"]).to(device).eval()
    bb_ft.load_state_dict(ft_ckpt["backbone_state_dict"])
    ad_ft = SpatiotemporalSubjectAdapter(63, 5).to(device).eval()
    ad_ft.load_state_dict(ft_ckpt["adapter_state_dict"])

    val_k4_dict, val_k1_dict, sub08_snr = preload_val_tensors_all_subjects(subjects, "all63", (40, 160))

    # Extract raw & prior predictions across all 10 subjects (unified) + sub-08 finetuned.
    raw_k4, p1_k4, p8_k4 = {}, {}, {}
    raw_k1, p1_k1, p8_k1 = {}, {}, {}
    sub08_u_flow_k4: Optional[np.ndarray] = None

    for s_idx, sub in enumerate(subjects):
        c4 = _encode_sub_eeg(bb_uni, ads_uni[s_idx], val_k4_dict[sub], device)
        c1 = _encode_sub_eeg(bb_uni, ads_uni[s_idx], val_k1_dict[sub], device)
        z4_1, _, _ = _run_prior_on_cond(prior, c4, steps, solver, w_prior, 1, 42 + s_idx, device)
        z4_8, _, uf4 = _run_prior_on_cond(prior, c4, steps, solver, w_prior, 8, 142 + s_idx, device)
        z1_1, _, _ = _run_prior_on_cond(prior, c1, steps, solver, w_prior, 1, 242 + s_idx, device)
        z1_8, _, _ = _run_prior_on_cond(prior, c1, steps, solver, w_prior, 8, 342 + s_idx, device)
        raw_k4[sub], p1_k4[sub], p8_k4[sub] = c4, z4_1, z4_8
        raw_k1[sub], p1_k1[sub], p8_k1[sub] = c1, z1_1, z1_8
        if sub == "sub-08":
            sub08_u_flow_k4 = uf4

    ft_raw_k4 = _encode_sub_eeg(bb_ft, ad_ft, val_k4_dict["sub-08"], device)
    ft_raw_k1 = _encode_sub_eeg(bb_ft, ad_ft, val_k1_dict["sub-08"], device)
    ft_p1_k4, _, _ = _run_prior_on_cond(prior, ft_raw_k4, steps, solver, w_prior, 1, 500, device)
    ft_p8_k4, _, _ = _run_prior_on_cond(prior, ft_raw_k4, steps, solver, w_prior, 8, 501, device)
    ft_p1_k1, _, _ = _run_prior_on_cond(prior, ft_raw_k1, steps, solver, w_prior, 1, 502, device)
    ft_p8_k1, _, _ = _run_prior_on_cond(prior, ft_raw_k1, steps, solver, w_prior, 8, 503, device)

    # Check 2: Retrieval Preservation (Gate D1) - 2-way, 50-way, 200-way + 95% CIs
    print("[Audit] Check 2: Retrieval Preservation (Gate D1)...", flush=True)
    def _ret_suite(pred_dict: Dict[str, np.ndarray]) -> Dict[str, Any]:
        # Average per-subject 2/50/200-way; compute bootstrap CI on sub-08.
        m2 = float(np.mean([_nway_retrieval(pred_dict[s], clip_val_norm, val_groups, 2)["top1"] for s in subjects]))
        m50 = float(np.mean([_nway_retrieval(pred_dict[s], clip_val_norm, val_groups, 50)["top1"] for s in subjects]))
        m200_1 = float(np.mean([_nway_retrieval(pred_dict[s], clip_val_norm, val_groups, 200)["top1"] for s in subjects]))
        m200_5 = float(np.mean([_nway_retrieval(pred_dict[s], clip_val_norm, val_groups, 200)["top5"] for s in subjects]))
        return {"mean10_2way": round(m2, 2), "mean10_50way": round(m50, 2), "mean10_200way_top1": round(m200_1, 2), "mean10_200way_top5": round(m200_5, 2)}

    def _ci_suite(arr: np.ndarray) -> Dict[str, Any]:
        return {
            "2way": _bootstrap_nway_ci(arr, clip_val_norm, val_groups, 2, n_boot=500),
            "50way": _bootstrap_nway_ci(arr, clip_val_norm, val_groups, 50, n_boot=500),
            "200way": _bootstrap_nway_ci(arr, clip_val_norm, val_groups, 200, n_boot=500),
        }

    check2 = {
        "unified_10sub_k4": {"raw": _ret_suite(raw_k4), "prior_1s": _ret_suite(p1_k4), "prior_8s": _ret_suite(p8_k4)},
        "unified_10sub_k1": {"raw": _ret_suite(raw_k1), "prior_1s": _ret_suite(p1_k1), "prior_8s": _ret_suite(p8_k1)},
        "sub08_unified_k4": {"raw": _ci_suite(raw_k4["sub-08"]), "prior_1s": _ci_suite(p1_k4["sub-08"]), "prior_8s": _ci_suite(p8_k4["sub-08"])},
        "sub08_unified_k1": {"raw": _ci_suite(raw_k1["sub-08"]), "prior_1s": _ci_suite(p1_k1["sub-08"]), "prior_8s": _ci_suite(p8_k1["sub-08"])},
        "sub08_finetuned_k4": {"raw": _ci_suite(ft_raw_k4), "prior_1s": _ci_suite(ft_p1_k4), "prior_8s": _ci_suite(ft_p8_k4)},
        "sub08_finetuned_k1": {"raw": _ci_suite(ft_raw_k1), "prior_1s": _ci_suite(ft_p1_k1), "prior_8s": _ci_suite(ft_p8_k1)},
    }
    raw10_t1 = check2["unified_10sub_k4"]["raw"]["mean10_200way_top1"]
    pri8_t1 = check2["unified_10sub_k4"]["prior_8s"]["mean10_200way_top1"]
    check2["status"] = (
        "PASS" if (pri8_t1 >= 0.70 * raw10_t1) else ("WARN" if pri8_t1 >= 0.50 * raw10_t1 else "FAIL")
    )

    # Check 3: Norm & Manifold Rank Restoration (Gate D2)
    print("[Audit] Check 3: Norm & Manifold Rank Restoration (Gate D2)...", flush=True)
    bundle_dir = PATHS.outputs / "pilot_bundle_phase6_flow_prior"
    fig_dir = bundle_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw_rescaled_08 = raw_k4["sub-08"] * float(prior_ckpt["target_norm_stats"]["mean"])
    er_gt, sv_gt = _eff_rank(clip_val_raw)
    er_raw, sv_raw = _eff_rank(raw_rescaled_08)
    er_p1, sv_p1 = _eff_rank(p1_k4["sub-08"])
    er_p8, sv_p8 = _eff_rank(p8_k4["sub-08"])

    fcd_raw = compute_frechet_clip_distance(clip_val_raw, raw_rescaled_08)
    fcd_p1 = compute_frechet_clip_distance(clip_val_raw, p1_k4["sub-08"])
    fcd_p8 = compute_frechet_clip_distance(clip_val_raw, p8_k4["sub-08"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
    idx_sv = np.arange(1, 251)
    ax1.semilogy(idx_sv, sv_gt[:250], lw=2.0, ls="--", color="black", label=f"GT ViT-H/14 Raw (eff_rank={er_gt:.1f})")
    ax1.semilogy(idx_sv, sv_raw[:250], lw=1.6, color="#d62728", label=f"Raw Brain-CLIP*22.2 (er={er_raw:.1f}, FCD={fcd_raw:.1f})")
    ax1.semilogy(idx_sv, sv_p1[:250], lw=1.8, color="#1f77b4", label=f"Flow Prior 1-samp (er={er_p1:.1f}, FCD={fcd_p1:.1f})")
    ax1.semilogy(idx_sv, sv_p8[:250], lw=1.8, color="#2ca02c", label=f"Flow Prior 8-samp (er={er_p8:.1f}, FCD={fcd_p8:.1f})")
    ax1.set_title("Check 3 (Gate D2): Singular Value Spectrum & Effective Rank")
    ax1.set_xlabel("Singular Value Index")
    ax1.set_ylabel("Singular Value (log)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    n_gt = np.linalg.norm(clip_val_raw, axis=-1)
    n_p1 = np.linalg.norm(p1_k4["sub-08"], axis=-1)
    n_p8 = np.linalg.norm(p8_k4["sub-08"], axis=-1)
    ax2.hist(n_gt, bins=35, density=True, alpha=0.55, color="black", label=f"GT Raw ({n_gt.mean():.2f}±{n_gt.std():.2f})")
    ax2.hist(n_p1, bins=35, density=True, alpha=0.60, color="#1f77b4", label=f"Prior 1s ({n_p1.mean():.2f}±{n_p1.std():.2f})")
    ax2.hist(n_p8, bins=35, density=True, alpha=0.60, color="#2ca02c", label=f"Prior 8s ({n_p8.mean():.2f}±{n_p8.std():.2f})")
    ax2.axvline(22.20, color="red", ls=":", label="Rescaled Raw Brain-CLIP (const 22.20)")
    ax2.set_title("Check 3: Output L2 Norm Distribution vs True ViT-H/14")
    ax2.set_xlabel("L2 Norm")
    ax2.set_ylabel("Density")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_dir / "check3_norm_rank_restoration.png", bbox_inches="tight")
    plt.close(fig)

    check3 = {
        "status": "PASS" if (fcd_p1 < fcd_raw and abs(n_p1.mean() - 22.20) <= 2.5 and er_p1 > 80.0) else "WARN",
        "norms": {
            "gt_val_raw": _norm_summary(clip_val_raw),
            "raw_rescaled": _norm_summary(raw_rescaled_08),
            "prior_1s": _norm_summary(p1_k4["sub-08"]),
            "prior_8s": _norm_summary(p8_k4["sub-08"]),
        },
        "effective_rank": {"gt": round(er_gt, 2), "raw_rescaled": round(er_raw, 2), "prior_1s": round(er_p1, 2), "prior_8s": round(er_p8, 2)},
        "frechet_clip_distance": {"raw_rescaled": round(fcd_raw, 2), "prior_1s": round(fcd_p1, 2), "prior_8s": round(fcd_p8, 2)},
    }

    # Check 4: Condition Obedience & Shuffled-EEG Control (Gate D3)
    print("[Audit] Check 4: Condition Obedience & Shuffled-EEG Control (Gate D3)...", flush=True)
    rng_ctrl = np.random.default_rng(77)
    sub08_pos = subjects.index("sub-08")
    perm_idx = rng_ctrl.permutation(len(val_k4_dict["sub-08"]))
    eeg_shuf = val_k4_dict["sub-08"][perm_idx]
    eeg_noise = standardize_per_trial_per_channel(rng_ctrl.normal(0.0, 1.0, size=val_k4_dict["sub-08"].shape).astype(np.float32))

    c_shuf = _encode_sub_eeg(bb_uni, ads_uni[sub08_pos], eeg_shuf, device)
    c_noise = _encode_sub_eeg(bb_uni, ads_uni[sub08_pos], eeg_noise, device)
    p_shuf, _, _ = _run_prior_on_cond(prior, c_shuf, steps, solver, w_prior, 1, 701, device)
    p_noise, _, _ = _run_prior_on_cond(prior, c_noise, steps, solver, w_prior, 1, 702, device)

    ret_real = _nway_retrieval(p1_k4["sub-08"], clip_val_norm, val_groups, 200)
    ret_shuf = _nway_retrieval(p_shuf, clip_val_norm, val_groups, 200)
    ret_noise = _nway_retrieval(p_noise, clip_val_norm, val_groups, 200)

    cos_real_shuf = float(np.mean(np.sum(_l2_normalize(p1_k4["sub-08"]) * _l2_normalize(p_shuf), axis=-1)))
    cos_real_gt = float(np.mean(np.sum(_l2_normalize(p1_k4["sub-08"]) * clip_val_norm, axis=-1)))
    check4 = {
        "status": "PASS" if (ret_shuf["top1"] < 1.5 and ret_noise["top1"] < 1.5 and cos_real_gt > cos_real_shuf) else "FAIL",
        "real_val_200way": ret_real,
        "shuffled_val_200way": ret_shuf,
        "noise_val_200way": ret_noise,
        "cos_prior_real_vs_prior_shuf": round(cos_real_shuf, 4),
        "cos_prior_real_vs_gt": round(cos_real_gt, 4),
    }

    # Check 5: Prior Generative Uncertainty Audit (u_flow)
    print("[Audit] Check 5: Prior Generative Uncertainty Audit (u_flow)...", flush=True)
    assert sub08_u_flow_k4 is not None
    u_pred_08 = _compute_phase5_u_pred_sub08(val_k4_dict["sub-08"], device)

    # Miss rate across 50 random 200-way val draws
    p8_u = _l2_normalize(p8_k4["sub-08"])
    rng_d = np.random.default_rng(42)
    miss_c = np.zeros(len(p8_u), dtype=np.float32)
    trial_c = np.zeros(len(p8_u), dtype=np.float32)
    for _ in range(50):
        ch = np.array([rng_d.choice(g) for g in val_groups], dtype=np.int64)
        sims = p8_u[ch] @ clip_val_norm[ch].T
        miss_c[ch] += (np.argmax(sims, axis=1) != np.arange(len(ch))).astype(np.float32)
        trial_c[ch] += 1.0
    m_mask = trial_c > 0
    u_f = sub08_u_flow_k4[m_mask]
    u_p = u_pred_08[m_mask]
    miss_rate = miss_c[m_mask] / trial_c[m_mask]
    miss_bin = (miss_rate >= 0.5).astype(np.int32)
    snr_v = sub08_snr[m_mask]

    # Z-score combine u_flow + u_pred cleanly
    u_comb = ((u_f - u_f.mean()) / (u_f.std() + 1e-8)) + ((u_p - u_p.mean()) / (u_p.std() + 1e-8))
    auroc_uflow = float(roc_auc_score(miss_bin, u_f))
    auroc_upred = float(roc_auc_score(miss_bin, u_p))
    auroc_comb = float(roc_auc_score(miss_bin, u_comb))
    r_uflow_snr, p_uflow_snr = spearmanr(u_f, snr_v)

    qs = np.quantile(u_f, np.linspace(0, 1, 6))
    q_acc = []
    for i in range(5):
        qm = (u_f >= qs[i]) & (u_f <= qs[i + 1] if i == 4 else u_f < qs[i + 1])
        q_acc.append(100.0 * (1.0 - float(miss_rate[qm].mean())))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
    ax1.hist(u_f[miss_bin == 0], bins=30, density=True, alpha=0.65, label=f"Correct (mean={u_f[miss_bin==0].mean():.4f})")
    ax1.hist(u_f[miss_bin == 1], bins=30, density=True, alpha=0.65, label=f"Incorrect (mean={u_f[miss_bin==1].mean():.4f})")
    ax1.set_title(f"Check 5: u_flow vs Retrieval Miss (AUROC={auroc_uflow:.3f} | Comb={auroc_comb:.3f})")
    ax1.set_xlabel("8-Sample ODE Trajectory Dispersion u_flow")
    ax1.set_ylabel("Density")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.bar([f"Q{i+1}" for i in range(5)], q_acc, color="#9467bd", alpha=0.85)
    ax2.set_title(f"200-Way Acc by u_flow Quintile (r_SNR={r_uflow_snr:.3f})")
    ax2.set_xlabel("u_flow Quintile (Low -> High)")
    ax2.set_ylabel("200-Way Top-1 Accuracy (%)")
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "check5_prior_uncertainty.png", bbox_inches="tight")
    plt.close(fig)

    check5 = {
        "status": "PASS" if (auroc_comb >= 0.50) else "WARN",
        "mean_u_flow": round(float(u_f.mean()), 4),
        "auroc_u_flow": round(auroc_uflow, 4),
        "auroc_u_pred": round(auroc_upred, 4),
        "auroc_combined": round(auroc_comb, 4),
        "quintile_top1_acc": [round(x, 2) for x in q_acc],
        "spearman_uflow_vs_snr": round(float(r_uflow_snr), 4),
        "spearman_uflow_vs_snr_p": round(float(p_uflow_snr), 5),
    }

    # Check 6: 6-Image SD 1.5 + IP-Adapter Val Visual Smoke Check (<= 5.0 GB VRAM)
    del bb_uni, ads_uni, bb_ft, ad_ft, prior
    gc.collect()
    torch.cuda.empty_cache()

    print("[Audit] Check 6: SD 1.5 + IP-Adapter 6-Image Val Visual Check...", flush=True)
    smoke_indices = np.array([int(grp[0]) for grp in val_groups[::33][:6]], dtype=np.int64)
    check6 = _run_check6_sd15_visual_smoke(
        sample_indices=smoke_indices,
        splits=splits,
        clip_val_raw=clip_val_raw,
        sub08_raw_k4=raw_k4["sub-08"],
        sub08_prior_k4=p8_k4["sub-08"],
        fig_path=fig_dir / "check6_val_prior_sd15_smoke.png",
    )
    check6["status"] = "PASS" if check6["within_5gb_vram"] else "WARN"

    # Reload CPU prior_ckpt cleanly & build zero-GPU portable bundle
    bundle_info = _export_portable_bundle(
        bundle_dir=bundle_dir,
        subjects=subjects,
        splits=splits,
        clip_val_raw=clip_val_raw,
        clip_val_norm=clip_val_norm,
        val_k4_08_raw_eeg=val_k4_dict["sub-08"],
        val_k1_08_raw_eeg=val_k1_dict["sub-08"],
        sub08_uni_raw_k4=raw_k4["sub-08"],
        sub08_prior_1s_k4=p1_k4["sub-08"],
        sub08_prior_8s_k4=p8_k4["sub-08"],
        u_flow_k4=sub08_u_flow_k4,
        prior_ckpt=prior_ckpt,
    )

    with (PATHS.metrics / "phase6_flow_prior_val.json").open("r", encoding="utf-8") as f:
        train_metrics = json.load(f)

    manifest = {
        "phase": "Phase 6: Noise-Regularized Conditional Rectified Flow Prior",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "configs": {
            "stage_flow_prior": cfg_flow,
            "stage_multisubject": cfg_ms,
            "preprocess": cfg_pp,
        },
        "architecture": {
            "class": "RectifiedFlowPrior",
            "model_config": prior_ckpt["model_config"],
            "n_params": sum(p.numel() for p in RectifiedFlowPrior(**prior_ckpt["model_config"]).parameters()),
            "coord_scale": prior_ckpt["coord_scale"],
            "target_norm_stats": prior_ckpt["target_norm_stats"],
            "noise_calibration": prior_ckpt["noise_calibration"],
            "locked_inference": prior_ckpt["locked_inference"],
        },
        "training_peak_vram_gb": train_metrics["peak_vram_reserved_gb"],
        "sub08_test_eeg_sha256_locked": sub08_test_sha,
        "checkpoint_sha256": {
            "outputs/checkpoints/flow_prior/flow_prior_best.pt": _sha256_file(PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt"),
            "outputs/checkpoints/brain_clip_10sub/unified_best.pt": _sha256_file(PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt"),
            "outputs/checkpoints/brain_clip_10sub/sub-08_finetuned.pt": _sha256_file(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt"),
        },
        "bundle_info": bundle_info,
    }
    with (bundle_dir / "reproducibility_manifest_phase6.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    audit_full = {
        "guardrail_test_lock_verified": True,
        "training_summary": train_metrics,
        "checks": {
            "check1_test_lock_and_pytest": check1,
            "check2_retrieval_preservation": check2,
            "check3_norm_and_rank_restoration": check3,
            "check4_condition_obedience": check4,
            "check5_prior_uncertainty": check5,
            "check6_sd15_val_visual_smoke": check6,
        },
        "bundle_info": bundle_info,
    }
    with (bundle_dir / "phase6_audit_full.json").open("w", encoding="utf-8") as f:
        json.dump(audit_full, f, indent=2)

    # Markdown report + self-contained HTML presentation
    md_report = f"""# Phase 6 Gate D Audit Report (Val-Only, Zero Test Leakage)

- **Test-Set Lock (`sub-08/test_eeg.npy` SHA-256)**: `{sub08_test_sha}`
- **Pytest**: `{check1['status']}` (`{check1['pytest_output']}`)
- **Training Peak VRAM**: `{train_metrics['peak_vram_reserved_gb']:.2f} GB` | **Calibrated `sigma_cond`**: `{prior_ckpt['noise_calibration']['calibrated_sigma_cond']}`
- **Locked ODE Inference**: `solver={solver}, steps={steps}, w_prior={w_prior}, n_samples={inf['n_samples']}`
- **Portable Bundle Size**: `{bundle_info['bundle_size_mb']:.2f} MB`

## Gate D Checks 1-6 Summary
| Check | Result | Status |
|---|---|---|
| **Check 1 — Test Lock & Unit Tests** | `pytest` exit `{check1['pytest_returncode']}`; SHA-256 intact | **{check1['status']}** |
| **Check 2 — Retrieval Preservation (10-Sub Mean k=4 200-way)** | Raw `{raw10_t1:.2f}%` -> Flow Prior 8-samp `{pri8_t1:.2f}%` | **{check2['status']}** |
| **Check 3 — Norm & Manifold Rank Restoration (sub-08)** | L2 norm `{check3['norms']['prior_1s']['mean']:.2f}±{check3['norms']['prior_1s']['std']:.2f}` (GT `{check3['norms']['gt_val_raw']['mean']:.2f}`); Eff-Rank `{check3['effective_rank']['raw_rescaled']:.1f} -> {check3['effective_rank']['prior_1s']:.1f}`; FCD `{check3['frechet_clip_distance']['raw_rescaled']:.1f} -> {check3['frechet_clip_distance']['prior_1s']:.1f}` (1s) / `{check3['frechet_clip_distance']['prior_8s']:.1f}` (8s) | **{check3['status']}** |
| **Check 4 — Condition Obedience (sub-08 val)** | Real `{check4['real_val_200way']['top1']:.2f}%` vs Shuffled `{check4['shuffled_val_200way']['top1']:.2f}%` vs Noise `{check4['noise_val_200way']['top1']:.2f}%` | **{check4['status']}** |
| **Check 5 — Generative Uncertainty (`u_flow`)** | AUROC `u_flow={check5['auroc_u_flow']:.3f}`, Combined `{check5['auroc_combined']:.3f}` | **{check5['status']}** |
| **Check 6 — SD 1.5 Val 6-Image Smoke Check** | Peak VRAM `{check6['peak_vram_gb']:.2f} GB`; 6-img cos `raw={check6['cosine_vs_gt_6']['raw_brain_clip']:.3f} -> prior={check6['cosine_vs_gt_6']['flow_prior']:.3f}` | **{check6['status']}** |
"""
    (bundle_dir / "PHASE6_AUDIT_REPORT.md").write_text(md_report, encoding="utf-8")

    b64_lc = _b64_png(fig_dir / "phase6_flow_prior_learning_curves.png")
    b64_c3 = _b64_png(fig_dir / "check3_norm_rank_restoration.png")
    b64_c5 = _b64_png(fig_dir / "check5_prior_uncertainty.png")
    b64_c6 = _b64_png(fig_dir / "check6_val_prior_sd15_smoke.png")

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NeuroAlign-LDM Phase 6 Gate D Audit</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px auto; max-width: 1140px; background: #0d1117; color: #e6edf3; line-height: 1.5; }}
  h1, h2 {{ color: #58a6ff; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 18px 0; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .metric {{ font-size: 22px; font-weight: 700; color: #3fb950; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; background: #161b22; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: left; }}
  th {{ background: #21262d; color: #79c0ff; }}
  img {{ max-width: 100%; border-radius: 8px; border: 1px solid #30363d; margin: 12px 0; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; background: #1f6feb; color: #fff; font-size: 12px; }}
</style></head><body>
  <span class="badge">PHASE 6 GATE D &middot; VAL-ONLY &middot; TEST-SET LOCKED</span>
  <h1>NeuroAlign-LDM &mdash; Noise-Regularized Rectified Flow Prior Audit</h1>
  <p><b>Test Lock SHA-256:</b> <code>{sub08_test_sha}</code> | <b>ODE:</b> <code>{solver} steps={steps} w={w_prior}</code> | <b>Calibrated &sigma;_cond:</b> <code>{prior_ckpt['noise_calibration']['calibrated_sigma_cond']}</code></p>
  <div class="cards">
    <div class="card"><div>10-Sub 200-Way Top-1 (Raw &rarr; Prior 8s)</div><div class="metric">{raw10_t1:.2f}% &rarr; {pri8_t1:.2f}%</div></div>
    <div class="card"><div>FCD Manifold Distance (Raw &rarr; Prior 1s)</div><div class="metric">{fcd_raw:.1f} &rarr; {fcd_p1:.1f}</div></div>
    <div class="card"><div>Output L2 Norm (Target 22.20)</div><div class="metric">{n_p1.mean():.2f} &plusmn; {n_p1.std():.2f}</div></div>
    <div class="card"><div>Shuffled / Noise Control</div><div class="metric">{check4['shuffled_val_200way']['top1']:.2f}% / {check4['noise_val_200way']['top1']:.2f}%</div></div>
  </div>
  <h2>Training Curves &amp; Noise-Regularization Ablation</h2>
  <img src="{b64_lc}" alt="Flow prior curves"/>
  <h2>Check 3 (Gate D2): Norm &amp; Manifold Rank Restoration</h2>
  <img src="{b64_c3}" alt="Check 3 norm and rank"/>
  <h2>Check 5: Trajectory Dispersion u_flow Uncertainty</h2>
  <img src="{b64_c5}" alt="Check 5 u_flow"/>
  <h2>Check 6: Validation-Only SD 1.5 + IP-Adapter Visual Comparison</h2>
  <img src="{b64_c6}" alt="Check 6 visual comparison"/>
</body></html>"""
    (bundle_dir / "present_phase6.html").write_text(html, encoding="utf-8")
    print(f"[Audit] Phase 6 Gate D audit + portable bundle saved to {bundle_dir} ({bundle_info['bundle_size_mb']} MB)", flush=True)


if __name__ == "__main__":
    main()
