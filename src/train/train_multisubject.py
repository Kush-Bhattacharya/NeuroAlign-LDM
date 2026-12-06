"""Phase 5: Multi-Subject Unified Brain-CLIP, Early Layout, & 5-Seed Concept-Bootstrapped Ensemble."""

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from src.data.dataloader import (
    VectorizedEEGBatchIterator,
    load_splits_and_concepts,
    resolve_channel_indices,
    standardize_per_trial_per_channel,
)
from src.eval.metrics import compute_batch_pixcorr_ssim
from src.models.adapters import FiLMAdapter, SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.layout_vae import EarlyLayoutMLP
from src.train.train_brain_clip import _build_val_concept_groups, _compute_brain_clip_loss, _retrieval_200way
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"


class ModelEMA:
    """Exponential moving average shadow copy of trainable module parameters."""

    def __init__(self, modules: Sequence[nn.Module], decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: List[Dict[str, torch.Tensor]] = [
            {k: v.detach().clone() for k, v in m.state_dict().items()} for m in modules
        ]

    @torch.no_grad()
    def update(self, modules: Sequence[nn.Module]) -> None:
        for mod, sh in zip(modules, self.shadow):
            for k, v in mod.state_dict().items():
                if v.is_floating_point():
                    sh[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
                else:
                    sh[k].copy_(v.detach())

    def apply_to(self, modules: Sequence[nn.Module]) -> List[Dict[str, torch.Tensor]]:
        backup = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in modules]
        for mod, sh in zip(modules, self.shadow):
            mod.load_state_dict(sh, strict=True)
        return backup

    @staticmethod
    def restore(modules: Sequence[nn.Module], backup: List[Dict[str, torch.Tensor]]) -> None:
        for mod, bk in zip(modules, backup):
            mod.load_state_dict(bk, strict=True)


def apply_subject_adapters(
    xb: torch.Tensor,
    subject_ids: torch.Tensor,
    adapters: nn.ModuleList,
) -> torch.Tensor:
    """Apply each subject's adapter selectively across a mixed-subject minibatch."""
    out = torch.empty_like(xb)
    for s_idx, adapter in enumerate(adapters):
        mask = subject_ids == s_idx
        if mask.any():
            out[mask] = adapter(xb[mask])
    return out


def preload_val_tensors_all_subjects(
    subjects: Sequence[str],
    channel_mode: str,
    time_slice: Tuple[int, int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Load strictly `val_eeg.npy` (k=4 & k=1) and k=4 trial SNR proxy on CPU."""
    t0, t1 = time_slice
    val_k4: Dict[str, np.ndarray] = {}
    val_k1: Dict[str, np.ndarray] = {}
    rep_vars: List[np.ndarray] = []

    for sub in subjects:
        ch_idx = resolve_channel_indices(sub, channel_mode)
        mmap = np.load(PATHS.processed / sub / "val_eeg.npy", mmap_mode="r")
        sub_k4_raw = np.asarray(mmap[:, :4][:, :, ch_idx, t0:t1], dtype=np.float32)
        if sub == "sub-08":
            # Track per-trial repetition variance across the 4 val reps as an SNR proxy.
            rep_vars.append(np.var(sub_k4_raw, axis=1).mean(axis=(1, 2)))
        val_k4[sub] = standardize_per_trial_per_channel(np.mean(sub_k4_raw, axis=1))
        val_k1[sub] = standardize_per_trial_per_channel(
            np.asarray(mmap[:, 0, ch_idx, t0:t1], dtype=np.float32)
        )

    sub08_snr = 1.0 / (rep_vars[0] + 1e-6) if rep_vars else np.ones(1, dtype=np.float32)
    return val_k4, val_k1, sub08_snr


@torch.inference_mode()
def evaluate_multisubject_val(
    backbone: BrainCLIP,
    adapters: nn.ModuleList,
    subjects: Sequence[str],
    val_k4_dict: Dict[str, np.ndarray],
    val_k1_dict: Dict[str, np.ndarray],
    clip_val: np.ndarray,
    val_groups: List[np.ndarray],
    device: torch.device,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate 200-way val retrieval across every subject (k=4 & k=1)."""
    backbone.eval()
    adapters.eval()
    per_subject: Dict[str, Dict[str, Dict[str, float]]] = {}

    for s_idx, sub in enumerate(subjects):
        adapter = adapters[s_idx]
        res_sub: Dict[str, Dict[str, float]] = {}
        for k_name, arr in (("k4", val_k4_dict[sub]), ("k1", val_k1_dict[sub])):
            preds = []
            for start in range(0, len(arr), batch_size):
                xb = torch.from_numpy(arr[start : start + batch_size]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    preds.append(backbone(adapter(xb)).float().cpu().numpy())
            pred_arr = np.concatenate(preds, axis=0)
            res_sub[k_name] = _retrieval_200way(pred_arr, clip_val, val_groups)
        per_subject[sub] = res_sub

    mean_k4 = {
        m: float(np.mean([per_subject[s]["k4"][m] for s in subjects]))
        for m in ("top1", "top5", "cosine")
    }
    mean_k1 = {
        m: float(np.mean([per_subject[s]["k1"][m] for s in subjects]))
        for m in ("top1", "top5", "cosine")
    }
    return {
        "mean_k4": mean_k4,
        "mean_k1": mean_k1,
        "per_subject": per_subject,
    }


def _cosine_lr_with_warmup(step: int, warmup_steps: int, total_steps: int, min_factor: float = 0.02) -> float:
    if step < warmup_steps:
        return max(0.05, float(step + 1) / float(max(1, warmup_steps)))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))


def _train_layout_multisubject(
    subjects: Sequence[str],
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    """Train shared 10-subject early-EEG `[50, 90]` visual17 layout regressor & check sub-08."""
    set_seed(seed)
    t0, t1 = 50, 90  # [50, 250] ms at 200 Hz
    pca_256 = joblib.load(PATHS.targets / "vae_pca256_model.joblib")
    y_tr_4x16 = np.load(PATHS.targets / "vae_4x16x16_train.npy").astype(np.float32)
    y_va_4x16 = np.load(PATHS.targets / "vae_4x16x16_val.npy").astype(np.float32)
    y_tr_pca = pca_256.transform(y_tr_4x16.reshape(len(y_tr_4x16), -1)).astype(np.float32)

    x_tr_parts: List[np.ndarray] = []
    s_tr_parts: List[np.ndarray] = []
    x_va_dict: Dict[str, np.ndarray] = {}

    for s_idx, sub in enumerate(subjects):
        ch_idx = resolve_channel_indices(sub, "visual17")
        tr_m = np.load(PATHS.processed / sub / "train_eeg.npy", mmap_mode="r")
        va_m = np.load(PATHS.processed / sub / "val_eeg.npy", mmap_mode="r")
        x_tr = standardize_per_trial_per_channel(
            np.mean(tr_m[:, :4][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
        )
        x_va = standardize_per_trial_per_channel(
            np.mean(va_m[:, :4][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
        )
        x_tr_parts.append(x_tr)
        s_tr_parts.append(np.full(len(x_tr), s_idx, dtype=np.int64))
        x_va_dict[sub] = x_va

    x_tr_all = np.concatenate(x_tr_parts, axis=0)
    s_tr_all = np.concatenate(s_tr_parts, axis=0)
    y_tr_all = np.tile(y_tr_pca, (len(subjects), 1))

    # Keep pinned tensors to avoid exceeding GPU VRAM; train MLP + FiLM(17) on GPU.
    n_ch = x_tr_all.shape[1]
    n_t = x_tr_all.shape[2]
    in_dim = n_ch * n_t

    films = nn.ModuleList([FiLMAdapter(n_channels=n_ch) for _ in subjects]).to(device)
    mlp = EarlyLayoutMLP(in_dim=in_dim, out_dim=y_tr_pca.shape[1], hidden_dim=512, dropout=0.3).to(device)

    params = list(films.parameters()) + list(mlp.parameters())
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=5e-2)
    epochs = 20
    batch_size = 512
    steps_per_epoch = len(x_tr_all) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-5
    )

    x_tr_t = torch.from_numpy(x_tr_all).pin_memory() if device.type == "cuda" else torch.from_numpy(x_tr_all)
    s_tr_t = torch.from_numpy(s_tr_all).pin_memory() if device.type == "cuda" else torch.from_numpy(s_tr_all)
    y_tr_t = torch.from_numpy(y_tr_all).pin_memory() if device.type == "cuda" else torch.from_numpy(y_tr_all)

    sub08_idx = list(subjects).index("sub-08")
    x_va08_t = torch.from_numpy(x_va_dict["sub-08"]).to(device)

    best_mse = float("inf")
    best_state = None
    rng = np.random.default_rng(seed)

    for _epoch in range(1, epochs + 1):
        films.train()
        mlp.train()
        perm = torch.from_numpy(rng.permutation(len(x_tr_all)))
        for start in range(0, len(perm) - batch_size + 1, batch_size):
            b = perm[start : start + batch_size]
            xb = x_tr_t[b].to(device, non_blocking=True)
            sb = s_tr_t[b].to(device, non_blocking=True)
            yb = y_tr_t[b].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_ad = apply_subject_adapters(xb, sb, films)
                pred = mlp(x_ad.reshape(len(xb), -1))
                loss = F.mse_loss(pred, yb) + 1e-4 * sum(f.identity_reg_loss() for f in films) / len(films)
            loss.backward()
            optimizer.step()
            scheduler.step()

        films.eval()
        mlp.eval()
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p08_pca = mlp(films[sub08_idx](x_va08_t).reshape(len(x_va08_t), -1)).float().cpu().numpy()
        p08_4x16 = pca_256.inverse_transform(p08_pca).reshape(-1, 4, 16, 16)
        mse_08 = float(np.mean((p08_4x16 - y_va_4x16) ** 2))
        if mse_08 < best_mse:
            best_mse = mse_08
            best_state = {
                "mlp_state_dict": {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()},
                "films_state_dict": {k: v.detach().cpu().clone() for k, v in films.state_dict().items()},
                "subjects": list(subjects),
                "early_sample_slice": [t0, t1],
                "channel_mode": "visual17",
            }

    assert best_state is not None
    mlp.load_state_dict(best_state["mlp_state_dict"])
    films.load_state_dict(best_state["films_state_dict"])
    mlp.eval()
    films.eval()

    per_sub_layout: Dict[str, Dict[str, float]] = {}
    p08_best_4x16 = None
    with torch.inference_mode():
        for s_idx, sub in enumerate(subjects):
            xv = torch.from_numpy(x_va_dict[sub]).to(device)
            p_pca = mlp(films[s_idx](xv).reshape(len(xv), -1)).float().cpu().numpy()
            p_4x16 = pca_256.inverse_transform(p_pca).reshape(-1, 4, 16, 16)
            mse_s = float(np.mean((p_4x16 - y_va_4x16) ** 2))
            p_f = p_4x16.reshape(len(p_4x16), -1)
            y_f = y_va_4x16.reshape(len(y_va_4x16), -1)
            cos_s = float(np.mean(
                np.sum(p_f * y_f, axis=1) / np.clip(np.linalg.norm(p_f, axis=1) * np.linalg.norm(y_f, axis=1), 1e-12, None)
            ))
            per_sub_layout[sub] = {"val_latent_mse": mse_s, "val_latent_cosine": cos_s}
            if sub == "sub-08":
                p08_best_4x16 = p_4x16

    # Evaluate 10-image SD-VAE PixCorr/SSIM on sub-08 val images for direct Phase 4 comparison.
    assert p08_best_4x16 is not None
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    tf = transforms.Compose([
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.PILToTensor(),
    ])
    gt10 = []
    for rel in splits["val"]["image_paths"][:10]:
        with Image.open(PATHS.imgs / rel) as im:
            gt10.append(tf(im.convert("RGB")).permute(1, 2, 0).numpy().astype(np.float32) / 255.0)
    gt10_arr = np.stack(gt10, axis=0)

    vae = AutoencoderKL.from_pretrained(SD15_REPO, subfolder="vae", dtype=torch.float16).to(device).eval()
    vae.enable_slicing()
    scale = float(vae.config.scaling_factor)
    with torch.inference_mode():
        z16 = torch.from_numpy(p08_best_4x16[:10].astype(np.float32)).to(device)
        z64 = F.interpolate(z16, size=(64, 64), mode="bilinear", align_corners=False) / scale
        dec = vae.decode(z64.to(dtype=torch.float16)).sample
        imgs = (dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        imgs = F.interpolate(imgs, size=(64, 64), mode="bilinear", align_corners=False)
        pred10 = imgs.permute(0, 2, 3, 1).cpu().numpy()
    del vae
    pixcorr10, ssim10 = compute_batch_pixcorr_ssim(pred10, gt10_arr)

    out_ckpt = PATHS.checkpoints / "layout" / "multisubject_layout_best.pt"
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_ckpt)

    del x_tr_t, s_tr_t, y_tr_t, x_tr_all, mlp, films
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "checkpoint": str(out_ckpt.relative_to(PATHS.root)).replace("\\", "/"),
        "mean_val_latent_mse": float(np.mean([v["val_latent_mse"] for v in per_sub_layout.values()])),
        "mean_val_latent_cosine": float(np.mean([v["val_latent_cosine"] for v in per_sub_layout.values()])),
        "sub08": {
            **per_sub_layout["sub-08"],
            "sd_vae_decode_10": {"pixcorr": pixcorr10, "ssim": ssim10},
        },
        "per_subject": per_sub_layout,
    }


def _train_one_unified_model(
    subjects: Sequence[str],
    train_iter: VectorizedEEGBatchIterator,
    val_k4: Dict[str, np.ndarray],
    val_k1: Dict[str, np.ndarray],
    clip_val: np.ndarray,
    val_groups: List[np.ndarray],
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    lr: float = 5e-4,
    warmup_epochs: int = 3,
    ema_decay: float = 0.995,
    adapter_reg: float = 1e-4,
) -> Dict[str, Any]:
    """Train shared BrainCLIP + per-subject SpatiotemporalSubjectAdapters on pinned multi-sub RAM."""
    set_seed(seed)
    bcfg = load_config("stage_brain_clip.yaml")["model"]
    model_kwargs = {
        "in_channels": 63,
        "d_model": int(bcfg["d_model"]),
        "n_heads": int(bcfg["n_heads"]),
        "n_layers": int(bcfg["n_layers"]),
        "dim_feedforward": int(bcfg["dim_feedforward"]),
        "dropout": float(bcfg["dropout"]),
        "out_dim": int(bcfg["out_dim"]),
        "patch_kernel": int(bcfg["patch_kernel"]),
        "patch_stride": int(bcfg["patch_stride"]),
        "n_times": 120,
        "init_temperature": float(bcfg["init_temperature"]),
    }

    backbone = BrainCLIP(**model_kwargs).to(device)
    adapters = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device)
    modules = [backbone, adapters]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": lr, "weight_decay": 5e-2},
            {"params": adapters.parameters(), "lr": lr, "weight_decay": 1e-2},
        ]
    )

    steps_per_epoch = max(1, len(train_iter))
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_with_warmup(s, warmup_steps, total_steps),
    )
    ema = ModelEMA(modules, decay=ema_decay)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_mean_k4_top1": [],
        "val_mean_k4_top5": [],
        "val_mean_k1_top1": [],
        "val_sub08_k4_top1": [],
        "val_sub08_k1_top1": [],
    }

    best_score = -1.0
    best_epoch = 0
    best_eval: Dict[str, Any] = {}
    best_backbone_sd: Optional[Dict[str, torch.Tensor]] = None
    best_adapters_sd: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        backbone.train()
        adapters.train()
        total_loss = 0.0
        steps = 0
        t0 = time.perf_counter()

        for batch in train_iter:
            xb = batch["eeg"]
            yb = F.normalize(batch["target"], dim=-1)
            cids = batch["concept_id"]
            sids = batch["subject_id"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_ad = apply_subject_adapters(xb, sids, adapters)
                z_eeg = backbone(x_ad)
                clip_loss = _compute_brain_clip_loss(
                    z_eeg=z_eeg,
                    z_clip=yb,
                    concept_ids=cids,
                    logit_scale=backbone.clamped_logit_scale(),
                    loss_type="masked",
                    alpha=0.15,
                    soft_temp=0.07,
                    sim_mask_threshold=0.85,
                    aux_cos_weight=0.1,
                )
                id_reg = sum(a.identity_reg_loss() for a in adapters) / len(adapters)
                loss = clip_loss + adapter_reg * id_reg

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(adapters.parameters()), 1.0
            )
            optimizer.step()
            scheduler.step()
            ema.update(modules)

            total_loss += float(loss.item())
            steps += 1

        # Evaluate EMA shadow parameters strictly on val.
        backup = ema.apply_to(modules)
        val_res = evaluate_multisubject_val(
            backbone, adapters, subjects, val_k4, val_k1, clip_val, val_groups, device
        )
        ModelEMA.restore(modules, backup)

        mean_loss = total_loss / max(steps, 1)
        m_k4_t1 = val_res["mean_k4"]["top1"]
        m_k4_t5 = val_res["mean_k4"]["top5"]
        m_k1_t1 = val_res["mean_k1"]["top1"]
        sub08_k4_t1 = val_res["per_subject"]["sub-08"]["k4"]["top1"]
        sub08_k1_t1 = val_res["per_subject"]["sub-08"]["k1"]["top1"]

        history["train_loss"].append(mean_loss)
        history["val_mean_k4_top1"].append(m_k4_t1)
        history["val_mean_k4_top5"].append(m_k4_t5)
        history["val_mean_k1_top1"].append(m_k1_t1)
        history["val_sub08_k4_top1"].append(sub08_k4_t1)
        history["val_sub08_k1_top1"].append(sub08_k1_t1)

        elapsed = time.perf_counter() - t0
        print(
            f"    Ep {epoch:02d}/{epochs} ({elapsed:4.1f}s) | loss={mean_loss:.4f} | "
            f"mean_k4={m_k4_t1:5.2f}% (k1={m_k1_t1:5.2f}%) | sub08_k4={sub08_k4_t1:5.2f}%",
            flush=True,
        )

        if m_k4_t1 > best_score:
            best_score = m_k4_t1
            best_epoch = epoch
            best_eval = val_res
            best_backbone_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow[0].items()}
            best_adapters_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow[1].items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    Early stopped at epoch {epoch} (best={best_epoch}).", flush=True)
                break

    assert best_backbone_sd is not None and best_adapters_sd is not None
    return {
        "model_kwargs": model_kwargs,
        "subjects": list(subjects),
        "best_epoch": best_epoch,
        "best_eval": best_eval,
        "history": history,
        "backbone_state_dict": best_backbone_sd,
        "adapters_state_dict": best_adapters_sd,
    }


def run_unified_mode(cfg: Dict[str, Any], device: torch.device, epochs: int) -> None:
    """Train unified 10-subject Brain-CLIP + sub-08 fine-tune + multi-sub layout."""
    seed = int(cfg["seed"])
    set_seed(seed)
    subjects: List[str] = list(cfg["subjects"])
    batch_size = int(cfg.get("hardware", {}).get("optimal_batch_size", 512))

    clip_train = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups = _build_val_concept_groups()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[Unified] Preloading 10-subject val_eeg & pinned train_eeg (bs={batch_size})...", flush=True)
    val_k4, val_k1, _ = preload_val_tensors_all_subjects(subjects, "all63", (40, 160))
    train_iter = VectorizedEEGBatchIterator(
        subjects=subjects,
        split="train",
        target_array=clip_train,
        channel_mode="all63",
        time_slice=(40, 160),
        batch_size=batch_size,
        drop_last=True,
        concept_unique=True,
        random_subavg=True,
        k_choices=(1, 2, 3, 4),
        time_jitter=0,
        ch_dropout=0.0,
        resident="pinned",
        device=device,
        seed=seed,
    )

    print(f"[Unified] Training 10-subject Brain-CLIP for up to {epochs} epochs...", flush=True)
    res = _train_one_unified_model(
        subjects=subjects,
        train_iter=train_iter,
        val_k4=val_k4,
        val_k1=val_k1,
        clip_val=clip_val,
        val_groups=val_groups,
        device=device,
        seed=seed,
        epochs=epochs,
        patience=10,
        lr=5e-4,
    )

    ckpt_dir = PATHS.checkpoints / "brain_clip_10sub"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    unified_path = ckpt_dir / "unified_best.pt"
    torch.save(
        {
            "model_kwargs": res["model_kwargs"],
            "subjects": res["subjects"],
            "best_epoch": res["best_epoch"],
            "backbone_state_dict": res["backbone_state_dict"],
            "adapters_state_dict": res["adapters_state_dict"],
            "val_metrics": res["best_eval"],
        },
        unified_path,
    )
    del train_iter
    gc.collect()

    # Controlled 5-epoch low-LR fine-tune on sub-08.
    print("[Unified] Running 5-epoch low-LR fine-tune on sub-08...", flush=True)
    sub08_idx = subjects.index("sub-08")
    backbone = BrainCLIP(**res["model_kwargs"]).to(device)
    backbone.load_state_dict(res["backbone_state_dict"])
    adapters = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device)
    adapters.load_state_dict(res["adapters_state_dict"])
    sub08_adapter = adapters[sub08_idx]

    sub08_iter = VectorizedEEGBatchIterator(
        subjects="sub-08",
        split="train",
        target_array=clip_train,
        channel_mode="all63",
        time_slice=(40, 160),
        batch_size=512,
        drop_last=True,
        concept_unique=True,
        random_subavg=True,
        k_choices=(1, 2, 3, 4),
        resident="cuda",
        device=device,
        seed=seed + 100,
    )
    ft_opt = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": 5e-5, "weight_decay": 5e-2},
            {"params": sub08_adapter.parameters(), "lr": 1e-4, "weight_decay": 1e-2},
        ]
    )
    ft_ema = ModelEMA([backbone, sub08_adapter], decay=0.99)
    best_ft_score = res["best_eval"]["per_subject"]["sub-08"]["k4"]["top1"]
    best_ft_eval = res["best_eval"]["per_subject"]["sub-08"]
    best_ft_backbone = copy.deepcopy(res["backbone_state_dict"])
    best_ft_adapter = {k: v.detach().cpu().clone() for k, v in sub08_adapter.state_dict().items()}

    for ep in range(1, 6):
        backbone.train()
        sub08_adapter.train()
        for batch in sub08_iter:
            xb = batch["eeg"]
            yb = F.normalize(batch["target"], dim=-1)
            cids = batch["concept_id"]
            ft_opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_eeg = backbone(sub08_adapter(xb))
                loss = _compute_brain_clip_loss(
                    z_eeg, yb, cids, backbone.clamped_logit_scale(),
                    "masked", 0.15, 0.07, 0.85, 0.1,
                ) + 1e-4 * sub08_adapter.identity_reg_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(backbone.parameters()) + list(sub08_adapter.parameters()), 1.0
            )
            ft_opt.step()
            ft_ema.update([backbone, sub08_adapter])

        backup = ft_ema.apply_to([backbone, sub08_adapter])
        eval_sub = evaluate_multisubject_val(
            backbone, nn.ModuleList([sub08_adapter]), ["sub-08"],
            {"sub-08": val_k4["sub-08"]}, {"sub-08": val_k1["sub-08"]},
            clip_val, val_groups, device,
        )["per_subject"]["sub-08"]
        ModelEMA.restore([backbone, sub08_adapter], backup)
        print(f"    FT Ep {ep}/5 | sub-08 k4={eval_sub['k4']['top1']:.2f}% (k1={eval_sub['k1']['top1']:.2f}%)", flush=True)
        if eval_sub["k4"]["top1"] > best_ft_score:
            best_ft_score = eval_sub["k4"]["top1"]
            best_ft_eval = eval_sub
            best_ft_backbone = {k: v.detach().cpu().clone() for k, v in ft_ema.shadow[0].items()}
            best_ft_adapter = {k: v.detach().cpu().clone() for k, v in ft_ema.shadow[1].items()}

    ft_path = ckpt_dir / "sub-08_finetuned.pt"
    torch.save(
        {
            "model_kwargs": res["model_kwargs"],
            "subject": "sub-08",
            "backbone_state_dict": best_ft_backbone,
            "adapter_state_dict": best_ft_adapter,
            "val_metrics": best_ft_eval,
        },
        ft_path,
    )
    del sub08_iter, backbone, adapters
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[Unified] Training 10-subject Early-EEG [50,90] visual17 Layout Regressor...", flush=True)
    layout_summary = _train_layout_multisubject(subjects, device, seed)

    peak_vram_gb = float(torch.cuda.max_memory_reserved() / (1024**3)) if device.type == "cuda" else 0.0

    # Save plot phase5_unified_learning_curves.png
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    eps = np.arange(1, len(res["history"]["train_loss"]) + 1)
    axes[0].plot(eps, res["history"]["train_loss"], marker="o", ms=3)
    axes[0].set_title("10-Subject Masked-Cos0.1 Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(eps, res["history"]["val_mean_k4_top1"], label="10-Sub Mean Val k=4", lw=2)
    axes[1].plot(eps, res["history"]["val_sub08_k4_top1"], label="sub-08 Val k=4", lw=2)
    axes[1].plot(eps, res["history"]["val_mean_k1_top1"], "--", label="10-Sub Mean Val k=1")
    axes[1].axhline(21.725, color="red", ls=":", label="Phase 4 sub-08 Pilot (21.73%)")
    axes[1].set_title("200-Way Val Retrieval Learning Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    sub_k4_vals = [res["best_eval"]["per_subject"][s]["k4"]["top1"] for s in subjects]
    colors = ["#d62728" if s == "sub-08" else "#1f77b4" for s in subjects]
    axes[2].bar(subjects, sub_k4_vals, color=colors)
    axes[2].axhline(res["best_eval"]["mean_k4"]["top1"], color="black", ls="--", label="10-Sub Mean")
    axes[2].set_title("Final Val k=4 Top-1 by Subject")
    axes[2].set_ylabel("Top-1 (%)")
    axes[2].tick_params(axis="x", rotation=45)
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = PATHS.figures / "phase5_unified_learning_curves.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    out_metrics = {
        "mode": "unified",
        "batch_size": batch_size,
        "peak_vram_reserved_gb": round(peak_vram_gb, 3),
        "best_epoch": res["best_epoch"],
        "unified_val": res["best_eval"],
        "sub08_before_finetune": res["best_eval"]["per_subject"]["sub-08"],
        "sub08_after_finetune": best_ft_eval,
        "sub08_phase4_pilot_ref": {"val_k4_top1": 21.725, "val_k1_top1": 10.75},
        "layout_multisubject": layout_summary,
        "layout_sub08_phase4_ref": {"val_latent_mse": 0.38659, "sd_vae_decode_10_pixcorr": 0.25405},
        "history": res["history"],
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    with (PATHS.metrics / "phase5_unified_val.json").open("w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2)
    print(f"[Unified] Saved checkpoint + metrics to {PATHS.metrics / 'phase5_unified_val.json'}", flush=True)


def run_ensemble_mode(cfg: Dict[str, Any], device: torch.device, epochs: int) -> None:
    """Train 5 independent concept-bootstrapped 10-subject Brain-CLIP models & evaluate UQ on val."""
    subjects: List[str] = list(cfg["subjects"])
    batch_size = int(cfg.get("hardware", {}).get("optimal_batch_size", 512))
    ensemble_seeds = [101, 202, 303, 404, 505]

    _, train_concept_ids, _ = load_splits_and_concepts("train")
    unique_train_concepts = sorted(set(train_concept_ids))
    _, val_concepts, _ = load_splits_and_concepts("val")
    _, test_concepts, _ = load_splits_and_concepts("test")
    val_test_concept_names = set(val_concepts) | set(test_concepts)
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits_raw = json.load(f)
    if set(splits_raw["train"]["concepts"]) & val_test_concept_names:
        raise RuntimeError("Concept overlap detected between train and val/test splits!")

    clip_train = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups = _build_val_concept_groups()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    val_k4, val_k1, sub08_snr = preload_val_tensors_all_subjects(subjects, "all63", (40, 160))
    n_boot = int(round(0.8 * len(unique_train_concepts)))  # 1163 of 1454

    # Allocate shared pinned-RAM buffer once and swap sampler across all 5 members.
    rng0 = np.random.default_rng(ensemble_seeds[0])
    boot0 = sorted(int(c) for c in rng0.choice(unique_train_concepts, size=n_boot, replace=False))
    train_iter = VectorizedEEGBatchIterator(
        subjects=subjects,
        split="train",
        target_array=clip_train,
        channel_mode="all63",
        time_slice=(40, 160),
        batch_size=batch_size,
        drop_last=True,
        concept_unique=True,
        allowed_concept_ids=boot0,
        random_subavg=True,
        k_choices=(1, 2, 3, 4),
        time_jitter=0,
        ch_dropout=0.0,
        resident="pinned",
        device=device,
        seed=ensemble_seeds[0],
    )

    ens_dir = PATHS.checkpoints / "brain_clip_ensemble"
    ens_dir.mkdir(parents=True, exist_ok=True)
    member_summaries: List[Dict[str, Any]] = []
    member_paths: List[Path] = []

    for m_idx, m_seed in enumerate(ensemble_seeds):
        rng_m = np.random.default_rng(m_seed)
        boot_c = sorted(int(c) for c in rng_m.choice(unique_train_concepts, size=n_boot, replace=False))
        train_iter.set_sampler_config(allowed_concept_ids=boot_c, seed=m_seed)
        print(
            f"[Ensemble {m_idx+1}/5] seed={m_seed} | {len(boot_c)}/1454 concepts (80%) | bs={batch_size}",
            flush=True,
        )
        res_m = _train_one_unified_model(
            subjects=subjects,
            train_iter=train_iter,
            val_k4=val_k4,
            val_k1=val_k1,
            clip_val=clip_val,
            val_groups=val_groups,
            device=device,
            seed=m_seed,
            epochs=epochs,
            patience=8,
            lr=5e-4,
        )
        m_path = ens_dir / f"member_{m_idx}.pt"
        torch.save(
            {
                "member_idx": m_idx,
                "seed": m_seed,
                "n_bootstrap_concepts": len(boot_c),
                "bootstrap_concept_ids": boot_c,
                "model_kwargs": res_m["model_kwargs"],
                "subjects": res_m["subjects"],
                "best_epoch": res_m["best_epoch"],
                "backbone_state_dict": res_m["backbone_state_dict"],
                "adapters_state_dict": res_m["adapters_state_dict"],
                "val_metrics": res_m["best_eval"],
            },
            m_path,
        )
        member_paths.append(m_path)
        member_summaries.append(
            {
                "member_idx": m_idx,
                "seed": m_seed,
                "best_epoch": res_m["best_epoch"],
                "mean_k4": res_m["best_eval"]["mean_k4"],
                "mean_k1": res_m["best_eval"]["mean_k1"],
                "sub08_k4": res_m["best_eval"]["per_subject"]["sub-08"]["k4"],
                "sub08_k1": res_m["best_eval"]["per_subject"]["sub-08"]["k1"],
            }
        )

    del train_iter
    gc.collect()

    # Ensemble val evaluation + predictive uncertainty u_pred across 5 members.
    ens_per_subject: Dict[str, Dict[str, Dict[str, float]]] = {}
    sub08_u_pred_k4 = None
    sub08_miss_prob_k4 = None

    # Pre-compute normalized member predictions per (subject, k) loading each checkpoint once.
    member_preds: Dict[Tuple[str, str], List[np.ndarray]] = {
        (sub, k_name): [] for sub in subjects for k_name in ("k4", "k1")
    }
    for m_path in member_paths:
        ckpt = torch.load(m_path, map_location="cpu", weights_only=False)
        bb = BrainCLIP(**ckpt["model_kwargs"]).to(device).eval()
        bb.load_state_dict(ckpt["backbone_state_dict"])
        ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
        ads.load_state_dict(ckpt["adapters_state_dict"])

        with torch.inference_mode():
            for s_idx, sub in enumerate(subjects):
                ad = ads[s_idx]
                for k_name, arr in (("k4", val_k4[sub]), ("k1", val_k1[sub])):
                    cur_preds = []
                    for start in range(0, len(arr), 512):
                        xb = torch.from_numpy(arr[start : start + 512]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            cur_preds.append(bb(ad(xb)).float().cpu().numpy())
                    p_np = np.concatenate(cur_preds, axis=0)
                    p_np = p_np / np.clip(np.linalg.norm(p_np, axis=-1, keepdims=True), 1e-12, None)
                    member_preds[(sub, k_name)].append(p_np)
        del bb, ads

    for sub in subjects:
        ens_per_subject[sub] = {}
        for k_name, arr in (("k4", val_k4[sub]), ("k1", val_k1[sub])):
            stack_m = np.stack(member_preds[(sub, k_name)], axis=0)  # (5, 2000, 1024)
            z_ens = stack_m.mean(axis=0)
            z_ens = z_ens / np.clip(np.linalg.norm(z_ens, axis=-1, keepdims=True), 1e-12, None)
            ens_per_subject[sub][k_name] = _retrieval_200way(z_ens, clip_val, val_groups)

            if sub == "sub-08" and k_name == "k4":
                # Predictive disagreement u_pred = mean_m (1 - cos(z_m, z_ens))
                cos_to_mean = np.sum(stack_m * z_ens[None, :, :], axis=-1)  # (5, 2000)
                sub08_u_pred_k4 = np.mean(1.0 - cos_to_mean, axis=0)  # (2000,)

                # Compute per-image Top-1 retrieval miss rate across 20 random 200-way val draws.
                t_norm = clip_val / np.clip(np.linalg.norm(clip_val, axis=-1, keepdims=True), 1e-12, None)
                rng_draw = np.random.default_rng(42)
                miss_counts = np.zeros(len(arr), dtype=np.float32)
                trial_counts = np.zeros(len(arr), dtype=np.float32)
                for _ in range(50):
                    chosen = np.array([rng_draw.choice(grp) for grp in val_groups], dtype=np.int64)
                    sims = z_ens[chosen] @ t_norm[chosen].T
                    pred_top1 = np.argmax(sims, axis=1)
                    miss = (pred_top1 != np.arange(len(chosen))).astype(np.float32)
                    miss_counts[chosen] += miss
                    trial_counts[chosen] += 1.0
                valid_mask = trial_counts > 0
                sub08_miss_prob_k4 = (
                    sub08_u_pred_k4[valid_mask],
                    (miss_counts[valid_mask] / trial_counts[valid_mask]),
                    (miss_counts[valid_mask] >= 0.5 * trial_counts[valid_mask]).astype(np.int32),
                    sub08_snr[valid_mask],
                )

    assert sub08_u_pred_k4 is not None and sub08_miss_prob_k4 is not None
    u_val, miss_rate, miss_binary, snr_val = sub08_miss_prob_k4
    auroc_failure = float(roc_auc_score(miss_binary, u_val))
    spearman_u_snr, p_u_snr = spearmanr(u_val, snr_val)
    spearman_u_miss, p_u_miss = spearmanr(u_val, miss_rate)

    single_mean_k4 = {
        m: float(np.mean([s["mean_k4"][m] for s in member_summaries]))
        for m in ("top1", "top5", "cosine")
    }
    single_mean_k1 = {
        m: float(np.mean([s["mean_k1"][m] for s in member_summaries]))
        for m in ("top1", "top5", "cosine")
    }
    ens_mean_k4 = {
        m: float(np.mean([ens_per_subject[s]["k4"][m] for s in subjects]))
        for m in ("top1", "top5", "cosine")
    }
    ens_mean_k1 = {
        m: float(np.mean([ens_per_subject[s]["k1"][m] for s in subjects]))
        for m in ("top1", "top5", "cosine")
    }

    # Plot uncertainty figure.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    correct_u = u_val[miss_binary == 0]
    wrong_u = u_val[miss_binary == 1]
    axes[0].hist(correct_u, bins=30, alpha=0.65, density=True, label=f"Correct (mean={correct_u.mean():.4f})")
    axes[0].hist(wrong_u, bins=30, alpha=0.65, density=True, label=f"Incorrect (mean={wrong_u.mean():.4f})")
    axes[0].set_title(f"Ensemble Disagreement u_pred vs Miss (AUROC={auroc_failure:.3f})")
    axes[0].set_xlabel("Predictive Disagreement u_pred")
    axes[0].set_ylabel("Density")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Quintile plot of u_pred vs Top-1 accuracy and SNR.
    qs = np.quantile(u_val, np.linspace(0, 1, 6))
    acc_bins, snr_bins = [], []
    for i in range(5):
        m = (u_val >= qs[i]) & (u_val <= qs[i + 1] if i == 4 else u_val < qs[i + 1])
        acc_bins.append(100.0 * (1.0 - float(miss_rate[m].mean())))
        snr_bins.append(float(np.log10(snr_val[m].mean())))
    axes[1].bar([f"Q{i+1}" for i in range(5)], acc_bins, color="#2ca02c", alpha=0.8)
    axes[1].set_title(f"200-Way Acc by u_pred Quintile (r_SNR={spearman_u_snr:.3f})")
    axes[1].set_xlabel("u_pred Uncertainty Quintile (Low -> High)")
    axes[1].set_ylabel("200-Way Top-1 Accuracy (%)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase5_ensemble_uncertainty_val.png", bbox_inches="tight")
    plt.close(fig)

    peak_vram_gb = float(torch.cuda.max_memory_reserved() / (1024**3)) if device.type == "cuda" else 0.0
    out_json = {
        "mode": "ensemble",
        "n_members": len(ensemble_seeds),
        "seeds": ensemble_seeds,
        "bootstrap_concepts_per_member": n_boot,
        "peak_vram_reserved_gb": round(peak_vram_gb, 3),
        "single_member_avg_k4": single_mean_k4,
        "single_member_avg_k1": single_mean_k1,
        "ensemble_mean_k4": ens_mean_k4,
        "ensemble_mean_k1": ens_mean_k1,
        "sub08_single_avg_k4": {
            m: float(np.mean([s["sub08_k4"][m] for s in member_summaries]))
            for m in ("top1", "top5", "cosine")
        },
        "sub08_ensemble_k4": ens_per_subject["sub-08"]["k4"],
        "sub08_ensemble_k1": ens_per_subject["sub-08"]["k1"],
        "uncertainty_sub08_k4": {
            "mean_u_pred": float(u_val.mean()),
            "u_pred_correct_mean": float(correct_u.mean()),
            "u_pred_incorrect_mean": float(wrong_u.mean()),
            "failure_auroc": auroc_failure,
            "spearman_u_vs_miss_rate": float(spearman_u_miss),
            "spearman_u_vs_miss_p": float(p_u_miss),
            "spearman_u_vs_rep_snr": float(spearman_u_snr),
            "spearman_u_vs_rep_snr_p": float(p_u_snr),
        },
        "members": member_summaries,
        "ensemble_per_subject": ens_per_subject,
    }
    with (PATHS.metrics / "phase5_ensemble_val.json").open("w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(
        f"[Ensemble] Done! 10-sub k4 Top-1: single={single_mean_k4['top1']:.2f}% -> ens={ens_mean_k4['top1']:.2f}% | "
        f"sub-08 ens k4={ens_per_subject['sub-08']['k4']['top1']:.2f}% | AUROC={auroc_failure:.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: Multi-Subject Brain-CLIP Trainer.")
    parser.add_argument("--mode", choices=("unified", "ensemble"), required=True)
    parser.add_argument("--epochs", type=int, default=0, help="Optional epoch override (>0).")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("stage_multisubject.yaml")

    if args.mode == "unified":
        ep = args.epochs if args.epochs > 0 else 35
        run_unified_mode(cfg, device, epochs=ep)
    else:
        ep = args.epochs if args.epochs > 0 else 25
        run_ensemble_mode(cfg, device, epochs=ep)


if __name__ == "__main__":
    main()
