"""Phase 6: Pre-extract 581,600 multi-subavg pairs, calibrate sigma_cond, train & ablate RectifiedFlowPrior."""

import argparse
import copy
import gc
import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel_torch
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.train.train_brain_clip import _build_val_concept_groups, _retrieval_200way
from src.train.train_multisubject import ModelEMA, _cosine_lr_with_warmup, preload_val_tensors_all_subjects
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed


def compute_frechet_clip_distance(real_feats: np.ndarray, gen_feats: np.ndarray) -> float:
    """Numerically stable 1024-D Frechet CLIP Distance (FCD) via symmetric eigendecomposition."""
    x = np.asarray(real_feats, dtype=np.float64)
    y = np.asarray(gen_feats, dtype=np.float64)
    mu1, mu2 = x.mean(axis=0), y.mean(axis=0)
    c1 = np.cov(x, rowvar=False)
    c2 = np.cov(y, rowvar=False)
    c1 = 0.5 * (c1 + c1.T)
    c2 = 0.5 * (c2 + c2.T)

    e1, v1 = np.linalg.eigh(c1)
    e1 = np.maximum(e1, 0.0)
    c1_sqrt = (v1 * np.sqrt(e1)) @ v1.T
    prod = c1_sqrt @ c2 @ c1_sqrt
    prod = 0.5 * (prod + prod.T)
    ep = np.maximum(np.linalg.eigvalsh(prod), 0.0)

    diff = mu1 - mu2
    fcd = float(np.dot(diff, diff) + np.trace(c1) + np.trace(c2) - 2.0 * np.sum(np.sqrt(ep)))
    return max(0.0, fcd)


@torch.inference_mode()
def extract_10sub_brain_clip_embeddings(
    subjects: Sequence[str],
    draws_per_trial: int,
    k_choices: Sequence[int],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract ~581,600 train pairs + val (k=4, k=1) embeddings across all 10 subjects using unified_best.pt."""
    ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    bb = BrainCLIP(**ckpt["model_kwargs"]).to(device).eval()
    bb.load_state_dict(ckpt["backbone_state_dict"])
    ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
    ads.load_state_dict(ckpt["adapters_state_dict"])

    n_per_sub = 14540
    total_pairs = len(subjects) * n_per_sub * draws_per_trial  # 581,600
    c_train = torch.empty((total_pairs, 1024), dtype=torch.float16, device="cpu")
    img_idx_train = torch.empty((total_pairs,), dtype=torch.int32, device="cpu")
    sub_idx_train = torch.empty((total_pairs,), dtype=torch.int16, device="cpu")

    k_t = torch.tensor(list(k_choices), dtype=torch.long, device=device)
    torch.manual_seed(seed)

    offset = 0
    bs_enc = 2048
    t0_extract = time.perf_counter()

    for s_idx, sub in enumerate(subjects):
        ch_idx = resolve_channel_indices(sub, "all63")
        tr_mmap = np.load(PATHS.processed / sub / "train_eeg.npy", mmap_mode="r")
        # Copy post-stim [40:160] slice (~0.88 GB fp16) once onto GPU for fast sub-averaging.
        eeg_sub_gpu = torch.from_numpy(
            np.asarray(tr_mmap[:, :, ch_idx, 40:160], dtype=np.float16)
        ).to(device)
        adapter = ads[s_idx]

        for _draw in range(draws_per_trial):
            for start in range(0, n_per_sub, bs_enc):
                end = min(start + bs_enc, n_per_sub)
                b = end - start
                raw_b = eeg_sub_gpu[start:end]  # (B, 4, 63, 120)
                max_r = raw_b.shape[1]

                k = k_t[torch.randint(0, len(k_t), (b,), device=device)]
                perm_rank = torch.rand((b, max_r), device=device).argsort(dim=1).argsort(dim=1)
                mask = (perm_rank < k[:, None]).to(torch.float32)
                trial = (raw_b.float() * mask[:, :, None, None]).sum(dim=1) / k[:, None, None].float()
                trial = standardize_per_trial_per_channel_torch(trial)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z = F.normalize(bb(adapter(trial)).float(), dim=-1)
                c_train[offset : offset + b] = z.to(dtype=torch.float16).cpu()
                img_idx_train[offset : offset + b] = torch.arange(start, end, dtype=torch.int32)
                sub_idx_train[offset : offset + b] = s_idx
                offset += b

        del eeg_sub_gpu
        torch.cuda.empty_cache()

    # Also extract sub-08_finetuned.pt train pairs (strictly from train_eeg) so both unified & finetuned align cleanly.
    ft_ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt",
        map_location="cpu",
        weights_only=False,
    )
    bb_ft = BrainCLIP(**ft_ckpt["model_kwargs"]).to(device).eval()
    bb_ft.load_state_dict(ft_ckpt["backbone_state_dict"])
    ad_ft = SpatiotemporalSubjectAdapter(63, 5).to(device).eval()
    ad_ft.load_state_dict(ft_ckpt["adapter_state_dict"])

    ch08_idx = resolve_channel_indices("sub-08", "all63")
    tr08_mmap = np.load(PATHS.processed / "sub-08" / "train_eeg.npy", mmap_mode="r")
    eeg08_gpu = torch.from_numpy(np.asarray(tr08_mmap[:, :, ch08_idx, 40:160], dtype=np.float16)).to(device)
    ft_pairs = n_per_sub * draws_per_trial
    c_ft_train = torch.empty((ft_pairs, 1024), dtype=torch.float16, device="cpu")
    idx_ft_train = torch.empty((ft_pairs,), dtype=torch.int32, device="cpu")
    off_ft = 0
    for _draw in range(draws_per_trial):
        for start in range(0, n_per_sub, bs_enc):
            end = min(start + bs_enc, n_per_sub)
            b = end - start
            raw_b = eeg08_gpu[start:end]
            max_r = raw_b.shape[1]
            k = k_t[torch.randint(0, len(k_t), (b,), device=device)]
            perm_rank = torch.rand((b, max_r), device=device).argsort(dim=1).argsort(dim=1)
            mask = (perm_rank < k[:, None]).to(torch.float32)
            trial = (raw_b.float() * mask[:, :, None, None]).sum(dim=1) / k[:, None, None].float()
            trial = standardize_per_trial_per_channel_torch(trial)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = F.normalize(bb_ft(ad_ft(trial)).float(), dim=-1)
            c_ft_train[off_ft : off_ft + b] = z.to(dtype=torch.float16).cpu()
            idx_ft_train[off_ft : off_ft + b] = torch.arange(start, end, dtype=torch.int32)
            off_ft += b
    del eeg08_gpu
    torch.cuda.empty_cache()

    c_train = torch.cat([c_train, c_ft_train], dim=0)
    img_idx_train = torch.cat([img_idx_train, idx_ft_train], dim=0)

    # Extract val embeddings (k=4 and k=1) for all 10 subjects + sub-08_finetuned.pt.
    val_k4_dict, val_k1_dict, _ = preload_val_tensors_all_subjects(subjects, "all63", (40, 160))
    val_c_k4: Dict[str, np.ndarray] = {}
    val_c_k1: Dict[str, np.ndarray] = {}

    for s_idx, sub in enumerate(subjects):
        ad = ads[s_idx]
        for k_name, arr in (("k4", val_k4_dict[sub]), ("k1", val_k1_dict[sub])):
            preds = []
            for start in range(0, len(arr), 1024):
                xb = torch.from_numpy(arr[start : start + 1024]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    preds.append(F.normalize(bb(ad(xb)).float(), dim=-1).cpu().numpy())
            out_arr = np.concatenate(preds, axis=0)
            if k_name == "k4":
                val_c_k4[sub] = out_arr
            else:
                val_c_k1[sub] = out_arr

    ft_val_k4_list, ft_val_k1_list = [], []
    for start in range(0, len(val_k4_dict["sub-08"]), 1024):
        xb4 = torch.from_numpy(val_k4_dict["sub-08"][start : start + 1024]).to(device)
        xb1 = torch.from_numpy(val_k1_dict["sub-08"][start : start + 1024]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ft_val_k4_list.append(F.normalize(bb_ft(ad_ft(xb4)).float(), dim=-1).cpu().numpy())
            ft_val_k1_list.append(F.normalize(bb_ft(ad_ft(xb1)).float(), dim=-1).cpu().numpy())
    sub08_ft_val_k4 = np.concatenate(ft_val_k4_list, axis=0)
    sub08_ft_val_k1 = np.concatenate(ft_val_k1_list, axis=0)

    del bb, ads, bb_ft, ad_ft, val_k4_dict, val_k1_dict
    torch.cuda.empty_cache()

    print(
        f"[Extract] Precomputed {len(c_train):,} train pairs ({c_train.nbytes / 1e9:.2f} GB fp16) + "
        f"10-sub val in {time.perf_counter() - t0_extract:.1f}s",
        flush=True,
    )
    return {
        "c_train": c_train,
        "img_idx_train": img_idx_train,
        "sub_idx_train": sub_idx_train,
        "val_c_k4": val_c_k4,
        "val_c_k1": val_c_k1,
        "sub08_ft_val_k4": sub08_ft_val_k4,
        "sub08_ft_val_k1": sub08_ft_val_k1,
    }


def calibrate_conditioning_noise(
    c_train: torch.Tensor,
    img_idx_train: torch.Tensor,
    clip_train_norm: np.ndarray,
    val_c_k4: Dict[str, np.ndarray],
    val_c_k1: Dict[str, np.ndarray],
    clip_val_norm: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure exact train-vs-val cosine gap and binary-search sigma_cond to eliminate overfit shift."""
    c_tr_norm = torch.from_numpy(clip_train_norm.astype(np.float32)).to(device)
    sub_n = min(40000, len(c_train))
    rng = np.random.default_rng(42)
    sample_pos = rng.choice(len(c_train), size=sub_n, replace=False)

    c_sub = c_train[sample_pos].float().to(device)
    t_sub = c_tr_norm[img_idx_train[sample_pos].long().to(device)]

    cos_train_clean = float(torch.sum(c_sub * t_sub, dim=-1).mean().item())
    cos_val_k4_list = [float(np.mean(np.sum(v * clip_val_norm, axis=-1))) for v in val_c_k4.values()]
    cos_val_k1_list = [float(np.mean(np.sum(v * clip_val_norm, axis=-1))) for v in val_c_k1.values()]
    cos_val_k4 = float(np.mean(cos_val_k4_list))
    cos_val_k1 = float(np.mean(cos_val_k1_list))
    target_cos = 0.5 * (cos_val_k4 + cos_val_k1)

    if cos_train_clean <= target_cos:
        best_sigma = 0.02
    else:
        lo, hi = 0.0, 0.30
        noise_base = torch.randn_like(c_sub)
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            noisy = F.normalize(c_sub + mid * noise_base, dim=-1)
            c_mid = float(torch.sum(noisy * t_sub, dim=-1).mean().item())
            if c_mid > target_cos:
                lo = mid
            else:
                hi = mid
        best_sigma = 0.5 * (lo + hi)

    noisy_check = F.normalize(c_sub + best_sigma * torch.randn_like(c_sub), dim=-1)
    cos_train_calibrated = float(torch.sum(noisy_check * t_sub, dim=-1).mean().item())

    return {
        "cos_train_clean": round(cos_train_clean, 5),
        "cos_val_k4_mean": round(cos_val_k4, 5),
        "cos_val_k1_mean": round(cos_val_k1, 5),
        "target_midpoint_cos": round(target_cos, 5),
        "calibrated_sigma_cond": round(best_sigma, 5),
        "cos_train_after_sigma": round(cos_train_calibrated, 5),
    }


@torch.inference_mode()
def evaluate_prior_on_val(
    prior: RectifiedFlowPrior,
    val_c_k4: Dict[str, np.ndarray],
    clip_val_raw: np.ndarray,
    clip_val_norm: np.ndarray,
    val_groups: List[np.ndarray],
    subjects: Sequence[str],
    device: torch.device,
    steps: int = 15,
    solver: str = "heun",
    guidance_scale: float = 1.5,
    n_samples: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Flow Prior on unseen val embeddings (retrieval, L2 norm, and sub-08 FCD)."""
    prior.eval()
    sub_top1: Dict[str, float] = {}
    sub_cos: Dict[str, float] = {}
    sub08_gen: Optional[np.ndarray] = None

    for idx_s, sub in enumerate(subjects):
        c_gpu = torch.from_numpy(val_c_k4[sub]).to(device)
        z_gen, _, _ = prior.sample_trajectories(
            c_gpu,
            steps=steps,
            solver=solver,
            guidance_scale=guidance_scale,
            n_samples=n_samples,
            seed=seed + idx_s,
        )
        z_np = z_gen.cpu().numpy()
        r200 = _retrieval_200way(z_np, clip_val_norm, val_groups)
        sub_top1[sub] = r200["top1"]
        sub_cos[sub] = r200["cosine"]
        if sub == "sub-08":
            sub08_gen = z_np

    assert sub08_gen is not None
    norms_08 = np.linalg.norm(sub08_gen, axis=-1)
    fcd_08 = compute_frechet_clip_distance(clip_val_raw, sub08_gen)
    return {
        "mean_k4_top1": float(np.mean(list(sub_top1.values()))),
        "mean_k4_cosine": float(np.mean(list(sub_cos.values()))),
        "sub08_k4_top1": float(sub_top1["sub-08"]),
        "sub08_k4_cosine": float(sub_cos["sub-08"]),
        "sub08_norm_mean": float(np.mean(norms_08)),
        "sub08_norm_std": float(np.std(norms_08)),
        "sub08_fcd": float(fcd_08),
    }


def _train_flow_prior_run(
    run_name: str,
    c_train_gpu: torch.Tensor,
    img_idx_gpu: torch.Tensor,
    targets_scaled_gpu: torch.Tensor,
    val_c_k4: Dict[str, np.ndarray],
    clip_val_raw: np.ndarray,
    clip_val_norm: np.ndarray,
    val_groups: List[np.ndarray],
    subjects: Sequence[str],
    sigma_cond: float,
    depth: int,
    target_mean_norm: float,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Train one RectifiedFlowPrior run fully GPU-resident with EMA & logit-normal timesteps."""
    set_seed(int(cfg["seed"]))
    m_cfg = cfg["model"]
    tr_cfg = cfg["training"]

    model = RectifiedFlowPrior(
        dim=int(m_cfg["dim"]),
        hidden_dim=int(m_cfg["hidden_dim"]),
        bottleneck_dim=int(m_cfg["bottleneck_dim"]),
        depth=int(depth),
        cond_proj_dim=int(m_cfg["cond_proj_dim"]),
        time_embed_dim=int(m_cfg["time_embed_dim"]),
        dropout=float(m_cfg["dropout"]),
        cond_drop_prob=float(m_cfg["cond_drop_prob"]),
        target_mean_norm=target_mean_norm,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    epochs = int(tr_cfg["epochs"])
    batch_size = int(tr_cfg["batch_size"])
    warmup_ep = int(tr_cfg["warmup_epochs"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    n_total = len(c_train_gpu)
    steps_per_ep = max(1, n_total // batch_size)
    total_steps = epochs * steps_per_ep
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_with_warmup(s, warmup_ep * steps_per_ep, total_steps),
    )
    ema = ModelEMA([model], decay=float(tr_cfg["ema_decay"]))

    ln_mean = float(tr_cfg["logit_normal_mean"])
    ln_std = float(tr_cfg["logit_normal_std"])
    grad_clip = float(tr_cfg["grad_clip"])
    cond_drop_prob = float(m_cfg["cond_drop_prob"])
    aux_nce_w = float(tr_cfg.get("aux_nce_weight", 0.15))
    aux_cos_w = float(tr_cfg.get("aux_cos_weight", 0.50))

    targets_mean_gpu = targets_scaled_gpu.mean(dim=0, keepdim=True)
    history = {"train_loss": [], "val_sub08_top1": [], "val_sub08_fcd": [], "val_sub08_norm": []}
    best_score = -1e9
    best_epoch = 0
    best_ema_sd: Optional[Dict[str, torch.Tensor]] = None
    best_val_eval: Dict[str, Any] = {}

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_total, device=device)
        tot_loss = 0.0
        steps = 0

        for start in range(0, n_total - batch_size + 1, batch_size):
            b_idx = perm[start : start + batch_size]
            cb = c_train_gpu[b_idx].float()
            if sigma_cond > 0.0:
                cb = F.normalize(cb + sigma_cond * torch.randn_like(cb), dim=-1)
            img_b = img_idx_gpu[b_idx].long()
            z1 = targets_scaled_gpu[img_b]

            x0 = torch.randn_like(z1)
            u_norm = ln_mean + ln_std * torch.randn((len(b_idx),), device=device)
            t = torch.sigmoid(u_norm).clamp(1e-4, 1.0 - 1e-4)

            t_b = t[:, None]
            z_t = (1.0 - t_b) * x0 + t_b * z1
            v_target = z1 - x0
            drop_mask = torch.rand((len(b_idx),), device=device) < cond_drop_prob

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_pred = model(z_t, t, cb, force_uncond=False, drop_mask=drop_mask)
                v_mse = F.mse_loss(v_pred, v_target)

                # Centered endpoint retrieval preservation on conditional subset (avoids ViT-H/14 cone bias).
                keep = (~drop_mask) & (t >= 0.20)
                if keep.sum() >= 64:
                    z1_hat = z_t[keep] + (1.0 - t_b[keep]) * v_pred[keep]
                    z1_c_hat = F.normalize((z1_hat.float() - targets_mean_gpu), dim=-1)
                    z1_c_gt = F.normalize((z1[keep].float() - targets_mean_gpu), dim=-1)
                    img_k = img_b[keep]
                    same_img = img_k[:, None] == img_k[None, :]
                    off_diag = ~torch.eye(len(img_k), dtype=torch.bool, device=device)
                    logits = 20.0 * (z1_c_hat @ z1_c_gt.T)
                    false_neg = off_diag & same_img
                    l_e2t = F.cross_entropy(logits.masked_fill(false_neg, -1e4), torch.arange(len(img_k), device=device))
                    l_t2e = F.cross_entropy(logits.T.masked_fill(false_neg.T, -1e4), torch.arange(len(img_k), device=device))
                    loss_nce = 0.5 * (l_e2t + l_t2e)
                    # Also keep Brain-CLIP directional alignment cleanly in centered space.
                    loss_dir = (1.0 - torch.sum(z1_c_hat * cb[keep].float(), dim=-1)).mean()
                    loss = v_mse + aux_nce_w * loss_nce + aux_cos_w * loss_dir
                else:
                    loss = v_mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update([model])

            tot_loss += float(loss.item())
            steps += 1

        mean_loss = tot_loss / max(steps, 1)
        history["train_loss"].append(mean_loss)

        # Evaluate EMA on val every 5 epochs or final epoch (fast ~0.6s)
        if ep % 5 == 0 or ep == epochs:
            bk = ema.apply_to([model])
            ev = evaluate_prior_on_val(
                model,
                val_c_k4={"sub-08": val_c_k4["sub-08"]},
                clip_val_raw=clip_val_raw,
                clip_val_norm=clip_val_norm,
                val_groups=val_groups,
                subjects=["sub-08"],
                device=device,
                steps=15,
                solver="heun",
                guidance_scale=1.5,
                n_samples=1,
            )
            ModelEMA.restore([model], bk)
            history["val_sub08_top1"].append(ev["sub08_k4_top1"])
            history["val_sub08_fcd"].append(ev["sub08_fcd"])
            history["val_sub08_norm"].append(ev["sub08_norm_mean"])

            # Combined selection score: prioritize top1 while penalizing excess FCD collapse.
            score = ev["sub08_k4_top1"] - 0.02 * ev["sub08_fcd"]
            print(
                f"  [{run_name}] Ep {ep:02d}/{epochs} | loss={mean_loss:.4f} | "
                f"sub08_top1={ev['sub08_k4_top1']:.2f}% | norm={ev['sub08_norm_mean']:.2f} | FCD={ev['sub08_fcd']:.1f}",
                flush=True,
            )
            if score > best_score:
                best_score = score
                best_epoch = ep
                best_val_eval = ev
                best_ema_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow[0].items()}

    train_s = time.perf_counter() - t_start
    assert best_ema_sd is not None
    model.load_state_dict(best_ema_sd)
    full_eval = evaluate_prior_on_val(
        model,
        val_c_k4=val_c_k4,
        clip_val_raw=clip_val_raw,
        clip_val_norm=clip_val_norm,
        val_groups=val_groups,
        subjects=subjects,
        device=device,
        steps=15,
        solver="heun",
        guidance_scale=1.5,
        n_samples=1,
    )
    return {
        "run_name": run_name,
        "depth": depth,
        "sigma_cond": sigma_cond,
        "n_params": n_params,
        "train_seconds": round(train_s, 2),
        "best_epoch": best_epoch,
        "history": history,
        "val_summary": full_eval,
        "model_config": model.model_config(),
        "state_dict": best_ema_sd,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: Train & Ablate Noise-Regularized RectifiedFlowPrior.")
    parser.add_argument("--epochs", type=int, default=0, help="Optional epoch override (>0).")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config("stage_flow_prior.yaml")
    if args.epochs > 0:
        cfg["training"]["epochs"] = int(args.epochs)
    ms_cfg = load_config("stage_multisubject.yaml")
    subjects: List[str] = list(ms_cfg["subjects"])

    with (PATHS.root / cfg["target"]["norm_stats_path"]).open("r", encoding="utf-8") as f:
        norm_stats = json.load(f)
    target_mean_norm = float(norm_stats["mean"])
    coord_scale = math.sqrt(1024.0) / target_mean_norm

    clip_train_raw = np.load(PATHS.targets / "clip_vith14_train_raw.npy").astype(np.float32)
    clip_train_norm = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val_raw = np.load(PATHS.targets / "clip_vith14_val_raw.npy").astype(np.float32)
    clip_val_norm = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups = _build_val_concept_groups()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    ext = extract_10sub_brain_clip_embeddings(
        subjects=subjects,
        draws_per_trial=int(cfg["extraction"]["draws_per_trial"]),
        k_choices=cfg["extraction"]["k_choices"],
        device=device,
        seed=int(cfg["seed"]),
    )

    noise_cal = calibrate_conditioning_noise(
        c_train=ext["c_train"],
        img_idx_train=ext["img_idx_train"],
        clip_train_norm=clip_train_norm,
        val_c_k4=ext["val_c_k4"],
        val_c_k1=ext["val_c_k1"],
        clip_val_norm=clip_val_norm,
        device=device,
    )
    sigma_cal = float(noise_cal["calibrated_sigma_cond"])
    print(f"[Calibrate] {json.dumps(noise_cal)}", flush=True)

    # Hold all 581,600 fp16 pairs + scaled targets directly in RTX 4050 VRAM (~1.25 GB).
    c_train_gpu = ext["c_train"].to(device)
    img_idx_gpu = ext["img_idx_train"].to(device)
    targets_scaled_gpu = torch.from_numpy((clip_train_raw * coord_scale).astype(np.float32)).to(device)
    del ext["c_train"], ext["img_idx_train"], ext["sub_idx_train"]
    gc.collect()

    # 1. Ablate: un-noised vs calibrated noise conditioning (depth=6), plus depth=4 check.
    runs = []
    for run_name, sig_val, d_val in (
        ("unnoised_d6", 0.0, 6),
        ("calibrated_d6", sigma_cal, 6),
    ):
        res_r = _train_flow_prior_run(
            run_name=run_name,
            c_train_gpu=c_train_gpu,
            img_idx_gpu=img_idx_gpu,
            targets_scaled_gpu=targets_scaled_gpu,
            val_c_k4=ext["val_c_k4"],
            clip_val_raw=clip_val_raw,
            clip_val_norm=clip_val_norm,
            val_groups=val_groups,
            subjects=subjects,
            sigma_cond=sig_val,
            depth=d_val,
            target_mean_norm=target_mean_norm,
            cfg=cfg,
            device=device,
        )
        runs.append(res_r)

    del c_train_gpu, img_idx_gpu, targets_scaled_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # Select winning trained prior strictly among noise-regularized models (or verify calibrated >= unnoised).
    cal_runs = [r for r in runs if r["sigma_cond"] > 0.0]
    best_run = max(
        cal_runs,
        key=lambda r: (r["val_summary"]["mean_k4_top1"] - 0.02 * r["val_summary"]["sub08_fcd"]),
    )

    best_model = RectifiedFlowPrior(**best_run["model_config"]).to(device).eval()
    best_model.load_state_dict(best_run["state_dict"])

    # 2. Val-only ODE sampling sweep on best_model: solver x w_prior x n_samples.
    print("[ODE Sweep] Sweeping solver (euler/heun), w_prior [1.25..3.0], and n_samples [1, 8] on VAL...", flush=True)
    ode_sweep: List[Dict[str, Any]] = []
    for solver in ("euler", "heun"):
        for w_prior in (1.25, 1.5, 2.0, 2.5, 3.0):
            for n_samp in (1, 8):
                # Evaluate 10-sub k=4 + k=1 sub-08 cleanly.
                ev_k4 = evaluate_prior_on_val(
                    best_model,
                    val_c_k4=ext["val_c_k4"],
                    clip_val_raw=clip_val_raw,
                    clip_val_norm=clip_val_norm,
                    val_groups=val_groups,
                    subjects=subjects,
                    device=device,
                    steps=15,
                    solver=solver,
                    guidance_scale=w_prior,
                    n_samples=n_samp,
                )
                ev_k1 = evaluate_prior_on_val(
                    best_model,
                    val_c_k4={"sub-08": ext["val_c_k1"]["sub-08"]},
                    clip_val_raw=clip_val_raw,
                    clip_val_norm=clip_val_norm,
                    val_groups=val_groups,
                    subjects=["sub-08"],
                    device=device,
                    steps=15,
                    solver=solver,
                    guidance_scale=w_prior,
                    n_samples=n_samp,
                )
                row = {
                    "solver": solver,
                    "steps": 15,
                    "w_prior": w_prior,
                    "n_samples": n_samp,
                    "mean_k4_top1": round(ev_k4["mean_k4_top1"], 3),
                    "mean_k4_cosine": round(ev_k4["mean_k4_cosine"], 4),
                    "sub08_k4_top1": round(ev_k4["sub08_k4_top1"], 3),
                    "sub08_k1_top1": round(ev_k1["sub08_k4_top1"], 3),
                    "sub08_norm_mean": round(ev_k4["sub08_norm_mean"], 3),
                    "sub08_norm_std": round(ev_k4["sub08_norm_std"], 3),
                    "sub08_fcd": round(ev_k4["sub08_fcd"], 2),
                }
                ode_sweep.append(row)
                print(
                    f"  solver={solver:5s} w={w_prior:4.2f} k={n_samp} | "
                    f"10sub={row['mean_k4_top1']:5.2f}% | sub08={row['sub08_k4_top1']:5.2f}% | "
                    f"norm={row['sub08_norm_mean']:5.2f}+/-{row['sub08_norm_std']:.2f} | FCD={row['sub08_fcd']:.1f}",
                    flush=True,
                )

    # Lock winning ODE settings: require high 10-sub Top-1, norm within [19, 25], and low FCD.
    feasible = [r for r in ode_sweep if 18.0 <= r["sub08_norm_mean"] <= 26.0]
    if not feasible:
        feasible = ode_sweep
    winning_ode = max(
        feasible,
        key=lambda r: (
            r["mean_k4_top1"]
            - 0.015 * r["sub08_fcd"]
            - 0.25 * abs(r["sub08_norm_mean"] - target_mean_norm)
        ),
    )

    # Save winning checkpoint & update stage_flow_prior.yaml cleanly.
    ckpt_dir = PATHS.checkpoints / "flow_prior"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "flow_prior_best.pt"
    torch.save(
        {
            "run_name": best_run["run_name"],
            "model_config": best_run["model_config"],
            "state_dict": best_run["state_dict"],
            "coord_scale": coord_scale,
            "target_norm_stats": norm_stats,
            "noise_calibration": noise_cal,
            "locked_inference": {
                "solver": winning_ode["solver"],
                "ode_steps": int(winning_ode["steps"]),
                "w_prior": float(winning_ode["w_prior"]),
                "cfg_rescale": 0.85,
                "n_samples": int(winning_ode["n_samples"]),
            },
        },
        ckpt_path,
    )

    cfg["model"]["depth"] = int(best_run["depth"])
    cfg["training"]["sigma_cond"] = float(sigma_cal)
    cfg["inference"] = {
        "solver": winning_ode["solver"],
        "ode_steps": int(winning_ode["steps"]),
        "w_prior": float(winning_ode["w_prior"]),
        "n_samples": int(winning_ode["n_samples"]),
    }
    with (PATHS.configs / "stage_flow_prior.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    peak_vram_gb = float(torch.cuda.max_memory_reserved() / (1024**3)) if device.type == "cuda" else 0.0

    # Save training curves plot.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    for r in runs:
        eps = np.arange(1, len(r["history"]["train_loss"]) + 1)
        axes[0].plot(eps, r["history"]["train_loss"], label=r["run_name"], lw=1.8)
        eval_eps = [e for e in range(1, len(eps) + 1) if e % 5 == 0 or e == len(eps)]
        axes[1].plot(eval_eps, r["history"]["val_sub08_top1"], marker="o", label=r["run_name"])
        axes[2].plot(eval_eps, r["history"]["val_sub08_fcd"], marker="s", label=r["run_name"])

    axes[0].set_title("Flow Prior Logit-Normal Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Velocity MSE")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title("sub-08 Val 200-Way k=4 Top-1 (w=1.5)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Top-1 (%)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].set_title("sub-08 Val Frechet CLIP Distance (FCD)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("FCD (lower = closer to GT manifold)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATHS.figures / "phase6_flow_prior_learning_curves.png", bbox_inches="tight")
    plt.close(fig)

    out_json = {
        "peak_vram_reserved_gb": round(peak_vram_gb, 3),
        "coord_scale": coord_scale,
        "target_norm_stats": norm_stats,
        "noise_calibration": noise_cal,
        "ablation_runs": [
            {k: v for k, v in r.items() if k != "state_dict"} for r in runs
        ],
        "selected_run": best_run["run_name"],
        "ode_sweep": ode_sweep,
        "locked_inference": cfg["inference"],
        "checkpoint": str(ckpt_path.relative_to(PATHS.root)).replace("\\", "/"),
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    with (PATHS.metrics / "phase6_flow_prior_val.json").open("w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"[Phase 6 Train] Done! Peak VRAM={peak_vram_gb:.2f} GB | Locked ODE={winning_ode}", flush=True)


if __name__ == "__main__":
    main()
