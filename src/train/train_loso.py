"""Phase 5: Leave-One-Subject-Out (9 train vs sub-10 held-out) Zero-Shot & K-Shot Calibration."""

import argparse
import gc
import json
import time
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from src.data.dataloader import (
    VectorizedEEGBatchIterator,
    load_splits_and_concepts,
    standardize_per_trial_per_channel,
)
from src.models.adapters import FiLMAdapter, LowRankResidualAdapter, SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.train.train_brain_clip import _build_val_concept_groups, _compute_brain_clip_loss, _retrieval_200way
from src.train.train_multisubject import (
    ModelEMA,
    _cosine_lr_with_warmup,
    apply_subject_adapters,
    evaluate_multisubject_val,
    preload_val_tensors_all_subjects,
)
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed


def fit_kshot_mvnn_whitener(
    kshot_epochs: np.ndarray,
    eig_floor: float = 1e-5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fit symmetric positive-definite Ledoit-Wolf whitener strictly on K train trials.

    ``kshot_epochs`` has shape ``(K, R, C, T)`` drawn strictly from ``train_eeg.npy``.
    No validation or test statistics are ever touched.
    """
    k_n, r_n, c_n, t_n = kshot_epochs.shape
    # Center each condition/repetition or fit across concatenated samples per channel.
    x_flat = np.asarray(kshot_epochs, dtype=np.float64).transpose(0, 1, 3, 2).reshape(-1, c_n)
    # Subsample uniformly if huge so LedoitWolf is instant while retaining all channels.
    if len(x_flat) > 20000:
        idx = np.linspace(0, len(x_flat) - 1, 20000, dtype=np.int64)
        x_flat = x_flat[idx]

    lw = LedoitWolf(assume_centered=False).fit(x_flat)
    cov = 0.5 * (lw.covariance_ + lw.covariance_.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    floor_val = max(float(eig_floor) * float(np.max(eigvals)), 1e-12)
    eigvals_clamped = np.maximum(eigvals, floor_val)
    whitener = (eigvecs / np.sqrt(eigvals_clamped)) @ eigvecs.T
    whitener = 0.5 * (whitener + whitener.T)

    w_eigs = np.linalg.eigvalsh(whitener)
    stats = {
        "n_samples_used": int(len(x_flat)),
        "cov_min_eig": float(np.min(eigvals_clamped)),
        "whitener_min_eig": float(np.min(w_eigs)),
        "whitener_sym_err": float(np.max(np.abs(whitener - whitener.T))),
    }
    return whitener.astype(np.float32), stats


def _apply_whitener_and_standardize(
    eeg_raw: np.ndarray,
    whitener: np.ndarray,
    time_slice: Tuple[int, int] = (40, 160),
) -> np.ndarray:
    """Apply `(C, C)` whitener across channel dim of `(N, C, T)` or `(N, R, C, T)`, slice, and post-avg std."""
    t0, t1 = time_slice
    if eeg_raw.ndim == 4:
        avg = np.mean(eeg_raw[..., t0:t1], axis=1, dtype=np.float32)
    else:
        avg = np.asarray(eeg_raw[..., t0:t1], dtype=np.float32)
    whitened = np.einsum("cd,ndt->nct", whitener, avg).astype(np.float32)
    return standardize_per_trial_per_channel(whitened)


@torch.inference_mode()
def _eval_heldout_adapter(
    backbone: BrainCLIP,
    adapter: nn.Module,
    val_k4_np: np.ndarray,
    val_k1_np: np.ndarray,
    clip_val: np.ndarray,
    val_groups: List[np.ndarray],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    backbone.eval()
    adapter.eval()
    out: Dict[str, Dict[str, float]] = {}
    for k_name, arr in (("k4", val_k4_np), ("k1", val_k1_np)):
        preds = []
        for start in range(0, len(arr), 512):
            xb = torch.from_numpy(arr[start : start + 512]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds.append(backbone(adapter(xb)).float().cpu().numpy())
        p_arr = np.concatenate(preds, axis=0)
        out[k_name] = _retrieval_200way(p_arr, clip_val, val_groups)
    return out


class MeanAdapter(nn.Module):
    """Average weights across all 9 source adapters for zero-shot held-out baseline."""

    def __init__(self, source_adapters: nn.ModuleList) -> None:
        super().__init__()
        self.adapter = SpatiotemporalSubjectAdapter(63, 5)
        mean_sd: Dict[str, torch.Tensor] = {}
        sds = [a.state_dict() for a in source_adapters]
        for k in sds[0].keys():
            mean_sd[k] = torch.stack([sd[k].float() for sd in sds], dim=0).mean(dim=0)
        self.adapter.load_state_dict(mean_sd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.adapter(x)


def _calibrate_adapter_kshot(
    backbone: BrainCLIP,
    adapter_cls: str,
    x_k: np.ndarray,
    y_k: np.ndarray,
    cids_k: np.ndarray,
    device: torch.device,
    seed: int,
    steps: int = 80,
) -> nn.Module:
    """Freeze 9-subject backbone and adapt lightweight target-subject module on K trials."""
    set_seed(seed)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    if adapter_cls == "film":
        adapter: nn.Module = FiLMAdapter(63).to(device)
        lr = 3e-2
        reg_w = 1e-2
    elif adapter_cls == "lowrank":
        adapter = LowRankResidualAdapter(63, rank=4, use_temporal_shift=False).to(device)
        lr = 1e-2
        reg_w = 5e-3
    elif adapter_cls == "spatiotemporal":
        adapter = SpatiotemporalSubjectAdapter(63, kernel_size=5).to(device)
        lr = 5e-3
        reg_w = 1e-2
    else:
        raise ValueError(adapter_cls)

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-2)
    xt = torch.from_numpy(x_k).to(device)
    yt = F.normalize(torch.from_numpy(y_k).to(device), dim=-1)
    ct = torch.from_numpy(cids_k).to(device)

    for _step in range(steps):
        adapter.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_eeg = backbone(adapter(xt))
            loss = _compute_brain_clip_loss(
                z_eeg=z_eeg,
                z_clip=yt,
                concept_ids=ct,
                logit_scale=backbone.clamped_logit_scale(),
                loss_type="masked",
                alpha=0.15,
                soft_temp=0.07,
                sim_mask_threshold=0.85,
                aux_cos_weight=0.1,
            ) + reg_w * adapter.identity_reg_loss()
        loss.backward()
        optimizer.step()

    return adapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: LOSO 9-vs-1 Zero-Shot & Calibration.")
    parser.add_argument("--heldout", type=str, default="sub-10")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = load_config("stage_multisubject.yaml")
    seed = int(cfg["seed"])
    set_seed(seed)

    all_subjects: List[str] = list(cfg["subjects"])
    heldout = args.heldout
    train_subjects = [s for s in all_subjects if s != heldout]
    batch_size = int(cfg.get("hardware", {}).get("optimal_batch_size", 512))

    clip_train = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    _, train_cids, _ = load_splits_and_concepts("train")
    train_cids_arr = np.asarray(train_cids, dtype=np.int64)
    val_groups = _build_val_concept_groups()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[LOSO] Training 9-subject backbone on {train_subjects} (excluding {heldout})...", flush=True)
    val_k4_9, val_k1_9, _ = preload_val_tensors_all_subjects(train_subjects, "all63", (40, 160))
    train_iter = VectorizedEEGBatchIterator(
        subjects=train_subjects,
        split="train",
        target_array=clip_train,
        channel_mode="all63",
        time_slice=(40, 160),
        batch_size=batch_size,
        drop_last=True,
        concept_unique=True,
        random_subavg=True,
        k_choices=(1, 2, 3, 4),
        resident="pinned",
        device=device,
        seed=seed,
    )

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
    adapters = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in train_subjects]).to(device)
    modules = [backbone, adapters]

    opt = torch.optim.AdamW(
        [
            {"params": backbone.parameters(), "lr": 5e-4, "weight_decay": 5e-2},
            {"params": adapters.parameters(), "lr": 5e-4, "weight_decay": 1e-2},
        ]
    )
    steps_per_ep = max(1, len(train_iter))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: _cosine_lr_with_warmup(s, 3 * steps_per_ep, args.epochs * steps_per_ep)
    )
    ema = ModelEMA(modules, decay=0.995)

    best_score = -1.0
    best_ep = 0
    best_eval_9: Dict[str, Any] = {}
    best_bb_sd = None
    best_ad_sd = None
    no_imp = 0

    for ep in range(1, args.epochs + 1):
        backbone.train()
        adapters.train()
        t0 = time.perf_counter()
        tot_loss = 0.0
        steps = 0
        for batch in train_iter:
            xb = batch["eeg"]
            yb = F.normalize(batch["target"], dim=-1)
            cids = batch["concept_id"]
            sids = batch["subject_id"]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_ad = apply_subject_adapters(xb, sids, adapters)
                z = backbone(x_ad)
                loss = _compute_brain_clip_loss(
                    z, yb, cids, backbone.clamped_logit_scale(),
                    "masked", 0.15, 0.07, 0.85, 0.1,
                ) + 1e-4 * sum(a.identity_reg_loss() for a in adapters) / len(adapters)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(adapters.parameters()), 1.0)
            opt.step()
            sched.step()
            ema.update(modules)
            tot_loss += float(loss.item())
            steps += 1

        bk = ema.apply_to(modules)
        v9 = evaluate_multisubject_val(
            backbone, adapters, train_subjects, val_k4_9, val_k1_9, clip_val, val_groups, device
        )
        ModelEMA.restore(modules, bk)
        sc = v9["mean_k4"]["top1"]
        print(
            f"  [LOSO-9Sub] Ep {ep:02d}/{args.epochs} ({time.perf_counter()-t0:.1f}s) | "
            f"loss={tot_loss/max(steps,1):.4f} | 9sub_mean_k4={sc:.2f}%",
            flush=True,
        )
        if sc > best_score:
            best_score = sc
            best_ep = ep
            best_eval_9 = v9
            best_bb_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow[0].items()}
            best_ad_sd = {k: v.detach().cpu().clone() for k, v in ema.shadow[1].items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 10:
                break

    del train_iter, val_k4_9, val_k1_9
    gc.collect()

    assert best_bb_sd is not None and best_ad_sd is not None
    backbone.load_state_dict(best_bb_sd)
    adapters.load_state_dict(best_ad_sd)

    loso_dir = PATHS.checkpoints / "loso"
    loso_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "heldout": heldout,
            "train_subjects": train_subjects,
            "model_kwargs": model_kwargs,
            "best_epoch": best_ep,
            "backbone_state_dict": best_bb_sd,
            "adapters_state_dict": best_ad_sd,
            "val_9sub": best_eval_9,
        },
        loso_dir / "backbone_9sub.pt",
    )

    # Zero-shot evaluation on held-out sub-10 val_eeg (strictly post-avg per-trial std, zero sub-10 stats).
    val_k4_10, val_k1_10, _ = preload_val_tensors_all_subjects([heldout], "all63", (40, 160))
    id_adapter = nn.Identity().to(device)
    mean_adapter = MeanAdapter(adapters).to(device)

    zero_shot_identity = _eval_heldout_adapter(
        backbone, id_adapter, val_k4_10[heldout], val_k1_10[heldout], clip_val, val_groups, device
    )
    zero_shot_mean = _eval_heldout_adapter(
        backbone, mean_adapter, val_k4_10[heldout], val_k1_10[heldout], clip_val, val_groups, device
    )
    print(
        f"[LOSO Zero-Shot {heldout}] Identity k4={zero_shot_identity['k4']['top1']:.2f}% | "
        f"MeanAdapter k4={zero_shot_mean['k4']['top1']:.2f}%",
        flush=True,
    )

    # Leak-free K-shot calibration across 3 random draws strictly from heldout train_eeg.
    held_train_mmap = np.load(PATHS.processed / heldout / "train_eeg.npy", mmap_mode="r")
    held_val_mmap = np.load(PATHS.processed / heldout / "val_eeg.npy", mmap_mode="r")
    val_raw_k4 = np.mean(held_val_mmap[:, :4], axis=1, dtype=np.float32)  # (2000, 63, 200)
    val_raw_k1 = np.asarray(held_val_mmap[:, 0], dtype=np.float32)

    calib_configs = [
        ("film", 20), ("film", 50), ("film", 200),
        ("lowrank", 20), ("lowrank", 50), ("lowrank", 200),
        ("spatiotemporal", 200),
    ]
    calib_results: Dict[str, Any] = {}
    draw_seeds = [42, 142, 242]

    for ad_type, k_shots in calib_configs:
        key = f"{ad_type}_K{k_shots}"
        draws_metrics = []
        last_adapter = None
        for d_i, d_seed in enumerate(draw_seeds):
            rng_d = np.random.default_rng(d_seed)
            # Stratified across concepts if possible, else uniform random without replacement from train concepts.
            idx_k = np.sort(rng_d.choice(len(held_train_mmap), size=k_shots, replace=False))
            k_epochs = np.asarray(held_train_mmap[idx_k], dtype=np.float32)  # (K, 4, 63, 200)

            # Fit fresh LedoitWolf MVNN (eig_floor=1e-5) strictly on K train trials.
            whitener_k, w_stats = fit_kshot_mvnn_whitener(k_epochs, eig_floor=1e-5)

            x_k_std = _apply_whitener_and_standardize(k_epochs, whitener_k, (40, 160))
            v_k4_std = _apply_whitener_and_standardize(val_raw_k4, whitener_k, (40, 160))
            v_k1_std = _apply_whitener_and_standardize(val_raw_k1, whitener_k, (40, 160))

            # Calibration loss runs on standardized K-shot trials vs CLIP train targets of idx_k.
            ad_m = _calibrate_adapter_kshot(
                backbone=backbone,
                adapter_cls=ad_type,
                x_k=x_k_std,
                y_k=clip_train[idx_k],
                cids_k=train_cids_arr[idx_k],
                device=device,
                seed=d_seed,
            )
            ev = _eval_heldout_adapter(
                backbone, ad_m, v_k4_std, v_k1_std, clip_val, val_groups, device
            )
            draws_metrics.append({"draw_seed": d_seed, "whitener_stats": w_stats, **ev})
            if d_i == len(draw_seeds) - 1:
                last_adapter = ad_m

        assert last_adapter is not None
        torch.save(
            {
                "adapter_type": ad_type,
                "k_shots": k_shots,
                "heldout": heldout,
                "adapter_state_dict": {k: v.detach().cpu().clone() for k, v in last_adapter.state_dict().items()},
                "draws": draws_metrics,
            },
            loso_dir / f"{key}.pt",
        )
        k4_t1s = [d["k4"]["top1"] for d in draws_metrics]
        k1_t1s = [d["k1"]["top1"] for d in draws_metrics]
        calib_results[key] = {
            "adapter_type": ad_type,
            "k_shots": k_shots,
            "k4_top1_mean": float(np.mean(k4_t1s)),
            "k4_top1_std": float(np.std(k4_t1s)),
            "k4_top5_mean": float(np.mean([d["k4"]["top5"] for d in draws_metrics])),
            "k1_top1_mean": float(np.mean(k1_t1s)),
            "k1_top1_std": float(np.std(k1_t1s)),
            "draws": draws_metrics,
        }
        print(
            f"  [LOSO {key:18s}] val k4 Top-1 = {calib_results[key]['k4_top1_mean']:5.2f}% "
            f"+/- {calib_results[key]['k4_top1_std']:.2f}%",
            flush=True,
        )

    # Plot calibration curve.
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    ks = [0, 20, 50, 200]
    zs_id_t1 = zero_shot_identity["k4"]["top1"]
    zs_mean_t1 = zero_shot_mean["k4"]["top1"]

    film_y = [zs_id_t1] + [calib_results[f"film_K{k}"]["k4_top1_mean"] for k in (20, 50, 200)]
    film_e = [0.0] + [calib_results[f"film_K{k}"]["k4_top1_std"] for k in (20, 50, 200)]
    lr_y = [zs_id_t1] + [calib_results[f"lowrank_K{k}"]["k4_top1_mean"] for k in (20, 50, 200)]
    lr_e = [0.0] + [calib_results[f"lowrank_K{k}"]["k4_top1_std"] for k in (20, 50, 200)]

    ax.errorbar(ks, film_y, yerr=film_e, marker="o", lw=2, label="FiLM Adapter (126 params)")
    ax.errorbar(ks, lr_y, yerr=lr_e, marker="s", lw=2, label="LowRank Adapter (504 params)")
    ax.scatter([200], [calib_results["spatiotemporal_K200"]["k4_top1_mean"]], marker="^", s=90, color="#d62728",
               label=f"Spatiotemporal K=200 ({calib_results['spatiotemporal_K200']['k4_top1_mean']:.2f}%)")
    ax.axhline(zs_mean_t1, color="gray", ls="--", label=f"Zero-Shot Mean Adapter ({zs_mean_t1:.2f}%)")
    ax.axhline(0.5, color="black", ls=":", label="Chance (0.50%)")
    ax.set_xticks(ks)
    ax.set_xticklabels(["0 (Zero-Shot)", "20", "50", "200"])
    ax.set_xlabel(f"Target Subject ({heldout}) Calibration Trials (K)")
    ax.set_ylabel("200-Way Val k=4 Top-1 (%)")
    ax.set_title(f"LOSO Transfer Curve (9 Train Subjects -> Held-Out {heldout})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase5_loso_calibration_curve.png", bbox_inches="tight")
    plt.close(fig)

    peak_vram_gb = float(torch.cuda.max_memory_reserved() / (1024**3)) if device.type == "cuda" else 0.0
    out_metrics = {
        "heldout": heldout,
        "train_subjects": train_subjects,
        "best_epoch_9sub": best_ep,
        "val_9sub": best_eval_9,
        "peak_vram_reserved_gb": round(peak_vram_gb, 3),
        "zero_shot": {
            "identity": zero_shot_identity,
            "mean_adapter": zero_shot_mean,
        },
        "calibration": calib_results,
    }
    with (PATHS.metrics / "phase5_loso_val.json").open("w", encoding="utf-8") as f:
        json.dump(out_metrics, f, indent=2)
    print(f"[LOSO] Saved LOSO metrics to {PATHS.metrics / 'phase5_loso_val.json'}", flush=True)


if __name__ == "__main__":
    main()
