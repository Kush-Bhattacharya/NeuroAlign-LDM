"""Phase 4C: Train compact Pilot Brain-CLIP on sub-08 with GPU-resident vectorized batching."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.dataloader import (
    VectorizedEEGBatchIterator,
    resolve_channel_indices,
    standardize_per_trial_per_channel,
)
from src.models.brain_clip import BrainCLIP
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed


def _build_val_concept_groups() -> List[np.ndarray]:
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    groups: Dict[str, List[int]] = {}
    for pos, rel in enumerate(splits["val"]["image_paths"]):
        concept = Path(rel).parent.name
        groups.setdefault(concept, []).append(pos)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values()]


def _retrieval_200way(
    preds: np.ndarray,
    targets: np.ndarray,
    concept_groups: List[np.ndarray],
    n_draws: int = 20,
    seed: int = 42,
) -> Dict[str, float]:
    p_norm = preds / np.clip(np.linalg.norm(preds, axis=-1, keepdims=True), 1e-12, None)
    t_norm = targets / np.clip(np.linalg.norm(targets, axis=-1, keepdims=True), 1e-12, None)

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


def _compute_brain_clip_loss(
    z_eeg: torch.Tensor,
    z_clip: torch.Tensor,
    concept_ids: torch.Tensor,
    logit_scale: torch.Tensor,
    loss_type: str,
    alpha: float,
    soft_temp: float,
    sim_mask_threshold: float,
    aux_cos_weight: float,
) -> torch.Tensor:
    logits = logit_scale * (z_eeg @ z_clip.T)  # (B, B)
    b = logits.shape[0]
    labels = torch.arange(b, device=logits.device)

    if loss_type == "hard":
        loss_e2c = F.cross_entropy(logits, labels)
        loss_c2e = F.cross_entropy(logits.T, labels)
        main_loss = 0.5 * (loss_e2c + loss_c2e)
    elif loss_type == "masked":
        same_concept = concept_ids[:, None] == concept_ids[None, :]
        clip_sim = z_clip @ z_clip.T
        off_diag = ~torch.eye(b, dtype=torch.bool, device=logits.device)
        false_neg_mask = off_diag & (same_concept | (clip_sim > sim_mask_threshold))
        masked_logits = logits.masked_fill(false_neg_mask, -1e4)
        masked_logits_t = logits.T.masked_fill(false_neg_mask.T, -1e4)
        loss_e2c = F.cross_entropy(masked_logits, labels)
        loss_c2e = F.cross_entropy(masked_logits_t, labels)
        main_loss = 0.5 * (loss_e2c + loss_c2e)
    elif loss_type == "soft":
        with torch.no_grad():
            eye = torch.eye(b, device=logits.device, dtype=torch.float32)
            clip_logits = (z_clip.float() @ z_clip.float().T) / soft_temp
            soft_t = F.softmax(clip_logits, dim=-1)
            target_dist = (1.0 - alpha) * eye + alpha * soft_t
        log_p_e2c = F.log_softmax(logits.float(), dim=-1)
        log_p_c2e = F.log_softmax(logits.T.float(), dim=-1)
        loss_e2c = -(target_dist * log_p_e2c).sum(dim=-1).mean()
        loss_c2e = -(target_dist * log_p_c2e).sum(dim=-1).mean()
        main_loss = 0.5 * (loss_e2c + loss_c2e)
    else:
        raise ValueError(f"Unknown loss_type='{loss_type}'")

    if aux_cos_weight > 0.0:
        cos_loss = (1.0 - torch.sum(z_eeg * z_clip, dim=-1)).mean()
        return main_loss + aux_cos_weight * cos_loss
    return main_loss


@torch.inference_mode()
def _evaluate_val(
    model: BrainCLIP,
    val_eeg_gpu: torch.Tensor,
    clip_val: np.ndarray,
    val_groups: List[np.ndarray],
    batch_size: int = 512,
) -> Dict[str, float]:
    model.eval()
    preds = []
    for start in range(0, len(val_eeg_gpu), batch_size):
        xb = val_eeg_gpu[start : start + batch_size]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            preds.append(model(xb).float().cpu().numpy())
    pred_arr = np.concatenate(preds, axis=0)
    return _retrieval_200way(pred_arr, clip_val, val_groups)


def _prepare_val_tensors(
    subject: str,
    channel_mode: str,
    time_slice: Tuple[int, int],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sub_dir = PATHS.processed / subject
    val_mmap = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    ch_idx = resolve_channel_indices(subject, channel_mode)
    t0, t1 = time_slice

    val_k4 = standardize_per_trial_per_channel(
        np.mean(val_mmap[:, :4][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
    )
    val_k1 = standardize_per_trial_per_channel(
        np.asarray(val_mmap[:, 0, ch_idx, t0:t1], dtype=np.float32)
    )
    return torch.from_numpy(val_k4).to(device), torch.from_numpy(val_k1).to(device)


def run_single_experiment(
    run_name: str,
    subject: str,
    cfg: Dict[str, Any],
    clip_train: np.ndarray,
    clip_val: np.ndarray,
    val_groups: List[np.ndarray],
    loss_type: str,
    aux_cos_weight: float,
    channel_mode: str,
    time_jitter: int,
    ch_dropout: float,
    device: torch.device,
    resident: str = "cuda",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train one Brain-CLIP ablation run using VectorizedEEGBatchIterator."""
    seed = int(cfg["seed"])
    set_seed(seed)

    t0, t1 = [int(v) for v in cfg["window"]["sample_slice"]]
    time_slice = (t0, t1)
    tr_cfg = cfg["training"]
    m_cfg = cfg["model"]
    ab_cfg = cfg["ablations"]

    batch_iter = VectorizedEEGBatchIterator(
        subjects=subject,
        split="train",
        target_array=clip_train,
        channel_mode=channel_mode,
        time_slice=time_slice,
        batch_size=int(tr_cfg["batch_size"]),
        drop_last=True,
        concept_unique=True,
        random_subavg=True,
        k_choices=tr_cfg["k_choices"],
        time_jitter=time_jitter,
        ch_dropout=ch_dropout,
        resident=resident,
        device=device,
        seed=seed,
    )

    val_k4_gpu, val_k1_gpu = _prepare_val_tensors(subject, channel_mode, time_slice, device)

    in_channels = 63 if channel_mode == "all63" else 17
    model_kwargs = {
        "in_channels": in_channels,
        "d_model": int(m_cfg["d_model"]),
        "n_heads": int(m_cfg["n_heads"]),
        "n_layers": int(m_cfg["n_layers"]),
        "dim_feedforward": int(m_cfg["dim_feedforward"]),
        "dropout": float(m_cfg["dropout"]),
        "out_dim": int(m_cfg["out_dim"]),
        "patch_kernel": int(m_cfg["patch_kernel"]),
        "patch_stride": int(m_cfg["patch_stride"]),
        "n_times": t1 - t0,
        "init_temperature": float(m_cfg["init_temperature"]),
    }
    model = BrainCLIP(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    epochs = int(tr_cfg["epochs"])
    patience = int(tr_cfg["patience"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(tr_cfg["min_lr"])
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_k4_top1": [],
        "val_k4_top5": [],
        "val_k1_top1": [],
    }
    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_val_k4: Dict[str, float] = {}
    best_val_k1: Dict[str, float] = {}
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        data_wait_s = 0.0
        compute_s = 0.0

        t_prev = time.perf_counter()
        for batch in batch_iter:
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            data_wait_s += time.perf_counter() - t_prev

            t_c0 = time.perf_counter()
            xb = batch["eeg"]
            yb = F.normalize(batch["target"], dim=-1)
            cids = batch["concept_id"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_eeg = model(xb)
                loss = _compute_brain_clip_loss(
                    z_eeg=z_eeg,
                    z_clip=yb,
                    concept_ids=cids,
                    logit_scale=model.clamped_logit_scale(),
                    loss_type=loss_type,
                    alpha=float(ab_cfg["soft_alpha"]),
                    soft_temp=float(ab_cfg["soft_temperature"]),
                    sim_mask_threshold=float(ab_cfg["sim_mask_threshold"]),
                    aux_cos_weight=aux_cos_weight,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["grad_clip"]))
            optimizer.step()
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            compute_s += time.perf_counter() - t_c0
            total_loss += float(loss.item())
            steps += 1
            t_prev = time.perf_counter()

        if epoch == 1:
            peak_ep1 = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  [{run_name:24s} ep1] data_wait={data_wait_s*1e3:.1f} ms | "
                f"gpu_compute={compute_s*1e3:.1f} ms | peak_vram={peak_ep1:.2f} GB",
                flush=True,
            )

        scheduler.step()
        avg_loss = total_loss / max(steps, 1)

        k4_res = _evaluate_val(model, val_k4_gpu, clip_val, val_groups)
        k1_res = _evaluate_val(model, val_k1_gpu, clip_val, val_groups)

        history["train_loss"].append(avg_loss)
        history["val_k4_top1"].append(k4_res["top1"])
        history["val_k4_top5"].append(k4_res["top5"])
        history["val_k1_top1"].append(k1_res["top1"])

        score = (k4_res["top1"], k4_res["top5"])
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_k4 = k4_res
            best_val_k1 = k1_res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    del batch_iter, val_k4_gpu, val_k1_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert best_state is not None
    print(
        f"  [{run_name:30s}] params={n_params/1e6:.2f}M | ep={best_epoch:2d} | "
        f"val_k4 Top1={best_val_k4['top1']:.2f}% Top5={best_val_k4['top5']:.2f}% | "
        f"val_k1 Top1={best_val_k1['top1']:.2f}% Top5={best_val_k1['top5']:.2f}%",
        flush=True,
    )

    metrics = {
        "run_name": run_name,
        "n_params": int(n_params),
        "loss_type": loss_type,
        "aux_cos_weight": aux_cos_weight,
        "channel_mode": channel_mode,
        "time_jitter": time_jitter,
        "ch_dropout": ch_dropout,
        "best_epoch": best_epoch,
        "val_k4": best_val_k4,
        "val_k1": best_val_k1,
        "history": history,
    }
    ckpt = {
        "run_name": run_name,
        "subject": subject,
        "model_config": model_kwargs,
        "channel_mode": channel_mode,
        "time_slice": [t0, t1],
        "loss_config": {"loss_type": loss_type, "aux_cos_weight": aux_cos_weight},
        "aug_config": {"time_jitter": time_jitter, "ch_dropout": ch_dropout},
        "best_epoch": best_epoch,
        "val_k4": best_val_k4,
        "val_k1": best_val_k1,
        "state_dict": best_state,
    }
    return metrics, ckpt


def _plot_learning_curves(
    loss_runs: List[Dict[str, Any]],
    chan_aug_runs: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=150)

    for r in loss_runs:
        h = r["history"]
        ep = np.arange(1, len(h["train_loss"]) + 1)
        axes[0, 0].plot(ep, h["train_loss"], lw=1.6, label=r["run_name"])
        axes[0, 1].plot(ep, h["val_k4_top1"], lw=1.6, label=f"{r['run_name']} ({r['val_k4']['top1']:.1f}%)")
    axes[0, 0].set_title("4C Loss Ablation (63 ch): Train Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].set_title("4C Loss Ablation (63 ch): Val k=4 200-Way Top-1 (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Top-1 (%)")
    axes[0, 1].legend(fontsize=7)
    axes[0, 1].grid(alpha=0.25)

    for r in chan_aug_runs:
        h = r["history"]
        ep = np.arange(1, len(h["val_k4_top1"]) + 1)
        axes[1, 0].plot(ep, h["val_k4_top1"], lw=1.8, label=f"{r['run_name']} ({r['val_k4']['top1']:.1f}%)")
        axes[1, 1].plot(ep, h["val_k1_top1"], lw=1.8, label=f"{r['run_name']} ({r['val_k1']['top1']:.1f}%)")
    axes[1, 0].set_title("4C Channel & Aug Ablation: Val k=4 Top-1 (%)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Top-1 (%)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].set_title("4C Channel & Aug Ablation: Val k=1 Top-1 (%)")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Top-1 (%)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Part 4C Brain-CLIP pilot training and controlled ablations on sub-08."""
    parser = argparse.ArgumentParser(description="Phase 4C: Train Pilot Brain-CLIP on sub-08.")
    parser.add_argument("--subject", type=str, default="sub-08")
    args = parser.parse_args()

    cfg = load_config("stage_brain_clip.yaml")
    set_seed(int(cfg["seed"]))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_train = np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32)
    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups = _build_val_concept_groups()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[{args.subject}] Part 4C (a) Loss ablation (63 ch, no augmentation)...")
    loss_runs: List[Dict[str, Any]] = []
    ckpts_by_name: Dict[str, Dict[str, Any]] = {}

    for loss_type in cfg["ablations"]["losses"]:
        for aux_w in cfg["ablations"]["aux_cos_weights"]:
            rname = f"{loss_type}_cos{aux_w:.1f}"
            metrics, ckpt = run_single_experiment(
                run_name=rname,
                subject=args.subject,
                cfg=cfg,
                clip_train=clip_train,
                clip_val=clip_val,
                val_groups=val_groups,
                loss_type=str(loss_type),
                aux_cos_weight=float(aux_w),
                channel_mode="all63",
                time_jitter=0,
                ch_dropout=0.0,
                device=device,
            )
            loss_runs.append(metrics)
            ckpts_by_name[rname] = ckpt

    best_loss_run = max(loss_runs, key=lambda r: (r["val_k4"]["top1"], r["val_k4"]["top5"]))
    best_loss_type = str(best_loss_run["loss_type"])
    best_aux_w = float(best_loss_run["aux_cos_weight"])
    print(f"\nBest loss config: {best_loss_run['run_name']} (val_k4 Top1={best_loss_run['val_k4']['top1']:.2f}%)")

    print(f"\n[{args.subject}] Part 4C (b) Channel & Augmentation ablation ({best_loss_run['run_name']})...")
    chan_aug_runs: List[Dict[str, Any]] = []
    for ch_mode in cfg["ablations"]["channels"]:
        for aug in cfg["ablations"]["augmentations"]:
            aug_name = str(aug["name"])
            if ch_mode == "all63" and aug_name == "none":
                reused = dict(best_loss_run)
                reused["run_name"] = f"{ch_mode}_{aug_name}"
                chan_aug_runs.append(reused)
                ckpts_by_name[reused["run_name"]] = ckpts_by_name[best_loss_run["run_name"]]
                continue
            rname = f"{ch_mode}_{aug_name}"
            metrics, ckpt = run_single_experiment(
                run_name=rname,
                subject=args.subject,
                cfg=cfg,
                clip_train=clip_train,
                clip_val=clip_val,
                val_groups=val_groups,
                loss_type=best_loss_type,
                aux_cos_weight=best_aux_w,
                channel_mode=str(ch_mode),
                time_jitter=int(aug["time_jitter"]),
                ch_dropout=float(aug["ch_dropout"]),
                device=device,
            )
            chan_aug_runs.append(metrics)
            ckpts_by_name[rname] = ckpt

    all_runs = loss_runs + [r for r in chan_aug_runs if r["run_name"] != "all63_none"]
    overall_best = max(all_runs, key=lambda r: (r["val_k4"]["top1"], r["val_k4"]["top5"]))
    best_ckpt = ckpts_by_name[overall_best["run_name"]]

    ckpt_path = PATHS.checkpoints / "brain_clip_pilot" / f"{args.subject}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_ckpt, ckpt_path)

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    fig_path = PATHS.figures / f"{args.subject}_phase4c_learning_curves.png"
    _plot_learning_curves(loss_runs, chan_aug_runs, fig_path)

    summary = {
        "subject": args.subject,
        "peak_vram_gb": peak_vram,
        "best_run": {k: v for k, v in overall_best.items() if k != "history"},
        "best_checkpoint": str(ckpt_path.relative_to(PATHS.root).as_posix()),
        "loss_ablation": loss_runs,
        "channel_aug_ablation": chan_aug_runs,
        "figure": str(fig_path.relative_to(PATHS.root).as_posix()),
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / f"{args.subject}_phase4c_brain_clip.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n=== Phase 4C Brain-CLIP Best ({args.subject}, peak VRAM={peak_vram:.2f} GB) ===\n"
        f"Best: {overall_best['run_name']} ({overall_best['n_params']/1e6:.2f}M params) | "
        f"val_k4 Top1={overall_best['val_k4']['top1']:.2f}% Top5={overall_best['val_k4']['top5']:.2f}% | "
        f"val_k1 Top1={overall_best['val_k1']['top1']:.2f}% Top5={overall_best['val_k1']['top5']:.2f}%"
    )


if __name__ == "__main__":
    main()
