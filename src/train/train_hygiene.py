"""Phase 4A: Train Noise2Noise 1D-Conv DAE & Artifact Anomaly AE on sub-08."""

import argparse
import json
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src.data.dataloader import (
    standardize_per_trial_per_channel,
    standardize_per_trial_per_channel_torch,
)
from src.models.hygiene_aes import ArtifactAnomalyAE, Noise2NoiseDAE, score_eeg_anomalies
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed


def _snr_db(pred: np.ndarray, target: np.ndarray) -> float:
    signal_pow = float(np.mean(target ** 2))
    noise_pow = float(np.mean((pred - target) ** 2))
    return float(10.0 * np.log10(max(signal_pow, 1e-12) / max(noise_pow, 1e-12)))


def _make_n2n_val_pairs(val_eeg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Map rep 0 -> mean of reps 1,2,3 (both per-trial/per-channel standardized)."""
    noisy = standardize_per_trial_per_channel(np.asarray(val_eeg[:, 0], dtype=np.float32))
    clean = standardize_per_trial_per_channel(np.mean(val_eeg[:, 1:4], axis=1, dtype=np.float32))
    return noisy, clean


def train_noise2noise_dae(
    subject: str,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Train Noise2Noise 1D-Conv DAE with GPU-resident EEG and benchmark vs PCA baseline."""
    sub_dir = PATHS.processed / subject
    dae_cfg = cfg["hygiene_dae"]

    train_eeg_np = np.load(sub_dir / "train_eeg.npy")  # (14540, 4, 63, 200) float16
    val_eeg = np.load(sub_dir / "val_eeg.npy")          # (2000, 4, 63, 200) float32
    val_noisy, val_clean = _make_n2n_val_pairs(val_eeg)

    # Fit spatial PCA denoising baseline strictly on standardized clean 3-rep train trials.
    rng = np.random.default_rng(int(cfg["seed"]))
    pca_sample_idx = rng.choice(len(train_eeg_np), size=2000, replace=False)
    train_pca_fit = standardize_per_trial_per_channel(
        np.mean(train_eeg_np[pca_sample_idx, 1:4], axis=1, dtype=np.float32)
    )
    pca = PCA(n_components=int(dae_cfg["pca_components"]), random_state=int(cfg["seed"]))
    pca.fit(train_pca_fit.transpose(0, 2, 1).reshape(-1, 63))

    val_pca_flat = pca.inverse_transform(
        pca.transform(val_noisy.transpose(0, 2, 1).reshape(-1, 63))
    )
    val_pca = standardize_per_trial_per_channel(
        val_pca_flat.reshape(len(val_noisy), 200, 63).transpose(0, 2, 1)
    )

    raw_mse = float(np.mean((val_noisy - val_clean) ** 2))
    raw_snr = _snr_db(val_noisy, val_clean)
    pca_mse = float(np.mean((val_pca - val_clean) ** 2))
    pca_snr = _snr_db(val_pca, val_clean)

    # Keep train EEG (~1.36 GiB fp16) resident in GPU VRAM for zero H2D overhead.
    train_eeg_gpu = torch.from_numpy(train_eeg_np).to(device)
    del train_eeg_np

    model = Noise2NoiseDAE(
        n_channels=63,
        base_channels=int(dae_cfg["base_channels"]),
        latent_channels=int(dae_cfg["latent_channels"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(dae_cfg["lr"]),
        weight_decay=float(dae_cfg["weight_decay"]),
    )
    epochs = int(dae_cfg["epochs"])
    batch_size = int(dae_cfg["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    n_train = len(train_eeg_gpu)
    best_val_mse = float("inf")
    best_state = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        data_wait_s = 0.0
        compute_s = 0.0

        for start in range(0, n_train, batch_size):
            t_d0 = time.perf_counter()
            b_idx = perm[start : start + batch_size]
            rep_in = torch.randint(0, 4, (len(b_idx),), device=device)
            batch_4 = train_eeg_gpu[b_idx]  # (B, 4, 63, 200) fp16
            x_raw = batch_4[torch.arange(len(b_idx), device=device), rep_in].float()
            y_raw = (batch_4.float().sum(dim=1) - x_raw) / 3.0
            xb = standardize_per_trial_per_channel_torch(x_raw)
            yb = standardize_per_trial_per_channel_torch(y_raw)
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            data_wait_s += time.perf_counter() - t_d0

            t_c0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            compute_s += time.perf_counter() - t_c0

        if epoch == 1:
            peak_ep1 = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  [N2N DAE ep1] data_wait={data_wait_s*1e3:.1f} ms | "
                f"gpu_compute={compute_s*1e3:.1f} ms | peak_vram={peak_ep1:.2f} GB",
                flush=True,
            )

        scheduler.step()

        model.eval()
        val_preds = []
        with torch.inference_mode():
            for start in range(0, len(val_noisy), batch_size):
                xb = torch.from_numpy(val_noisy[start : start + batch_size]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    val_preds.append(model(xb).float().cpu().numpy())
        val_pred_arr = np.concatenate(val_preds, axis=0)
        val_mse = float(np.mean((val_pred_arr - val_clean) ** 2))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    val_preds = []
    with torch.inference_mode():
        for start in range(0, len(val_noisy), batch_size):
            xb = torch.from_numpy(val_noisy[start : start + batch_size]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                val_preds.append(model(xb).float().cpu().numpy())
    val_dae = np.concatenate(val_preds, axis=0)
    dae_mse = float(np.mean((val_dae - val_clean) ** 2))
    dae_snr = _snr_db(val_dae, val_clean)

    del train_eeg_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ckpt_path = PATHS.checkpoints / "hygiene" / f"{subject}_n2n_dae.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "model_config": {
                "n_channels": 63,
                "base_channels": int(dae_cfg["base_channels"]),
                "latent_channels": int(dae_cfg["latent_channels"]),
            },
            "best_epoch": best_epoch,
            "val_mse": dae_mse,
        },
        ckpt_path,
    )

    return {
        "checkpoint": str(ckpt_path.relative_to(PATHS.root).as_posix()),
        "best_epoch": best_epoch,
        "val_noisy_mse": raw_mse,
        "val_noisy_snr_db": raw_snr,
        "val_pca32_mse": pca_mse,
        "val_pca32_snr_db": pca_snr,
        "val_n2n_dae_mse": dae_mse,
        "val_n2n_dae_snr_db": dae_snr,
        "snr_gain_over_noisy_db": dae_snr - raw_snr,
        "snr_gain_over_pca_db": dae_snr - pca_snr,
    }


def train_anomaly_ae(
    subject: str,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    """Train Artifact Anomaly AE strictly on clean GPU-resident training trials."""
    sub_dir = PATHS.processed / subject
    ae_cfg = cfg["anomaly_ae"]

    train_eeg_gpu = torch.from_numpy(np.load(sub_dir / "train_eeg.npy")).to(device)
    val_eeg = np.load(sub_dir / "val_eeg.npy")
    pre_ica = np.load(sub_dir / "pre_ica_sample.npy")

    model_cfg = {
        "n_channels": 63,
        "base_channels": int(ae_cfg["base_channels"]),
        "latent_dim": int(ae_cfg["latent_dim"]),
        "n_times": 200,
    }
    model = ArtifactAnomalyAE(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(ae_cfg["lr"]),
        weight_decay=float(ae_cfg["weight_decay"]),
    )
    epochs = int(ae_cfg["epochs"])
    batch_size = int(ae_cfg["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    n_train = len(train_eeg_gpu)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        data_wait_s = 0.0
        compute_s = 0.0

        for start in range(0, n_train, batch_size):
            t_d0 = time.perf_counter()
            b_idx = perm[start : start + batch_size]
            rep = torch.randint(0, 4, (len(b_idx),), device=device)
            xb = standardize_per_trial_per_channel_torch(
                train_eeg_gpu[b_idx, rep].float()
            )
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            data_wait_s += time.perf_counter() - t_d0

            t_c0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                recon = model(xb)
                loss = loss_fn(recon, xb)
            loss.backward()
            optimizer.step()
            if epoch == 1 and device.type == "cuda":
                torch.cuda.synchronize()
            compute_s += time.perf_counter() - t_c0

        if epoch == 1:
            peak_ep1 = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  [Anomaly AE ep1] data_wait={data_wait_s*1e3:.1f} ms | "
                f"gpu_compute={compute_s*1e3:.1f} ms | peak_vram={peak_ep1:.2f} GB",
                flush=True,
            )
        scheduler.step()

    model.eval()
    train_scores = []
    with torch.inference_mode():
        for start in range(0, n_train, batch_size):
            xb = standardize_per_trial_per_channel_torch(
                train_eeg_gpu[start : start + batch_size, 0].float()
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                recon = model(xb)
            mse = torch.mean((recon.float() - xb.float()) ** 2, dim=(1, 2))
            train_scores.append(mse.cpu().numpy())
    train_scores_arr = np.concatenate(train_scores, axis=0)
    threshold = float(np.quantile(train_scores_arr, float(ae_cfg["flag_quantile"])))

    del train_eeg_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ckpt_path = PATHS.checkpoints / "hygiene" / f"{subject}_anomaly_ae.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "model_config": model_cfg,
            "threshold": threshold,
            "flag_quantile": float(ae_cfg["flag_quantile"]),
        },
        ckpt_path,
    )

    val_rep0 = np.asarray(val_eeg[:, 0], dtype=np.float32)
    val_k4 = np.mean(val_eeg, axis=1, dtype=np.float32)

    val_rep0_scores, val_rep0_flags, _ = score_eeg_anomalies(ckpt_path, val_rep0, batch_size=batch_size, device=device.type)
    val_k4_scores, val_k4_flags, _ = score_eeg_anomalies(ckpt_path, val_k4, batch_size=batch_size, device=device.type)
    pre_ica_scores, pre_ica_flags, _ = score_eeg_anomalies(ckpt_path, pre_ica, batch_size=batch_size, device=device.type)

    y_true = np.concatenate([np.zeros(len(val_rep0_scores)), np.ones(len(pre_ica_scores))])
    y_score = np.concatenate([val_rep0_scores, pre_ica_scores])
    roc_auc = float(roc_auc_score(y_true, y_score))

    return {
        "checkpoint": str(ckpt_path.relative_to(PATHS.root).as_posix()),
        "threshold_train_q99": threshold,
        "roc_auc_clean_val_vs_pre_ica": roc_auc,
        "clean_val_rep0_mean_mse": float(np.mean(val_rep0_scores)),
        "clean_val_rep0_flag_rate": float(np.mean(val_rep0_flags)),
        "clean_val_k4_mean_mse": float(np.mean(val_k4_scores)),
        "clean_val_k4_flag_rate": float(np.mean(val_k4_flags)),
        "pre_ica_blink_mean_mse": float(np.mean(pre_ica_scores)),
        "pre_ica_blink_flag_rate": float(np.mean(pre_ica_flags)),
        "val_rep0_scores": [float(v) for v in val_rep0_scores],
        "val_rep0_flags": [bool(v) for v in val_rep0_flags],
    }


def main() -> None:
    """Train Part 4A Noise2Noise DAE and Artifact Anomaly AE."""
    parser = argparse.ArgumentParser(description="Phase 4A: Train Signal Hygiene Autoencoders.")
    parser.add_argument("--subject", type=str, default="sub-08")
    args = parser.parse_args()

    cfg = load_config("stage_hygiene_layout.yaml")
    set_seed(int(cfg["seed"]))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    dae_metrics = train_noise2noise_dae(args.subject, cfg, device)
    anomaly_metrics = train_anomaly_ae(args.subject, cfg, device)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    summary = {
        "subject": args.subject,
        "peak_vram_gb": peak_vram,
        "noise2noise_dae": dae_metrics,
        "artifact_anomaly_ae": anomaly_metrics,
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / f"{args.subject}_phase4a_hygiene.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Phase 4A Hygiene Summary ({args.subject}, peak VRAM={peak_vram:.2f} GB) ===")
    print(
        f"Noise2Noise DAE: Val MSE {dae_metrics['val_noisy_mse']:.4f} (noisy) -> "
        f"{dae_metrics['val_pca32_mse']:.4f} (PCA-32) -> {dae_metrics['val_n2n_dae_mse']:.4f} (N2N DAE) | "
        f"SNR {dae_metrics['val_noisy_snr_db']:.2f} -> {dae_metrics['val_n2n_dae_snr_db']:.2f} dB"
    )
    print(
        f"Artifact Anomaly AE: ROC-AUC (clean val vs pre-ICA blinks) = "
        f"{anomaly_metrics['roc_auc_clean_val_vs_pre_ica']:.4f} | "
        f"Flagged val_rep0={anomaly_metrics['clean_val_rep0_flag_rate']*100:.2f}% vs "
        f"pre_ica={anomaly_metrics['pre_ica_blink_flag_rate']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
