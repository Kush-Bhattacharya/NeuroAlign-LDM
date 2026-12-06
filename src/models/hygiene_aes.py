"""Phase 4A: Noise2Noise 1D-Conv Denoising AE and Artifact Anomaly AE."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.dataloader import standardize_per_trial_per_channel


class Noise2NoiseDAE(nn.Module):
    """1D-Conv bottleneck Denoising Autoencoder for single-trial EEG (63, 200)."""

    def __init__(
        self,
        n_channels: int = 63,
        base_channels: int = 64,
        latent_channels: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, base_channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, latent_channels, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, latent_channels),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(latent_channels, base_channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, n_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ArtifactAnomalyAE(nn.Module):
    """Compact 1D-Conv Autoencoder trained on clean EEG to flag artifactual epochs."""

    def __init__(
        self,
        n_channels: int = 63,
        base_channels: int = 48,
        latent_dim: int = 64,
        n_times: int = 200,
    ) -> None:
        super().__init__()
        self.n_times = n_times
        self.enc_conv = nn.Sequential(
            nn.Conv1d(n_channels, base_channels, kernel_size=5, stride=2, padding=2),  # 100
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Conv1d(base_channels, 32, kernel_size=5, stride=2, padding=2),  # 50
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv1d(32, 16, kernel_size=5, stride=2, padding=2),  # 25
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.enc_fc = nn.Linear(16 * 25, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, 16 * 25)
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),  # 50
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),  # 100
            nn.Conv1d(32, base_channels, kernel_size=5, padding=2),
            nn.GroupNorm(8, base_channels),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),  # 200
            nn.Conv1d(base_channels, n_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_conv(x).flatten(1)
        z = self.enc_fc(h)
        h_dec = self.dec_fc(z).view(-1, 16, 25)
        out = self.dec_conv(h_dec)
        return out[:, :, : self.n_times]


@torch.inference_mode()
def score_eeg_anomalies(
    checkpoint_path: Path,
    eeg_trials: np.ndarray,
    batch_size: int = 256,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Score `(N, 63, 200)` EEG trials using a saved ArtifactAnomalyAE checkpoint.

    Returns `(mse_scores, is_anomaly_flags, threshold)`.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt["model_config"]
    threshold = float(ckpt["threshold"])

    model = ArtifactAnomalyAE(**model_cfg)
    model.load_state_dict(ckpt["state_dict"])
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    model.to(dev).eval()

    x_std = standardize_per_trial_per_channel(np.asarray(eeg_trials, dtype=np.float32))
    scores = np.zeros(len(x_std), dtype=np.float32)

    for start in range(0, len(x_std), batch_size):
        end = min(start + batch_size, len(x_std))
        xb = torch.from_numpy(x_std[start:end]).to(dev)
        recon = model(xb)
        mse = torch.mean((recon - xb) ** 2, dim=(1, 2))
        scores[start:end] = mse.float().cpu().numpy()

    flags = scores > threshold
    return scores, flags, threshold


def anomaly_summary_dict(scores: np.ndarray, flags: np.ndarray, threshold: float) -> Dict[str, float]:
    """Summarize anomaly MSE scores and flag rate."""
    return {
        "threshold": float(threshold),
        "n_trials": int(len(scores)),
        "n_flagged": int(np.sum(flags)),
        "flag_rate": float(np.mean(flags)),
        "mean_mse": float(np.mean(scores)),
        "median_mse": float(np.median(scores)),
        "p99_mse": float(np.quantile(scores, 0.99)),
    }
