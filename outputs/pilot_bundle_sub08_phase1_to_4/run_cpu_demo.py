"""Standalone zero-GPU CPU demo using ONLY portable_cpu_models/ and sample_val_pack.npz."""

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _std_per_trial(x: np.ndarray) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    s = x.std(axis=-1, keepdims=True)
    return ((x - m) / (s + 1e-6)).astype(np.float32)


class BrainCLIPCPU(nn.Module):
    def __init__(self, in_channels: int, d_model: int, n_heads: int, n_layers: int, dim_feedforward: int, dropout: float, out_dim: int, patch_kernel: int, patch_stride: int, n_times: int, init_temperature: float):
        super().__init__()
        self.input_ln = nn.LayerNorm(in_channels)
        pad = patch_kernel // 2
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=patch_kernel, stride=patch_stride, padding=pad),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
        )
        n_tokens = (n_times + 2 * pad - patch_kernel) // patch_stride + 1
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.post_ln = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, out_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_ln(x.transpose(1, 2)).transpose(1, 2)
        h = self.stem(x).transpose(1, 2)
        h = self.encoder(h + self.pos_embed)
        w = torch.softmax(self.attn_pool(h), dim=1)
        return F.normalize(self.head(self.post_ln(torch.sum(h * w, dim=1))), dim=-1)


class Noise2NoiseDAECPU(nn.Module):
    def __init__(self, n_channels: int = 63, base_channels: int = 64, latent_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_channels, base_channels, 5, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Conv1d(base_channels, base_channels, 5, stride=2, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Conv1d(base_channels, latent_channels, 5, stride=2, padding=2), nn.GroupNorm(4, latent_channels), nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(latent_channels, base_channels, 5, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(base_channels, base_channels, 5, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Conv1d(base_channels, n_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class ArtifactAnomalyAECPU(nn.Module):
    def __init__(self, n_channels: int = 63, base_channels: int = 48, latent_dim: int = 64, n_times: int = 200):
        super().__init__()
        self.n_times = n_times
        self.enc_conv = nn.Sequential(
            nn.Conv1d(n_channels, base_channels, 5, stride=2, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Conv1d(base_channels, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.GELU(),
        )
        self.enc_fc = nn.Linear(16 * 25, latent_dim)
        self.dec_fc = nn.Linear(latent_dim, 16 * 25)
        self.dec_conv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(16, 32, 5, padding=2), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(32, base_channels, 5, padding=2), nn.GroupNorm(8, base_channels), nn.GELU(),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False), nn.Conv1d(base_channels, n_channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.enc_fc(self.enc_conv(x).flatten(1))
        return self.dec_conv(self.dec_fc(z).view(-1, 16, 25))[:, :, : self.n_times]


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    cpu_dir = root / "portable_cpu_models"
    pack = np.load(root / "sample_val_pack.npz")

    bc_ckpt = torch.load(cpu_dir / "sub-08_best.pt", map_location="cpu", weights_only=False)
    bc = BrainCLIPCPU(**bc_ckpt["model_config"]).eval()
    bc.load_state_dict(bc_ckpt["state_dict"])

    dae_ckpt = torch.load(cpu_dir / "sub-08_n2n_dae.pt", map_location="cpu", weights_only=False)
    dae = Noise2NoiseDAECPU(**dae_ckpt["model_config"]).eval()
    dae.load_state_dict(dae_ckpt["state_dict"])

    ae_ckpt = torch.load(cpu_dir / "sub-08_anomaly_ae.pt", map_location="cpu", weights_only=False)
    ae = ArtifactAnomalyAECPU(**ae_ckpt["model_config"]).eval()
    ae.load_state_dict(ae_ckpt["state_dict"])

    s_idx, e_idx = bc_ckpt["time_slice"]
    x_k4_slice = torch.from_numpy(_std_per_trial(pack["sample_eeg_k4_full"][:, :, s_idx:e_idx]))
    x_k1_full = torch.from_numpy(_std_per_trial(pack["sample_eeg_k1_full"]))
    bank = pack["bank_clip"]
    gt_ids = pack["sample_concept_ids"]

    with torch.inference_mode():
        preds = bc(x_k4_slice).numpy()
        denoised_k1 = dae(x_k1_full).numpy()
        recon_ae = ae(x_k1_full)
        mse_ae = torch.mean((recon_ae - x_k1_full) ** 2, dim=(1, 2)).numpy()

    sims = preds @ bank.T
    ranks = np.argsort(-sims, axis=1)
    top1 = float(np.mean(ranks[:, 0] == gt_ids) * 100.0)
    top5 = float(np.mean([gt_ids[i] in ranks[i, :5] for i in range(len(gt_ids))]) * 100.0)
    n_flagged = int(np.sum(mse_ae > float(ae_ckpt["threshold"])))
    elapsed = time.perf_counter() - t0

    print(f"Zero-GPU CPU Demo OK in {elapsed:.3f}s | Brain-CLIP 20-sample 200-way Top-1={top1:.1f}% Top-5={top5:.1f}%")
    print(f"Anomaly AE flagged={n_flagged}/{len(mse_ae)} (threshold={float(ae_ckpt['threshold']):.4f}) | N2N DAE output shape={denoised_k1.shape}")


if __name__ == "__main__":
    main()
