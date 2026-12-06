"""Phase 4C: Compact (~2.5M param) Spatial-Temporal Transformer Brain-CLIP encoder."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BrainCLIP(nn.Module):
    """Input LayerNorm -> 1D spatiotemporal conv stem -> Transformer -> 1024-d CLIP head."""

    def __init__(
        self,
        in_channels: int = 63,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.3,
        out_dim: int = 1024,
        patch_kernel: int = 5,
        patch_stride: int = 3,
        n_times: int = 120,
        init_temperature: float = 0.07,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.out_dim = out_dim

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

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.attn_pool = nn.Linear(d_model, 1)
        self.post_ln = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, out_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature), dtype=torch.float32))

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return unnormalized projected `(B, out_dim)` embedding from `(B, C, T)` EEG."""
        # Channel-wise LayerNorm across channels at each time step.
        x = self.input_ln(x.transpose(1, 2)).transpose(1, 2)
        h = self.stem(x).transpose(1, 2)  # (B, T_tokens, d_model)
        if h.shape[1] != self.pos_embed.shape[1]:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=h.shape[1],
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        else:
            pos = self.pos_embed
        h = self.encoder(h + pos)
        weights = torch.softmax(self.attn_pool(h), dim=1)  # (B, T_tokens, 1)
        pooled = torch.sum(h * weights, dim=1)
        return self.head(self.post_ln(pooled))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized `(B, out_dim)` Brain-CLIP embedding."""
        return F.normalize(self.encode_features(x), dim=-1)

    def clamped_logit_scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=math.log(100.0)).exp()
