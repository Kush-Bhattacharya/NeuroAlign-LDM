"""Phase 5: Subject alignment adapters (Spatiotemporal, Low-Rank Residual, FiLM)."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatiotemporalSubjectAdapter(nn.Module):
    """Per-subject residual depthwise temporal conv + 1x1 spatial channel mixer.

    Initialized as an exact identity map (`temp_conv.weight = 0`, `spatial_mix.weight = 0`)
    with non-zero step-1 gradients into both residual branches.
    """

    def __init__(self, n_channels: int = 63, kernel_size: int = 5) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.kernel_size = kernel_size
        self.temp_conv = nn.Conv1d(
            n_channels,
            n_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=n_channels,
            bias=False,
        )
        self.spatial_mix = nn.Conv1d(n_channels, n_channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.temp_conv.weight)
        nn.init.zeros_(self.spatial_mix.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.temp_conv(x)
        return h + self.spatial_mix(h)

    def identity_reg_loss(self) -> torch.Tensor:
        """L2 penalty pulling residual weights toward zero (identity)."""
        return self.temp_conv.weight.pow(2).sum() + self.spatial_mix.weight.pow(2).sum()


class LowRankResidualAdapter(nn.Module):
    """Low-rank spatial residual `W = I + B @ A` (~504 params for C=63, rank=4) for LOSO."""

    def __init__(
        self,
        n_channels: int = 63,
        rank: int = 4,
        use_temporal_shift: bool = False,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.rank = rank
        self.A = nn.Parameter(torch.randn(rank, n_channels) * 1e-2)
        self.B = nn.Parameter(torch.zeros(n_channels, rank))
        self.temp_conv: Optional[nn.Conv1d] = None
        if use_temporal_shift:
            self.temp_conv = nn.Conv1d(
                n_channels,
                n_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                groups=n_channels,
                bias=False,
            )
            nn.init.zeros_(self.temp_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # W = I + B @ A -> (C, C) applied across channel axis of (B, C, T)
        w_delta = self.B @ self.A
        out = x + torch.einsum("ij,bjt->bit", w_delta, x)
        if self.temp_conv is not None:
            out = out + self.temp_conv(out)
        return out

    def identity_reg_loss(self) -> torch.Tensor:
        """Explicit L2 penalty toward identity (`||A||^2 + ||B||^2`)."""
        reg = self.A.pow(2).sum() + self.B.pow(2).sum()
        if self.temp_conv is not None:
            reg = reg + self.temp_conv.weight.pow(2).sum()
        return reg


class FiLMAdapter(nn.Module):
    """Per-channel scale & shift (`126` params for 63 channels) for ultra-few-shot LOSO."""

    def __init__(self, n_channels: int = 63) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.gamma = nn.Parameter(torch.ones(1, n_channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, n_channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma + self.beta

    def identity_reg_loss(self) -> torch.Tensor:
        """Explicit L2 penalty toward `(gamma=1, beta=0)`."""
        return (self.gamma - 1.0).pow(2).sum() + self.beta.pow(2).sum()
