"""Phase 5 (optional): THINGS-fMRI visual-cortex -> ViT-H/14 teacher encoder."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FMRITeacherMLP(nn.Module):
    """Compact regularized MLP mapping fMRI ICA-betas to L2-normalized 1024-d CLIP space."""

    def __init__(self, in_dim: int, hidden_dim: int = 1024, out_dim: int = 1024, dropout: float = 0.3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)
