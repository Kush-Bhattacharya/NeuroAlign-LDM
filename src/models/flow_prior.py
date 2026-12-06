"""Phase 6: Noise-Regularized Conditional Rectified Flow Prior in 1024-D OpenCLIP ViT-H/14 space."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    """Standard continuous sinusoidal embedding mapped cleanly via a 2-layer SiLU MLP."""

    def __init__(self, embed_dim: int = 128, out_dim: int = 256) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B,) in [0, 1]
        half = self.embed_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1)
        )
        args = (t.float()[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class AdaLNZeroBottleneckBlock(nn.Module):
    """AdaLN/FiLM-conditioned bottleneck residual MLP block for 1024-D Rectified Flow."""

    def __init__(
        self,
        dim: int = 1024,
        bottleneck_dim: int = 256,
        cond_dim: int = 256,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * bottleneck_dim + dim),
        )
        self.fc1 = nn.Linear(dim, bottleneck_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, dim)

        # Initialize residual gate small/zero so network starts near smooth identity flow.
        nn.init.zeros_(self.ada_mod[1].weight)
        nn.init.zeros_(self.ada_mod[1].bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        mod = self.ada_mod(cond)
        b_dim = self.fc1.out_features
        gamma_b, beta_b, gate = torch.split(mod, [b_dim, b_dim, h.shape[-1]], dim=-1)

        x = self.norm(h)
        u = self.fc1(x)
        u = u * (1.0 + gamma_b) + beta_b
        u = F.silu(u)
        u = self.drop(u)
        out = self.fc2(u)
        return h + gate * out


class RectifiedFlowPrior(nn.Module):
    """Noise-Regularized Conditional Rectified Flow Prior mapping L2-normed c_eeg -> ViT-H/14 raw CLIP."""

    def __init__(
        self,
        dim: int = 1024,
        hidden_dim: int = 1024,
        bottleneck_dim: int = 320,
        depth: int = 6,
        cond_proj_dim: int = 384,
        time_embed_dim: int = 128,
        dropout: float = 0.15,
        cond_drop_prob: float = 0.10,
        target_mean_norm: float = 22.20002555847168,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.depth = int(depth)
        self.cond_proj_dim = int(cond_proj_dim)
        self.time_embed_dim = int(time_embed_dim)
        self.dropout = float(dropout)
        self.cond_drop_prob = float(cond_drop_prob)
        self.target_mean_norm = float(target_mean_norm)

        coord_scale = math.sqrt(float(dim)) / float(target_mean_norm)
        self.register_buffer("coord_scale", torch.tensor(coord_scale, dtype=torch.float32))

        self.null_cond = nn.Parameter(torch.zeros(dim))
        self.t_embed = SinusoidalTimestepEmbedding(embed_dim=time_embed_dim, out_dim=cond_proj_dim)
        self.c_proj = nn.Sequential(
            nn.Linear(dim, cond_proj_dim),
            nn.LayerNorm(cond_proj_dim),
            nn.SiLU(),
        )
        self.cond_fuse = nn.Sequential(
            nn.Linear(2 * cond_proj_dim, cond_proj_dim),
            nn.SiLU(),
            nn.Linear(cond_proj_dim, cond_proj_dim),
        )

        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBottleneckBlock(
                    dim=dim,
                    bottleneck_dim=bottleneck_dim,
                    cond_dim=cond_proj_dim,
                    dropout=dropout,
                )
                for _ in range(depth)
            ]
        )

        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)
        # Direct full-rank conditioning projection preserves 1024-D Brain-CLIP directions.
        self.c_direct = nn.Linear(dim, dim, bias=False)
        nn.init.normal_(self.c_direct.weight, mean=0.0, std=0.02)

    def get_coord_scale(self) -> float:
        return float(self.coord_scale.item())

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        c_eeg: Optional[torch.Tensor] = None,
        force_uncond: bool = False,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict Rectified Flow velocity v_theta(z_t, t, c_eeg) in scaled coordinate space."""
        b = z_t.shape[0]
        if force_uncond or c_eeg is None:
            cond_vec = self.null_cond.unsqueeze(0).expand(b, -1).to(dtype=z_t.dtype)
        else:
            cond_vec = c_eeg.to(dtype=z_t.dtype)
            if drop_mask is not None:
                null_b = self.null_cond.unsqueeze(0).expand(b, -1).to(dtype=z_t.dtype)
                cond_vec = torch.where(drop_mask[:, None], null_b, cond_vec)
            elif self.training and self.cond_drop_prob > 0.0:
                d_mask = torch.rand((b, 1), device=z_t.device) < self.cond_drop_prob
                null_b = self.null_cond.unsqueeze(0).expand(b, -1).to(dtype=z_t.dtype)
                cond_vec = torch.where(d_mask, null_b, cond_vec)

        t_feat = self.t_embed(t).to(dtype=z_t.dtype)
        c_feat = self.c_proj(cond_vec)
        cond_fused = self.cond_fuse(torch.cat([t_feat, c_feat], dim=-1))

        h = z_t
        for blk in self.blocks:
            h = blk(h, cond_fused)

        v_main = self.out_proj(self.out_norm(h))
        v_skip = self.c_direct(cond_vec) - z_t * 0.5
        return v_main + v_skip

    def _step_cfg(
        self,
        z_t: torch.Tensor,
        t_scalar: float,
        dt: float,
        c_eeg: torch.Tensor,
        guidance_scale: float,
        cfg_rescale: float = 0.85,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute CFG velocity and optional norm-rescaled Euler step energy reference."""
        b = z_t.shape[0]
        t_vec = torch.full((b,), float(t_scalar), device=z_t.device, dtype=torch.float32)
        if abs(float(guidance_scale) - 1.0) < 1e-6:
            v = self.forward(z_t, t_vec, c_eeg, force_uncond=False)
            return v, z_t + dt * v

        z_both = torch.cat([z_t, z_t], dim=0)
        t_both = torch.cat([t_vec, t_vec], dim=0)
        null_b = self.null_cond.unsqueeze(0).expand(b, -1).to(dtype=z_t.dtype)
        c_both = torch.cat([null_b, c_eeg.to(dtype=z_t.dtype)], dim=0)
        v_both = self.forward(z_both, t_both, c_both, force_uncond=False)
        v_uncond, v_cond = v_both[:b], v_both[b:]
        v_cfg = v_uncond + float(guidance_scale) * (v_cond - v_uncond)

        x_cfg = z_t + dt * v_cfg
        if cfg_rescale > 0.0:
            x_cond = z_t + dt * v_cond
            scale = x_cond.norm(dim=-1, keepdim=True) / x_cfg.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            x_next = cfg_rescale * (x_cfg * scale) + (1.0 - cfg_rescale) * x_cfg
        else:
            x_next = x_cfg
        return v_cfg, x_next

    @torch.inference_mode()
    def sample_trajectories(
        self,
        c_eeg: torch.Tensor,
        steps: int = 15,
        solver: str = "heun",
        guidance_scale: float = 1.5,
        n_samples: int = 1,
        seed: Optional[int] = None,
        cfg_rescale: float = 0.85,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Integrate Rectified Flow ODE on GPU/CPU and return `(z_mean_raw, z_all_raw, u_flow)`."""
        was_training = self.training
        self.eval()
        try:
            b, d = c_eeg.shape
            k = int(n_samples)
            device = c_eeg.device
            dtype = c_eeg.dtype

            gen = None
            if seed is not None:
                gen = torch.Generator(device=device)
                gen.manual_seed(int(seed))

            x = torch.randn((b * k, d), device=device, dtype=dtype, generator=gen)
            c_rep = c_eeg.unsqueeze(1).expand(b, k, d).reshape(b * k, d)
            dt = 1.0 / float(steps)

            if solver == "euler":
                for i in range(steps):
                    t_cur = i * dt
                    _, x = self._step_cfg(x, t_cur, dt, c_rep, guidance_scale, cfg_rescale=cfg_rescale)
            elif solver == "heun":
                for i in range(steps):
                    t_cur = i * dt
                    v1, x_pred = self._step_cfg(x, t_cur, dt, c_rep, guidance_scale, cfg_rescale=cfg_rescale)
                    t_next = min(1.0, (i + 1) * dt)
                    if i < steps - 1:
                        v2, _ = self._step_cfg(x_pred, t_next, dt, c_rep, guidance_scale, cfg_rescale=0.0)
                        x_new = x + 0.5 * dt * (v1 + v2)
                        if cfg_rescale > 0.0 and abs(float(guidance_scale) - 1.0) >= 1e-6:
                            scale = x_pred.norm(dim=-1, keepdim=True) / x_new.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            x = cfg_rescale * (x_new * scale) + (1.0 - cfg_rescale) * x_new
                        else:
                            x = x_new
                    else:
                        x = x_pred
            else:
                raise ValueError(f"Unsupported solver='{solver}'; expected 'euler' or 'heun'.")

            scale = self.coord_scale.to(device=device, dtype=torch.float32)
            z_all_raw = (x.float() / scale).view(b, k, d)

            if k > 1:
                z_unit = F.normalize(z_all_raw, dim=-1)  # (B, K, D)
                mean_unit = F.normalize(z_unit.mean(dim=1), dim=-1)  # (B, D)
                mean_norm = z_all_raw.norm(dim=-1).mean(dim=1, keepdim=True)  # (B, 1)
                # Spherical norm-preserving average avoids linear variance shrinkage.
                z_mean_raw = mean_unit * mean_norm
                cos_to_mean = torch.sum(z_unit * mean_unit.unsqueeze(1), dim=-1)  # (B, K)
                u_flow = torch.mean(1.0 - cos_to_mean, dim=1)  # (B,)
            else:
                z_mean_raw = z_all_raw[:, 0, :]
                u_flow = torch.zeros(b, device=device, dtype=torch.float32)

            return z_mean_raw, z_all_raw, u_flow
        finally:
            if was_training:
                self.train()

    @torch.inference_mode()
    def sample(
        self,
        c_eeg: torch.Tensor,
        steps: int = 15,
        solver: str = "heun",
        guidance_scale: float = 1.5,
        n_samples: int = 1,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample unnormalized ViT-H/14 embeddings `(B, 1024)` (mean across `n_samples`)."""
        z_mean_raw, _, _ = self.sample_trajectories(
            c_eeg=c_eeg,
            steps=steps,
            solver=solver,
            guidance_scale=guidance_scale,
            n_samples=n_samples,
            seed=seed,
        )
        return z_mean_raw

    def model_config(self) -> Dict[str, object]:
        return {
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "bottleneck_dim": self.bottleneck_dim,
            "depth": self.depth,
            "cond_proj_dim": self.cond_proj_dim,
            "time_embed_dim": self.time_embed_dim,
            "dropout": self.dropout,
            "cond_drop_prob": self.cond_drop_prob,
            "target_mean_norm": self.target_mean_norm,
        }
