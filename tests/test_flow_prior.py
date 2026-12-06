"""Unit tests for Phase 6 RectifiedFlowPrior architecture, geometry scaling, CFG, & condition obedience."""

import json
import math

import torch
import torch.nn.functional as F

from src.models.flow_prior import RectifiedFlowPrior
from src.utils.paths import PATHS


def test_flow_prior_shapes_params_and_gradients() -> None:
    model = RectifiedFlowPrior(
        dim=1024,
        hidden_dim=1024,
        bottleneck_dim=320,
        depth=6,
        cond_proj_dim=384,
        time_embed_dim=128,
        dropout=0.15,
        cond_drop_prob=0.10,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Compact AdaLN bottleneck design should stay well within 1M..12M regularizable budget.
    assert 1_500_000 <= n_params <= 12_000_000, f"Unexpected param count: {n_params}"

    z_t = torch.randn(16, 1024)
    t = torch.rand(16)
    c_eeg = F.normalize(torch.randn(16, 1024), dim=-1)

    v = model(z_t, t, c_eeg)
    assert v.shape == (16, 1024)
    assert torch.isfinite(v).all()

    loss = v.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"


def test_coord_scale_invertibility_against_target_stats() -> None:
    with (PATHS.targets / "clip_vith14_norm_stats.json").open("r", encoding="utf-8") as f:
        stats = json.load(f)
    mean_norm = float(stats["mean"])
    model = RectifiedFlowPrior(target_mean_norm=mean_norm)
    scale = model.get_coord_scale()
    assert math.isclose(scale, math.sqrt(1024.0) / mean_norm, rel_tol=1e-6)

    # Synthetic unit-variance scaled target -> exact norm ~ mean_norm after inversion.
    z_unit = F.normalize(torch.randn(64, 1024), dim=-1)
    z_scaled = z_unit * math.sqrt(1024.0)
    z_raw = z_scaled / scale
    norms = z_raw.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, mean_norm), atol=1e-3)


def test_flow_prior_cfg_and_condition_obedience() -> None:
    torch.manual_seed(42)
    model = RectifiedFlowPrior(depth=4)
    # Perturb zero-init weights slightly so CFG & conditioning pathways produce distinct flows.
    with torch.no_grad():
        for blk in model.blocks:
            blk.ada_mod[1].weight.normal_(0.0, 0.05)
            blk.fc2.weight.normal_(0.0, 0.05)
        model.null_cond.normal_(0.0, 0.05)

    c_real = F.normalize(torch.randn(8, 1024), dim=-1)
    c_shuffled = c_real[torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])]

    out_w1 = model.sample(c_real, steps=5, solver="heun", guidance_scale=1.0, n_samples=1, seed=123)
    out_w2 = model.sample(c_real, steps=5, solver="heun", guidance_scale=2.0, n_samples=1, seed=123)
    out_shuf = model.sample(c_shuffled, steps=5, solver="heun", guidance_scale=2.0, n_samples=1, seed=123)

    assert out_w1.shape == (8, 1024) and torch.isfinite(out_w1).all()
    assert not torch.allclose(out_w1, out_w2, atol=1e-4)
    assert not torch.allclose(out_w2, out_shuf, atol=1e-4)

    mean_8, all_8, u_flow = model.sample_trajectories(
        c_real, steps=5, solver="euler", guidance_scale=1.5, n_samples=8, seed=99
    )
    assert mean_8.shape == (8, 1024)
    assert all_8.shape == (8, 8, 1024)
    assert u_flow.shape == (8,) and torch.all(u_flow >= 0.0)
