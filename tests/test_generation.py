"""Unit & GPU Integrity Tests for Phase 7 DualPathwayLDMGenerator & VAE scaling."""

import json

import numpy as np
import torch
import torch.nn.functional as F

from src.eval.generate_ldm import DualPathwayLDMGenerator
from src.eval.metrics import compute_batch_pixcorr_ssim
from src.utils.paths import PATHS


def test_norm_mode_exact_target_match() -> None:
    with (PATHS.targets / "clip_vith14_norm_stats.json").open("r", encoding="utf-8") as f:
        mean_norm = float(json.load(f)["mean"])
    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 1.0, size=(10, 1024)).astype(np.float32) * 2.0
    matched = DualPathwayLDMGenerator.apply_norm_mode(raw, "match_target", mean_norm)
    norms = np.linalg.norm(matched, axis=-1)
    assert np.allclose(norms, mean_norm, atol=1e-4)


def test_vae_latent_scaling_consistency_and_batch_integrity() -> None:
    if not torch.cuda.is_available():
        return

    gen = DualPathwayLDMGenerator()
    try:
        # 1. Verify scaling factor = 0.18215 matches vae_4x16x16_val.npy directly (decode divides by scale).
        assert abs(gen.scaling_factor - 0.18215) < 1e-4
        y_va_4x16 = np.load(PATHS.targets / "vae_4x16x16_val.npy")[:4].astype(np.float32)
        with torch.inference_mode():
            z16 = torch.from_numpy(y_va_4x16).to(gen.device)
            z64 = F.interpolate(z16, size=(64, 64), mode="bilinear", align_corners=False)
            # Decode divides by scaling_factor cleanly -> images in [0, 1] with non-collapsed variance.
            dec = gen.pipe.vae.decode((z64 / gen.scaling_factor).to(torch.float16), return_dict=False)[0]
            imgs = ((dec.float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(0, 2, 3, 1).cpu().numpy()
        assert imgs.std() > 0.12

        # 2. Batch-size integrity (bs=4 vs bs=1 with identical seeds) for both t_init=1.0 and SDEdit t_init=0.85
        embeds = np.load(PATHS.targets / "clip_vith14_val_raw.npy")[:4].astype(np.float32)
        seeds = [42, 43, 44, 45]

        imgs_bs1, _, vram1 = gen.generate(
            embeds, layout_4x16=None, t_init=1.0, guidance_scale=5.0, batch_size=1, seeds=seeds
        )
        imgs_bs4, _, vram4 = gen.generate(
            embeds, layout_4x16=None, t_init=1.0, guidance_scale=5.0, batch_size=4, seeds=seeds
        )
        assert vram1 <= 5.20 and vram4 <= 5.20
        for im1, im4 in zip(imgs_bs1, imgs_bs4):
            mae = float(np.mean(np.abs(np.asarray(im1, dtype=np.float32) - np.asarray(im4, dtype=np.float32))))
            assert mae < 2.0, f"Pure DDIM batch integrity failed: MAE={mae:.3f}/255"

        imgs_sd1, _, _ = gen.generate(
            embeds, layout_4x16=y_va_4x16, t_init=0.85, guidance_scale=5.0, batch_size=1, seeds=seeds
        )
        imgs_sd4, _, vram_sd4 = gen.generate(
            embeds, layout_4x16=y_va_4x16, t_init=0.85, guidance_scale=5.0, batch_size=4, seeds=seeds
        )
        assert vram_sd4 <= 5.20
        for im1, im4 in zip(imgs_sd1, imgs_sd4):
            mae = float(np.mean(np.abs(np.asarray(im1, dtype=np.float32) - np.asarray(im4, dtype=np.float32))))
            assert mae < 2.0, f"SDEdit batch integrity failed: MAE={mae:.3f}/255"
    finally:
        gen.close()
