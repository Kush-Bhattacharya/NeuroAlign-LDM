"""Phase 7: Dual-Pathway GPU-Resident SD 1.5 + IP-Adapter + SDEdit Generator."""

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

from src.eval.bench_sd15 import (
    IP_ADAPTER_REPO,
    IP_ADAPTER_WEIGHTS,
    SD15_REPO,
    _patch_batched_ip_adapter_embeds,
)
from src.utils.paths import PATHS


class DualPathwayLDMGenerator:
    """High-speed GPU-resident SD 1.5 + IP-Adapter generator supporting SDEdit & multi-seed UQ."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
        target_mean_norm: float = 22.20002555847168,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type != "cuda":
            raise RuntimeError("DualPathwayLDMGenerator requires CUDA GPU.")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.target_mean_norm = float(target_mean_norm)
        scheduler = DDIMScheduler.from_pretrained(SD15_REPO, subfolder="scheduler")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            SD15_REPO,
            scheduler=scheduler,
            dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
        )
        self.pipe.load_ip_adapter(
            IP_ADAPTER_REPO,
            subfolder="models",
            weight_name=IP_ADAPTER_WEIGHTS,
            image_encoder_folder=None,
        )
        _patch_batched_ip_adapter_embeds(self.pipe)
        self.pipe.vae.enable_slicing()
        self.pipe.to(self.device)

        with torch.inference_mode():
            p_emb, n_emb = self.pipe.encode_prompt(
                prompt="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt="",
            )
        self.base_prompt_embeds = p_emb.detach()
        self.base_neg_prompt_embeds = n_emb.detach()

        # Offload text encoder permanently to free VRAM
        self.pipe.text_encoder.to("cpu")
        del self.pipe.text_encoder
        self.pipe.text_encoder = None
        torch.cuda.empty_cache()

        self.pipe.unet.to(memory_format=torch.channels_last)
        self.pipe.vae.to(memory_format=torch.channels_last)
        self.pipe.set_progress_bar_config(disable=True)
        self.scaling_factor = float(self.pipe.vae.config.scaling_factor)

    @staticmethod
    def apply_norm_mode(embeds: np.ndarray, norm_mode: str, target_mean_norm: float) -> np.ndarray:
        arr = np.asarray(embeds, dtype=np.float32)
        if norm_mode == "raw":
            return arr
        if norm_mode == "match_target":
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            return (arr / np.clip(norms, 1e-12, None)) * float(target_mean_norm)
        raise ValueError(f"Unsupported norm_mode='{norm_mode}'; expected 'raw' or 'match_target'.")

    @torch.inference_mode()
    def generate(
        self,
        embeds: np.ndarray,
        layout_4x16: Optional[np.ndarray] = None,
        t_init: float = 1.0,
        guidance_scale: float = 5.0,
        ip_adapter_scale: float = 1.0,
        norm_mode: str = "raw",
        num_inference_steps: int = 25,
        batch_size: int = 4,
        seeds: Optional[Sequence[int]] = None,
    ) -> Tuple[List[Image.Image], float, float]:
        """Generate PIL images for `embeds` cleanly under <= 5.20 GB VRAM.

        Note on VAE scaling consistency (Guardrail #4):
        `cache_targets.py` scaled `vae_4x16x16` targets by `vae.config.scaling_factor` (`0.18215`),
        matching UNet / `DDIMScheduler` latent space directly. Therefore `layout_4x16` upsampled
        to `(4, 64, 64)` receives `scheduler.add_noise` directly WITHOUT re-multiplying by `0.18215`.
        """
        n_imgs = len(embeds)
        if seeds is None:
            seed_list = [42 + i for i in range(n_imgs)]
        else:
            seed_list = [int(s) for s in seeds]
            if len(seed_list) != n_imgs:
                raise ValueError(f"Expected {n_imgs} seeds, got {len(seed_list)}.")

        if layout_4x16 is not None and len(layout_4x16) != n_imgs:
            raise ValueError(f"layout_4x16 length {len(layout_4x16)} != embeds length {n_imgs}.")

        proc_embeds = self.apply_norm_mode(embeds, norm_mode=norm_mode, target_mean_norm=self.target_mean_norm)
        self.pipe.set_ip_adapter_scale(float(ip_adapter_scale))
        do_cfg = float(guidance_scale) > 1.0

        self.pipe.scheduler.set_timesteps(int(num_inference_steps), device=self.device)
        timesteps = self.pipe.scheduler.timesteps
        if t_init < 1.0 and layout_4x16 is not None:
            start_idx = max(0, min(len(timesteps) - 1, int(round((1.0 - float(t_init)) * len(timesteps)))))
            active_timesteps = timesteps[start_idx:]
        else:
            start_idx = 0
            active_timesteps = timesteps

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        out_images: List[Image.Image] = []
        for start in range(0, n_imgs, batch_size):
            end = min(start + batch_size, n_imgs)
            cur_b = end - start

            cond_b = (
                torch.from_numpy(proc_embeds[start:end])
                .to(device=self.device, dtype=torch.float16)
                .view(cur_b, 1, 1024)
            )
            if do_cfg:
                cfg_b = torch.cat([torch.zeros_like(cond_b), cond_b], dim=0)
                prompt_cat = torch.cat(
                    [
                        self.base_neg_prompt_embeds.expand(cur_b, -1, -1),
                        self.base_prompt_embeds.expand(cur_b, -1, -1),
                    ],
                    dim=0,
                )
            else:
                cfg_b = cond_b
                prompt_cat = self.base_prompt_embeds.expand(cur_b, -1, -1)

            ip_embeds = self.pipe.prepare_ip_adapter_image_embeds(
                ip_adapter_image=None,
                ip_adapter_image_embeds=[cfg_b],
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=do_cfg,
            )

            noises = torch.cat(
                [
                    torch.randn(
                        (1, 4, 64, 64),
                        device=self.device,
                        dtype=torch.float16,
                        generator=torch.Generator(device=self.device).manual_seed(seed_list[i]),
                    )
                    for i in range(start, end)
                ],
                dim=0,
            )

            if t_init < 1.0 and layout_4x16 is not None:
                z16 = torch.from_numpy(layout_4x16[start:end].astype(np.float32)).to(self.device)
                # Bilinear upsample in exact SD UNet scaled latent space (already multiplied by 0.18215)
                z64 = F.interpolate(z16, size=(64, 64), mode="bilinear", align_corners=False).to(torch.float16)
                latents = self.pipe.scheduler.add_noise(z64, noises, active_timesteps[0].expand(cur_b))
            else:
                latents = noises * self.pipe.scheduler.init_noise_sigma

            for t in active_timesteps:
                lat_in = torch.cat([latents] * 2, dim=0) if do_cfg else latents
                lat_in = self.pipe.scheduler.scale_model_input(lat_in, t)
                noise_pred = self.pipe.unet(
                    lat_in.to(memory_format=torch.channels_last),
                    t,
                    encoder_hidden_states=prompt_cat,
                    added_cond_kwargs={"image_embeds": ip_embeds},
                    return_dict=False,
                )[0]
                if do_cfg:
                    n_uncond, n_cond = noise_pred.chunk(2)
                    noise_pred = n_uncond + float(guidance_scale) * (n_cond - n_uncond)
                latents = self.pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            decoded = self.pipe.vae.decode(
                (latents / self.scaling_factor).to(memory_format=torch.channels_last),
                return_dict=False,
            )[0]
            imgs_u8 = (
                ((decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0)
                .round()
                .to(torch.uint8)
                .permute(0, 2, 3, 1)
                .cpu()
                .numpy()
            )
            for arr_im in imgs_u8:
                out_images.append(Image.fromarray(arr_im))

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        peak_vram_gb = float(torch.cuda.max_memory_reserved() / (1024**3))
        return out_images, elapsed / max(n_imgs, 1), peak_vram_gb

    @torch.inference_mode()
    def render_multi_seed(
        self,
        embed: np.ndarray,
        layout_4x16: Optional[np.ndarray] = None,
        n_seeds: int = 8,
        base_seed: int = 1000,
        t_init: float = 1.0,
        guidance_scale: float = 5.0,
        ip_adapter_scale: float = 1.0,
        norm_mode: str = "raw",
        num_inference_steps: int = 25,
        batch_size: int = 4,
    ) -> Tuple[List[Image.Image], np.ndarray, float]:
        """Generate `n_seeds` images for one trial and compute RGB pixel variance ambiguity map."""
        emb_rep = np.repeat(np.asarray(embed, dtype=np.float32).reshape(1, 1024), n_seeds, axis=0)
        lay_rep = (
            np.repeat(np.asarray(layout_4x16, dtype=np.float32).reshape(1, 4, 16, 16), n_seeds, axis=0)
            if layout_4x16 is not None
            else None
        )
        seeds = [int(base_seed + k) for k in range(n_seeds)]
        imgs, _, _ = self.generate(
            embeds=emb_rep,
            layout_4x16=lay_rep,
            t_init=t_init,
            guidance_scale=guidance_scale,
            ip_adapter_scale=ip_adapter_scale,
            norm_mode=norm_mode,
            num_inference_steps=num_inference_steps,
            batch_size=batch_size,
            seeds=seeds,
        )
        arr_01 = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in imgs], axis=0)  # (K, H, W, 3)
        var_map = np.mean(np.var(arr_01, axis=0), axis=-1)  # (H, W)
        mean_pixel_std = float(np.mean(np.sqrt(np.clip(var_map, 0.0, None))))
        return imgs, var_map, mean_pixel_std

    def close(self) -> None:
        del self.pipe, self.base_prompt_embeds, self.base_neg_prompt_embeds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
