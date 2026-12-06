"""Phase 1: 6 GB VRAM & Oracle CLIP hardware benchmark for SD 1.5 + IP-Adapter."""

import gc
import json
import time
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

from src.utils.paths import PATHS
from src.utils.seed import set_seed

SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_WEIGHTS = "ip-adapter_sd15.bin"

VRAM_LIMIT_GB = 5.0
NUM_INFERENCE_STEPS = 25
GUIDANCE_SCALE = 5.0
BATCH_SIZES = [1, 2, 4, 8]


def _save_comparison_grid(
    gt_images: List[Image.Image],
    gen_images: List[Image.Image],
    out_path,
) -> None:
    n = len(gt_images)
    fig, axes = plt.subplots(2, n, figsize=(2.4 * n, 5.2), dpi=150)
    for idx in range(n):
        axes[0, idx].imshow(gt_images[idx].resize((256, 256)))
        axes[0, idx].axis("off")
        if idx == 0:
            axes[0, idx].set_title("Ground Truth", fontsize=10, loc="left")

        axes[1, idx].imshow(gen_images[idx].resize((256, 256)))
        axes[1, idx].axis("off")
        if idx == 0:
            axes[1, idx].set_title("Oracle CLIP", fontsize=10, loc="left")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def _run_batched_generation(
    pipe: StableDiffusionPipeline,
    embeds: np.ndarray,
    base_prompt_embeds: torch.Tensor,
    base_neg_prompt_embeds: torch.Tensor,
    batch_size: int,
    num_inference_steps: int = NUM_INFERENCE_STEPS,
    guidance_scale: float = GUIDANCE_SCALE,
) -> Tuple[List[Image.Image], float, float]:
    """Generate images for `embeds` at `batch_size`, returning (images, s_per_img, peak_vram_gb)."""
    n_imgs = len(embeds)
    gen_images: List[Image.Image] = []

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    for start in range(0, n_imgs, batch_size):
        end = min(start + batch_size, n_imgs)
        cur_b = end - start

        cond_batch = (
            torch.from_numpy(embeds[start:end])
            .to(device="cuda", dtype=torch.float16)
            .view(cur_b, 1, 1024)
        )
        uncond_batch = torch.zeros_like(cond_batch)
        cfg_batch = torch.cat([uncond_batch, cond_batch], dim=0)  # (2 * cur_b, 1, 1024)

        prompt_batch = base_prompt_embeds.expand(cur_b, -1, -1)
        neg_prompt_batch = base_neg_prompt_embeds.expand(cur_b, -1, -1)
        generators = [
            torch.Generator(device="cuda").manual_seed(42 + idx)
            for idx in range(start, end)
        ]

        result = pipe(
            prompt_embeds=prompt_batch,
            negative_prompt_embeds=neg_prompt_batch,
            ip_adapter_image_embeds=[cfg_batch],
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generators,
        )
        gen_images.extend(result.images)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    s_per_img = elapsed / n_imgs
    return gen_images, s_per_img, peak_vram_gb


def _compute_image_mae(img_a: Image.Image, img_b: Image.Image) -> Tuple[float, float]:
    """Return (mae_uint8, mae_unit) between two RGB PIL images."""
    arr_a = np.asarray(img_a, dtype=np.float32)
    arr_b = np.asarray(img_b, dtype=np.float32)
    mae_255 = float(np.mean(np.abs(arr_a - arr_b)))
    return mae_255, mae_255 / 255.0


def _patch_batched_ip_adapter_embeds(pipe: StableDiffusionPipeline) -> None:
    """Fix diffusers==0.41.0 batch repeat bug in `prepare_ip_adapter_image_embeds`.

    `StableDiffusionPipeline.__call__` passes `batch_size * num_images_per_prompt`
    as `num_images_per_prompt` to `prepare_ip_adapter_image_embeds`. When batched
    `ip_adapter_image_embeds` of shape `(2 * batch_size, ...)` are already supplied,
    repeating them `batch_size` times causes cross-sample embedding mixing in UNet
    cross-attention.
    """
    orig_prepare = pipe.prepare_ip_adapter_image_embeds

    def _safe_prepare(
        ip_adapter_image,
        ip_adapter_image_embeds,
        device,
        num_images_per_prompt,
        do_classifier_free_guidance,
    ):
        if ip_adapter_image is None and ip_adapter_image_embeds is not None:
            expected_bs = (
                2 * num_images_per_prompt
                if do_classifier_free_guidance
                else num_images_per_prompt
            )
            if all(t.shape[0] == expected_bs for t in ip_adapter_image_embeds):
                return orig_prepare(
                    ip_adapter_image,
                    ip_adapter_image_embeds,
                    device,
                    1,
                    do_classifier_free_guidance,
                )
        return orig_prepare(
            ip_adapter_image,
            ip_adapter_image_embeds,
            device,
            num_images_per_prompt,
            do_classifier_free_guidance,
        )

    pipe.prepare_ip_adapter_image_embeds = _safe_prepare  # type: ignore[method-assign]


def _update_generation_config(
    batch_size: int,
    s_per_img: float,
    peak_vram_gb: float,
    num_inference_steps: int,
) -> None:
    cfg_path = PATHS.configs / "stage_generation_eval.yaml"
    if cfg_path.is_file():
        with cfg_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    diffusion_cfg = cfg.setdefault("diffusion", {})
    diffusion_cfg["batch_size"] = int(batch_size)
    diffusion_cfg["num_inference_steps"] = int(num_inference_steps)

    cfg["benchmark"] = {
        "batch_size": int(batch_size),
        "s_per_img": round(float(s_per_img), 4),
        "peak_vram_gb": round(float(peak_vram_gb), 4),
        "num_inference_steps": int(num_inference_steps),
    }

    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Updated {cfg_path} with fastest verified config: {cfg['benchmark']}")


def main() -> None:
    """Benchmark full-GPU SD 1.5 + IP-Adapter across batch sizes under 5.0 GB VRAM."""
    set_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for SD 1.5 VRAM benchmark.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    raw_embeds_path = PATHS.targets / "clip_vith14_test_raw.npy"
    if not raw_embeds_path.is_file():
        raise FileNotFoundError(
            f"Missing {raw_embeds_path}. Run `python -m src.data.cache_targets` first."
        )
    if not PATHS.splits.is_file():
        raise FileNotFoundError(
            f"Missing {PATHS.splits}. Run `python -m src.data.make_splits` first."
        )

    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    test_embeds = np.load(raw_embeds_path)[:10]
    gt_rel_paths = splits["test"]["image_paths"][:10]
    gt_images = [Image.open(PATHS.imgs / rel).convert("RGB") for rel in gt_rel_paths]

    scheduler = DDIMScheduler.from_pretrained(SD15_REPO, subfolder="scheduler")
    pipe = StableDiffusionPipeline.from_pretrained(
        SD15_REPO,
        scheduler=scheduler,
        dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(
        IP_ADAPTER_REPO,
        subfolder="models",
        weight_name=IP_ADAPTER_WEIGHTS,
        image_encoder_folder=None,
    )
    _patch_batched_ip_adapter_embeds(pipe)
    pipe.vae.enable_slicing()
    pipe.to("cuda")

    # Precompute empty-prompt embeddings once, then offload text_encoder to CPU.
    with torch.inference_mode():
        base_prompt_embeds, base_neg_prompt_embeds = pipe.encode_prompt(
            prompt="",
            device="cuda",
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt="",
        )
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    # Convert denoising backbone and VAE to channels_last for Ada/Ampere Tensor Cores.
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    pipe.set_progress_bar_config(disable=True)

    results_by_bs: Dict[int, Dict[str, object]] = {}
    bs1_images: Optional[List[Image.Image]] = None

    print(
        f"Benchmarking batch sizes {BATCH_SIZES} "
        f"(steps={NUM_INFERENCE_STEPS}, guidance_scale={GUIDANCE_SCALE}, "
        f"VRAM cutoff={VRAM_LIMIT_GB:.1f} GB):"
    )

    for bs in BATCH_SIZES:
        try:
            images, s_per_img, peak_vram_gb = _run_batched_generation(
                pipe=pipe,
                embeds=test_embeds,
                base_prompt_embeds=base_prompt_embeds,
                base_neg_prompt_embeds=base_neg_prompt_embeds,
                batch_size=bs,
                num_inference_steps=NUM_INFERENCE_STEPS,
                guidance_scale=GUIDANCE_SCALE,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  batch_size={bs}: OOM (> {VRAM_LIMIT_GB:.1f} GB cutoff); stopping.")
            gc.collect()
            torch.cuda.empty_cache()
            break

        status = "PASS" if peak_vram_gb <= VRAM_LIMIT_GB else "EXCEEDED"
        print(
            f"  batch_size={bs}: peak_vram={peak_vram_gb:.2f} GB, "
            f"speed={s_per_img:.3f} s/img [{status}]"
        )

        if bs == 1:
            bs1_images = images

        if peak_vram_gb > VRAM_LIMIT_GB:
            print(
                f"  Stopping batch size sweep: peak VRAM {peak_vram_gb:.2f} GB "
                f"exceeds {VRAM_LIMIT_GB:.1f} GB limit."
            )
            break

        results_by_bs[bs] = {
            "images": images,
            "s_per_img": s_per_img,
            "peak_vram_gb": peak_vram_gb,
        }

    if not results_by_bs:
        raise RuntimeError(
            f"No batch size in {BATCH_SIZES} stayed within the {VRAM_LIMIT_GB:.1f} GB VRAM limit."
        )

    fastest_bs = min(results_by_bs, key=lambda b: float(results_by_bs[b]["s_per_img"]))
    best = results_by_bs[fastest_bs]
    best_images: List[Image.Image] = best["images"]  # type: ignore[assignment]
    best_s_per_img = float(best["s_per_img"])  # type: ignore[arg-type]
    best_peak_vram = float(best["peak_vram_gb"])  # type: ignore[arg-type]

    print(
        f"\nFastest valid config: batch_size={fastest_bs}, "
        f"speed={best_s_per_img:.3f} s/img, peak_vram={best_peak_vram:.2f} GB"
    )

    if fastest_bs > 1 and bs1_images is not None:
        mae0_255, mae0_unit = _compute_image_mae(bs1_images[0], best_images[0])
        mae1_255, mae1_unit = _compute_image_mae(bs1_images[1], best_images[1])
        print(
            "Batch-integrity check "
            f"(batch_size={fastest_bs} vs batch_size=1, identical seeds 42 & 43):"
        )
        print(f"  Image #0 MAE: {mae0_255:.4f} / 255 ({mae0_unit:.6f} [0,1])")
        print(f"  Image #1 MAE: {mae1_255:.4f} / 255 ({mae1_unit:.6f} [0,1])")
        assert mae0_255 < 2.0 and mae1_255 < 2.0, (
            f"Unexpected batch-integrity divergence: mae0={mae0_255:.4f}, mae1={mae1_255:.4f}"
        )

    _update_generation_config(
        batch_size=fastest_bs,
        s_per_img=best_s_per_img,
        peak_vram_gb=best_peak_vram,
        num_inference_steps=NUM_INFERENCE_STEPS,
    )

    out_fig = PATHS.figures / "phase1_oracle_benchmark.png"
    _save_comparison_grid(gt_images, best_images, out_fig)
    print(f"Regenerated Oracle CLIP benchmark grid at {out_fig}")


if __name__ == "__main__":
    main()
