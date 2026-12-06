"""Phase 1: Cache OpenCLIP ViT-H/14 semantic targets and 4x16x16 SD-VAE layout targets."""

import json
from typing import Dict, List

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from sklearn.decomposition import PCA
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from src.utils.paths import PATHS
from src.utils.seed import set_seed

IP_ADAPTER_REPO = "h94/IP-Adapter"
IP_ADAPTER_IMAGE_ENCODER_SUBFOLDER = "models/image_encoder"
SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def _load_splits() -> Dict[str, dict]:
    if not PATHS.splits.is_file():
        raise FileNotFoundError(
            f"Missing {PATHS.splits}. Run `python -m src.data.make_splits` first."
        )
    with PATHS.splits.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_rgb_batch(rel_paths: List[str]) -> List[Image.Image]:
    images: List[Image.Image] = []
    for rel in rel_paths:
        with Image.open(PATHS.imgs / rel) as img:
            images.append(img.convert("RGB"))
    return images


@torch.inference_mode()
def cache_clip_targets(
    splits: Dict[str, dict],
    device: torch.device,
    batch_size: int = 64,
    overwrite: bool = False,
) -> None:
    """Encode train/val/test images using IP-Adapter's ViT-H/14 encoder in fp16."""
    expected_files = [
        PATHS.targets / "clip_vith14_norm_stats.json",
        *(PATHS.targets / f"clip_vith14_{s}_{k}.npy" for s in ("train", "val", "test") for k in ("raw", "norm")),
    ]
    if not overwrite and all(p.is_file() for p in expected_files):
        print("CLIP ViT-H/14 targets already exist in PATHS.targets; skipping.")
        return

    try:
        processor = CLIPImageProcessor.from_pretrained(
            IP_ADAPTER_REPO, subfolder=IP_ADAPTER_IMAGE_ENCODER_SUBFOLDER
        )
    except OSError:
        # h94/IP-Adapter's models/image_encoder ships weights/config without preprocessor_config.json;
        # diffusers IP-Adapter uses the standard 224x224 CLIPImageProcessor statistics.
        processor = CLIPImageProcessor()
    encoder = (
        CLIPVisionModelWithProjection.from_pretrained(
            IP_ADAPTER_REPO,
            subfolder=IP_ADAPTER_IMAGE_ENCODER_SUBFOLDER,
            torch_dtype=torch.float16,
        )
        .to(device)
        .eval()
    )

    for split_name in ("train", "val", "test"):
        rel_paths: List[str] = splits[split_name]["image_paths"]
        all_embeds: List[np.ndarray] = []

        for start in tqdm(
            range(0, len(rel_paths), batch_size),
            desc=f"CLIP ViT-H/14 [{split_name}]",
        ):
            batch_imgs = _load_rgb_batch(rel_paths[start : start + batch_size])
            inputs = processor(images=batch_imgs, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=device, dtype=torch.float16)
            embeds = encoder(pixel_values=pixel_values).image_embeds
            all_embeds.append(embeds.float().cpu().numpy())

        raw_arr = np.concatenate(all_embeds, axis=0).astype(np.float32)
        norms = np.linalg.norm(raw_arr, axis=-1, keepdims=True)
        norm_arr = (raw_arr / np.clip(norms, a_min=1e-12, a_max=None)).astype(np.float32)

        np.save(PATHS.targets / f"clip_vith14_{split_name}_raw.npy", raw_arr)
        np.save(PATHS.targets / f"clip_vith14_{split_name}_norm.npy", norm_arr)

        if split_name == "train":
            flat_norms = norms.squeeze(-1)
            stats = {
                "mean": float(np.mean(flat_norms)),
                "std": float(np.std(flat_norms)),
                "min": float(np.min(flat_norms)),
                "max": float(np.max(flat_norms)),
            }
            with (PATHS.targets / "clip_vith14_norm_stats.json").open(
                "w", encoding="utf-8"
            ) as f:
                json.dump(stats, f, indent=2)
            print(f"Saved train CLIP L2 norm stats: {stats}")

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()


@torch.inference_mode()
def cache_vae_layout_targets(
    splits: Dict[str, dict],
    device: torch.device,
    batch_size: int = 8,
) -> None:
    """Encode 512x512 center-cropped images with SD 1.5 VAE and pool to (4, 16, 16)."""
    vae = (
        AutoencoderKL.from_pretrained(
            SD15_REPO,
            subfolder="vae",
            torch_dtype=torch.float16,
        )
        .to(device)
        .eval()
    )
    scaling_factor = float(vae.config.scaling_factor)

    preprocess = transforms.Compose(
        [
            transforms.Resize(512, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(512),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )

    train_latents_arr: np.ndarray | None = None

    for split_name in ("train", "val", "test"):
        rel_paths: List[str] = splits[split_name]["image_paths"]
        all_latents: List[np.ndarray] = []

        for start in tqdm(
            range(0, len(rel_paths), batch_size),
            desc=f"SD 1.5 VAE 4x16x16 [{split_name}]",
        ):
            batch_imgs = _load_rgb_batch(rel_paths[start : start + batch_size])
            pixel_values = torch.stack([preprocess(img) for img in batch_imgs]).to(
                device=device, dtype=torch.float16
            )
            latents_64 = vae.encode(pixel_values).latent_dist.mean * scaling_factor
            latents_16 = F.avg_pool2d(latents_64, kernel_size=4, stride=4)
            all_latents.append(latents_16.float().cpu().numpy())

        arr = np.concatenate(all_latents, axis=0).astype(np.float32)
        np.save(PATHS.targets / f"vae_4x16x16_{split_name}.npy", arr)
        if split_name == "train":
            train_latents_arr = arr

    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if train_latents_arr is None:
        raise RuntimeError("Training latents missing; cannot fit PCA-256.")

    flat_train = train_latents_arr.reshape(train_latents_arr.shape[0], -1)
    pca = PCA(n_components=256, random_state=42)
    pca.fit(flat_train)
    joblib.dump(pca, PATHS.targets / "vae_pca256_model.joblib")
    print(
        f"Saved PCA-256 model (explained variance sum="
        f"{float(np.sum(pca.explained_variance_ratio_)):.4f}) to "
        f"{PATHS.targets / 'vae_pca256_model.joblib'}"
    )


def main() -> None:
    """Run visual target caching for semantic CLIP and spatial VAE layout targets."""
    set_seed(42)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for fp16 target caching.")
    device = torch.device("cuda")
    PATHS.targets.mkdir(parents=True, exist_ok=True)
    splits = _load_splits()

    cache_clip_targets(splits, device=device)
    cache_vae_layout_targets(splits, device=device)


if __name__ == "__main__":
    main()
