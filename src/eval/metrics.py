"""Image reconstruction metrics & Non-Circular Evaluation Engine (Phases 4, 7, and 8)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image
from scipy.stats import wilcoxon
from torchvision import transforms
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection


def compute_pixcorr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Pearson pixel correlation between two RGB/grayscale arrays in [0, 1]."""
    a = np.asarray(img_a, dtype=np.float64).ravel()
    b = np.asarray(img_b, dtype=np.float64).ravel()
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = np.sqrt(np.sum(a_c ** 2) * np.sum(b_c ** 2))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(a_c * b_c) / denom)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray, data_range: float = 1.0) -> float:
    """Compute Wang et al. (2004) SSIM between two `(H, W, C)` images in `[0, 1]`."""
    a = torch.from_numpy(np.asarray(img_a, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    b = torch.from_numpy(np.asarray(img_b, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0)
    channels = a.shape[1]
    win = _gaussian_window(11, 1.5, channels)
    pad = 5

    mu1 = F.conv2d(a, win, padding=pad, groups=channels)
    mu2 = F.conv2d(b, win, padding=pad, groups=channels)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(a * a, win, padding=pad, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(b * b, win, padding=pad, groups=channels) - mu2_sq
    sigma12 = F.conv2d(a * b, win, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def compute_batch_pixcorr_ssim(
    imgs_pred: np.ndarray,
    imgs_gt: np.ndarray,
) -> Tuple[float, float]:
    """Compute mean `(PixCorr, SSIM)` over `(N, H, W, 3)` arrays in `[0, 1]`."""
    corrs = [compute_pixcorr(p, g) for p, g in zip(imgs_pred, imgs_gt)]
    ssims = [compute_ssim(p, g) for p, g in zip(imgs_pred, imgs_gt)]
    return float(np.mean(corrs)), float(np.mean(ssims))


def compute_2way_identification(
    pred_feats: np.ndarray,
    gt_feats: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Compute MindEye/Brain-Diffuser pairwise 2-way identification accuracy (%)."""
    p = np.asarray(pred_feats, dtype=np.float64)
    g = np.asarray(gt_feats, dtype=np.float64)
    p = p / np.clip(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12, None)
    g = g / np.clip(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12, None)
    sims = p @ g.T  # (N, N)
    n = len(sims)
    diag = np.diag(sims)[:, None]
    # Count how often sim(pred_i, gt_i) > sim(pred_i, gt_j) for j != i
    wins = (diag > sims).astype(np.float64)
    np.fill_diagonal(wins, 0.0)
    per_sample = (wins.sum(axis=1) / max(n - 1, 1)) * 100.0
    return float(np.mean(per_sample)), per_sample


def compute_pearson_corr_distance(
    pred_feats: np.ndarray,
    gt_feats: np.ndarray,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Return `(mean_corr_dist, mean_corr, per_sample_dist, per_sample_corr)`."""
    p = np.asarray(pred_feats, dtype=np.float64)
    g = np.asarray(gt_feats, dtype=np.float64)
    p_c = p - p.mean(axis=-1, keepdims=True)
    g_c = g - g.mean(axis=-1, keepdims=True)
    num = np.sum(p_c * g_c, axis=-1)
    den = np.clip(np.linalg.norm(p_c, axis=-1) * np.linalg.norm(g_c, axis=-1), 1e-12, None)
    corr = num / den
    dist = 1.0 - corr
    return float(np.mean(dist)), float(np.mean(corr)), dist, corr


def compute_bag(
    m_real: float,
    m_shuffled: float,
    m_oracle: float,
) -> float:
    """Brain-Attributable Gain `(M_real - M_shuffled) / (M_oracle - M_shuffled)`.

    Invariant to lower-is-better distance metrics since both numerator and denominator negate.
    """
    denom = float(m_oracle) - float(m_shuffled)
    if abs(denom) < 1e-12:
        return 0.0
    return float((float(m_real) - float(m_shuffled)) / denom)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Return mean and 95% bootstrap confidence interval across samples."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_low": round(float(np.quantile(means, 0.025)), 4),
        "ci95_high": round(float(np.quantile(means, 0.975)), 4),
    }


def paired_wilcoxon(vals_a: Sequence[float] | np.ndarray, vals_b: Sequence[float] | np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (handles identical arrays cleanly)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = a - b
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(a, b, alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return 1.0


def _to_pil_list(imgs: Sequence[Image.Image] | np.ndarray) -> List[Image.Image]:
    if isinstance(imgs, np.ndarray):
        arr = imgs
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
        return [Image.fromarray(x).convert("RGB") for x in arr]
    return [im.convert("RGB") for im in imgs]


class _AlexNetIntermediate(nn.Module):
    """Extract flattened AlexNet conv2 (layer 5 maxpool output) and conv5 (layer 12 maxpool output)."""

    def __init__(self, alexnet: tvm.AlexNet) -> None:
        super().__init__()
        self.features = alexnet.features

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f2 = None
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx == 5:  # ReLU2 + MaxPool2d -> (B, 192, 13, 13) -> adaptive pool keeps compact & fast
                f2 = F.adaptive_avg_pool2d(x, (6, 6)).flatten(1)
        f5 = x.flatten(1)  # idx 12 MaxPool2d -> (B, 256, 6, 6)
        assert f2 is not None
        return f2, f5


class IndependentImageEvaluator:
    """Strictly non-circular image evaluation engine (zero OpenCLIP ViT-H/14 dependency).

    Models are kept on CPU when idle so SD 1.5 retains full RTX 4050 VRAM, and moved
    temporarily to GPU (or evaluated on CPU if specified) during scoring.
    """

    def __init__(self, device: Optional[torch.device] = None, batch_size: int = 25) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = int(batch_size)

        # OpenAI CLIP ViT-L/14 (strictly distinct from OpenCLIP ViT-H/14)
        self.clip_proc = CLIPImageProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").eval()

        # Inception-v3 (2048-D pre-logits)
        inc = tvm.inception_v3(weights=tvm.Inception_V3_Weights.IMAGENET1K_V1)
        inc.fc = nn.Identity()  # type: ignore[assignment]
        inc.aux_logits = False
        self.inception = inc.eval()

        # AlexNet (conv2 & conv5)
        alex = tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1)
        self.alexnet = _AlexNetIntermediate(alex).eval()

        # EfficientNet-B1 (1280-D pre-logits)
        eff = tvm.efficientnet_b1(weights=tvm.EfficientNet_B1_Weights.IMAGENET1K_V1)
        eff.classifier = nn.Identity()  # type: ignore[assignment]
        self.effnet = eff.eval()

        # SwAV ResNet50 (fallback to ResNet50 IMAGENET1K_V2 if hub unavailable)
        try:
            swav = torch.hub.load("facebookresearch/swav:main", "resnet50", verbose=False)
            self.swav_name = "ResNet50_SwAV"
        except Exception:
            swav = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
            self.swav_name = "ResNet50_ImageNetV2"
        swav.fc = nn.Identity()
        self.swav = swav.eval()

        self.tf_224 = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.tf_299 = transforms.Compose([
            transforms.Resize((299, 299), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.tf_240 = transforms.Compose([
            transforms.Resize((240, 240), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        self._gt_cache: Dict[str, Dict[str, np.ndarray]] = {}

    @torch.inference_mode()
    def extract_features(self, images: Sequence[Image.Image] | np.ndarray) -> Dict[str, np.ndarray]:
        """Extract non-circular pixel arrays and deep backbone features for `images`."""
        pil_imgs = _to_pil_list(images)
        n = len(pil_imgs)
        dev = self.device

        # Pixel tensors cleanly on CPU (64x64 and 425x425 in [0, 1])
        pix64 = np.stack(
            [np.asarray(im.resize((64, 64), Image.BICUBIC), dtype=np.float32) / 255.0 for im in pil_imgs],
            axis=0,
        )
        pix425 = np.stack(
            [np.asarray(im.resize((425, 425), Image.BICUBIC), dtype=np.float32) / 255.0 for im in pil_imgs],
            axis=0,
        )

        clip_list, inc_list, al2_list, al5_list, eff_list, swav_list = [], [], [], [], [], []
        self.clip_model.to(dev)
        self.inception.to(dev)
        self.alexnet.to(dev)
        self.effnet.to(dev)
        self.swav.to(dev)

        try:
            for start in range(0, n, self.batch_size):
                chunk = pil_imgs[start : start + self.batch_size]
                c_inp = self.clip_proc(images=chunk, return_tensors="pt")["pixel_values"].to(dev)
                clip_f = self.clip_model(pixel_values=c_inp).image_embeds
                clip_list.append(F.normalize(clip_f.float(), dim=-1).cpu().numpy())

                x224 = torch.stack([self.tf_224(im) for im in chunk]).to(dev)
                x299 = torch.stack([self.tf_299(im) for im in chunk]).to(dev)
                x240 = torch.stack([self.tf_240(im) for im in chunk]).to(dev)

                inc_list.append(self.inception(x299).float().cpu().numpy())
                a2, a5 = self.alexnet(x224)
                al2_list.append(a2.float().cpu().numpy())
                al5_list.append(a5.float().cpu().numpy())
                eff_list.append(self.effnet(x240).float().cpu().numpy())
                swav_list.append(self.swav(x224).float().cpu().numpy())
        finally:
            self.clip_model.to("cpu")
            self.inception.to("cpu")
            self.alexnet.to("cpu")
            self.effnet.to("cpu")
            self.swav.to("cpu")
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        return {
            "pix64": pix64,
            "pix425": pix425,
            "clip_vitl14": np.concatenate(clip_list, axis=0),
            "inception_v3": np.concatenate(inc_list, axis=0),
            "alexnet2": np.concatenate(al2_list, axis=0),
            "alexnet5": np.concatenate(al5_list, axis=0),
            "effnet_b1": np.concatenate(eff_list, axis=0),
            "swav": np.concatenate(swav_list, axis=0),
        }

    def cache_ground_truth(self, cache_key: str, gt_images: Sequence[Image.Image] | np.ndarray) -> Dict[str, np.ndarray]:
        if cache_key not in self._gt_cache:
            self._gt_cache[cache_key] = self.extract_features(gt_images)
        return self._gt_cache[cache_key]

    def evaluate(
        self,
        pred_images: Sequence[Image.Image] | np.ndarray,
        gt_images: Optional[Sequence[Image.Image] | np.ndarray] = None,
        gt_cache_key: Optional[str] = None,
        n_boot: int = 1000,
    ) -> Dict[str, Any]:
        """Score `pred_images` against `gt_images` (or cached GT features) across all independent metrics."""
        if gt_cache_key and gt_cache_key in self._gt_cache:
            gt_f = self._gt_cache[gt_cache_key]
        else:
            if gt_images is None:
                raise ValueError("Provide gt_images or a populated gt_cache_key.")
            gt_f = self.extract_features(gt_images)
            if gt_cache_key:
                self._gt_cache[gt_cache_key] = gt_f

        pr_f = self.extract_features(pred_images)

        pix64_arr = np.array([compute_pixcorr(p, g) for p, g in zip(pr_f["pix64"], gt_f["pix64"])], dtype=np.float64)
        pix425_arr = np.array([compute_pixcorr(p, g) for p, g in zip(pr_f["pix425"], gt_f["pix425"])], dtype=np.float64)
        # Batched SSIM on 256x256 grayscale/RGB via 64x64 or 256x256 fast conv (use 425x425 slice cleanly)
        ssim_arr = np.array([compute_ssim(p, g) for p, g in zip(pr_f["pix425"], gt_f["pix425"])], dtype=np.float64)

        clip_2way, clip_2way_arr = compute_2way_identification(pr_f["clip_vitl14"], gt_f["clip_vitl14"])
        clip_cos_arr = np.sum(pr_f["clip_vitl14"] * gt_f["clip_vitl14"], axis=-1).astype(np.float64)

        inc_2way, inc_2way_arr = compute_2way_identification(pr_f["inception_v3"], gt_f["inception_v3"])
        inc_p = pr_f["inception_v3"] / np.clip(np.linalg.norm(pr_f["inception_v3"], axis=-1, keepdims=True), 1e-12, None)
        inc_g = gt_f["inception_v3"] / np.clip(np.linalg.norm(gt_f["inception_v3"], axis=-1, keepdims=True), 1e-12, None)
        inc_cos_arr = np.sum(inc_p * inc_g, axis=-1).astype(np.float64)

        al2_2way, al2_2way_arr = compute_2way_identification(pr_f["alexnet2"], gt_f["alexnet2"])
        al5_2way, al5_2way_arr = compute_2way_identification(pr_f["alexnet5"], gt_f["alexnet5"])

        eff_dist, eff_corr, eff_dist_arr, eff_corr_arr = compute_pearson_corr_distance(pr_f["effnet_b1"], gt_f["effnet_b1"])
        swav_dist, swav_corr, swav_dist_arr, swav_corr_arr = compute_pearson_corr_distance(pr_f["swav"], gt_f["swav"])

        per_sample = {
            "pixcorr_64": pix64_arr,
            "pixcorr_425": pix425_arr,
            "ssim": ssim_arr,
            "clip_vitl14_cos": clip_cos_arr,
            "clip_vitl14_2way": clip_2way_arr,
            "inception_cos": inc_cos_arr,
            "inception_2way": inc_2way_arr,
            "alexnet2_2way": al2_2way_arr,
            "alexnet5_2way": al5_2way_arr,
            "effnet_b1_dist": eff_dist_arr,
            "effnet_b1_corr": eff_corr_arr,
            "swav_dist": swav_dist_arr,
            "swav_corr": swav_corr_arr,
        }

        summary = {
            "swav_backbone": self.swav_name,
            "pixcorr_64": bootstrap_ci(pix64_arr, n_boot=n_boot),
            "pixcorr_425": bootstrap_ci(pix425_arr, n_boot=n_boot),
            "ssim": bootstrap_ci(ssim_arr, n_boot=n_boot),
            "clip_vitl14_cos": bootstrap_ci(clip_cos_arr, n_boot=n_boot),
            "clip_vitl14_2way": bootstrap_ci(clip_2way_arr, n_boot=n_boot),
            "inception_cos": bootstrap_ci(inc_cos_arr, n_boot=n_boot),
            "inception_2way": bootstrap_ci(inc_2way_arr, n_boot=n_boot),
            "alexnet2_2way": bootstrap_ci(al2_2way_arr, n_boot=n_boot),
            "alexnet5_2way": bootstrap_ci(al5_2way_arr, n_boot=n_boot),
            "effnet_b1_dist": bootstrap_ci(eff_dist_arr, n_boot=n_boot),
            "effnet_b1_corr": bootstrap_ci(eff_corr_arr, n_boot=n_boot),
            "swav_dist": bootstrap_ci(swav_dist_arr, n_boot=n_boot),
            "swav_corr": bootstrap_ci(swav_corr_arr, n_boot=n_boot),
            "per_sample": {k: v.tolist() for k, v in per_sample.items()},
        }
        return summary
