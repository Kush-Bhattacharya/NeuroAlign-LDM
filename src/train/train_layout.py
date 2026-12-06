"""Phase 4B: Train early-EEG 4x16x16 layout regressors (GPU Ridge/MLP) and 64x64 Beta-VAE."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from PIL import Image
from torchvision import transforms

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.metrics import compute_batch_pixcorr_ssim
from src.models.layout_vae import ConvBetaVAE, EarlyLayoutMLP
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

SD15_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.reshape(len(a), -1).astype(np.float64)
    b_f = b.reshape(len(b), -1).astype(np.float64)
    num = np.sum(a_f * b_f, axis=1)
    den = np.clip(np.linalg.norm(a_f, axis=1) * np.linalg.norm(b_f, axis=1), 1e-12, None)
    return float(np.mean(num / den))


@torch.inference_mode()
def solve_ridge_gpu(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    alphas: np.ndarray,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Solve centered Ridge normal equations `(X^T X + alpha I) W = X^T Y` on GPU."""
    xt = torch.from_numpy(x_tr).to(device=device, dtype=torch.float32)
    yt = torch.from_numpy(y_tr).to(device=device, dtype=torch.float32)
    xv = torch.from_numpy(x_va).to(device=device, dtype=torch.float32)
    yv = torch.from_numpy(y_va).to(device=device, dtype=torch.float32)

    x_mean = xt.mean(dim=0, keepdim=True)
    y_mean = yt.mean(dim=0, keepdim=True)
    xc = xt - x_mean
    yc = yt - y_mean
    xvc = xv - x_mean

    xtx = xc.T @ xc
    xty = xc.T @ yc
    eye = torch.eye(xc.shape[1], device=device, dtype=torch.float32)

    best_alpha = float(alphas[0])
    best_mse = float("inf")
    best_w = None
    best_pred = None

    for alpha in alphas:
        a_val = float(alpha)
        w = torch.linalg.solve(xtx + a_val * eye, xty)
        pred_va = xvc @ w + y_mean
        mse = float(F.mse_loss(pred_va, yv).item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = a_val
            best_w = w
            best_pred = pred_va

    assert best_w is not None and best_pred is not None
    intercept = (y_mean - x_mean @ best_w).squeeze(0).cpu().numpy()
    coef = best_w.T.cpu().numpy()
    return best_alpha, coef, intercept, best_pred.cpu().numpy()


def _load_early_eeg(
    subject: str,
    channel_mode: str,
    t0: int,
    t1: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load k=4 averaged early-window `[50, 250] ms` EEG standardized per-trial/per-channel."""
    sub_dir = PATHS.processed / subject
    ch_idx = resolve_channel_indices(subject, channel_mode)

    tr_mmap = np.load(sub_dir / "train_eeg.npy", mmap_mode="r")
    va_mmap = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")

    tr_avg = np.mean(tr_mmap[:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
    va_avg = np.mean(va_mmap[:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)

    tr_std = standardize_per_trial_per_channel(tr_avg).reshape(len(tr_avg), -1)
    va_std = standardize_per_trial_per_channel(va_avg).reshape(len(va_avg), -1)
    return tr_std, va_std


def _train_mlp_regressor(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
) -> Tuple[EarlyLayoutMLP, np.ndarray]:
    reg_cfg = cfg["layout_regressor"]

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(x_va).to(device)

    model = EarlyLayoutMLP(
        in_dim=x_tr.shape[1],
        out_dim=y_tr.shape[1],
        hidden_dim=int(reg_cfg["mlp_hidden_dim"]),
        dropout=float(reg_cfg["mlp_dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(reg_cfg["lr"]),
        weight_decay=float(reg_cfg["weight_decay"]),
    )
    epochs = int(reg_cfg["epochs"])
    batch_size = int(reg_cfg["batch_size"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    best_preds = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(x_tr_t), device=device)
        for start in range(0, len(x_tr_t), batch_size):
            b = perm[start : start + batch_size]
            xb = x_tr_t[b]
            yb = y_tr_t[b]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                va_pred = model(x_va_t).float().cpu().numpy()
        val_mse = float(np.mean((va_pred - y_va) ** 2))
        if val_mse < best_loss:
            best_loss = val_mse
            best_preds = va_pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None and best_preds is not None
    model.load_state_dict(best_state)
    return model, best_preds


@torch.inference_mode()
def _decode_sd_vae_latents(
    latents_4x16: np.ndarray,
    device: torch.device,
    out_size: int = 64,
) -> np.ndarray:
    """Bilinearly upsample `(N, 4, 16, 16)` to `(N, 4, 64, 64)` and decode via SD 1.5 VAE."""
    vae = AutoencoderKL.from_pretrained(SD15_REPO, subfolder="vae", dtype=torch.float16).to(device).eval()
    vae.enable_slicing()
    scale = float(vae.config.scaling_factor)

    z_16 = torch.from_numpy(latents_4x16.astype(np.float32)).to(device)
    z_64 = F.interpolate(z_16, size=(64, 64), mode="bilinear", align_corners=False) / scale
    decoded = vae.decode(z_64.to(dtype=torch.float16)).sample
    imgs = (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5
    imgs = F.interpolate(imgs, size=(out_size, out_size), mode="bilinear", align_corners=False)
    out = imgs.permute(0, 2, 3, 1).cpu().numpy()
    del vae
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _preload_64x64_uint8_tensor(rel_paths: List[str], size: int = 64) -> torch.Tensor:
    """Preload all images once as a compact `(N, 3, size, size)` `uint8` tensor (~178 MB)."""
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.PILToTensor(),
    ])
    buf = torch.empty((len(rel_paths), 3, size, size), dtype=torch.uint8)
    for i, rel in enumerate(rel_paths):
        with Image.open(PATHS.imgs / rel) as img:
            buf[i] = tf(img.convert("RGB"))
    return buf


def _train_beta_vae_baseline(
    train_imgs_u8: torch.Tensor,
    val_imgs_u8: torch.Tensor,
    eeg_tr: np.ndarray,
    eeg_va: np.ndarray,
    cfg: Dict[str, Any],
    device: torch.device,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Train 64x64 Beta-VAE with GPU-resident uint8->float images + GPU Ridge z regressor."""
    bvae_cfg = cfg["beta_vae"]
    latent_dim = int(bvae_cfg["latent_dim"])
    epochs = int(bvae_cfg["epochs"])
    batch_size = int(bvae_cfg["batch_size"])
    lr = float(bvae_cfg["lr"])
    alphas = np.asarray([float(a) for a in cfg["layout_regressor"]["ridge_alphas"]])

    # ~178 MB uint8 on GPU -> zero disk/CPU JPEG decoding inside epochs!
    tr_gpu = train_imgs_u8.to(device)
    va_gpu = val_imgs_u8.to(device)
    val_imgs_np = (val_imgs_u8.permute(0, 2, 3, 1).numpy().astype(np.float32)) / 255.0

    results: Dict[str, Any] = {}
    best_pixcorr = -1.0
    best_val_imgs_pred = None

    for b_idx_run, beta in enumerate([float(b) for b in bvae_cfg["betas"]]):
        model = ConvBetaVAE(latent_dim=latent_dim).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        for epoch in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tr_gpu), device=device)
            data_wait_s = 0.0
            compute_s = 0.0

            for start in range(0, len(tr_gpu), batch_size):
                t_d0 = time.perf_counter()
                xb = tr_gpu[perm[start : start + batch_size]].float() / 255.0
                if b_idx_run == 0 and epoch == 1 and device.type == "cuda":
                    torch.cuda.synchronize()
                data_wait_s += time.perf_counter() - t_d0

                t_c0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    recon, mu, logvar = model(xb)
                    recon_loss = F.mse_loss(recon, xb)
                    kld = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
                    loss = recon_loss + beta * 1e-3 * kld
                loss.backward()
                opt.step()
                if b_idx_run == 0 and epoch == 1 and device.type == "cuda":
                    torch.cuda.synchronize()
                compute_s += time.perf_counter() - t_c0

            if b_idx_run == 0 and epoch == 1:
                peak_ep1 = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
                print(
                    f"  [BetaVAE b={beta:.1f} ep1] data_wait={data_wait_s*1e3:.1f} ms | "
                    f"gpu_compute={compute_s*1e3:.1f} ms | peak_vram={peak_ep1:.2f} GB",
                    flush=True,
                )

        model.eval()
        with torch.inference_mode():
            tr_mu_list = []
            for start in range(0, len(tr_gpu), batch_size):
                mu, _ = model.encode(tr_gpu[start : start + batch_size].float() / 255.0)
                tr_mu_list.append(mu.cpu().numpy())
            tr_mu = np.concatenate(tr_mu_list, axis=0)

            va_mu_list = []
            for start in range(0, len(va_gpu), batch_size):
                mu, _ = model.encode(va_gpu[start : start + batch_size].float() / 255.0)
                va_mu_list.append(mu.cpu().numpy())
            va_mu = np.concatenate(va_mu_list, axis=0)

        _, _, _, pred_va_mu = solve_ridge_gpu(eeg_tr, tr_mu, eeg_va, va_mu, alphas, device)

        with torch.inference_mode():
            dec_list = []
            for start in range(0, len(pred_va_mu), batch_size):
                zb = torch.from_numpy(pred_va_mu[start : start + batch_size]).to(device)
                dec_list.append(model.decode(zb).permute(0, 2, 3, 1).cpu().numpy())
            dec_imgs = np.concatenate(dec_list, axis=0)

        pixcorr, ssim = compute_batch_pixcorr_ssim(dec_imgs[:200], val_imgs_np[:200])
        latent_mse = float(np.mean((pred_va_mu - va_mu) ** 2))

        ckpt_path = PATHS.checkpoints / "layout" / f"sub-08_beta_vae_b{beta:.1f}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "beta": beta,
                "latent_dim": latent_dim,
                "vae_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )

        results[f"beta_{beta:.1f}"] = {
            "beta": beta,
            "val_latent_mse": latent_mse,
            "val_pixcorr_200": pixcorr,
            "val_ssim_200": ssim,
            "val_pixcorr_10": compute_batch_pixcorr_ssim(dec_imgs[:10], val_imgs_np[:10])[0],
            "val_ssim_10": compute_batch_pixcorr_ssim(dec_imgs[:10], val_imgs_np[:10])[1],
        }
        if pixcorr > best_pixcorr:
            best_pixcorr = pixcorr
            best_val_imgs_pred = dec_imgs[:10]

    del tr_gpu, va_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    assert best_val_imgs_pred is not None
    return results, best_val_imgs_pred


def _save_layout_grid(
    gt_imgs: np.ndarray,
    oracle_sd: np.ndarray,
    eeg_sd: np.ndarray,
    eeg_bvae: np.ndarray,
    out_path: Path,
) -> None:
    rows = [
        ("GT (64x64)", gt_imgs),
        ("Oracle 4x16x16 SD-VAE", oracle_sd),
        ("EEG 4x16x16 SD-VAE", eeg_sd),
        ("EEG 64x64 Beta-VAE", eeg_bvae),
    ]
    n = len(gt_imgs)
    fig, axes = plt.subplots(len(rows), n, figsize=(2.1 * n, 2.2 * len(rows)), dpi=150)
    for r_i, (label, imgs) in enumerate(rows):
        for c_i in range(n):
            axes[r_i, c_i].imshow(np.clip(imgs[c_i], 0.0, 1.0))
            axes[r_i, c_i].axis("off")
            if c_i == 0:
                axes[r_i, c_i].set_title(label, fontsize=8, loc="left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run Part 4B early-EEG structural layout pathway and Beta-VAE baseline."""
    parser = argparse.ArgumentParser(description="Phase 4B: Early-EEG Structural Layout Pathway.")
    parser.add_argument("--subject", type=str, default="sub-08")
    args = parser.parse_args()

    cfg = load_config("stage_hygiene_layout.yaml")
    set_seed(int(cfg["seed"]))
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    t0, t1 = [int(v) for v in cfg["early_sample_slice"]]
    alphas = np.asarray([float(a) for a in cfg["layout_regressor"]["ridge_alphas"]])

    y_tr_4x16 = np.load(PATHS.targets / "vae_4x16x16_train.npy").astype(np.float32)
    y_va_4x16 = np.load(PATHS.targets / "vae_4x16x16_val.npy").astype(np.float32)
    y_tr_flat = y_tr_4x16.reshape(len(y_tr_4x16), -1)
    y_va_flat = y_va_4x16.reshape(len(y_va_4x16), -1)

    pca_256 = joblib.load(PATHS.targets / "vae_pca256_model.joblib")
    y_tr_pca = pca_256.transform(y_tr_flat).astype(np.float32)
    y_va_pca = pca_256.transform(y_va_flat).astype(np.float32)

    eeg_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    regressor_results: Dict[str, Any] = {}
    best_run_name = ""
    best_val_mse = float("inf")
    best_pred_4x16: np.ndarray | None = None
    best_channel_mode = "visual17"

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for ch_mode in ("visual17", "all63"):
        x_tr, x_va = _load_early_eeg(args.subject, ch_mode, t0, t1)
        eeg_cache[ch_mode] = (x_tr, x_va)

        a_dir, coef_dir, int_dir, p_r_dir_flat = solve_ridge_gpu(x_tr, y_tr_flat, x_va, y_va_flat, alphas, device)
        p_r_dir = p_r_dir_flat.reshape(-1, 4, 16, 16)

        a_pca, coef_pca, int_pca, p_r_pca_256 = solve_ridge_gpu(x_tr, y_tr_pca, x_va, y_va_pca, alphas, device)
        p_r_pca = pca_256.inverse_transform(p_r_pca_256).reshape(-1, 4, 16, 16)

        m_mlp_dir, p_mlp_dir_flat = _train_mlp_regressor(x_tr, y_tr_flat, x_va, y_va_flat, cfg, device, int(cfg["seed"]))
        p_mlp_dir = p_mlp_dir_flat.reshape(-1, 4, 16, 16)

        m_mlp_pca, p_mlp_pca_256 = _train_mlp_regressor(x_tr, y_tr_pca, x_va, y_va_pca, cfg, device, int(cfg["seed"]))
        p_mlp_pca = pca_256.inverse_transform(p_mlp_pca_256).reshape(-1, 4, 16, 16)

        for model_name, preds, obj in (
            (f"{ch_mode}_ridge_direct1024", p_r_dir, {"type": "ridge", "target": "direct1024", "alpha": a_dir, "coef": coef_dir, "intercept": int_dir}),
            (f"{ch_mode}_ridge_pca256", p_r_pca, {"type": "ridge", "target": "pca256", "alpha": a_pca, "coef": coef_pca, "intercept": int_pca}),
            (f"{ch_mode}_mlp_direct1024", p_mlp_dir, {"type": "mlp", "target": "direct1024", "state_dict": m_mlp_dir.state_dict()}),
            (f"{ch_mode}_mlp_pca256", p_mlp_pca, {"type": "mlp", "target": "pca256", "state_dict": m_mlp_pca.state_dict()}),
        ):
            mse = float(np.mean((preds - y_va_4x16) ** 2))
            cos = _cosine_mean(preds, y_va_4x16)
            regressor_results[model_name] = {"val_latent_mse": mse, "val_latent_cosine": cos}
            if mse < best_val_mse:
                best_val_mse = mse
                best_run_name = model_name
                best_pred_4x16 = preds.astype(np.float32)
                best_channel_mode = ch_mode
                best_ckpt_obj = obj

    assert best_pred_4x16 is not None
    ckpt_dir = PATHS.checkpoints / "layout"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "best_model_name": best_run_name,
            "channel_mode": best_channel_mode,
            "early_sample_slice": [t0, t1],
            "payload": best_ckpt_obj,
        },
        ckpt_dir / f"{args.subject}_best_layout.pt",
    )

    n_dec = int(cfg["layout_regressor"]["n_decode_samples"])
    val_imgs_u8 = _preload_64x64_uint8_tensor(splits["val"]["image_paths"], size=64)
    train_imgs_u8 = _preload_64x64_uint8_tensor(splits["train"]["image_paths"], size=64)
    val_imgs_np = (val_imgs_u8.permute(0, 2, 3, 1).numpy().astype(np.float32)) / 255.0

    oracle_dec_10 = _decode_sd_vae_latents(y_va_4x16[:n_dec], device=device, out_size=64)
    eeg_dec_10 = _decode_sd_vae_latents(best_pred_4x16[:n_dec], device=device, out_size=64)

    oracle_pixcorr_10, oracle_ssim_10 = compute_batch_pixcorr_ssim(oracle_dec_10, val_imgs_np[:n_dec])
    eeg_pixcorr_10, eeg_ssim_10 = compute_batch_pixcorr_ssim(eeg_dec_10, val_imgs_np[:n_dec])

    x_tr_best, x_va_best = eeg_cache[best_channel_mode]
    bvae_results, bvae_dec_10 = _train_beta_vae_baseline(
        train_imgs_u8, val_imgs_u8, x_tr_best, x_va_best, cfg, device
    )

    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0

    fig_path = PATHS.figures / f"{args.subject}_phase4b_layout_val.png"
    _save_layout_grid(val_imgs_np[:n_dec], oracle_dec_10, eeg_dec_10, bvae_dec_10, fig_path)

    summary = {
        "subject": args.subject,
        "peak_vram_gb": peak_vram,
        "early_window_ms": cfg["early_window_ms"],
        "early_sample_slice": [t0, t1],
        "regressors": regressor_results,
        "best_layout_model": {
            "name": best_run_name,
            "channel_mode": best_channel_mode,
            "val_latent_mse": regressor_results[best_run_name]["val_latent_mse"],
            "val_latent_cosine": regressor_results[best_run_name]["val_latent_cosine"],
            "sd_vae_decode_10": {"pixcorr": eeg_pixcorr_10, "ssim": eeg_ssim_10},
            "oracle_4x16x16_decode_10": {"pixcorr": oracle_pixcorr_10, "ssim": oracle_ssim_10},
        },
        "beta_vae_64x64": bvae_results,
        "figure": str(fig_path.relative_to(PATHS.root).as_posix()),
    }

    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    out_json = PATHS.metrics / f"{args.subject}_phase4b_layout.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Phase 4B Layout Summary ({args.subject}, peak VRAM={peak_vram:.2f} GB) ===")
    for k, v in regressor_results.items():
        print(f"  {k:28s}: val_mse={v['val_latent_mse']:.4f}, val_cos={v['val_latent_cosine']:.4f}")
    print(f"Best 4x16x16 ({best_run_name}) 10-img SD-VAE decode: PixCorr={eeg_pixcorr_10:.4f}, SSIM={eeg_ssim_10:.4f} (Oracle 4x16x16: PixCorr={oracle_pixcorr_10:.4f}, SSIM={oracle_ssim_10:.4f})")
    for bk, bv in bvae_results.items():
        print(f"  Beta-VAE {bk}: val_200 PixCorr={bv['val_pixcorr_200']:.4f}, SSIM={bv['val_ssim_200']:.4f}")


if __name__ == "__main__":
    main()
