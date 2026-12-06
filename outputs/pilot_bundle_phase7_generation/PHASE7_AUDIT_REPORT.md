# Phase 7 Gate E Audit Report (Val-Only `val_sweep_50`, Zero Test Leakage)

- **Test-Set Lock (`sub-08/test_eeg.npy` SHA-256)**: `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9`
- **Pytest**: `PASS` (`......................                                                   [100%]
============================== warnings summary ===============================
tests/test_generation.py::test_vae_latent_scaling_consistency_and_batch_integrity
  C:\Users\Kush\Downloads\NeuroAlign-LDM\.venv\lib\site-packages\huggingface_hub\utils\_validators.py:206: UserWarning: The `local_dir_use_symlinks` argument is deprecated and ignored in `hf_hub_download`. Downloading to a local directory does not use symlinks anymore.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
22 passed, 1 warning in 67.26s (0:01:07)`)
- **Locked Hyperparameters**: `w_prior=1.5, k=8, norm=raw, t_init=1.0, w_sd=7.0, ip_scale=1.0, bs=4`
- **Hardware Performance**: Peak VRAM `2.78 GB`, Locked Speed `2.878 s/img`

## 6-Way Validation Attribution Table (Independent Non-Circular Metrics)
| Metric | Layout VAE | Raw No-Prior | Locked Dual-Pathway | Shuffled EEG | Noise EEG | Oracle CLIP | BAG (vs Shuf) | p-val (vs Shuf) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PixCorr 64x64 | 0.3339 | 0.0293 | **0.0700** | 0.0071 | -0.0621 | 0.2131 | **0.305** | 1.23e-01 |
| PixCorr 425x425 | 0.3183 | 0.0245 | **0.0646** | 0.0057 | -0.0577 | 0.1959 | **0.310** | 1.23e-01 |
| SSIM | 0.4626 | 0.2240 | **0.2692** | 0.2427 | 0.4071 | 0.2742 | **0.841** | 5.15e-01 |
| OpenAI CLIP ViT-L/14 Cos | 0.5270 | 0.5236 | **0.5824** | 0.5212 | 0.5698 | 0.8483 | **0.187** | 1.37e-06 |
| OpenAI CLIP ViT-L/14 2-Way (%) | 51.22 | 61.22 | **79.31** | 50.45 | 48.53 | 98.24 | **0.604** | 1.39e-06 |
| Inception-v3 Cos | 0.3198 | 0.4684 | **0.5012** | 0.4715 | 0.4396 | 0.7277 | **0.116** | 9.39e-03 |
| Inception-v3 2-Way (%) | 50.61 | 55.39 | **62.57** | 50.08 | 46.04 | 97.63 | **0.263** | 7.96e-04 |
| AlexNet(2) 2-Way (%) | 56.33 | 76.49 | **83.55** | 55.71 | 51.10 | 93.51 | **0.737** | 3.22e-06 |
| AlexNet(5) 2-Way (%) | 54.94 | 79.84 | **85.80** | 51.06 | 51.55 | 99.59 | **0.716** | 6.40e-08 |
| EfficientNet-B1 Dist (lower better) | 1.0002 | 0.9555 | **0.9056** | 0.9848 | 0.9972 | 0.4962 | **0.162** | 3.01e-06 |
| ResNet50_ImageNetV2 Dist (lower better) | 0.9818 | 0.9263 | **0.8613** | 0.9660 | 0.9723 | 0.3833 | **0.180** | 1.76e-08 |

## Gate E Checks
| Check | Status | Key Detail |
|---|---|---|
| Check 1 — Test Lock & Unit Tests | **PASS** | SHA-256 intact; full pytest passed |
| Check 2 — Hardware & Batch Integrity | **PASS** | Peak VRAM `2.78 GB`; `2.878 s/img` |
| Check 3 — Flow Prior Gain | **PASS** | ViT-L/14 2-way `61.2% -> 79.3%` |
| Check 4 — Causal Brain Attribution (BAG) | **WARN** | ViT-L/14 BAG `0.604` (`p=1.39e-06`) |
| Check 5 — 8-Seed Uncertainty Audit | **PASS** | `u_img_clip` `r=-0.431`, AUROC `0.769` |
| Check 6 — Publication Visual Panels | **PASS** | Attribution + Ambiguity heatmaps saved |
