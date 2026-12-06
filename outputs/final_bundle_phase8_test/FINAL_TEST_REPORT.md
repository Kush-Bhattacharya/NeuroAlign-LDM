# NeuroAlign-LDM — Final Locked 200-Concept Test Evaluation Report

- **Locked `sub-08/test_eeg.npy` SHA-256**: `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9` (unchanged pre/post evaluation; zero post-hoc tuning)
- **Frozen Phase 7 Hyperparameters**: `w_prior=1.5`, `prior_n_samples=8`, `norm_mode=raw`, `w_sd=7.0`, `ip_adapter_scale=1.0`, `steps=25`, `batch_size=4`, `t_init=1.00 / 0.85`
- **Hardware Performance**: Peak RTX 4050 VRAM `3.93 GB` (`<= 5.20 GB` strict cutoff)

## Pillar 1 — Zero-Shot 200-Concept Brain Retrieval & Generalization

| Repetitions (`k`) | 10-Sub Ensemble 200-Way Top-1 | `sub-08` Ridge-63 | `sub-08` Pilot (1-Sub) | `sub-08` Fine-Tuned | `sub-08` 5-Seed Ensemble | `sub-08` Flow Prior | `sub-08` FT 2-Way / Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k=1` (Single Trial) | 8.23% | 1.00% | 6.00% | 12.00% | 10.70% | 2.50% | 89.02% / 32.50% |
| `k=4` | 18.35% | 2.00% | 22.00% | 27.00% | 23.80% | 11.50% | 94.56% / 55.50% |
| `k=16` | 27.79% | 4.00% | 28.00% | 42.00% | 38.60% | 21.50% | 96.82% / 69.00% |
| `k=80` | 31.80% | 5.00% | 35.00% | 42.00% | 44.50% | 24.00% | 97.38% / 76.00% |

- **9-vs-1 LOSO Locked Test (`sub-10`)**:
  - `k=4`: Zero-Shot Identity `7.00%` -> Mean Adapter `8.50%` -> FiLM K20/50/200 `6.00% / 5.50% / 10.50%` -> LowRank K200 `7.50%` -> Spatiotemporal K200 `10.50%`.
  - `k=80`: Zero-Shot Identity `13.00%` -> Mean Adapter `12.00%` -> Spatiotemporal K200 `16.50%`.
- **Semantic Distance Quartiles (`k=80`)**: Spearman `rho_top1=-0.063`, `rho_vitl14_cos=-0.330`. Q1 (closest) Top-1 `54.00%` / ViT-L 2-way `89.92%`; Q4 (farthest) Top-1 `44.00%` / ViT-L 2-way `74.43%`.

## Pillar 2 — Biological Fidelity & Spatial Provenance (`sub-08`)
- **63-Channel vs Posterior-17 Masked (`sub-08_finetuned`)**: `k=80` Top-1 `42.00%` (All-63) vs `32.50%` (Visual-17 masked); `k=4` Top-1 `27.00%` vs `16.00%`.
- **Test Saliency Ratio**: Posterior-17 / Frontal-6 gradient saliency ratio = **`3.33x`**.
- **Anomaly-AE Audit (`16,000` single trials)**: Flagged `2.59%` (`414 / 16000`); excluding flagged trials gives `k=80` clean Top-1 `42.00%` vs all `42.00%`, `k=1` clean `11.50%` vs all `11.50%`.

## Pillar 3 — Master 10-Condition Progressive Ablation & Attribution Ladder (Strictly Non-Circular `N=200`)

| Condition | PixCorr64 [95% CI] | SSIM [95% CI] | ViT-L/14 Cos [95% CI] | ViT-L/14 2-Way [95% CI] | Inception 2-Way [95% CI] | AlexNet(2) 2-Way | AlexNet(5) 2-Way | EffNet-B1 Dist | ResNet50_ImageNetV2 Dist |
|---|---|---|---|---|---|---|---|---|---|
| 1. Early Layout VAE Only (50-250ms) | 0.3529 [0.3205, 0.3867] | 0.4714 [0.4514, 0.4912] | 0.5237 [0.5158, 0.5323] | 51.62 [47.65, 55.64] | 50.31 [46.33, 54.38] | 59.20 [55.12, 63.31] | 55.80 [51.47, 60.22] | 1.0009 [0.9950, 1.0069] | 0.9841 [0.9780, 0.9890] |
| 2. Raw Brain-CLIP Direct (No Prior) | 0.0651 [0.0386, 0.0898] | 0.2159 [0.1925, 0.2408] | 0.5362 [0.5252, 0.5463] | 61.32 [57.06, 65.19] | 57.32 [52.94, 61.84] | 78.39 [75.36, 81.45] | 81.86 [78.67, 84.70] | 0.9501 [0.9400, 0.9593] | 0.9235 [0.9117, 0.9349] |
| 3. Phase 4 Pilot (1-Sub) + Flow Prior | 0.1029 [0.0758, 0.1298] | 0.2895 [0.2675, 0.3150] | 0.6065 [0.5961, 0.6174] | 80.19 [76.57, 83.51] | 65.66 [61.09, 70.28] | 80.57 [77.30, 83.93] | 88.85 [86.62, 90.88] | 0.8943 [0.8801, 0.9061] | 0.8085 [0.7885, 0.8268] |
| 4. Phase 5 Unified (10-Sub) + Flow Prior | 0.1270 [0.0987, 0.1546] | 0.2910 [0.2693, 0.3155] | 0.6024 [0.5923, 0.6127] | 80.63 [77.40, 83.81] | 69.59 [64.99, 74.04] | 86.93 [84.28, 89.51] | 92.34 [90.55, 94.11] | 0.8705 [0.8554, 0.8838] | 0.7981 [0.7769, 0.8161] |
| 5. NeuroAlign Semantic (`t=1.00`, k=80) | 0.1308 [0.1023, 0.1583] | 0.2934 [0.2719, 0.3181] | 0.6035 [0.5939, 0.6136] | 80.34 [77.12, 83.62] | 68.26 [63.88, 72.78] | 86.62 [83.89, 89.17] | 92.26 [90.41, 93.92] | 0.8750 [0.8604, 0.8879] | 0.7924 [0.7721, 0.8114] |
| 6. NeuroAlign Dual SDEdit (`t=0.85`, k=80) | 0.1790 [0.1521, 0.2067] | 0.3232 [0.2998, 0.3474] | 0.6033 [0.5927, 0.6141] | 80.54 [77.32, 83.78] | 66.67 [62.33, 71.13] | 85.92 [83.26, 88.56] | 92.31 [90.67, 93.86] | 0.8777 [0.8618, 0.8899] | 0.7985 [0.7788, 0.8168] |
| 7. NeuroAlign Matched `k=4` (`t=1.00`) | 0.1297 [0.1027, 0.1573] | 0.2849 [0.2623, 0.3101] | 0.5835 [0.5729, 0.5935] | 72.76 [68.52, 76.85] | 63.32 [59.16, 67.87] | 81.70 [78.75, 84.64] | 87.13 [84.70, 89.47] | 0.9025 [0.8876, 0.9158] | 0.8472 [0.8286, 0.8641] |
| 8. Shuffled EEG Control (Derangement) | 0.0507 [0.0259, 0.0738] | 0.2542 [0.2338, 0.2733] | 0.5262 [0.5158, 0.5367] | 49.41 [45.20, 53.78] | 49.02 [45.12, 53.02] | 49.22 [45.12, 53.22] | 47.43 [43.28, 51.56] | 0.9917 [0.9837, 0.9993] | 0.9696 [0.9600, 0.9797] |
| 9. Gaussian Noise EEG Control | -0.0764 [-0.1003, -0.0518] | 0.4078 [0.3895, 0.4275] | 0.5772 [0.5687, 0.5860] | 51.35 [47.18, 55.67] | 51.41 [47.39, 55.29] | 50.13 [46.48, 53.79] | 51.74 [47.98, 55.87] | 0.9858 [0.9774, 0.9938] | 0.9612 [0.9507, 0.9711] |
| 10. Oracle OpenAI/CLIP Upper Bound | 0.1894 [0.1637, 0.2162] | 0.2811 [0.2637, 0.2996] | 0.8501 [0.8393, 0.8604] | 99.87 [99.69, 99.98] | 98.32 [96.93, 99.44] | 94.52 [92.63, 96.30] | 99.06 [98.07, 99.68] | 0.4946 [0.4756, 0.5135] | 0.3822 [0.3624, 0.4026] |

### Causal Attribution (`BAG`) & Paired Wilcoxon Tests
- **ViT-L/14 2-Way**: `BAG (vs Shuffled) = 0.613` (`p=7.83e-28`), `BAG (vs Noise) = 0.598` (`p=1.83e-28`).
- **ViT-L/14 Cosine**: `BAG (vs Shuffled) = 0.239` (`p=1.40e-24`).
- **Inception-v3 2-Way**: `BAG (vs Shuffled) = 0.390` (`p=1.19e-20`).
- **AlexNet(2) / AlexNet(5) 2-Way**: `BAG = 0.826` / `0.868`.
- **Dual-Pathway SDEdit (`t=0.85`) PixCorr64 / SSIM**: PixCorr64 `BAG (vs Shuffled) = 0.925`, SSIM `BAG = 2.565` (`p_dual_vs_semantic PixCorr64 = 2.72e-07`).

## Honest Self-Critique — Uncertainty, SNR & Anti-Memorization
- **SNR & Uncertainty**: `u_flow` vs Split-Half SNR `r=0.003` (`p=0.9706`), vs ViT-L/14 Cos `r=-0.437` (Bottom-25% failure AUROC `0.757`). 8-seed `u_img_clip` (`N=40`): vs ViT-L/14 Cos `r=-0.628`, failure AUROC `0.810`.
- **Anti-Memorization (`14,540` Training Images)**: Recon vs True Test ViT-L/14 Cos `0.6035` vs Nearest-Train Cos `0.7525`; Recon vs True Test PixCorr64 `0.1308` vs Nearest-Train `0.5132` (Max NN PixCorr `0.9192`, Copies `>0.75`: **`11 / 200`**).
- **Limitations**: Semantic retrieval accuracy still scales strongly with repetition averaging (`k=1` vs `k=80`); low-level spatial fidelity from 63-channel scalp EEG (`PixCorr`, `SSIM`) remains inherently bounded compared to 7T fMRI due to skull volume conduction; diffusion hallucination adds realistic fine texture beyond true visual detail (quantified via 8-seed `u_img`).
