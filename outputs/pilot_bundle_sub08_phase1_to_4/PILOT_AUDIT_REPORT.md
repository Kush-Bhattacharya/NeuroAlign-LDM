# NeuroAlign-LDM — Phase 1–4 Pilot Audit Report (`sub-08`)

> **Zero-Test-Leakage Guarantee:** All Phase 4 training and Checks A–H were executed strictly on `train_eeg.npy` (1,454 concepts / 14,540 images) and `val_eeg.npy` (200 unseen concepts / 2,000 images). `test_eeg.npy` was never passed to any trained Phase 4 model.

## 1. Guardrails & Unit Tests
- **Pytest (`test_splits`, `test_preprocessing`, `test_dataloader`):** PASSED (exit code `0`)
- **MVNN Whiteners SPD:** All 4 sessions verified symmetric (`max_asymmetry < 1e-6`) and positive-definite (`min_eig >= 1e-5`).

## 2. Theoretical & Biological Checks Summary (Validation Set Only)
| Check | Description | Key Result | Status |
|---|---|---|---|
| **A — Scalp Saliency & Occlusion** | Post-17 vs Frontal-6 gradient ratio & 100 ms occlusion | Ratio `2.32x`, peak drop `17.70%` @ `100-200 ms` | **PASS** |
| **B — Representation Geometry** | Effective rank & Wang-Isola uniformity/alignment | Eff. rank `35.1` (GT `239.0`), pair cos `0.0284`, align cos `0.1863` | **PASS** |
| **C — Negative Controls** | Real vs Shuffled vs Noise (`200-way Top-1`) | Real `21.77%` vs Shuf `0.65%` vs Noise `0.60%` | **PASS** |
| **D — Repetition Scaling (`k=1..4`)** | 200-way Top-1 with 95% bootstrap CI | `k=1: 11.30%`, `k=2: 15.55%`, `k=3: 19.65%`, `k=4: 21.50%` | **PASS** |
| **E — Semantic Distance** | Spearman corr & Q1..Q4 (`200-way Top-1`) | `rho=-0.018`, Q1 `23.20%` -> Q4 `21.20%` | **PASS** |
| **F — Anti-Memorization NN** | True unseen vs nearest train vs random val | True `0.1863` vs Train-NN `0.3134` vs Rand `0.0316` | **PASS** |
| **G — Hygiene Interaction (`k=1`)** | Anomaly-AE clean vs flagged & N2N DAE inference | Raw `k=1` Top-1 `10.82%` vs DAE `2.12%` (`exclude_dae_from_brain_clip_inference`) | **PASS** |
| **H — Visual Showcase** | 6 successes + 2 honest failure cases on `val` | Rendered with GT, Early Layout, Top-3 retrieved | **PASS** |

## 3. Phase 3–4 Highlights & Limitations
- **Phase 3 Noise Ceiling:** `r_SB = 0.392` @ `175 ms`.
- **Phase 4A Hygiene:** N2N DAE Val MSE `1.9005 -> 0.9492`; Anomaly AE ROC-AUC `0.9908`.
- **Phase 4B Layout:** `visual17_mlp_pca256` Val MSE `0.3866`, SD-VAE 10-img `PixCorr=0.2540`.
- **Phase 4C Brain-CLIP:** `masked_cos0.1` (`2.53M` params) achieves `val k=4` Top-1 `21.73%` / Top-5 `51.35%`.
- **Honest Limitations:** Single-subject (`sub-08`) pilot only; early EEG layout captures coarse luminance/color blobs rather than sharp edges; N2N DAE smooths high-frequency spatiotemporal signal so raw MVNN trials remain superior if `dae_inference_recommendation == 'exclude_dae_from_brain_clip_inference'`.