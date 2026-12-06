# Phase 6 Gate D Audit Report (Val-Only, Zero Test Leakage)

- **Test-Set Lock (`sub-08/test_eeg.npy` SHA-256)**: `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9`
- **Pytest**: `PASS` (`..................                                                       [100%]
18 passed in 11.04s`)
- **Training Peak VRAM**: `2.91 GB` | **Calibrated `sigma_cond`**: `0.02121`
- **Locked ODE Inference**: `solver=euler, steps=15, w_prior=3.0, n_samples=8`
- **Portable Bundle Size**: `76.13 MB`

## Gate D Checks 1-6 Summary
| Check | Result | Status |
|---|---|---|
| **Check 1 — Test Lock & Unit Tests** | `pytest` exit `0`; SHA-256 intact | **PASS** |
| **Check 2 — Retrieval Preservation (10-Sub Mean k=4 200-way)** | Raw `22.65%` -> Flow Prior 8-samp `16.70%` | **PASS** |
| **Check 3 — Norm & Manifold Rank Restoration (sub-08)** | L2 norm `25.79±1.26` (GT `22.13`); Eff-Rank `48.9 -> 65.2`; FCD `634.8 -> 279.6` (1s) / `370.3` (8s) | **WARN** |
| **Check 4 — Condition Obedience (sub-08 val)** | Real `18.88%` vs Shuffled `0.42%` vs Noise `0.38%` | **PASS** |
| **Check 5 — Generative Uncertainty (`u_flow`)** | AUROC `u_flow=0.611`, Combined `0.597` | **PASS** |
| **Check 6 — SD 1.5 Val 6-Image Smoke Check** | Peak VRAM `2.45 GB`; 6-img cos `raw=0.128 -> prior=0.456` | **PASS** |
