# Phase 5 Multi-Subject Audit Report (Val-Only, Zero Test Leakage)

- **Test-Set Lock Verified (`sub-08/test_eeg.npy` SHA-256)**: `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9`
- **Hardware Profile**: `NVIDIA GeForce RTX 4050 Laptop GPU`, `bs=512`, `samples/s=5777.3`, `preproc_workers=4`
- **Pytest Suite**: Exit code `0` (`...............                                                          [100%]
15 passed in 11.64s`)

## Headline Validation Metrics (Unseen 200 Concepts / 2,000 Images)
| Metric | Result |
|---|---|
| 10-Subject Unified `val k=4` Mean 200-Way Top-1 | **22.64%** |
| 5-Member Ensemble `val k=4` Mean 200-Way Top-1 | **21.26%** |
| Ensemble `val k=4` Mean 2-Way / 50-Way / 200-Way Top-1 | **93.34% / 40.86% / 21.28%** |
| `sub-08` Phase 4 Pilot Baseline -> Unified -> Fine-Tune -> Ensemble | **21.73% -> 29.68% -> 30.00% -> 26.95%** |
| Ensemble `u_pred` Failure AUROC / Spearman vs EEG SNR | **0.512 / -0.058** |
| LOSO Held-Out `sub-10` Zero-Shot (Identity / MeanAdapter) | **9.90% / 10.75%** |
| LOSO Held-Out `sub-10` K=200 Calibration (LowRank / Spatiotemporal) | **10.43% / 12.88%** |
| Cross-Subject Inter-Subject CLIP Cosine Consistency (Off-Diag Mean) | **0.5173** |
| Optional THINGS-fMRI Status | `skipped_no_fmri_data_present` |
