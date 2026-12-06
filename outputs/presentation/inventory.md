# NeuroAlign-LDM Ground-Truth Repository Inventory

- **Generated**: `2026-11-26T21:16:49` (CPU-only, `facts.json`: `575` entries, `0` PENDING, `0` NOT FOUND)
- **Phase 8 Status**: `complete`
- **`sub-08/test_eeg.npy` SHA-256 Lock**: `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9` (matches Phases 5–8 manifests: `True`)
- **Phase 3 Test Probe Note**: Phase 3 linear Ridge biological sanity probes (Probes A-C in sub-08_phase3_audit.json) evaluated test_eeg.npy; Phases 4-7 locked test_eeg.npy via SHA-256 and trained/selected exclusively on train/val; neural models evaluated strictly once on test_eeg.npy in Phase 8.

## 1. Phase-by-Phase Pipeline, Gates & Quantitative Evidence
| Phase | Scripts | Configs | Gate Status | Quantitative Evidence |
|---|---|---|---|---|
| Phase 1 — Splits, Cache & SD1.5 Bench | `make_splits.py, cache_targets.py, bench_sd15.py` | `paths.yaml, stage_generation_eval.yaml` | **Gate A: PASS** | 1,454/200/200 disjoint concepts; norm mean=22.20; SD1.5 peak VRAM=2.267 GB |
| Phase 2 — 10-Subject EEG Preprocessing | `preprocess_subject.py` | `preprocess.yaml` | **PASS** | 10 subjects (sub-01..10) 63ch @ 200Hz; train-only LedoitWolf MVNN SPD verified |
| Phase 3 — Biological Audit (sub-08) | `stage1_audit.py` | `preprocess.yaml` | **Gate B: PASS** | Noise ceiling r_SB=0.392 @ 175ms; pre-0ms=0.5%; ICA/baseline locked true |
| Phase 4 — Hygiene, Layout & Pilot Brain-CLIP | `train_hygiene.py, train_layout.py, train_brain_clip.py, pilot_full_audit.py` | `stage_hygiene_layout.yaml, stage_brain_clip.yaml` | **Gate C / Audit A-H: PASS** | Pilot val k=4=21.73%; N2N-DAE dropped (2.12% vs 10.82% k=1); Anomaly AUC=0.9908 |
| Phase 5 — 10-Subject Unified, LOSO & Ensemble | `bench_phase5_hardware.py, train_multisubject.py, train_loso.py, phase5_full_audit.py` | `stage_multisubject.yaml` | **PASS (fMRI skipped)** | Unified 10sub val k=4=22.64%; sub08 FT=30.00%; LOSO Id=9.90%->Spatio200=12.88% |
| Phase 6 — Noise-Regularized Flow Prior | `train_flow_prior.py, phase6_full_audit.py` | `stage_flow_prior.yaml` | **Gate D: PASS (D2 norm WARN)** | Calibrated sigma_cond=0.02121; Obedience 18.88% vs 0.42% shuf; u_flow AUC=0.611 |
| Phase 7 — Dual-Pathway LDM & Val Sweep | `generate_ldm.py, run_phase7_sweep.py, phase7_full_audit.py` | `stage_generation_eval.yaml` | **Gate E: PASS (BAG WARN)** | val_sweep_50: ViT-L/14 2way=79.31% (BAG=0.604); u_img AUC=0.769 |
| Phase 8 — Locked 200-Concept Test & Demo | `evaluate_test.py, export_final_bundle.py, build_rsvp_game.py, app/demo.py` | `stage_generation_eval.yaml (locked)` | **FINAL TEST: PASS** | test k=80 Ens=44.50%; ViT-L 2way=80.34% (BAG=0.613); 23 pytest passed |

## 2. Config vs. Measured Output Disagreements (Honest Audit)
| Item | Config / Spec | Measured Output / Actual Practice | Explanation |
|---|---|---|---|
| Flow Prior CFG Scale (w_prior) | w_prior=3.0 (configs/stage_flow_prior.yaml::inference.w_prior) | w_prior=1.5 (stage_generation_eval.yaml & phase7_val_sweep.json -> val ViT-L/14 optimal) | Phase 6 standalone prior used w_prior=3.0 for 200-way retrieval, whereas Phase 7 val_sweep_50 tuned visual reconstruction end-to-end and locked w_prior=1.5 to curb over-saturated artifacts. |
| SD 1.5 Benchmark vs Locked Batch Size & Peak VRAM | benchmark.batch_size=2 (2.267 GB) / locked_phase7.batch_size=4 (2.777 GB) | Phase 8 evaluate_test.py peak VRAM = 3.932 GB (batch_size=4; probe bs=8 rejected at MAE=3.97/255 > 2.0/255) | Full Phase 8 process retains BrainCLIP/evaluator overhead alongside SD 1.5 probe, while staying strictly <= 5.20 GB; bs=4 passed integrity check (MAE 1.81/255 vs bs=8 3.97/255). |
| LOSO Adapter Type Config vs Evaluated Adapters | adapter_type=low_rank_film (configs/stage_multisubject.yaml::loso.adapter_type) | Three distinct adapters trained & reported: FiLM, LowRankResidual, SpatiotemporalSubjectAdapter (phase5_loso_val.json) | train_loso.py benchmarked all three adapter families across K=20, 50, 200 rather than a single combined low_rank_film variant. |
| SwAV Perceptual Evaluation Metric Backbone | Requested SwAV ResNet-50 perceptual distance (src/eval/metrics.py) | Fallback backbone: ResNet50_ImageNetV2 | torchvision/timm offline/local weight availability triggered automatic documented fallback from SwAV to ResNet50_ImageNetV2. |
| Test Set Single-Evaluation Lock Accounting (Phase 3 Ridge vs Phases 4-8 Neural Models) | Phase 4-8 policy: Strict zero-test-leakage lock until Phase 8 | Phase 3 stage1_audit.py ran linear Ridge sanity probes on test_eeg.npy (63ch=6.0%, 17ch=9.0%); Phases 4-7 locked test_eeg.npy SHA-256=0b0100913788be7b...; neural models evaluated strictly once in Phase 8. | Complete transparency: biological linear baseline check in Phase 3 read test_eeg.npy before Phase 4+ SHA-256 test-set lock began; no neural model saw test data before Phase 8. |

## 3. Repository-Evidenced Citations Inventory (20 works)
| ID | Citation / Software | First Verified Repo Occurrence |
|---|---|---|
| `gifford2022` | Gifford et al. (2022) — THINGS-EEG2 dataset & RSVP protocol (NeuroImage 264, 119754) | `README.md#L3` (4 files) |
| `hebart2019` | Hebart et al. (2019) — THINGS object concept image database (PLOS ONE 14(10)) | `outputs/pilot_bundle_phase5_multisubject/PHASE5_AUDIT_REPORT.md#L19` (9 files) |
| `rombach2022` | Rombach et al. (2022) — Latent Diffusion Models / Stable Diffusion 1.5 | `configs/stage_generation_eval.yaml#L3` (1 files) |
| `ye2023_ipadapter` | Ye et al. (2023) — IP-Adapter decoupled cross-attention image prompting | `src/data/cache_targets.py#L20` (6 files) |
| `meng2022_sdedit` | Meng et al. (2022) — SDEdit guided image synthesis & latent initialization (t_init) | `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L35` (6 files) |
| `liu2023_rectified_flow` | Liu et al. (2023) — Rectified Flow ODE generative prior | `README.md#L30` (8 files) |
| `radford2021_clip` | Radford et al. (2021) — OpenAI CLIP ViT-L/14 | `src/eval/metrics.py#L195` (2 files) |
| `ilharco2021_openclip` | Ilharco / Cherti et al. — OpenCLIP ViT-H/14 target embedding space | `src/data/cache_targets.py#L1` (3 files) |
| `wang_isola2020` | Wang & Isola (2020) — Hyperspherical Alignment and Uniformity | `outputs/pilot_bundle_sub08_phase1_to_4/PILOT_AUDIT_REPORT.md#L13` (3 files) |
| `ledoit_wolf2004` | Ledoit & Wolf (2004) — Shrinkage covariance estimation for MVNN whitening | `src/data/preprocess_subject.py#L14` (2 files) |
| `guggenmos2018_mvnn` | Guggenmos et al. (2018) — Multivariate Noise Normalization (MVNN) for EEG/MEG | `outputs/pilot_bundle_sub08_phase1_to_4/PILOT_AUDIT_REPORT.md#L7` (6 files) |
| `gramfort2013_mne` | Gramfort et al. (2013) — MNE-Python MEG/EEG analysis & standard_1005 montage | `configs/stage_multisubject.yaml#L35` (9 files) |
| `hyvarinen2000_fastica` | Hyvarinen & Oja (2000) — FastICA ocular & ECG component separation | `src/data/preprocess_subject.py#L122` (2 files) |
| `scotti2023_mindeye` | Scotti et al. (2023) — MindEye fMRI-to-image diffusion prior (contextual comparator) | `src/eval/metrics.py#L78` (1 files) |
| `li2024_atm` | Li et al. (2024) — ATM / Brain-CLIP EEG alignment comparator | `configs/stage_brain_clip.yaml#L1` (15 files) |
| `szegedy2016_inception` | Szegedy et al. (2016) — Inception-v3 perceptual evaluation | `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28` (7 files) |
| `krizhevsky2012_alexnet` | Krizhevsky et al. (2012) — AlexNet hierarchical features (Layers 2 & 5) | `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28` (7 files) |
| `tan2019_effnet` | Tan & Le (2019) — EfficientNet-B1 perceptual feature distance | `outputs/pilot_bundle_phase7_generation/PHASE7_AUDIT_REPORT.md#L27` (4 files) |
| `caron2020_swav` | Caron et al. (2020) / Wightman — SwAV & ResNet50_ImageNetV2 perceptual fallback | `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28` (4 files) |
| `song2021_ddim` | Song et al. (2021) — Denoising Diffusion Implicit Models (DDIM) | `src/eval/bench_sd15.py#L12` (4 files) |

## 4. Non-ICA Publication Figures Inventory (24 figures + 40 per-session ICA PNGs)
| Figure File | Dimensions & Size | Producer Script |
|---|---|---|
| `phase1_oracle_benchmark.png` | 3584x763 (3491.3 KB) | `src/eval/bench_sd15.py` |
| `phase5_ensemble_uncertainty_val.png` | 1634x660 (63.3 KB) | `src/train/train_multisubject.py` |
| `phase5_loso_calibration_curve.png` | 1185x704 (74.8 KB) | `src/train/train_loso.py` |
| `phase5_unified_learning_curves.png` | 2235x660 (107.5 KB) | `src/train/train_multisubject.py` |
| `phase6_flow_prior_learning_curves.png` | 2235x660 (111.1 KB) | `src/train/train_flow_prior.py` |
| `phase7_cfg_sweep.png` | 1185x660 (67.8 KB) | `src/eval/run_phase7_sweep.py` |
| `phase7_sdedit_tinit_sweep.png` | 1214x705 (115.1 KB) | `src/eval/run_phase7_sweep.py` |
| `phase7_uncertainty_downstream.png` | 2160x645 (62.7 KB) | `src/eval/phase7_full_audit.py` |
| `phase7_val_ambiguity_maps.png` | 2304x2310 (7283.3 KB) | `src/eval/phase7_full_audit.py` |
| `phase7_val_attribution_grid.png` | 2299x3060 (9033.1 KB) | `src/eval/phase7_full_audit.py` |
| `phase8_test_ambiguity_maps.png` | 2250x2306 (6980.6 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_bag_summary.png` | 1410x765 (66.6 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_hero_grid.png` | 2593x3660 (11236.8 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_memorization_check.png` | 1525x2235 (4107.9 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_rep_sweep.png` | 1275x735 (131.6 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_scalp_saliency.png` | 1539x645 (145.9 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_semantic_distance.png` | 1710x645 (42.6 KB) | `src/eval/evaluate_test.py` |
| `phase8_test_uncertainty_snr.png` | 2185x645 (141.3 KB) | `src/eval/evaluate_test.py` |
| `sub-08_phase3_erp_topomaps.png` | 1764x985 (518.8 KB) | `src/eval/stage1_audit.py` |
| `sub-08_phase3_manifold.png` | 1784x1335 (156.6 KB) | `src/eval/stage1_audit.py` |
| `sub-08_phase3_noise_ceiling.png` | 1287x678 (168.2 KB) | `src/eval/stage1_audit.py` |
| `sub-08_phase3_sliding_ridge.png` | 1635x1110 (156.0 KB) | `src/eval/stage1_audit.py` |
| `sub-08_phase4b_layout_val.png` | 3132x1312 (387.4 KB) | `src/train/train_layout.py` |
| `sub-08_phase4c_learning_curves.png` | 1935x1260 (308.6 KB) | `src/train/train_brain_clip.py` |
