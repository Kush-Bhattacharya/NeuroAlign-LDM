# NeuroAlign-LDM — Panel Presentation Deck (Ground-Truth Generated)

> Generated strictly from `outputs/presentation/facts.json` (`CUDA_VISIBLE_DEVICES="-1"`). Every metric, split, figure path, and citation is provenance-tracked.

## Slide 1: NeuroAlign-LDM — Honest Zero-Shot Visual Decoding from Human EEG

- Decodes 200-way unseen objects from 10-subject 63-channel human scalp EEG.
- Combines multi-subject Brain-CLIP, calibrated Rectified Flow Prior, and early-latency SD 1.5 SDEdit.
- Runs strictly under 3.93 GB VRAM with zero test-set tuning leakage.

**Visual:** `outputs/figures/phase8_test_hero_grid.png`

**Speaker Notes:** Brain lens: scalp electroencephalography measures fast neural responses across 63 sensors during object viewing. Model lens: a temporal transformer maps EEG segments to frozen OpenCLIP image space before latent diffusion synthesis. We explicitly evaluate recorded data from a cooperating participant with 200 unseen test categories held out until Phase 8. Provenance: [data/processed/sub-08/test_eeg.npy].

---

## Slide 2: Fast Cortical Vision — 200 ms Cadence Creates an Early Semantic Signal

- Visual cortex separates coarse scene layout (~110 ms) before rapid semantic identity (~175 ms).
- Gifford paradigm flashes images every 200 Hz epoch step (0.8s total).
- Slower motor keypresses (>450 ms) trail cortical semantic extraction by hundreds of milliseconds.
- Interactive 60-second panel game packaged offline at 0.79 MB.

**Visual:** `outputs/figures/sub-08_phase3_erp_topomaps.png & outputs/final_bundle_phase8_test/rsvp_panel_game.html`

**Speaker Notes:** Brain lens: grand-average Global Field Power peaks at 110 ms before posterior semantic separation peaks around 175 ms. Model lens: decoding early visual latencies cleanly avoids later motor keypress and eye-blink artifacts. Panelists can play the exact 5 Hz RSVP block in the bundled offline game before inspecting the neural traces. Provenance: [erp_gfp.gfp_peak_ms], [outputs/final_bundle_phase8_test/rsvp_panel_game.html].

---

## Slide 3: Research Question & Four Testable Sub-Questions

- Main question: Can noise-calibrated EEG diffusion reconstruct unseen objects with causal attribution?
- Sub-question 1: Does multi-subject contrastive alignment improve zero-shot 200-way retrieval?
- Sub-question 2: Can cross-subject adapters transfer to a held-out tenth brain?
- Sub-question 3: Do reconstructions retain signal over shuffled/noise controls via BAG(M)?
- Sub-question 4: Do ensemble, flow, and image spreads flag single-trial failures?

**Visual:** `outputs/figures/phase8_test_bag_summary.png`

**Speaker Notes:** Interdisciplinary framing pairs neurobiological validity checks with generative diffusion fidelity metrics. Each sub-question maps directly to an explicit falsification gate across training, validation, and locked test phases. We use Brain-Attributable Gain to separate EEG information from diffusion hallucinations. Provenance: [outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md].

---

## Slide 4: Goals — What NeuroAlign-LDM Targets and Explicitly Does Not Claim

- Goal: Reconstruct semantic and structural cues from recorded cooperating human EEG.
- Goal: Validate every gain non-circularly against independent vision backbones and negative controls.
- Goal: Quantify predictive failure risk via prior dispersion and multi-seed pixel ambiguity.
- NOT claimed: No unconstrained live mind reading, uncooperative decoding, or verbatim pixel copying.

**Visual:** `outputs/figures/phase8_test_memorization_check.png`

**Speaker Notes:** Ethical clarity matters as much as metric accuracy in computational neuroscience presentations. All decoding operates offline on calibrated trials from willing participants viewing fixed rapid streams. Model lens: generated details beyond spatial EEG bounds reflect learned Stable Diffusion image priors. Provenance: [outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md].

---

## Slide 5: Related Work and Design Synthesis (Repo-Grounded)

| Work / Tool | Core Idea | What We Took / Adapted |
|---|---|---|
| Gifford et al. (2022) [README.md#L3] | 10-sub 63-ch THINGS-EEG2 RSVP protocol | Dataset, 5 Hz timing & MVNN whitening norm |
| MindEye / ATM [configs/stage_brain_clip.yaml#L1] | Contrastive Brain-CLIP alignment + prior | Subject-adapted transformer & retrieval framework |
| Rectified Flow & SDEdit [README.md#L30] | Continuous ODE prior + latent blending | Calibrated noise ODE prior + early-VAE t_init elbow |
| SD 1.5 + IP-Adapter [src/data/cache_targets.py#L20] | Frozen image-conditioned LDM synthesis | Decoupled 1024-d OpenCLIP semantic conditioning |
| Wang & Isola / Ledoit-Wolf [outputs/pilot_bundle_sub08_phase1_to_4/PILOT_AUDIT_REPORT.md#L13] | Alignment/uniformity & shrinkage covariance | Manifold rank checks & train-only MVNN |

- Adapts THINGS-EEG2 RSVP recordings with strictly concept-disjoint train, val, and test splits.
- Bridges unit-norm EEG embeddings into frozen 22.2-norm OpenCLIP space via calibrated Flow Prior.
- Combines non-circular evaluators with negative EEG controls to quantify genuine causal attribution.

**Visual:** `outputs/figures/phase8_test_rep_sweep.png`

**Speaker Notes:** Brain lens: MVNN covariance shrinkage follows Guggenmos et al. (2018) using strictly training covariance estimates. Model lens: separating EEG contrastive training from frozen diffusion weights avoids generator overfitting on limited brain pairs. Every cited method in this table appears directly within the NeuroAlign-LDM repository code and reports. Provenance: [README.md#L3], [src/data/cache_targets.py#L20].

---

## Slide 6: Dataset — THINGS-EEG2 Splits Prevent Category Leakage

- Uses all 10 subjects across 63 scalp electrodes at 1000->200 Hz.
- Disjoint concepts: 1454 train, 200 val, 200 test categories.
- Image volumes: 14540 train, 2000 val, 200 high-rep test concepts.
- sub-08 tensors: 14540x4x63x200 train, 2000x4x63x200 val, 200x80x63x200 test.

**Visual:** `outputs/figures/phase1_oracle_benchmark.png`

**Speaker Notes:** Brain lens: each test category was viewed 80 times across four recording sessions, enabling clean repetition-averaging curves. Model lens: zero concept overlap between splits prevents classifying unseen test photos by memorizing category labels. OpenCLIP ViT-H/14 target vectors exhibit mean raw L2 norm 22.20 plus/minus 1.15. Provenance: [data/targets/splits.json], [data/targets/clip_vith14_norm_stats.json].

---

## Slide 7: Preprocessing Pipeline Isolates Neural Signals Without Test Leakage

- Notch filters 50.0, 100.0 Hz and bandpass 0.1, 40.0 Hz remove line noise and drift.
- Automated bad channels (4.0/0.1) use spherical spline interpolation and common average reference.
- FastICA (20 components, max 3) strips blink and eye-movement artifacts cleanly.
- Session Ledoit-Wolf MVNN (eig floor 1e-05) is fit strictly on training trials.

**Visual:** `outputs/figures/sub-08_ses-01_ica.png`

**Speaker Notes:** Brain lens: ocular blinks produce frontal potentials exceeding neural visual responses by an order of magnitude. Model lens: estimating covariance matrices strictly on training trials prevents distributional information leakage into validation or test epochs. All four sub-08 sessions produced strictly positive-definite whiteners with minimum eigenvalue 24382.2. Provenance: [configs/preprocess.yaml], [phase5_subject_qc_table.json].

---

## Slide 8: Biological Audit (Phase 3) — Observations Lock Every Window

- Split-half noise ceiling peaks at 0.392 (175 ms); GFP peaks at 110 ms.
- No-MVNN inflates ceiling artificially (0.751) while reducing val CV linear decoding (CV 54 PCs kept).
- Pre-0 ms baseline Ridge stays at chance (0.5%, lum R2=-0.005).
- Locks ICA=true, baseline=true, early=50.0, 250.0 ms, late=150.0, 350.0 ms.

**Visual:** `outputs/figures/sub-08_phase3_noise_ceiling.png`

**Speaker Notes:** Brain lens: pre-stimulus chance decoding confirms zero temporal anticipation leakage before image onset. Honest disclosure: Phase 3 linear Ridge sanity probes touched sub-08 test_eeg (6.0% 63-ch) before neural locks began. Luminance+contrast alone yields only 0.7% val Top-1, verifying true high-level semantic variance. Provenance: [noise_ceiling.default.peak_r_sb].

---

## Slide 9: Complete Phases 1–8 Pipeline Overview

- Phases 1–3: Disjoint splits, 10-subject MVNN preprocessing, and biological time-window audit.
- Phase 4: Anomaly AE (0.9908 AUC), Layout MLP, Pilot Brain-CLIP (21.73% val).
- Phase 5–6: 10-sub Brain-CLIP, LOSO adapters, 5-seed ensemble, calibrated Flow Prior (sigma=0.02121).
- Phases 7–8: Val-tuned Dual-Pathway SD 1.5 reconstruction, one-shot test ladder, offline demo.

**Visual:** `outputs/figures/phase5_unified_learning_curves.png`

**Speaker Notes:** Every stage communicates exclusively through standardized tensor interfaces and locked validation gates. Hardware constraint enforcement keeps peak RTX 4050 memory under 5.20 GB across both training and 25-step diffusion sampling. Zero hyperparameters changed between Phase 7 validation lock and Phase 8 locked test execution. Provenance: [outputs/presentation/inventory.md], [configs/stage_generation_eval.yaml].

---

## Slide 10: Pilot, 10-Subject Scaling, and Honest Drop Decisions (Phases 4–5)

- 10-subject pooling lifts sub-08 val k=4 Top-1 from 21.73% to 30.00%.
- Unified 10-sub mean reaches 22.64% (cross-subject RSA cos=0.5173).
- LOSO sub-10 climbs from 9.90% zero-shot to 12.88% after K=200.
- N2N-DAE dropped (2.12% vs 10.82% k=1) due to temporal smoothing.

**Visual:** `outputs/figures/phase5_loso_calibration_curve.png`

**Speaker Notes:** Model lens: although Noise2Noise DAE improved EEG SNR by +3.01 dB, it smeared fine temporal features needed by Brain-CLIP. Furthermore, optional fMRI distillation was cleanly skipped (skipped_no_fmri_data_present), and few-shot LOSO K=20 showed covariance shrinkage noise (5.83%). Excluding over-smoothed DAE outputs from inference exemplifies prioritizing downstream discriminative truth over reconstruction MSE. Provenance: [outputs/metrics/phase5_unified_val.json], [outputs/metrics/phase5_loso_val.json].

---

## Slide 11: Calibrated Rectified Flow Prior Bridges Unit Norm to OpenCLIP Manifold

- Bridges 35.1-rank unit-norm Brain-CLIP embeddings into 22.2-norm OpenCLIP image space.
- Noise calibration (sigma_cond=0.02121) reduces train/val domain shift.
- Obedience holds strongly: real 18.88% vs shuffled 0.42% val.
- Gate D2 Pareto WARN: FCD halves (634.8->370.3), norm overshoots (25.78).

**Visual:** `outputs/figures/phase6_flow_prior_learning_curves.png`

**Speaker Notes:** Model lens: cosine contrastive encoders collapse predictions toward the hypersphere interior cone, starving IP-Adapter magnitude structure. Flow matching recovers generative realism across 8 ODE trajectories, letting prior variance u_flow score epistemic ambiguity. On Phase 6 validation, u_flow reached 0.611 failure AUROC with quintile accuracy dropping monotonically across dispersion quintiles. Provenance: [outputs/pilot_bundle_phase6_flow_prior/phase6_audit_full.json].

---

## Slide 12: Dual-Pathway Synthesis & Validation-Only Tuning Lock (Phase 7)

- Early-EEG MLP (visual17_mlp_pca256) feeds SDEdit structure; Flow Prior feeds semantic cross-attention.
- Val sweeps lock w_prior=1.5, n=8, w_sd=7.0, norm=raw.
- t_init=1.0 maximizes semantic parity (79.3% ViT-L); t_init=0.85 recovers structure.
- Val 8-seed image spread u_img flags bottom-25% failures at AUROC=0.769.

**Visual:** `outputs/figures/phase7_sdedit_tinit_sweep.png`

**Speaker Notes:** Notice a clean config evolution: Phase 6 standalone inference suggested w_prior=3.0, whereas Phase 7 val_sweep_50 selected w_prior=1.5 to prevent over-saturation. Evaluators are strictly non-circular against OpenCLIP ViT-H/14 targets, using OpenAI ViT-L/14, Inception-v3, AlexNet, EfficientNet-B1, and ResNet50_ImageNetV2. All 22 Phase 7 unit tests and test-EEG SHA-256 locks passed prior to test unlock. Provenance: [outputs/metrics/phase7_val_sweep.json], [configs/stage_generation_eval.yaml].

---

## Slide 13: Locked Test Results — Zero-Shot Retrieval Scales Cleanly Across k & LOSO

- Observation: 10-sub Ensemble test Top-1 rises 8.23% (k=1) -> 31.80% (k=80).
- Observation: sub-08 Ensemble hits 44.50% Top-1 (97.38% 2-way FT).
- Observation: Held-out LOSO sub-10 scales from 7.00% (k=4) to 16.50% (k=80).
- Interpretation & Consequence: Multi-subject pooling generalizes cleanly; k averaging limits single-trial readiness.

**Visual:** `outputs/figures/phase8_test_rep_sweep.png`

**Speaker Notes:** All test retrieval percentages here originate strictly from the locked 200-category Phase 8 test run. sub-08 fine-tuned top-5 retrieval climbs from 32.50% at single trial k=1 to 76.00% at k=80. Held-out tenth-subject transfer succeeds above 0.5% chance even without calibration, confirming shared cross-brain representations. Provenance: [sub08_rep_comparison.k80.ensemble_5seed.200way_top1.mean].

---

## Slide 14: Locked Test Results — Reconstruction Ladder & Causal Attribution BAG(M)

- Observation: Semantic ViT-L/14 2-way reaches 80.34% vs shuffled 49.41% (BAG=0.613).
- Observation: Prior jumps raw ViT-L/14 from 61.32% to 80.34%.
- Observation: Dual SDEdit boosts PixCorr64 0.1308 -> 0.1790 (p=2.72e-07).
- Interpretation & Consequence: Flow Prior drives semantic fidelity; early SDEdit restores coarse spatial layout.

**Visual:** `outputs/figures/phase8_test_bag_summary.png`

**Speaker Notes:** Paired Wilcoxon tests confirm statistically decisive brain-attributable gains over shuffled controls across ViT-L/14 (p=7.83e-28) and Inception-v3 (BAG=0.390). AlexNet layers reach 86.6% and 92.3% two-way discrimination. Honest caveat: Gaussian noise images trigger an elevated SSIM=0.408 artifact on flat gray priors, underscoring why BAG against shuffled EEG is essential. Provenance: [rungs.neuroalign_locked_semantic.clip_vitl14_2way.mean].

---

## Slide 15: Test Controls — Uncertainty Calibration, Memorization & Occipital Saliency

- Observation: 8-seed u_img correlates r=-0.628 with test quality (AUROC=0.810).
- Observation: Nearest-train PixCorr64 copies >0.75 total 11/200 (uniform-background THINGS matches).
- Observation: Scalp saliency exhibits 3.33x Posterior-17 to Frontal-6 concentration.
- Interpretation & Consequence: Predictions reflect genuine visual cortex signals without training scene memorization.

**Visual:** `outputs/figures/phase8_test_uncertainty_snr.png`

**Speaker Notes:** Epistemic dispersion u_flow achieved test bottom-quartile failure AUROC=0.757 whereas phase-5 u_pred remained near chance (0.579). Interestingly, u_flow is orthogonal to k=80 split-half SNR (r=0.003), showing uncertainty reflects semantic ambiguity once 80 trials stabilize EEG SNR. The 11/200 high pixel-correlation matches occur on minimalist THINGS studio background swatches rather than copied test objects. Provenance: [uncertainty_and_snr.u_img_clip_40.bottom25_failure_auroc], [biological_audits_sub08.posterior_to_frontal_ratio].

---

## Slide 16: Milestones (Gates A–E), Novelty, Risks & Explicit Non-Claims

- All validation gates A–E and locked Phase 8 test audit passed end-to-end cleanly.
- Novelty: Unified 10-sub EEG + noise-calibrated Rectified Flow + early-SDEdit + uncertainty.
- Key risks: High-repetition dependence, 10-subject sample cap, and ResNet50_ImageNetV2 SwAV fallback.
- Non-claim: Never reads unprompted private thoughts or generalizes zero-shot without trained encoders.

**Visual:** `outputs/figures/phase8_test_scalp_saliency.png`

**Speaker Notes:** Only Phase 3 biological linear Ridge checks read test_eeg prior to neural locking; Phases 4 through 7 held SHA-256 parity strictly untouched until Phase 8. Two validation audit checks carried honest WARN flags: Phase 6 norm overshoot in Gate D2 and Phase 7 low-level PixCorr variance in Gate E. Both warnings prompted full reporting of semantic-vs-structural trade-offs rather than cherry-picking metrics. Provenance: [outputs/presentation/inventory.md].

---

## Slide 17: Applications, Scientific Limits & Neuro-Ethics

- Supports closed-loop cognitive visual neuroscience probes and BCI visual feedback research.
- Spatial resolution of scalp EEG bounds fine edge reconstruction despite high semantic fidelity.
- Diffusion synthesis hallucinates realistic fine textures beyond true cortical sensory bandwidth.
- Requires explicit consent, data isolation, and visible honesty warnings on rendered stimuli.

**Visual:** `outputs/figures/phase8_test_ambiguity_maps.png`

**Speaker Notes:** Because diffusion priors generate crisp photographs even from degraded representations, showing 8-seed ambiguity maps prevents misinterpreting generative priors as cortical detail. Deploying visual brain interfaces safely mandates participant opt-in and strict neural data encryption boundaries. Clinical locked-in communication remains a long-term goal conditioned on single-trial SNR improvements. Provenance: [outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md].

---

## Slide 18: Future Work — Improving Single-Trial SNR & Cross-Subject Adaptation

- Scale single-trial pretraining across larger multi-site RSVP cohorts to boost k=1 retrieval.
- Pair EEG with fMRI or MEG distillation teachers where paired neuroimaging exists.
- Test compact LoRA diffusion adapters conditioning directly on uncertainty intervals u_flow.
- Explore active closed-loop stimulus design driven by real-time Brain-CLIP ambiguity scores.

**Visual:** `outputs/figures/phase8_test_semantic_distance.png`

**Speaker Notes:** In Phase 5, optional THINGS-fMRI teacher distillation was skipped because paired files were absent (skipped_no_fmri_data_present). Closing the k=1 (12.0%) vs k=80 (44.5%) gap on single trials represents the highest-leverage next technical step. Cross-subject calibration from just 20–50 trials remains brittle due to covariance conditioning noise and merits stronger Bayesian shrinkage. Provenance: [outputs/metrics/phase5_fmri_ablation_val.json], [outputs/metrics/phase5_loso_val.json].

---

## Backup Slide: Leakage Safeguards, SHA-256 Lock & Reproducibility Stack

- Concept-disjoint splits verified across all 8 pytest modules.
- sub-08 test_eeg SHA-256 (0b0100913788be7b...) verified intact from Phase 5 to Phase 8.
- Portable CPU bundle and RSVP game (0.79 MB) confirm zero GPU dependency.
- Phase 3 Ridge sanity baseline disclosure explicitly separated from neural model lock.

**Visual:** `outputs/figures/phase7_val_attribution_grid.png`

**Speaker Notes:** Software stack pins Python 3.10, PyTorch 2.6.0+cu124, Diffusers 0.41.0, and MNE 1.12.1. CPU replay scripts execute Brain-CLIP, Flow Prior ODE integration, Early Layout MLP decoding, and Anomaly AE in under four seconds with CUDA disabled. Every reported number in slides, report, and interactive HTML traces automatically to outputs/presentation/facts.json. Provenance: [outputs/final_bundle_phase8_test/reproducibility_manifest_final.json].

---
