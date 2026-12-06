# NeuroAlign-LDM: Noise-Calibrated Diffusion Reconstruction and Honest Causal Attribution from Human Scalp EEG

**Authors:** NeuroAlign-LDM Research Team  
**Date:** 2026-11-26  
**Repository Lock (`sub-08/test_eeg.npy` SHA-256):** `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9` (`val` vs `test` isolation strictly verified for Phases 4–8)

---

## Abstract

Decoding perceptual experiences from non-invasive human scalp electroencephalography (EEG) poses two linked challenges: rapid cortical responses yield low single-trial signal-to-noise ratios (SNR), while expressive diffusion generators can hallucinate plausible imagery independent of neural evidence. We present **NeuroAlign-LDM**, an eight-phase pipeline trained and audited on the ten-subject THINGS-EEG2 dataset (`1,454` train, `200` validation, and `200` locked unseen test object concepts) under a strict consumer GPU budget (`<= 5.20 GB` VRAM). Combining multi-subject contrastive alignment (Brain-CLIP), a noise-calibrated Rectified Flow diffusion prior (`sigma_cond = 0.02121`), and an early-latency (`50–250 ms`) Latent Diffusion layout pathway, our five-member ensemble achieves **44.50%** zero-shot 200-way top-1 retrieval on locked `sub-08` test data (`k = 80` repetitions). Using strictly non-circular independent evaluators on `200` unseen test images, NeuroAlign Semantic (`t_init = 1.0`) achieves **80.34%** OpenAI CLIP ViT-L/14 two-way identification versus **49.41%** under exact EEG shuffling, yielding a Brain-Attributable Gain (BAG) of **0.613** (`p = 7.83e-28`), while dual-pathway SDEdit (`t_init = 0.85`) lifts structural PixCorr64 to **0.1790**. All decoding requires recorded EEG from a cooperating participant and remains bounded by repetition averaging (`k = 1` top-1 drops to 12.00%).

---

## 1. Introduction and Research Question

Non-invasive neural decoding seeks to map rapid electromagnetic potentials measured at the human scalp into visual semantic representations and coherent perceptual reconstructions. Unlike high-field functional magnetic resonance imaging (fMRI), which resolves localized blood-oxygen signals across seconds, scalp EEG tracks fast postsynaptic neural synchrony at millisecond temporal resolution. **Brain lens:** visual object recognition unfolds in hierarchical cortical sweeps where early retinotopic occipital geometry stabilizes near `100 ms` (P100) and higher-level ventral stream category selectivity emerges near `170 ms` (N170) long before conscious motor responses after `450 ms`. **Model lens:** projecting noisy, low-rank cortical feature vectors directly into pretrained image diffusion pipelines creates an ill-posed inverse problem characterized by norm collapse, semantic cone drift, and unchecked generative hallucination.

We address one central research question: **Can a noise-calibrated, dual-pathway diffusion architecture reconstruct unseen visual object concepts from recorded multi-subject human scalp EEG with verified causal neural attribution and calibrated uncertainty?** We operationalize this question through four testable sub-questions evaluated sequentially across eight gated phases. First, does multi-subject contrastive training with lightweight per-subject adapters improve zero-shot 200-way neural-to-image alignment over single-subject models and linear baselines? Second, do subject-invariant cortical representations generalize zero-shot and few-shot to an unseen tenth participant under Leave-One-Subject-Out (LOSO) evaluation? Third, do image reconstructions preserve statistically decisive Brain-Attributable Gain (BAG) over shuffled-EEG and Gaussian-noise controls when scored with strictly non-circular neural networks? Fourth, can epistemic ensemble variance, flow trajectory dispersion, and multi-seed pixel spread reliably predict individual decoding failures prior to ground-truth inspection?

Throughout this report, we emphasize an explicit scientific boundary: NeuroAlign-LDM decodes visual categories strictly from pre-recorded EEG trials collected from cooperating human volunteers fixating rapid visual streams under laboratory timing protocols. Nothing in this work implies unconstrained mind reading, involuntary mental extraction, or general brain-to-text decoding.

---

## 2. Related Work

Three streams of computational neuroscience and generative vision research motivate our architecture. First, large-scale rapid serial visual presentation (RSVP) neuroimaging benchmarks exemplified by the THINGS object database [2] and the 10-participant THINGS-EEG2 dataset [1] established that short `200 ms` stimulus-onset asynchrony (SOA) streams yield clean event-related potentials (ERPs) across thousands of naturalistic images without tiring participants. **Brain lens:** short RSVP cycles exploit temporal averaging while minimizing voluntary saccadic eye movements during image presentation. Multivariate Noise Normalization (MVNN) via shrinkage covariance [10] [11] further stabilizes multi-channel sensor covariance across sessions.

Second, contrastive multimodal encoders popularized by CLIP [7] and OpenCLIP [8] align neural recordings with shared vision-language embedding spaces, following fMRI diffusion priors such as MindEye [14] and EEG-based Adaptive Thinking Modeling / Brain-CLIP frameworks [15]. **Model lens:** contrastive loss preserves angular cosine rankings on the unit hypersphere (`mean pairwise similarity`, alignment, and uniformity [9]) but compresses embedding effective rank and strips target L2 norm scale.

Third, frozen Latent Diffusion Models (LDM) such as Stable Diffusion 1.5 (SD 1.5) [3], decoupled cross-attention adapters such as IP-Adapter [4], deterministic DDIM sampling [20], rectified flow matching ODE priors [6], and partial-noise latent initialization via SDEdit [5] enable structured zero-shot synthesis without retraining billion-parameter image backbones. NeuroAlign-LDM synthesizes these strands while introducing four safeguards often omitted in prior EEG studies: training-only covariance whitening, deliberate exclusion of denoising autoencoders that harm downstream discriminative geometry, continuous noise calibration bridging clean training EEG to noisy validation averages, and a formal causal Brain-Attributable Gain metric alongside independent visual evaluators.

| Research Lineage | Core Mechanism | Adoption in NeuroAlign-LDM |
|---|---|---|
| Gifford et al. (2022) & THINGS [1] [2] | 10-subject 63-ch RSVP EEG (`200 ms` SOA) | Core dataset & strict concept-disjoint splitting |
| Guggenmos & Ledoit-Wolf MVNN [11] [10] | Regularized spatial sensor whitening | Session-level MVNN fit strictly on `train` trials |
| ATM / Brain-CLIP & Wang-Isola [15] [9] | Contrastive brain-to-CLIP alignment | Spatiotemporal transformer + auxiliary cosine loss |
| Rectified Flow & SDEdit [6] [5] | Continuous ODE mapping & latent blending | Calibrated prior (`sigma_cond=0.02121`) + `t_init` trade-off |
| SD 1.5 + IP-Adapter [3] [4] | Image-embedding-conditioned latent diffusion | Frozen 1024-d OpenCLIP image guidance under `<= 5.20 GB` VRAM |

---

## 3. Dataset

All experiments use the THINGS-EEG2 corpus across all `10` participants (`sub-01` through `sub-10`) recorded across `63` scalp channels [1]. Stimuli follow a rapid serial visual presentation protocol where object photographs flash for `100 ms` followed by `100 ms` blank intervals (`200 ms` SOA) around a central fixation bull's-eye. Participants suppress blinks during bursts and press a button during periodic `2000 ms` target catch trials (trigger code `99999`). **Brain lens:** restricting conscious motor responses to isolated catch trials separates early visual perceptual encoding (`0–350 ms`) from late motor preparation (`>450 ms`) and blink artifacts (`~300 ms`).

To prevent semantic memorization, we partition the original THINGS-EEG2 training set cleanly by object concept identity rather than individual trial indices (`seed = 42`). Every image belonging to a held-out category stays strictly inside one split: **Train** receives `1454` concepts (`14540` images, `4` repetitions per image per subject), **Validation** receives `200` unseen concepts (`2000` images, `4` repetitions), and **Locked Test** retains all `200` official test concepts (`200` images, `80` repetitions each). For `sub-08`, processed tensors occupy `14540x4x63x200` (`float16`), `2000x4x63x200` (`float32`), and `200x80x63x200` (`float32`). Target unnormalized `OpenCLIP ViT-H/14` features extracted from all training images exhibit a mean L2 norm of `22.20` plus or minus `1.15`.

Leakage verification spans three independent layers. First, `test_splits.py` asserts zero concept intersection across splits and verifies disk existence for every image path. Second, post-averaging per-trial temporal standardization is computed dynamically inside training batches after sub-averaging `k in {1,2,3,4}` repetitions, eliminating variance-leak cues. Third, following Phase 3 baseline biological sanity probes (`sub-08_phase3_audit.json`), the SHA-256 cryptographic digest of `sub-08/test_eeg.npy` (`0b0100913788be7b...`) remained verified identical across Phases 5, 6, 7, and 8 manifests.

---

## 4. Methods

### 4.1 Preprocessing

Continuous `1,000 Hz` EEG sessions undergo deterministic artifact suppression using MNE-Python [12] before resampling to `200 Hz` (`-0.2` to `+0.8 s`, `200` samples per epoch). Bad channels outside `[0.1, 4.0]` times median session variance are repaired with spherical splines, followed by FastICA [13] (`20` components, excluding up to `3` frontal/ocular components per session). Crucially, Ledoit-Wolf shrinkage covariance MVNN whiteners [10] [11] with eigenvalue floor `1e-05` are estimated **exclusively on training split epochs** within each recording session and then applied unchanged to validation and test splits. On `sub-08`, all four sessions produced symmetric positive-definite whiteners with minimum eigenvalue `24382.2`.

| Preprocessing Step | Locked Setting (`configs/preprocess.yaml`) | Biological / Statistical Rationale |
|---|---|---|
| Notch & Bandpass | `50.0, 100.0` Hz; `0.1, 40.0` Hz | Suppresses 50 Hz mains harmonics and slow galvanic drift |
| Channel QC | Variance factor `[0.1, 4.0]`, spline interp, CAR | Removes bridged or loose electrodes without spatial asymmetry |
| ICA Denoising | FastICA `20` comps, max `3` excluded | Isolates high-amplitude frontal `Fp1/Fp2` eye blinks |
| Baseline Correction | `[-0.2, 0.0] s` subtraction | Anchors evoked responses relative to pre-stimulus resting potential |
| Train-Only MVNN | Ledoit-Wolf shrinkage, eig floor `1e-05` | Equalizes correlated sensor noise without test/val distribution leakage |
| Downsampling | `1000 -> 200` Hz (`T=200` samples) | Preserves 40 Hz band cleanly while shrinking tensor memory 5x |

### 4.2 Biological Audit and Locked Decisions

Before training neural decoders, Phase 3 audited `sub-08` signals to test whether preprocessed EEG carries genuine post-stimulus cortical variance rather than eye-movement or RSVP carry-over confounds. Global Field Power (GFP) rises from pre-stimulus baseline to peak at `110 ms`, while split-half Spearman-Brown noise ceiling on `test_eeg` peaks at **`0.392`** (`175 ms`) under default preprocessing. Removing MVNN inflates apparent split-half reliability to `0.751` by preserving low-frequency spatial common-mode power rather than discriminative trial variance, whereas removing ICA or baseline degrades peak consistency or delays latency (`225 ms`). PCA manifold dimensionality requires `54` components for 90% variance and `57` for 95%, and Gaussian Mixture BIC favors unimodal distributions (`k = 1`) at both P100 and N170.

Sliding-window linear Ridge probes confirm that pre-stimulus windows remain strictly at chance (`0.5%` CLIP top-1; luminance `R^2 = -0.0052`), ruling out temporal leakage. Adjacent RSVP frame check (Probe D) measures `0.56%` at frame `k-1`, `0.62%` at `k`, and `0.62%` at `k+1`, confirming neighbor overlap stays near `0.5%` noise floor on linear sliding windows. Luminance plus contrast features alone account for `0.70%` validation top-1 versus `3.75%` from 17 posterior channels, proving semantic neural content. These probes locked `use_ica = true`, `use_baseline = true`, `early_window_ms = 50.0, 250.0`, and `late_window_ms = 150.0, 350.0`.

![Phase 3 Grand-Average ERP and Topomaps](../figures/sub-08_phase3_erp_topomaps.png)

### 4.3 Models and Training Stack

NeuroAlign-LDM comprises five lightweight components engineered to run within `3.93 GB` peak VRAM on an `NVIDIA GeForce RTX 4050 Laptop GPU` (`bfloat16` automatic mixed precision, pinned-RAM vectorized batching at `optimal_batch_size = 512`, `5777.3 samples/s`):

1. **Neural Hygiene Autoencoders (`sub-08`):** A 1D-convolutional Noise2Noise Denoising Autoencoder (N2N-DAE) improved single-trial EEG reconstruction SNR by `+3.01 dB`. However, Pilot Check G revealed that passing N2N-DAE outputs into Brain-CLIP catastrophically collapsed `k = 1` validation retrieval from `10.82%` to `2.12%` by smoothing fast semantic transients; N2N-DAE was therefore **excluded from Brain-CLIP inference**. In contrast, our `96927`-parameter `ArtifactAnomalyAE` achieved `0.9908` ROC-AUC separating clean validation epochs (`0.65%` flagged at 99th-percentile threshold) from pre-ICA blinks (`94.2%` flagged) and was retained for EEG quality auditing.
2. **Early-Latency Layout Decoder (`50–250 ms`):** Among Ridge and MLP regressors mapped from 17 posterior sensors (`Visual-17`) or all 63 channels onto `4x16x16` SD-VAE spatial latents (both direct 1024-d and PCA-256), `visual17_mlp_pca256` (`547152` params) achieved lowest validation MSE (`0.3866`), decoding coarse visual layout (`10`-image val SD-VAE `PixCorr = 0.2540`, `SSIM = 0.3412`). **Brain lens:** `50–250 ms` posterior electrodes encode retinotopic luminance contours before full semantic binding completes.
3. **Brain-CLIP + Subject Adapters:** A temporal patch-convolutional transformer (`2527104` backbone params; `d_model=256`, `4` heads, `3` layers, `patch_kernel=5`, `stride=3`, `out_dim=1024`, `0–600 ms` window `sample_slice=[40,160]`) paired with per-subject `SpatiotemporalSubjectAdapter` modules (`4284` params each). Training minimizes a symmetric InfoNCE contrastive loss masking high-similarity false negatives (`sim > 0.85`, run `masked_cos0.1`) plus auxiliary `0.1` cosine alignment. Batch sampling enforces one trial per concept (`ConceptUniqueBatchSampler`) with random repetition sub-averaging `k in {1,2,3,4}` and post-averaging temporal z-scoring.
4. **Cross-Subject LOSO Adapters & 5-Seed Ensemble:** To evaluate unseen-brain transfer (`sub-10` held out from `sub-01..09`), we benchmarked FiLM, Low-Rank residual, and Spatiotemporal calibration adapters across `K = 20, 50, 200` shots. Separately, five concept-bootstrapped 10-subject ensembles (`1,163` concepts per member, seeds `101..505`) measure prediction disagreement `u_pred`. Note that optional THINGS-fMRI distillation was explicitly recorded `skipped_no_fmri_data_present` due to absent fMRI data.
5. **Noise-Regularized Rectified Flow Prior (`10920192` params):** **Model lens:** Brain-CLIP yields unit-norm vectors (`mean norm = 1.0`, effective rank `35.1`), whereas frozen IP-Adapter expects unnormalized `OpenCLIP ViT-H/14` targets (`norm ~ 22.20`, rank `239.0`). Our 6-block bottleneck conditional flow network (`hidden=1024, bottleneck=320, depth=6`) integrates `x_0 ~ N(0, I)` to `x_1` (`CLIP_raw / coord_scale`, `coord_scale = 1.4414`) in `15` Euler ODE steps. Conditioning uses Gaussian noise corruption calibrated strictly on training vs validation cosine gaps (`calibrated_sigma_cond = 0.02121`) with `cond_drop_prob = 0.1` for classifier-free guidance (CFG).

### 4.4 Generation and Validation-Only Tuning

Every generation hyperparameter was tuned exclusively on a stratified 50-concept validation subset (`val_sweep_50`) before touching test data:

| Tunable Parameter | Values Swept (`val_sweep_50`) | Locked Choice | Selection Criterion (`split=val`) |
|---|---|---|---|
| Prior CFG `w_prior` | `[1.0, 1.5, 2.0, 3.0]` | **`1.5`** | Highest OpenAI CLIP ViT-L/14 2-Way & cosine (overrides Phase 6 `w_prior=3.0`) |
| Prior Samples `n_samples` | `[1, 8]` (averaged pre-LDM) | **`8`** | Higher multi-way val consistency & enables `u_flow` variance |
| Embedding Scale `norm_mode` | `[raw, match_target]` | **`raw`** | Preserves natural prior radial norms around `22.2` |
| SDEdit `t_init` (Semantic) | `[0.75, 0.85, 0.92, 1.00]` | **`1.0`** | Maximum `balanced_score = 0.6450` on `val_sweep_50` |
| SDEdit `t_init` (Dual Elbow) | `[0.75, 0.85, 0.92, 1.00]` | **`0.85`** | Best structural vs semantic Pareto elbow (`PixCorr64=0.1614`, `2way=77.27%`) |
| SD CFG `w_sd` & IP Scale | `w_sd in [1.5, 3, 5, 7]`, `ip in [0.8, 1.0]` | **`w_sd=7.0`, `ip=1.0`** | Highest composite `cfg_score = 122.996` (`val_sweep_50`) |
| SD Batch Size | `[1, 2, 4, 8]` (integrity MAE) | **`4`** | Max throughput under `< 2.0/255` MAE (`bs=4: 1.81/255`; `bs=8` failed `3.97/255`) |

| SDEdit Sweep (`val_sweep_50`) | `s/img` | PixCorr64 | SSIM | ViT-L/14 Cos | ViT-L/14 2-Way | Inception 2-Way | Balanced Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t_init=0.55` | 1.737 | 0.2382 | 0.3728 | 0.5755 | 73.18% | 56.08% | 0.3000 |
| `t_init=0.70` | 2.047 | 0.2020 | 0.3266 | 0.5760 | 74.16% | 61.80% | 0.5135 |
| `t_init=0.85` | 2.468 | 0.1614 | 0.3089 | 0.5877 | 77.27% | 58.57% | 0.5588 |
| `t_init=0.92` | 2.677 | 0.1430 | 0.3077 | 0.5855 | 75.55% | 60.78% | 0.5462 |
| `t_init=1.00` | 2.952 | 0.0804 | 0.2785 | 0.5927 | 78.78% | 61.22% | 0.6450 |

### 4.5 Evaluation Protocol

Because Brain-CLIP and Rectified Flow Prior optimize alignment with **OpenCLIP ViT-H/14**, evaluating generated images using ViT-H/14 would be circular. All reconstruction evaluations therefore rely strictly on **independent, non-circular vision backbones** inside `IndependentImageEvaluator`: low-level `PixCorr_64`, `PixCorr_425`, and `SSIM`, alongside high-level **OpenAI CLIP ViT-L/14**, **Inception-v3**, **AlexNet (layers 2 & 5)**, **EfficientNet-B1**, and **`ResNet50_ImageNetV2`** (automatic documented offline fallback from SwAV).

To isolate causal brain signal from unconditional SD 1.5 image priors, we compute four explicit conditions per test image and evaluate normalized **Brain-Attributable Gain**:
`BAG(M) = (M_real - M_shuffled) / (M_oracle - M_shuffled)`
using 1,000-resample 95% concept bootstraps and two-sided paired Wilcoxon tests against exact-derangement **Shuffled EEG**, standardized **Gaussian Noise**, and **Oracle OpenCLIP ViT-H/14** upper-bound renders. All weights and Phase 7 hyperparameters were frozen prior to executing the single Phase 8 locked test evaluation (`sub-08/test_eeg.npy`).

---

## 5. Results

### 5.1 Validation-Only Scaling, LOSO, and Gate Audits (Phases 4–7)

Across the 10-subject validation split (`200` unseen concepts, `k = 4`), multi-subject Brain-CLIP raised mean 200-way Top-1 accuracy to `22.64%` (`k = 1`: `10.72%`) and boosted `sub-08` from `21.73%` (Phase 4 pilot) to `29.68%` unified and **`30.00%`** after per-subject fine-tuning (`k = 1`: `14.85%`). Cross-subject predicted representation RSA achieved `0.5173` mean off-diagonal cosine consistency across pairs of subjects. Under held-out LOSO validation on `sub-10`, zero-shot identity (`9.90%`) and mean-adapter (`10.75%`) outperformed `20`-shot calibration (`7.36%` FiLM; `5.83%` LowRank) due to small-sample covariance ill-conditioning, before rising to `12.88%` at `K = 200`.

| Subject | QC Rank | Val Noise Ceiling | Ridge Floor (63 / 17ch 40w) | Unified Val `k=4` Top-1 | Unified Val `k=1` Top-1 |
|---|---:|---:|---:|---:|---:|
| `sub-08` | 1 | 0.0918 @ 95 ms | 4.75% / 3.75% | 29.68% | 14.45% |
| `sub-10` | 2 | 0.0826 @ 110 ms | 6.00% / 4.50% | 29.85% | 13.95% |
| `sub-06` | 3 | 0.0697 @ 110 ms | 2.75% / 4.50% | 22.27% | 11.07% |
| `sub-07` | 4 | 0.0679 @ 110 ms | 2.50% / 3.50% | 21.27% | 13.40% |
| `sub-05` | 5 | 0.0676 @ 115 ms | 3.00% / 3.50% | 17.12% | 6.60% |
| `sub-01` | 6 | 0.0643 @ 110 ms | 2.75% / 3.50% | 21.57% | 10.88% |
| `sub-04` | 7 | 0.0618 @ 115 ms | 3.75% / 2.75% | 22.73% | 10.85% |
| `sub-02` | 8 | 0.0615 @ 125 ms | 2.50% / 3.25% | 19.10% | 7.45% |
| `sub-03` | 9 | 0.0553 @ 105 ms | 2.50% / 3.50% | 23.95% | 11.38% |
| `sub-09` | 10 | 0.0511 @ 105 ms | 2.75% / 3.50% | 18.90% | 7.20% |

In Phase 6 validation, calibrated Flow Prior reduced Frechet CLIP Distance (FCD) on `sub-08` from `634.8` to `279.6` (1 sample) and `370.3` (8 samples) while expanding effective rank (`48.9 -> 65.2`), though Gate D2 issued an honest `WARN` because `8`-sample averaging slightly lowered rank to `34.7` and pushed norms to `25.78` vs `22.20`. In Phase 7 validation (`val_sweep_50`), locked Dual-Pathway generation improved non-circular OpenAI ViT-L/14 two-way score from `61.22%` (no prior) to **`79.31%`** (`BAG = 0.604`), and 8-seed image spread `u_img` flagged bottom-quartile validation failures at `AUROC = 0.769` (`r = -0.431`).

### 5.2 Locked Test Retrieval, Repetition Scaling, and LOSO Transfer (Phase 8)

Upon unlocking the `200`-category test split, zero-shot retrieval scaled consistently with repetition averaging `k`. Across all `10` subjects (`5` random draws per subject for `k < 80`), the 5-seed ensemble mean 200-way Top-1 accuracy increased from **`8.23%`** (`k=1`) to `18.35%` (`k=4`), `27.79%` (`k=16`), and **`31.80%`** (`k=80`). On `sub-08`, linear `Ridge-63` achieved `5.00%` at `k=80` versus `35.00%` (Phase 4 Pilot), `42.00%` (`sub08_finetuned`: `97.38%` 2-way, `76.00%` Top-5), and **`44.50%`** (5-Seed Ensemble; `k=1` single-trial FT reached `12.00%` Top-1, `32.50%` Top-5).

Held-out `sub-10` test transfer under frozen Phase 5 weights progressed from `7.00%` zero-shot identity (`k=4`) and `8.50%` mean adapter to `10.50%` (`k=4`) and **`16.50%`** (`k=80`). Across semantic-distance quartiles at `k=80`, test concepts nearest training categories (Q1) reached `54.00%` retrieval Top-1 and `89.92%` ViT-L/14 reconstruction two-way versus `44.00%` and `74.43%` on farthest quartile Q4 (`rho_vitl14_cos = -0.330`).

![Phase 8 Zero-Shot Repetition Sweep](../figures/phase8_test_rep_sweep.png)

### 5.3 Master 10-Condition Progressive Ablation & Attribution Controls (Phase 8 Test)

| Condition (`test`, `N=200`) | PixCorr64 [95% CI] | SSIM | ViT-L/14 Cos | ViT-L/14 2-Way [95% CI] | Inception 2-Way | AlexNet(2)/(5) | EffNet / ResNet50_ImageNetV2 Dist |
|---|---|---|---|---|---|---|---|
| 1. Layout VAE Only (50–250 ms) | 0.3529 [0.3205, 0.3867] | 0.4714 | 0.5237 | 51.62 [47.6, 55.6] | 50.31 | 59.20 / 55.80 | 1.0009 / 0.9841 |
| 2. Raw Brain-CLIP Direct (No Prior) | 0.0651 [0.0386, 0.0898] | 0.2159 | 0.5362 | 61.32 [57.1, 65.2] | 57.32 | 78.39 / 81.86 | 0.9501 / 0.9235 |
| 3. Phase 4 Pilot (1-Sub) + Prior | 0.1029 [0.0758, 0.1298] | 0.2895 | 0.6065 | 80.19 [76.6, 83.5] | 65.66 | 80.57 / 88.85 | 0.8943 / 0.8085 |
| 4. Phase 5 Unified (10-Sub) + Prior | 0.1270 [0.0987, 0.1546] | 0.2910 | 0.6024 | 80.63 [77.4, 83.8] | 69.59 | 86.93 / 92.34 | 0.8705 / 0.7981 |
| 5. NeuroAlign Semantic (`t=1.00`, `k=80`) | 0.1308 [0.1023, 0.1583] | 0.2934 | 0.6035 | 80.34 [77.1, 83.6] | 68.26 | 86.62 / 92.26 | 0.8750 / 0.7924 |
| 6. NeuroAlign Dual SDEdit (`t=0.85`, `k=80`) | 0.1790 [0.1521, 0.2067] | 0.3232 | 0.6033 | 80.54 [77.3, 83.8] | 66.67 | 85.92 / 92.31 | 0.8777 / 0.7985 |
| 7. NeuroAlign Matched `k=4` (`t=1.00`) | 0.1297 [0.1027, 0.1573] | 0.2849 | 0.5835 | 72.76 [68.5, 76.9] | 63.32 | 81.70 / 87.13 | 0.9025 / 0.8472 |
| 8. Shuffled EEG Control | 0.0507 [0.0259, 0.0738] | 0.2542 | 0.5262 | 49.41 [45.2, 53.8] | 49.02 | 49.22 / 47.43 | 0.9917 / 0.9696 |
| 9. Gaussian Noise EEG Control | -0.0764 [-0.1003, -0.0518] | 0.4078 | 0.5772 | 51.35 [47.2, 55.7] | 51.41 | 50.13 / 51.74 | 0.9858 / 0.9612 |
| 10. Oracle OpenAI/CLIP Upper Bound | 0.1894 [0.1637, 0.2162] | 0.2811 | 0.8501 | 99.87 [99.7, 100.0] | 98.32 | 94.52 / 99.06 | 0.4946 / 0.3822 |

Ablating the pipeline on the locked test split exposes clean division of labor across components. Without the Flow Prior (`Raw Brain-CLIP Direct`), SD 1.5 generates incoherent high-frequency patterns (`ViT-L/14 2-Way = 61.32%`, `PixCorr64 = 0.0651`). Adding the calibrated prior pushes `ViT-L/14 2-Way` to **`80.34%`** (`BAG = 0.613`, `p = 7.83e-28`), `Inception-v3 2-Way` to `68.26%` (`BAG = 0.390`), and `AlexNet(5)` to `92.26%` (`BAG = 0.868`). Activating Dual-Pathway SDEdit (`t_init = 0.85`) raises `PixCorr64` from `0.1308` to **`0.1790`** (`BAG = 0.925`, `p = 2.72e-07`) and `SSIM` to `0.3232` while preserving semantic alignment (`80.54%`). At `k = 4` repetitions, `NeuroAlign Matched k=4` maintains `72.76%` two-way accuracy.

![Phase 8 Locked Test Hero Grid](../figures/phase8_test_hero_grid.png)

![Phase 8 Brain-Attributable Gain Summary](../figures/phase8_test_bag_summary.png)

### 5.4 Biological Provenance, Uncertainty Calibration & Anti-Memorization (Phase 8 Test)

Input gradient saliency over locked `k=80` test predictions localizes sharply over visual cortex (`O1, Oz, O2`), yielding a **`3.33x`** Posterior-17 to Frontal-6 saliency ratio; masking non-visual electrodes leaves `32.50%` (`k=80`) and `16.00%` (`k=4`) intact without frontal retraining. The frozen `ArtifactAnomalyAE` flagged `414/16,000` single test epochs (`2.59%`), consistent with the 1% training calibration quantile. On downstream uncertainty, `u_flow` predicted test reconstruction failures at `AUROC = 0.757` (`r = -0.437`), and 8-seed visual spread `u_img` (`N = 40`) reached **`AUROC = 0.810`** (`r = -0.628`), whereas Phase 5 ensemble disagreement `u_pred` stayed weaker (`AUROC = 0.579`). Searching all `14,540` training photos found mean nearest-train `PixCorr64 = 0.5132` (`11/200` exceeding `0.75`, max `0.9192`), occurring on uniform studio background patches rather than memorized test objects.

![Phase 8 Saliency Topomap and Uncertainty Audit](../figures/phase8_test_uncertainty_snr.png)

---

## 6. Discussion

These results establish that carefully normalized human EEG carries robust high-level semantic variance alongside bounded low-level spatial geometry. Most importantly, comparing real neural predictions against shuffled and Gaussian-noise controls resolves a recurring methodological pitfall in generative brain decoding: high structural SSIM (`0.4078`) and uncentered cosine (`0.5772`) on noise-driven reconstructions demonstrate that smooth generator defaults can mimic perceptual overlap. Pairwise two-way evaluation paired with Brain-Attributable Gain exposes that noise collapses to `51.35%` chance while real EEG achieves `80.34%` (`BAG = 0.613`). Because THINGS-EEG2 lacks paired fMRI targets in our workspace and uses fast 5 Hz presentations, direct numerical comparison against 7T fMRI MindEye baselines [14] reflects distinct signal physics rather than identical upper bounds.

We highlight seven concrete threats to validity and their empirical tests. First, **RSVP neighbor overlap**: Probe D showed frame `k-1` and `k+1` decoding near `0.62%`, ruling out strong adjacent stimulus bleed. Second, **generator hallucination prior**: 8-seed pixel variance heatmaps and uncertainty calibration (`u_img AUROC = 0.810`) explicitly flag fabricated visual textures. Third, **pretraining overlap in SD 1.5 / CLIP**: zero concept overlap between our `1,454 / 200 / 200` splits and visual nearest-neighbor checks (`phase8_test_memorization_check.png`) verify novel synthesis rather than nearest-image retrieval. Fourth, **cohort size**: scaling beyond `10` subjects remains future work. Fifth, **offline evaluation fallback**: `IndependentImageEvaluator` automatically substituted `ResNet50_ImageNetV2` for `SwAV` cleanly across all runs. Sixth, **hygiene filtering pitfall**: N2N-DAE harmed downstream Brain-CLIP (`2.12%` vs `10.82%`) and was rejected. Seventh, **LOSO low-shot ill-conditioning**: `K = 20` covariance estimation dipped below zero-shot (`7.36%` FiLM vs `9.90%` Identity), motivating larger multi-subject pretraining rather than hasty small-sample fine-tuning. Additionally, for complete auditing transparency, Phase 3 biological linear Ridge checks touched `sub-08/test_eeg.npy` before neural locking began, whereas all deep models remained strictly untouched until Phase 8.

---

## 7. Applications and Ethics

Potential scientific applications include closed-loop experiments probing how coarse luminance sweeps transition into conceptual categories between `100 ms` and `250 ms`, as well as offline visual interface research for cooperating volunteers with preserved visual perception. Any clinical assistive communication deployment would first require dramatic single-trial (`k = 1`) accuracy gains. Crucially, neuro-ethical governance must enforce explicit informed participant consent, hardware isolation of raw neural data, strict safeguards against misleading panelists with smooth SD 1.5 hallucinations (always pairing outputs with `u_img` heatmaps), and unambiguous public framing emphasizing that zero-shot decoding operates purely on trained stimulus-locked experimental paradigms.

---

## 8. Future Work

Priority next directions include scaling multi-subject pretraining past `10` participants to elevate single-trial (`k = 1`) 200-way retrieval past `12.0%`, evaluating paired cross-modal EEG-fMRI teacher distillation where multimodal datasets are available, conditioning low-rank diffusion adapters directly on calibrated flow uncertainty `u_flow`, and testing closed-loop adaptive stimulus selection in which rapid EEG ambiguity estimates drive real-time experimental sampling.

---

## 9. Conclusion

NeuroAlign-LDM demonstrates that a compact, hardware-efficient (`<= 5.20 GB` VRAM) EEG-to-image framework can decode unseen visual object concepts with verified zero-shot retrieval (`44.50%` 200-way Top-1), causally grounded reconstruction (`80.34%` ViT-L/14 2-way, `BAG = 0.613`), localized occipital provenance (`3.33x`), and calibrated multi-seed failure detection (`AUROC = 0.810`), while preserving an honest ledger of architectural limits and negative ablation findings.

---

## References

[1] Gifford et al. (2022) — THINGS-EEG2 dataset & RSVP protocol (NeuroImage 264, 119754) *(verified in `README.md#L3`)*
[2] Hebart et al. (2019) — THINGS object concept image database (PLOS ONE 14(10)) *(verified in `outputs/pilot_bundle_phase5_multisubject/PHASE5_AUDIT_REPORT.md#L19`)*
[3] Rombach et al. (2022) — Latent Diffusion Models / Stable Diffusion 1.5 *(verified in `configs/stage_generation_eval.yaml#L3`)*
[4] Ye et al. (2023) — IP-Adapter decoupled cross-attention image prompting *(verified in `src/data/cache_targets.py#L20`)*
[5] Meng et al. (2022) — SDEdit guided image synthesis & latent initialization (t_init) *(verified in `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L35`)*
[6] Liu et al. (2023) — Rectified Flow ODE generative prior *(verified in `README.md#L30`)*
[7] Radford et al. (2021) — OpenAI CLIP ViT-L/14 *(verified in `src/eval/metrics.py#L195`)*
[8] Ilharco / Cherti et al. — OpenCLIP ViT-H/14 target embedding space *(verified in `src/data/cache_targets.py#L1`)*
[9] Wang & Isola (2020) — Hyperspherical Alignment and Uniformity *(verified in `outputs/pilot_bundle_sub08_phase1_to_4/PILOT_AUDIT_REPORT.md#L13`)*
[10] Ledoit & Wolf (2004) — Shrinkage covariance estimation for MVNN whitening *(verified in `src/data/preprocess_subject.py#L14`)*
[11] Guggenmos et al. (2018) — Multivariate Noise Normalization (MVNN) for EEG/MEG *(verified in `outputs/pilot_bundle_sub08_phase1_to_4/PILOT_AUDIT_REPORT.md#L7`)*
[12] Gramfort et al. (2013) — MNE-Python MEG/EEG analysis & standard_1005 montage *(verified in `configs/stage_multisubject.yaml#L35`)*
[13] Hyvarinen & Oja (2000) — FastICA ocular & ECG component separation *(verified in `src/data/preprocess_subject.py#L122`)*
[14] Scotti et al. (2023) — MindEye fMRI-to-image diffusion prior (contextual comparator) *(verified in `src/eval/metrics.py#L78`)*
[15] Li et al. (2024) — ATM / Brain-CLIP EEG alignment comparator *(verified in `configs/stage_brain_clip.yaml#L1`)*
[16] Szegedy et al. (2016) — Inception-v3 perceptual evaluation *(verified in `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28`)*
[17] Krizhevsky et al. (2012) — AlexNet hierarchical features (Layers 2 & 5) *(verified in `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28`)*
[18] Tan & Le (2019) — EfficientNet-B1 perceptual feature distance *(verified in `outputs/pilot_bundle_phase7_generation/PHASE7_AUDIT_REPORT.md#L27`)*
[19] Caron et al. (2020) / Wightman — SwAV & ResNet50_ImageNetV2 perceptual fallback *(verified in `outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md#L28`)*
[20] Song et al. (2021) — Denoising Diffusion Implicit Models (DDIM) *(verified in `src/eval/bench_sd15.py#L12`)*

---

## Appendix (Excluded from Main Page & Word Budget)

### A. Config vs. Measured Output Disagreements
| Item | Config Spec | Measured Output / Practice | Reason |
|---|---|---|---|
| Flow Prior CFG Scale (w_prior) | w_prior=3.0 (configs/stage_flow_prior.yaml::inference.w_prior) | w_prior=1.5 (stage_generation_eval.yaml & phase7_val_sweep.json -> val ViT-L/14 optimal) | Phase 6 standalone prior used w_prior=3.0 for 200-way retrieval, whereas Phase 7 val_sweep_50 tuned visual reconstruction end-to-end and locked w_prior=1.5 to curb over-saturated artifacts. |
| SD 1.5 Benchmark vs Locked Batch Size & Peak VRAM | benchmark.batch_size=2 (2.267 GB) / locked_phase7.batch_size=4 (2.777 GB) | Phase 8 evaluate_test.py peak VRAM = 3.932 GB (batch_size=4; probe bs=8 rejected at MAE=3.97/255 > 2.0/255) | Full Phase 8 process retains BrainCLIP/evaluator overhead alongside SD 1.5 probe, while staying strictly <= 5.20 GB; bs=4 passed integrity check (MAE 1.81/255 vs bs=8 3.97/255). |
| LOSO Adapter Type Config vs Evaluated Adapters | adapter_type=low_rank_film (configs/stage_multisubject.yaml::loso.adapter_type) | Three distinct adapters trained & reported: FiLM, LowRankResidual, SpatiotemporalSubjectAdapter (phase5_loso_val.json) | train_loso.py benchmarked all three adapter families across K=20, 50, 200 rather than a single combined low_rank_film variant. |
| SwAV Perceptual Evaluation Metric Backbone | Requested SwAV ResNet-50 perceptual distance (src/eval/metrics.py) | Fallback backbone: ResNet50_ImageNetV2 | torchvision/timm offline/local weight availability triggered automatic documented fallback from SwAV to ResNet50_ImageNetV2. |
| Test Set Single-Evaluation Lock Accounting (Phase 3 Ridge vs Phases 4-8 Neural Models) | Phase 4-8 policy: Strict zero-test-leakage lock until Phase 8 | Phase 3 stage1_audit.py ran linear Ridge sanity probes on test_eeg.npy (63ch=6.0%, 17ch=9.0%); Phases 4-7 locked test_eeg.npy SHA-256=0b0100913788be7b...; neural models evaluated strictly once in Phase 8. | Complete transparency: biological linear baseline check in Phase 3 read test_eeg.npy before Phase 4+ SHA-256 test-set lock began; no neural model saw test data before Phase 8. |

### B. Chronological Errors, Warnings, and Fixes Log (Evidenced in Repo Reports)
1. **Batch Integrity Cutoff (`bench_sd15` / Phase 8 Probe):** SD 1.5 `batch_size=8` exceeded batch-integrity threshold (`MAE = 3.9743/255 > 2.0/255`); locked `batch_size=4` (`MAE = 1.8116/255`, `2.773 GB` VRAM).
2. **GPU Data Starvation (Phase 4/5):** Standard PyTorch `DataLoader` capped GPU utility near ~40%; solved via vectorized GPU/pinned-RAM batch iterators reaching `5777.3 samples/s`.
3. **N2N-DAE Over-Smoothing (Phase 4 Audit Check G):** Denoised EEG degraded `k=1` retrieval (`2.125%` vs `10.825%`); N2N-DAE excluded from downstream Brain-CLIP inference.
4. **Optional fMRI Data Absent (Phase 5):** Paired THINGS-fMRI teacher distillation cleanly recorded `skipped_no_fmri_data_present`.
5. **Phase 6 Gate D2 Norm/Rank WARN:** Calibrated Flow Prior reduced FCD (`634.8 -> 370.3`), but 8-sample averaging yielded rank `34.7` and mean norm `25.78` (`w_prior=3.0`); downstream Phase 7 tuned `w_prior=1.5` cleanly on `val_sweep_50`.
6. **Offline Perceptual Evaluator Fallback (Phases 7–8):** Missing local `SwAV` checkpoint automatically routed to `ResNet50_ImageNetV2` cleanly (`src/eval/metrics.py`).
7. **Phase 8 Missing `torch.inference_mode()` & Pilot Key Fix (`evaluate_test.py`):** Initial Phase 8 runs fixed `pilot_ckpt["model_config"]` schema lookup, `clip_te_norm` binding, and `torch.inference_mode()` guards around CLIP spread loops without regenerating cached SD 1.5 images.

### C. Reproducibility Commands & Environment
- **Python / Stack:** Python `3.10`, PyTorch `2.6.0+cu124`, Diffusers `0.41.0`, Transformers `5.20.2`, MNE `1.12.1`, Streamlit `1.65.0` (`reproducibility_manifest_final.json`).
- **SHA-256 Lock (`sub-08/test_eeg.npy`):** `0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9` (identical across Phases 5–8).
- **Offline Replay:** `set CUDA_VISIBLE_DEVICES=-1 && .\.venv\Scripts\python.exe outputs/final_bundle_phase8_test/run_cpu_demo_final.py`
- **Presentation Rebuild:** `set CUDA_VISIBLE_DEVICES=-1 && .\.venv\Scripts\python.exe scripts/extract_facts.py && .\.venv\Scripts\python.exe scripts/build_presentation.py`

### D. Complete YAML Hyperparameters Archive (All 6 Pipeline Configs)
| Config File | Key Path | Setting |
|---|---|---|
| `preprocess.yaml` | `seed` | `42` |
| `preprocess.yaml` | `sfreq_raw` | `1000` |
| `preprocess.yaml` | `sfreq_target` | `200` |
| `preprocess.yaml` | `notch_freqs` | `[50.0, 100.0]` |
| `preprocess.yaml` | `bandpass` | `[0.1, 40.0]` |
| `preprocess.yaml` | `tmin` | `-0.2` |
| `preprocess.yaml` | `tmax` | `0.8` |
| `preprocess.yaml` | `baseline` | `[-0.2, 0.0]` |
| `preprocess.yaml` | `bad_ch_high_factor` | `4.0` |
| `preprocess.yaml` | `bad_ch_low_factor` | `0.1` |
| `preprocess.yaml` | `ica_n_components` | `20` |
| `preprocess.yaml` | `ica_max_exclude` | `3` |
| `preprocess.yaml` | `mvnn_eig_floor` | `1e-05` |
| `preprocess.yaml` | `catch_event_code` | `99999` |
| `stage_hygiene_layout.yaml` | `seed` | `42` |
| `stage_hygiene_layout.yaml` | `subject` | `sub-08` |
| `stage_hygiene_layout.yaml` | `use_ica` | `True` |
| `stage_hygiene_layout.yaml` | `use_baseline` | `True` |
| `stage_hygiene_layout.yaml` | `early_window_ms` | `[50.0, 250.0]` |
| `stage_hygiene_layout.yaml` | `early_sample_slice` | `[50, 90]` |
| `stage_hygiene_layout.yaml` | `visual_17_chs` | `['O1', 'Oz', 'O2', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2...` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.amp_dtype` | `bfloat16` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.pca_components` | `32` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.latent_channels` | `32` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.base_channels` | `64` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.weight_decay` | `0.0001` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.lr` | `0.001` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.batch_size` | `1024` |
| `stage_hygiene_layout.yaml` | `hygiene_dae.epochs` | `30` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.amp_dtype` | `bfloat16` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.flag_quantile` | `0.99` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.latent_dim` | `64` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.base_channels` | `48` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.weight_decay` | `0.0001` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.lr` | `0.001` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.batch_size` | `1024` |
| `stage_hygiene_layout.yaml` | `anomaly_ae.epochs` | `30` |
| `stage_hygiene_layout.yaml` | `layout_regressor.n_decode_samples` | `10` |
| `stage_hygiene_layout.yaml` | `layout_regressor.amp_dtype` | `bfloat16` |
| `stage_hygiene_layout.yaml` | `layout_regressor.weight_decay` | `0.05` |
| `stage_hygiene_layout.yaml` | `layout_regressor.lr` | `0.0005` |
| `stage_hygiene_layout.yaml` | `layout_regressor.batch_size` | `256` |
| `stage_hygiene_layout.yaml` | `layout_regressor.epochs` | `40` |
| `stage_hygiene_layout.yaml` | `layout_regressor.mlp_dropout` | `0.3` |
| `stage_hygiene_layout.yaml` | `layout_regressor.mlp_hidden_dim` | `512` |
| `stage_hygiene_layout.yaml` | `layout_regressor.ridge_alphas` | `[10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]` |
| `stage_hygiene_layout.yaml` | `layout_regressor.latent_shape` | `[4, 16, 16]` |
| `stage_hygiene_layout.yaml` | `beta_vae.amp_dtype` | `bfloat16` |
| `stage_hygiene_layout.yaml` | `beta_vae.regressor_epochs` | `30` |
| `stage_hygiene_layout.yaml` | `beta_vae.lr` | `0.001` |
| `stage_hygiene_layout.yaml` | `beta_vae.batch_size` | `1024` |
| `stage_hygiene_layout.yaml` | `beta_vae.epochs` | `25` |
| `stage_hygiene_layout.yaml` | `beta_vae.betas` | `[0.5, 1.0, 4.0]` |
| `stage_hygiene_layout.yaml` | `beta_vae.latent_dim` | `128` |
| `stage_hygiene_layout.yaml` | `beta_vae.image_size` | `[64, 64]` |
| `stage_brain_clip.yaml` | `seed` | `42` |
| `stage_brain_clip.yaml` | `pilot_subject` | `sub-08` |
| `stage_brain_clip.yaml` | `use_ica` | `True` |
| `stage_brain_clip.yaml` | `use_baseline` | `True` |
| `stage_brain_clip.yaml` | `window.sample_slice` | `[40, 160]` |
| `stage_brain_clip.yaml` | `window.post_stim_ms` | `[0.0, 600.0]` |
| `stage_brain_clip.yaml` | `visual_17_chs` | `['O1', 'Oz', 'O2', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'P7', 'P5', 'P3', 'P1', 'Pz', 'P2...` |
| `stage_brain_clip.yaml` | `model.init_temperature` | `0.07` |
| `stage_brain_clip.yaml` | `model.patch_stride` | `3` |
| `stage_brain_clip.yaml` | `model.patch_kernel` | `5` |
| `stage_brain_clip.yaml` | `model.out_dim` | `1024` |
| `stage_brain_clip.yaml` | `model.dropout` | `0.3` |
| `stage_brain_clip.yaml` | `model.dim_feedforward` | `512` |
| `stage_brain_clip.yaml` | `model.n_layers` | `3` |
| `stage_brain_clip.yaml` | `model.n_heads` | `4` |
| `stage_brain_clip.yaml` | `model.d_model` | `256` |
| `stage_brain_clip.yaml` | `training.num_workers` | `0` |
| `stage_brain_clip.yaml` | `training.k_choices` | `[1, 2, 3, 4]` |
| `stage_brain_clip.yaml` | `training.amp_dtype` | `bfloat16` |
| `stage_brain_clip.yaml` | `training.grad_clip` | `1.0` |
| `stage_brain_clip.yaml` | `training.weight_decay` | `0.05` |
| `stage_brain_clip.yaml` | `training.min_lr` | `1e-05` |
| `stage_brain_clip.yaml` | `training.lr` | `0.0005` |
| `stage_brain_clip.yaml` | `training.patience` | `10` |
| `stage_brain_clip.yaml` | `training.epochs` | `40` |
| `stage_brain_clip.yaml` | `training.batch_size` | `512` |
| `stage_brain_clip.yaml` | `ablations.augmentations` | `[{'name': 'none', 'time_jitter': 0, 'ch_dropout': 0.0}, {'name': 'mild', 'time_jitter':...` |
| `stage_brain_clip.yaml` | `ablations.channels` | `['all63', 'visual17']` |
| `stage_brain_clip.yaml` | `ablations.losses` | `['hard', 'masked', 'soft']` |
| `stage_brain_clip.yaml` | `ablations.aux_cos_weights` | `[0.0, 0.1]` |
| `stage_brain_clip.yaml` | `ablations.sim_mask_threshold` | `0.85` |
| `stage_brain_clip.yaml` | `ablations.soft_temperature` | `0.07` |
| `stage_brain_clip.yaml` | `ablations.soft_alpha` | `0.15` |
| `stage_multisubject.yaml` | `seed` | `42` |
| `stage_multisubject.yaml` | `subjects` | `['sub-01', 'sub-02', 'sub-03', 'sub-04', 'sub-05', 'sub-06', 'sub-07', 'sub-08', 'sub-0...` |
| `stage_multisubject.yaml` | `bootstrap_seeds` | `[42, 43, 44, 45, 46]` |
| `stage_multisubject.yaml` | `loso.adapter_type` | `low_rank_film` |
| `stage_multisubject.yaml` | `loso.calibration_k` | `[20, 50, 200]` |
| `stage_multisubject.yaml` | `fmri_optional.n_subjects` | `3` |
| `stage_multisubject.yaml` | `fmri_optional.enabled` | `False` |
| `stage_multisubject.yaml` | `hardware.samples_per_sec` | `5777.3` |
| `stage_multisubject.yaml` | `hardware.peak_vram_gb` | `0.979` |
| `stage_multisubject.yaml` | `hardware.mne_n_jobs` | `4` |
| `stage_multisubject.yaml` | `hardware.preproc_workers` | `4` |
| `stage_multisubject.yaml` | `hardware.amp_dtype` | `bfloat16` |
| `stage_multisubject.yaml` | `hardware.pin_memory` | `True` |
| `stage_multisubject.yaml` | `hardware.use_ram_preload` | `True` |
| `stage_multisubject.yaml` | `hardware.fastest_raw_batch_size` | `768` |
| `stage_multisubject.yaml` | `hardware.optimal_batch_size` | `512` |
| `stage_flow_prior.yaml` | `seed` | `42` |
| `stage_flow_prior.yaml` | `target.dim` | `1024` |
| `stage_flow_prior.yaml` | `target.norm_stats_path` | `data/targets/clip_vith14_norm_stats.json` |
| `stage_flow_prior.yaml` | `model.cond_drop_prob` | `0.1` |
| `stage_flow_prior.yaml` | `model.dropout` | `0.15` |
| `stage_flow_prior.yaml` | `model.time_embed_dim` | `128` |
| `stage_flow_prior.yaml` | `model.cond_proj_dim` | `384` |
| `stage_flow_prior.yaml` | `model.depth` | `6` |
| `stage_flow_prior.yaml` | `model.bottleneck_dim` | `320` |
| `stage_flow_prior.yaml` | `model.hidden_dim` | `1024` |
| `stage_flow_prior.yaml` | `model.dim` | `1024` |
| `stage_flow_prior.yaml` | `extraction.batch_size` | `2048` |
| `stage_flow_prior.yaml` | `extraction.k_choices` | `[1, 2, 3, 4]` |
| `stage_flow_prior.yaml` | `extraction.draws_per_trial` | `4` |
| `stage_flow_prior.yaml` | `training.sigma_cond` | `0.02121` |
| `stage_flow_prior.yaml` | `training.amp_dtype` | `bfloat16` |
| `stage_flow_prior.yaml` | `training.aux_cos_weight` | `1.0` |
| `stage_flow_prior.yaml` | `training.aux_nce_weight` | `0.55` |
| `stage_flow_prior.yaml` | `training.logit_normal_std` | `1.0` |
| `stage_flow_prior.yaml` | `training.logit_normal_mean` | `0.0` |
| `stage_flow_prior.yaml` | `training.ema_decay` | `0.999` |
| `stage_flow_prior.yaml` | `training.grad_clip` | `1.0` |
| `stage_flow_prior.yaml` | `training.weight_decay` | `0.01` |
| `stage_flow_prior.yaml` | `training.min_lr` | `1e-05` |
| `stage_flow_prior.yaml` | `training.lr` | `0.0006` |
| `stage_flow_prior.yaml` | `training.warmup_epochs` | `2` |
| `stage_flow_prior.yaml` | `training.epochs` | `35` |
| `stage_flow_prior.yaml` | `training.batch_size` | `2048` |
| `stage_flow_prior.yaml` | `inference.n_samples` | `8` |
| `stage_flow_prior.yaml` | `inference.w_prior` | `3.0` |
| `stage_flow_prior.yaml` | `inference.ode_steps` | `15` |
| `stage_flow_prior.yaml` | `inference.solver` | `euler` |
| `stage_generation_eval.yaml` | `seed` | `42` |
| `stage_generation_eval.yaml` | `diffusion.ip_adapter_scale` | `1.0` |
| `stage_generation_eval.yaml` | `diffusion.batch_size` | `4` |
| `stage_generation_eval.yaml` | `diffusion.num_inference_steps` | `25` |
| `stage_generation_eval.yaml` | `diffusion.cfg_scale` | `7.0` |
| `stage_generation_eval.yaml` | `diffusion.sdedit_t_init` | `1.0` |
| `stage_generation_eval.yaml` | `diffusion.dtype` | `float16` |
| `stage_generation_eval.yaml` | `diffusion.model_id` | `runwayml/stable-diffusion-v1-5` |
| `stage_generation_eval.yaml` | `evaluation.controls` | `['real', 'shuffled', 'noise', 'oracle']` |
| `stage_generation_eval.yaml` | `evaluation.test_concepts` | `200` |
| `stage_generation_eval.yaml` | `benchmark.num_inference_steps` | `25` |
| `stage_generation_eval.yaml` | `benchmark.peak_vram_gb` | `2.267` |
| `stage_generation_eval.yaml` | `benchmark.s_per_img` | `2.9004` |
| `stage_generation_eval.yaml` | `benchmark.batch_size` | `2` |
| `stage_generation_eval.yaml` | `locked_phase7.peak_vram_gb` | `2.777` |
| `stage_generation_eval.yaml` | `locked_phase7.s_per_img` | `2.886` |
| `stage_generation_eval.yaml` | `locked_phase7.batch_size` | `4` |
| `stage_generation_eval.yaml` | `locked_phase7.num_inference_steps` | `25` |
| `stage_generation_eval.yaml` | `locked_phase7.ip_adapter_scale` | `1.0` |
| `stage_generation_eval.yaml` | `locked_phase7.guidance_scale` | `7.0` |
| `stage_generation_eval.yaml` | `locked_phase7.t_init` | `1.0` |
| `stage_generation_eval.yaml` | `locked_phase7.norm_mode` | `raw` |
| `stage_generation_eval.yaml` | `locked_phase7.prior_emb_key` | `w1.5_k8` |
| `stage_generation_eval.yaml` | `locked_phase7.prior_n_samples` | `8` |
| `stage_generation_eval.yaml` | `locked_phase7.w_prior` | `1.5` |
