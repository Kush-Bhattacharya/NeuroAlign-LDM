# NeuroAlign-LDM: Decoding Unseen Visual Concepts from 63-Channel Scalp EEG with Causal Controls and Calibrated Uncertainty

*Working Paper · Preprint (November 2026)*

**Authors:** Kush Bhattacharya¹⁺*  ·  Srivalli Peripyde¹
*¹ Independent Neural Engineering & Machine Learning Research Group [Editable Institutional Affiliation]. *Corresponding Author: kush.bhattacharya@example.edu (Editable Email Placeholder).*

## Abstract

**Problem.** Reconstructing seen natural images from non-invasive scalp electroencephalography (EEG) requires resolving microvolt evoked responses buried beneath spontaneous brain oscillations (Luck, 2014), spatial smearing across the skull (volume conduction), ocular blink artifacts, and widespread evaluation circularity where diffusion priors mask weak neural causality (Gifford et al., 2022; Song et al., 2024; Li et al., 2024).

**Dual-Pathway Method.** We introduce NeuroAlign-LDM, an artifact-audited, multi-subject, zero-shot EEG-to-image decoding framework spanning all 10 participants in THINGS-EEG2 (82,160 trials/subject; strictly concept-disjoint 1,454 train / 200 validation / 200 SHA-256-locked test categories) (Gifford et al., 2022; Hebart et al., 2019). Following session-wise training-only Ledoit-Wolf Multivariate Noise Normalization (MVNN) (Guggenmos et al., 2018; Ledoit & Wolf, 2004), our pipeline separates cortical visual processing chronologically: (1) an Early Structural Layout pathway (50–250 ms across 17 posterior channels) predicting PCA-256 Stable Diffusion 1.5 (SD 1.5) VAE latents (92.62% variance retained) to anchor SDEdit sampling (Kingma & Welling, 2014; Meng et al., 2022; Rombach et al., 2022); and (2) a Late Semantic pathway (0–600 ms across all 63 channels) coupling a compact 2.53M-parameter spatiotemporal Conv-Transformer (Brain-CLIP) with a 10.92M-parameter noise-regularized Rectified Flow Prior (Radford et al., 2021; Cherti et al., 2023; Liu et al., 2023; Lipman et al., 2023) that restores target cone geometry (norm 22.20 ± 1.15; rank 35.1 → 65.2) prior to frozen SD 1.5 + IP-Adapter generation (Ye et al., 2023; Ho & Salimans, 2022).

**Locked Test Results.** Evaluated strictly once on the locked N = 200 unseen test concepts (Efron & Tibshirani, 1993; Wilcoxon, 1945), NeuroAlign-LDM achieves 44.50% 200-way Top-1 zero-shot retrieval via a 5-seed ensemble (89.0× chance = 0.50%; >3× the 13.80% NICE baseline (Song et al., 2024)) and 80.54% two-way identification on withheld OpenAI CLIP ViT-L/14 (Shuffled EEG control 49.41%, Brain-Attributable Gain BAG = 0.613, Wilcoxon p = 7.83×10^-28). Dual-pathway SDEdit initialization (t_init = 0.85) increases spatial PixCorr_64 by +37% from 0.1308 to 0.1790 (BAG = 0.925, p = 2.72×10^-7). Eight-seed image dispersion u_img flags bottom-quartile failures at AUROC = 0.810, while test gradient saliency confirms 3.33× occipito-parietal specificity.

**Rigor & Negative Findings.** We codify four empirical design laws from systematic failure analyses: unwhitened EEG inflates split-half reliability while halving linear semantic rank; learned Noise2Noise waveform denoising (+3.01 dB SNR (Lehtinen et al., 2018)) crashes k=1 retrieval from 10.83% to 2.13% (-8.70 pp); few-shot MVNN overfits below K = 50 trials; and generative flow/image spread decouples from raw sensor SNR (r = 0.003, p = 0.971). The complete end-to-end training and evaluation suite operates reproducibly within a 3.93 GB peak GPU envelope.

## 1. Introduction and Scientific Motivation

### 1.1 Core Scientific Question and Three Interlocking Objectives

The central question driving this investigation is straightforward yet methodologically unforgiving: can non-invasive 63-channel scalp EEG recorded while human observers view rapid natural photographs be mapped reliably into the semantic and spatial conditioning spaces of a frozen latent diffusion model to reconstruct what was seen, and how much of each generated image actually originates from the brain rather than the generative prior itself (Rombach et al., 2022; Takagi & Nishimoto, 2023)? Answering this question requires separating true cortical information from high-realism hallucinations painted by modern diffusion backbones.

To resolve that ambiguity, NeuroAlign-LDM pursues three interlocking objectives: (1) Zero-Shot Neural Concept Decoding — identifying unseen object categories (200-way chance = 0.50%, 50-way chance = 2.00%, 2-way chance = 50.00%) strictly from EEG trials without retraining on test concepts; (2) Coarse-to-Fine Dual-Pathway Image Reconstruction — routing early posterior layout signals and late semantic representations into frozen Stable Diffusion 1.5 (SD 1.5) + IP-Adapter (Ye et al., 2023) under an empty text prompt; and (3) Non-Circular Causal Auditing and Uncertainty Calibration — scoring outputs solely with vision backbones withheld from training targets, quantifying causal attribution via Brain-Attributable Gain (BAG) against deranged-label shuffled and variance-matched Gaussian noise EEG controls, and separating epistemic model disagreement from diffusion stochasticity.

### 1.2 Scientific Impact and Chronological Design Evolution

While ultra-high-field 7-Tesla functional magnetic resonance imaging (fMRI) achieves millimeter spatial localization (Scotti et al., 2023; Ozcelik & VanRullen, 2023), slow blood-oxygen-level-dependent (BOLD) responses blur neural events over 1–2 seconds and confine experiments to multimillion-dollar hospital scanners. Scalp EEG captures cortical post-synaptic dynamics at 1 ms temporal resolution (downsampled to 200 Hz) using portable caps (Gifford et al., 2022). Rather than executing an initial lightweight prototype uncritically, our engineering trajectory underwent systematic methodological upgrades triggered by leakage audits, geometry diagnostics, and empirical validation failures, summarized chronologically in Table 1.

**Table 1.** Comparison between the initial exploratory proposal and the audited 8-phase NeuroAlign-LDM architecture.
| Design Dimension | Initial 3-Day Proposal | Executed 8-Phase System | Trigger & Engineering Justification |
| --- | --- | --- | --- |
| EEG Input Source | Pre-packaged 100 Hz tensors | Raw 1,000 Hz → 200 Hz preprocessed from scratch (sub-01..10) | Guarantees zero val/test MVNN leakage; preserves pre_ica blinks. |
| Concept Splits | 150 validation concepts; 1,654 train | 1,454 train / 200 val / 200 test (0% concept overlap) | Strict 200-way unseen parity across val and locked SHA-256 test. |
| Semantic Target | CLIP ViT-B/32 (512-d) + mapper | OpenCLIP ViT-H/14 (1,024-d, mean norm 22.20) | Matches IP-Adapter SD 1.5 directly with zero projection mismatch. |
| Generative Bridge | Direct contrastive cosine projection | 10.92M noise-calibrated Rectified Flow Prior (15-step ODE) | Restores effective rank (35.1 → 65.2) and ~22.2 norm cone geometry. |
| Hygiene Inference | Pass denoised EEG to Brain-CLIP | Anomaly AE diagnostic only; N2N DAE excluded from Brain-CLIP | Check G proved DAE hurts k=1 Top-1 (10.83% → 2.13% [Val]). |
| Evaluation Suite | CLIP cosine & pixel metrics only | 8 independent metrics + Shuffled/Noise/Oracle controls + BAG | Eliminates circularity against OpenCLIP ViT-H/14 training target. |

### 1.3 Explicit Scope and Non-Claims

NeuroAlign-LDM is strictly a passive visual-stimulus decoding study built on controlled 5 Hz Rapid Serial Visual Presentation (RSVP) photographs viewed by attentive neurotypical adults (Gifford et al., 2022). It does not claim covert thought reading, unconstrained mental imagery decoding, single-shot reconstruction parity without repetition averaging, or clinical readiness without prospective patient trials.

### 1.4 Summary of Contributions

- **Leak-Proof Raw EEG & Biological Assay.** We re-process all 10 THINGS-EEG2 participants directly from 1,000 Hz raw voltage streams using session-wise training-only Ledoit-Wolf MVNN (Guggenmos et al., 2018; Ledoit & Wolf, 2004) and cryptographic SHA-256 test-set locking (Section 5.2, Table 5, Figure 6), doubling linear test Top-5 retrieval while verifying zero pre-stimulus leakage (Section 5.3, Table 6).
- **Biologically Grounded Dual-Pathway Architecture.** Exploiting early retinotopic ([50, 250] ms) vs. late ventral ([0, 600] ms) cortical latencies (Section 3, Figure 1), we couple an EarlyLayoutMLP spatial SDEdit anchor with a 2.53M-parameter Brain-CLIP encoder and an O(N) Cyclic Latin subject-balanced sampler (Algorithm 1, Figure 3), lifting sub-08 zero-shot retrieval to 44.50% (Table 9).
- **Noise-Regularized Rectified Flow Manifold Bridge.** We diagnose contrastive rank compression (35.1 vs. 239.0 target rank) and 22× norm collapse, resolving both via a 10.92M-parameter velocity-parameterized Rectified Flow Prior with empirically calibrated conditioning noise (sigma_cond = 0.02121; Section 5.6, Figure 22), raising non-circular ViT-L/14 2-way accuracy by +19.0 pp.
- **Non-Circular Causal Attribution & Calibrated Uncertainty.** Withholding training target OpenCLIP ViT-H/14 completely, we evaluate all conditions across 8 independent perceptual metrics, Shuffled/Noise/Oracle baselines, and Brain-Attributable Gain (Algorithm 2, Table 10), establishing BAG = 0.613 (semantic, p = 7.83×10^-28), BAG = 0.925 (PixCorr_64), and failure AUROC = 0.810 via 8-seed image dispersion.
- **Four Empirical Design Laws & Reproducible Artifacts.** We elevate negative findings—MVNN reliability inflation, Noise2Noise semantic erasure (-8.70 pp), K=20 covariance overfitting, and SNR-decoupled uncertainty—into four actionable design laws (Section 7.1) backed by 30 automated unit tests and full SHA-256 reproducibility (Appendix E).

## 2. Related Work and Methodological Positioning

### 2.1 Natural Image Retrieval and Reconstruction from Scalp EEG

The release of the THINGS-EEG2 dataset (Gifford et al., 2022; Hebart et al., 2019) catalyzed zero-shot visual decoding benchmarks by expanding category diversity to 1,854 natural concepts under a shared 200-way unseen test protocol. Song et al. (2024) introduced NICE-EEG, demonstrating that self-supervised graph/spatial attention aligns EEG features to CLIP representations at 13.80% 200-way Top-1 accuracy (sub-08). Subsequent work such as ATM (Li et al., 2024) and DreamDiffusion (Bai et al., 2023) coupled temporal transformers or masked autoencoders with diffusion backbones (Rombach et al., 2022) to synthesize natural photographs. However, standard EEG-diffusion pipelines typically optimize either a single semantic pathway across full epochs, rely on pre-packaged 100 Hz derivatives without training-only MVNN leakage isolation, evaluate reconstruction using the same CLIP family targeted during training, or omit matched shuffled-label generative controls.

### 2.2 High-Field 7T fMRI Diffusion vs. Millisecond Scalp EEG

In functional MRI, Takagi & Nishimoto (2023), Brain-Diffuser (Ozcelik & VanRullen, 2023), and MindEye / MindEye2 (Scotti et al., 2023; Scotti et al., 2024) established high-fidelity reconstruction by mapping thousands of voxel activations onto Stable Diffusion VAE latents and OpenCLIP diffusion priors. Because 7T fMRI integrates hemodynamic responses over 1–2 seconds per volume, spatially localized voxels naturally preserve retinotopic geometry at the expense of temporal dissection. Conversely, scalp EEG resolves millisecond feedforward sweeps (P100 vs. N170) at the cost of skull volume conduction. NeuroAlign-LDM adapts the dual-pathway philosophy (Ozcelik & VanRullen, 2023; Scotti et al., 2023) explicitly to cortical electrophysiology—splitting [50, 250] ms retinotopic channels from [0, 600] ms semantic transformers rather than spatial fMRI ROI masks.

### 2.3 Contrastive Priors, Attribution Controls, and Uncertainty

Recent representation-learning theory shows that contrastive InfoNCE losses (van den Oord et al., 2018; Radford et al., 2021) optimize hyperspherical alignment and uniformity (Wang & Isola, 2020), often collapsing effective spectral rank relative to generative diffusion conditions. Rather than iterative DDPM/DDIM diffusion priors (Song et al., 2021), we adopt straight-line Rectified Flow matching (Liu et al., 2023; Lipman et al., 2023) with Classifier-Free Guidance (Ho & Salimans, 2022) and SDEdit initialization (Meng et al., 2022). Crucially, Table 2 contrasts NeuroAlign-LDM against five foundational reference lines across experimental isolation, causality controls, and failure calibration.

**Table 2.** Methodological positioning of NeuroAlign-LDM against prior visual EEG and fMRI decoding frameworks.
| Method / Framework | Modality | Zero-Shot Concept Disjoint | Dual Pathways | Non-Circular Eval | Causal Control (BAG) | Calibrated Failure UQ |
| --- | --- | --- | --- | --- | --- | --- |
| THINGS-EEG2 (Gifford et al., 2022) | 63-ch EEG | Yes (200 test) | No (RSA only) | N/A (linear RSA) | No | No |
| NICE-EEG (Song et al., 2024) | 63-ch EEG | Yes (13.80%) | No (spatial attn) | Retrieval only | No | No |
| ATM / DreamDiffusion (Li et al., 2024; Bai et al., 2023) | 63–128 ch EEG | Concept-disjoint (ATM) | Single / prior | Mixed CLIP checks | No formal BAG | No |
| MindEye / Brain-Diffuser (Scotti et al., 2023; Scotti et al., 2024; Ozcelik & VanRullen, 2023) | 7T fMRI (NSD) | Image-split | Yes (VAE + CLIP) | Full non-circular | Ablation only | Low-level / none |
| NeuroAlign-LDM (Ours) | 63-ch EEG (200 Hz) | Yes (44.50% / 80.54%) | Yes (50–250 / 0–600 ms) | Strict (ViT-H withheld) | Yes (BAG=0.613 / 0.925) | Yes (u_img AUROC 0.810) |

## 3. Foundational Neuroscience Primer (Theoretical Framework)

### 3.1 Cortical Visual Processing Hierarchy: Retina to Ventral Stream (0–600 ms)

Human visual perception unfolds across anatomically segregated cortical stages along two canonical latencies, summarized schematically in Figure 1. Between 0 and 50 ms after stimulus onset, retinal photoreceptors convert luminance into spiking trains routed through the optic nerve and lateral geniculate nucleus (LGN) of the thalamus. Around 60–100 ms, feedforward volleys reach primary visual cortex (V1) along the calcarine sulcus directly beneath occipital electrodes O1, Oz, and O2. Like early convolutional filters, V1 neurons preserve a 2-D retinotopic spatial map sensitive to local orientation, spatial frequency, silhouette edges, and global luminance contrast (Luck, 2014).

Between 100 and 150 ms, extrastriate areas V2, V3, and V4 integrate local contours into curvature, surface textures, and figure-ground boundaries. From 150 to 350 ms, neural activity sweeps anteriorly into the ventral occipitotemporal 'What' pathway beneath lateral electrodes PO7, PO8, P7, and P8, engaging specialized regions including the Fusiform Face Area (FFA) and Parahippocampal Place Area (PPA) that encode view-invariant object identity (Kriegeskorte et al., 2008). Finally, central-parietal electrodes (Cz, Pz, CP1, CP2) reflect P300 / Late Positive Complex semantic integration across 300–600 ms. This strict coarse-to-fine temporal cascade motivates routing early windows (50–250 ms) into spatial layout regression and 0–600 ms EEG into Brain-CLIP semantic alignment.

![Figure 1](../../outputs/research_paper/generated_diagrams/fig01_neuro_visual_cascade.png)
**Figure 1.** **Cortical visual cascade (0–600 ms) and 4-zone 63-channel scalp montage.** Visual Key: Retinal/LGN onset feeds occipital V1 (P100) before sweeping anteriorly into ventral occipitotemporal IT cortex (N170) and central parietal integration (P300). Takeaway: Temporal segregation directly motivates routing early [50, 250] ms activity to spatial layout reconstruction and [0, 600] ms trajectories to semantic Brain-CLIP.

### 3.2 Biophysics of Scalp EEG, Volume Conduction, and Electrode Taxonomy

Synchronous post-synaptic potentials across tens of thousands of parallel cortical pyramidal neurons summate to produce macroscopic scalp voltage fluctuations sampled across 63 Ag/AgCl electrodes positioned under the standardized 10-10 (standard_1005) layout (Luck, 2014; Gramfort et al., 2013). Because electrical currents traverse cerebrospinal fluid, skull bone, and scalp tissue—a biophysical low-pass phenomenon termed volume conduction—localized cortical dipoles smear spatially across adjacent sensors and induce strong off-diagonal inter-channel covariance (Guggenmos et al., 2018). Table 3 categorizes the functional zones audited in this study.

**Table 3.** Functional anatomical taxonomy of the 63-channel standard_1005 EEG array partitioned across NeuroAlign-LDM audits.
| Scalp Zone | Key Electrodes | Underlying Cortical Substrates | Primary Visual Role & Artifacts |
| --- | --- | --- | --- |
| Occipital Pole | O1, Oz, O2 | Primary & early extrastriate V1–V3 | P100 peak (~100–110 ms); retinotopic edges, luminance, layout. |
| Parieto-Occipital / Temporal | PO7, PO8, PO3, PO4, P7, P8 | Ventral occipitotemporal (IT / FFA / PPA) | N170 peak (~170 ms); invariant object identity & category semantics. |
| Central-Parietal | Cz, Pz, CP1, CP2, P1–P6 | Dorsal parietal & associative cortex | P300 (250–600 ms); attention allocation & semantic recognition. |
| Frontal / Prefrontal | Fp1, Fp2, Fz, F3, F4, AF7/8 | Prefrontal cortex + ocular muscles | Severe EOG blink dipole (~10× ERP amp); baseline & ICA target. |

### 3.3 Event-Related Potentials (P100, N170, P300) and Averaging Physics

Individual stimulus-evoked Event-Related Potentials (ERPs) typically span 2–15 μV, whereas background spontaneous alpha/beta oscillations measure 30–80 μV (Luck, 2014). Averaging EEG epochs strictly time-locked to R identical or condition-matched repetitions attenuates zero-mean background noise according to Equation (1):

$$ \mathrm{SNR}(R) = \mathrm{SNR}_{1}\,\sqrt{R} \tag{1} $$

Three canonical visual ERP deflections anchor our biological validation: (i) the P100 occipital positive deflection near 100 ms indexing stimulus contrast and layout geometry; (ii) the N170 lateral occipitotemporal negativity near 170 ms reflecting structural object encoding; and (iii) the P300 parietal positivity across 300–600 ms quantified spatially via Global Field Power (GFP) (Lehmann & Skrandies, 1980).

### 3.4 Cognitive Neuroscience of 5 Hz RSVP and Four Fundamental Bottlenecks

Rapid Serial Visual Presentation (RSVP) pushes the human visual hierarchy close to its physiological temporal limit (Gifford et al., 2022). When photographs flash every 200 ms (100 ms ON, 100 ms blank ISI at 5 Hz), feedforward activation triggered by stimulus k reaches V1 near 80 ms, reaches inferior temporal object patches near 150–250 ms, and begins to overlap temporally with early P100 transients from stimulus k + 1 at +200 ms. This cadence induces mild forward masking and backward retinotopic overwriting after ~280–350 ms, motivating our explicit Probe D neighbour contamination test (Section 5.3).

Consequently, four physical and cognitive bottlenecks govern our design: (1) Single-Trial SNR & Train/Test Mismatch — THINGS-EEG2 provides R = 4 repetitions in training/validation versus R = 80 at locked test, requiring repetition sub-averaging k in {1, 2, 3, 4} and post-averaging standardization; (2) Skull Volume Conduction — spatial low-pass filtering limits pixel-wise regression and necessitates training-only MVNN (Guggenmos et al., 2018); (3) Ocular Artifacts — eyeblinks create large frontal potentials requiring conservative FastICA (Hyvärinen & Oja, 2000); and (4) Cross-Subject Variability — anatomical skull geometry and 10–30 ms latency shifts demand dedicated lightweight per-subject adapters (Perez et al., 2018).

## 4. Dataset, Acquisition Protocol, and Zero-Leakage Design

### 4.1 THINGS-EEG2 RSVP Protocol and Selection Rationale

We selected THINGS-EEG2 (Gifford et al., 2022; Hebart et al., 2019) because it uniquely pairs conceptual breadth (1,854 natural object categories), a standardized zero-shot 200-concept test split (Song et al., 2024), millisecond resolution across 10 human observers, and raw 1,000 Hz public availability. As depicted in Figure 2, each 20-image RSVP burst begins with a 750 ms neutral-gray fixation interval, presents 20 photographs at 5 Hz (100 ms ON, 100 ms blank ISI), pauses for 750 ms, and opens a 2,000 ms blink and behavioral response window. Rare odd-ball catch trials (event code 99999) are excluded before preprocessing. Slicing [-200, +800] ms around each non-catch onset yields 82,160 raw epochs per participant across 4 recording sessions.

![Figure 2](../../outputs/research_paper/generated_diagrams/fig02_rsvp_data_collection.png)
**Figure 2.** **THINGS-EEG2 Rapid Serial Visual Presentation (RSVP) acquisition and epoch structure.** Visual Key: 20-stimulus 5 Hz bursts interleaved with post-burst blink windows isolate stimulus-locked epochs while stripping code 99999 catch trials. Takeaway: Yields 82,160 clean raw epochs per subject (1,454 train × 40 + 200 val × 40 + 200 test × 80) across four sessions.

### 4.2 Concept-Disjoint Frozen Splits and Cryptographic SHA-256 Lock

All modeling obeys a concept-disjoint partition (splits.json, fixed seed = 42): Training comprises 1,454 object concepts (14,540 unique images × 4 reps = 58,160 trials/subject); Validation holds 200 strictly unseen concepts (2,000 images × 4 reps = 8,000 trials/subject); and the Locked Test set holds 200 distinct unseen concepts (200 images × 80 reps = 16,000 trials/subject). Unit tests (tests/test_splits.py) verify zero concept overlap before preprocessing. Prior to Phase 4 model training, the SHA-256 digest of sub-08/test_eeg.npy (0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9) was recorded and checked at the end of Phases 4–7 and before/after Phase 8. Note transparently that Phase 3 linear Ridge Probes A–C inspected test_eeg.npy strictly as a one-off biological diagnostic to verify pre-0 ms noise floor and k=80 asymptotes; zero neural weights, whiteners, or hyperparameters were fitted or tuned on test data prior to Phase 8.

## 5. Methodology and Chronological System Architecture

Before detailing Phases 1–8 sequentially, Table 4 defines every formal mathematical symbol shared across preprocessing, neural encoding, flow transport, diffusion sampling, causal attribution, and uncertainty estimation.

**Table 4.** Formal summary of mathematical notation used across NeuroAlign-LDM.
| Symbol | Domain / Value | Definition and Operational Role in NeuroAlign-LDM |
| --- | --- | --- |
| X_s | R^63 × 200 | Session-s bandpass-filtered, ICA-cleaned, baseline-corrected EEG epoch tensor sampled at 200 Hz. |
| Σ_s^-1/2 | R^63 × 63 SPD | Training-only Ledoit-Wolf shrinkage MVNN whitening operator with eigenvalues floored at 10^-5 (Equation (3)). |
| r_SB(t) | R | 20-split 40-vs-40 Spearman-Brown split-half EEG reliability noise ceiling at latency t (Equation (4)). |
| τ | exp(-logit_scale) | Learnable Brain-CLIP contrastive softmax temperature constrained above 0.01 (Equation (7)). |
| s_coord | 32 / 22.20 = 1.4414 | Isotropic coordinate scaling harmonizing OpenCLIP ViT-H/14 target vectors with N(0, I) ODE source noise (Equation (10)). |
| σ_cond | 0.02121 | Calibrated Gaussian conditioning perturbation bridging train-to-val EEG cosine decay during Flow Prior training. |
| t_init | 0.85 (Dual) / 1.00 (Sem) | SDEdit diffusion initiation strength governing structural layout preservation vs. semantic freedom (Equation (13)). |
| w_prior | 1.5 | Rectified Flow Prior Classifier-Free Guidance weight applied over K=8 stochastic ODE samples (Equation (12)). |
| w_sd | 7.0 | Frozen Stable Diffusion 1.5 Classifier-Free Guidance scale under empty text prompt conditioning (Equation (14)). |
| BAG(M) | R (Oracle = 1.0) | Brain-Attributable Gain normalizing metric M between Shuffled EEG control and Oracle CLIP ceiling (Equation (15)). |
| u_pred | 1 - mean cos | Five-seed bootstrap Brain-CLIP ensemble disagreement across L2-normalized EEG embeddings (Equation (16)). |
| u_flow | 1 - mean cos | K=8 stochastic Rectified Flow ODE trajectory dispersion given fixed Brain-CLIP condition c_eeg (Equation (16)). |
| u_img | 1 - mean φ_L | Eight-seed downstream OpenAI CLIP ViT-L/14 generative image dispersion used to flag failures (Equation (16)). |

Figure 3 illustrates the complete dual-pathway architecture, while Figure 4 documents the chronological progression and GPU memory footprint across Phases 1–8 and validation gates Gates A–E.

![Figure 3](../../outputs/research_paper/generated_diagrams/fig04_neuroalign_master_architecture.png)
**Figure 3.** **End-to-end dual-pathway NeuroAlign-LDM system architecture.** Visual Key: Shows exact tensor shapes, trainable parameter counts, Anomaly-AE diagnostic monitor, excluded Noise2Noise DAE branch, Rectified Flow Prior, and frozen SD 1.5 + IP-Adapter synthesis. Takeaway: Routes early [50, 250] ms layout and [0, 600] ms semantic priors independently into diffusion before non-circular BAG evaluation.

![Figure 4](../../outputs/research_paper/generated_diagrams/fig05_chronological_engineering_timeline.png)
**Figure 4.** **Chronological engineering progression across Phases 1–8 and Quality Gates A–E.** Visual Key: Top track maps validation-locked checkpoints and gates; bottom bar chart tracks measured RTX 4050 peak VRAM per stage beneath the 5.20 GB software budget. Takeaway: Every hyperparameter freeze precedes locked test opening, while end-to-end inference peaks at 3.93 GB VRAM.

### 5.1 Phase 1: Target Caching, SD 1.5 Benchmarking, and Gate A

Phase 1 precomputed OpenCLIP ViT-H/14 embeddings (Cherti et al., 2023) and froze Stable Diffusion 1.5 (runwayml/stable-diffusion-v1-5) + IP-Adapter (Rombach et al., 2022; Ye et al., 2023) under a 5.20 GB VRAM limit on an RTX 4050 GPU. Using CLIPImageProcessor when h94/IP-Adapter omitted preprocessor_config.json revealed unnormalized target L2 norms of 22.2000 ± 1.1509 (range 18.2732–26.8553), explaining why naive unit-norm contrastive embeddings under-drive IP-Adapter cross-attention by 22×. Simultaneously, 512×512 SD-VAE latents (Kingma & Welling, 2014) (scaled by 0.18215 and 4×4 average-pooled to 4×16×16 = 1,024-D) were cached; reducing extraction batch size from 32 to 8 eliminated 30 s/batch host-RAM paging (37× speedup). Training-only PCA(256) preserved 92.62% variance.

During diffusers==0.41.0 benchmarking (src/eval/bench_sd15.py), disabling enable_attention_slicing() in favor of VAE slicing and native PyTorch SDPA (IPAdapterAttnProcessor2_0) alongside batched IP-Adapter tensor patching fixed cross-sample embedding duplication under CFG. Offloading the empty-text encoder after initial encoding reduced inference latency from 4.54 s/img (1.79 GB VRAM) to 2.88 s/img at 2.78 GB peak VRAM (batch_size = 4; Figure 5).

![Figure 5](../../outputs/figures/phase1_oracle_benchmark.png)
**Figure 5.** **Phase 1 Gate A Oracle benchmark on THINGS validation photographs.** Visual Key: Ground-truth images (top) paired with frozen SD 1.5 + IP-Adapter reconstructions driven directly by true OpenCLIP ViT-H/14 vectors (bottom). Takeaway: Confirms faithful semantic reconstruction ceiling under empty text prompts within 2.78 GB VRAM.

### 5.2 Phase 2: Zero-Leakage 8-Stage Raw 63-Channel EEG Preprocessing

Phase 2 re-processed all 10 participants from ~12 GB raw 1,000 Hz recordings down to ~1.6 GB compact epoch tensors across 8 strictly leak-free stages (Figure 6, Table 5) implemented with MNE-Python (Gramfort et al., 2013). After verifying microvolt scaling and standard_1005 coordinates, zero-phase 50/100 Hz notch filters remove mains harmonics and a zero-phase 0.1–40.0 Hz FIR bandpass attenuates slow sweat drifts, high-frequency EMG, and Nyquist aliasing prior to downsampling.

![Figure 6](../../outputs/research_paper/generated_diagrams/fig03_eeg_preprocessing_pipeline.png)
**Figure 6.** **Zero-leakage 8-stage raw 63-channel EEG preprocessing pipeline.** Visual Key: Transforms 1,000 Hz raw sessions through notch/bandpass filtering, CAR, pre-ICA blink archival, guarded FastICA, 200 Hz resampling, and training-only MVNN. Takeaway: Eliminates val/test distribution leakage and archives up to 500 authentic biological blink epochs per subject for anomaly testing.

Channels exceeding 4.0× or falling below 0.1× median channel standard deviation undergo spherical spline interpolation, followed by Common Average Referencing (CAR) per Equation (2):

$$ x_{c}^{\mathrm{CAR}}(t) = x_{c}(t) - \frac{1}{C}\sum_{j=1}^{C} x_{j}(t), \qquad C = 63 \tag{2} $$

Before ocular artifact rejection, up to 500 high-frontal-variance blink epochs per subject are archived in pre_ica_sample.npy so Phase 4's Anomaly Autoencoder can be validated against real eye blinks. FastICA (Hyvärinen & Oja, 2000) (20 components on a temporary 1 Hz high-pass copy) excludes 1–3 Fp1/Fp2-correlated components, followed by [-0.2, +0.8] s epoching, [-0.2, 0.0] s baseline correction, and 200 Hz resampling (63 × 200). Finally, session-wise MVNN (Guggenmos et al., 2018) fits shrinkage covariance Σ_s via LedoitWolf (Ledoit & Wolf, 2004) strictly on training trials in session s and applies its rank-floored inverse square root across train, val, and test trials via Equation (3):

$$ \Sigma_{s}^{-1/2} = Q\,\mathrm{diag}\!\left(\max(\lambda_{i},\,10^{-5})^{-1/2}\right)Q^{\top}, \qquad \tilde{X}_{s} = \Sigma_{s}^{-1/2} X_{s} \tag{3} $$

Flooring eigenvalues at 10^-5 prevents singular inversion across CAR/ICA rank deficiency. Across all 40 subject-sessions, automated unit tests (tests/test_preprocessing.py, 4/4 passed) confirmed symmetric positive definiteness (sub-08 minimum MVNN eigenvalue = 24,382.2).

**Table 5.** Summary of the 8-stage raw EEG preprocessing pipeline across all 10 subjects.
| Stage | Operation & Parameters (configs/preprocess.yaml) | Neuroscience / Leakage Safeguard |
| --- | --- | --- |
| 1–2 | µV→V check (std > 1e-2), standard_1005 montage, 50/100 Hz notch | Removes European 50 Hz mains hum and 2nd harmonic cleanly. |
| 3 | Zero-phase FIR band-pass 0.1–40.0 Hz (applied at 1,000 Hz) | Prevents aliasing before 200 Hz resampling; removes EMG noise. |
| 4 | Bad-ch interp (>4.0× or <0.1× std) + CAR; save pre_ica_sample.npy | Archives up to 500 authentic eye blinks prior to ICA removal. |
| 5 | FastICA (20 comps on 1 Hz HP copy), cap 1–3 Fp1/Fp2 rejections | Removes ocular spikes while protecting occipital visual dipoles. |
| 6 | Epoch [-0.2, +0.8] s, drop code 99999, baseline [-0.2, 0.0] s, 200 Hz | Aligns stimulus onset and removes slow DC offset drifts. |
| 7–8 | Train-only session LedoitWolf MVNN (eig_floor 1e-5) → fp16/fp32 | Decorrelates skull volume conduction with zero val/test leakage. |

### 5.3 Phase 3: Biological Signal Audit, EDA, and Decision Locking (Gate B)

Before training neural decoders, Phase 3 audited biological validity on sub-08 (src/eval/stage1_audit.py). Posterior ERPs across O1, Oz, O2, PO7, and PO8 exhibit crisp visual evoked waveforms (Figure 7), with Global Field Power (GFP) (Lehmann & Skrandies, 1980) peaking at 0.244 at 110 ms (P100) and occipital scalp topographies across 100, 170, and 300 ms alongside flat baseline activity at 0 ms.

![Figure 7](../../outputs/figures/sub-08_phase3_erp_topomaps.png)
**Figure 7.** **Phase 3 biological ERP and GFP verification on sub-08.** Visual Key: Grand-average occipito-parietal waveforms, GFP peak at 110 ms, and voltage topomaps across 0, 100, 170, and 300 ms. Takeaway: Verifies authentic occipital P100/N170 visual responses (GFP 0.244) with flat zero pre-stimulus onset baseline.

To benchmark preprocessing variants quantitatively, we computed 20-split 40-vs-40 Spearman-Brown split-half reliability (Spearman, 1910; Brown, 1910) per Equation (4) across variants under audit_variants/ (Figure 8):

$$ r_{\mathrm{SB}}(t) = \frac{2\,r_{A,B}(t)}{1 + \max(r_{A,B}(t),\, -0.95)} \tag{4} $$

The default pipeline (ICA + baseline + MVNN) peaked at r_SB = 0.3917 at 175 ms (N170) with pre-stimulus baseline averaging -0.0167. Removing ICA or baseline reduced peak reliability to 0.3738 and 0.3702. Notably, disabling MVNN yielded an apparent peak of 0.7507, yet Probe B proved this inflation stems from unwhitened volume-conduction smearing: MVNN doubles Probe B test k=80 Top-5 from 7.00% to 14.00% and raises val CV Top-1 from 0.78% to 1.20%. Manifold inspection (Figure 9) revealed non-trivial 63×63 sensor covariance (mean |r| = 0.025 vs. 0.001 Gaussian), compact rank (PCA k_90 = 54, k_95 = 57), and unimodal BIC Gaussian mixtures (K = 1) (Schwarz, 1978), guiding our compact 1–3M-parameter encoder design.

![Figure 8](../../outputs/figures/sub-08_phase3_noise_ceiling.png)
**Figure 8.** **Spearman-Brown split-half noise ceiling curves across preprocessing variants.** Visual Key: Compares default MVNN+ICA+baseline against No-MVNN, No-ICA, and No-Baseline variants over [-200, 800] ms. Takeaway: Pre-0 ms curves sit cleanly at zero (-0.017); unwhitened EEG inflates r_SB (0.751) via volume conduction while hurting linear decoding.

![Figure 9](../../outputs/figures/sub-08_phase3_manifold.png)
**Figure 9.** **Phase 3 sensor covariance and manifold dimensionality audit on sub-08.** Visual Key: Off-diagonal channel correlation distribution versus i.i.d. Gaussian floor alongside PCA explained variance and GMM BIC scores. Takeaway: Compact effective dimensionality (k_90 = 54, k_95 = 57) and unimodal BIC (K=1) favor low-variance parameterizations.

Four RidgeCV probes (Figure 10, Table 6) locked our temporal windows strictly on SNR-matched val k=4 luminance/contrast R^2 and evaluated a 50/50 concept-disjoint ses-01 triplet partition for Probe D RSVP carryover.

![Figure 10](../../outputs/figures/sub-08_phase3_sliding_ridge.png)
**Figure 10.** **Sliding 50 ms RidgeCV Probe A and anatomical channel Probe C (Gate B).** Visual Key: Time-resolved luminance R^2 (val/test k=4) and CLIP retrieval alongside Posterior-17 vs. All-63 linear benchmarks. Takeaway: Pre-0 ms chance performance (0.50% / R^2=-0.005) rules out trigger leaks; luminance peaks at [50, 250] ms and semantics at [150, 350] ms.

**Table 6.** Phase 3 biological sanity probes locking preprocessing settings and temporal windows (Gate B Passed).
| Probe | Diagnostic Comparison | Measured Metrics (sub-08) | Locked Pipeline Decision |
| --- | --- | --- | --- |
| Probe A (Timing) | Pre-0 ms vs [50, 250] Lum vs [150, 350] CLIP | Pre-0 Top-1 = 0.50% (Lum R^2 = -0.005); Val k4 Lum = 0.337 | early_window = [50, 250] ms; late probe = [150, 350] ms. |
| Probe B (Preproc) | Default vs No-MVNN vs No-ICA vs No-Base | Default valCV 1.20% / Top-5 14.0% > No-MVNN 0.78% / 7.0% | Lock ICA = True, Baseline = True, MVNN = True. |
| Probe C (Channels) | Posterior-17 vs All-63 vs Lum Floor (0–600 ms) | Test k=80 diag: 17-ch 9.00% > 63-ch 6.00%; Lum floor 0.50% | Signal proven cortical visual, not brightness or EOG. |
| Probe D (RSVP) | ses-01 Triplets prev(k-1) / curr(k) / next(k+1) | 200-way Top-1: 0.56% / 0.62% / 0.62% (200–800 ms window) | Documents mild neighbour leakage in extended late times. |

### 5.4 Phase 4 & 4.5: Pilot sub-08 Models and 8/8 Validation Audit (Gate C)

Phase 4 enforced strict train/validation discipline on sub-08 (src/data/dataloader.py; tests/test_dataloader.py 4/4 passed). Random sub-averaging k in {1, 2, 3, 4} bridges noisy single-trial acquisitions to multi-rep test averages, followed after averaging by per-trial, per-channel standardization in Equation (5):

$$ \hat{x}_{c,t}^{(k)} = \frac{\bar{x}_{c,t}^{(k)} - \mu_{c}^{(k)}}{\max(\sigma_{c}^{(k)},\, 10^{-6})}, \qquad \bar{x}_{c,t}^{(k)} = \frac{1}{k}\sum_{r \in S_{k}} x_{c,t}^{(r)} \tag{5} $$

ConceptUniqueBatchSampler prevents duplicate concepts within contrastive batches, while RAM preloading eliminates <= 40% disk memmap starvation.

#### 5.4.1 Part 4A: Hygiene Autoencoders and Why Denoising Was Excluded (Check G)

A 94,623-parameter Noise2Noise 1D-Conv DAE (Lehtinen et al., 2018) trained via Equation (6) reduced validation MSE from 1.9005 (-2.79 dB) to 0.9492 (+3.01 dB gain over noisy EEG and +2.95 dB over linear PCA-32):

$$ \mathcal{L}_{\mathrm{N2N}}(\phi) = \left\| f_{\phi}\!\left(x^{(r)}\right) - \frac{1}{R-1}\sum_{j \neq r} x^{(j)} \right\|_{2}^{2} \tag{6} $$

Concurrently, a 96,927-parameter Artifact Anomaly Autoencoder fit on clean training epochs achieved ROC-AUC = 0.9908 separating clean validation trials (0.65% flagged) from authentic pre_ica_sample.npy blinks (94.20% flagged at q99 threshold 0.9246). However, Gate C Check G proved that passing DAE-smoothed waveforms to Brain-CLIP crashed k=1 validation Top-1 from 10.83% to 2.13% (-8.70 pp). We therefore excluded Noise2Noise DAE from inference and kept Anomaly AE strictly as a non-destructive monitor.

#### 5.4.2 Part 4B: Early-EEG Structural Layout Regression ([50, 250] ms)

Across 17 posterior visual channels in [50, 250] ms (40 samples; Figure 11), visual17_mlp_pca256 (547,152 params) outperformed Ridge and 63-ch alternatives (val MSE = 0.3866, cosine = 0.4456), achieving 10-image SD-VAE decoded PixCorr = 0.2540 (SSIM 0.3412) vs. Oracle 4×16×16 VAE ceiling 0.9175 / 0.6260. Convolutional 64×64 Beta-VAE models (2.96M params; beta in {0.5, 1.0, 4.0}) (Higgins et al., 2017; Kingma & Welling, 2014) likewise produced coarse spatial envelopes (val PixCorr 0.2539–0.2756), confirming early EEG best serves as an SDEdit spatial prior.

![Figure 11](../../outputs/figures/sub-08_phase4b_layout_val.png)
**Figure 11.** **Phase 4B early-EEG structural layout evaluation ([50, 250] ms [Val]).** Visual Key: Compares Visual-17 vs. All-63 layout predictors alongside decoded SD-VAE spatial reconstructions and Oracle 4×16×16 ceilings. Takeaway: Visual-17 MLP PCA-256 recovers coarse brightness/silhouette geometry (val cos 0.4456) suitable for SDEdit spatial anchoring.

#### 5.4.3 Part 4C & Phase 4.5: Pilot Brain-CLIP and 8/8 Validation Audit

Brain-CLIP pairs a 2.53M-parameter temporal-patch 1D-Conv stem with a 3-layer pre-norm Transformer (Vaswani et al., 2017) over 0–600 ms (samples [40:160], AdamW (Loshchilov & Hutter, 2019), weight_decay = 0.05, dropout = 0.30, bfloat16 AMP) trained via Masked Concept-Unique InfoNCE (van den Oord et al., 2018) plus 0.1 auxiliary cosine alignment (Equation (7), masked_cos0.1 winning Table 7 at 21.73% val k=4 Top-1 / 51.35% Top-5; Figure 12):

$$ \mathcal{L}_{\mathrm{BrainCLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s_{ii}/\tau)}{\exp(s_{ii}/\tau) + \sum_{j:\,c_{j}\neq c_{i}}\exp(s_{ij}/\tau)} + 0.1\,\left(1 - \frac{1}{B}\sum_{i=1}^{B} \hat{z}_{i}^{\top}\hat{y}_{i}\right) \tag{7} $$

![Figure 12](../../outputs/figures/sub-08_phase4c_learning_curves.png)
**Figure 12.** **Phase 4C Brain-CLIP learning trajectories and objective ablation on sub-08 [Validation].** Visual Key: Loss/accuracy curves across hard, masked, and soft InfoNCE variants, auxiliary cosine weights, and Visual-17 vs. All-63 inputs. Takeaway: Masked InfoNCE + 0.1 cosine alignment achieves 21.73% (k=4) and 10.75% (k=1) 200-way retrieval, 5.8× linear Ridge.

**Table 7.** Phase 4C objective, channel-masking, and temporal jitter ablation on sub-08 [Validation].
| Run Configuration | Channel Mode & Aug | Val k=4 Top-1 (%) | Val k=4 Top-5 (%) | Val k=1 Top-1 (%) |
| --- | --- | --- | --- | --- |
| hard_cos0.0 | all63 (jit=0) | 21.25 | 50.33 | 10.85 |
| hard_cos0.1 | all63 (jit=0) | 20.07 | 48.35 | 9.47 |
| masked_cos0.0 | all63 (jit=0) | 20.05 | 49.08 | 9.78 |
| masked_cos0.1 | all63 (jit=0) | 21.73 | 51.35 | 10.75 |
| soft_cos0.0 | all63 (jit=0) | 19.50 | 48.00 | 9.45 |
| soft_cos0.1 | all63 (jit=0) | 20.75 | 49.73 | 9.55 |
| all63_mild | all63 (jit=1) | 19.00 | 47.45 | 9.12 |
| visual17_none | visual17 (jit=0) | 21.10 | 51.27 | 9.68 |
| visual17_mild | visual17 (jit=1) | 18.95 | 46.73 | 8.78 |

Phase 4.5 ran 8/8 theoretical audits on val_eeg.npy. Gradient saliency × input (Check A; Figure 13) proved occipital dominance (posterior-17/frontal-6 ratio = 2.32×) and occlusion localized 100–400 ms (17.70% Top-1 drop at 100–200 ms). Geometry diagnostics (Check B; Figure 14, Equation (8)) measured alignment (1.627) and uniformity (-3.421) (Wang & Isola, 2020), revealing effective spectral rank = 35.1 vs. 239.0 targets—motivating Phase 6's Flow Prior.

$$ \mathcal{L}_{\mathrm{align}} = \mathbb{E}\!\left[\|\hat{z} - \hat{y}\|_{2}^{2}\right], \qquad \mathcal{L}_{\mathrm{unif}} = \log\,\mathbb{E}_{i \neq j}\!\left[\exp\!\left(-2\|\hat{z}_{i} - \hat{z}_{j}\|_{2}^{2}\right)\right] \tag{8} $$

Negative controls (Check C) collapsed 200-way Top-1 from 21.78% to 0.65% (shuffled) and 0.60% (Gaussian noise). Repetition scaling (Check D; Figure 15) climbed from 11.30% (k=1) → 21.50% (k=4) at stable pre-L2 norms (~10.84). Semantic distance quartiles (Check E/F; Figure 16, Figure 17) showed Spearman rho = -0.018 (p = 0.804) on Top-1 across Q1–Q4 (23.20% vs. 21.20%) and 93.55% proximity over random validation trials, passing Gate C.

![Figure 13](../../outputs/pilot_bundle_sub08_phase1_to_4/figures/check_a_saliency_occlusion.png)
**Figure 13.** **Gate C Check A [Val]: Posterior saliency dominance and temporal occlusion.** Visual Key: Scalp gradient attribution map and sliding-window occlusion accuracy drops across 0–600 ms. Takeaway: Posterior-17 electrodes hold 2.32× higher saliency than frontal sensors, with 100–400 ms driving concept identity.

![Figure 14](../../outputs/pilot_bundle_sub08_phase1_to_4/figures/check_b_geometry_rank.png)
**Figure 14.** **Gate C Check B [Val]: Contrastive uniformity and spectral rank compression.** Visual Key: Singular value spectrum and pairwise cosine histogram comparing Brain-CLIP embeddings against OpenCLIP targets. Takeaway: Hyperspherical uniformity (-3.421) avoids mode collapse yet compresses rank (35.1 vs. 239.0), requiring Phase 6 manifold restoration.

![Figure 15](../../outputs/pilot_bundle_sub08_phase1_to_4/figures/check_d_rep_scaling.png)
**Figure 15.** **Gate C Check D [Val]: Monotonic repetition scaling across k = 1..4.** Visual Key: 200-way accuracy trajectory and pre-normalization L2 norms across repetition sub-averages. Takeaway: Top-1 climbs cleanly from 11.30% to 21.50% with stable norm ratio (1.009).

![Figure 16](../../outputs/pilot_bundle_sub08_phase1_to_4/figures/check_e_semantic_distance.png)
**Figure 16.** **Gate C Check E [Val]: Zero-shot accuracy across semantic distance quartiles.** Visual Key: Top-1 and Top-5 retrieval binned by minimum CLIP cosine distance to the nearest training category. Takeaway: Accuracy remains stable from Q1 (23.20%) to Q4 (21.20%, Spearman rho = -0.018, p = 0.804), ruling out nearest-neighbor memorization.

![Figure 17](../../outputs/pilot_bundle_sub08_phase1_to_4/figures/check_h_val_retrieval_showcase.png)
**Figure 17.** **Gate C Check H [Val]: Qualitative validation retrieval showcase.** Visual Key: Ground-truth validation images alongside Top-3 retrieved object candidates and honest visual-similarity misses. Takeaway: Brain-CLIP retrieves exact categories or semantically/visually proximal distractors on unseen validation stimuli.

### 5.5 Phase 5: 10-Subject Scaling, Cyclic Latin Batching, LOSO, and Ensemble

Scaling across sub-01 through sub-10 (~13.6 GB float16 EEG) initially risked RAM exhaustion and uneven mini-batches. Streaming worker throttling (4 → 2 workers on sub-09/10) stabilized memory, while throughput profiling selected batch size = 512 at 5777.3 samples/s (0.98 GB VRAM). Crucially, greedy batch sampling skewed subject representation; Algorithm 1 formalizes our exact O(N) Cyclic Latin SubjectBalancedConceptUniqueSampler guaranteeing zero duplicate concepts per batch and subject count balance |count_max - count_min| <= 1 across all epochs (tests/test_multisubject.py, 4/4 passed).

> **Algorithm 1: O(N) Cyclic Latin Subject-Balanced Concept-Unique Batch Sampler**
> - **Input:** Concept IDs C in {0..1453}, Subject IDs S in {0..9}, repetitions R = 4, batch size B = 512, epoch seed s
> - **Output:** Epoch sequence of batches M_1..M_K with zero concept duplicates and |count_max - count_min| <= 1 per subject
> 1. Partition all trial indices into buckets B[c, s] for each concept c and subject s; shuffle within each bucket using seed s.
> 2. Set g ← gcd(|C|, |S|) and block_passes ← |S| / g; generate independent random permutations pi_C of C and pi_S of S.
> 3. Initialize cursor matrix cursors[c, s] ← 0.
> 4. For phase = 0 to g - 1 do: for step t = 0 to (R * block_passes * |C|) - 1 do:
> 5.     Assign c_t ← pi_C[t mod |C|] and s_t ← pi_S[(t + phase) mod |S|] (cyclic coprime traversal covers every (c, s) cell exactly once per pass).
> 6.     Emit stream[t] ← B[c_t, s_t][cursors[c_t, s_t]]; increment cursors[c_t, s_t] ← cursors[c_t, s_t] + 1.
> 7. Slice stream[0..T) into contiguous chunks of size B = 512 (guaranteed unique concepts because B <= |C|), shuffle intra-batch order, then shuffle batch order.

To absorb cross-subject anatomy and latency shifts without diluting shared semantics, each subject receives a zero-residual SpatiotemporalSubjectAdapter (depthwise k=5 temporal conv + 1×1 spatial mixer; 4,284 params). For low-trial few-shot adaptation, we further evaluate LowRankResidualAdapter (504 params) and FiLMAdapter (126 params; (Perez et al., 2018)) per Equation (9):

$$ W_{\mathrm{low}} = I + B A\;(B \in \mathbb{R}^{63\times 4},\,A \in \mathbb{R}^{4\times 63}), \qquad \mathrm{FiLM}(x) = (1 + \gamma)\odot x + \beta \tag{9} $$

Unified 10-subject training (Figure 18, 2.64 GB VRAM) lifted 10-subject mean validation retrieval to 22.64% Top-1 / 51.34% Top-5 (k=1: 10.72%), and lifted sub-08 by +8.27 pp from 21.73% pilot to 29.68% unified and 30.00% after 5-epoch fine-tuning (60.95% Top-5, k=1: 14.85%). Cross-subject Representational Similarity Analysis (RSA) (Kriegeskorte et al., 2008) averaged 0.5173, confirming shared semantic organization across observers. Because multi-subject layout regression (sub-08 PixCorr 0.1885) underperformed Phase 4B's single-subject visual17_mlp_pca256 (0.2540), single-subject layout remained locked for sub-08.

![Figure 18](../../outputs/figures/phase5_unified_learning_curves.png)
**Figure 18.** **Phase 5 unified 10-subject Brain-CLIP validation learning curves.** Visual Key: 10-subject mean and sub-08 Top-1 validation trajectories versus single-subject pilot and fine-tuning gain. Takeaway: Pooling 10 participants improves sub-08 k=4 Top-1 by +8.27 pp (21.73% → 30.00%) with convergent cross-subject RSA (0.5173).

In 9-vs-1 Leave-One-Subject-Out (LOSO) evaluation on held-out sub-10 (Figure 19), zero-shot transfer reached 9.90% (Identity) and 10.75% (MeanAdapter, 21.5× chance). Few-shot calibration across 3 seeded draws with fresh Ledoit-Wolf MVNN exposed an important finite-sample trap at K=20 trials: noisy 63×63 covariance estimation depressed FiLM Top-1 to 7.36% (LowRank 5.83%) before recovering at K=50 (10.58%) and reaching 12.88% at K=200. Meanwhile, a 5-seed concept-bootstrapped ensemble (Efron & Tibshirani, 1993) (80% concept draws = 1,163 concepts/member; Figure 20) improved 10-sub mean from 19.00% → 21.26% (sub-08: 26.95%, 2-way 93.34%), though ensemble disagreement u_pred weakly anticipated failure (AUROC = 0.512).

![Figure 19](../../outputs/figures/phase5_loso_calibration_curve.png)
**Figure 19.** **Phase 5 held-out sub-10 LOSO transfer and few-shot calibration.** Visual Key: Zero-shot Identity/MeanAdapter baselines versus K in {20, 50, 200} FiLM, LowRank, and Spatiotemporal calibration curves. Takeaway: Zero-shot generalizes at 21.5× chance (10.75%), whereas K=20 shrinkage estimation causes overfitting unless K >= 50.

![Figure 20](../../outputs/figures/phase5_ensemble_uncertainty_val.png)
**Figure 20.** **Phase 5 5-seed concept-bootstrapped ensemble validation profile.** Visual Key: Single-seed vs. 5-seed ensemble Top-1 accuracy across 10 subjects paired with ensemble disagreement u_pred separation. Takeaway: Ensembling raises mean accuracy by +2.26 pp, while discriminative u_pred remains near chance (AUROC 0.512) for predicting image failures.

### 5.6 Phase 6: Noise-Regularized Rectified Flow Prior & Iterative Fixes (Gate D)

Contrastive Brain-CLIP embeddings inhabit the unit hypersphere (norm 1.0, effective rank ~35.1–48.9), whereas SD 1.5 IP-Adapter expects unnormalized OpenCLIP ViT-H/14 features with mean L2 norm 22.2000 ± 1.1509 and effective rank 232.1. To restore target geometry and match N(0, I) noise scale under Rectified Flow matching (Liu et al., 2023; Lipman et al., 2023) z_t = (1 - t)x_0 + t z_1^scaled, Equation (10) applies exact isotropic coordinate scaling:

$$ s_{\mathrm{coord}} = \frac{\sqrt{1024}}{\bar{\mu}_{\mathrm{raw}}} = \frac{32}{22.2000} = 1.441440, \qquad z_{1}^{\mathrm{scaled}} = s_{\mathrm{coord}}\,z_{1}^{\mathrm{raw}} \tag{10} $$

A 10,920,192-parameter Residual-MLP RectifiedFlowPrior (depth = 6, hidden = 1024, bottleneck = 320, cond_drop = 0.10, logit-normal t) was trained for 35 epochs on 581,600 multi-subject embeddings. Because unseen EEG conditioning decays in cosine similarity (val k=4: 0.12288; k=1: 0.10498) compared to training pairs (0.13779), solving for empirical Gaussian conditioning noise sigma_cond = 0.02121 (aligning train cosine at 0.11402) improved held-out sub-08 retrieval from 10.95% to 11.57% [Validation] (Figure 21).

Three critical training safeguards resolved divergence: (1) adding centered Masked-InfoNCE (0.55) + centered direction loss (1.00) in Equation (11) plus spherical averaging prevented Euclidean norm shrinkage (24.1 → 17.7) and retrieval collapse (22.65% → 8.88%); (2) predicting bounded velocity v_theta avoided (1 - t)^-1 division explosions observed under direct z_1 regression (norm 52.56); and (3) step-wise CFG norm-rescaling (Ho & Salimans, 2022) (factor 0.85, 15 Euler steps) prevented guidance overshoot per Equation (12):

$$ \mathcal{L}_{\mathrm{Flow}}(\theta) = \mathbb{E}_{t,x_{0},z_{1},\eta}\!\left[\left\| v_{\theta}(z_{t}, t, c_{\mathrm{eeg}} + \sigma_{\mathrm{cond}}\eta) - (z_{1}^{\mathrm{scaled}} - x_{0}) \right\|_{2}^{2}\right] + 0.55\,\mathcal{L}_{\mathrm{NCE}}^{\mathrm{ctr}} + 1.0\,\mathcal{L}_{\mathrm{cos}}^{\mathrm{ctr}} \tag{11} $$

$$ v_{\mathrm{cfg}} = v_{\mathrm{uncond}} + w_{\mathrm{prior}}\!\left(v_{\mathrm{cond}} - v_{\mathrm{uncond}}\right), \qquad \hat{v} = v_{\mathrm{cfg}} \cdot \frac{\|v_{\mathrm{cond}}\|_{2}}{\|v_{\mathrm{cfg}}\|_{2}}, \qquad z_{\mathrm{raw}} = \frac{z_{1}^{\mathrm{ODE}}}{s_{\mathrm{coord}}} \tag{12} $$

![Figure 21](../../outputs/figures/phase6_flow_prior_learning_curves.png)
**Figure 21.** **Phase 6 Rectified Flow Prior optimization and noise calibration curves.** Visual Key: Velocity MSE / contrastive trajectory losses alongside conditioning perturbation calibration sigma_cond = 0.02121. Takeaway: Noise regularization + centered contrastive flow prevents norm collapse and improves held-out validation retrieval.

Across Gate D (18/18 tests passed), the prior lifted effective spectral rank from 48.9 → 65.2 and slashed Fréchet CLIP Distance (FCD) (Heusel et al., 2017) from 634.8 → 279.6 (Figure 22), obeyed EEG conditioning cleanly (Real 18.88% vs. Shuffled 0.42% vs. Noise 0.38%), stratified retrieval confidence monotonically via K=8 ODE variance u_flow (Figure 23, AUROC = 0.611), and boosted a 6-image validation SD 1.5 smoke check (Figure 24) in independent CLIP cosine from 0.128 → 0.456.

![Figure 22](../../outputs/pilot_bundle_phase6_flow_prior/figures/check3_norm_rank_restoration.png)
**Figure 22.** **Gate D Check 3 [Val]: Pareto restoration of OpenCLIP norm and manifold rank.** Visual Key: Compares Raw Brain-CLIP versus Rectified Flow Prior outputs on target L2 norm (~22.2), effective rank, and FCD. Takeaway: Restores target cone norm and raises spectral rank (48.9 → 65.2), cutting Fréchet CLIP Distance in half (634.8 → 279.6).

![Figure 23](../../outputs/pilot_bundle_phase6_flow_prior/figures/check5_prior_uncertainty.png)
**Figure 23.** **Gate D Check 5 [Val]: Flow ODE trajectory dispersion u_flow validation.** Visual Key: Validation 200-way retrieval stratified across quintiles of K=8 Euler ODE sample spread u_flow. Takeaway: Retrieval accuracy declines monotonically from 33.33% (Q1) to 13.01% (Q5) with AUROC = 0.611.

![Figure 24](../../outputs/pilot_bundle_phase6_flow_prior/figures/check6_val_prior_sd15_smoke.png)
**Figure 24.** **Gate D Check 6 [Val]: Qualitative 6-image validation SD 1.5 smoke comparison.** Visual Key: Ground truth alongside Raw Brain-CLIP direct renders versus Rectified Flow Prior conditioned generations. Takeaway: Eliminates blurry mode collapse and elevates independent CLIP cosine from 0.128 to 0.456.

### 5.7 Phase 7: Dual-Pathway SD 1.5 + IP-Adapter + SDEdit & Non-Circular Tuning

To eliminate evaluation circularity completely, IndependentImageEvaluator (src/eval/metrics.py) withholds OpenCLIP ViT-H/14 entirely and scores 512×512 images across PixCorr_64, PixCorr_425, SSIM (Wang et al., 2004), OpenAI CLIP ViT-L/14 (Radford et al., 2021), Inception-v3 (Szegedy et al., 2016), AlexNet layers 2/5 (Krizhevsky et al., 2012), EfficientNet-B1 (Tan & Le, 2019), and ResNet50_ImageNetV2 (He et al., 2016) (substituting for offline torch.hub SwAV weights (Caron et al., 2020)). Note per src/eval/generate_ldm.py that EarlyLayoutMLP predicts z_lay^(4×16×16) directly inside pre-scaled SD-VAE space (scaling factor 0.18215 already applied at caching), so bilinear upsampling to 64×64 enters SDEdit (Meng et al., 2022) directly (Equation (13)) alongside empty-text Classifier-Free Guidance (Ho & Salimans, 2022; Song et al., 2021) (Equation (14)):

$$ z_{t_{0}} = \sqrt{\bar{\alpha}_{t_{0}}}\,\mathrm{Up}_{64\times 64}\!\left(\hat{z}_{\mathrm{lay}}^{(4\times 16\times 16)}\right) + \sqrt{1 - \bar{\alpha}_{t_{0}}}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I) \tag{13} $$

$$ \tilde{\epsilon}_{\psi}(z_{\tau}, \tau, c_{\mathrm{prior}}) = \epsilon_{\psi}(z_{\tau}, \tau, \emptyset) + w_{\mathrm{sd}}\!\left(\epsilon_{\psi}(z_{\tau}, \tau, c_{\mathrm{prior}}) - \epsilon_{\psi}(z_{\tau}, \tau, \emptyset)\right) \tag{14} $$

Stratified 50-concept validation sweeps (val_sweep_50, Q1–Q4 balanced across semantic distance; 22/22 unit tests) locked three frozen parameters strictly prior to test evaluation: (1) w_prior = 1.5, K = 8, norm_mode = 'raw' (78.78% ViT-L/14 2-way); (2) SDEdit initiation t_init = 0.85 (Figure 25, PixCorr_64 0.1614, SSIM 0.3089, ViT-L/14 77.27%) alongside t_init = 1.00 semantic optimum (78.78%); and (3) SD 1.5 CFG w_sd = 7.0, ip_adapter_scale = 1.0 (Figure 26, 78.86% ViT-L/14). Algorithm 2 formalizes the full frozen dual-pathway generation and 8-seed ambiguity protocol, feeding Brain-Attributable Gain (Equation (15)) and our three uncertainty metrics (Equation (16)):

> **Algorithm 2: Dual-Pathway NeuroAlign-LDM Inference & 8-Seed Ambiguity Estimation (u_img)**
> - **Input:** Clean EEG epoch X in R^63×200, fine-tuned BrainCLIP f_eeg, EarlyLayoutMLP + PCA^-1, FlowPrior v_theta, frozen SD 1.5 + IP-Adapter, S=8 seeds
> - **Output:** Reconstructed image set {I_1..I_S}, semantic ambiguity score u_img, flow spread u_flow, spatial variance heatmap V(H,W)
> 1. Late Semantic Stream (0–600 ms): Compute normalized Brain-CLIP embedding c_eeg ← f_eeg(X[:, 40:160]) in S^1023.
> 2. Sample K = 8 Gaussian priors x_0^(k) ~ N(0, I_1024) and integrate 15-step norm-rescaled CFG Euler ODE (Equation (12)) with w_prior=1.5 to obtain z_1^(k) = z_1^ODE/s_coord.
> 3. Compute trajectory dispersion u_flow ← 1 - (1/K) sum_k (c_hat_k^T c_bar), and spherical-mean raw prior condition c_prior ← ||c_bar||^-1 c_bar * mean(||z_1^(k)||_2).
> 4. Early Layout Stream ([50, 250] ms, 17 posterior ch): Predict z_lay ← PCA_256^-1(MLP(X_vis17, 50:90)) and bilinearly upsample to z_64 in R^4×64×64.
> 5. If t_init < 1.0 (deployed 0.85), initialize noisy latent z_t_0 ← sqrt(alpha_bar_t_0) z_64 + sqrt(1 - alpha_bar_t_0) eps_s via DDIM scheduler at active step index floor((1 - t_init)*25).
> 6. Run 25-step DDIM denoising (empty text prompt CFG w_sd = 7.0, IP-Adapter scale = 1.0) across S = 8 seeds s in {1000..1007} and decode RGB images I_s.
> 7. Withhold training ViT-H/14; compute 8 OpenAI CLIP ViT-L/14 unit embeddings phi_L(I_s) and return u_img = 1 - (1/S) sum_s phi_L(I_s)^T phi_bar plus pixel-wise variance V(H,W).

$$ \mathrm{BAG}(M) = \frac{M_{\mathrm{real}} - M_{\mathrm{shuffled}}}{M_{\mathrm{oracle}} - M_{\mathrm{shuffled}}} \tag{15} $$

$$ u_{\mathrm{pred}} = \frac{1}{5}\sum_{m=1}^{5}\left(1 - \hat{z}_{m}^{\top}\bar{z}\right), \qquad u_{\mathrm{flow}} = \frac{1}{K}\sum_{k=1}^{K}\left(1 - \hat{c}_{k}^{\top}\bar{c}\right), \qquad u_{\mathrm{img}} = 1 - \frac{1}{S}\sum_{s=1}^{S}\phi_{\mathrm{L}}(\hat{I}_{s})^{\top}\bar{\phi}_{\mathrm{L}} \tag{16} $$

![Figure 25](../../outputs/figures/phase7_sdedit_tinit_sweep.png)
**Figure 25.** **Phase 7 Stage 7.2 SDEdit initiation strength sweep [Validation].** Visual Key: Structural PixCorr/SSIM versus independent ViT-L/14 and Inception-v3 2-way accuracy across t_init in [0.55, 1.00]. Takeaway: Locks t_init = 0.85 as the dual-pathway structural-semantic elbow alongside unconstrained semantic t_init = 1.00.

![Figure 26](../../outputs/figures/phase7_cfg_sweep.png)
**Figure 26.** **Phase 7 Stage 7.3 SD 1.5 Classifier-Free Guidance sweep [Validation].** Visual Key: Independent semantic and pixel fidelity curves across w_sd in {1.5, 3.0, 5.0, 7.0}. Takeaway: Locks w_sd = 7.0 and ip_adapter_scale = 1.0 cleanly prior to opening the locked test set.

Across the 6-way val_sweep_50 attribution ladder (Figure 27), locked NeuroAlign achieved 79.31% OpenAI ViT-L/14 2-way (BAG = 0.604, Wilcoxon p = 1.39×10^-6). Across 400 validation renders (8 seeds; Figure 28, Figure 29), 8-seed u_img achieved failure AUROC = 0.769 (r = -0.431, p = 0.0018), outperforming u_flow (0.676) and u_pred (0.570).

![Figure 27](../../outputs/figures/phase7_val_attribution_grid.png)
**Figure 27.** **Phase 7 Gate E 6-way validation visual attribution grid.** Visual Key: Side-by-side comparison spanning Ground Truth, Early Layout VAE, No-Prior, Locked NeuroAlign, Shuffled/Noise controls, and Oracle CLIP. Takeaway: Visually confirms semantic object recovery strictly on real EEG conditioning versus incoherent shuffled and noise floors.

![Figure 28](../../outputs/figures/phase7_val_ambiguity_maps.png)
**Figure 28.** **Phase 7 8-seed pixel variance ambiguity maps [Validation].** Visual Key: Multi-seed spatial standard deviation heatmaps distinguishing stable object layout from stochastic background hallucination. Takeaway: Confident neural predictions stay visually consistent across seeds, whereas ambiguous trials show high structural divergence.

![Figure 29](../../outputs/figures/phase7_uncertainty_downstream.png)
**Figure 29.** **Phase 7 downstream reconstruction failure calibration [Validation].** Visual Key: ROC curves and scatter correlations comparing u_pred, u_flow, and u_img for detecting bottom-25% validation failures. Takeaway: 8-seed generative spread u_img (AUROC = 0.769) substantially outperforms discriminative u_pred (0.570).

### 5.8 Phase 8: Locked One-Shot 200-Concept Test Protocol

With all parameters frozen and sub-08/test_eeg.npy SHA-256 verified unchanged, Phase 8 ran a single-pass audit: (1) matched k in {1, 4, 16, 80} multi-subject retrieval, held-out sub-10 LOSO transfer, semantic quartile stratification, Posterior-17 masking, gradient saliency, and 16,000-trial Anomaly-AE screening; (2) the 10-rung 200-concept reconstruction ladder with 1,000-bootstrap 95% confidence intervals (Efron & Tibshirani, 1993) and two-sided paired Wilcoxon tests (Wilcoxon, 1945); and (3) 8-seed ambiguity maps, SNR decoupling audits, and 14,540-image anti-memorization checks.

## 6. Comprehensive Results (Pre-Lock Validation vs. Locked Test)

### 6.1 Pre-Lock Validation Ladder (val_sweep_50, N = 50)

**Table 8.** Pre-lock 6-way non-circular validation attribution ladder on sub-08 val_sweep_50 (k=4, N=50).
| Validation Condition (val_sweep_50, N=50) | PixCorr_64 | SSIM | ViT-L/14 2-Way (%) | Inception 2-Way (%) | AlexNet(5) 2-Way (%) | EffNet-B1 Dist |
| --- | --- | --- | --- | --- | --- | --- |
| 1. Early Layout VAE Only | 0.3339 | 0.4626 | 51.22 | 50.61 | 54.94 | 1.0002 |
| 2. Raw Brain-CLIP Direct (No Prior) | 0.0293 | 0.2240 | 61.22 | 55.39 | 79.84 | 0.9555 |
| 3. Locked NeuroAlign (val_sweep_50) | 0.0700 | 0.2692 | 79.31 | 62.57 | 85.80 | 0.9056 |
| 4. Shuffled EEG Control | 0.0071 | 0.2427 | 50.45 | 50.08 | 51.06 | 0.9848 |
| 5. Noise EEG Control | -0.0621 | 0.4071 | 48.53 | 46.04 | 51.55 | 0.9972 |
| 6. Oracle OpenCLIP ViT-H/14 Bound | 0.2131 | 0.2742 | 98.24 | 97.63 | 99.59 | 0.4962 |

### 6.2 Locked One-Shot 200-Concept Test Retrieval & Biological Specificity

As summarized in Table 9 and Figure 30, locked 200-way test retrieval scales consistently from single-trial k=1 through full k=80 repetition averages (sub-08: 10.70% → 23.80% → 38.60% → 44.50% via the 5-seed ensemble, 89.0× chance and >3.2× the 13.80% NICE test reference (Song et al., 2024)). The single fine-tuned 10-subject model reaches 42.00% Top-1 (76.00% Top-5, 97.38% 2-way). On held-out LOSO sub-10, zero-shot identity achieves 7.00% (k=4) and 13.00% (k=80), while spatiotemporal calibration (K=200) reaches 16.50% Top-1 (44.50% Top-5).

**Table 9.** Zero-shot 200-concept locked test retrieval scaling across repetition averages k in {1, 4, 16, 80} (N = 200 concepts).
| Rep Count (k) | 10-Sub Ens Mean | sub-08 Ridge-63 | sub-08 Pilot (1-Sub) | sub-08 Fine-Tuned | sub-08 5-Seed Ens | sub-08 FT Top-5 / 2-Way |
| --- | --- | --- | --- | --- | --- | --- |
| k=1 | 8.23% | 1.00% | 6.00% | 12.00% | 10.70% | 32.50% / 89.02% |
| k=4 | 18.35% | 2.00% | 22.00% | 27.00% | 23.80% | 55.50% / 94.56% |
| k=16 | 27.79% | 4.00% | 28.00% | 42.00% | 38.60% | 69.00% / 96.82% |
| k=80 | 31.80% | 5.00% | 35.00% | 42.00% | 44.50% | 76.00% / 97.38% |

![Figure 30](../../outputs/figures/phase8_test_rep_sweep.png)
**Figure 30.** **Locked test 200-way retrieval scaling across k in {1, 4, 16, 80}.** Visual Key: Multi-model retrieval curves with 95% bootstrap confidence intervals plotted against the 13.80% NICE ICLR 2024 benchmark. Takeaway: The deployed 5-seed ensemble reaches 44.50% Top-1 at k=80 (89× chance), more than tripling the published NICE baseline.

Biological test audits confirm genuine occipital cortex grounding (Figure 31): test gradient saliency yields a Posterior-17 to Frontal-6 ratio of 3.33×; masking inference strictly to 17 visual channels preserves 32.50% Top-1 / 65.00% Top-5 at k=80; and Anomaly-AE flags 2.59% (414/16,000) single trials without altering aggregate k=80 or k=1 accuracy (42.00% vs. 42.00%; 11.50% vs. 11.50%). Semantic distance stratification (Figure 32) yields Spearman rho_top1 = -0.063 (N = 200, p = 0.3742) on retrieval (Q1: 54.00% vs. Q4: 44.00%) and rho_cos = -0.330 (N = 200, p = 1.85×10^-6) on ViT-L/14 cosine (2-way: 89.92% Q1 vs. 74.43% Q4), proving non-trivial generalization even to semantically remote holdout objects.

![Figure 31](../../outputs/figures/phase8_test_scalp_saliency.png)
**Figure 31.** **Locked test scalp gradient saliency topography on sub-08.** Visual Key: Channel-wise normalized gradient saliency across all 63 sensors mapped atop standard_1005 scalp coordinates. Takeaway: Posterior-17 occipito-parietal electrodes carry 3.33× stronger attribution than frontal eye-blink sensors.

![Figure 32](../../outputs/figures/phase8_test_semantic_distance.png)
**Figure 32.** **Locked test accuracy across Q1–Q4 semantic distance quartiles.** Visual Key: Retrieval Top-1 and ViT-L/14 reconstruction accuracy binned from nearest (Q1) to farthest (Q4) unseen test concepts. Takeaway: Farthest unseen objects (Q4) still maintain 44.00% Top-1 retrieval (rho = -0.063, p = 0.374) and 74.43% ViT-L/14 2-way accuracy.

### 6.3 Master 10-Rung Causal Reconstruction Ladder (N = 200 Locked Test)

**Table 10.** Master 10-rung progressive ablation and honesty control ladder on locked test concepts (N = 200; OpenCLIP ViT-H/14 strictly withheld).
| Condition (N=200 Unseen Test) | PixCorr_64 | SSIM | ViT-L/14 2-Way [95% CI] | Inc-v3 2-Way | AlexNet(5) 2-Way | EffNet d | ResNet50 d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Early Layout VAE Only | 0.353 | 0.471 | 51.62% [47.6, 55.6] | 50.31% | 55.80% | 1.001 | 0.984 |
| 2. Raw Brain-CLIP Direct (No Prior) | 0.065 | 0.216 | 61.32% [57.1, 65.2] | 57.32% | 81.86% | 0.950 | 0.923 |
| 3. Phase 4 Pilot (1-Sub) + Flow Prior | 0.103 | 0.289 | 80.19% [76.6, 83.5] | 65.66% | 88.85% | 0.894 | 0.808 |
| 4. Phase 5 Unified (10-Sub) + Flow Prior | 0.127 | 0.291 | 80.63% [77.4, 83.8] | 69.59% | 92.34% | 0.871 | 0.798 |
| 5. NeuroAlign Semantic (t=1.00, k=80) | 0.131 | 0.293 | 80.34% [77.1, 83.6] | 68.26% | 92.26% | 0.875 | 0.792 |
| 6. NeuroAlign Dual SDEdit (t=0.85, k=80) | 0.179 | 0.323 | 80.54% [77.3, 83.8] | 66.67% | 92.31% | 0.878 | 0.798 |
| 7. NeuroAlign Matched k=4 (t=1.00) | 0.130 | 0.285 | 72.76% [68.5, 76.9] | 63.32% | 87.13% | 0.902 | 0.847 |
| 8. Shuffled EEG Control (Derangement) | 0.051 | 0.254 | 49.41% [45.2, 53.8] | 49.02% | 47.43% | 0.992 | 0.970 |
| 9. Gaussian Noise EEG Control | -0.076 | 0.408 | 51.35% [47.2, 55.7] | 51.41% | 51.74% | 0.986 | 0.961 |
| 10. Oracle OpenAI/CLIP Upper Bound | 0.189 | 0.281 | 99.87% [99.7, 100.0] | 98.32% | 99.06% | 0.495 | 0.382 |

Table 10 alongside Figure 33 and Figure 34 establish rigorous causal attribution: omitting the Flow Prior drops ViT-L/14 2-way from 80.34% to 61.32% (p = 1.82×10^-19), while Shuffled and Noise controls drop strictly to 49.41% and 51.35% chance. Brain-Attributable Gain reaches BAG = 0.613 on ViT-L/14 2-way (two-sided paired Wilcoxon N = 200, p = 7.83×10^-28 vs. Shuffled; p = 1.83×10^-28 vs. Noise), 0.868 on AlexNet(5) (p = 1.26×10^-31), and 0.390 on Inception-v3 (p = 1.19×10^-20). Adding Early Layout SDEdit (t_init = 0.85) lifts PixCorr_64 significantly from 0.1308 to 0.1790 (BAG = 0.925, Wilcoxon p = 2.72×10^-7 vs. t=1.00) and SSIM from 0.2934 to 0.3232 (p = 2.37×10^-15) while keeping 80.54% ViT-L/14 2-way.

![Figure 33](../../outputs/figures/phase8_test_hero_grid.png)
**Figure 33.** **Locked test reconstruction comparisons across representative unseen concepts.** Visual Key: Ground Truth, Early Layout, No-Prior, NeuroAlign Semantic & Dual SDEdit, Shuffled/Noise controls, and Oracle upper bound. Takeaway: Dual SDEdit combines semantic object identity from Late Brain-CLIP + Flow Prior with spatial composition from Early Layout EEG.

![Figure 34](../../outputs/figures/phase8_test_bag_summary.png)
**Figure 34.** **Locked test Brain-Attributable Gain (BAG) and 95% confidence intervals.** Visual Key: Normalized neural attribution fraction (Shuffled = 0.0, Oracle = 1.0) across all non-circular low- and high-level vision judges. Takeaway: Proves statistically robust brain-driven signal across every independent backbone (BAG 0.613 semantic, 0.925 PixCorr_64, p <= 10^-7).

Uncertainty and novelty audits (Figure 35, Figure 36, Figure 37) show that 8-seed image spread u_img (N = 40) strongly anticipates weak reconstructions (Spearman r = -0.628, p = 1.43×10^-5, AUROC = 0.810), and u_flow (N = 200) achieves AUROC = 0.757 (Spearman r = -0.437, p = 9.43×10^-11), yet split-half trial SNR does not predict u_flow (r = 0.003, p = 0.971). Across 14,540 training images, only 11/200 test generations exceeded 0.75 nearest-train PixCorr.

![Figure 35](../../outputs/figures/phase8_test_ambiguity_maps.png)
**Figure 35.** **Locked test 8-seed pixel variance ambiguity heatmaps.** Visual Key: Paired reconstructions and spatial dispersion maps contrast confident decodes against high-ambiguity candidates. Takeaway: Visualizes diffusion stochasticity per pixel so reviewers separate grounded contours from generative texture fill-in.

![Figure 36](../../outputs/figures/phase8_test_uncertainty_snr.png)
**Figure 36.** **Locked test failure detection AUROC and EEG SNR decoupling.** Visual Key: ROC curves for u_pred, u_flow, and u_img alongside u_flow scatter against split-half EEG reliability. Takeaway: Generative spread (AUROC = 0.810) reliably catches bad generations while remaining orthogonal to raw sensor SNR (r = 0.003).

![Figure 37](../../outputs/figures/phase8_test_memorization_check.png)
**Figure 37.** **Locked test anti-memorization audit against 14,540 training photos.** Visual Key: Compares test reconstructions against true unseen stimuli and closest-pixel/closest-CLIP training exemplars. Takeaway: Only 11/200 generations exceed 0.75 PixCorr to nearest training neighbors (mean true PixCorr 0.1308 vs. 0.5132 NN), confirming novel composition.

## 7. Four Empirical Design Laws and Honest Limitations

### 7.1 Four Empirical Design Laws from Negative Findings

Rather than burying negative ablations, we formalize four generalizable engineering design laws uncovered during validation and verified on locked test data:

- **Law I — The MVNN Repeatability Paradox.** Unwhitened scalp EEG artificially inflates Spearman-Brown split-half correlation (r_SB = 0.7507 vs. 0.3917 under MVNN) because skull volume conduction smears correlated noise spatially across sensors. Optimizing preprocessing blindly for raw waveform repeatability degrades semantic decoding: training-only MVNN doubles linear Probe B k=80 Top-5 retrieval (7.00% → 14.00%) and raises val CV Top-1 (0.78% → 1.20%).
- **Law II — The Waveform-vs-Semantics Denoising Trap.** Although Noise2Noise 1D-Conv DAE improves held-out EEG MSE SNR by +3.01 dB over raw epochs (and +2.95 dB over PCA-32), MSE regression toward repetition averages acts as an aggressive low-pass temporal smoother that erases discriminative phase/high-frequency ERP cues, crashing k=1 Brain-CLIP validation Top-1 from 10.83% to 2.13% (-8.70 pp). Self-supervised waveform denoising must always be audited directly on downstream contrastive retrieval.
- **Law III — LOSO Small-Sample Covariance Instability (K >= 50 Floor).** Fitting a full 63×63 Ledoit-Wolf noise covariance whitener (Ledoit & Wolf, 2004) on K = 20 calibrating single trials introduces finite-sample estimation variance that pulls held-out sub-10 LOSO Top-1 below uncalibrated zero-shot transfer (7.36% vs. 10.75% [Validation]; 6.00% vs. 8.50% [Locked Test k=4]). Reliable per-subject adapter calibration therefore requires K >= 50 trials (reaching 10.58% at K=50 and 12.88% / 16.50% at K=200).
- **Law IV — Discriminative Ensemble Confidence vs. Generative Seed Dispersion.** Five-seed contrastive bootstrap disagreement (u_pred) plateaus near random guess (AUROC = 0.512 val / 0.579 test, p = 0.260) because bootstrapped classifiers align along correlated subspaces. Conversely, generative ambiguity metrics u_flow (AUROC = 0.757, p = 9.43×10^-11) and 8-seed image spread u_img (AUROC = 0.810, p = 1.43×10^-5) diagnose semantic drift accurately while decoupling from EEG trial SNR (r = 0.003, p = 0.971).

### 7.2 Physical, Statistical, and Pretraining Limitations

Four additional constraints delimit practical interpretation: (1) Repetition Averaging Dependence — single-trial k=1 Top-1 (12.00% FT) trails k=80 averages (42.00% FT / 44.50% Ens), reflecting low single-trial evoked SNR; (2) Skull Spatial Resolution Ceiling — Dual SDEdit PixCorr_64 = 0.1790 and SSIM = 0.3232 remain fundamentally coarser than invasive grids or 7T fMRI due to skull attenuation; (3) Cone Anisotropy & Hallucination — OpenAI ViT-L/14 raw cosine exhibits narrow background cone bias under unconditioned Gaussian noise (making paired 2-way accuracy 80.54% vs. 51.35% essential alongside 8-seed ambiguity maps); and (4) Offline Evaluation Substitution & Shared Priors — offline torch.hub restrictions required replacing SwAV weights (Caron et al., 2020) cleanly with torchvision ResNet50_ImageNetV2 (He et al., 2016), while internet-scale pretraining overlap across OpenCLIP and SD 1.5 explains why transparent near-copy auditing (11/200 > 0.75 PixCorr) remains indispensable.

## 8. Applications, Neuro-Ethics, and Cognitive Privacy

Validated scientific uses fall into three immediate pillars: (i) Millisecond Visual Neuroscience Assays probing feedforward V1 contour buildup (50–250 ms) versus ventral object emergence (>150 ms) without MRI infrastructure; (ii) Standardized Hallucination Auditing establishing BAG, deranged-label controls, and non-circular backbone batteries as a reusable stress test for neural generative models; and (iii) Educational Outreach via zero-server offline evaluation dashboards and interactive RSVP cognitive demos.

Clinically, assistive communication or post-stroke cortical visual screening remains premature until passive-viewing encoders generalize to covert mental imagery and low-density wearable caps. Because continuous scalp EEG encodes unique biometric traits and private attentional fluctuations, responsible deployment requires explicit informed consent, strictly local on-device execution (demonstrated comfortably within a 3.93 GB memory envelope), zero unconsented cloud transmission of raw neural time series, and verifiable cryptographic right-to-delete data governance.

## 9. Future Work

Four concrete extensions emerge from our findings: (1) testing privileged THINGS-fMRI voxel teacher distillation (src/models/fmri_teacher.py) to sharpen early spatial latents without requiring MRI at inference; (2) shrinking few-shot K=20 target noise covariances dynamically toward a pooled 9-subject MVNN prior to prevent small-sample covariance instability; (3) replacing hard [50, 250] ms and [0, 600] ms window boundaries with learnable sparse temporal attention gates; and (4) conducting blinded human 2-alternative forced-choice perceptual psychophysics alongside closed-loop imagery paradigms.

## 10. Conclusion

NeuroAlign-LDM demonstrates that rigorous biological auditing, zero-leakage raw EEG preprocessing, and strictly non-circular generative evaluation can coexist cleanly inside a reproducible, memory-frugal workflow (peak 3.93 GB VRAM). Pairing cortical visual dynamics ([50, 250] ms spatial layout and [0, 600] ms Brain-CLIP semantics) with a noise-regularized Rectified Flow Prior achieves 44.50% unseen 200-way test retrieval (89× chance), 80.54% non-circular ViT-L/14 reconstruction accuracy (BAG = 0.613, p = 7.83×10^-28; PixCorr_64 BAG = 0.925, p = 2.72×10^-7), 3.33× posterior cortical grounding, and calibrated failure detection (AUROC = 0.810).

## CRediT Author Contributions

- **Kush Bhattacharya (First & Corresponding Author):** Conceptualization, Methodology, Software Architecture (Phases 1–8), Preprocessing & MVNN Engineering, Rectified Flow Prior & Dual-Pathway LDM Implementation, Statistical Validation, Visualization, and Writing — Original Draft & Review/Editing.
- **Srivalli Peripyde (Co-Author):** Experimental Validation, Biological & Neuroethics Analysis, Literature Positioning, Manuscript Review & Editing, and Reproducibility Auditing.

## Suggested Citation

**APA:** Bhattacharya, K., & Peripyde, S. (2026). NeuroAlign-LDM: Decoding Unseen Visual Concepts from 63-Channel Scalp EEG with Causal Controls and Calibrated Uncertainty. Working Paper / Preprint (November 2026).

```bibtex
@misc{bhattacharya2026neuroalign,
  author       = {Bhattacharya, Kush and Peripyde, Srivalli},
  title        = {NeuroAlign-LDM: Decoding Unseen Visual Concepts from 63-Channel Scalp EEG with Causal Controls and Calibrated Uncertainty},
  year         = {2026},
  month        = {November},
  note         = {Working Paper, Preprint. Version 2.0},
}
```

## References

[1] Gifford, Alessandro T. and Dwivedi, Kshitij and Roig, Gemma and Cichy, Radoslaw M. (2022). A large and rich EEG dataset for modeling human visual object recognition. NeuroImage.
[2] Hebart, Martin N. and Dickter, Adam H. and Kidder, Alexis and Kwok, Wan Y. and Corriveau, Anna and Van Wicklin, Caitlin and Baker, Chris I. (2019). THINGS: A database of 1,854 object concepts and more than 26,000 naturalistic object images. PLOS ONE, 14(10), e0223792.
[3] Guggenmos, Matthias and Sterzer, Philipp and Cichy, Radoslaw M. (2018). Multivariate pattern analysis for MEG: A comparison of dissimilarity measures. NeuroImage, 173, 434–447.
[4] Ledoit, Olivier and Wolf, Michael (2004). A well-conditioned estimator for large-dimensional covariance matrices. Journal of Multivariate Analysis, 88(2), 365–411.
[5] Hyvärinen, Aapo and Oja, Erkki (2000). Independent component analysis: Algorithms and applications. Neural Networks, 13(4–5), 411–430.
[6] Gramfort, Alexandre and Luessi, Martin and Larson, Eric and Engemann, Denis A. and Strohmeier, Daniel and Brodbeck, Christian and Goj, Roman and Jas, Mainak and Brooks, Teon and Parkkonen, Lauri and Hämäläinen, Matti S. (2013). MEG and EEG data analysis with MNE-Python. Frontiers in Neuroscience, 7, 267.
[7] Lehmann, Dietrich and Skrandies, Wolfgang (1980). Reference-free identification of components of checkerboard-evoked multichannel potential fields. Electroencephalography and Clinical Neurophysiology, 48(6), 609–621.
[8] Kriegeskorte, Nikolaus and Mur, Marieke and Bandettini, Peter A. (2008). Representational similarity analysis –- connecting the branches of systems neuroscience. Frontiers in Systems Neuroscience, 2, 4.
[9] Luck, Steven J. (2014). An Introduction to the Event-Related Potential Technique. MIT Press (2nd ed.).
[10] Song, Yonghao and Liu, Bingchuan and Li, Xiang and Shi, Nanlin and Wang, Yijun and Gao, Xiaorong (2024). Decoding natural images from EEG for object recognition. International Conference on Learning Representations (ICLR).
[11] Li, Dongyang and Wei, Chen and Li, Shiying and Zou, Jiachen and Liu, Quanying (2024). Visual decoding and reconstruction via EEG embeddings with guided diffusion. Advances in Neural Information Processing Systems (NeurIPS).
[12] Scotti, Paul S. and Banerjee, Atmadeep and Goode, Jimmie and Shabalin, Stepan and Nguyen, Alex and Cohen, Ethan and Dempster, Aidan J. and Verlinde, Nathalie and Yundler, Elad and Weisberg, David and Norman, Kenneth A. and Abraham, Tanishq Mathew (2023). Reconstructing the Mind's Eye: fMRI-to-image with contrastive learning and diffusion priors. Advances in Neural Information Processing Systems (NeurIPS).
[13] Scotti, Paul S. and Tripathy, Mihir and Torrico Villanueva, Cesar K. and Kneeland, Reese and Chen, Tong and Narang, Ashutosh and Santhirasegaran, Charan and Xu, Jonathan and Naselaris, Thomas and Norman, Kenneth A. and Abraham, Tanishq Mathew (2024). MindEye2: Shared-subject models enable fMRI-to-image with 1 hour of data. International Conference on Machine Learning (ICML).
[14] Takagi, Yu and Nishimoto, Shinji (2023). High-resolution image reconstruction with latent diffusion models from human brain activity. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
[15] Ozcelik, Furkan and VanRullen, Rufin (2023). Natural scene reconstruction from fMRI signals using generative latent diffusion. Scientific Reports, 13, 15666.
[16] Bai, Yunpeng and Wang, Xintao and Cao, Yanpei and Ge, Yixiao and Yuan, Chun and Shan, Ying (2023). DreamDiffusion: Generating high-quality images from brain EEG signals. arXiv:2306.16934.
[17] Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya (2021). Learning transferable visual models from natural language supervision. International Conference on Machine Learning (ICML).
[18] Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia (2023). Reproducible scaling laws for contrastive language-image learning. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
[19] van den Oord, Aaron and Li, Yazhe and Vinyals, Oriol (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748.
[20] Wang, Tongzhou and Isola, Phillip (2020). Understanding contrastive representation learning through alignment and uniformity on the hypersphere. International Conference on Machine Learning (ICML).
[21] Lehtinen, Jaakko and Munkberg, Jacob and Hasselgren, Jon and Laine, Samuli and Karras, Tero and Aittala, Miika and Aila, Timo (2018). Noise2Noise: Learning image restoration without clean data. International Conference on Machine Learning (ICML).
[22] Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron (2018). FiLM: Visual reasoning with a general conditioning layer. AAAI Conference on Artificial Intelligence.
[23] Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Łukasz and Polosukhin, Illia (2017). Attention is all you need. Advances in Neural Information Processing Systems (NeurIPS).
[24] Loshchilov, Ilya and Hutter, Frank (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR).
[25] Rombach, Robin and Blattmann, Andreas and Lorenz, Dominik and Esser, Patrick and Ommer, Björn (2022). High-resolution image synthesis with latent diffusion models. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
[26] Ye, Hu and Zhang, Jun and Liu, Sibo and Han, Xiao and Yang, Wei (2023). IP-Adapter: Text compatible image prompt adapter for text-to-image diffusion models. arXiv:2308.06721.
[27] Liu, Xingchao and Gong, Chengyue and Liu, Qiang (2023). Flow straight and fast: Learning to generate and transfer data with Rectified Flow. International Conference on Learning Representations (ICLR).
[28] Lipman, Yaron and Chen, Ricky T. Q. and Ben-Hamu, Heli and Nickel, Maximilian and Le, Matt (2023). Flow matching for generative modeling. International Conference on Learning Representations (ICLR).
[29] Meng, Chenlin and He, Yutong and Song, Yang and Song, Jiaming and Wu, Jiajun and Zhu, Jun-Yan and Ermon, Stefano (2022). SDEdit: Guided image synthesis and editing with stochastic differential equations. International Conference on Learning Representations (ICLR).
[30] Song, Jiaming and Meng, Chenlin and Ermon, Stefano (2021). Denoising diffusion implicit models. International Conference on Learning Representations (ICLR).
[31] Ho, Jonathan and Salimans, Tim (2022). Classifier-free diffusion guidance. NeurIPS Workshop on Deep Generative Models and Downstream Applications (arXiv:2207.12598).
[32] Kingma, Diederik P. and Welling, Max (2014). Auto-encoding variational Bayes. International Conference on Learning Representations (ICLR).
[33] Higgins, Irina and Matthey, Loic and Pal, Arka and Burgess, Christopher and Glorot, Xavier and Botvinick, Matthew and Mohamed, Shakir and Lerchner, Alexander (2017). beta-VAE: Learning basic visual concepts with a constrained variational framework. International Conference on Learning Representations (ICLR).
[34] Wang, Zhou and Bovik, Alan C. and Sheikh, Hamid R. and Simoncelli, Eero P. (2004). Image quality assessment: From error visibility to structural similarity. IEEE Transactions on Image Processing, 13(4), 600–612.
[35] Krizhevsky, Alex and Sutskever, Ilya and Hinton, Geoffrey E. (2012). ImageNet classification with deep convolutional neural networks. Advances in Neural Information Processing Systems (NeurIPS).
[36] Szegedy, Christian and Vanhoucke, Vincent and Ioffe, Sergey and Shlens, Jon and Wojna, Zbigniew (2016). Rethinking the Inception architecture for computer vision. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
[37] Tan, Mingxing and Le, Quoc V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. International Conference on Machine Learning (ICML).
[38] He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian (2016). Deep residual learning for image recognition. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).
[39] Caron, Mathilde and Misra, Ishan and Mairal, Julien and Goyal, Priya and Bojanowski, Piotr and Joulin, Armand (2020). Unsupervised learning of visual features by contrasting cluster assignments. Advances in Neural Information Processing Systems (NeurIPS).
[40] Heusel, Martin and Ramsauer, Hubert and Unterthiner, Thomas and Nessler, Bernhard and Hochreiter, Sepp (2017). GANs trained by a two time-scale update rule converge to a local Nash equilibrium. Advances in Neural Information Processing Systems (NeurIPS).
[41] Spearman, Charles (1910). Correlation calculated from faulty data. British Journal of Psychology, 3(3), 271–295.
[42] Brown, William (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology, 3(3), 296–322.
[43] Wilcoxon, Frank (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1(6), 80–83.
[44] Schwarz, Gideon (1978). Estimating the dimension of a model. The Annals of Statistics, 6(2), 461–464.
[45] Efron, Bradley and Tibshirani, Robert J. (1993). An Introduction to the Bootstrap. Chapman & Hall / CRC.

## Appendix A: Master Hyperparameter and Architecture Ledger

**Table 11.** Master configuration, trainable parameter counts, and measured peak memory across Phases 1–8.
| Phase / Config File | Verified Hyperparameters & Parameter Counts | Peak VRAM |
| --- | --- | --- |
| Preprocessing (preprocess.yaml) | 1,000→200 Hz, 50/100 Hz notch, 0.1–40 Hz FIR, FastICA 20 (cap 1–3), [-0.2, 0.8] s, MVNN floor 1e-5 | ~1.6 GB/sub |
| Hygiene & Layout (stage_hygiene_layout.yaml) | N2N DAE (94.6k, ep=30), Anomaly AE (96.9k, q99=0.9246), EarlyLayoutMLP (547.2k, [50,250]ms, PCA-256) | 0.19 / 0.81 GB |
| Brain-CLIP (stage_brain_clip.yaml) | 2.53M Conv-Transformer, [40:160] 0–600 ms, all 63 ch, masked InfoNCE + 0.1 cos, ep=40, wd=0.05 | 0.38 GB |
| 10-Sub & Ensemble (stage_multisubject.yaml) | SpatiotemporalAdapter (4,284/sub), Cyclic Latin bs=512, 35 ep + 5 FT ep, 5-Ens (80% concepts) | 2.64 / 0.98 GB |
| Flow Prior (stage_flow_prior.yaml) | 10.92M Res-MLP (d=6, bneck=320), 581,600 pairs, sigma_cond=0.02121, 15 Euler steps, scale=1.4414 | 2.91 GB |
| SD 1.5 Generation (stage_generation_eval.yaml) | runwayml/sd-v1-5 fp16, w_prior=1.5, k=8, raw, t_init=1.00/0.85, w_sd=7.0, ip_scale=1.0, 25 steps | 2.78 / 3.93 GB |

## Appendix B: Complete 10-Subject QC and Per-Subject Locked Test Breakdown

**Table 12.** Per-subject signal hygiene diagnostics and locked test k=80 200-way/2-way retrieval across all 10 THINGS-EEG2 participants.
| Subject | SNR Rank | Val Peak r_SB | Min MVNN Eig | Interp Ch (4 ses) | ICA Rej | Unified k=80 Top-1 | 5-Ens k=80 Top-1 | 5-Ens 2-Way |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sub-01 | 6 | 0.0643 | 18,253.1 | 3 | 6 | 35.0% | 31.5% | 95.91% |
| sub-02 | 8 | 0.0615 | 27,735.2 | 13 | 5 | 28.0% | 30.0% | 96.05% |
| sub-03 | 9 | 0.0553 | 32,678.9 | 16 | 5 | 35.5% | 33.5% | 96.11% |
| sub-04 | 7 | 0.0618 | 24,642.2 | 15 | 8 | 32.0% | 29.0% | 95.73% |
| sub-05 | 5 | 0.0676 | 31,879.8 | 2 | 6 | 25.5% | 24.5% | 95.26% |
| sub-06 | 3 | 0.0697 | 53,585.2 | 8 | 5 | 32.5% | 33.0% | 96.66% |
| sub-07 | 4 | 0.0679 | 25,023.1 | 4 | 6 | 32.5% | 31.0% | 95.38% |
| sub-08 | 1 | 0.0918 | 24,382.2 | 1 | 6 | 43.0% | 44.5% | 97.33% |
| sub-09 | 10 | 0.0511 | 36,967.3 | 9 | 6 | 31.0% | 32.0% | 95.56% |
| sub-10 | 2 | 0.0826 | 28,301.1 | 5 | 6 | 35.0% | 29.0% | 96.71% |

## Appendix C: Extended Causal Attribution (BAG) and Wilcoxon Test Ledger

**Table 13.** Complete non-circular Brain-Attributable Gain (BAG) and two-sided paired Wilcoxon p-values (N = 200 locked test concepts).
| Non-Circular Judge Metric | BAG Sem (t=1.00) | BAG Dual (t=0.85) | p (vs Shuffled) | p (vs Noise) | p (vs No-Prior) | p (Dual vs Sem) |
| --- | --- | --- | --- | --- | --- | --- |
| PixCorr_64 (↑) | 0.578 | 0.925 | 3.04e-05 | 4.42e-21 | 5.84e-08 | 2.72e-07 |
| PixCorr_425 (↑) | 0.581 | 0.922 | 3.21e-05 | 1.06e-20 | 6.01e-09 | 9.00e-07 |
| SSIM (↑) | 1.457 | 2.565 | 1.46e-02 | 3.51e-29 | 3.84e-19 | 2.37e-15 |
| ViT-L/14 Cosine (↑) | 0.239 | 0.238 | 1.40e-24 | 2.98e-06 | 1.16e-22 | 6.04e-01 |
| ViT-L/14 2-Way (↑) | 0.613 | 0.617 | 7.83e-28 | 1.83e-28 | 1.82e-19 | 4.75e-01 |
| Inception-v3 Cosine (↑) | 0.193 | 0.186 | 1.35e-15 | 3.09e-24 | 4.92e-17 | 6.72e-01 |
| Inception-v3 2-Way (↑) | 0.390 | 0.358 | 1.19e-20 | 1.41e-17 | 3.29e-09 | 4.60e-01 |
| AlexNet(2) 2-Way (↑) | 0.826 | 0.810 | 2.50e-29 | 8.09e-27 | 3.11e-07 | 3.00e-01 |
| AlexNet(5) 2-Way (↑) | 0.868 | 0.869 | 1.26e-31 | 1.59e-30 | 1.81e-09 | 4.61e-01 |
| EfficientNet-B1 Dist (↓) | 0.235 | 0.229 | 5.14e-27 | 8.38e-27 | 6.88e-19 | 5.36e-01 |
| ResNet50_V2 Dist (↓) | 0.302 | 0.291 | 5.35e-32 | 2.60e-31 | 1.95e-27 | 3.33e-01 |

## Appendix D: Chronological Engineering Error, Root-Cause, and Resolution Log

**Table 14.** Chronological debugging, bug isolation, and resolution log across Phases 1–8.
| Phase | Observed Bug / Failure Mode | Verified Root-Cause Fix |
| --- | --- | --- |
| Phase 1 | pytest==9.2.0 NodeId INTERNALERROR & IP-Adapter missing preprocessor_config | Pinned pytest==8.3.5; added CLIPImageProcessor() default fallback. |
| Phase 1 | SD-VAE 512×512 bs=32 RAM paging (~30 s) & diffusers batched IP-Adapter repeat bug | Lowered to bs=8 (37× faster); patched prepare_ip_adapter_image_embeds. |
| Phase 3 | Probe A k=80 variance spike & Probe D <100 triplets | Switched Probe A early lock to k=4 SNR match; enforced 50/50 ses-01 split. |
| Phase 4 | Per-item memmap GPU starvation (<=40%) & train_layout missing Path / 4D slice | Added optional RAM preload; fixed Path import & 4D tensor indexing. |
| Phase 5 | Greedy batch sampler subject skew & streaming RAM pressure on sub-09/10 | Implemented O(N) Cyclic Latin sampler; reduced workers 4 → 2 cleanly. |
| Phase 6 | Pure MSE flow norm shrinkage (24.1→17.7) & z_1 parameterization explosion (52.6) | Switched to bounded v_theta, centered InfoNCE/cos losses, spherical avg, 0.85 rescale. |

## Appendix E: Reproducibility Checklist and Unit Test Registry

**Table 15.** Complete automated verification suite guaranteeing split integrity, preprocessing hygiene, and artifact parity.
| Automated Pytest Suite (30 Tests Total) | Verified Scientific & Engineering Invariant |
| --- | --- |
| tests/test_splits.py (3 tests) | Cryptographic zero-concept-overlap across 1,454/200/200 splits & image existence. |
| tests/test_preprocessing.py (4 tests) | Epoch shapes, finite voltage bounds, 63 channel order, and SPD MVNN whiteners. |
| tests/test_dataloader.py (4 tests) | Concept-unique batch sampling, post-averaging standardization, and 63/17-ch shapes. |
| tests/test_multisubject.py (4 tests) | Zero-residual adapter param counts/init, Cyclic Latin balance, and leak-free LOSO K-shot. |
| tests/test_flow_prior.py (3 tests) | Coord scale invertibility, velocity gradients, and CFG conditioning obedience. |
| tests/test_generation.py (2 tests) | Raw/match_target norm consistency and scaled SD-VAE 0.18215 alignment. |
| tests/test_metrics.py (2 tests) | Vectorized 2-way identification math, BAG invariants, and non-circular judge isolation. |
| tests/test_demo_offline.py (1 test) | Offline demo bundle completeness and zero external network requirements. |
| tests/test_valli_demo_bundle.py (4 tests) | Present-final HTML offline bundle size, 512 px trial strips, and SHA-256 lock. |
| tests/test_research_paper.py (3 tests) | Diagram existence, DOCX/PDF typography & zero raw LaTeX tokens, and SHA-256 check. |

## Appendix F: Software Environment, Seeds, and Reproducibility CLI

Environment & Determinism: Python 3.10.0, PyTorch 2.6.0+cu124, diffusers 0.41.0, transformers 5.20.2, mne 1.12.1, scikit-learn 1.7.2. Canonical random seeds are locked identically across runs: data splits seed = 42, 5-seed bootstrap seeds = [42, 43, 44, 45, 46], multi-seed ambiguity base seed = 1000..1007, and test EEG lock sub-08/test_eeg.npy SHA-256 = 0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9.

Full Reproduction CLI Sequence: python -m src.data.make_splits → python -m src.data.cache_targets → python -m src.data.preprocess_subject → python -m src.eval.stage1_audit → python -m src.train.train_hygiene / train_layout / train_brain_clip → python -m src.eval.pilot_full_audit → python -m src.train.train_multisubject / train_loso / train_flow_prior → python -m src.eval.run_phase7_sweep → python -m src.eval.evaluate_test.
