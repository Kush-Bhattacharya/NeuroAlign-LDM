"""Part 1 of the upgraded NeuroAlign-LDM Working Paper: Metadata, Abstract, Sections 1-5.4."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from src.utils.paths import PATHS


def _load(name: str) -> Any:
    return json.loads((PATHS.metrics / name).read_text(encoding="utf-8"))


def build_part1_blocks() -> List[Dict[str, Any]]:
    """Build Banner Metadata, 4-Part Abstract, and Sections 1 through 5.4."""
    p3 = _load("sub-08_phase3_audit.json")
    p4a = _load("sub-08_phase4a_hygiene.json")
    p4b = _load("sub-08_phase4b_layout.json")
    p4c = _load("sub-08_phase4c_brain_clip.json")
    p8l = _load("phase8_test_reconstruction_ladder.json")
    p8r = _load("phase8_test_retrieval_biology.json")
    p8u = _load("phase8_test_uncertainty_memorization.json")
    norm_stats = json.loads((PATHS.targets / "clip_vith14_norm_stats.json").read_text(encoding="utf-8"))
    pilot_audit = json.loads(
        (PATHS.outputs / "pilot_bundle_sub08_phase1_to_4" / "pilot_audit_full.json").read_text(encoding="utf-8")
    )["checks"]

    sc80 = p8r["sub08_rep_comparison"]["k80"]
    bag = p8l["comparisons_and_bag"]
    rungs = p8l["rungs"]
    bio = p8r["biological_audits_sub08"]
    unc = p8u["uncertainty_and_snr"]
    p5_loso = _load("phase5_loso_val.json")

    blocks: List[Dict[str, Any]] = []

    def h1(txt: str, ref_id: str) -> None:
        blocks.append({"type": "h1", "text": txt, "id": ref_id})

    def h2(txt: str, ref_id: str) -> None:
        blocks.append({"type": "h2", "text": txt, "id": ref_id})

    def h3(txt: str, ref_id: str) -> None:
        blocks.append({"type": "h3", "text": txt, "id": ref_id})

    def p(txt: str) -> None:
        blocks.append({"type": "p", "text": txt})

    def bullets(items: List[Dict[str, str]], ref_id: str = "") -> None:
        blocks.append({"type": "bullets", "items": items, "id": ref_id})

    def eq(eq_id: str) -> None:
        blocks.append({"type": "eq", "id": eq_id})

    def fig(path_rel: str, headline: str, visual_key: str, takeaway: str, ref_id: str) -> None:
        blocks.append({
            "type": "fig",
            "id": ref_id,
            "path": path_rel,
            "headline": headline,
            "visual_key": visual_key,
            "takeaway": takeaway,
            "caption": f"{headline} {visual_key} {takeaway}",
        })

    def tbl(
        headers: List[str],
        rows: List[List[str]],
        caption: str,
        ref_id: str,
        bold_rows: List[int] | None = None,
    ) -> None:
        blocks.append({
            "type": "table",
            "id": ref_id,
            "headers": headers,
            "rows": rows,
            "caption": caption,
            "bold_rows": bold_rows or [],
        })

    # ---------------- 4-PART STRUCTURED ABSTRACT ----------------
    blocks.append({
        "type": "abstract",
        "id": "sec_abstract",
        "parts": [
            (
                "Problem.",
                "Reconstructing seen natural images from non-invasive scalp electroencephalography (EEG) requires resolving "
                "microvolt evoked responses buried beneath spontaneous brain oscillations [cite:luck2014erp], spatial smearing across the skull "
                "(volume conduction), ocular blink artifacts, and widespread evaluation circularity where diffusion priors mask weak neural "
                "causality [cite:gifford2022things,song2024nice,li2024atm].",
            ),
            (
                "Dual-Pathway Method.",
                "We introduce NeuroAlign-LDM, an artifact-audited, multi-subject, zero-shot EEG-to-image decoding framework spanning all "
                "10 participants in THINGS-EEG2 (82,160 trials/subject; strictly concept-disjoint 1,454 train / 200 validation / 200 SHA-256-locked "
                "test categories) [cite:gifford2022things,hebart2019things]. Following session-wise training-only Ledoit-Wolf Multivariate Noise "
                "Normalization (MVNN) [cite:guggenmos2018mvnn,ledoit2004well], our pipeline separates cortical visual processing chronologically: "
                "(1) an Early Structural Layout pathway (50–250 ms across 17 posterior channels) predicting PCA-256 Stable Diffusion 1.5 (SD 1.5) "
                "VAE latents (92.62% variance retained) to anchor SDEdit sampling [cite:kingma2014vae,meng2022sdedit,rombach2022ldm]; and "
                "(2) a Late Semantic pathway (0–600 ms across all 63 channels) coupling a compact 2.53M-parameter spatiotemporal Conv-Transformer "
                "(Brain-CLIP) with a 10.92M-parameter noise-regularized Rectified Flow Prior [cite:radford2021clip,cherti2023openclip,liu2023rectified,lipman2023flow] "
                "that restores target cone geometry (norm 22.20 ± 1.15; rank 35.1 -> 65.2) prior to frozen SD 1.5 + IP-Adapter generation [cite:ye2023ipadapter,ho2022cfg].",
            ),
            (
                "Locked Test Results.",
                f"Evaluated strictly once on the locked N = 200 unseen test concepts [cite:efron1993bootstrap,wilcoxon1945individual], NeuroAlign-LDM achieves "
                f"{sc80['ensemble_5seed']['200way_top1']['mean']:.2f}% 200-way Top-1 zero-shot retrieval via a 5-seed ensemble (89.0× chance = 0.50%; >3× the 13.80% "
                f"NICE baseline [cite:song2024nice]) and {rungs['neuroalign_dual_sdedit']['clip_vitl14_2way']['mean']:.2f}% two-way identification on withheld OpenAI CLIP ViT-L/14 "
                f"(Shuffled EEG control 49.41%, Brain-Attributable Gain BAG = {bag['clip_vitl14_2way']['bag_locked_vs_shuffled']:.3f}, Wilcoxon p = 7.83×10^{{-28}}). "
                f"Dual-pathway SDEdit initialization (t_{{init}} = 0.85) increases spatial PixCorr_{{64}} by +37% from {rungs['neuroalign_locked_semantic']['pixcorr_64']['mean']:.4f} "
                f"to {rungs['neuroalign_dual_sdedit']['pixcorr_64']['mean']:.4f} (BAG = {bag['pixcorr_64']['bag_dual_vs_shuffled']:.3f}, p = 2.72×10^{{-7}}). Eight-seed image "
                f"dispersion u_{{img}} flags bottom-quartile failures at AUROC = {unc['u_img_clip_40']['bottom25_failure_auroc']:.3f}, while test gradient saliency confirms "
                f"{bio['posterior_to_frontal_ratio']:.2f}× occipito-parietal specificity.",
            ),
            (
                "Rigor & Negative Findings.",
                f"We codify four empirical design laws from systematic failure analyses: unwhitened EEG inflates split-half reliability while halving linear semantic rank; "
                f"learned Noise2Noise waveform denoising (+{p4a['noise2noise_dae']['snr_gain_over_noisy_db']:.2f} dB SNR [cite:lehtinen2018noise2noise]) crashes k=1 retrieval from "
                f"10.83% to 2.13% (-8.70 pp); few-shot MVNN overfits below K = 50 trials; and generative flow/image spread decouples from raw sensor SNR (r = {unc['u_flow_200']['r_vs_snr_splithalf']:.3f}, p = 0.971). "
                f"The complete end-to-end training and evaluation suite operates reproducibly within a 3.93 GB peak GPU envelope.",
            ),
        ],
    })

    # ---------------- SECTION 1: INTRODUCTION ----------------
    h1("1. Introduction and Scientific Motivation", "sec_intro")
    h2("1.1 Core Scientific Question and Three Interlocking Objectives", "sec_intro_q")
    p(
        "The central question driving this investigation is straightforward yet methodologically unforgiving: can non-invasive "
        "63-channel scalp EEG recorded while human observers view rapid natural photographs be mapped reliably into the semantic "
        "and spatial conditioning spaces of a frozen latent diffusion model to reconstruct what was seen, and how much of each "
        "generated image actually originates from the brain rather than the generative prior itself [cite:rombach2022ldm,takagi2023high]? "
        "Answering this question requires separating true cortical information from high-realism hallucinations painted by modern diffusion backbones."
    )
    p(
        "To resolve that ambiguity, NeuroAlign-LDM pursues three interlocking objectives: (1) Zero-Shot Neural Concept Decoding "
        "— identifying unseen object categories (200-way chance = 0.50%, 50-way chance = 2.00%, 2-way chance = 50.00%) strictly "
        "from EEG trials without retraining on test concepts; (2) Coarse-to-Fine Dual-Pathway Image Reconstruction — routing early "
        "posterior layout signals and late semantic representations into frozen Stable Diffusion 1.5 (SD 1.5) + IP-Adapter [cite:ye2023ipadapter] under "
        "an empty text prompt; and (3) Non-Circular Causal Auditing and Uncertainty Calibration — scoring outputs solely with "
        "vision backbones withheld from training targets, quantifying causal attribution via Brain-Attributable Gain (BAG) against "
        "deranged-label shuffled and variance-matched Gaussian noise EEG controls, and separating epistemic model disagreement from diffusion stochasticity."
    )

    h2("1.2 Scientific Impact and Chronological Design Evolution", "sec_intro_evo")
    p(
        "While ultra-high-field 7-Tesla functional magnetic resonance imaging (fMRI) achieves millimeter spatial localization [cite:scotti2023mindeye,ozcelik2023braindiffuser], "
        "slow blood-oxygen-level-dependent (BOLD) responses blur neural events over 1–2 seconds and confine experiments to "
        "multimillion-dollar hospital scanners. Scalp EEG captures cortical post-synaptic dynamics at 1 ms temporal resolution "
        "(downsampled to 200 Hz) using portable caps [cite:gifford2022things]. Rather than executing an initial lightweight prototype uncritically, "
        "our engineering trajectory underwent systematic methodological upgrades triggered by leakage audits, geometry diagnostics, "
        "and empirical validation failures, summarized chronologically in [ref:tab_evo]."
    )
    tbl(
        ["Design Dimension", "Initial 3-Day Proposal", "Executed 8-Phase System", "Trigger & Engineering Justification"],
        [
            ["EEG Input Source", "Pre-packaged 100 Hz tensors", "Raw 1,000 Hz -> 200 Hz preprocessed from scratch (sub-01..10)", "Guarantees zero val/test MVNN leakage; preserves pre_ica blinks."],
            ["Concept Splits", "150 validation concepts; 1,654 train", "1,454 train / 200 val / 200 test (0% concept overlap)", "Strict 200-way unseen parity across val and locked SHA-256 test."],
            ["Semantic Target", "CLIP ViT-B/32 (512-d) + mapper", f"OpenCLIP ViT-H/14 (1,024-d, mean norm {norm_stats['mean']:.2f})", "Matches IP-Adapter SD 1.5 directly with zero projection mismatch."],
            ["Generative Bridge", "Direct contrastive cosine projection", "10.92M noise-calibrated Rectified Flow Prior (15-step ODE)", "Restores effective rank (35.1 -> 65.2) and ~22.2 norm cone geometry."],
            ["Hygiene Inference", "Pass denoised EEG to Brain-CLIP", "Anomaly AE diagnostic only; N2N DAE excluded from Brain-CLIP", "Check G proved DAE hurts k=1 Top-1 (10.83% -> 2.13% [Val])."],
            ["Evaluation Suite", "CLIP cosine & pixel metrics only", "8 independent metrics + Shuffled/Noise/Oracle controls + BAG", "Eliminates circularity against OpenCLIP ViT-H/14 training target."],
        ],
        caption="Comparison between the initial exploratory proposal and the audited 8-phase NeuroAlign-LDM architecture.",
        ref_id="tab_evo",
    )

    h2("1.3 Explicit Scope and Non-Claims", "sec_intro_scope")
    p(
        "NeuroAlign-LDM is strictly a passive visual-stimulus decoding study built on controlled 5 Hz Rapid Serial Visual Presentation (RSVP) "
        "photographs viewed by attentive neurotypical adults [cite:gifford2022things]. It does not claim covert thought reading, unconstrained "
        "mental imagery decoding, single-shot reconstruction parity without repetition averaging, or clinical readiness without prospective patient trials."
    )

    h2("1.4 Summary of Contributions", "sec_contrib")
    bullets([
        ("Leak-Proof Raw EEG & Biological Assay.", "We re-process all 10 THINGS-EEG2 participants directly from 1,000 Hz raw voltage streams using session-wise training-only Ledoit-Wolf MVNN [cite:guggenmos2018mvnn,ledoit2004well] and cryptographic SHA-256 test-set locking ([ref:sec_p2], [ref:tab_prep], [ref:fig_prep]), doubling linear test Top-5 retrieval while verifying zero pre-stimulus leakage ([ref:sec_p3], [ref:tab_probes])."),
        ("Biologically Grounded Dual-Pathway Architecture.", "Exploiting early retinotopic ([50, 250] ms) vs. late ventral ([0, 600] ms) cortical latencies ([ref:sec_neuro], [ref:fig_cascade]), we couple an EarlyLayoutMLP spatial SDEdit anchor with a 2.53M-parameter Brain-CLIP encoder and an O(N) Cyclic Latin subject-balanced sampler ([ref:alg_latin], [ref:fig_master_arch]), lifting sub-08 zero-shot retrieval to 44.50% ([ref:tab_test_ret])."),
        ("Noise-Regularized Rectified Flow Manifold Bridge.", "We diagnose contrastive rank compression (35.1 vs. 239.0 target rank) and 22× norm collapse, resolving both via a 10.92M-parameter velocity-parameterized Rectified Flow Prior with empirically calibrated conditioning noise (sigma_{cond} = 0.02121; [ref:sec_p6], [ref:fig_p6norm]), raising non-circular ViT-L/14 2-way accuracy by +19.0 pp."),
        ("Non-Circular Causal Attribution & Calibrated Uncertainty.", "Withholding training target OpenCLIP ViT-H/14 completely, we evaluate all conditions across 8 independent perceptual metrics, Shuffled/Noise/Oracle baselines, and Brain-Attributable Gain ([ref:alg_infer], [ref:tab_test_ladder]), establishing BAG = 0.613 (semantic, p = 7.83×10^{-28}), BAG = 0.925 (PixCorr_{64}), and failure AUROC = 0.810 via 8-seed image dispersion."),
        ("Four Empirical Design Laws & Reproducible Artifacts.", "We elevate negative findings—MVNN reliability inflation, Noise2Noise semantic erasure (-8.70 pp), K=20 covariance overfitting, and SNR-decoupled uncertainty—into four actionable design laws ([ref:sec_four_laws]) backed by 30 automated unit tests and full SHA-256 reproducibility ([ref:sec_app_e])."),
    ], ref_id="sec_contrib_list")

    # ---------------- SECTION 2: RELATED WORK ----------------
    h1("2. Related Work and Methodological Positioning", "sec_related")
    h2("2.1 Natural Image Retrieval and Reconstruction from Scalp EEG", "sec_rel_eeg")
    p(
        "The release of the THINGS-EEG2 dataset [cite:gifford2022things,hebart2019things] catalyzed zero-shot visual decoding benchmarks "
        "by expanding category diversity to 1,854 natural concepts under a shared 200-way unseen test protocol. "
        "[citet:song2024nice] introduced NICE-EEG, demonstrating that self-supervised graph/spatial attention aligns EEG features to CLIP "
        "representations at 13.80% 200-way Top-1 accuracy (sub-08). Subsequent work such as ATM [cite:li2024atm] and DreamDiffusion [cite:bai2023dreamdiffusion] "
        "coupled temporal transformers or masked autoencoders with diffusion backbones [cite:rombach2022ldm] to synthesize natural photographs. "
        "However, standard EEG-diffusion pipelines typically optimize either a single semantic pathway across full epochs, rely on pre-packaged "
        "100 Hz derivatives without training-only MVNN leakage isolation, evaluate reconstruction using the same CLIP family targeted during training, "
        "or omit matched shuffled-label generative controls."
    )

    h2("2.2 High-Field 7T fMRI Diffusion vs. Millisecond Scalp EEG", "sec_rel_fmri")
    p(
        "In functional MRI, [citet:takagi2023high], Brain-Diffuser [cite:ozcelik2023braindiffuser], and MindEye / MindEye2 [cite:scotti2023mindeye,scotti2024mindeye2] "
        "established high-fidelity reconstruction by mapping thousands of voxel activations onto Stable Diffusion VAE latents and OpenCLIP diffusion priors. "
        "Because 7T fMRI integrates hemodynamic responses over 1–2 seconds per volume, spatially localized voxels naturally preserve retinotopic geometry "
        "at the expense of temporal dissection. Conversely, scalp EEG resolves millisecond feedforward sweeps (P100 vs. N170) at the cost of skull volume conduction. "
        "NeuroAlign-LDM adapts the dual-pathway philosophy [cite:ozcelik2023braindiffuser,scotti2023mindeye] explicitly to cortical electrophysiology—splitting "
        "[50, 250] ms retinotopic channels from [0, 600] ms semantic transformers rather than spatial fMRI ROI masks."
    )

    h2("2.3 Contrastive Priors, Attribution Controls, and Uncertainty", "sec_rel_audit")
    p(
        "Recent representation-learning theory shows that contrastive InfoNCE losses [cite:oord2018cpc,radford2021clip] optimize hyperspherical alignment "
        "and uniformity [cite:wang2020hypersphere], often collapsing effective spectral rank relative to generative diffusion conditions. Rather than iterative "
        "DDPM/DDIM diffusion priors [cite:song2021ddim], we adopt straight-line Rectified Flow matching [cite:liu2023rectified,lipman2023flow] with Classifier-Free Guidance "
        "[cite:ho2022cfg] and SDEdit initialization [cite:meng2022sdedit]. Crucially, [ref:tab_related] contrasts NeuroAlign-LDM against five foundational "
        "reference lines across experimental isolation, causality controls, and failure calibration."
    )
    tbl(
        ["Method / Framework", "Modality", "Zero-Shot Concept Disjoint", "Dual Pathways", "Non-Circular Eval", "Causal Control (BAG)", "Calibrated Failure UQ"],
        [
            ["THINGS-EEG2 [cite:gifford2022things]", "63-ch EEG", "Yes (200 test)", "No (RSA only)", "N/A (linear RSA)", "No", "No"],
            ["NICE-EEG [cite:song2024nice]", "63-ch EEG", "Yes (13.80%)", "No (spatial attn)", "Retrieval only", "No", "No"],
            ["ATM / DreamDiffusion [cite:li2024atm,bai2023dreamdiffusion]", "63–128 ch EEG", "Concept-disjoint (ATM)", "Single / prior", "Mixed CLIP checks", "No formal BAG", "No"],
            ["MindEye / Brain-Diffuser [cite:scotti2023mindeye,scotti2024mindeye2,ozcelik2023braindiffuser]", "7T fMRI (NSD)", "Image-split", "Yes (VAE + CLIP)", "Full non-circular", "Ablation only", "Low-level / none"],
            ["NeuroAlign-LDM (Ours)", "63-ch EEG (200 Hz)", "Yes (44.50% / 80.54%)", "Yes (50–250 / 0–600 ms)", "Strict (ViT-H withheld)", "Yes (BAG=0.613 / 0.925)", "Yes (u_{img} AUROC 0.810)"],
        ],
        caption="Methodological positioning of NeuroAlign-LDM against prior visual EEG and fMRI decoding frameworks.",
        ref_id="tab_related",
        bold_rows=[4],
    )

    # ---------------- SECTION 3: FOUNDATIONAL NEUROSCIENCE ----------------
    h1("3. Foundational Neuroscience Primer (Theoretical Framework)", "sec_neuro")
    h2("3.1 Cortical Visual Processing Hierarchy: Retina to Ventral Stream (0–600 ms)", "sec_neuro_hierarchy")
    p(
        "Human visual perception unfolds across anatomically segregated cortical stages along two canonical latencies, summarized "
        "schematically in [ref:fig_cascade]. Between 0 and 50 ms after stimulus onset, retinal photoreceptors convert luminance into spiking "
        "trains routed through the optic nerve and lateral geniculate nucleus (LGN) of the thalamus. Around 60–100 ms, feedforward "
        "volleys reach primary visual cortex (V1) along the calcarine sulcus directly beneath occipital electrodes O1, Oz, and O2. "
        "Like early convolutional filters, V1 neurons preserve a 2-D retinotopic spatial map sensitive to local orientation, spatial "
        "frequency, silhouette edges, and global luminance contrast [cite:luck2014erp]."
    )
    p(
        "Between 100 and 150 ms, extrastriate areas V2, V3, and V4 integrate local contours into curvature, surface textures, "
        "and figure-ground boundaries. From 150 to 350 ms, neural activity sweeps anteriorly into the ventral occipitotemporal "
        "'What' pathway beneath lateral electrodes PO7, PO8, P7, and P8, engaging specialized regions including the Fusiform Face "
        "Area (FFA) and Parahippocampal Place Area (PPA) that encode view-invariant object identity [cite:kriegeskorte2008rsa]. "
        "Finally, central-parietal electrodes (Cz, Pz, CP1, CP2) reflect P300 / Late Positive Complex semantic integration across 300–600 ms. "
        "This strict coarse-to-fine temporal cascade motivates routing early windows (50–250 ms) into spatial layout regression and 0–600 ms EEG into Brain-CLIP semantic alignment."
    )
    fig(
        "outputs/research_paper/generated_diagrams/fig01_neuro_visual_cascade.png",
        "Cortical visual cascade (0–600 ms) and 4-zone 63-channel scalp montage.",
        "Visual Key: Retinal/LGN onset feeds occipital V1 (P100) before sweeping anteriorly into ventral occipitotemporal IT cortex (N170) and central parietal integration (P300).",
        "Takeaway: Temporal segregation directly motivates routing early [50, 250] ms activity to spatial layout reconstruction and [0, 600] ms trajectories to semantic Brain-CLIP.",
        ref_id="fig_cascade",
    )

    h2("3.2 Biophysics of Scalp EEG, Volume Conduction, and Electrode Taxonomy", "sec_neuro_biophysics")
    p(
        "Synchronous post-synaptic potentials across tens of thousands of parallel cortical pyramidal neurons summate to produce "
        "macroscopic scalp voltage fluctuations sampled across 63 Ag/AgCl electrodes positioned under the standardized 10-10 "
        "(standard_1005) layout [cite:luck2014erp,gramfort2013mne]. Because electrical currents traverse cerebrospinal fluid, skull bone, and scalp "
        "tissue—a biophysical low-pass phenomenon termed volume conduction—localized cortical dipoles smear spatially across adjacent sensors "
        "and induce strong off-diagonal inter-channel covariance [cite:guggenmos2018mvnn]. [ref:tab_taxonomy] categorizes the functional zones audited in this study."
    )
    tbl(
        ["Scalp Zone", "Key Electrodes", "Underlying Cortical Substrates", "Primary Visual Role & Artifacts"],
        [
            ["Occipital Pole", "O1, Oz, O2", "Primary & early extrastriate V1–V3", "P100 peak (~100–110 ms); retinotopic edges, luminance, layout."],
            ["Parieto-Occipital / Temporal", "PO7, PO8, PO3, PO4, P7, P8", "Ventral occipitotemporal (IT / FFA / PPA)", "N170 peak (~170 ms); invariant object identity & category semantics."],
            ["Central-Parietal", "Cz, Pz, CP1, CP2, P1–P6", "Dorsal parietal & associative cortex", "P300 (250–600 ms); attention allocation & semantic recognition."],
            ["Frontal / Prefrontal", "Fp1, Fp2, Fz, F3, F4, AF7/8", "Prefrontal cortex + ocular muscles", "Severe EOG blink dipole (~10× ERP amp); baseline & ICA target."],
        ],
        caption="Functional anatomical taxonomy of the 63-channel standard_1005 EEG array partitioned across NeuroAlign-LDM audits.",
        ref_id="tab_taxonomy",
    )

    h2("3.3 Event-Related Potentials (P100, N170, P300) and Averaging Physics", "sec_neuro_erps")
    p(
        "Individual stimulus-evoked Event-Related Potentials (ERPs) typically span 2–15 μV, whereas background spontaneous "
        "alpha/beta oscillations measure 30–80 μV [cite:luck2014erp]. Averaging EEG epochs strictly time-locked to R identical or condition-matched "
        "repetitions attenuates zero-mean background noise according to [ref:eq_snr_scaling]:"
    )
    eq("eq_snr_scaling")
    p(
        "Three canonical visual ERP deflections anchor our biological validation: (i) the P100 occipital positive deflection near "
        "100 ms indexing stimulus contrast and layout geometry; (ii) the N170 lateral occipitotemporal negativity near "
        "170 ms reflecting structural object encoding; and (iii) the P300 parietal positivity across 300–600 ms quantified spatially via Global Field Power (GFP) [cite:lehmann1980gfp]."
    )

    h2("3.4 Cognitive Neuroscience of 5 Hz RSVP and Four Fundamental Bottlenecks", "sec_neuro_rsvp")
    p(
        "Rapid Serial Visual Presentation (RSVP) pushes the human visual hierarchy close to its physiological temporal limit [cite:gifford2022things]. "
        "When photographs flash every 200 ms (100 ms ON, 100 ms blank ISI at 5 Hz), feedforward activation triggered by stimulus k reaches V1 near 80 ms, "
        "reaches inferior temporal object patches near 150–250 ms, and begins to overlap temporally with early P100 transients from stimulus k + 1 at +200 ms. "
        "This cadence induces mild forward masking and backward retinotopic overwriting after ~280–350 ms, motivating our explicit Probe D neighbour contamination test ([ref:sec_p3])."
    )
    p(
        "Consequently, four physical and cognitive bottlenecks govern our design: (1) Single-Trial SNR & Train/Test Mismatch — THINGS-EEG2 provides R = 4 repetitions "
        "in training/validation versus R = 80 at locked test, requiring repetition sub-averaging k in {1, 2, 3, 4} and post-averaging standardization; "
        "(2) Skull Volume Conduction — spatial low-pass filtering limits pixel-wise regression and necessitates training-only MVNN [cite:guggenmos2018mvnn]; "
        "(3) Ocular Artifacts — eyeblinks create large frontal potentials requiring conservative FastICA [cite:hyvarinen2000ica]; and "
        "(4) Cross-Subject Variability — anatomical skull geometry and 10–30 ms latency shifts demand dedicated lightweight per-subject adapters [cite:perez2018film]."
    )

    # ---------------- SECTION 4: DATASET & ZERO-LEAKAGE ----------------
    h1("4. Dataset, Acquisition Protocol, and Zero-Leakage Design", "sec_dataset")
    h2("4.1 THINGS-EEG2 RSVP Protocol and Selection Rationale", "sec_data_rsvp")
    p(
        "We selected THINGS-EEG2 [cite:gifford2022things,hebart2019things] because it uniquely pairs conceptual breadth (1,854 natural object categories), "
        "a standardized zero-shot 200-concept test split [cite:song2024nice], millisecond resolution across 10 human observers, and raw 1,000 Hz public availability. "
        "As depicted in [ref:fig_rsvp], each 20-image RSVP burst begins with a 750 ms neutral-gray fixation interval, presents 20 photographs at 5 Hz "
        "(100 ms ON, 100 ms blank ISI), pauses for 750 ms, and opens a 2,000 ms blink and behavioral response window. Rare odd-ball catch trials (event code 99999) "
        "are excluded before preprocessing. Slicing [-200, +800] ms around each non-catch onset yields 82,160 raw epochs per participant across 4 recording sessions."
    )
    fig(
        "outputs/research_paper/generated_diagrams/fig02_rsvp_data_collection.png",
        "THINGS-EEG2 Rapid Serial Visual Presentation (RSVP) acquisition and epoch structure.",
        "Visual Key: 20-stimulus 5 Hz bursts interleaved with post-burst blink windows isolate stimulus-locked epochs while stripping code 99999 catch trials.",
        "Takeaway: Yields 82,160 clean raw epochs per subject (1,454 train × 40 + 200 val × 40 + 200 test × 80) across four sessions.",
        ref_id="fig_rsvp",
    )

    h2("4.2 Concept-Disjoint Frozen Splits and Cryptographic SHA-256 Lock", "sec_data_splits")
    p(
        "All modeling obeys a concept-disjoint partition (splits.json, fixed seed = 42): Training comprises 1,454 object concepts (14,540 unique images × 4 reps = "
        "58,160 trials/subject); Validation holds 200 strictly unseen concepts (2,000 images × 4 reps = 8,000 trials/subject); and the Locked Test set holds 200 distinct "
        "unseen concepts (200 images × 80 reps = 16,000 trials/subject). Unit tests (tests/test_splits.py) verify zero concept overlap before preprocessing. "
        "Prior to Phase 4 model training, the SHA-256 digest of sub-08/test_eeg.npy (0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9) was recorded and checked "
        "at the end of Phases 4–7 and before/after Phase 8. Note transparently that Phase 3 linear Ridge Probes A–C inspected test_eeg.npy strictly as a one-off biological "
        "diagnostic to verify pre-0 ms noise floor and k=80 asymptotes; zero neural weights, whiteners, or hyperparameters were fitted or tuned on test data prior to Phase 8."
    )

    # ---------------- SECTION 5: METHODOLOGY ----------------
    h1("5. Methodology and Chronological System Architecture", "sec_method")
    p(
        "Before detailing Phases 1–8 sequentially, [ref:tab_notation] defines every formal mathematical symbol shared across preprocessing, "
        "neural encoding, flow transport, diffusion sampling, causal attribution, and uncertainty estimation."
    )
    tbl(
        ["Symbol", "Domain / Value", "Definition and Operational Role in NeuroAlign-LDM"],
        [
            ["X_{s}", "R^{63 × 200}", "Session-s bandpass-filtered, ICA-cleaned, baseline-corrected EEG epoch tensor sampled at 200 Hz."],
            ["Σ_{s}^{-1/2}", "R^{63 × 63} SPD", "Training-only Ledoit-Wolf shrinkage MVNN whitening operator with eigenvalues floored at 10^{-5} ([ref:eq_mvnn])."],
            ["r_{SB}(t)", "R", "20-split 40-vs-40 Spearman-Brown split-half EEG reliability noise ceiling at latency t ([ref:eq_spearman_brown])."],
            ["τ", "exp(-logit_scale)", "Learnable Brain-CLIP contrastive softmax temperature constrained above 0.01 ([ref:eq_brain_clip])."],
            ["s_{coord}", "32 / 22.20 = 1.4414", "Isotropic coordinate scaling harmonizing OpenCLIP ViT-H/14 target vectors with N(0, I) ODE source noise ([ref:eq_coord_scale])."],
            ["σ_{cond}", "0.02121", "Calibrated Gaussian conditioning perturbation bridging train-to-val EEG cosine decay during Flow Prior training."],
            ["t_{init}", "0.85 (Dual) / 1.00 (Sem)", "SDEdit diffusion initiation strength governing structural layout preservation vs. semantic freedom ([ref:eq_sdedit])."],
            ["w_{prior}", "1.5", "Rectified Flow Prior Classifier-Free Guidance weight applied over K=8 stochastic ODE samples ([ref:eq_flow_ode])."],
            ["w_{sd}", "7.0", "Frozen Stable Diffusion 1.5 Classifier-Free Guidance scale under empty text prompt conditioning ([ref:eq_sd_cfg])."],
            ["BAG(M)", "R (Oracle = 1.0)", "Brain-Attributable Gain normalizing metric M between Shuffled EEG control and Oracle CLIP ceiling ([ref:eq_bag])."],
            ["u_{pred}", "1 - mean cos", "Five-seed bootstrap Brain-CLIP ensemble disagreement across L2-normalized EEG embeddings ([ref:eq_uncertainty])."],
            ["u_{flow}", "1 - mean cos", "K=8 stochastic Rectified Flow ODE trajectory dispersion given fixed Brain-CLIP condition c_{eeg} ([ref:eq_uncertainty])."],
            ["u_{img}", "1 - mean φ_{L}", "Eight-seed downstream OpenAI CLIP ViT-L/14 generative image dispersion used to flag failures ([ref:eq_uncertainty])."],
        ],
        caption="Formal summary of mathematical notation used across NeuroAlign-LDM.",
        ref_id="tab_notation",
    )
    p(
        "[ref:fig_master_arch] illustrates the complete dual-pathway architecture, while [ref:fig_timeline] documents the chronological progression "
        "and GPU memory footprint across Phases 1–8 and validation gates Gates A–E."
    )
    fig(
        "outputs/research_paper/generated_diagrams/fig04_neuroalign_master_architecture.png",
        "End-to-end dual-pathway NeuroAlign-LDM system architecture.",
        "Visual Key: Shows exact tensor shapes, trainable parameter counts, Anomaly-AE diagnostic monitor, excluded Noise2Noise DAE branch, Rectified Flow Prior, and frozen SD 1.5 + IP-Adapter synthesis.",
        "Takeaway: Routes early [50, 250] ms layout and [0, 600] ms semantic priors independently into diffusion before non-circular BAG evaluation.",
        ref_id="fig_master_arch",
    )
    fig(
        "outputs/research_paper/generated_diagrams/fig05_chronological_engineering_timeline.png",
        "Chronological engineering progression across Phases 1–8 and Quality Gates A–E.",
        "Visual Key: Top track maps validation-locked checkpoints and gates; bottom bar chart tracks measured RTX 4050 peak VRAM per stage beneath the 5.20 GB software budget.",
        "Takeaway: Every hyperparameter freeze precedes locked test opening, while end-to-end inference peaks at 3.93 GB VRAM.",
        ref_id="fig_timeline",
    )

    h2("5.1 Phase 1: Target Caching, SD 1.5 Benchmarking, and Gate A", "sec_p1")
    p(
        f"Phase 1 precomputed OpenCLIP ViT-H/14 embeddings [cite:cherti2023openclip] and froze Stable Diffusion 1.5 (runwayml/stable-diffusion-v1-5) "
        f"+ IP-Adapter [cite:rombach2022ldm,ye2023ipadapter] under a 5.20 GB VRAM limit on an RTX 4050 GPU. Using CLIPImageProcessor when h94/IP-Adapter omitted "
        f"preprocessor_config.json revealed unnormalized target L2 norms of {norm_stats['mean']:.4f} ± {norm_stats['std']:.4f} (range {norm_stats['min']:.4f}–{norm_stats['max']:.4f}), "
        f"explaining why naive unit-norm contrastive embeddings under-drive IP-Adapter cross-attention by 22×. Simultaneously, 512×512 SD-VAE latents [cite:kingma2014vae] "
        f"(scaled by 0.18215 and 4×4 average-pooled to 4×16×16 = 1,024-D) were cached; reducing extraction batch size from 32 to 8 eliminated 30 s/batch host-RAM paging (37× speedup). "
        f"Training-only PCA(256) preserved 92.62% variance."
    )
    p(
        "During diffusers==0.41.0 benchmarking (src/eval/bench_sd15.py), disabling enable_attention_slicing() in favor of VAE slicing and native PyTorch SDPA "
        "(IPAdapterAttnProcessor2_0) alongside batched IP-Adapter tensor patching fixed cross-sample embedding duplication under CFG. Offloading the empty-text encoder "
        "after initial encoding reduced inference latency from 4.54 s/img (1.79 GB VRAM) to 2.88 s/img at 2.78 GB peak VRAM (batch_size = 4; [ref:fig_p1_oracle])."
    )
    fig(
        "outputs/figures/phase1_oracle_benchmark.png",
        "Phase 1 Gate A Oracle benchmark on THINGS validation photographs.",
        "Visual Key: Ground-truth images (top) paired with frozen SD 1.5 + IP-Adapter reconstructions driven directly by true OpenCLIP ViT-H/14 vectors (bottom).",
        "Takeaway: Confirms faithful semantic reconstruction ceiling under empty text prompts within 2.78 GB VRAM.",
        ref_id="fig_p1_oracle",
    )

    h2("5.2 Phase 2: Zero-Leakage 8-Stage Raw 63-Channel EEG Preprocessing", "sec_p2")
    p(
        "Phase 2 re-processed all 10 participants from ~12 GB raw 1,000 Hz recordings down to ~1.6 GB compact epoch tensors across 8 strictly leak-free stages "
        "([ref:fig_prep], [ref:tab_prep]) implemented with MNE-Python [cite:gramfort2013mne]. After verifying microvolt scaling and standard_1005 coordinates, "
        "zero-phase 50/100 Hz notch filters remove mains harmonics and a zero-phase 0.1–40.0 Hz FIR bandpass attenuates slow sweat drifts, high-frequency EMG, and "
        "Nyquist aliasing prior to downsampling."
    )
    fig(
        "outputs/research_paper/generated_diagrams/fig03_eeg_preprocessing_pipeline.png",
        "Zero-leakage 8-stage raw 63-channel EEG preprocessing pipeline.",
        "Visual Key: Transforms 1,000 Hz raw sessions through notch/bandpass filtering, CAR, pre-ICA blink archival, guarded FastICA, 200 Hz resampling, and training-only MVNN.",
        "Takeaway: Eliminates val/test distribution leakage and archives up to 500 authentic biological blink epochs per subject for anomaly testing.",
        ref_id="fig_prep",
    )
    p(
        "Channels exceeding 4.0× or falling below 0.1× median channel standard deviation undergo spherical spline interpolation, followed by Common Average Referencing (CAR) per [ref:eq_car]:"
    )
    eq("eq_car")
    p(
        "Before ocular artifact rejection, up to 500 high-frontal-variance blink epochs per subject are archived in pre_ica_sample.npy so Phase 4's Anomaly Autoencoder "
        "can be validated against real eye blinks. FastICA [cite:hyvarinen2000ica] (20 components on a temporary 1 Hz high-pass copy) excludes 1–3 Fp1/Fp2-correlated components, "
        "followed by [-0.2, +0.8] s epoching, [-0.2, 0.0] s baseline correction, and 200 Hz resampling (63 × 200). Finally, session-wise MVNN [cite:guggenmos2018mvnn] fits "
        "shrinkage covariance Σ_{s} via LedoitWolf [cite:ledoit2004well] strictly on training trials in session s and applies its rank-floored inverse square root across train, val, "
        "and test trials via [ref:eq_mvnn]:"
    )
    eq("eq_mvnn")
    p(
        "Flooring eigenvalues at 10^{-5} prevents singular inversion across CAR/ICA rank deficiency. Across all 40 subject-sessions, automated unit tests "
        "(tests/test_preprocessing.py, 4/4 passed) confirmed symmetric positive definiteness (sub-08 minimum MVNN eigenvalue = 24,382.2)."
    )
    tbl(
        ["Stage", "Operation & Parameters (configs/preprocess.yaml)", "Neuroscience / Leakage Safeguard"],
        [
            ["1–2", "µV->V check (std > 1e-2), standard_1005 montage, 50/100 Hz notch", "Removes European 50 Hz mains hum and 2nd harmonic cleanly."],
            ["3", "Zero-phase FIR band-pass 0.1–40.0 Hz (applied at 1,000 Hz)", "Prevents aliasing before 200 Hz resampling; removes EMG noise."],
            ["4", "Bad-ch interp (>4.0× or <0.1× std) + CAR; save pre_ica_sample.npy", "Archives up to 500 authentic eye blinks prior to ICA removal."],
            ["5", "FastICA (20 comps on 1 Hz HP copy), cap 1–3 Fp1/Fp2 rejections", "Removes ocular spikes while protecting occipital visual dipoles."],
            ["6", "Epoch [-0.2, +0.8] s, drop code 99999, baseline [-0.2, 0.0] s, 200 Hz", "Aligns stimulus onset and removes slow DC offset drifts."],
            ["7–8", "Train-only session LedoitWolf MVNN (eig_floor 1e-5) -> fp16/fp32", "Decorrelates skull volume conduction with zero val/test leakage."],
        ],
        caption="Summary of the 8-stage raw EEG preprocessing pipeline across all 10 subjects.",
        ref_id="tab_prep",
    )

    h2("5.3 Phase 3: Biological Signal Audit, EDA, and Decision Locking (Gate B)", "sec_p3")
    p(
        "Before training neural decoders, Phase 3 audited biological validity on sub-08 (src/eval/stage1_audit.py). Posterior ERPs across O1, Oz, O2, PO7, and PO8 exhibit "
        "crisp visual evoked waveforms ([ref:fig_p3_erp]), with Global Field Power (GFP) [cite:lehmann1980gfp] peaking at 0.244 at 110 ms (P100) and occipital scalp "
        "topographies across 100, 170, and 300 ms alongside flat baseline activity at 0 ms."
    )
    fig(
        "outputs/figures/sub-08_phase3_erp_topomaps.png",
        "Phase 3 biological ERP and GFP verification on sub-08.",
        "Visual Key: Grand-average occipito-parietal waveforms, GFP peak at 110 ms, and voltage topomaps across 0, 100, 170, and 300 ms.",
        "Takeaway: Verifies authentic occipital P100/N170 visual responses (GFP 0.244) with flat zero pre-stimulus onset baseline.",
        ref_id="fig_p3_erp",
    )
    p(
        "To benchmark preprocessing variants quantitatively, we computed 20-split 40-vs-40 Spearman-Brown split-half reliability [cite:spearman1910reliability,brown1910estimation] "
        "per [ref:eq_spearman_brown] across variants under audit_variants/ ([ref:fig_p3_ceil]):"
    )
    eq("eq_spearman_brown")
    p(
        f"The default pipeline (ICA + baseline + MVNN) peaked at r_{{SB}} = {p3['noise_ceiling']['default']['peak_r_sb']:.4f} at "
        f"{p3['noise_ceiling']['default']['peak_ms']:.0f} ms (N170) with pre-stimulus baseline averaging {p3['noise_ceiling']['default']['pre_stim_mean_r_sb']:.4f}. "
        f"Removing ICA or baseline reduced peak reliability to {p3['noise_ceiling']['no_ica']['peak_r_sb']:.4f} and {p3['noise_ceiling']['no_baseline']['peak_r_sb']:.4f}. "
        f"Notably, disabling MVNN yielded an apparent peak of {p3['noise_ceiling']['no_mvnn']['peak_r_sb']:.4f}, yet Probe B proved this inflation stems from unwhitened "
        f"volume-conduction smearing: MVNN doubles Probe B test k=80 Top-5 from 7.00% to 14.00% and raises val CV Top-1 from 0.78% to 1.20%. Manifold inspection "
        f"([ref:fig_p3_man]) revealed non-trivial 63×63 sensor covariance (mean |r| = 0.025 vs. 0.001 Gaussian), compact rank (PCA k_{{90}} = 54, k_{{95}} = 57), and "
        f"unimodal BIC Gaussian mixtures (K = 1) [cite:schwarz1978bic], guiding our compact 1–3M-parameter encoder design."
    )
    fig(
        "outputs/figures/sub-08_phase3_noise_ceiling.png",
        "Spearman-Brown split-half noise ceiling curves across preprocessing variants.",
        "Visual Key: Compares default MVNN+ICA+baseline against No-MVNN, No-ICA, and No-Baseline variants over [-200, 800] ms.",
        "Takeaway: Pre-0 ms curves sit cleanly at zero (-0.017); unwhitened EEG inflates r_{SB} (0.751) via volume conduction while hurting linear decoding.",
        ref_id="fig_p3_ceil",
    )
    fig(
        "outputs/figures/sub-08_phase3_manifold.png",
        "Phase 3 sensor covariance and manifold dimensionality audit on sub-08.",
        "Visual Key: Off-diagonal channel correlation distribution versus i.i.d. Gaussian floor alongside PCA explained variance and GMM BIC scores.",
        "Takeaway: Compact effective dimensionality (k_{90} = 54, k_{95} = 57) and unimodal BIC (K=1) favor low-variance parameterizations.",
        ref_id="fig_p3_man",
    )
    p(
        "Four RidgeCV probes ([ref:fig_p3_ridge], [ref:tab_probes]) locked our temporal windows strictly on SNR-matched val k=4 luminance/contrast R^{2} and evaluated "
        "a 50/50 concept-disjoint ses-01 triplet partition for Probe D RSVP carryover."
    )
    fig(
        "outputs/figures/sub-08_phase3_sliding_ridge.png",
        "Sliding 50 ms RidgeCV Probe A and anatomical channel Probe C (Gate B).",
        "Visual Key: Time-resolved luminance R^{2} (val/test k=4) and CLIP retrieval alongside Posterior-17 vs. All-63 linear benchmarks.",
        "Takeaway: Pre-0 ms chance performance (0.50% / R^{2}=-0.005) rules out trigger leaks; luminance peaks at [50, 250] ms and semantics at [150, 350] ms.",
        ref_id="fig_p3_ridge",
    )
    tbl(
        ["Probe", "Diagnostic Comparison", "Measured Metrics (sub-08)", "Locked Pipeline Decision"],
        [
            ["Probe A (Timing)", "Pre-0 ms vs [50, 250] Lum vs [150, 350] CLIP", "Pre-0 Top-1 = 0.50% (Lum R^{2} = -0.005); Val k4 Lum = 0.337", "early_window = [50, 250] ms; late probe = [150, 350] ms."],
            ["Probe B (Preproc)", "Default vs No-MVNN vs No-ICA vs No-Base", "Default valCV 1.20% / Top-5 14.0% > No-MVNN 0.78% / 7.0%", "Lock ICA = True, Baseline = True, MVNN = True."],
            ["Probe C (Channels)", "Posterior-17 vs All-63 vs Lum Floor (0–600 ms)", "Test k=80 diag: 17-ch 9.00% > 63-ch 6.00%; Lum floor 0.50%", "Signal proven cortical visual, not brightness or EOG."],
            ["Probe D (RSVP)", "ses-01 Triplets prev(k-1) / curr(k) / next(k+1)", "200-way Top-1: 0.56% / 0.62% / 0.62% (200–800 ms window)", "Documents mild neighbour leakage in extended late times."],
        ],
        caption="Phase 3 biological sanity probes locking preprocessing settings and temporal windows (Gate B Passed).",
        ref_id="tab_probes",
    )

    h2("5.4 Phase 4 & 4.5: Pilot sub-08 Models and 8/8 Validation Audit (Gate C)", "sec_p4")
    p(
        "Phase 4 enforced strict train/validation discipline on sub-08 (src/data/dataloader.py; tests/test_dataloader.py 4/4 passed). Random sub-averaging k in {1, 2, 3, 4} "
        "bridges noisy single-trial acquisitions to multi-rep test averages, followed after averaging by per-trial, per-channel standardization in [ref:eq_trial_std]:"
    )
    eq("eq_trial_std")
    p(
        "ConceptUniqueBatchSampler prevents duplicate concepts within contrastive batches, while RAM preloading eliminates <= 40% disk memmap starvation."
    )

    h3("5.4.1 Part 4A: Hygiene Autoencoders and Why Denoising Was Excluded (Check G)", "sec_p4a")
    p(
        f"A 94,623-parameter Noise2Noise 1D-Conv DAE [cite:lehtinen2018noise2noise] trained via [ref:eq_n2n] reduced validation MSE from {p4a['noise2noise_dae']['val_noisy_mse']:.4f} "
        f"({p4a['noise2noise_dae']['val_noisy_snr_db']:.2f} dB) to {p4a['noise2noise_dae']['val_n2n_dae_mse']:.4f} (+{p4a['noise2noise_dae']['snr_gain_over_noisy_db']:.2f} dB gain "
        f"over noisy EEG and +{p4a['noise2noise_dae']['snr_gain_over_pca_db']:.2f} dB over linear PCA-32):"
    )
    eq("eq_n2n")
    p(
        f"Concurrently, a 96,927-parameter Artifact Anomaly Autoencoder fit on clean training epochs achieved ROC-AUC = {p4a['artifact_anomaly_ae']['roc_auc_clean_val_vs_pre_ica']:.4f} "
        f"separating clean validation trials ({p4a['artifact_anomaly_ae']['clean_val_rep0_flag_rate']*100:.2f}% flagged) from authentic pre_ica_sample.npy blinks (94.20% flagged "
        f"at q99 threshold {p4a['artifact_anomaly_ae']['threshold_train_q99']:.4f}). However, Gate C Check G proved that passing DAE-smoothed waveforms to Brain-CLIP crashed "
        f"k=1 validation Top-1 from 10.83% to 2.13% (-8.70 pp). We therefore excluded Noise2Noise DAE from inference and kept Anomaly AE strictly as a non-destructive monitor."
    )

    h3("5.4.2 Part 4B: Early-EEG Structural Layout Regression ([50, 250] ms)", "sec_p4b")
    p(
        f"Across 17 posterior visual channels in [50, 250] ms (40 samples; [ref:fig_p4b]), visual17_mlp_pca256 (547,152 params) outperformed Ridge and 63-ch alternatives "
        f"(val MSE = {p4b['best_layout_model']['val_latent_mse']:.4f}, cosine = {p4b['best_layout_model']['val_latent_cosine']:.4f}), achieving 10-image SD-VAE decoded "
        f"PixCorr = {p4b['best_layout_model']['sd_vae_decode_10']['pixcorr']:.4f} (SSIM {p4b['best_layout_model']['sd_vae_decode_10']['ssim']:.4f}) vs. Oracle 4×16×16 VAE "
        f"ceiling 0.9175 / 0.6260. Convolutional 64×64 Beta-VAE models (2.96M params; beta in {{0.5, 1.0, 4.0}}) [cite:higgins2017betavae,kingma2014vae] likewise produced "
        f"coarse spatial envelopes (val PixCorr 0.2539–0.2756), confirming early EEG best serves as an SDEdit spatial prior."
    )
    fig(
        "outputs/figures/sub-08_phase4b_layout_val.png",
        "Phase 4B early-EEG structural layout evaluation ([50, 250] ms [Val]).",
        "Visual Key: Compares Visual-17 vs. All-63 layout predictors alongside decoded SD-VAE spatial reconstructions and Oracle 4×16×16 ceilings.",
        "Takeaway: Visual-17 MLP PCA-256 recovers coarse brightness/silhouette geometry (val cos 0.4456) suitable for SDEdit spatial anchoring.",
        ref_id="fig_p4b",
    )

    h3("5.4.3 Part 4C & Phase 4.5: Pilot Brain-CLIP and 8/8 Validation Audit", "sec_p4c")
    p(
        "Brain-CLIP pairs a 2.53M-parameter temporal-patch 1D-Conv stem with a 3-layer pre-norm Transformer [cite:vaswani2017attention] over 0–600 ms (samples [40:160], AdamW [cite:loshchilov2019adamw], "
        "weight_decay = 0.05, dropout = 0.30, bfloat16 AMP) trained via Masked Concept-Unique InfoNCE [cite:oord2018cpc] plus 0.1 auxiliary cosine alignment ([ref:eq_brain_clip], "
        "masked_cos0.1 winning [ref:tab_p4c] at 21.73% val k=4 Top-1 / 51.35% Top-5; [ref:fig_p4c]):"
    )
    eq("eq_brain_clip")
    fig(
        "outputs/figures/sub-08_phase4c_learning_curves.png",
        "Phase 4C Brain-CLIP learning trajectories and objective ablation on sub-08 [Validation].",
        "Visual Key: Loss/accuracy curves across hard, masked, and soft InfoNCE variants, auxiliary cosine weights, and Visual-17 vs. All-63 inputs.",
        "Takeaway: Masked InfoNCE + 0.1 cosine alignment achieves 21.73% (k=4) and 10.75% (k=1) 200-way retrieval, 5.8× linear Ridge.",
        ref_id="fig_p4c",
    )
    tbl(
        ["Run Configuration", "Channel Mode & Aug", "Val k=4 Top-1 (%)", "Val k=4 Top-5 (%)", "Val k=1 Top-1 (%)"],
        [
            [r["run_name"], f"{r['channel_mode']} (jit={r['time_jitter']})", f"{r['val_k4']['top1']:.2f}", f"{r['val_k4']['top5']:.2f}", f"{r['val_k1']['top1']:.2f}"]
            for r in (p4c["loss_ablation"] + p4c["channel_aug_ablation"][1:])
        ],
        caption="Phase 4C objective, channel-masking, and temporal jitter ablation on sub-08 [Validation].",
        ref_id="tab_p4c",
        bold_rows=[3],
    )
    p(
        f"Phase 4.5 ran 8/8 theoretical audits on val_eeg.npy. Gradient saliency × input (Check A; [ref:fig_ca]) proved occipital dominance (posterior-17/frontal-6 ratio = "
        f"{pilot_audit['check_a']['posterior_to_frontal_ratio']:.2f}×) and occlusion localized 100–400 ms (17.70% Top-1 drop at 100–200 ms). Geometry diagnostics "
        f"(Check B; [ref:fig_cb], [ref:eq_wang_isola]) measured alignment ({pilot_audit['check_b']['alignment_loss_l2sq']:.3f}) and uniformity ({pilot_audit['check_b']['uniformity_loss']:.3f}) "
        f"[cite:wang2020hypersphere], revealing effective spectral rank = {pilot_audit['check_b']['pred_effective_rank']:.1f} vs. {pilot_audit['check_b']['target_effective_rank']:.1f} "
        f"targets—motivating Phase 6's Flow Prior."
    )
    eq("eq_wang_isola")
    p(
        "Negative controls (Check C) collapsed 200-way Top-1 from 21.78% to 0.65% (shuffled) and 0.60% (Gaussian noise). Repetition scaling (Check D; [ref:fig_cd]) climbed "
        "from 11.30% (k=1) -> 21.50% (k=4) at stable pre-L2 norms (~10.84). Semantic distance quartiles (Check E/F; [ref:fig_ce], [ref:fig_ch]) showed Spearman rho = -0.018 "
        "(p = 0.804) on Top-1 across Q1–Q4 (23.20% vs. 21.20%) and 93.55% proximity over random validation trials, passing Gate C."
    )
    fig("outputs/pilot_bundle_sub08_phase1_to_4/figures/check_a_saliency_occlusion.png", "Gate C Check A [Val]: Posterior saliency dominance and temporal occlusion.", "Visual Key: Scalp gradient attribution map and sliding-window occlusion accuracy drops across 0–600 ms.", "Takeaway: Posterior-17 electrodes hold 2.32× higher saliency than frontal sensors, with 100–400 ms driving concept identity.", ref_id="fig_ca")
    fig("outputs/pilot_bundle_sub08_phase1_to_4/figures/check_b_geometry_rank.png", "Gate C Check B [Val]: Contrastive uniformity and spectral rank compression.", "Visual Key: Singular value spectrum and pairwise cosine histogram comparing Brain-CLIP embeddings against OpenCLIP targets.", "Takeaway: Hyperspherical uniformity (-3.421) avoids mode collapse yet compresses rank (35.1 vs. 239.0), requiring Phase 6 manifold restoration.", ref_id="fig_cb")
    fig("outputs/pilot_bundle_sub08_phase1_to_4/figures/check_d_rep_scaling.png", "Gate C Check D [Val]: Monotonic repetition scaling across k = 1..4.", "Visual Key: 200-way accuracy trajectory and pre-normalization L2 norms across repetition sub-averages.", "Takeaway: Top-1 climbs cleanly from 11.30% to 21.50% with stable norm ratio (1.009).", ref_id="fig_cd")
    fig("outputs/pilot_bundle_sub08_phase1_to_4/figures/check_e_semantic_distance.png", "Gate C Check E [Val]: Zero-shot accuracy across semantic distance quartiles.", "Visual Key: Top-1 and Top-5 retrieval binned by minimum CLIP cosine distance to the nearest training category.", "Takeaway: Accuracy remains stable from Q1 (23.20%) to Q4 (21.20%, Spearman rho = -0.018, p = 0.804), ruling out nearest-neighbor memorization.", ref_id="fig_ce")
    fig("outputs/pilot_bundle_sub08_phase1_to_4/figures/check_h_val_retrieval_showcase.png", "Gate C Check H [Val]: Qualitative validation retrieval showcase.", "Visual Key: Ground-truth validation images alongside Top-3 retrieved object candidates and honest visual-similarity misses.", "Takeaway: Brain-CLIP retrieves exact categories or semantically/visually proximal distractors on unseen validation stimuli.", ref_id="fig_ch")

    return blocks
