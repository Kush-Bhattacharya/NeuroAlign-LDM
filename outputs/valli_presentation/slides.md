# NeuroAlign-LDM — 23-Slide Presentation Deck + 6 Backup Slides

Generated strictly from verified repository logs (`outputs/metrics/*.json`, `configs/*.yaml`, audit bundles) under `outputs/valli_presentation/`.

## Slide 1: NeuroAlign-LDM: Turning Brain Signals Back into Images
*Non-invasive THINGS-EEG2 decoding on a 6 GB laptop GPU | Team Presentation (Nov 2026)*


> **Say:** Introduce the two-pathway EEG-to-image decoder and strict honesty controls.

## Slide 2: Can You Tell What a Person Saw from Brainwaves?

- Audience plays 5 real unseen THINGS-EEG2 test rounds.
- Each round shows ERP (averaged brain response) and 170 ms topomap.
- Includes at least one honest miss where visually close distractors win.

> **Say:** Run game.html interactively: compare audience intuition against Brain-CLIP.

## Slide 3: How Much of a Seen Image Can Scalp EEG Recover Honestly?

- Q1 Time: Which EEG windows carry layout versus object meaning?
- Q2 Generalise: Does decoding transfer to unseen concepts and people?
- Q3 Honesty: How much comes from the brain versus diffusion guesswork?

> **Say:** We do not ask whether the AI can draw a nice picture. It always can. We ask whether the picture came from the brain.

## Slide 4: Cheap, Fast Brain Decoding Measured Without Fooling Ourselves

- Decode: identify which of 200 unseen concepts a person viewed.
- Reconstruct: guide frozen SD 1.5 using EEG alone, empty prompt.
- Measure: use independent metrics, fake controls, and Brain-Attributable Gain.
- Deploy: train under 4 GB VRAM with an offline demo.

> **Say:** If decoding is to help patients one day, we first need to trust the numbers.

## Slide 5: Dataset: THINGS-EEG2 (Gifford et al., NeuroImage 2022)

- 10 healthy adults viewed 16,740 natural object photos at 5 Hz.
- Fixed public 200-concept test split enables direct benchmark comparisons.

> **Say:** Visual divider introducing the THINGS-EEG2 stimulus database.

## Slide 6: 10 People Watched 16,740 Photos at 5 Images per Second

- 10 participants, 4 sessions each, 63 channels at 1,000 Hz.
- RSVP (rapid serial presentation): 100 ms image, 100 ms blank.
- Catch trials with event code 99999 dropped cleanly before splitting.
- Fine 5 ms timing lets early layout separate from late meaning.

> **Say:** Notice neighbour photos enter +200/+400 ms inside a 1-second epoch.

## Slide 7: From Raw Recordings to Concept-Disjoint Clean Tensors

- Train (1,454 concepts), Val (200), Test (200) share zero concepts.
- Formats: float16 mmap .npy EEG, .jpg photos, splits.json caches.

> **Say:** Unit tests verify zero concept overlap and SHA-256 locks sub-08 test EEG.

## Slide 8: We Built on Six Key fMRI and EEG Papers

- Adapted two-pathway layout+meaning and diffusion prior from fMRI.
- Matched NICE (13.8% 200-way test) and added leak/honesty controls.

> **Say:** Tools: SD 1.5, IP-Adapter, SDEdit, Rectified Flow, OpenCLIP, MVNN, Noise2Noise.

## Slide 9: Why EEG Instead of fMRI? EEG Sees Millisecond Timing

- fMRI spatial resolution is higher, but 1-2 s blood delay blends events.
- EEG resolves 5 ms steps needed to separate early vs late visual streams.

> **Say:** We accept lower spatial fidelity from EEG and quantify it honestly.

## Slide 10: The Cleaned Signal Is Real, Visual, and Well Timed

- Gate B passed 4/4 tests on sub-08 before training neural models.
- Pre-stimulus sits at 0.50% chance; visual decoding rises after +80 ms.
- 17 posterior channels beat all-63 Ridge (9.0% vs 6.0%, test k=80 diagnostic).
- Brightness-only floor stays at 0.5% chance (200-way).

> **Say:** Note: Phase 3 17-ch Ridge probe on test k=80 was a one-off biological diagnostic; no hyperparameter came from test.

## Slide 11: The Data Chose Our Preprocessing and Window Settings

- ICA and -200..0 ms baseline lift genuine split-half noise ceiling (0.392).
- No-MVNN ceiling (0.751) is inflated by raw cross-channel covariance.
- RSVP k+1 image leaks >350 ms, capping late probe window at 350 ms.
- Strong channel correlation (|offdiag|=0.025 vs 0.001) justifies 1-3M encoders.

> **Say:** We did not guess our time windows from papers; early & late overlap across the N170 peak.

## Slide 12: Our Pipeline: 8 Phases, 5 Hard Quality Gates

- Every phase ended with a quantitative pass/fail check before unlocking the next.
- Optional fMRI teacher was skipped cleanly (no fMRI files needed or used).

> **Say:** Overview divider into methodology.

## Slide 13: Each Phase Passed a Gate Before Unlocking the Next Stage

- Gate A: 3/3 leak tests; SD 1.5 bench 2.27 GB / 2.90 s/img (bs=2).
- Phase 6 trained 10.9M Rectified Flow on 581,600 noise-injected pairs.
- Gate E locked w_prior=1.5, w_sd=7.0, t_init=1.00 / 0.85 on Val-50 only.

> **Say:** Corrected exact repo logs: 581,600 pairs (10 x 14,540 x 4) and 2.27-2.78 GB SD 1.5 benchmark VRAM.

## Slide 14: Two Pathways: Early EEG -> Layout, Late Brain-CLIP -> Meaning

- Left lane: 17 posterior ch (50-250 ms) predict PCA-256 VAE layout (92.6% var).
- Right lane: Brain-CLIP (all 63 ch, 0-600 ms [40:160]) + Flow Prior (norm ~22.2).
- Both meet inside frozen SD 1.5 U-Net + IP-Adapter with empty text.

> **Say:** Code verification confirmed Brain-CLIP consumes the full 0-600 ms window [40:160], while EarlyLayoutMLP uses 50-250 ms.

## Slide 15: Live Interactive Explorer: Every Knob and Every Control

- 32 held-out sub-08 test trials with 200-way retrieval rank printed live.
- Sliders: CFG w_sd (1.5..7.0) and EEG repetitions k (1, 4, 16, 80).
- Toggles: Pathway (Dual / Semantic / No-Prior / Layout) + Honesty BAG + 12-Step tour.

> **Say:** Launch ./demo_bundle/demo_panel.html or Streamlit app/valli_demo.py.

## Slide 16: Analysis & Results: Validation to One-Shot Locked Test

- Zero weights or settings changed after opening sub-08/test_eeg.npy.
- Next three slides cover retrieval, scaling, reconstruction, and honesty BAG.

> **Say:** Results section divider.

## Slide 17: EEG Picks the Right Concept ~60x (Val) to 89x (Test) Above Chance

- Val k=4: Pilot 21.7% -> Unified 29.7% -> Fine-tuned 30.0% (chance 0.5%).
- Test k=80: sub-08 42.0% FT / 44.5% Ensemble; 10-sub mean 31.8% vs NICE 13.8%.
- Closest test quartile Q1 scores 54.0% Top-1 / 89.9% ViT-L 2-way.

> **Say:** Remember 29.7%/30.0% are validation k=4; fair test-to-test comparison with NICE (13.8%, k=80) is our 42.0%-44.5% test k=80.

## Slide 18: More People Help Every Subject; New People Need >= 50 Calibration Trials

- Multi-subject training raises sub-08 val k=4 by +8 pts (10-sub mean 22.65%).
- Held-out sub-10 decodes zero-shot at 10.75% val (21.5x chance; 12.0% test k=80).
- Few-shot K=20 dips (7.36% val) due to overfitting; K>=50 recovers, K=200 hits 12.88%.

> **Say:** Training across 10 people lifts clean subjects substantially, while a new subject needs at least 50 trials for stable adaptation.

## Slide 19: Reconstructions Follow the Brain, Proven by Non-Circular BAG

- Dual SDEdit (t=0.85) lifts PixCorr64 (0.131 -> 0.179) while keeping 80.5% ViT-L 2-way.
- Shuffled & Noise controls stay near 50% 2-way chance; BAG ViT-L = 0.613 (p=7.8e-28).
- Nearest-train checks show novel synthesis (11/200 near-copies >0.75 PixCorr).

> **Say:** Left grid shows 6 unseen test concepts with an explicit honest failure case; right panels quantify BAG and independent metrics.

## Slide 20: Six Contributions, Five Quality Gates Passed Under 4 GB VRAM

- 1. Data-driven time split: 50-250 ms layout + 0-600 ms Brain-CLIP.
- 2. Brain-Attributable Gain (BAG): causal attribution vs shuffled & oracle.
- 3. Strictly non-circular eval across 8 independent metrics.
- 4. Noise-trained 10.9M Flow Prior preserving norm ~22.2.
- 5. Dual uncertainty: ensemble u_pred + 8-seed u_img (0.810 failure AUROC).

> **Say:** Peak test VRAM was 3.93 GB; zero unit tests failed across 22 phase tests + test lock verified.

## Slide 21: Applications: From Immediate Research Auditing to Long-Term Clinical BCI

- Near-term use: neuroscience timing assay, hallucination auditing, outreach.
- Ethics: brain data is intimate—requires consent, local compute, right to delete.

> **Say:** Keep clear boundary between validated passive research tools now and future mental-imagery clinical BCI.

## Slide 22: Next Steps: Human Study, fMRI Teacher, Imagery & Foundation EEG

- Next: run human perceptual matching study and A/B test optional fMRI teacher.
- Expand: mental imagery decoding and 8-16 channel real-time headsets.
- Rethink: learn soft attention windows end-to-end; fix K=20 calibration dip.

> **Say:** Clear 3-column roadmap beyond the locked Phase 8 deliverable.

## Slide 23: Questions & Open Discussion

- All code, metrics, figures, and offline demo/game run with zero GPU.
- sub-08/test_eeg.npy SHA-256 verified unchanged end-to-end.

> **Say:** Keep hero visual and offer live clicks into demo_panel.html or game.html during Q&A.

## Slide Backup-1: Master 10-Rung Progressive Ablation Table (Test N=200)

- Full progression from Early Layout VAE -> Brain-CLIP -> Flow Prior -> Dual SDEdit -> Controls.

> **Say:** Reference table for panel questions on individual component contributions.

## Slide Backup-2: Phase 4 Loss Ablation, Layout PCA-256, and Denoiser Audit

- Masked InfoNCE + 0.1 cosine won (21.73%); N2N denoiser degraded Top-1 and was excluded.

> **Say:** Details on Phase 4 architectural & objective selection.

## Slide Backup-3: Biological Saliency, Occlusion, Rank, and Shuffled Controls

- 100-400 ms occlusion causes largest retrieval drop; posterior saliency dominates 2.32x-3.33x.

> **Say:** Biological plausibility checks from Gate C.

## Slide Backup-4: Flow Prior Norm Restoration, Obedience, and Val-50 1D Sweeps

- 15-step Rectified Flow restores ~22.2 norm; B15 shows measured 1D validation slices.

> **Say:** Phase 6-7 prior & hyperparameter lock justification without inventing off-axis grid points.

## Slide Backup-5: Uncertainty Calibration & Anti-Memorization Checks

- 8-seed u_img achieves 0.810 failure AUROC; nearest-train comparison rules out blind copying.

> **Say:** Phase 8 reliability & memorization evidence.

## Slide Backup-6: Glossary of Key Terms & Chance Baselines

- Quick reference definitions for non-EEG and non-ML panelists.

> **Say:** Keep visible if questions ask for metric definitions.
