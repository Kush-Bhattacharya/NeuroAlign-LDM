# NeuroAlign-LDM — Separate Presentation, Figures & Offline Demo Package

This directory contains the complete standalone deliverable suite built from the `@valli` specification while keeping every existing repository output (`outputs/presentation/`, `outputs/final_bundle_phase8_test/`, `outputs/figures/`, `app/demo.py`) untouched.

All numbers, curves, EEG waveforms, scalp topomaps, and `512x512` reconstructions are grounded strictly in verified repository runs (zero invented grids or placeholder claims).

## Contents

- `slides.pptx` & `slides.md` — 23 main presentation slides + 6 backup slides using the Okabe-Ito colorblind-safe palette (`#0072B2` Real, `#999999` Shuffled, `#E69F00` Noise, black dashed Oracle, `#009E73` Early window, `#CC79A7` Late window), Arial typography, takeaway titles, speaker notes (`Say:`), and hyperlinks on Slides 2, 15, and 23 into `./demo_bundle/`.
- `figures/` — 33 SVG + 33 300-dpi PNG figures (`D1-D3`, `R1`, `E1-E2`, `P1-P2`, `A1-A4`, `M1`, `B1-B18`, `hero_strip`, `stimuli_mosaic_12`) plus `FIGURE_NUMBERS.md` mapping every plotted number to its exact source JSON/YAML/NPY file.
- `demo_bundle/demo_panel.html` — Single-file zero-GPU, zero-network offline explorer over 32 held-out `sub-08` test trials with CFG guidance (`1.5..7.0`), repetitions (`1, 4, 16, 80`), pathways (`Dual SDEdit t=0.85`, `Semantic Prior t=1.00`, `No-Prior`, `Early Layout VAE`), Honesty + `BAG(M)` drawer, and 12-step `"Show the whole project"` walkthrough player.
- `demo_bundle/game.html` — Single-file zero-GPU, zero-network 5-round interactive `"Can you read a brain?"` audience vs model challenge game (including at least 1 honest model miss).
- `demo_bundle/precomputed/` — Precomputed `512x512` PNGs, real EEG ERPs, 170 ms topomaps, and JSON indices used by `demo_panel.html`, `game.html`, and Streamlit (`app/valli_demo.py`).

## Verified Corrections Applied vs Draft Notes
1. **Brain-CLIP window:** uses all 63 channels across `0-600 ms` (`sample_slice [40:160]`, `120` samples) per `configs/stage_brain_clip.yaml`; `EarlyLayoutMLP` uses 17 posterior channels across `50-250 ms`.
2. **Gate A / Phase 6 / Phase 8 metrics:** SD 1.5 bench `2.27 GB / 2.90 s/img (bs=2)` and `2.78 GB / 2.89 s/img (bs=4)`, Phase 8 peak `3.93 GB`; Phase 6 trained on `581,600` pairs (`10 x 14,540 x 4`); test `w_sd` swept `1.5, 3.0, 5.0, 7.0`.
3. **B15 & B5 honesty:** `B15` plots the two actually measured orthogonal 1D validation slices from `phase7_val_sweep.json` without fabricating off-axis 2D cells; `B5` compares measured Ridge/MLP `direct1024` vs `PCA-256` (`92.6%` variance).
