# NeuroAlign-LDM

**Multi-subject EEG-to-image alignment and latent diffusion reconstruction on THINGS-EEG2.**

NeuroAlign-LDM decodes 63-channel scalp EEG recordings into semantic OpenCLIP ViT-H/14 embeddings and early spatial layout latents, refines them with a noise-regularized Conditional Rectified Flow Prior, and conditions Stable Diffusion 1.5 + IP-Adapter (with optional SDEdit layout initialization) to reconstruct seen visual concepts.

---

## Quick Navigation (Categorized File Map)

Everything in this repository is organized into clear functional groups so collaborators can find any module, checkpoint, metric, or report immediately:

| Category | Location | What's Inside |
| :--- | :--- | :--- |
| **1. Core Models** | [`src/models/`](src/models) | Neural architectures (`BrainCLIP`, `RectifiedFlowPrior`, `EarlyLayoutMLP`, `ConvBetaVAE`, `SpatiotemporalSubjectAdapter`, `LowRankResidualAdapter`, `FiLMAdapter`, `Noise2NoiseDAE`, `ArtifactAnomalyAE`, `FMRITeacherMLP`) |
| **2. Data & Preprocessing** | [`src/data/`](src/data) | Split generation (`make_splits.py`), CLIP/VAE target caching (`cache_targets.py`), 63-ch EEG preprocessing (`preprocess_subject.py`, `stream_preprocess.py`), memmap dataloading (`dataloader.py`) |
| **3. Training Pipelines** | [`src/train/`](src/train) | Training entrypoints for Hygiene (`train_hygiene.py`), Layout (`train_layout.py`), Pilot Brain-CLIP (`train_brain_clip.py`), Multi-Subject & 5-Seed Ensemble (`train_multisubject.py`), LOSO (`train_loso.py`), Flow Prior (`train_flow_prior.py`), optional fMRI teacher (`train_fmri_teacher.py`) |
| **4. Evaluation & Diffusion** | [`src/eval/`](src/eval) | SD 1.5 + IP-Adapter + SDEdit generator (`generate_ldm.py`), metrics & BAG attribution (`metrics.py`), Phase 3/5/6/7/8 audits & locked test eval (`stage1_audit.py`, `evaluate_test.py`, `export_final_bundle.py`), RSVP game builder (`build_rsvp_game.py`) |
| **5. Utilities & Configs** | [`src/utils/`](src/utils), [`configs/`](configs) | YAML hyperparameter configs for every phase (`configs/stage_*.yaml`, `preprocess.yaml`, `paths.yaml`) + path/seed/config helpers |
| **6. Trained Checkpoints** | [`outputs/checkpoints/`](outputs/checkpoints) | Saved `.pt` weights with embedded architecture & inference hyperparameters (`brain_clip_pilot/`, `brain_clip_10sub/`, `brain_clip_ensemble/`, `flow_prior/`, `layout/`, `hygiene/`, `loso/`) |
| **7. Zero-GPU Portable Bundles** | [`outputs/final_bundle_phase8_test/`](outputs/final_bundle_phase8_test), `outputs/pilot_bundle_*` | Self-contained CPU verification scripts (`run_cpu_demo_final.py`), portable CPU weights, sample `.npz` packs, reproducibility manifests, and audit reports |
| **8. Interactive Apps & Dashboards** | [`app/`](app), [`outputs/model_dashboard/`](outputs/model_dashboard), [`outputs/demo_cache/`](outputs/demo_cache) | Streamlit offline apps (`app/demo.py`, `app/valli_demo.py`), browser evaluation dashboard (`outputs/model_dashboard/index.html`), interactive RSVP game (`rsvp_panel_game.html`), and precomputed showcase cache |
| **9. Metrics & Figures** | [`outputs/metrics/`](outputs/metrics), [`outputs/figures/`](outputs/figures) | Machine-readable JSON evaluation summaries across Phases 3–8 and 60+ diagnostic/evaluation PNG plots |
| **10. Research Paper & Decks** | [`outputs/research_paper/`](outputs/research_paper), [`outputs/standalone_defense_deck/`](outputs/standalone_defense_deck), [`outputs/presentation/`](outputs/presentation), [`outputs/valli_presentation/`](outputs/valli_presentation) | LaTeX/PDF/DOCX/Markdown manuscript (`NeuroAlign_LDM_Paper.*`), BibTeX, generated diagrams, 16:9 defense slide decks (`.pptx` & interactive HTML), and evaluation report `.docx` |
| **11. Asset & Paper Scripts** | [`scripts/`](scripts) | Scripts that generated the paper, slides, figures, dashboards, and fact-verification manifests |
| **12. Tests & Notebooks** | [`tests/`](tests), [`notebooks/`](notebooks) | 11 `pytest` suites covering splits, preprocessing, dataloaders, flow prior, multi-subject adapters, generation, metrics, offline demos, and paper integrity; plus raw inspection notebook (`01_inspect_raw_sub08.ipynb`) |
| **13. Target Metadata** | [`data/targets/`](data/targets) | Frozen concept splits (`splits.json`), OpenCLIP normalization stats (`clip_vith14_norm_stats.json`), image luminance/contrast (`image_lum_contrast.npz`), and layout PCA (`vae_pca256_model.joblib`) |

---

## How the Model Works (Pipeline Overview)

NeuroAlign-LDM is trained and evaluated in 8 strict, leak-free phases (test data locked by SHA-256 until Phase 8):

1. **Preprocessing (Phases 1–3)**: `1,000 Hz` -> `200 Hz`, `[0.1, 40.0] Hz` bandpass, `50/100 Hz` notch, baseline correction (`-200..0 ms`), ICA artifact removal, and MVNN whitening across 10 subjects (`sub-01`..`sub-10`), producing `(63, 200)` epochs over `-200..800 ms`. Disjoint concept splits: `1,454` train / `200` val / `200` test concepts.
2. **EEG Hygiene (Phase 4A, [`hygiene_aes.py`](src/models/hygiene_aes.py))**:
   - `Noise2NoiseDAE`: 1D-Conv denoising autoencoder.
   - `ArtifactAnomalyAE`: Flags noisy single trials (`2.59%` flagged on `sub-08` test).
3. **Early Structural Layout Pathway (Phase 4B, [`layout_vae.py`](src/models/layout_vae.py))**:
   - `EarlyLayoutMLP`: Maps `50–250 ms` early EEG to PCA-256 / `4x16x16` Stable Diffusion VAE latents for coarse spatial structure.
4. **Semantic Alignment (`BrainCLIP`, Phase 4C & 5, [`brain_clip.py`](src/models/brain_clip.py), [`adapters.py`](src/models/adapters.py))**:
   - ~2.5M-parameter Spatiotemporal Transformer (`0–600 ms`, `T=120`) projecting `(63, 120)` EEG into L2-normalized `1024`-D OpenCLIP ViT-H/14 space.
   - Multi-subject training pairs a shared backbone with per-subject `SpatiotemporalSubjectAdapter` layers (`4,284` params/subject), plus `LowRankResidualAdapter` and `FiLMAdapter` for Leave-One-Subject-Out (LOSO) few-shot calibration.
5. **Conditional Rectified Flow Prior (Phase 6, [`flow_prior.py`](src/models/flow_prior.py))**:
   - ~10.9M-parameter 6-block `AdaLNZeroBottleneckBlock` MLP trained with rectified flow matching to map unit-norm Brain-CLIP vectors into the raw `1024`-D ViT-H/14 target manifold (mean norm `~22.20`), sampled with a 15-step Euler ODE (`w_prior=1.5`, `n_samples=8`). Trajectory dispersion `u_flow` serves as an uncertainty predictor.
6. **Dual-Pathway Diffusion Reconstruction (Phases 7–8, [`generate_ldm.py`](src/eval/generate_ldm.py))**:
   - Conditions `runwayml/stable-diffusion-v1-5` + `IP-Adapter` (`25` DDIM steps, `cfg_scale=7.0`, `ip_adapter_scale=1.0`) on the Flow Prior embedding.
   - Optional **Dual-Pathway SDEdit** (`t_init=0.85`) initializes diffusion from the Early Layout VAE latent.

---

## Locked Phase 8 Headline Results (`sub-08`, `N=200` Unseen Concepts)

Full numbers and confidence intervals are in [`outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md`](outputs/final_bundle_phase8_test/FINAL_TEST_REPORT.md).

- **Zero-Shot 200-Way Retrieval (`sub-08` Fine-Tuned)**:
  - `k=1` (single trial): `12.00%` Top-1 (`89.02%` 2-Way, `32.50%` Top-5)
  - `k=4`: `27.00%` Top-1 (`94.56%` 2-Way, `55.50%` Top-5)
  - `k=16`: `42.00%` Top-1 (`96.82%` 2-Way, `69.00%` Top-5)
  - `k=80`: `42.00%` Top-1 (`97.38%` 2-Way, `76.00%` Top-5); 5-seed ensemble reaches `44.50%` Top-1.
- **Biological Saliency**: Posterior-17 / Frontal-6 gradient saliency ratio = `3.33x`.
- **Reconstruction (`k=80`, Dual-Pathway SDEdit `t=0.85`)**:
  - `PixCorr64`: `0.1790` | `SSIM`: `0.3232` | `ViT-L/14 Cos`: `0.6033` | `ViT-L/14 2-Way`: `80.54%` | `AlexNet(5) 2-Way`: `92.31%`
  - Shuffled EEG control: `ViT-L/14 2-Way = 49.41%`.

---

## Getting Started (No Training Required)

All trained checkpoints already embed their architecture and inference hyperparameters (`model_kwargs`, `model_config`, `locked_inference`, `threshold`), so you can run inference immediately without training any epochs.

### 1. Environment Setup

> **Note for non-Windows / CPU-only machines:** [`requirements.txt`](requirements.txt) lists PyTorch `cu124` wheels originally used on RTX 4050 (Windows). On macOS or CPU-only Linux, install standard PyTorch first, then the remaining packages.

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# On macOS / CPU-only machines:
pip install torch torchvision
pip install mne numpy scipy scikit-learn pandas matplotlib seaborn pyyaml joblib pillow tqdm diffusers transformers accelerate safetensors pytest streamlit python-docx python-pptx reportlab pypdf

# Or on CUDA 12.4 Linux/Windows:
# pip install -r requirements.txt

pip install -e . --no-deps
```

### 2. Run Zero-GPU Live Model Verification (CPU, < 5 seconds)

Runs `BrainCLIP`, `RectifiedFlowPrior`, `EarlyLayoutMLP`, and `ArtifactAnomalyAE` live on CPU against the 20-trial test pack:

```bash
python outputs/final_bundle_phase8_test/run_cpu_demo_final.py
```

### 3. Launch Offline Interactive Demos & Dashboards

- **Streamlit Showcase App** (ERP/topomaps, Top-5 retrieval, CFG/Rep sliders, Shuffled/Noise/Oracle controls):
  ```bash
  streamlit run app/demo.py
  ```
- **Model Evaluation Dashboard** (no server needed): open [`outputs/model_dashboard/index.html`](outputs/model_dashboard/index.html) in any browser.
- **Final Test Bundle Viewer & RSVP Game**: open [`outputs/final_bundle_phase8_test/present_final.html`](outputs/final_bundle_phase8_test/present_final.html) or [`outputs/final_bundle_phase8_test/rsvp_panel_game.html`](outputs/final_bundle_phase8_test/rsvp_panel_game.html).

### 4. Run Unit Tests

```bash
pytest -q
```

---

## Note on Large Data & Live Diffusion Generation

- **Excluded from Git (exceeds GitHub's 100 MB/file & 2 GB repo limits)**:
  - Raw/preprocessed 10-subject EEG arrays (`data/processed/`, ~29 GB), stimulus images (`data/imgs/`), cached `.npy` target tensors (`data/targets/*.npy`), local `.venv/`, and raw 200-concept reconstruction dumps (`outputs/reconstructions/`, ~991 MB).
  - Precomputed showcase renders and portable test packs are included in `outputs/demo_cache/` and `outputs/final_bundle_phase8_test/`.
- **Live Pixel Diffusion (`src/eval/generate_ldm.py`)**:
  - `DualPathwayLDMGenerator` loads `runwayml/stable-diffusion-v1-5` + `h94/IP-Adapter` from Hugging Face and currently enforces `cuda` (`float16`, ~2.8 GB peak VRAM on RTX 4050). Running live Stable Diffusion decoding on macOS MPS or CPU requires modifying the CUDA check in `src/eval/generate_ldm.py`.

---

## Full Retraining Pipeline Order (Optional)

If you download/mount the full THINGS-EEG2 dataset into `data/` (configured via [`configs/paths.yaml`](configs/paths.yaml)), the full end-to-end training & audit order is:

1. **Splits, Targets & SD 1.5 Benchmark**:
   `python -m src.data.make_splits && python -m src.data.cache_targets && python -m src.eval.bench_sd15`
2. **Preprocessing & Biological Audit**:
   `python -m src.data.preprocess_subject --subject sub-08 && python -m src.eval.stage1_audit`
3. **Hygiene, Layout & Pilot Brain-CLIP (`sub-08`)**:
   `python -m src.train.train_hygiene && python -m src.train.train_layout && python -m src.train.train_brain_clip`
4. **Multi-Subject & LOSO**:
   `python -m src.train.train_multisubject && python -m src.train.train_loso`
5. **Rectified Flow Prior**:
   `python -m src.train.train_flow_prior`
6. **Diffusion Generation & Locked Phase 8 Test**:
   `python -m src.eval.generate_ldm && python -m src.eval.evaluate_test`
