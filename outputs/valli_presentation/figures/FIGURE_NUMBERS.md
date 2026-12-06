# FIGURE_NUMBERS.md — Ground-Truth Provenance for Every Plotted Number

Every figure under `outputs/valli_presentation/figures/` is generated solely from verified repository artifacts.

| Figure | Metric / Item | Value | Source File | Notes |
| --- | --- | --- | --- | --- |
| stimuli_mosaic_12 | n_concepts_shown | 12 | `data/targets/splits.json` | Fixed-seed validation sample |
| hero_strip | showcase_concept | 00002_antelope | `outputs/demo_cache/demo_index.json` | Unseen test idx 1 |
| D1 | stimulus_on_blank_ms | 100 ms ON / 100 ms blank (5 Hz) | `configs/preprocess.yaml` | Gifford et al. 2022 |
| D2 | splits_counts | 1,454 train / 200 val / 200 test concepts | `data/targets/splits.json` |  |
| D3 | concepts | 00002_antelope, 00009_bassoon, 00013_bench, 00014_bike, 00015_birthday_cake, 00018_bok_choy | `outputs/demo_cache/demo_index.json` |  |
| R1 | nice_benchmark_top1 | 13.8% 200-way test | `Song et al., ICLR 2024 (THINGS-EEG2)` |  |
| E1 | channel_check_test_k80 | 17ch=9.0%, 63ch=6.0%, lum=0.5% | `outputs/metrics/sub-08_phase3_audit.json` | One-off Phase 3 Ridge diagnostic |
| E2 | noise_ceiling_peaks | default=0.3917, no_ica=0.3738, no_base=0.3702, no_mvnn=0.7507 | `outputs/metrics/sub-08_phase3_audit.json` |  |
| P1 | phase6_pairs_and_gate_a | 581,600 pairs; Gate A 2.267 GB / 2.90 s/img (bs=2) | `src/train/train_flow_prior.py & phase7_val_sweep.json` |  |
| P2 | brain_clip_slice | all63 x [40:160] (0-600 ms, 120 samples) | `configs/stage_brain_clip.yaml` |  |
| M1 | phase8_peak_vram | 3.93 GB | `outputs/metrics/phase8_test_reconstruction_ladder.json` |  |
| A1 | sub08_val_vs_test | val_ft=30.00%; test_k80_ft=42.00%, test_k80_ens=44.50% | `phase5_unified_val.json & phase8_test_retrieval_biology.json` |  |
| A2 | loso_val_k4 | K0=10.75%, K20=7.36%, K50=10.58%, K200_spatio=12.88% | `outputs/metrics/phase5_loso_val.json` |  |
| A3 | shown_test_indices | [183, 144, 128, 180, 36, 42] | `outputs/reconstructions/test_locked/` | Fixed seed=42 selection with labelled failure |
| A4 | bag_vitl14_2way | 0.613 | `outputs/metrics/phase8_test_reconstruction_ladder.json` |  |
| B5 | note | No beta-VAE trained; compares direct1024 vs PCA-256 + SDEdit examples | `outputs/metrics/sub-08_phase4b_layout.json` |  |
| B10 | raw_vs_dae_k1 | raw=10.82%, dae=2.12% | `pilot_audit_full.json` |  |
| B18 | n_rungs | 10 | `outputs/metrics/phase8_test_reconstruction_ladder.json` |  |
