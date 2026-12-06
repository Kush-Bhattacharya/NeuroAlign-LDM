"""Part 2 of the upgraded NeuroAlign-LDM Working Paper: Sections 5.5-10, CRediT, Citation, References, Appendices A-F."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from src.utils.paths import PATHS


def _load(name: str) -> Any:
    return json.loads((PATHS.metrics / name).read_text(encoding="utf-8"))


def build_part2_blocks() -> List[Dict[str, Any]]:
    """Build Sections 5.5-10, CRediT, Suggested Citation, References, and Appendices A-F."""
    p5hw = _load("phase5_hardware_benchmark.json")
    p5qc = _load("phase5_subject_qc_table.json")
    p5u = _load("phase5_unified_val.json")
    p5l = _load("phase5_loso_val.json")
    p5e = _load("phase5_ensemble_val.json")
    p5_audit = json.loads((PATHS.outputs / "pilot_bundle_phase5_multisubject" / "phase5_audit_full.json").read_text(encoding="utf-8"))
    p6v = _load("phase6_flow_prior_val.json")
    p6a = json.loads((PATHS.outputs / "pilot_bundle_phase6_flow_prior" / "phase6_audit_full.json").read_text(encoding="utf-8"))["checks"]
    p7a = json.loads((PATHS.outputs / "pilot_bundle_phase7_generation" / "phase7_audit_full.json").read_text(encoding="utf-8"))

    p8r = _load("phase8_test_retrieval_biology.json")
    p8l = _load("phase8_test_reconstruction_ladder.json")
    p8u = _load("phase8_test_uncertainty_memorization.json")
    man = json.loads((PATHS.outputs / "final_bundle_phase8_test" / "reproducibility_manifest_final.json").read_text(encoding="utf-8"))

    bag = p8l["comparisons_and_bag"]
    rungs = p8l["rungs"]
    rs = p8r["rep_sweep_10sub"]
    sc = p8r["sub08_rep_comparison"]
    bio = p8r["biological_audits_sub08"]
    lo = p8r["loso_sub10_test"]
    am = p8u["anti_memorization"]
    unc = p8u["uncertainty_and_snr"]
    sem_t = p8r["semantic_distance_test"]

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

    def alg(num: int, title: str, ref_id: str, inputs: str, outputs: str, steps: List[str]) -> None:
        blocks.append({
            "type": "algorithm",
            "num": num,
            "id": ref_id,
            "title": title,
            "inputs": inputs,
            "outputs": outputs,
            "steps": steps,
        })

    # ---------------- SECTION 5.5: PHASE 5 ----------------
    h2("5.5 Phase 5: 10-Subject Scaling, Cyclic Latin Batching, LOSO, and Ensemble", "sec_p5")
    p(
        f"Scaling across sub-01 through sub-10 (~13.6 GB float16 EEG) initially risked RAM exhaustion and uneven mini-batches. "
        f"Streaming worker throttling (4 -> 2 workers on sub-09/10) stabilized memory, while throughput profiling selected batch size = {p5hw['optimal_batch_size']} "
        f"at {p5hw['samples_per_sec']:.1f} samples/s ({p5hw['peak_vram_gb']:.2f} GB VRAM). Crucially, greedy batch sampling skewed subject representation; "
        f"[ref:alg_latin] formalizes our exact O(N) Cyclic Latin SubjectBalancedConceptUniqueSampler guaranteeing zero duplicate concepts per batch and subject count balance "
        f"|count_max - count_min| <= 1 across all epochs (tests/test_multisubject.py, 4/4 passed)."
    )
    alg(
        num=1,
        title="O(N) Cyclic Latin Subject-Balanced Concept-Unique Batch Sampler",
        ref_id="alg_latin",
        inputs="Concept IDs C in {0..1453}, Subject IDs S in {0..9}, repetitions R = 4, batch size B = 512, epoch seed s",
        outputs="Epoch sequence of batches M_1..M_K with zero concept duplicates and |count_max - count_min| <= 1 per subject",
        steps=[
            "Partition all trial indices into buckets B[c, s] for each concept c and subject s; shuffle within each bucket using seed s.",
            "Set g <- gcd(|C|, |S|) and block_passes <- |S| / g; generate independent random permutations pi_C of C and pi_S of S.",
            "Initialize cursor matrix cursors[c, s] <- 0.",
            "For phase = 0 to g - 1 do: for step t = 0 to (R * block_passes * |C|) - 1 do:",
            "    Assign c_t <- pi_C[t mod |C|] and s_t <- pi_S[(t + phase) mod |S|] (cyclic coprime traversal covers every (c, s) cell exactly once per pass).",
            "    Emit stream[t] <- B[c_t, s_t][cursors[c_t, s_t]]; increment cursors[c_t, s_t] <- cursors[c_t, s_t] + 1.",
            "Slice stream[0..T) into contiguous chunks of size B = 512 (guaranteed unique concepts because B <= |C|), shuffle intra-batch order, then shuffle batch order.",
        ],
    )
    p(
        "To absorb cross-subject anatomy and latency shifts without diluting shared semantics, each subject receives a zero-residual SpatiotemporalSubjectAdapter "
        "(depthwise k=5 temporal conv + 1×1 spatial mixer; 4,284 params). For low-trial few-shot adaptation, we further evaluate LowRankResidualAdapter (504 params) "
        "and FiLMAdapter (126 params; [cite:perez2018film]) per [ref:eq_adapters]:"
    )
    eq("eq_adapters")
    p(
        f"Unified 10-subject training ([ref:fig_p5u], 2.64 GB VRAM) lifted 10-subject mean validation retrieval to {p5u['unified_val']['mean_k4']['top1']:.2f}% Top-1 / "
        f"{p5u['unified_val']['mean_k4']['top5']:.2f}% Top-5 (k=1: {p5u['unified_val']['mean_k1']['top1']:.2f}%), and lifted sub-08 by +8.27 pp from 21.73% pilot to "
        f"{p5u['sub08_before_finetune']['k4']['top1']:.2f}% unified and {p5u['sub08_after_finetune']['k4']['top1']:.2f}% after 5-epoch fine-tuning ({p5u['sub08_after_finetune']['k4']['top5']:.2f}% Top-5, "
        f"k=1: {p5u['sub08_after_finetune']['k1']['top1']:.2f}%). Cross-subject Representational Similarity Analysis (RSA) [cite:kriegeskorte2008rsa] averaged {p5_audit['cross_subject_mean_offdiag_cosine']:.4f}, "
        f"confirming shared semantic organization across observers. Because multi-subject layout regression (sub-08 PixCorr 0.1885) underperformed Phase 4B's single-subject "
        f"visual17_mlp_pca256 (0.2540), single-subject layout remained locked for sub-08."
    )
    fig("outputs/figures/phase5_unified_learning_curves.png", "Phase 5 unified 10-subject Brain-CLIP validation learning curves.", "Visual Key: 10-subject mean and sub-08 Top-1 validation trajectories versus single-subject pilot and fine-tuning gain.", "Takeaway: Pooling 10 participants improves sub-08 k=4 Top-1 by +8.27 pp (21.73% -> 30.00%) with convergent cross-subject RSA (0.5173).", ref_id="fig_p5u")
    p(
        f"In 9-vs-1 Leave-One-Subject-Out (LOSO) evaluation on held-out sub-10 ([ref:fig_p5l]), zero-shot transfer reached {p5l['zero_shot']['identity']['k4']['top1']:.2f}% "
        f"(Identity) and {p5l['zero_shot']['mean_adapter']['k4']['top1']:.2f}% (MeanAdapter, 21.5× chance). Few-shot calibration across 3 seeded draws with fresh Ledoit-Wolf MVNN "
        f"exposed an important finite-sample trap at K=20 trials: noisy 63×63 covariance estimation depressed FiLM Top-1 to {p5l['calibration']['film_K20']['k4_top1_mean']:.2f}% "
        f"(LowRank {p5l['calibration']['lowrank_K20']['k4_top1_mean']:.2f}%) before recovering at K=50 ({p5l['calibration']['film_K50']['k4_top1_mean']:.2f}%) and reaching "
        f"{p5l['calibration']['spatiotemporal_K200']['k4_top1_mean']:.2f}% at K=200. Meanwhile, a 5-seed concept-bootstrapped ensemble [cite:efron1993bootstrap] (80% concept draws = 1,163 concepts/member; [ref:fig_p5e]) "
        f"improved 10-sub mean from {p5e['single_member_avg_k4']['top1']:.2f}% -> {p5e['ensemble_mean_k4']['top1']:.2f}% (sub-08: {p5e['sub08_ensemble_k4']['top1']:.2f}%, 2-way 93.34%), "
        f"though ensemble disagreement u_{{pred}} weakly anticipated failure (AUROC = {p5e['uncertainty_sub08_k4']['failure_auroc']:.3f})."
    )
    fig("outputs/figures/phase5_loso_calibration_curve.png", "Phase 5 held-out sub-10 LOSO transfer and few-shot calibration.", "Visual Key: Zero-shot Identity/MeanAdapter baselines versus K in {20, 50, 200} FiLM, LowRank, and Spatiotemporal calibration curves.", "Takeaway: Zero-shot generalizes at 21.5× chance (10.75%), whereas K=20 shrinkage estimation causes overfitting unless K >= 50.", ref_id="fig_p5l")
    fig("outputs/figures/phase5_ensemble_uncertainty_val.png", "Phase 5 5-seed concept-bootstrapped ensemble validation profile.", "Visual Key: Single-seed vs. 5-seed ensemble Top-1 accuracy across 10 subjects paired with ensemble disagreement u_{pred} separation.", "Takeaway: Ensembling raises mean accuracy by +2.26 pp, while discriminative u_{pred} remains near chance (AUROC 0.512) for predicting image failures.", ref_id="fig_p5e")

    # ---------------- SECTION 5.6: PHASE 6 ----------------
    h2("5.6 Phase 6: Noise-Regularized Rectified Flow Prior & Iterative Fixes (Gate D)", "sec_p6")
    p(
        "Contrastive Brain-CLIP embeddings inhabit the unit hypersphere (norm 1.0, effective rank ~35.1–48.9), whereas SD 1.5 IP-Adapter expects unnormalized "
        "OpenCLIP ViT-H/14 features with mean L2 norm 22.2000 ± 1.1509 and effective rank 232.1. To restore target geometry and match N(0, I) noise scale under "
        "Rectified Flow matching [cite:liu2023rectified,lipman2023flow] z_{t} = (1 - t)x_{0} + t z_{1}^{scaled}, [ref:eq_coord_scale] applies exact isotropic coordinate scaling:"
    )
    eq("eq_coord_scale")
    p(
        f"A 10,920,192-parameter Residual-MLP RectifiedFlowPrior (depth = 6, hidden = 1024, bottleneck = 320, cond_drop = 0.10, logit-normal t) was trained for 35 epochs "
        f"on 581,600 multi-subject embeddings. Because unseen EEG conditioning decays in cosine similarity (val k=4: {p6v['noise_calibration']['cos_val_k4_mean']:.5f}; k=1: "
        f"{p6v['noise_calibration']['cos_val_k1_mean']:.5f}) compared to training pairs ({p6v['noise_calibration']['cos_train_clean']:.5f}), solving for empirical Gaussian "
        f"conditioning noise sigma_{{cond}} = {p6v['noise_calibration']['calibrated_sigma_cond']:.5f} (aligning train cosine at {p6v['noise_calibration']['cos_train_after_sigma']:.5f}) "
        f"improved held-out sub-08 retrieval from 10.95% to 11.57% [Validation] ([ref:fig_p6lc])."
    )
    p(
        "Three critical training safeguards resolved divergence: (1) adding centered Masked-InfoNCE (0.55) + centered direction loss (1.00) in [ref:eq_flow_loss] plus spherical "
        "averaging prevented Euclidean norm shrinkage (24.1 -> 17.7) and retrieval collapse (22.65% -> 8.88%); (2) predicting bounded velocity v_{theta} avoided (1 - t)^{-1} division "
        "explosions observed under direct z_{1} regression (norm 52.56); and (3) step-wise CFG norm-rescaling [cite:ho2022cfg] (factor 0.85, 15 Euler steps) prevented guidance overshoot per [ref:eq_flow_ode]:"
    )
    eq("eq_flow_loss")
    eq("eq_flow_ode")
    fig("outputs/figures/phase6_flow_prior_learning_curves.png", "Phase 6 Rectified Flow Prior optimization and noise calibration curves.", "Visual Key: Velocity MSE / contrastive trajectory losses alongside conditioning perturbation calibration sigma_{cond} = 0.02121.", "Takeaway: Noise regularization + centered contrastive flow prevents norm collapse and improves held-out validation retrieval.", ref_id="fig_p6lc")
    p(
        f"Across Gate D (18/18 tests passed), the prior lifted effective spectral rank from 48.9 -> 65.2 and slashed Fréchet CLIP Distance (FCD) [cite:heusel2017fid] from 634.8 -> 279.6 "
        f"([ref:fig_p6norm]), obeyed EEG conditioning cleanly (Real {p6a['check4_condition_obedience']['real_val_200way']['top1']:.2f}% vs. Shuffled {p6a['check4_condition_obedience']['shuffled_val_200way']['top1']:.2f}% "
        f"vs. Noise {p6a['check4_condition_obedience']['noise_val_200way']['top1']:.2f}%), stratified retrieval confidence monotonically via K=8 ODE variance u_{{flow}} ([ref:fig_p6unc], AUROC = 0.611), "
        f"and boosted a 6-image validation SD 1.5 smoke check ([ref:fig_p6smoke]) in independent CLIP cosine from 0.128 -> 0.456."
    )
    fig("outputs/pilot_bundle_phase6_flow_prior/figures/check3_norm_rank_restoration.png", "Gate D Check 3 [Val]: Pareto restoration of OpenCLIP norm and manifold rank.", "Visual Key: Compares Raw Brain-CLIP versus Rectified Flow Prior outputs on target L2 norm (~22.2), effective rank, and FCD.", "Takeaway: Restores target cone norm and raises spectral rank (48.9 -> 65.2), cutting Fréchet CLIP Distance in half (634.8 -> 279.6).", ref_id="fig_p6norm")
    fig("outputs/pilot_bundle_phase6_flow_prior/figures/check5_prior_uncertainty.png", "Gate D Check 5 [Val]: Flow ODE trajectory dispersion u_{flow} validation.", "Visual Key: Validation 200-way retrieval stratified across quintiles of K=8 Euler ODE sample spread u_{flow}.", "Takeaway: Retrieval accuracy declines monotonically from 33.33% (Q1) to 13.01% (Q5) with AUROC = 0.611.", ref_id="fig_p6unc")
    fig("outputs/pilot_bundle_phase6_flow_prior/figures/check6_val_prior_sd15_smoke.png", "Gate D Check 6 [Val]: Qualitative 6-image validation SD 1.5 smoke comparison.", "Visual Key: Ground truth alongside Raw Brain-CLIP direct renders versus Rectified Flow Prior conditioned generations.", "Takeaway: Eliminates blurry mode collapse and elevates independent CLIP cosine from 0.128 to 0.456.", ref_id="fig_p6smoke")

    # ---------------- SECTION 5.7: PHASE 7 ----------------
    h2("5.7 Phase 7: Dual-Pathway SD 1.5 + IP-Adapter + SDEdit & Non-Circular Tuning", "sec_p7")
    p(
        "To eliminate evaluation circularity completely, IndependentImageEvaluator (src/eval/metrics.py) withholds OpenCLIP ViT-H/14 entirely and scores 512×512 images across "
        "PixCorr_{64}, PixCorr_{425}, SSIM [cite:wang2004ssim], OpenAI CLIP ViT-L/14 [cite:radford2021clip], Inception-v3 [cite:szegedy2016inception], AlexNet layers 2/5 [cite:krizhevsky2012alexnet], "
        "EfficientNet-B1 [cite:tan2019efficientnet], and ResNet50_ImageNetV2 [cite:he2016resnet] (substituting for offline torch.hub SwAV weights [cite:caron2020swav]). "
        "Note per src/eval/generate_ldm.py that EarlyLayoutMLP predicts z_{lay}^{(4×16×16)} directly inside pre-scaled SD-VAE space (scaling factor 0.18215 already applied at caching), "
        "so bilinear upsampling to 64×64 enters SDEdit [cite:meng2022sdedit] directly ([ref:eq_sdedit]) alongside empty-text Classifier-Free Guidance [cite:ho2022cfg,song2021ddim] ([ref:eq_sd_cfg]):"
    )
    eq("eq_sdedit")
    eq("eq_sd_cfg")
    p(
        "Stratified 50-concept validation sweeps (val_sweep_50, Q1–Q4 balanced across semantic distance; 22/22 unit tests) locked three frozen parameters strictly prior to test evaluation: "
        "(1) w_{prior} = 1.5, K = 8, norm_mode = 'raw' (78.78% ViT-L/14 2-way); (2) SDEdit initiation t_{init} = 0.85 ([ref:fig_p7t], PixCorr_{64} 0.1614, SSIM 0.3089, ViT-L/14 77.27%) alongside "
        "t_{init} = 1.00 semantic optimum (78.78%); and (3) SD 1.5 CFG w_{sd} = 7.0, ip_adapter_scale = 1.0 ([ref:fig_p7cfg], 78.86% ViT-L/14). [ref:alg_infer] formalizes the full frozen "
        "dual-pathway generation and 8-seed ambiguity protocol, feeding Brain-Attributable Gain ([ref:eq_bag]) and our three uncertainty metrics ([ref:eq_uncertainty]):"
    )
    alg(
        num=2,
        title="Dual-Pathway NeuroAlign-LDM Inference & 8-Seed Ambiguity Estimation (u_img)",
        ref_id="alg_infer",
        inputs="Clean EEG epoch X in R^{63×200}, fine-tuned BrainCLIP f_{eeg}, EarlyLayoutMLP + PCA^{-1}, FlowPrior v_{theta}, frozen SD 1.5 + IP-Adapter, S=8 seeds",
        outputs="Reconstructed image set {I_1..I_S}, semantic ambiguity score u_{img}, flow spread u_{flow}, spatial variance heatmap V(H,W)",
        steps=[
            "Late Semantic Stream (0–600 ms): Compute normalized Brain-CLIP embedding c_{eeg} <- f_{eeg}(X[:, 40:160]) in S^{1023}.",
            "Sample K = 8 Gaussian priors x_0^{(k)} ~ N(0, I_{1024}) and integrate 15-step norm-rescaled CFG Euler ODE ([ref:eq_flow_ode]) with w_{prior}=1.5 to obtain z_1^{(k)} = z_1^{ODE}/s_{coord}.",
            "Compute trajectory dispersion u_{flow} <- 1 - (1/K) sum_k (c_hat_k^T c_bar), and spherical-mean raw prior condition c_{prior} <- ||c_bar||^{-1} c_bar * mean(||z_1^{(k)}||_2).",
            "Early Layout Stream ([50, 250] ms, 17 posterior ch): Predict z_{lay} <- PCA_{256}^{-1}(MLP(X_{vis17, 50:90})) and bilinearly upsample to z_{64} in R^{4×64×64}.",
            "If t_{init} < 1.0 (deployed 0.85), initialize noisy latent z_{t_0} <- sqrt(alpha_bar_{t_0}) z_{64} + sqrt(1 - alpha_bar_{t_0}) eps_s via DDIM scheduler at active step index floor((1 - t_{init})*25).",
            "Run 25-step DDIM denoising (empty text prompt CFG w_{sd} = 7.0, IP-Adapter scale = 1.0) across S = 8 seeds s in {1000..1007} and decode RGB images I_s.",
            "Withhold training ViT-H/14; compute 8 OpenAI CLIP ViT-L/14 unit embeddings phi_L(I_s) and return u_{img} = 1 - (1/S) sum_s phi_L(I_s)^T phi_bar plus pixel-wise variance V(H,W).",
        ],
    )
    eq("eq_bag")
    eq("eq_uncertainty")
    fig("outputs/figures/phase7_sdedit_tinit_sweep.png", "Phase 7 Stage 7.2 SDEdit initiation strength sweep [Validation].", "Visual Key: Structural PixCorr/SSIM versus independent ViT-L/14 and Inception-v3 2-way accuracy across t_{init} in [0.55, 1.00].", "Takeaway: Locks t_{init} = 0.85 as the dual-pathway structural-semantic elbow alongside unconstrained semantic t_{init} = 1.00.", ref_id="fig_p7t")
    fig("outputs/figures/phase7_cfg_sweep.png", "Phase 7 Stage 7.3 SD 1.5 Classifier-Free Guidance sweep [Validation].", "Visual Key: Independent semantic and pixel fidelity curves across w_{sd} in {1.5, 3.0, 5.0, 7.0}.", "Takeaway: Locks w_{sd} = 7.0 and ip_adapter_scale = 1.0 cleanly prior to opening the locked test set.", ref_id="fig_p7cfg")
    p(
        f"Across the 6-way val_sweep_50 attribution ladder ([ref:fig_p7grid]), locked NeuroAlign achieved {p7a['bag_and_wilcoxon']['clip_vitl14_2way']['locked']:.2f}% OpenAI ViT-L/14 2-way "
        f"(BAG = {p7a['bag_and_wilcoxon']['clip_vitl14_2way']['bag_vs_shuffled']:.3f}, Wilcoxon p = 1.39×10^{{-6}}). Across 400 validation renders (8 seeds; [ref:fig_p7amb], [ref:fig_p7unc]), "
        f"8-seed u_{{img}} achieved failure AUROC = {p7a['uncertainty_audit']['u_img_clip_spread']['bottom25_failure_auroc']:.3f} (r = -0.431, p = 0.0018), outperforming u_{{flow}} "
        f"({p7a['uncertainty_audit']['u_flow_ode']['bottom25_failure_auroc']:.3f}) and u_{{pred}} ({p7a['uncertainty_audit']['u_pred_ensemble']['bottom25_failure_auroc']:.3f})."
    )
    fig("outputs/figures/phase7_val_attribution_grid.png", "Phase 7 Gate E 6-way validation visual attribution grid.", "Visual Key: Side-by-side comparison spanning Ground Truth, Early Layout VAE, No-Prior, Locked NeuroAlign, Shuffled/Noise controls, and Oracle CLIP.", "Takeaway: Visually confirms semantic object recovery strictly on real EEG conditioning versus incoherent shuffled and noise floors.", ref_id="fig_p7grid")
    fig("outputs/figures/phase7_val_ambiguity_maps.png", "Phase 7 8-seed pixel variance ambiguity maps [Validation].", "Visual Key: Multi-seed spatial standard deviation heatmaps distinguishing stable object layout from stochastic background hallucination.", "Takeaway: Confident neural predictions stay visually consistent across seeds, whereas ambiguous trials show high structural divergence.", ref_id="fig_p7amb")
    fig("outputs/figures/phase7_uncertainty_downstream.png", "Phase 7 downstream reconstruction failure calibration [Validation].", "Visual Key: ROC curves and scatter correlations comparing u_{pred}, u_{flow}, and u_{img} for detecting bottom-25% validation failures.", "Takeaway: 8-seed generative spread u_{img} (AUROC = 0.769) substantially outperforms discriminative u_{pred} (0.570).", ref_id="fig_p7unc")

    h2("5.8 Phase 8: Locked One-Shot 200-Concept Test Protocol", "sec_p8")
    p(
        "With all parameters frozen and sub-08/test_eeg.npy SHA-256 verified unchanged, Phase 8 ran a single-pass audit: (1) matched k in {1, 4, 16, 80} multi-subject retrieval, "
        "held-out sub-10 LOSO transfer, semantic quartile stratification, Posterior-17 masking, gradient saliency, and 16,000-trial Anomaly-AE screening; (2) the 10-rung 200-concept "
        "reconstruction ladder with 1,000-bootstrap 95% confidence intervals [cite:efron1993bootstrap] and two-sided paired Wilcoxon tests [cite:wilcoxon1945individual]; and "
        "(3) 8-seed ambiguity maps, SNR decoupling audits, and 14,540-image anti-memorization checks."
    )

    # ---------------- SECTION 6: RESULTS ----------------
    h1("6. Comprehensive Results (Pre-Lock Validation vs. Locked Test)", "sec_results")
    h2("6.1 Pre-Lock Validation Ladder (val_sweep_50, N = 50)", "sec_res_val")
    tbl(
        ["Validation Condition (val_sweep_50, N=50)", "PixCorr_{64}", "SSIM", "ViT-L/14 2-Way (%)", "Inception 2-Way (%)", "AlexNet(5) 2-Way (%)", "EffNet-B1 Dist"],
        [
            ["1. Early Layout VAE Only", "0.3339", "0.4626", "51.22", "50.61", "54.94", "1.0002"],
            ["2. Raw Brain-CLIP Direct (No Prior)", "0.0293", "0.2240", "61.22", "55.39", "79.84", "0.9555"],
            ["3. Locked NeuroAlign (val_sweep_50)", "0.0700", "0.2692", "79.31", "62.57", "85.80", "0.9056"],
            ["4. Shuffled EEG Control", "0.0071", "0.2427", "50.45", "50.08", "51.06", "0.9848"],
            ["5. Noise EEG Control", "-0.0621", "0.4071", "48.53", "46.04", "51.55", "0.9972"],
            ["6. Oracle OpenCLIP ViT-H/14 Bound", "0.2131", "0.2742", "98.24", "97.63", "99.59", "0.4962"],
        ],
        caption="Pre-lock 6-way non-circular validation attribution ladder on sub-08 val_sweep_50 (k=4, N=50).",
        ref_id="tab_val_ladder",
        bold_rows=[2],
    )

    h2("6.2 Locked One-Shot 200-Concept Test Retrieval & Biological Specificity", "sec_res_test_ret")
    p(
        f"As summarized in [ref:tab_test_ret] and [ref:fig_p8rep], locked 200-way test retrieval scales consistently from single-trial k=1 through full k=80 repetition averages "
        f"(sub-08: 10.70% -> 23.80% -> 38.60% -> {sc['k80']['ensemble_5seed']['200way_top1']['mean']:.2f}% via the 5-seed ensemble, 89.0× chance and >3.2× the 13.80% NICE test reference [cite:song2024nice]). "
        f"The single fine-tuned 10-subject model reaches {sc['k80']['sub08_finetuned']['200way_top1']['mean']:.2f}% Top-1 ({sc['k80']['sub08_finetuned']['200way_top5']['mean']:.2f}% Top-5, {sc['k80']['sub08_finetuned']['2way_top1']['mean']:.2f}% 2-way). "
        f"On held-out LOSO sub-10, zero-shot identity achieves {lo['k4']['zero_shot_identity']['200way_top1']['mean']:.2f}% (k=4) and {lo['k80']['zero_shot_identity']['200way_top1']['mean']:.2f}% (k=80), while "
        f"spatiotemporal calibration (K=200) reaches {lo['k80']['spatiotemporal_K200']['200way_top1']['mean']:.2f}% Top-1 ({lo['k80']['spatiotemporal_K200']['200way_top5']['mean']:.2f}% Top-5)."
    )
    tbl(
        ["Rep Count (k)", "10-Sub Ens Mean", "sub-08 Ridge-63", "sub-08 Pilot (1-Sub)", "sub-08 Fine-Tuned", "sub-08 5-Seed Ens", "sub-08 FT Top-5 / 2-Way"],
        [
            [
                f"k={k}",
                f"{rs[f'k{k}']['ensemble_mean10']['200way_top1']:.2f}%",
                f"{sc[f'k{k}']['ridge_all63']['200way_top1']['mean']:.2f}%",
                f"{sc[f'k{k}']['pilot_1sub']['200way_top1']['mean']:.2f}%",
                f"{sc[f'k{k}']['sub08_finetuned']['200way_top1']['mean']:.2f}%",
                f"{sc[f'k{k}']['ensemble_5seed']['200way_top1']['mean']:.2f}%",
                f"{sc[f'k{k}']['sub08_finetuned']['200way_top5']['mean']:.2f}% / {sc[f'k{k}']['sub08_finetuned']['2way_top1']['mean']:.2f}%",
            ]
            for k in (1, 4, 16, 80)
        ],
        caption="Zero-shot 200-concept locked test retrieval scaling across repetition averages k in {1, 4, 16, 80} (N = 200 concepts).",
        ref_id="tab_test_ret",
        bold_rows=[3],
    )
    fig("outputs/figures/phase8_test_rep_sweep.png", "Locked test 200-way retrieval scaling across k in {1, 4, 16, 80}.", "Visual Key: Multi-model retrieval curves with 95% bootstrap confidence intervals plotted against the 13.80% NICE ICLR 2024 benchmark.", "Takeaway: The deployed 5-seed ensemble reaches 44.50% Top-1 at k=80 (89× chance), more than tripling the published NICE baseline.", ref_id="fig_p8rep")
    p(
        f"Biological test audits confirm genuine occipital cortex grounding ([ref:fig_p8sal]): test gradient saliency yields a Posterior-17 to Frontal-6 ratio of {bio['posterior_to_frontal_ratio']:.2f}×; "
        f"masking inference strictly to 17 visual channels preserves 32.50% Top-1 / 65.00% Top-5 at k=80; and Anomaly-AE flags 2.59% ({bio['anomaly_ae_16k']['n_flagged']}/{bio['anomaly_ae_16k']['n_trials']:,}) "
        f"single trials without altering aggregate k=80 or k=1 accuracy (42.00% vs. 42.00%; 11.50% vs. 11.50%). Semantic distance stratification ([ref:fig_p8dist]) yields Spearman "
        f"rho_{{top1}} = {sem_t['spearman_rho_top1']:.3f} (N = 200, p = {sem_t['spearman_p_top1']:.4f}) on retrieval (Q1: 54.00% vs. Q4: 44.00%) and rho_{{cos}} = {sem_t['spearman_rho_vitl14_cos']:.3f} "
        f"(N = 200, p = 1.85×10^{{-6}}) on ViT-L/14 cosine (2-way: 89.92% Q1 vs. 74.43% Q4), proving non-trivial generalization even to semantically remote holdout objects."
    )
    fig("outputs/figures/phase8_test_scalp_saliency.png", "Locked test scalp gradient saliency topography on sub-08.", "Visual Key: Channel-wise normalized gradient saliency across all 63 sensors mapped atop standard_1005 scalp coordinates.", "Takeaway: Posterior-17 occipito-parietal electrodes carry 3.33× stronger attribution than frontal eye-blink sensors.", ref_id="fig_p8sal")
    fig("outputs/figures/phase8_test_semantic_distance.png", "Locked test accuracy across Q1–Q4 semantic distance quartiles.", "Visual Key: Retrieval Top-1 and ViT-L/14 reconstruction accuracy binned from nearest (Q1) to farthest (Q4) unseen test concepts.", "Takeaway: Farthest unseen objects (Q4) still maintain 44.00% Top-1 retrieval (rho = -0.063, p = 0.374) and 74.43% ViT-L/14 2-way accuracy.", ref_id="fig_p8dist")

    h2("6.3 Master 10-Rung Causal Reconstruction Ladder (N = 200 Locked Test)", "sec_res_test_rec")
    rung_order = [
        ("1. Early Layout VAE Only", "vae_layout_only"),
        ("2. Raw Brain-CLIP Direct (No Prior)", "raw_brain_clip_no_prior"),
        ("3. Phase 4 Pilot (1-Sub) + Flow Prior", "pilot_1sub_flow_prior"),
        ("4. Phase 5 Unified (10-Sub) + Flow Prior", "unified_10sub_flow_prior"),
        ("5. NeuroAlign Semantic (t=1.00, k=80)", "neuroalign_locked_semantic"),
        ("6. NeuroAlign Dual SDEdit (t=0.85, k=80)", "neuroalign_dual_sdedit"),
        ("7. NeuroAlign Matched k=4 (t=1.00)", "neuroalign_matched_k4"),
        ("8. Shuffled EEG Control (Derangement)", "shuffled_eeg"),
        ("9. Gaussian Noise EEG Control", "noise_eeg"),
        ("10. Oracle OpenAI/CLIP Upper Bound", "oracle_clip"),
    ]
    rows_10 = []
    for lbl, rk in rung_order:
        r = p8l["rungs"][rk]
        rows_10.append([
            lbl,
            f"{r['pixcorr_64']['mean']:.3f}",
            f"{r['ssim']['mean']:.3f}",
            f"{r['clip_vitl14_2way']['mean']:.2f}% [{r['clip_vitl14_2way']['ci95_low']:.1f}, {r['clip_vitl14_2way']['ci95_high']:.1f}]",
            f"{r['inception_2way']['mean']:.2f}%",
            f"{r['alexnet5_2way']['mean']:.2f}%",
            f"{r['effnet_b1_dist']['mean']:.3f}",
            f"{r['swav_dist']['mean']:.3f}",
        ])
    tbl(
        ["Condition (N=200 Unseen Test)", "PixCorr_{64}", "SSIM", "ViT-L/14 2-Way [95% CI]", "Inc-v3 2-Way", "AlexNet(5) 2-Way", "EffNet d", "ResNet50 d"],
        rows_10,
        caption="Master 10-rung progressive ablation and honesty control ladder on locked test concepts (N = 200; OpenCLIP ViT-H/14 strictly withheld).",
        ref_id="tab_test_ladder",
        bold_rows=[5],
    )
    p(
        f"[ref:tab_test_ladder] alongside [ref:fig_p8hero] and [ref:fig_p8bag] establish rigorous causal attribution: omitting the Flow Prior drops ViT-L/14 2-way from "
        f"{rungs['neuroalign_locked_semantic']['clip_vitl14_2way']['mean']:.2f}% to {rungs['raw_brain_clip_no_prior']['clip_vitl14_2way']['mean']:.2f}% (p = 1.82×10^{{-19}}), while "
        f"Shuffled and Noise controls drop strictly to 49.41% and 51.35% chance. Brain-Attributable Gain reaches BAG = {bag['clip_vitl14_2way']['bag_locked_vs_shuffled']:.3f} on ViT-L/14 "
        f"2-way (two-sided paired Wilcoxon N = 200, p = 7.83×10^{{-28}} vs. Shuffled; p = 1.83×10^{{-28}} vs. Noise), {bag['alexnet5_2way']['bag_locked_vs_shuffled']:.3f} on AlexNet(5) "
        f"(p = 1.26×10^{{-31}}), and {bag['inception_2way']['bag_locked_vs_shuffled']:.3f} on Inception-v3 (p = 1.19×10^{{-20}}). Adding Early Layout SDEdit (t_{{init}} = 0.85) lifts "
        f"PixCorr_{{64}} significantly from {rungs['neuroalign_locked_semantic']['pixcorr_64']['mean']:.4f} to {rungs['neuroalign_dual_sdedit']['pixcorr_64']['mean']:.4f} "
        f"(BAG = {bag['pixcorr_64']['bag_dual_vs_shuffled']:.3f}, Wilcoxon p = 2.72×10^{{-7}} vs. t=1.00) and SSIM from 0.2934 to 0.3232 (p = 2.37×10^{{-15}}) while keeping 80.54% ViT-L/14 2-way."
    )
    fig("outputs/figures/phase8_test_hero_grid.png", "Locked test reconstruction comparisons across representative unseen concepts.", "Visual Key: Ground Truth, Early Layout, No-Prior, NeuroAlign Semantic & Dual SDEdit, Shuffled/Noise controls, and Oracle upper bound.", "Takeaway: Dual SDEdit combines semantic object identity from Late Brain-CLIP + Flow Prior with spatial composition from Early Layout EEG.", ref_id="fig_p8hero")
    fig("outputs/figures/phase8_test_bag_summary.png", "Locked test Brain-Attributable Gain (BAG) and 95% confidence intervals.", "Visual Key: Normalized neural attribution fraction (Shuffled = 0.0, Oracle = 1.0) across all non-circular low- and high-level vision judges.", "Takeaway: Proves statistically robust brain-driven signal across every independent backbone (BAG 0.613 semantic, 0.925 PixCorr_{64}, p <= 10^{-7}).", ref_id="fig_p8bag")
    p(
        f"Uncertainty and novelty audits ([ref:fig_p8amb], [ref:fig_p8unc], [ref:fig_p8mem]) show that 8-seed image spread u_{{img}} (N = 40) strongly anticipates weak reconstructions "
        f"(Spearman r = {unc['u_img_clip_40']['r_vs_vitl14_cos']:.3f}, p = 1.43×10^{{-5}}, AUROC = {unc['u_img_clip_40']['bottom25_failure_auroc']:.3f}), and u_{{flow}} (N = 200) achieves AUROC = "
        f"{unc['u_flow_200']['bottom25_failure_auroc']:.3f} (Spearman r = {unc['u_flow_200']['r_vs_vitl14_cos']:.3f}, p = 9.43×10^{{-11}}), yet split-half trial SNR does not predict u_{{flow}} "
        f"(r = {unc['u_flow_200']['r_vs_snr_splithalf']:.3f}, p = 0.971). Across 14,540 training images, only {am['n_copies_pixcorr_gt_075']}/200 test generations exceeded 0.75 nearest-train PixCorr."
    )
    fig("outputs/figures/phase8_test_ambiguity_maps.png", "Locked test 8-seed pixel variance ambiguity heatmaps.", "Visual Key: Paired reconstructions and spatial dispersion maps contrast confident decodes against high-ambiguity candidates.", "Takeaway: Visualizes diffusion stochasticity per pixel so reviewers separate grounded contours from generative texture fill-in.", ref_id="fig_p8amb")
    fig("outputs/figures/phase8_test_uncertainty_snr.png", "Locked test failure detection AUROC and EEG SNR decoupling.", "Visual Key: ROC curves for u_{pred}, u_{flow}, and u_{img} alongside u_{flow} scatter against split-half EEG reliability.", "Takeaway: Generative spread (AUROC = 0.810) reliably catches bad generations while remaining orthogonal to raw sensor SNR (r = 0.003).", ref_id="fig_p8unc")
    fig("outputs/figures/phase8_test_memorization_check.png", "Locked test anti-memorization audit against 14,540 training photos.", "Visual Key: Compares test reconstructions against true unseen stimuli and closest-pixel/closest-CLIP training exemplars.", "Takeaway: Only 11/200 generations exceed 0.75 PixCorr to nearest training neighbors (mean true PixCorr 0.1308 vs. 0.5132 NN), confirming novel composition.", ref_id="fig_p8mem")

    # ---------------- SECTION 7: EMPIRICAL DESIGN LAWS & LIMITATIONS ----------------
    h1("7. Four Empirical Design Laws and Honest Limitations", "sec_laws")
    h2("7.1 Four Empirical Design Laws from Negative Findings", "sec_four_laws")
    p(
        "Rather than burying negative ablations, we formalize four generalizable engineering design laws uncovered during validation and verified on locked test data:"
    )
    bullets([
        ("Law I — The MVNN Repeatability Paradox.", "Unwhitened scalp EEG artificially inflates Spearman-Brown split-half correlation (r_{SB} = 0.7507 vs. 0.3917 under MVNN) because skull volume conduction smears correlated noise spatially across sensors. Optimizing preprocessing blindly for raw waveform repeatability degrades semantic decoding: training-only MVNN doubles linear Probe B k=80 Top-5 retrieval (7.00% -> 14.00%) and raises val CV Top-1 (0.78% -> 1.20%)."),
        ("Law II — The Waveform-vs-Semantics Denoising Trap.", "Although Noise2Noise 1D-Conv DAE improves held-out EEG MSE SNR by +3.01 dB over raw epochs (and +2.95 dB over PCA-32), MSE regression toward repetition averages acts as an aggressive low-pass temporal smoother that erases discriminative phase/high-frequency ERP cues, crashing k=1 Brain-CLIP validation Top-1 from 10.83% to 2.13% (-8.70 pp). Self-supervised waveform denoising must always be audited directly on downstream contrastive retrieval."),
        ("Law III — LOSO Small-Sample Covariance Instability (K >= 50 Floor).", "Fitting a full 63×63 Ledoit-Wolf noise covariance whitener [cite:ledoit2004well] on K = 20 calibrating single trials introduces finite-sample estimation variance that pulls held-out sub-10 LOSO Top-1 below uncalibrated zero-shot transfer (7.36% vs. 10.75% [Validation]; 6.00% vs. 8.50% [Locked Test k=4]). Reliable per-subject adapter calibration therefore requires K >= 50 trials (reaching 10.58% at K=50 and 12.88% / 16.50% at K=200)."),
        ("Law IV — Discriminative Ensemble Confidence vs. Generative Seed Dispersion.", "Five-seed contrastive bootstrap disagreement (u_{pred}) plateaus near random guess (AUROC = 0.512 val / 0.579 test, p = 0.260) because bootstrapped classifiers align along correlated subspaces. Conversely, generative ambiguity metrics u_{flow} (AUROC = 0.757, p = 9.43×10^{-11}) and 8-seed image spread u_{img} (AUROC = 0.810, p = 1.43×10^{-5}) diagnose semantic drift accurately while decoupling from EEG trial SNR (r = 0.003, p = 0.971)."),
    ], ref_id="sec_four_laws_list")

    h2("7.2 Physical, Statistical, and Pretraining Limitations", "sec_limits")
    p(
        "Four additional constraints delimit practical interpretation: (1) Repetition Averaging Dependence — single-trial k=1 Top-1 (12.00% FT) trails k=80 averages (42.00% FT / 44.50% Ens), "
        "reflecting low single-trial evoked SNR; (2) Skull Spatial Resolution Ceiling — Dual SDEdit PixCorr_{64} = 0.1790 and SSIM = 0.3232 remain fundamentally coarser than invasive grids "
        "or 7T fMRI due to skull attenuation; (3) Cone Anisotropy & Hallucination — OpenAI ViT-L/14 raw cosine exhibits narrow background cone bias under unconditioned Gaussian noise "
        "(making paired 2-way accuracy 80.54% vs. 51.35% essential alongside 8-seed ambiguity maps); and (4) Offline Evaluation Substitution & Shared Priors — offline torch.hub restrictions "
        "required replacing SwAV weights [cite:caron2020swav] cleanly with torchvision ResNet50_ImageNetV2 [cite:he2016resnet], while internet-scale pretraining overlap across OpenCLIP and SD 1.5 "
        "explains why transparent near-copy auditing (11/200 > 0.75 PixCorr) remains indispensable."
    )

    # ---------------- SECTION 8: ETHICS & APPLICATIONS ----------------
    h1("8. Applications, Neuro-Ethics, and Cognitive Privacy", "sec_ethics")
    p(
        "Validated scientific uses fall into three immediate pillars: (i) Millisecond Visual Neuroscience Assays probing feedforward V1 contour buildup (50–250 ms) versus "
        "ventral object emergence (>150 ms) without MRI infrastructure; (ii) Standardized Hallucination Auditing establishing BAG, deranged-label controls, and non-circular "
        "backbone batteries as a reusable stress test for neural generative models; and (iii) Educational Outreach via zero-server offline evaluation dashboards and interactive RSVP cognitive demos."
    )
    p(
        "Clinically, assistive communication or post-stroke cortical visual screening remains premature until passive-viewing encoders generalize to covert mental imagery and "
        "low-density wearable caps. Because continuous scalp EEG encodes unique biometric traits and private attentional fluctuations, responsible deployment requires explicit "
        "informed consent, strictly local on-device execution (demonstrated comfortably within a 3.93 GB memory envelope), zero unconsented cloud transmission of raw neural time series, "
        "and verifiable cryptographic right-to-delete data governance."
    )

    # ---------------- SECTION 9 & 10: FUTURE WORK & CONCLUSION ----------------
    h1("9. Future Work", "sec_future")
    p(
        "Four concrete extensions emerge from our findings: (1) testing privileged THINGS-fMRI voxel teacher distillation (src/models/fmri_teacher.py) to sharpen early spatial latents without "
        "requiring MRI at inference; (2) shrinking few-shot K=20 target noise covariances dynamically toward a pooled 9-subject MVNN prior to prevent small-sample covariance instability; "
        "(3) replacing hard [50, 250] ms and [0, 600] ms window boundaries with learnable sparse temporal attention gates; and (4) conducting blinded human 2-alternative forced-choice perceptual "
        "psychophysics alongside closed-loop imagery paradigms."
    )

    h1("10. Conclusion", "sec_conclusion")
    p(
        "NeuroAlign-LDM demonstrates that rigorous biological auditing, zero-leakage raw EEG preprocessing, and strictly non-circular generative evaluation can coexist cleanly inside a "
        "reproducible, memory-frugal workflow (peak 3.93 GB VRAM). Pairing cortical visual dynamics ([50, 250] ms spatial layout and [0, 600] ms Brain-CLIP semantics) with a noise-regularized "
        "Rectified Flow Prior achieves 44.50% unseen 200-way test retrieval (89× chance), 80.54% non-circular ViT-L/14 reconstruction accuracy (BAG = 0.613, p = 7.83×10^{-28}; PixCorr_{64} BAG = 0.925, "
        "p = 2.72×10^{-7}), 3.33× posterior cortical grounding, and calibrated failure detection (AUROC = 0.810)."
    )

    # ---------------- CREDIT & SUGGESTED CITATION ----------------
    h1("CRediT Author Contributions", "sec_credit")
    bullets([
        ("Kush Bhattacharya (First & Corresponding Author):", "Conceptualization, Methodology, Software Architecture (Phases 1–8), Preprocessing & MVNN Engineering, Rectified Flow Prior & Dual-Pathway LDM Implementation, Statistical Validation, Visualization, and Writing — Original Draft & Review/Editing."),
        ("Srivalli Peripyde (Co-Author):", "Experimental Validation, Biological & Neuroethics Analysis, Literature Positioning, Manuscript Review & Editing, and Reproducibility Auditing."),
    ], ref_id="sec_credit_list")

    h1("Suggested Citation", "sec_citation")
    blocks.append({"type": "citation_box", "id": "box_citation"})

    # ---------------- REFERENCES PLACEHOLDER ----------------
    h1("References", "sec_refs")
    blocks.append({"type": "references_list", "id": "ref_bibliography"})

    # ---------------- APPENDICES A-F ----------------
    h1("Appendix A: Master Hyperparameter and Architecture Ledger", "sec_app_a")
    tbl(
        ["Phase / Config File", "Verified Hyperparameters & Parameter Counts", "Peak VRAM"],
        [
            ["Preprocessing (preprocess.yaml)", "1,000->200 Hz, 50/100 Hz notch, 0.1–40 Hz FIR, FastICA 20 (cap 1–3), [-0.2, 0.8] s, MVNN floor 1e-5", "~1.6 GB/sub"],
            ["Hygiene & Layout (stage_hygiene_layout.yaml)", "N2N DAE (94.6k, ep=30), Anomaly AE (96.9k, q99=0.9246), EarlyLayoutMLP (547.2k, [50,250]ms, PCA-256)", "0.19 / 0.81 GB"],
            ["Brain-CLIP (stage_brain_clip.yaml)", "2.53M Conv-Transformer, [40:160] 0–600 ms, all 63 ch, masked InfoNCE + 0.1 cos, ep=40, wd=0.05", "0.38 GB"],
            ["10-Sub & Ensemble (stage_multisubject.yaml)", "SpatiotemporalAdapter (4,284/sub), Cyclic Latin bs=512, 35 ep + 5 FT ep, 5-Ens (80% concepts)", "2.64 / 0.98 GB"],
            ["Flow Prior (stage_flow_prior.yaml)", "10.92M Res-MLP (d=6, bneck=320), 581,600 pairs, sigma_{cond}=0.02121, 15 Euler steps, scale=1.4414", "2.91 GB"],
            ["SD 1.5 Generation (stage_generation_eval.yaml)", "runwayml/sd-v1-5 fp16, w_{prior}=1.5, k=8, raw, t_{init}=1.00/0.85, w_{sd}=7.0, ip_scale=1.0, 25 steps", "2.78 / 3.93 GB"],
        ],
        caption="Master configuration, trainable parameter counts, and measured peak memory across Phases 1–8.",
        ref_id="tab_app_a",
    )

    h1("Appendix B: Complete 10-Subject QC and Per-Subject Locked Test Breakdown", "sec_app_b")
    qc_by_sub = {s["subject"]: s for s in p5qc["subjects_ranked"]}
    app_b_rows = []
    for sub in sorted(qc_by_sub.keys()):
        q = qc_by_sub[sub]
        uni_d = rs["k80"]["unified_per_subject"][sub]
        ens_d = rs["k80"]["ensemble_per_subject"][sub]
        app_b_rows.append([
            sub,
            str(q["snr_rank"]),
            f"{q['val_noise_ceiling_peak_r_sb']:.4f}",
            f"{q['mvnn_min_eig']:,.1f}",
            str(sum(q["bad_channels_per_ses"].values())),
            str(sum(q["ica_excluded_per_ses"].values())),
            f"{uni_d['200way_top1']['mean']:.1f}%",
            f"{ens_d['200way_top1']['mean']:.1f}%",
            f"{ens_d['2way_top1']['mean']:.2f}%",
        ])
    tbl(
        ["Subject", "SNR Rank", "Val Peak r_{SB}", "Min MVNN Eig", "Interp Ch (4 ses)", "ICA Rej", "Unified k=80 Top-1", "5-Ens k=80 Top-1", "5-Ens 2-Way"],
        app_b_rows,
        caption="Per-subject signal hygiene diagnostics and locked test k=80 200-way/2-way retrieval across all 10 THINGS-EEG2 participants.",
        ref_id="tab_app_b",
        bold_rows=[7],
    )

    h1("Appendix C: Extended Causal Attribution (BAG) and Wilcoxon Test Ledger", "sec_app_c")
    bag_metric_defs = [
        ("pixcorr_64", "PixCorr_{64} (↑)"),
        ("pixcorr_425", "PixCorr_{425} (↑)"),
        ("ssim", "SSIM (↑)"),
        ("clip_vitl14_cos", "ViT-L/14 Cosine (↑)"),
        ("clip_vitl14_2way", "ViT-L/14 2-Way (↑)"),
        ("inception_cos", "Inception-v3 Cosine (↑)"),
        ("inception_2way", "Inception-v3 2-Way (↑)"),
        ("alexnet2_2way", "AlexNet(2) 2-Way (↑)"),
        ("alexnet5_2way", "AlexNet(5) 2-Way (↑)"),
        ("effnet_b1_dist", "EfficientNet-B1 Dist (↓)"),
        ("swav_dist", "ResNet50_V2 Dist (↓)"),
    ]
    app_c_rows = []
    for mk, mlbl in bag_metric_defs:
        c = bag[mk]
        app_c_rows.append([
            mlbl,
            f"{c['bag_locked_vs_shuffled']:.3f}",
            f"{c['bag_dual_vs_shuffled']:.3f}",
            f"{c['p_locked_vs_shuffled']:.2e}",
            f"{c['p_locked_vs_noise']:.2e}",
            f"{c['p_locked_vs_raw_no_prior']:.2e}",
            f"{c['p_dual_vs_semantic']:.2e}",
        ])
    tbl(
        ["Non-Circular Judge Metric", "BAG Sem (t=1.00)", "BAG Dual (t=0.85)", "p (vs Shuffled)", "p (vs Noise)", "p (vs No-Prior)", "p (Dual vs Sem)"],
        app_c_rows,
        caption="Complete non-circular Brain-Attributable Gain (BAG) and two-sided paired Wilcoxon p-values (N = 200 locked test concepts).",
        ref_id="tab_app_c",
    )

    h1("Appendix D: Chronological Engineering Error, Root-Cause, and Resolution Log", "sec_app_d")
    tbl(
        ["Phase", "Observed Bug / Failure Mode", "Verified Root-Cause Fix"],
        [
            ["Phase 1", "pytest==9.2.0 NodeId INTERNALERROR & IP-Adapter missing preprocessor_config", "Pinned pytest==8.3.5; added CLIPImageProcessor() default fallback."],
            ["Phase 1", "SD-VAE 512×512 bs=32 RAM paging (~30 s) & diffusers batched IP-Adapter repeat bug", "Lowered to bs=8 (37× faster); patched prepare_ip_adapter_image_embeds."],
            ["Phase 3", "Probe A k=80 variance spike & Probe D <100 triplets", "Switched Probe A early lock to k=4 SNR match; enforced 50/50 ses-01 split."],
            ["Phase 4", "Per-item memmap GPU starvation (<=40%) & train_layout missing Path / 4D slice", "Added optional RAM preload; fixed Path import & 4D tensor indexing."],
            ["Phase 5", "Greedy batch sampler subject skew & streaming RAM pressure on sub-09/10", "Implemented O(N) Cyclic Latin sampler; reduced workers 4 -> 2 cleanly."],
            ["Phase 6", "Pure MSE flow norm shrinkage (24.1->17.7) & z_1 parameterization explosion (52.6)", "Switched to bounded v_{theta}, centered InfoNCE/cos losses, spherical avg, 0.85 rescale."],
        ],
        caption="Chronological debugging, bug isolation, and resolution log across Phases 1–8.",
        ref_id="tab_app_d",
    )

    h1("Appendix E: Reproducibility Checklist and Unit Test Registry", "sec_app_e")
    test_rows = [
        ["tests/test_splits.py (3 tests)", "Cryptographic zero-concept-overlap across 1,454/200/200 splits & image existence."],
        ["tests/test_preprocessing.py (4 tests)", "Epoch shapes, finite voltage bounds, 63 channel order, and SPD MVNN whiteners."],
        ["tests/test_dataloader.py (4 tests)", "Concept-unique batch sampling, post-averaging standardization, and 63/17-ch shapes."],
        ["tests/test_multisubject.py (4 tests)", "Zero-residual adapter param counts/init, Cyclic Latin balance, and leak-free LOSO K-shot."],
        ["tests/test_flow_prior.py (3 tests)", "Coord scale invertibility, velocity gradients, and CFG conditioning obedience."],
        ["tests/test_generation.py (2 tests)", "Raw/match_target norm consistency and scaled SD-VAE 0.18215 alignment."],
        ["tests/test_metrics.py (2 tests)", "Vectorized 2-way identification math, BAG invariants, and non-circular judge isolation."],
        ["tests/test_demo_offline.py (1 test)", "Offline demo bundle completeness and zero external network requirements."],
        ["tests/test_valli_demo_bundle.py (4 tests)", "Present-final HTML offline bundle size, 512 px trial strips, and SHA-256 lock."],
        ["tests/test_research_paper.py (3 tests)", "Diagram existence, DOCX/PDF typography & zero raw LaTeX tokens, and SHA-256 check."],
    ]
    tbl(
        ["Automated Pytest Suite (30 Tests Total)", "Verified Scientific & Engineering Invariant"],
        test_rows,
        caption="Complete automated verification suite guaranteeing split integrity, preprocessing hygiene, and artifact parity.",
        ref_id="tab_app_e",
    )

    h1("Appendix F: Software Environment, Seeds, and Reproducibility CLI", "sec_app_f")
    sha_txt = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    pv = man.get("package_versions", {})
    env_txt = f"PyTorch {pv.get('torch', '2.6.0+cu124')}, diffusers {pv.get('diffusers', '0.41.0')}, transformers {pv.get('transformers', '5.20.2')}, mne {pv.get('mne', '1.12.1')}, scikit-learn {pv.get('scikit-learn', '1.7.2')}"
    p(
        f"Environment & Determinism: Python 3.10.0, {env_txt}. Canonical random seeds are locked identically across runs: data splits seed = 42, "
        f"5-seed bootstrap seeds = {man['configs']['stage_multisubject']['bootstrap_seeds']}, multi-seed ambiguity base seed = 1000..1007, and test EEG lock "
        f"sub-08/test_eeg.npy SHA-256 = {sha_txt}."
    )
    p(
        "Full Reproduction CLI Sequence: python -m src.data.make_splits -> python -m src.data.cache_targets -> python -m src.data.preprocess_subject -> "
        "python -m src.eval.stage1_audit -> python -m src.train.train_hygiene / train_layout / train_brain_clip -> python -m src.eval.pilot_full_audit -> "
        "python -m src.train.train_multisubject / train_loso / train_flow_prior -> python -m src.eval.run_phase7_sweep -> python -m src.eval.evaluate_test."
    )
    return blocks
