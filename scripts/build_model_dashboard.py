"""Build the offline Swiss-editorial NeuroAlign-LDM Model Evaluation & Diagnostic Audit Dashboard.

Reads strictly verified Phase 8 locked test metrics, Phase 3-7 audit artifacts,
demo_cache trial renders, and high-resolution evaluation grids via `PATHS` from
`src/utils/paths.py`, generating `outputs/model_dashboard/{index.html, OPEN_DASHBOARD.bat, assets/}`
with automated offline, asset, JS, emoji, sales-copy, forensic-coverage, and hygiene audits.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image  # noqa: E402
from src.utils.paths import PATHS  # noqa: E402


FORBIDDEN_HARDWARE_RE = re.compile(
    r"\bVRAM\b|6\s*GB|5\.20\s*GB|3\.93\s*GB|48\s*GB|RTX\s*4050|\bWDDM\b|laptop\s+GPU|consumer\s+GPU|2\.78\s*GB|0\.38\s*GB",
    re.IGNORECASE,
)

FORBIDDEN_HYPE_RE = re.compile(
    r"revolutionary|game-changing|cutting-edge|\bunleash\b|next-gen|\binvestor\b|\binvestment\b|commercialization|monetiz|market\s+moat|\bpitch\b",
    re.IGNORECASE,
)

# Unicode Emoji Ranges (Emoticons, Symbols & Pictographs, Transport, Dingbats, Supplemental)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _mean(val: Any, digits: int = 2) -> float:
    if isinstance(val, dict) and "mean" in val:
        return round(float(val["mean"]), digits)
    return round(float(val), digits)


def _detect_grid_boxes(img_path: Path) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Detect exact non-white cell spans in matplotlib subplot grids so crops have zero gutter bleed."""
    import numpy as np

    arr = np.asarray(Image.open(img_path).convert("RGB"))
    is_white = (arr > 250).all(axis=-1)
    row_active = (~is_white).sum(axis=1) > 100
    col_active = (~is_white).sum(axis=0) > 100

    def _spans(mask: Any) -> List[Tuple[int, int]]:
        spans: List[Tuple[int, int]] = []
        in_span = False
        start = 0
        for idx, flag in enumerate(mask):
            if flag and not in_span:
                in_span, start = True, idx
            elif not flag and in_span:
                if idx - start > 60:
                    spans.append((start, idx))
                in_span = False
        if in_span and len(mask) - start > 60:
            spans.append((start, len(mask)))
        return spans

    return _spans(row_active), _spans(col_active)


def _crop_cell_to_webp(src_img: Image.Image, row_box: Tuple[int, int], col_box: Tuple[int, int], dst: Path) -> None:
    crop = src_img.crop((col_box[0], row_box[0], col_box[1], row_box[1])).convert("RGB")
    dst.parent.mkdir(parents=True, exist_ok=True)
    crop.save(dst, format="WEBP", quality=92)


def _stage_trial_assets(
    assets_dir: Path,
    p8l: Dict[str, Any],
    p8u: Dict[str, Any],
    demo_idx: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Copy demo_cache panels and crop missing showcase/miss trials cleanly into `assets/trials/`."""
    trials_dir = assets_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    hero_path = PATHS.outputs / "final_bundle_phase8_test" / "figures" / "phase8_test_hero_grid.png"
    amb_path = PATHS.outputs / "final_bundle_phase8_test" / "figures" / "phase8_test_ambiguity_maps.png"
    hero_img = Image.open(hero_path)
    amb_img = Image.open(amb_path)
    hg_rows, hg_cols = _detect_grid_boxes(hero_path)
    am_rows, am_cols = _detect_grid_boxes(amb_path)

    cos_sem = p8l["rungs"]["neuroalign_locked_semantic"]["per_sample"]["clip_vitl14_cos"]
    cos_dual = p8l["rungs"]["neuroalign_dual_sdedit"]["per_sample"]["clip_vitl14_cos"]
    pix_dual = p8l["rungs"]["neuroalign_dual_sdedit"]["per_sample"]["pixcorr_64"]
    snr200 = p8u["trial_snr_splithalf_200"]
    u_flow200 = p8u["u_flow_200"]
    u_img40 = p8u["u_img_clip_40"]
    idx40 = {int(v): i for i, v in enumerate(p8u["test_subset_40_indices"])}
    by_folder = {t["folder"]: t for t in demo_idx["trials"]}

    def _copy_demo_panels(folder: str, slug: str, include_amb: bool = True) -> List[Dict[str, Any]]:
        src = PATHS.demo_cache / "trials" / folder
        dst = trials_dir / slug
        dst.mkdir(parents=True, exist_ok=True)
        defs = [
            ("gt.webp", "Unseen Ground Truth", "Held-out Stimulus", False),
            ("layout_vae.webp", "Layout VAE", "[50, 250] ms Anchor", False),
            ("no_prior.webp", "No-Prior Static", "Raw Brain-CLIP Direct", False),
            ("dual_t0.85.webp", "Implemented Recon", "Dual SDEdit (t=0.85)", True),
            ("shuffled.webp", "Shuffled Control", "Deranged EEG Floor", False),
        ]
        if include_amb:
            defs.append(("ambiguity_heatmap.webp", "8-Seed Ambiguity", "Spatial Pixel Std", False))
        panels = []
        for fn, lbl, sub, dep in defs:
            shutil.copy2(src / fn, dst / fn)
            panels.append({"label": lbl, "sub": sub, "src": f"assets/trials/{slug}/{fn}", "deployed": dep})
        return panels

    def _crop_hero_panels(row_i: int, slug: str) -> List[Dict[str, Any]]:
        dst = trials_dir / slug
        dst.mkdir(parents=True, exist_ok=True)
        # hero_grid cols: 0=GT, 2=Layout VAE, 3=No-Prior LDM, 5=Dual-Pathway (t=0.85), 6=Shuffled Control
        specs = [
            (0, "gt.webp", "Unseen Ground Truth", "Held-out Stimulus", False),
            (2, "layout_vae.webp", "Layout VAE", "[50, 250] ms Anchor", False),
            (3, "no_prior.webp", "No-Prior Static", "Raw Brain-CLIP Direct", False),
            (5, "dual_t0.85.webp", "Implemented Recon", "Dual SDEdit (t=0.85)", True),
            (6, "shuffled.webp", "Shuffled Control", "Deranged EEG Floor", False),
        ]
        panels = []
        for c_i, fn, lbl, sub, dep in specs:
            _crop_cell_to_webp(hero_img, hg_rows[row_i], hg_cols[c_i], dst / fn)
            panels.append({"label": lbl, "sub": sub, "src": f"assets/trials/{slug}/{fn}", "deployed": dep})
        return panels

    def _crop_amb_panels(row_i: int, slug: str) -> List[Dict[str, Any]]:
        dst = trials_dir / slug
        dst.mkdir(parents=True, exist_ok=True)
        specs = [
            (0, "gt.webp", "Unseen Ground Truth", "Held-out Stimulus", False),
            (1, "seed_1.webp", "Diffusion Seed 1", "Flow + IP-Adapter", True),
            (2, "seed_2.webp", "Diffusion Seed 2", "Stochastic Sample", False),
            (3, "seed_3.webp", "Diffusion Seed 3", "Stochastic Sample", False),
            (4, "seed_mean.webp", "8-Seed Mean", "Expected Structural Core", False),
            (5, "ambiguity_heatmap.webp", "8-Seed Ambiguity", "High Dispersion Alert", False),
        ]
        panels = []
        for c_i, fn, lbl, sub, dep in specs:
            _crop_cell_to_webp(amb_img, am_rows[row_i], am_cols[c_i], dst / fn)
            panels.append({"label": lbl, "sub": sub, "src": f"assets/trials/{slug}/{fn}", "deployed": dep})
        return panels

    def _trial_record(
        slug: str,
        concept: str,
        test_idx: int,
        category: str,
        status_label: str,
        panels: List[Dict[str, Any]],
        root_cause: str,
        calibration_response: str,
        future_fix: str,
    ) -> Dict[str, Any]:
        u_img_val = round(float(u_img40[idx40[test_idx]]), 4) if test_idx in idx40 else None
        top1_ret = None
        top1_correct = None
        for f_name, f_obj in by_folder.items():
            if int(f_obj["test_idx"]) == test_idx:
                k80 = f_obj.get("top5_concepts_by_k", {}).get("k80", [])
                if k80:
                    top1_ret = re.sub(r"^\d+_", "", k80[0]["concept"]).replace("_", " ").title()
                    top1_correct = bool(k80[0]["concept"] == f_obj["concept"])
                break
        return {
            "id": slug,
            "concept": concept,
            "test_idx": test_idx,
            "category": category,
            "status_label": status_label,
            "vitl14_cos": round(float(cos_sem[test_idx]), 3),
            "vitl14_cos_dual": round(float(cos_dual[test_idx]), 3),
            "pixcorr64": round(float(pix_dual[test_idx]), 3),
            "u_img": u_img_val,
            "u_flow": round(float(u_flow200[test_idx]), 3),
            "r_snr": round(float(snr200[test_idx]), 3),
            "top1_ret": top1_ret,
            "top1_correct": top1_correct,
            "panels": panels,
            "root_cause": root_cause,
            "calibration_response": calibration_response,
            "future_fix": future_fix,
        }

    records = [
        # --- 6 VERIFIED HITS ---
        _trial_record(
            "antelope",
            "Antelope",
            1,
            "hit",
            "CONFIDENT DECODE",
            _copy_demo_panels("trial_001_00002_antelope", "antelope", True),
            "Clean occipitotemporal N170 animacy convergence plus strong early [50, 250] ms retinotopic posture silhouette yields faithful four-legged mammalian pose and palette.",
            "Low 8-seed spread (u_img = 0.0476) cleanly passes automated semantic consistency checks without flagging.",
            "Milestone 4 (Human 2-AFC Psychophysics): Validate perceptual realism vs. nearest distractors in blinded reader trials.",
        ),
        _trial_record(
            "cashew",
            "Cashew",
            31,
            "hit",
            "CONFIDENT DECODE",
            _crop_hero_panels(1, "cashew"),
            "Strong ventral-stream food texture convergence coupled with warm circular early-EEG luminance anchor reproduces organic clustered nut geometry accurately.",
            "Clean latent-space conditioning (u_flow = 0.148, r_snr = 0.584) drives high ViT-L/14 agreement (0.782).",
            "Milestone 1 (fMRI Spatial Distillation): Test whether voxel-distilled priors sharpen individual kernel silhouettes further.",
        ),
        _trial_record(
            "tomato_sauce",
            "Tomato Sauce",
            183,
            "hit",
            "CONFIDENT DECODE",
            _crop_hero_panels(2, "tomato_sauce"),
            "Robust P100 crimson center-of-mass chroma in early visual cortex combined with distinct culinary category semantics yields strong object-level alignment (cos = 0.761).",
            "High evoked split-half consistency (r_snr = 0.646) yields tight Dual SDEdit agreement (PixCorr64 = 0.473).",
            "Milestone 1 (fMRI Spatial Distillation): Preserve specular metallic pot edge detail presently smoothed by skull blurring.",
        ),
        _trial_record(
            "tongs",
            "Tongs",
            184,
            "hit",
            "CONFIDENT DECODE",
            _crop_hero_panels(3, "tongs"),
            "Ventral tool-selective occipitotemporal activity cleanly identifies elongated metallic utensil semantics (cos = 0.742) over dark tabletop contrast.",
            "Stable semantic flow trajectory (u_flow = 0.173, r_snr = 0.620) prevents background clutter hallucination.",
            "Milestone 1 & 3 (Foundation + fMRI Prior): Disambiguate hinged dual-prong articulation over generic handle geometry.",
        ),
        _trial_record(
            "possum",
            "Possum",
            141,
            "hit",
            "CONFIDENT DECODE",
            _copy_demo_panels("trial_141_00142_possum", "possum", True),
            "Clear small-mammal fur texture and central subject placement decoded directly from unseen cortical trajectories (cos = 0.729).",
            "Minimal cross-seed drift (u_img = 0.0502) confirms deterministic concept anchoring across all 8 diffusion seeds.",
            "Milestone 4 (Psychophysics): Evaluate fine species-level discrimination between small terrestrial mammals.",
        ),
        _trial_record(
            "croissant",
            "Croissant",
            56,
            "hit",
            "CONFIDENT DECODE",
            _copy_demo_panels("trial_056_00057_croissant", "croissant", True),
            "Strong baked-goods visual category specificity yields exact k=80 Top-1 concept retrieval and clean central golden-brown texture synthesis.",
            "Lowest 8-seed generative dispersion in cohort (u_img = 0.0431) accurately certifies high-confidence reconstruction.",
            "Milestone 3 (Learnable Temporal Gating): Enhance flaky crescent boundary definition in early occipital time bins.",
        ),
        # --- 5 DOCUMENTED MISSES WITH FORENSIC DIAGNOSIS ---
        _trial_record(
            "pug",
            "Pug",
            143,
            "miss",
            "DOCUMENTED MISS · LOW COSINE",
            _crop_hero_panels(8, "pug"),
            "Fine-Grained Sub-Category & Pose Confusion: Despite clean neural repeatability (r_snr = 0.640), ventral N170 representations overlapped with adjacent compact animal/figure templates, causing severe semantic drift (ViT-L/14 cos = 0.391).",
            "Elevated prior ODE divergence (u_flow = 0.196, above clean median) indicates flattened contrastive neighborhood margins.",
            "Milestone 3 (Multi-Subject Foundation Pretraining): Sharpens fine-grained breed-level decision boundaries under contrastive InfoNCE.",
        ),
        _trial_record(
            "minivan",
            "Minivan",
            114,
            "miss",
            "DOCUMENTED MISS · LOW COSINE",
            _crop_hero_panels(9, "minivan"),
            "Fine-Grained Sub-Category Vehicle Overlap: Ventral stream activity reliably captured automotive transit structure even with high evoked SNR (r_snr = 0.621), but Brain-CLIP collapsed across boxy commercial van sub-types (cos = 0.355).",
            "Flow prior spread (u_flow = 0.186) signals broad vehicle manifold ambiguity prior to image decoding.",
            "Milestone 3 (Contrastive-Preserving Filtering + Foundation Pretraining): Preserves subtle diagnostic vehicle contour harmonics.",
        ),
        _trial_record(
            "golf_cart",
            "Golf Cart",
            83,
            "miss",
            "FLAGGED · HIGH AMBIGUITY",
            _copy_demo_panels("trial_083_00084_golf_cart", "golf_cart", True),
            "Skull Low-Pass Spatial Blur on Open-Frame Geometry: Open-sided structural struts and canopy bars fall below macroscopic skull conductivity limits despite solid EEG SNR (r_snr = 0.612), leaving Top-1 retrieved as Slide.",
            "Automated 8-seed dispersion cleanly flags failure (u_img = 0.1332, top quartile instability) rather than emitting silent confidence.",
            "Milestone 1 (Privileged fMRI Spatial Distillation): Injects higher-frequency retinotopic structural gradients during training.",
        ),
        _trial_record(
            "station_wagon",
            "Station Wagon",
            171,
            "miss",
            "FLAGGED · HIGH AMBIGUITY",
            _crop_amb_panels(4, "station_wagon"),
            "Fine-Grained Vehicle Typology & Color/Box Dominance: Clean evoked repeatability (r_snr = 0.584) preserved dominant crimson color and boxy silhouette across early P100/SD-VAE latents, but subtype semantics shifted into red transit kiosk hallucinations across diffusion seeds.",
            "High 8-seed generative spread (u_img = 0.1901) immediately flags conceptual ambiguity alongside low ViT-L/14 cosine (0.420).",
            "Milestone 2 & 3 (Pooled Covariance Shrinkage + Foundation Pretraining): Disentangles boxy red architecture vs. automotive class priors.",
        ),
        _trial_record(
            "bike",
            "Bike",
            13,
            "miss",
            "FLAGGED · HIGH AMBIGUITY",
            _copy_demo_panels("trial_013_00014_bike", "bike", True),
            "Skull Volume Conduction Blur on Thin Wire-Frame Spokes: Narrow bicycle frame tubes and overlapping forest foliage exceed EEG spatial resolution despite clean single-concept evoked reliability (r_snr = 0.660).",
            "Highest 8-seed generative spread in cohort (u_img = 0.2178) triggers automatic quarantine with visibly divergent seed renders.",
            "Milestone 1 & 3 (fMRI Spatial Distillation + Soft Temporal Gating): Anchors sparse high-frequency edge silhouettes cleanly.",
        ),
    ]

    hero_img.close()
    amb_img.close()
    return records


def collect_dashboard_data(assets_dir: Path) -> Dict[str, Any]:
    """Assemble strictly verified Phase 8 metrics, pipeline specs, and staged trial images."""
    rb = _load_json(PATHS.metrics / "phase8_test_retrieval_biology.json")
    rec = _load_json(PATHS.metrics / "phase8_test_reconstruction_ladder.json")
    unc = _load_json(PATHS.metrics / "phase8_test_uncertainty_memorization.json")
    p4a = _load_json(PATHS.metrics / "sub-08_phase4a_hygiene.json")
    p4b = _load_json(PATHS.metrics / "sub-08_phase4b_layout.json")
    p6v = _load_json(PATHS.metrics / "phase6_flow_prior_val.json")
    final_res = _load_json(PATHS.outputs / "final_bundle_phase8_test" / "final_test_results.json")
    demo_idx = _load_json(PATHS.demo_cache / "demo_index.json")

    sub08_k = rb["sub08_rep_comparison"]
    rep10 = rb["rep_sweep_10sub"]
    bio = rb["biological_audits_sub08"]
    loso80 = rb["loso_sub10_test"]["k80"]
    loso4 = rb["loso_sub10_test"]["k4"]
    rungs = rec["rungs"]
    bag_cmp = rec["comparisons_and_bag"]
    unc_stats = unc["uncertainty_and_snr"]
    anti_mem = unc["anti_memorization"]
    sem_q = rb["semantic_distance_test"]["quartiles_k80"]

    sha256_lock = str(final_res["sub08_test_eeg_sha256_locked"])

    retrieval_rows = [
        {
            "id": "ensemble_5seed",
            "model": "5-Seed Brain-CLIP Ensemble (sub-08)",
            "top1": _mean(sub08_k["k80"]["ensemble_5seed"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["ensemble_5seed"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["ensemble_5seed"]["2way_top1"], 2),
            "chance_mult": "89.0x",
            "status": "IMPLEMENTED",
            "status_key": "winner",
            "notes": "5 concept-bootstrapped checkpoints averaged on 1024-D hypersphere; minimizes model variance at k=80.",
        },
        {
            "id": "sub08_finetuned",
            "model": "10-Subject Fine-Tuned Brain-CLIP (sub-08)",
            "top1": _mean(sub08_k["k80"]["sub08_finetuned"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["sub08_finetuned"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["sub08_finetuned"]["2way_top1"], 2),
            "chance_mult": "84.0x",
            "status": "RUNNER-UP",
            "status_key": "runnerup",
            "notes": "Unified backbone plus per-subject SpatiotemporalSubjectAdapter fine-tuned on sub-08.",
        },
        {
            "id": "pilot_1sub",
            "model": "1-Subject Pilot Brain-CLIP (sub-08)",
            "top1": _mean(sub08_k["k80"]["pilot_1sub"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["pilot_1sub"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["pilot_1sub"]["2way_top1"], 2),
            "chance_mult": "70.0x",
            "status": "ABLATION",
            "status_key": "ablation",
            "notes": "Trained strictly on single subject sub-08 without 10-brain pooled pretraining.",
        },
        {
            "id": "visual17_masked",
            "model": "Visual-17 Posterior Masked FT (sub-08)",
            "top1": _mean(bio["visual17_masked_k80"]["200way_top1"], 2),
            "top5": _mean(bio["visual17_masked_k80"]["200way_top5"], 2),
            "two_way": _mean(bio["visual17_masked_k80"]["2way_top1"], 2),
            "chance_mult": "65.0x",
            "status": "ABLATION",
            "status_key": "ablation",
            "notes": "Restricting EEG inputs solely to 17 occipital-parietal sensors retains 77% of full-cap Top-1.",
        },
        {
            "id": "ensemble_mean10",
            "model": "10-Subject Ensemble Mean (All Subjects)",
            "top1": round(float(rep10["k80"]["ensemble_mean10"]["200way_top1"]), 2),
            "top5": round(float(rep10["k80"]["ensemble_mean10"]["200way_top5"]), 2),
            "two_way": round(float(rep10["k80"]["ensemble_mean10"]["2way_top1"]), 2),
            "chance_mult": "63.6x",
            "status": "ABLATION",
            "status_key": "ablation",
            "notes": "Mean 200-way retrieval averaged uniformly across all 10 THINGS-EEG2 observers.",
        },
        {
            "id": "flow_prior",
            "model": "Rectified Flow Prior Output (w=1.5, k=8)",
            "top1": _mean(sub08_k["k80"]["flow_prior_w1.5_k8"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["flow_prior_w1.5_k8"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["flow_prior_w1.5_k8"]["2way_top1"], 2),
            "chance_mult": "48.0x",
            "status": "ABLATION",
            "status_key": "ablation",
            "notes": "Trades sharp nearest-centroid ranking for generative spectral diversity in OpenCLIP space.",
        },
        {
            "id": "loso_sub10",
            "model": "LOSO Held-Out sub-10 (Calibrated K=200)",
            "top1": _mean(loso80["spatiotemporal_K200"]["200way_top1"], 2),
            "top5": _mean(loso80["spatiotemporal_K200"]["200way_top5"], 2),
            "two_way": _mean(loso80["spatiotemporal_K200"]["2way_top1"], 2),
            "chance_mult": "33.0x",
            "status": "ABLATION",
            "status_key": "ablation",
            "notes": f"Zero-shot transfers at {_mean(loso4['zero_shot_identity']['200way_top1'],2):.2f}% (k=4); calibrated adapter reaches 16.50% (k=80).",
        },
        {
            "id": "nice_2024",
            "model": "Published NICE Benchmark (ICLR 2024)",
            "top1": 13.80,
            "top5": None,
            "two_way": None,
            "chance_mult": "27.6x",
            "status": "SOTA BASELINE",
            "status_key": "baseline",
            "notes": "External peer-reviewed THINGS-EEG2 200-way reference (Song et al., ICLR 2024).",
        },
        {
            "id": "ridge_all63",
            "model": "Linear Ridge Regression (All-63 Channels)",
            "top1": _mean(sub08_k["k80"]["ridge_all63"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["ridge_all63"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["ridge_all63"]["2way_top1"], 2),
            "chance_mult": "10.0x",
            "status": "CONTROL",
            "status_key": "control",
            "notes": "Linear regression exhibits severe mean-vector hubness across unseen test concepts.",
        },
        {
            "id": "ridge_visual17",
            "model": "Linear Ridge Regression (Visual-17 Only)",
            "top1": _mean(sub08_k["k80"]["ridge_visual17"]["200way_top1"], 2),
            "top5": _mean(sub08_k["k80"]["ridge_visual17"]["200way_top5"], 2),
            "two_way": _mean(sub08_k["k80"]["ridge_visual17"]["2way_top1"], 2),
            "chance_mult": "5.0x",
            "status": "CONTROL",
            "status_key": "control",
            "notes": "Linear baseline restricted to 17 occipito-parietal electrodes.",
        },
    ]

    def _rung(key: str, label: str, status: str, status_key: str, notes: str) -> Dict[str, Any]:
        r = rungs[key]
        return {
            "id": key,
            "model": label,
            "vitl14_2way": _mean(r["clip_vitl14_2way"], 2),
            "pixcorr64": _mean(r["pixcorr_64"], 3),
            "ssim": _mean(r["ssim"], 3),
            "incv3_2way": _mean(r["inception_2way"], 2),
            "alexnet5_2way": _mean(r["alexnet5_2way"], 2),
            "effnet_dist": _mean(r["effnet_b1_dist"], 3),
            "status": status,
            "status_key": status_key,
            "notes": notes,
        }

    reconstruction_rows = [
        _rung(
            "neuroalign_dual_sdedit",
            "NeuroAlign Dual-Pathway SDEdit (t_init=0.85)",
            "IMPLEMENTED",
            "winner",
            "Optimal joint structure & semantics: +37% PixCorr64 (p=2.72e-7, BAG=0.925) at 80.54% ViT-L/14 (BAG=0.613).",
        ),
        _rung(
            "neuroalign_locked_semantic",
            "Locked Semantic Only (t_init=1.00, k=80)",
            "RUNNER-UP",
            "runnerup",
            "Unconstrained late semantic pathway alone without [50, 250] ms layout SDEdit anchor.",
        ),
        _rung(
            "unified_10sub_flow_prior",
            "10-Subject Unified + Flow Prior",
            "ABLATION",
            "ablation",
            "Cross-subject unified backbone without sub-08 adapter fine-tuning.",
        ),
        _rung(
            "pilot_1sub_flow_prior",
            "1-Subject Pilot + Flow Prior",
            "ABLATION",
            "ablation",
            "Single-subject encoder + Flow Prior without 9-subject contrastive sharing.",
        ),
        _rung(
            "neuroalign_matched_k4",
            "Matched k=4 Few-Rep Semantic (t_init=1.00)",
            "ABLATION",
            "ablation",
            "4-repetition regime benchmark quantifying SNR impact on synthesis fidelity.",
        ),
        _rung(
            "raw_brain_clip_no_prior",
            "No-Prior LDM (Raw Brain-CLIP Direct)",
            "ABLATION",
            "ablation",
            "Direct unit-norm Brain-CLIP injection crashes ViT-L/14 -19.0 pp, proving Flow Prior necessity.",
        ),
        _rung(
            "vae_layout_only",
            "Early Layout VAE Only ([50, 250] ms)",
            "ABLATION",
            "ablation",
            "Captures coarse luminance/composition (0.353 PixCorr64, 0.471 SSIM) near semantic chance (51.62%).",
        ),
        _rung(
            "noise_eeg",
            "Gaussian Noise EEG Control (Variance-Matched)",
            "CONTROL",
            "control",
            "Variance-matched white-noise baseline quantifying generator-only chance floor.",
        ),
        _rung(
            "shuffled_eeg",
            "Shuffled EEG Control (Concept Derangement)",
            "CONTROL",
            "control",
            "Cross-concept deranged real EEG baseline establishing zero causal brain information (BAG=0.0).",
        ),
        _rung(
            "oracle_clip",
            "Oracle OpenCLIP Upper Bound (Reference)",
            "UPPER BOUND",
            "upperbound",
            "SD 1.5 + IP-Adapter synthesis conditioned directly on ground-truth image embeddings.",
        ),
    ]

    k_labels = ["k=1", "k=4", "k=16", "k=80"]
    k_keys = ["k1", "k4", "k16", "k80"]
    rep_scaling = {
        "labels": k_labels,
        "nice_baseline": 13.80,
        "series": [
            {
                "id": "ensemble_5seed",
                "name": "5-Seed Ensemble (sub-08)",
                "color": "#0D5C53",
                "dashed": False,
                "width": 2.8,
                "values": [_mean(sub08_k[k]["ensemble_5seed"]["200way_top1"], 2) for k in k_keys],
            },
            {
                "id": "sub08_finetuned",
                "name": "10-Sub Fine-Tuned (sub-08)",
                "color": "#334155",
                "dashed": False,
                "width": 2.0,
                "values": [_mean(sub08_k[k]["sub08_finetuned"]["200way_top1"], 2) for k in k_keys],
            },
            {
                "id": "pilot_1sub",
                "name": "1-Sub Pilot (sub-08)",
                "color": "#64748B",
                "dashed": False,
                "width": 1.8,
                "values": [_mean(sub08_k[k]["pilot_1sub"]["200way_top1"], 2) for k in k_keys],
            },
            {
                "id": "ensemble_mean10",
                "name": "10-Sub Mean (All)",
                "color": "#9A3412",
                "dashed": False,
                "width": 1.8,
                "values": [round(float(rep10[k]["ensemble_mean10"]["200way_top1"]), 2) for k in k_keys],
            },
            {
                "id": "ridge_all63",
                "name": "Linear Ridge (All-63)",
                "color": "#991B1B",
                "dashed": True,
                "width": 1.6,
                "values": [_mean(sub08_k[k]["ridge_all63"]["200way_top1"], 2) for k in k_keys],
            },
        ],
    }

    # Exact 9 Non-Circular Metrics requested in Chart B
    bag_metric_defs = [
        ("pixcorr_64", "PixCorr64"),
        ("ssim", "SSIM"),
        ("clip_vitl14_cos", "ViT-L/14 Cos"),
        ("clip_vitl14_2way", "ViT-L/14 2-Way"),
        ("inception_2way", "Inception-v3"),
        ("alexnet2_2way", "AlexNet(2)"),
        ("alexnet5_2way", "AlexNet(5)"),
        ("effnet_b1_dist", "EffNet-B1"),
        ("swav_dist", "ResNet50_V2"),
    ]
    bag_rows = []
    for mk, lbl in bag_metric_defs:
        c = bag_cmp[mk]
        bag_rows.append({
            "key": mk,
            "label": lbl,
            "semantic": round(float(c["bag_locked_vs_shuffled"]), 3),
            "dual": round(float(c["bag_dual_vs_shuffled"]), 3),
            "p_sem": float(c["p_locked_vs_shuffled"]),
            "p_dual_sem": float(c["p_dual_vs_semantic"]),
        })

    uncertainty_view = [
        {
            "id": "u_pred",
            "label": "u_pred (Encoder Ensemble)",
            "auroc": round(float(unc_stats["u_pred_200"]["bottom25_failure_auroc"]), 3),
            "r_vitl": round(float(unc_stats["u_pred_200"]["r_vs_vitl14_cos"]), 3),
            "r_snr": round(float(unc_stats["u_pred_200"]["r_vs_snr_splithalf"]), 3),
            "color": "#991B1B",
            "status": "REPLACED (Near-Chance Separation)",
        },
        {
            "id": "u_flow",
            "label": "u_flow (Rectified Flow ODE)",
            "auroc": round(float(unc_stats["u_flow_200"]["bottom25_failure_auroc"]), 3),
            "r_vitl": round(float(unc_stats["u_flow_200"]["r_vs_vitl14_cos"]), 3),
            "r_snr": round(float(unc_stats["u_flow_200"]["r_vs_snr_splithalf"]), 3),
            "color": "#9A3412",
            "status": f"PRIOR MONITOR (r_SNR={round(float(unc_stats['u_flow_200']['r_vs_snr_splithalf']),3)})",
        },
        {
            "id": "u_img",
            "label": "u_img (8-Seed Image Spread)",
            "auroc": round(float(unc_stats["u_img_clip_40"]["bottom25_failure_auroc"]), 3),
            "r_vitl": round(float(unc_stats["u_img_clip_40"]["r_vs_vitl14_cos"]), 3),
            "r_snr": round(float(unc_stats["u_img_clip_40"]["r_vs_snr_splithalf"]), 3),
            "color": "#0D5C53",
            "status": "IMPLEMENTED CALIBRATOR",
        },
    ]

    sem_dist_view = [
        {
            "quartile": q["quartile"],
            "mean_dist": round(float(q["mean_dist"]), 3),
            "retrieval_top1": round(float(q["top1"]), 2),
            "vitl14_2way": round(float(q["vitl14_2way"]), 2),
        }
        for q in sem_q
    ]

    anomaly_ae = p4a["artifact_anomaly_ae"]
    n2n_dae = p4a["noise2noise_dae"]
    layout_best = p4b["best_layout_model"]

    pipeline_nodes = [
        {
            "id": "raw_eeg",
            "title": "Raw 1,000 Hz EEG",
            "subtitle": "63 channels · [-200, 800] ms",
            "kind": "standard",
            "status_tag": "INPUT STREAM",
            "shape": "(Trials, 63 ch, 1,000 Hz continuous) -> Epoched [-200, 800] ms",
            "params": "0 trainable parameters",
            "justification": "THINGS-EEG2 raw voltage recordings across 10 observers with strict SHA-256 test isolation.",
            "status": "Active Data Ingestion",
        },
        {
            "id": "zero_leak_prep",
            "title": "8-Stage Zero-Leak Prep",
            "subtitle": "Train-Only MVNN · 200 Hz",
            "kind": "standard",
            "status_tag": "PREPROCESSING",
            "shape": "(N, 63, 1,000) -> Standardized (N, 63, 200) @ 200 Hz",
            "params": "63x63 Ledoit-Wolf MVNN shrinkage whitener fit on train epochs only",
            "justification": "Inverts skull volume conduction while blocking test leakage; doubles linear test k=80 Top-5 retrieval (7.0% -> 14.0%).",
            "status": "Active Preprocessing Backbone",
        },
        {
            "id": "pathway1_layout",
            "title": "Pathway 1: EarlyLayoutMLP",
            "subtitle": "[50, 250] ms · 17 Visual Ch",
            "kind": "teal",
            "status_tag": "LAYOUT PATHWAY",
            "shape": "(B, 17, 40) flattened 680-D -> 256-D PCA -> (4, 16, 16) SD-VAE latent",
            "params": "547,152 trainable parameters",
            "justification": f"Posterior Visual-17 isolates early P100 luminance and layout (val MSE {layout_best['val_latent_mse']:.4f}, cos {layout_best['val_latent_cosine']:.3f}) to anchor SDEdit at t_init=0.85.",
            "status": "Implemented Structural Anchor",
        },
        {
            "id": "pathway2_brainclip",
            "title": "Brain-CLIP + Subject Adapter",
            "subtitle": "[0, 600] ms · 63 Channels",
            "kind": "standard",
            "status_tag": "SEMANTIC ENCODER",
            "shape": "(B, 63, 120) -> 1024-D L2 unit embedding (S^{1023})",
            "params": "2,527,104 (BrainCLIP) + 4,284/subject (SpatiotemporalAdapter)",
            "justification": "5-seed bootstrapped ensemble recovers 44.50% unseen 200-way retrieval (89x chance, 3.2x NICE ICLR 2024).",
            "status": "Implemented Retrieval Winner",
        },
        {
            "id": "pathway2_flow",
            "title": "RectifiedFlowPrior (ODE)",
            "subtitle": "15 Euler steps · sigma=0.0212",
            "kind": "standard",
            "status_tag": "MANIFOLD BRIDGE",
            "shape": "1024-D L2 -> K=8 Euler trajectories -> Raw OpenCLIP vector (norm ~22.2)",
            "params": "10,920,192 trainable parameters (depth=6 Residual MLP)",
            "justification": f"Bridges rank collapse (35.1 -> 65.2) and 22x norm scaling; empirical noise calibration sigma_cond={p6v['noise_calibration']['calibrated_sigma_cond']:.5f} prevents -19.0 pp drop.",
            "status": "Implemented Prior Generator",
        },
        {
            "id": "dual_sd15",
            "title": "Frozen SD 1.5 + IP-Adapter",
            "subtitle": "Empty Prompt '' · t_init=0.85",
            "kind": "teal",
            "status_tag": "IMPLEMENTED MODEL",
            "shape": "Layout (4,64,64) @ t_init=0.85 + Flow Prior (1024-D) -> 512x512 RGB",
            "params": "Frozen foundation weights (0 diffusion parameters trained on EEG)",
            "justification": "Fuses early structural geometry (+37% PixCorr64 to 0.179, BAG=0.925) with late semantics (80.54% ViT-L/14 2-way, BAG=0.613).",
            "status": "IMPLEMENTED FOR SYNTHESIS",
        },
        {
            "id": "non_circular_eval",
            "title": "Non-Circular Eval & 8-Seed u_img",
            "subtitle": "ViT-H/14 Withheld · BAG & AUROC",
            "kind": "ochre",
            "status_tag": "AUDIT & SAFETY",
            "shape": "8 seeds per concept -> OpenAI ViT-L/14 dispersion u_img + BAG(M)",
            "params": "Deterministic multi-backbone battery (ViT-L/14, Inc-v3, AlexNet, EffNet, ResNet50)",
            "justification": "Isolates causal cortical signal against Shuffled EEG (p=7.83e-28) and flags failures at AUROC=0.810 decoupled from raw SNR (r=0.003).",
            "status": "Active Verification Gate",
        },
        {
            "id": "anomaly_ae",
            "title": "Artifact Anomaly AE",
            "subtitle": "96.9k · 0.9908 ROC-AUC",
            "kind": "ochre",
            "status_tag": "DIAGNOSTIC ONLY",
            "shape": "(B, 63, 200) -> 64-D bottleneck -> Epoch reconstruction MSE score",
            "params": "96,927 trainable parameters",
            "justification": f"Flags 2.59% ({bio['anomaly_ae_16k']['n_flagged']}/16,000) single test trials without discarding data; removing flagged epochs leaves k=80 Top-1 invariant (42.0%).",
            "status": "Diagnostic Only (Non-Filtering)",
        },
        {
            "id": "n2n_dae",
            "title": "Noise2Noise 1D-Conv DAE",
            "subtitle": "94.6k · -8.7 pp Semantic Crash",
            "kind": "crimson",
            "status_tag": "EXCLUDED",
            "shape": "(B, 63, 200) -> 32-ch temporal bottleneck -> Denoised (B, 63, 200)",
            "params": "94,623 trainable parameters",
            "justification": f"Improved raw MSE SNR (+{n2n_dae['snr_gain_over_noisy_db']:.2f} dB) but temporal averaging erased fine ERP semantic phase, crashing k=1 Top-1 10.83% -> 2.13%.",
            "status": "EXCLUDED FROM PIPELINE",
        },
    ]

    trials = _stage_trial_assets(assets_dir, rec, unc, demo_idx)

    roadmap_rows = [
        {
            "bottleneck": "Fine Spatial Fidelity (PixCorr64 = 0.179)",
            "cause": "Skull volume conduction acts as a spatial low-pass filter, smoothing fine edges and wire-frame shapes.",
            "resolution": "Privileged fMRI Spatial Distillation (fmri_teacher.py scaffolded)",
            "gain": "Sharper early structural geometry while keeping test deployment 100% wearable scalp EEG.",
        },
        {
            "bottleneck": "Few-Shot Calibration Floor (K=20 dip to 7.36%; needs >=50 trials)",
            "cause": "Small-sample 63x63 MVNN covariance estimation noise destabilizes whitening at low trial counts.",
            "resolution": "Pooled 9-Subject Covariance Shrinkage Prior",
            "gain": "Stable sub-minute new-user calibration (K < 20) beating zero-shot transfer immediately.",
        },
        {
            "bottleneck": "Single-Trial SNR Gap (k=1: 12.0% vs. k=80: 44.5%)",
            "cause": "Low single-flash evoked amplitude (2-15 uV) combined with fixed temporal slicing boundaries.",
            "resolution": "Multi-Subject Foundation Pretraining + Learnable Soft Temporal Gating + Contrastive-Preserving Filtering",
            "gain": "Higher single-glance decoding reliability without Noise2Noise MSE semantic collapse.",
        },
        {
            "bottleneck": "Paradigm Scope & Perceptual Verification",
            "cause": "Current validation is bounded strictly to passive 5 Hz RSVP stimulus viewing.",
            "resolution": "Blinded Human 2-AFC Psychophysics & Volitional Mental-Imagery Studies",
            "gain": "Human-verified perceptual fidelity and controlled extension beyond passive viewing.",
        },
    ]

    return {
        "meta": {
            "sha256_lock": sha256_lock,
            "sha256_short": f"{sha256_lock[:8]}...{sha256_lock[-6:]}",
            "retrieval_winner": _mean(sub08_k["k80"]["ensemble_5seed"]["200way_top1"], 2),
            "recon_winner_vitl": _mean(rungs["neuroalign_dual_sdedit"]["clip_vitl14_2way"], 2),
            "recon_winner_pixcorr": _mean(rungs["neuroalign_dual_sdedit"]["pixcorr_64"], 3),
            "bag_sem": round(float(bag_cmp["clip_vitl14_2way"]["bag_locked_vs_shuffled"]), 3),
            "bag_lay": round(float(bag_cmp["pixcorr_64"]["bag_dual_vs_shuffled"]), 3),
            "u_img_auroc": round(float(unc_stats["u_img_clip_40"]["bottom25_failure_auroc"]), 3),
            "r_snr_decouple": round(float(unc_stats["u_flow_200"]["r_vs_snr_splithalf"]), 3),
            "saliency_ratio": round(float(bio["posterior_to_frontal_ratio"]), 2),
            "anti_mem_copies": int(anti_mem["n_copies_pixcorr_gt_075"]),
        },
        "pipeline_nodes": pipeline_nodes,
        "retrieval_rows": retrieval_rows,
        "reconstruction_rows": reconstruction_rows,
        "rep_scaling": rep_scaling,
        "bag_rows": bag_rows,
        "uncertainty_view": uncertainty_view,
        "sem_dist_view": sem_dist_view,
        "trials": trials,
        "roadmap_rows": roadmap_rows,
    }


def render_dashboard_html(data: Dict[str, Any]) -> str:
    m = data["meta"]
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NeuroAlign-LDM · Model Evaluation &amp; Diagnostic Audit</title>
<style>
  :root {{
    --bg: #F6F6F3;
    --card: #FFFFFF;
    --subtle: #F1F2EE;
    --line: #E2E4E8;
    --line-strong: #CBD5E1;
    --ink: #111827;
    --sec: #4B5563;
    --muted: #6B7280;
    --teal: #0D5C53;
    --teal-soft: #F0FDFA;
    --teal-line: #99F6E4;
    --ochre: #9A3412;
    --ochre-soft: #FFF7ED;
    --ochre-line: #FED7AA;
    --crimson: #991B1B;
    --crimson-soft: #FEF2F2;
    --crimson-line: #FECACA;
    --serif: Georgia, "Times New Roman", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Consolas, monospace;
    --radius: 5px;
    --shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
  }}

  * {{ box-sizing: border-box; }}
  html {{ scroll-behavior: smooth; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .num, .mono {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
  }}

  /* Sticky Minimal Header */
  .topbar {{
    position: sticky;
    top: 0;
    z-index: 40;
    background: #FFFFFF;
    border-bottom: 1px solid var(--line);
  }}
  .topbar-inner {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 9px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }}
  .brand-grp {{
    display: flex;
    align-items: baseline;
    gap: 10px;
  }}
  .wordmark {{
    font-family: var(--mono);
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 0.08em;
    color: var(--ink);
  }}
  .brand-sub {{
    font-size: 12px;
    color: var(--muted);
    border-left: 1px solid var(--line);
    padding-left: 10px;
  }}
  .nav-links {{
    display: flex;
    gap: 18px;
    flex-wrap: wrap;
  }}
  .nav-link {{
    text-decoration: none;
    font-size: 12.5px;
    color: var(--sec);
    padding: 4px 0;
    border-bottom: 2px solid transparent;
    font-weight: 500;
  }}
  .nav-link:hover {{ color: var(--ink); }}
  .nav-link.active {{
    color: var(--teal);
    border-bottom-color: var(--teal);
    font-weight: 600;
  }}
  .seal-stamp {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--sec);
    background: var(--subtle);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 3px 8px;
    white-space: nowrap;
  }}

  .wrap {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 24px 40px;
    display: flex;
    flex-direction: column;
    gap: 20px;
  }}

  .panel {{
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 20px 22px;
    scroll-margin-top: 62px;
  }}
  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 14px;
    border-bottom: 1px solid var(--line);
    padding-bottom: 10px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }}
  .sec-kicker {{
    font-family: var(--mono);
    font-size: 10.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 2px;
  }}
  .sec-title {{
    margin: 0;
    font-family: var(--serif);
    font-size: 18.5px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.01em;
  }}
  .sec-note {{
    margin: 2px 0 0;
    font-size: 12.5px;
    color: var(--sec);
  }}

  .tag {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 4px;
    border: 1px solid var(--line);
    background: var(--subtle);
    color: var(--sec);
    white-space: nowrap;
  }}
  .tag-teal {{ background: var(--teal-soft); color: var(--teal); border-color: var(--teal-line); }}
  .tag-ochre {{ background: var(--ochre-soft); color: var(--ochre); border-color: var(--ochre-line); }}
  .tag-crimson {{ background: var(--crimson-soft); color: var(--crimson); border-color: var(--crimson-line); }}

  /* Section 1: Summary & KPI Bar */
  .summary-top {{
    display: grid;
    grid-template-columns: 1.5fr 1fr;
    gap: 22px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--line);
    align-items: start;
  }}
  .summary-h1 {{
    margin: 0 0 8px;
    font-family: var(--serif);
    font-size: 23px;
    line-height: 1.25;
    font-weight: 700;
    color: var(--ink);
  }}
  .summary-thesis {{
    margin: 0;
    font-size: 13.5px;
    color: var(--sec);
    line-height: 1.55;
  }}
  .spec-table-box {{
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow: hidden;
  }}
  .spec-table-head {{
    background: var(--subtle);
    padding: 6px 11px;
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--sec);
    border-bottom: 1px solid var(--line);
  }}
  table.kv {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  table.kv td {{
    padding: 7px 11px;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  table.kv tr:last-child td {{ border-bottom: 0; }}
  table.kv td.k {{ color: var(--muted); font-weight: 600; width: 38%; white-space: nowrap; }}
  table.kv td.v {{ color: var(--ink); font-family: var(--mono); font-size: 11.5px; }}

  .kpi-bar {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    margin-top: 14px;
  }}
  .kpi-cell {{
    padding: 4px 16px 2px;
    border-right: 1px solid var(--line);
  }}
  .kpi-cell:first-child {{ padding-left: 0; }}
  .kpi-cell:last-child {{ border-right: 0; padding-right: 0; }}
  .kpi-num {{
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink);
    line-height: 1.2;
  }}
  .kpi-num.accent {{ color: var(--teal); }}
  .kpi-title {{
    font-size: 12px;
    font-weight: 600;
    color: var(--ink);
    margin-top: 3px;
  }}
  .kpi-sub {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    margin-top: 2px;
  }}

  /* Section 2: Architecture Schematic */
  .arch-wrap {{
    background: var(--bg);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 16px;
    overflow-x: auto;
  }}
  .arch-grid {{
    min-width: 1060px;
    width: 100%;
    display: grid;
    grid-template-columns: 1fr 28px 1.15fr 36px 1.25fr 28px 1.2fr 36px 1.15fr 28px 1.15fr;
    align-items: center;
  }}
  .node {{
    background: #FFFFFF;
    border: 1px solid var(--line-strong);
    border-radius: var(--radius);
    padding: 9px 11px;
    cursor: pointer;
    text-align: left;
    width: 100%;
    font-family: inherit;
    transition: border-color 0.12s ease, background-color 0.12s ease;
  }}
  .node:hover {{ border-color: var(--ink); }}
  .node.active {{
    border: 1.5px solid var(--teal);
    background: var(--teal-soft);
  }}
  .node-ochre {{ border-color: var(--ochre-line); background: var(--ochre-soft); }}
  .node-ochre.active {{ border-color: var(--ochre); border-width: 1.5px; }}
  .node-crimson {{ border-style: dashed; border-color: var(--crimson-line); background: var(--crimson-soft); }}
  .node-crimson.active {{ border-color: var(--crimson); border-width: 1.5px; }}
  .n-t {{ font-size: 12px; font-weight: 700; color: var(--ink); line-height: 1.25; margin-top: 4px; }}
  .n-s {{ font-family: var(--mono); font-size: 10.5px; color: var(--sec); margin-top: 2px; }}
  .arr {{ display: flex; align-items: center; justify-content: center; }}
  .branch-col {{ display: flex; flex-direction: column; gap: 10px; }}
  .pruned-divider {{
    border-top: 1px dashed #CBD5E1;
    margin-top: 14px;
    padding-top: 12px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .pruned-label {{
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
  }}
  .pruned-row {{
    display: grid;
    grid-template-columns: repeat(2, minmax(260px, 340px));
    gap: 12px;
  }}
  .drawer {{
    margin-top: 14px;
    border: 1px solid var(--line);
    border-left: 3px solid var(--teal);
    border-radius: var(--radius);
    padding: 13px 16px;
    background: #FFFFFF;
  }}
  .drawer-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 10px;
  }}
  .drawer-title {{ font-family: var(--serif); font-size: 15px; font-weight: 700; margin: 0; }}
  .drawer-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
  }}
  .d-cell {{
    border-right: 1px solid var(--line);
    padding-right: 10px;
  }}
  .d-cell:last-child {{ border-right: 0; padding-right: 0; }}
  .d-lbl {{
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 3px;
  }}
  .d-val {{ font-size: 12px; color: var(--ink); line-height: 1.4; }}

  /* Section 3: Leaderboard & Decision Summary */
  .bench-grid {{
    display: grid;
    grid-template-columns: 1.78fr 1fr;
    gap: 20px;
    align-items: start;
  }}
  .seg-tabs {{
    display: inline-flex;
    flex-shrink: 0;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    background: var(--subtle);
    padding: 2px;
    gap: 2px;
  }}
  .seg-btn {{
    border: 0;
    background: transparent;
    padding: 5px 12px;
    font-size: 12px;
    font-weight: 600;
    color: var(--sec);
    border-radius: 4px;
    cursor: pointer;
    font-family: inherit;
    white-space: nowrap;
  }}
  .seg-btn.active {{
    background: #FFFFFF;
    color: var(--ink);
    border: 1px solid var(--line);
  }}
  .tbl-box {{
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow-x: auto;
  }}
  table.academic {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }}
  table.academic th {{
    background: var(--subtle);
    color: var(--sec);
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    padding: 8px 10px;
    text-align: left;
    border-bottom: 1px solid var(--line);
    cursor: pointer;
    user-select: none;
    white-space: nowrap;
  }}
  table.academic th:hover {{ color: var(--ink); }}
  table.academic th.r, table.academic td.r {{ text-align: right; }}
  table.academic td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--line);
    vertical-align: middle;
  }}
  table.academic tr:last-child td {{ border-bottom: 0; }}
  table.academic tr.row-win {{
    background: var(--teal-soft);
  }}
  table.academic tr.row-win td:first-child {{
    border-left: 2.5px solid var(--teal);
  }}
  .m-title {{ font-weight: 600; color: var(--ink); }}
  .m-sub {{ font-size: 11px; color: var(--muted); margin-top: 1px; }}
  .bar-track {{
    width: 96px;
    height: 6px;
    background: #E5E7EB;
    border-radius: 2px;
    overflow: hidden;
  }}
  .bar-fill {{ height: 100%; }}

  .selection-panel {{
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 15px 16px;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    gap: 12px;
  }}
  .sel-h {{
    margin: 0;
    font-family: var(--serif);
    font-size: 15px;
    font-weight: 700;
    color: var(--ink);
    border-bottom: 1px solid var(--line);
    padding-bottom: 7px;
  }}
  .sel-item {{
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 2.5px solid var(--sel-c, var(--teal));
    border-radius: var(--radius);
    padding: 10px 12px;
  }}
  .sel-k {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--sel-c, var(--teal));
  }}
  .sel-m {{ font-size: 12.5px; font-weight: 700; color: var(--ink); margin: 2px 0 3px; }}
  .sel-p {{ margin: 0; font-size: 12px; color: var(--sec); line-height: 1.45; }}

  /* Section 4: Tufte Charts */
  .charts-grid {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }}
  .tufte-card {{
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 14px 15px;
    background: #FFFFFF;
    display: flex;
    flex-direction: column;
  }}
  .tc-head {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .tc-t {{ margin: 0; font-family: var(--serif); font-size: 14px; font-weight: 700; color: var(--ink); }}
  .tc-s {{ margin: 2px 0 0; font-size: 11px; color: var(--muted); }}
  .tc-leg {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 8px;
    font-size: 11px;
    color: var(--sec);
  }}
  .leg-i {{ display: inline-flex; align-items: center; gap: 5px; }}
  .leg-l {{ width: 12px; height: 2px; display: inline-block; }}
  .leg-b {{ width: 8px; height: 8px; display: inline-block; }}
  .tufte-note {{
    margin-top: 8px;
    font-size: 11.5px;
    color: var(--sec);
    border-top: 1px solid var(--line);
    padding-top: 7px;
    line-height: 1.4;
  }}

  /* Section 5: Error Forensics & Trial Inspector */
  .trial-strip-nav {{
    display: grid;
    grid-template-columns: repeat(11, minmax(0, 1fr));
    gap: 7px;
    margin-bottom: 14px;
  }}
  .t-btn {{
    border: 1px solid var(--line);
    background: var(--bg);
    border-radius: var(--radius);
    padding: 5px;
    cursor: pointer;
    text-align: left;
    font-family: inherit;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .t-btn:hover {{ border-color: var(--ink); }}
  .t-btn.active {{
    border: 1.5px solid var(--teal);
    background: var(--teal-soft);
  }}
  .t-btn.miss.active {{
    border-color: var(--ochre);
    background: var(--ochre-soft);
  }}
  .t-btn img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border-radius: 3px;
    display: block;
    background: #E5E7EB;
  }}
  .t-name {{
    font-size: 11px;
    font-weight: 700;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .t-stat {{
    font-family: var(--mono);
    font-size: 9.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }}
  .stage-box {{
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 15px 16px;
    background: var(--bg);
  }}
  .stage-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 12px;
  }}
  .stage-h {{ margin: 0; font-family: var(--serif); font-size: 17px; font-weight: 700; }}
  .metric-row {{ display: flex; flex-wrap: wrap; gap: 7px; }}
  .m-kv {{
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: 4px;
    padding: 4px 9px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink);
  }}
  .m-kv span {{ font-family: var(--sans); color: var(--muted); margin-right: 4px; }}
  .frames-row {{
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 10px;
  }}
  .frames-row.cols-5 {{
    grid-template-columns: repeat(5, minmax(0, 1fr));
  }}
  .frame {{
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 7px;
  }}
  .frame.deployed {{
    border: 1.5px solid var(--teal);
    background: var(--teal-soft);
  }}
  .frame img {{
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border-radius: 3px;
    display: block;
    background: #E5E7EB;
  }}
  .f-lbl {{ font-size: 11px; font-weight: 700; color: var(--ink); text-align: center; margin-top: 5px; }}
  .f-sub {{ font-size: 10px; color: var(--muted); text-align: center; }}

  .forensics-box {{
    margin-top: 12px;
    background: #FFFFFF;
    border: 1px solid var(--line);
    border-left: 3px solid var(--teal);
    border-radius: var(--radius);
    padding: 12px 14px;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 14px;
  }}
  .forensics-box.is-miss {{ border-left-color: var(--ochre); }}
  .f-col {{ border-right: 1px solid var(--line); padding-right: 12px; }}
  .f-col:last-child {{ border-right: 0; padding-right: 0; }}
  .f-head {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .f-txt {{ font-size: 12px; color: var(--ink); line-height: 1.45; margin: 0; }}

  /* Section 6: Roadmap + Governance Footer */
  .gov-footer {{
    border-top: 1px solid var(--line-strong);
    padding-top: 12px;
    margin-top: 16px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--sec);
  }}
  .gov-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .gov-mark {{
    width: 6px;
    height: 6px;
    border-radius: 99px;
    background: var(--teal);
    display: inline-block;
  }}

  .tooltip {{
    position: fixed;
    display: none;
    pointer-events: none;
    z-index: 100;
    background: #111827;
    color: #F9FAFB;
    padding: 7px 10px;
    border-radius: 4px;
    font-size: 11px;
    line-height: 1.45;
    max-width: 250px;
  }}

  @media (max-width: 1180px) {{
    .summary-top, .bench-grid, .charts-grid {{ grid-template-columns: 1fr; }}
    .kpi-bar {{ grid-template-columns: repeat(3, minmax(0, 1fr)); row-gap: 12px; }}
    .trial-strip-nav {{ grid-template-columns: repeat(6, minmax(0, 1fr)); }}
    .forensics-box {{ grid-template-columns: 1fr; }}
    .f-col {{ border-right: 0; padding-right: 0; border-bottom: 1px solid var(--line); padding-bottom: 8px; }}
    .f-col:last-child {{ border-bottom: 0; padding-bottom: 0; }}
  }}
  @media (max-width: 720px) {{
    .kpi-bar, .drawer-grid, .frames-row, .frames-row.cols-5 {{ grid-template-columns: 1fr 1fr; }}
    .trial-strip-nav {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  }}
</style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand-grp">
      <span class="wordmark">NEUROALIGN-LDM</span>
      <span class="brand-sub">Model Evaluation &amp; Diagnostic Audit</span>
    </div>
    <nav class="nav-links" aria-label="Section Navigation">
      <a class="nav-link active" href="#summary">Summary</a>
      <a class="nav-link" href="#architecture">Architecture</a>
      <a class="nav-link" href="#benchmarks">Benchmarks</a>
      <a class="nav-link" href="#telemetry">Telemetry</a>
      <a class="nav-link" href="#forensics">Error Forensics</a>
      <a class="nav-link" href="#future">Future Scope</a>
    </nav>
    <span class="seal-stamp">LOCKED TEST &middot; N=200 &middot; SHA-256 VERIFIED</span>
  </div>
</header>

<main class="wrap">

  <!-- SECTION 1: EXECUTIVE SUMMARY & AUDITED KPI MATRIX -->
  <section id="summary" class="panel">
    <div class="summary-top">
      <div>
        <div class="sec-kicker">Locked Phase 8 Evaluation Summary</div>
        <h1 class="summary-h1">Dual-Pathway Zero-Shot EEG-to-Image Reconstruction</h1>
        <p class="summary-thesis">
          Decodes unseen visual categories directly from 63-channel scalp EEG by mirroring early occipital layout
          (50&ndash;250 ms) and late occipitotemporal semantic (0&ndash;600 ms) pathways. Genuine cortical grounding is
          isolated via <strong>Brain-Attributable Gain (BAG)</strong> against deranged-label controls, while ambiguous reconstructions are
          automatically quarantined via <strong>8-seed generative dispersion (u_img)</strong>.
        </p>
      </div>
      <div class="spec-table-box">
        <div class="spec-table-head">Implemented System Specification</div>
        <table class="kv">
          <tr><td class="k">Retrieval Model</td><td class="v">5-Seed Brain-CLIP Ensemble</td></tr>
          <tr><td class="k">Synthesis Model</td><td class="v">Dual-Pathway SDEdit (t=0.85) + Flow Prior</td></tr>
          <tr><td class="k">Evaluation Protocol</td><td class="v">Zero-Overlap Held-Out &middot; Non-Circular Judges</td></tr>
        </table>
      </div>
    </div>

    <div class="kpi-bar">
      <div class="kpi-cell">
        <div class="kpi-num accent">{m['retrieval_winner']:.2f}%</div>
        <div class="kpi-title">Zero-Shot 200-Way Retrieval</div>
        <div class="kpi-sub">3.2&times; NICE SOTA &middot; 89&times; chance</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-num accent">{m['recon_winner_vitl']:.2f}%</div>
        <div class="kpi-title">Independent ViT-L/14 2-Way</div>
        <div class="kpi-sub">+31.1 pp vs. Shuffled Control</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-num">{m['bag_sem']:.3f} / {m['bag_lay']:.3f}</div>
        <div class="kpi-title">Causal BAG: Semantic / Layout</div>
        <div class="kpi-sub">p = 7.83e-28 &middot; Wilcoxon</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-num">{m['u_img_auroc']:.3f}</div>
        <div class="kpi-title">Automated Failure AUROC</div>
        <div class="kpi-sub">8-seed u_img &middot; r_SNR = {m['r_snr_decouple']:.3f}</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-num">{m['saliency_ratio']:.2f}&times;</div>
        <div class="kpi-title">Occipital Cortex Grounding</div>
        <div class="kpi-sub">Posterior-17 vs. Frontal-6</div>
      </div>
    </div>
  </section>

  <!-- SECTION 2: INTERACTIVE MODEL PIPELINE & EMPIRICAL PRUNING -->
  <section id="architecture" class="panel">
    <div class="sec-head">
      <div>
        <div class="sec-kicker">Section 2 &middot; Model Pipeline &amp; Ablation Pruning</div>
        <h2 class="sec-title">What Pipeline Was Built, and What Was Intentionally Pruned?</h2>
        <p class="sec-note">Select any stage, branch, diagnostic monitor, or pruned module to inspect verified tensor specifications.</p>
      </div>
      <span class="tag tag-teal mono" id="arch-selected">Inspecting: Frozen SD 1.5 + IP-Adapter</span>
    </div>

    <div class="arch-wrap">
      <div class="arch-grid" id="arch-diagram">
        <div style="grid-column:1;">
          <button type="button" class="node" data-node="raw_eeg">
            <span class="tag">INPUT</span>
            <div class="n-t">Raw 1,000 Hz EEG</div>
            <div class="n-s">63 ch &middot; [-200, 800] ms</div>
          </button>
        </div>
        <div class="arr" style="grid-column:2;">
          <svg width="24" height="20" viewBox="0 0 24 20"><path d="M1 10H20M15 5L21 10L15 15" fill="none" stroke="#9CA3AF" stroke-width="1.3"/></svg>
        </div>
        <div style="grid-column:3;">
          <button type="button" class="node" data-node="zero_leak_prep">
            <span class="tag">PREP</span>
            <div class="n-t">8-Stage Zero-Leak Prep</div>
            <div class="n-s">Train-Only MVNN &middot; 200 Hz</div>
          </button>
        </div>
        <div class="arr" style="grid-column:4;">
          <svg width="34" height="106" viewBox="0 0 34 106"><path d="M1 53H14V24H30M26 20L31 24L26 28M14 53V82H30M26 78L31 82L26 86" fill="none" stroke="#9CA3AF" stroke-width="1.3"/></svg>
        </div>
        <div class="branch-col" style="grid-column:5;">
          <button type="button" class="node" data-node="pathway1_layout">
            <span class="tag tag-teal">PATHWAY 1 &middot; LAYOUT</span>
            <div class="n-t">EarlyLayoutMLP (547k)</div>
            <div class="n-s">[50, 250] ms &middot; 17 Vis Ch</div>
          </button>
          <button type="button" class="node" data-node="pathway2_brainclip">
            <span class="tag">PATHWAY 2 &middot; SEMANTIC</span>
            <div class="n-t">Adapter + Brain-CLIP (2.53M)</div>
            <div class="n-s">[0, 600] ms &middot; 63 Ch</div>
          </button>
        </div>
        <div class="arr" style="grid-column:6;">
          <svg width="24" height="106" viewBox="0 0 24 106"><path d="M1 24H21M1 82H20M15 78L21 82L15 86" fill="none" stroke="#9CA3AF" stroke-width="1.3"/></svg>
        </div>
        <div class="branch-col" style="grid-column:7;">
          <div style="border:1px dashed #99F6E4;background:#F0FDFA;border-radius:4px;padding:8px 10px;">
            <span class="tag tag-teal">SDEdit INIT</span>
            <div class="n-t">Latent Spatial Seed (t=0.85)</div>
            <div class="n-s">(4, 16, 16) -> (4, 64, 64)</div>
          </div>
          <button type="button" class="node" data-node="pathway2_flow">
            <span class="tag">PRIOR BRIDGE</span>
            <div class="n-t">RectifiedFlowPrior (10.92M)</div>
            <div class="n-s">15 ODE steps &middot; sigma=0.0212</div>
          </button>
        </div>
        <div class="arr" style="grid-column:8;">
          <svg width="34" height="106" viewBox="0 0 34 106"><path d="M1 24H17V53H30M1 82H17V53M26 49L31 53L26 57" fill="none" stroke="#0D5C53" stroke-width="1.4"/></svg>
        </div>
        <div style="grid-column:9;">
          <button type="button" class="node active" data-node="dual_sd15">
            <span class="tag tag-teal">IMPLEMENTED</span>
            <div class="n-t">Frozen SD 1.5 + IP-Adapter</div>
            <div class="n-s">Empty Prompt "" &middot; t=0.85</div>
          </button>
        </div>
        <div class="arr" style="grid-column:10;">
          <svg width="24" height="20" viewBox="0 0 24 20"><path d="M1 10H20M15 5L21 10L15 15" fill="none" stroke="#9CA3AF" stroke-width="1.3"/></svg>
        </div>
        <div style="grid-column:11;">
          <button type="button" class="node node-ochre" data-node="non_circular_eval">
            <span class="tag tag-ochre">AUDIT &amp; UQ</span>
            <div class="n-t">Non-Circular + 8-Seed u_img</div>
            <div class="n-s">BAG=0.613 &middot; AUROC=0.810</div>
          </button>
        </div>
      </div>

      <div class="pruned-divider">
        <div class="pruned-label">Audited Auxiliary &amp; Pruned Modules (Empirical Rejection Gates)</div>
        <div class="pruned-row">
          <button type="button" class="node node-ochre" data-node="anomaly_ae">
            <span class="tag tag-ochre">DIAGNOSTIC ONLY &middot; 0.9908 AUC</span>
            <div class="n-t">Artifact Anomaly AE (96.9k)</div>
            <div class="n-s">Flags 2.59% (414/16,000) test epochs</div>
          </button>
          <button type="button" class="node node-crimson" data-node="n2n_dae">
            <span class="tag tag-crimson">EXCLUDED &middot; -8.7 PP CRASH</span>
            <div class="n-t">Noise2Noise 1D-Conv DAE (94.6k)</div>
            <div class="n-s">+3.01 dB SNR &middot; Top-1 10.83% -> 2.13%</div>
          </button>
        </div>
      </div>
    </div>

    <div class="drawer" id="spec-drawer" aria-live="polite"></div>
  </section>

  <!-- SECTION 3: BENCHMARK LEADERBOARD & ENGINEERING SELECTION -->
  <section id="benchmarks" class="panel">
    <div class="sec-head">
      <div>
        <div class="sec-kicker">Section 3 &middot; Comparative Evaluation (N = 200 Unseen Test Concepts)</div>
        <h2 class="sec-title">Which Candidate Performed Best, and Which Configuration Was Implemented?</h2>
        <p class="sec-note">Zero concept overlap with training (1,454) or validation (200). Click any numeric column header to re-sort.</p>
      </div>
      <div class="seg-tabs" role="tablist" aria-label="Leaderboard Switcher">
        <button type="button" class="seg-btn active" role="tab" aria-selected="true" data-tab="retrieval">Task A: 200-Way Retrieval</button>
        <button type="button" class="seg-btn" role="tab" aria-selected="false" data-tab="reconstruction">Task B: Causal Reconstruction Ladder</button>
      </div>
    </div>

    <div class="bench-grid">
      <div class="tbl-box">
        <table class="academic">
          <thead id="lb-thead"></thead>
          <tbody id="lb-tbody"></tbody>
        </table>
      </div>

      <aside class="selection-panel">
        <h3 class="sel-h">Engineering Selection Summary</h3>

        <div class="sel-item" style="--sel-c: var(--teal);">
          <div class="sel-k">Implemented Retrieval &middot; 5-Seed Ensemble</div>
          <div class="sel-m">44.50% Top-1 vs. 42.00% Single Fine-Tuned</div>
          <p class="sel-p">
            At k=80 trial averaging, empirical sensor noise is already attenuated; residual error shifts from
            signal variance to optimization variance. Averaging 5 concept-bootstrapped checkpoints adds +2.50 pp cleanly.
          </p>
        </div>

        <div class="sel-item" style="--sel-c: var(--teal);">
          <div class="sel-k">Implemented Synthesis &middot; Dual SDEdit (t_init=0.85)</div>
          <div class="sel-m">0.179 PixCorr64 &amp; 80.54% ViT-L/14 2-Way</div>
          <p class="sel-p">
            Selected over Semantic-Only (t_init=1.00, 0.131 PixCorr64) because seeding [50, 250] ms layout
            latents lifts pixel alignment by +37% (BAG = 0.925, p = 2.72e-7) and SSIM (0.293 &rarr; 0.323) with zero semantic penalty.
          </p>
        </div>

        <div class="sel-item" style="--sel-c: var(--crimson);">
          <div class="sel-k">Evidence-Driven Pruning</div>
          <div class="sel-m">Excluded Noise2Noise DAE &amp; Discriminative u_pred</div>
          <p class="sel-p">
            Dropped Noise2Noise DAE despite +3.01 dB waveform SNR gain because temporal MSE smoothing erased fine category
            ripples (10.83% &rarr; 2.13%). Replaced weak u_pred (0.579 AUROC) with 8-seed image dispersion u_img (0.810 AUROC).
          </p>
        </div>
      </aside>
    </div>
  </section>

  <!-- SECTION 4: AUDITED PERFORMANCE TELEMETRY -->
  <section id="telemetry" class="panel">
    <div class="sec-head">
      <div>
        <div class="sec-kicker">Section 4 &middot; Quantitative Telemetry (Pure Inline SVG)</div>
        <h2 class="sec-title">Scaling Law, Brain-Attributable Gain (BAG), and Failure Calibration</h2>
        <p class="sec-note">Hover over plotted points or bars to inspect locked test estimates and exact Wilcoxon statistics.</p>
      </div>
    </div>

    <div class="charts-grid">
      <div class="tufte-card">
        <div class="tc-head">
          <div>
            <h3 class="tc-t">Repetition Scaling Law (k = 1..80)</h3>
            <p class="tc-s">200-way Top-1 accuracy (%) vs. NICE 13.8%</p>
          </div>
          <span class="tag tag-teal num">44.50%</span>
        </div>
        <div id="chart-rep"></div>
        <div class="tc-leg" id="legend-rep"></div>
      </div>

      <div class="tufte-card">
        <div class="tc-head">
          <div>
            <h3 class="tc-t">Causal BAG Across 9 Non-Circular Metrics</h3>
            <p class="tc-s">Shuffled = 0.0 reference &middot; Oracle CLIP = 1.0</p>
          </div>
          <span class="tag tag-teal num">0.613 / 0.925</span>
        </div>
        <div id="chart-bag"></div>
        <div class="tc-leg">
          <span class="leg-i"><span class="leg-b" style="background:#64748B;"></span>Locked Semantic (t=1.00)</span>
          <span class="leg-i"><span class="leg-b" style="background:var(--teal);"></span>Implemented Dual SDEdit (t=0.85)</span>
        </div>
      </div>

      <div class="tufte-card">
        <div class="tc-head">
          <div>
            <h3 class="tc-t" id="c3-title">Failure Calibration Progression</h3>
            <p class="tc-s" id="c3-sub">AUROC for flagging bottom-25% errors</p>
          </div>
          <div class="seg-tabs" role="tablist">
            <button type="button" class="seg-btn active" data-c3="uq" style="padding:3px 8px;font-size:11px;">AUROC</button>
            <button type="button" class="seg-btn" data-c3="dist" style="padding:3px 8px;font-size:11px;">Q1&ndash;Q4 Dist</button>
          </div>
        </div>
        <div id="chart-c3"></div>
        <div class="tufte-note" id="c3-note"></div>
      </div>
    </div>
  </section>

  <!-- SECTION 5: ERROR FORENSICS & LOCKED TEST TRIAL INSPECTOR -->
  <section id="forensics" class="panel">
    <div class="sec-head">
      <div>
        <div class="sec-kicker">Section 5 &middot; Qualitative &amp; Diagnostic Trial Audit</div>
        <h2 class="sec-title">Error Forensics &amp; Unseen Locked Test Trial Inspector</h2>
        <p class="sec-note">Direct comparison across unseen stimuli, ablations, negative controls, and explicit root-cause diagnoses on misses.</p>
      </div>
      <div class="seg-tabs" role="group" aria-label="Trial Filter">
        <button type="button" class="seg-btn active" data-tfilter="all">All Trials (11)</button>
        <button type="button" class="seg-btn" data-tfilter="hit">Verified Hits (6)</button>
        <button type="button" class="seg-btn" data-tfilter="miss">Flagged Misses &middot; Root-Cause (5)</button>
      </div>
    </div>

    <div class="trial-strip-nav" id="trial-nav"></div>
    <div class="stage-box" id="trial-stage"></div>
  </section>

  <!-- SECTION 6: FUTURE SCOPE, OPEN CHALLENGES & GOVERNANCE FOOTER -->
  <section id="future" class="panel">
    <div class="sec-head">
      <div>
        <div class="sec-kicker">Section 6 &middot; Engineering Roadmap &amp; Scientific Boundaries</div>
        <h2 class="sec-title">Open Challenges &amp; Targeted Technical Resolutions</h2>
        <p class="sec-note">Explicit bottlenecks measured on locked test artifacts paired with scoped engineering fixes.</p>
      </div>
    </div>

    <div class="tbl-box">
      <table class="academic">
        <thead>
          <tr>
            <th style="width:23%;">Observed Bottleneck &amp; Metric</th>
            <th style="width:27%;">Potential Root Cause</th>
            <th style="width:26%;">Planned Technical Resolution</th>
            <th style="width:24%;">Expected Scientific Gain</th>
          </tr>
        </thead>
        <tbody id="roadmap-tbody"></tbody>
      </table>
    </div>

    <footer class="gov-footer" aria-label="Governance and Reproducibility Disclosures">
      <span class="gov-item"><span class="gov-mark"></span>Zero-Overlap 1,454 / 200 / 200 Splits</span>
      <span class="gov-item"><span class="gov-mark"></span>SHA-256 One-Shot Lock ({m['sha256_short']})</span>
      <span class="gov-item"><span class="gov-mark"></span>Non-Circular Vision Judges (ViT-H/14 Withheld)</span>
      <span class="gov-item"><span class="gov-mark"></span>Anti-Memorization {m['anti_mem_copies']}/200 &gt; 0.75 PixCorr (14,540 Photos)</span>
      <span class="gov-item"><span class="gov-mark"></span>30 Automated Unit Tests</span>
      <span class="gov-item"><span class="gov-mark"></span>Passive Viewing Only &middot; On-Device Cognitive Privacy</span>
    </footer>
  </section>

</main>

<div class="tooltip" id="tooltip" role="status" aria-hidden="true"></div>

<script id="dashboard-data">
window.DASHBOARD_DATA = {payload};
</script>
<script>
(function() {{
  "use strict";
  var D = window.DASHBOARD_DATA;
  var tip = document.getElementById("tooltip");

  function esc(s) {{
    return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  }}

  function showTip(evt, html) {{
    tip.innerHTML = html;
    tip.style.display = "block";
    tip.setAttribute("aria-hidden", "false");
    var x = evt.clientX + 12, y = evt.clientY - 12;
    if (x + 255 > window.innerWidth) x = evt.clientX - 255;
    if (y < 8) y = 8;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }}
  function hideTip() {{
    tip.style.display = "none";
    tip.setAttribute("aria-hidden", "true");
  }}

  // Sticky Nav Highlight
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-link"));
  var secs = navLinks.map(function(a) {{ return document.querySelector(a.getAttribute("href")); }});
  window.addEventListener("scroll", function() {{
    var y = window.scrollY + 95, act = 0;
    for (var i = 0; i < secs.length; i++) if (secs[i] && secs[i].offsetTop <= y) act = i;
    navLinks.forEach(function(a, i) {{ a.classList.toggle("active", i === act); }});
  }}, {{ passive: true }});

  // Section 2: Architecture Drawer
  var nodeMap = {{}};
  D.pipeline_nodes.forEach(function(n) {{ nodeMap[n.id] = n; }});

  function tagCls(k) {{
    if (k === "teal") return "tag-teal";
    if (k === "ochre") return "tag-ochre";
    if (k === "crimson") return "tag-crimson";
    return "";
  }}

  function selectNode(id) {{
    var n = nodeMap[id] || D.pipeline_nodes[5];
    document.querySelectorAll("[data-node]").forEach(function(b) {{
      b.classList.toggle("active", b.getAttribute("data-node") === n.id);
    }});
    document.getElementById("arch-selected").textContent = "Inspecting: " + n.title;
    var dr = document.getElementById("spec-drawer");
    var bCol = n.kind === "teal" ? "var(--teal)" : (n.kind === "ochre" ? "var(--ochre)" : (n.kind === "crimson" ? "var(--crimson)" : "#334155"));
    dr.style.borderLeftColor = bCol;
    dr.innerHTML =
      '<div class="drawer-top">' +
        '<h3 class="drawer-title">' + esc(n.title) + '</h3>' +
        '<span class="tag ' + tagCls(n.kind) + '">' + esc(n.status_tag) + '</span>' +
      '</div>' +
      '<div class="drawer-grid">' +
        '<div class="d-cell"><div class="d-lbl">Input &rarr; Output Shape</div><div class="d-val mono">' + esc(n.shape) + '</div></div>' +
        '<div class="d-cell"><div class="d-lbl">Trainable Parameters</div><div class="d-val mono">' + esc(n.params) + '</div></div>' +
        '<div class="d-cell"><div class="d-lbl">Empirical Justification</div><div class="d-val">' + esc(n.justification) + '</div></div>' +
        '<div class="d-cell"><div class="d-lbl">Audit Status</div><div class="d-val" style="font-weight:700;">' + esc(n.status) + '</div></div>' +
      '</div>';
  }}

  document.getElementById("architecture").addEventListener("click", function(e) {{
    var btn = e.target.closest("[data-node]");
    if (btn) selectNode(btn.getAttribute("data-node"));
  }});
  selectNode("dual_sd15");

  // Section 3: Sortable Leaderboard
  var lbTab = "retrieval";
  var lbSort = {{ key: "top1", dir: -1 }};

  function statusTag(txt, key) {{
    var c = key === "winner" ? "tag-teal" : (key === "control" ? "tag-crimson" : (key === "upperbound" ? "tag-ochre" : ""));
    return '<span class="tag ' + c + '">' + esc(txt) + '</span>';
  }}

  function renderLeaderboard() {{
    var th = document.getElementById("lb-thead");
    var tb = document.getElementById("lb-tbody");
    var cols, rows;
    if (lbTab === "retrieval") {{
      cols = [
        {{ key: "model", lbl: "Candidate Model", r: false }},
        {{ key: "top1", lbl: "Top-1 (k=80)", r: true }},
        {{ key: "bar", lbl: "Profile", r: false, ns: true }},
        {{ key: "top5", lbl: "Top-5", r: true }},
        {{ key: "two_way", lbl: "2-Way", r: true }},
        {{ key: "status", lbl: "Status", r: false }}
      ];
      rows = D.retrieval_rows.slice();
    }} else {{
      cols = [
        {{ key: "model", lbl: "Ladder Condition", r: false }},
        {{ key: "vitl14_2way", lbl: "ViT-L/14 2-Way", r: true }},
        {{ key: "bar", lbl: "Profile", r: false, ns: true }},
        {{ key: "pixcorr64", lbl: "PixCorr64", r: true }},
        {{ key: "ssim", lbl: "SSIM", r: true }},
        {{ key: "alexnet5_2way", lbl: "AlexNet(5)", r: true }},
        {{ key: "status", lbl: "Status", r: false }}
      ];
      rows = D.reconstruction_rows.slice();
    }}

    rows.sort(function(a, b) {{
      var va = a[lbSort.key], vb = b[lbSort.key];
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      if (typeof va === "string") return va.localeCompare(vb) * lbSort.dir;
      return (va - vb) * lbSort.dir;
    }});

    th.innerHTML = "<tr>" + cols.map(function(c) {{
      var mark = (!c.ns && lbSort.key === c.key) ? (lbSort.dir < 0 ? " &darr;" : " &uarr;") : "";
      return "<th" + (c.r ? ' class="r"' : "") + (c.ns ? "" : ' data-sort="' + c.key + '"') + ">" + esc(c.lbl) + mark + "</th>";
    }}).join("") + "</tr>";

    tb.innerHTML = rows.map(function(r) {{
      var cls = r.status_key === "winner" ? ' class="row-win"' : "";
      if (lbTab === "retrieval") {{
        var w = Math.min(100, (r.top1 / 50.0) * 100);
        var fc = r.status_key === "winner" ? "var(--teal)" : (r.status_key === "control" ? "var(--crimson)" : "#64748B");
        return "<tr" + cls + ">" +
          '<td><div class="m-title">' + esc(r.model) + '</div><div class="m-sub">' + esc(r.notes) + '</div></td>' +
          '<td class="r num" style="font-weight:700;">' + r.top1.toFixed(2) + '%</td>' +
          '<td><div class="bar-track"><div class="bar-fill" style="width:' + w.toFixed(1) + '%;background:' + fc + '"></div></div><div class="mono" style="font-size:10px;color:var(--muted);">' + esc(r.chance_mult) + '</div></td>' +
          '<td class="r num">' + (r.top5 !== null ? r.top5.toFixed(2) + "%" : "&mdash;") + '</td>' +
          '<td class="r num">' + (r.two_way !== null ? r.two_way.toFixed(2) + "%" : "&mdash;") + '</td>' +
          '<td>' + statusTag(r.status, r.status_key) + '</td>' +
        "</tr>";
      }} else {{
        var rw = Math.min(100, Math.max(0, r.vitl14_2way));
        var rc = r.status_key === "winner" ? "var(--teal)" : (r.status_key === "control" ? "var(--crimson)" : (r.status_key === "upperbound" ? "var(--ochre)" : "#64748B"));
        return "<tr" + cls + ">" +
          '<td><div class="m-title">' + esc(r.model) + '</div><div class="m-sub">' + esc(r.notes) + '</div></td>' +
          '<td class="r num" style="font-weight:700;">' + r.vitl14_2way.toFixed(2) + '%</td>' +
          '<td><div class="bar-track"><div class="bar-fill" style="width:' + rw.toFixed(1) + '%;background:' + rc + '"></div></div></td>' +
          '<td class="r num">' + r.pixcorr64.toFixed(3) + '</td>' +
          '<td class="r num">' + r.ssim.toFixed(3) + '</td>' +
          '<td class="r num">' + r.alexnet5_2way.toFixed(2) + '%</td>' +
          '<td>' + statusTag(r.status, r.status_key) + '</td>' +
        "</tr>";
      }}
    }}).join("");
  }}

  document.getElementById("lb-thead").addEventListener("click", function(e) {{
    var th = e.target.closest("th[data-sort]");
    if (!th) return;
    var k = th.getAttribute("data-sort");
    if (lbSort.key === k) lbSort.dir *= -1;
    else {{ lbSort.key = k; lbSort.dir = (k === "model" || k === "status") ? 1 : -1; }}
    renderLeaderboard();
  }});

  document.querySelectorAll("[data-tab]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      lbTab = btn.getAttribute("data-tab");
      document.querySelectorAll("[data-tab]").forEach(function(b) {{
        var on = b === btn; b.classList.toggle("active", on); b.setAttribute("aria-selected", on ? "true" : "false");
      }});
      lbSort = lbTab === "retrieval" ? {{ key: "top1", dir: -1 }} : {{ key: "vitl14_2way", dir: -1 }};
      renderLeaderboard();
    }});
  }});
  renderLeaderboard();

  // Section 4: Pure-SVG Tufte Charts
  function renderRepChart() {{
    var c = document.getElementById("chart-rep");
    var leg = document.getElementById("legend-rep");
    var W = 410, H = 250, pL = 38, pR = 16, pT = 14, pB = 30;
    var pw = W - pL - pR, ph = H - pT - pB;
    function xP(i) {{ return pL + (i / 3) * pw; }}
    function yP(v) {{ return pT + ph - (v / 50.0) * ph; }}

    var grid = '<line x1="' + pL + '" y1="' + (pT + ph) + '" x2="' + (W - pR) + '" y2="' + (pT + ph) + '" stroke="#CBD5E1" stroke-width="1"/>' +
      '<line x1="' + pL + '" y1="' + pT + '" x2="' + pL + '" y2="' + (pT + ph) + '" stroke="#CBD5E1" stroke-width="1"/>';
    [10, 20, 30, 40, 50].forEach(function(v) {{
      var y = yP(v);
      grid += '<line x1="' + pL + '" y1="' + y + '" x2="' + (W - pR) + '" y2="' + y + '" stroke="#ECEEF0" stroke-width="1"/>';
      grid += '<text x="' + (pL - 6) + '" y="' + (y + 3) + '" text-anchor="end" font-size="9.5" fill="#6B7280" font-family="ui-monospace,Consolas,monospace">' + v + '%</text>';
    }});
    grid += '<text x="' + (pL - 6) + '" y="' + (pT + ph + 3) + '" text-anchor="end" font-size="9.5" fill="#6B7280" font-family="ui-monospace,Consolas,monospace">0%</text>';

    var yNice = yP(D.rep_scaling.nice_baseline);
    var nice = '<line x1="' + pL + '" y1="' + yNice + '" x2="' + (W - pR) + '" y2="' + yNice + '" stroke="#9A3412" stroke-width="1.1" stroke-dasharray="4,3"/>' +
      '<text x="' + (W - pR - 2) + '" y="' + (yNice - 4) + '" text-anchor="end" font-size="9" font-weight="600" fill="#9A3412" font-family="ui-monospace,Consolas,monospace">NICE ICLR 2024: 13.8%</text>';

    var xLbls = D.rep_scaling.labels.map(function(l, i) {{
      return '<text x="' + xP(i) + '" y="' + (H - 9) + '" text-anchor="middle" font-size="10.5" fill="#111827" font-family="ui-monospace,Consolas,monospace">' + l + '</text>';
    }}).join("");

    var lines = "", dots = "";
    D.rep_scaling.series.forEach(function(s) {{
      var pts = s.values.map(function(v, i) {{ return xP(i).toFixed(1) + "," + yP(v).toFixed(1); }}).join(" ");
      lines += '<polyline fill="none" stroke="' + s.color + '" stroke-width="' + s.width + '"' + (s.dashed ? ' stroke-dasharray="4,3"' : "") + ' points="' + pts + '"/>';
      s.values.forEach(function(v, i) {{
        dots += '<circle cx="' + xP(i).toFixed(1) + '" cy="' + yP(v).toFixed(1) + '" r="3" fill="#FFFFFF" stroke="' + s.color + '" stroke-width="1.8"/>';
      }});
    }});

    var zones = D.rep_scaling.labels.map(function(l, i) {{
      return '<rect class="rep-z" data-k="' + i + '" x="' + (xP(i) - 36) + '" y="' + pT + '" width="72" height="' + ph + '" fill="transparent" style="cursor:crosshair"/>';
    }}).join("");

    c.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" aria-label="Repetition Scaling Law">' +
      grid + nice + lines + dots +
      '<line id="rep-vr" x1="0" y1="' + pT + '" x2="0" y2="' + (pT + ph) + '" stroke="#9CA3AF" stroke-width="1" stroke-dasharray="2,2" style="display:none"/>' +
      xLbls + zones + '</svg>';

    leg.innerHTML = D.rep_scaling.series.map(function(s) {{
      return '<span class="leg-i"><span class="leg-l" style="background:' + s.color + ';border-top:' + (s.dashed ? '2px dashed ' + s.color : 'none') + '"></span>' + esc(s.name) + '</span>';
    }}).join("");

    var vr = document.getElementById("rep-vr");
    c.querySelectorAll(".rep-z").forEach(function(z) {{
      z.addEventListener("mousemove", function(evt) {{
        var idx = parseInt(z.getAttribute("data-k"), 10);
        vr.setAttribute("x1", xP(idx)); vr.setAttribute("x2", xP(idx)); vr.style.display = "block";
        var h = '<div style="font-weight:700;border-bottom:1px solid #374151;margin-bottom:3px;padding-bottom:2px;">' + D.rep_scaling.labels[idx] + ' (200-Way Top-1)</div>';
        D.rep_scaling.series.forEach(function(s) {{
          h += '<div style="display:flex;justify-content:space-between;gap:10px;"><span>' + esc(s.name) + '</span><strong class="mono">' + s.values[idx].toFixed(2) + '%</strong></div>';
        }});
        showTip(evt, h);
      }});
      z.addEventListener("mouseleave", function() {{ vr.style.display = "none"; hideTip(); }});
    }});
  }}

  function renderBagChart() {{
    var c = document.getElementById("chart-bag");
    var rows = D.bag_rows;
    var W = 420, H = 268, pL = 88, pR = 44, pT = 20, pB = 24;
    var pw = W - pL - pR, ph = H - pT - pB;
    var xMax = 2.85;
    function xP(v) {{ return pL + (Math.min(xMax, Math.max(0, v)) / xMax) * pw; }}

    var grid = '<line x1="' + pL + '" y1="' + pT + '" x2="' + pL + '" y2="' + (H - pB) + '" stroke="#CBD5E1" stroke-width="1"/>';
    [0.0, 0.5, 1.0, 1.5, 2.0, 2.5].forEach(function(v) {{
      var x = xP(v), isOr = Math.abs(v - 1.0) < 1e-6;
      grid += '<line x1="' + x.toFixed(1) + '" y1="' + pT + '" x2="' + x.toFixed(1) + '" y2="' + (H - pB) + '" stroke="' + (isOr ? "#9A3412" : "#ECEEF0") + '" stroke-width="1"' + (isOr ? ' stroke-dasharray="3,3"' : "") + '/>';
      grid += '<text x="' + x.toFixed(1) + '" y="' + (H - 7) + '" text-anchor="middle" font-size="9" fill="' + (isOr ? "#9A3412" : "#6B7280") + '" font-family="ui-monospace,Consolas,monospace">' + v.toFixed(1) + '</text>';
    }});
    grid += '<text x="' + xP(1.0).toFixed(1) + '" y="11" text-anchor="middle" font-size="8.5" font-weight="600" fill="#9A3412" font-family="ui-monospace,Consolas,monospace">Oracle=1.0</text>';

    var rH = ph / rows.length, bars = "";
    rows.forEach(function(r, i) {{
      var y = pT + i * rH;
      var wS = Math.max(2, xP(r.semantic) - pL);
      var wD = Math.max(2, xP(r.dual) - pL);
      bars += '<g class="b-row" data-b="' + i + '" style="cursor:pointer">';
      bars += '<rect x="0" y="' + y.toFixed(1) + '" width="' + W + '" height="' + rH.toFixed(1) + '" fill="transparent"/>';
      bars += '<text x="' + (pL - 6) + '" y="' + (y + rH * 0.56).toFixed(1) + '" text-anchor="end" font-size="9.8" fill="#111827">' + esc(r.label) + '</text>';
      bars += '<rect x="' + pL + '" y="' + (y + 3).toFixed(1) + '" width="' + wS.toFixed(1) + '" height="7" fill="#64748B"/>';
      bars += '<rect x="' + pL + '" y="' + (y + 12).toFixed(1) + '" width="' + wD.toFixed(1) + '" height="7" fill="#0D5C53"/>';
      bars += '<text x="' + (pL + Math.max(wS, wD) + 5).toFixed(1) + '" y="' + (y + 16).toFixed(1) + '" font-size="9" font-weight="700" fill="#111827" font-family="ui-monospace,Consolas,monospace">' + r.dual.toFixed(2) + '</text>';
      bars += '</g>';
    }});

    c.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" aria-label="Causal BAG Horizontal Bar Chart">' + grid + bars + '</svg>';
    c.querySelectorAll(".b-row").forEach(function(g) {{
      g.addEventListener("mousemove", function(evt) {{
        var r = rows[parseInt(g.getAttribute("data-b"), 10)];
        var pS = r.p_sem < 0.001 ? r.p_sem.toExponential(2) : r.p_sem.toFixed(4);
        var pD = r.p_dual_sem < 0.001 ? r.p_dual_sem.toExponential(2) : r.p_dual_sem.toFixed(3);
        showTip(evt,
          '<div style="font-weight:700;margin-bottom:3px;">' + esc(r.label) + '</div>' +
          '<div>Semantic (t=1.00): <strong class="mono">' + r.semantic.toFixed(3) + '</strong></div>' +
          '<div>Dual SDEdit (t=0.85): <strong class="mono">' + r.dual.toFixed(3) + '</strong></div>' +
          '<div style="color:#D1D5DB;font-size:10px;margin-top:2px;">p(vs Shuf)=' + pS + ' &middot; p(Dual vs Sem)=' + pD + '</div>'
        );
      }});
      g.addEventListener("mouseleave", hideTip);
    }});
  }}

  var c3Mode = "uq";
  function renderC3() {{
    var c = document.getElementById("chart-c3");
    var t = document.getElementById("c3-title");
    var sub = document.getElementById("c3-sub");
    var note = document.getElementById("c3-note");
    var W = 400, H = 235, pL = 38, pR = 52, pT = 16, pB = 30;
    var pw = W - pL - pR, ph = H - pT - pB;

    if (c3Mode === "uq") {{
      t.textContent = "Failure Calibration Progression";
      sub.textContent = "AUROC for flagging bottom-25% errors";
      var items = D.uncertainty_view;
      function yU(v) {{ return pT + ph - v * ph; }}
      var g = '<line x1="' + pL + '" y1="' + pT + '" x2="' + pL + '" y2="' + (pT + ph) + '" stroke="#CBD5E1" stroke-width="1"/>';
      [0.0, 0.25, 0.50, 0.75, 1.0].forEach(function(v) {{
        var y = yU(v), isC = Math.abs(v - 0.5) < 1e-6;
        g += '<line x1="' + pL + '" y1="' + y + '" x2="' + (W - pR) + '" y2="' + y + '" stroke="' + (isC ? "#991B1B" : "#ECEEF0") + '" stroke-width="1"' + (isC ? ' stroke-dasharray="3,3"' : "") + '/>';
        g += '<text x="' + (pL - 6) + '" y="' + (y + 3) + '" text-anchor="end" font-size="9" fill="' + (isC ? "#991B1B" : "#6B7280") + '" font-family="ui-monospace,Consolas,monospace">' + v.toFixed(2) + '</text>';
      }});
      g += '<text x="' + (W - pR + 5) + '" y="' + (yU(0.5) + 3) + '" font-size="9" font-weight="600" fill="#991B1B" font-family="ui-monospace,Consolas,monospace">0.50 Floor</text>';
      var slot = pw / items.length, bw = 46;
      var bars = items.map(function(it, i) {{
        var cx = pL + slot * (i + 0.5), y = yU(it.auroc);
        return '<g class="c3u" data-i="' + i + '" style="cursor:pointer">' +
          '<rect x="' + (cx - bw/2).toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + bw + '" height="' + (yU(0) - y).toFixed(1) + '" fill="' + it.color + '"/>' +
          '<text x="' + cx.toFixed(1) + '" y="' + (y - 5).toFixed(1) + '" text-anchor="middle" font-size="11" font-weight="700" fill="#111827" font-family="ui-monospace,Consolas,monospace">' + it.auroc.toFixed(3) + '</text>' +
          '<text x="' + cx.toFixed(1) + '" y="' + (H - 10).toFixed(1) + '" text-anchor="middle" font-size="10.5" font-weight="600" fill="#111827" font-family="ui-monospace,Consolas,monospace">' + esc(it.id) + '</text>' +
        '</g>';
      }}).join("");
      c.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" aria-label="Failure Calibration Progression">' + g + bars + '</svg>';
      note.innerHTML = 'Zero raw-SNR correlation (<span class="mono">r = ' + D.meta.r_snr_decouple.toFixed(3) + ', p = 0.971</span>) confirms <span class="mono">u_img</span> isolates conceptual ambiguity, not electrode noise.';
      c.querySelectorAll(".c3u").forEach(function(el) {{
        el.addEventListener("mousemove", function(evt) {{
          var it = items[parseInt(el.getAttribute("data-i"), 10)];
          showTip(evt, '<div style="font-weight:700;">' + esc(it.label) + '</div><div>AUROC: <strong class="mono">' + it.auroc.toFixed(3) + '</strong></div><div>r vs ViT-L/14: <strong class="mono">' + it.r_vitl.toFixed(3) + '</strong></div><div>' + esc(it.status) + '</div>');
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }} else {{
      t.textContent = "Distance Quartiles (Q1 to Q4)";
      sub.textContent = "Resilience from nearest (Q1) to farthest (Q4) unseen concepts";
      var qs = D.sem_dist_view, pRD = 18, pwD = W - pL - pRD;
      function yQ(v) {{ return pT + ph - (v / 100.0) * ph; }}
      var gq = '<line x1="' + pL + '" y1="' + pT + '" x2="' + pL + '" y2="' + (pT + ph) + '" stroke="#CBD5E1" stroke-width="1"/>';
      [0, 25, 50, 75, 100].forEach(function(v) {{
        var y = yQ(v);
        gq += '<line x1="' + pL + '" y1="' + y + '" x2="' + (W - pRD) + '" y2="' + y + '" stroke="#ECEEF0" stroke-width="1"/>';
        gq += '<text x="' + (pL - 6) + '" y="' + (y + 3) + '" text-anchor="end" font-size="9" fill="#6B7280" font-family="ui-monospace,Consolas,monospace">' + v + '%</text>';
      }});
      var slQ = pwD / qs.length, bwQ = 22;
      var bq = qs.map(function(q, i) {{
        var cx = pL + slQ * (i + 0.5), y1 = yQ(q.retrieval_top1), y2 = yQ(q.vitl14_2way);
        return '<g class="c3q" data-i="' + i + '" style="cursor:pointer">' +
          '<rect x="' + (cx - bwQ - 2).toFixed(1) + '" y="' + y1.toFixed(1) + '" width="' + bwQ + '" height="' + (yQ(0) - y1).toFixed(1) + '" fill="#0D5C53"/>' +
          '<text x="' + (cx - bwQ/2 - 2).toFixed(1) + '" y="' + (y1 - 4).toFixed(1) + '" text-anchor="middle" font-size="9" font-weight="700" fill="#0D5C53" font-family="ui-monospace,Consolas,monospace">' + q.retrieval_top1.toFixed(0) + '%</text>' +
          '<rect x="' + (cx + 2).toFixed(1) + '" y="' + y2.toFixed(1) + '" width="' + bwQ + '" height="' + (yQ(0) - y2).toFixed(1) + '" fill="#64748B"/>' +
          '<text x="' + (cx + bwQ/2 + 2).toFixed(1) + '" y="' + (y2 - 4).toFixed(1) + '" text-anchor="middle" font-size="9" font-weight="700" fill="#334155" font-family="ui-monospace,Consolas,monospace">' + q.vitl14_2way.toFixed(1) + '%</text>' +
          '<text x="' + cx.toFixed(1) + '" y="' + (H - 10).toFixed(1) + '" text-anchor="middle" font-size="10" font-weight="600" fill="#111827" font-family="ui-monospace,Consolas,monospace">' + q.quartile + '</text>' +
        '</g>';
      }}).join("");
      c.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" aria-label="Distance Quartiles">' + gq + bq + '</svg>';
      note.innerHTML = '<div class="tc-leg" style="margin:0 0 6px 0;"><span class="leg-item"><span class="leg-sw" style="background:#0D5C53;height:8px"></span>200-Way Top-1 (%)</span><span class="leg-item"><span class="leg-sw" style="background:#64748B;height:8px"></span>ViT-L/14 2-Way (%)</span></div>Farthest unseen quartile Q4 preserves <span class="mono">44.0%</span> retrieval (<span class="mono">rho = -0.063</span>) and <span class="mono">74.4%</span> ViT-L/14 reconstruction.';
      c.querySelectorAll(".c3q").forEach(function(el) {{
        el.addEventListener("mousemove", function(evt) {{
          var q = qs[parseInt(el.getAttribute("data-i"), 10)];
          showTip(evt, '<div style="font-weight:700;">' + q.quartile + ' (CLIP dist ' + q.mean_dist.toFixed(3) + ')</div><div>Retrieval Top-1: <strong class="mono">' + q.retrieval_top1.toFixed(1) + '%</strong></div><div>ViT-L/14 2-Way: <strong class="mono">' + q.vitl14_2way.toFixed(2) + '%</strong></div>');
        }});
        el.addEventListener("mouseleave", hideTip);
      }});
    }}
  }}

  document.querySelectorAll("[data-c3]").forEach(function(b) {{
    b.addEventListener("click", function() {{
      c3Mode = b.getAttribute("data-c3");
      document.querySelectorAll("[data-c3]").forEach(function(x) {{ x.classList.toggle("active", x === b); }});
      renderC3();
    }});
  }});
  renderRepChart();
  renderBagChart();
  renderC3();

  // Section 5: Error Forensics & Trial Inspector
  var tFilter = "all";
  var selTrialId = D.trials[0].id;

  function renderTrialNav() {{
    var list = D.trials.filter(function(t) {{ return tFilter === "all" || t.category === tFilter; }});
    if (!list.some(function(t) {{ return t.id === selTrialId; }}) && list.length > 0) selTrialId = list[0].id;
    document.getElementById("trial-nav").innerHTML = list.map(function(t) {{
      var act = t.id === selTrialId ? " active" : "";
      var missCls = t.category === "miss" ? " miss" : "";
      var tagTxt = t.category === "hit" ? ("cos " + t.vitl14_cos.toFixed(2)) : (t.u_img !== null ? ("u " + t.u_img.toFixed(3)) : ("cos " + t.vitl14_cos.toFixed(2)));
      return '<button type="button" class="t-btn' + missCls + act + '" data-tid="' + esc(t.id) + '">' +
        '<img src="' + esc(t.panels[0].src) + '" alt="' + esc(t.concept) + '">' +
        '<div class="t-name">' + esc(t.concept) + '</div>' +
        '<div class="t-stat"><span>' + esc(tagTxt) + '</span><span>' + (t.category === "hit" ? "HIT" : "MISS") + '</span></div>' +
      '</button>';
    }}).join("");
    renderTrialStage();
  }}

  function renderTrialStage() {{
    var t = D.trials.filter(function(x) {{ return x.id === selTrialId; }})[0] || D.trials[0];
    var isHit = t.category === "hit";
    var tagClass = isHit ? "tag-teal" : "tag-ochre";
    var colsCls = t.panels.length === 5 ? " cols-5" : "";
    var chips = [
      '<div class="m-kv"><span>ViT-L/14 Cos</span>' + t.vitl14_cos.toFixed(3) + '</div>',
      '<div class="m-kv"><span>EEG r_snr</span>' + t.r_snr.toFixed(3) + '</div>',
      t.u_img !== null
        ? '<div class="m-kv"><span>u_img (8-seed)</span>' + t.u_img.toFixed(4) + '</div>'
        : '<div class="m-kv"><span>u_flow (ODE)</span>' + t.u_flow.toFixed(3) + '</div>',
      '<div class="m-kv"><span>PixCorr64</span>' + t.pixcorr64.toFixed(3) + '</div>'
    ];
    if (t.top1_ret) chips.push('<div class="m-kv"><span>Top-1 Ret</span>' + esc(t.top1_ret) + '</div>');

    document.getElementById("trial-stage").innerHTML =
      '<div class="stage-top">' +
        '<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">' +
          '<h3 class="stage-h">Trial #' + t.test_idx + ' &mdash; ' + esc(t.concept) + '</h3>' +
          '<span class="tag ' + tagClass + '">' + esc(t.status_label) + '</span>' +
        '</div>' +
        '<div class="metric-row">' + chips.join("") + '</div>' +
      '</div>' +
      '<div class="frames-row' + colsCls + '">' +
        t.panels.map(function(p) {{
          return '<div class="frame' + (p.deployed ? " deployed" : "") + '">' +
            '<img src="' + esc(p.src) + '" alt="' + esc(t.concept + " " + p.label) + '">' +
            '<div class="f-lbl">' + esc(p.label) + '</div>' +
            '<div class="f-sub">' + esc(p.sub) + '</div>' +
          '</div>';
        }}).join("") +
      '</div>' +
      '<div class="forensics-box' + (isHit ? "" : " is-miss") + '">' +
        '<div class="f-col"><div class="f-head">' + (isHit ? "Neural Attribution Summary" : "Potential Scientific Root Cause") + '</div><p class="f-txt">' + esc(t.root_cause) + '</p></div>' +
        '<div class="f-col"><div class="f-head">Calibration Response</div><p class="f-txt">' + esc(t.calibration_response) + '</p></div>' +
        '<div class="f-col"><div class="f-head">Targeted Future Resolution</div><p class="f-txt">' + esc(t.future_fix) + '</p></div>' +
      '</div>';
  }}

  document.getElementById("trial-nav").addEventListener("click", function(e) {{
    var b = e.target.closest("[data-tid]");
    if (b) {{ selTrialId = b.getAttribute("data-tid"); renderTrialNav(); }}
  }});
  document.querySelectorAll("[data-tfilter]").forEach(function(b) {{
    b.addEventListener("click", function() {{
      tFilter = b.getAttribute("data-tfilter");
      document.querySelectorAll("[data-tfilter]").forEach(function(x) {{ x.classList.toggle("active", x === b); }});
      renderTrialNav();
    }});
  }});
  renderTrialNav();

  // Section 6: Roadmap Table
  document.getElementById("roadmap-tbody").innerHTML = D.roadmap_rows.map(function(r) {{
    return '<tr>' +
      '<td><strong class="mono" style="font-size:11.5px;color:var(--ochre);">' + esc(r.bottleneck) + '</strong></td>' +
      '<td>' + esc(r.cause) + '</td>' +
      '<td><strong>' + esc(r.resolution) + '</strong></td>' +
      '<td>' + esc(r.gain) + '</td>' +
    '</tr>';
  }}).join("");
}})();
</script>
</body>
</html>
"""


def verify_dashboard(dashboard_dir: Path, data: Dict[str, Any]) -> Dict[str, Any]:
    """Run strict offline, asset, emoji, sales/AI-hype, hardware-hygiene, forensics, and JS audits."""
    index_path = dashboard_dir / "index.html"
    assets_dir = dashboard_dir / "assets"
    html_text = index_path.read_text(encoding="utf-8")

    # 1. Verify all referenced image paths exist inside assets/ with non-zero size
    refs: List[str] = []
    for trial in data["trials"]:
        for p in trial["panels"]:
            refs.append(p["src"])
    for m in re.finditer(r'src="(assets/[^"]+)"', html_text):
        refs.append(m.group(1))

    missing = []
    for rel in sorted(set(refs)):
        fp = dashboard_dir / rel
        if not fp.is_file() or fp.stat().st_size == 0:
            missing.append(rel)
    if missing:
        raise AssertionError(f"Missing or empty assets: {missing}")

    # 2. Zero external CDN links
    ext_urls = re.findall(r"https?://[^\s\"'<>]+", html_text, flags=re.IGNORECASE)
    if ext_urls:
        raise AssertionError(f"External URLs prohibited: {ext_urls[:5]}")

    # 3. Zero emojis
    emojis = EMOJI_RE.findall(html_text)
    if emojis:
        raise AssertionError(f"Emojis prohibited in Swiss editorial UI: {emojis[:5]}")

    # 4. Zero AI hype / sales / pitch language
    hype = FORBIDDEN_HYPE_RE.findall(html_text)
    if hype:
        raise AssertionError(f"Forbidden hype/sales terms found: {hype[:5]}")

    # 5. Zero GPU VRAM / hardware mentions
    hw = FORBIDDEN_HARDWARE_RE.findall(html_text)
    if hw:
        raise AssertionError(f"Forbidden hardware/VRAM terms found: {hw[:5]}")

    # 6. Forensics coverage: >= 4 hits and >= 4 misses with non-empty diagnosis fields
    hits = [t for t in data["trials"] if t["category"] == "hit"]
    misses = [t for t in data["trials"] if t["category"] == "miss"]
    if len(hits) < 4 or len(misses) < 4:
        raise AssertionError(f"Insufficient trial coverage: hits={len(hits)}, misses={len(misses)}")
    for t in misses:
        if not (t["root_cause"].strip() and t["calibration_response"].strip() and t["future_fix"].strip()):
            raise AssertionError(f"Incomplete forensics on missed trial {t['id']}")

    # 7. JS syntax validation via node --check
    js_status = "SKIPPED"
    node_bin = shutil.which("node")
    if node_bin:
        scripts = re.findall(r"<script(?:\s+[^>]*)?>(.*?)</script>", html_text, flags=re.DOTALL)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
            tmp.write("\n".join(scripts))
            tmp_path = tmp.name
        try:
            res = subprocess.run([node_bin, "--check", tmp_path], capture_output=True, text=True)
            if res.returncode != 0:
                raise AssertionError(f"JS syntax error: {res.stderr}")
            js_status = "PASS (node --check)"
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    total_bytes = sum(f.stat().st_size for f in dashboard_dir.rglob("*") if f.is_file())
    trial_files = len(list((assets_dir / "trials").rglob("*.webp")))

    return {
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "trial_count": len(data["trials"]),
        "verified_hits": len(hits),
        "documented_misses": len(misses),
        "trial_asset_count": trial_files,
        "external_cdn_count": 0,
        "emoji_matches": 0,
        "hype_sales_matches": 0,
        "hardware_vram_matches": 0,
        "js_syntax_check": js_status,
        "status": "PASS",
    }


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    dashboard_dir = PATHS.outputs / "model_dashboard"
    assets_dir = dashboard_dir / "assets"
    # Clean stale previous trial assets cleanly
    if (assets_dir / "trials").exists():
        shutil.rmtree(assets_dir / "trials")
    dashboard_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    data = collect_dashboard_data(assets_dir)
    html = render_dashboard_html(data)

    index_path = dashboard_dir / "index.html"
    index_path.write_text(html, encoding="utf-8")

    bat_path = dashboard_dir / "OPEN_DASHBOARD.bat"
    bat_path.write_text(
        "@echo off\r\n"
        "title NeuroAlign-LDM - Model Evaluation & Diagnostic Audit\r\n"
        "start \"\" \"%~dp0index.html\"\r\n",
        encoding="utf-8",
    )

    audit = verify_dashboard(dashboard_dir, data)
    print(json.dumps(audit, indent=2))
    print(f"Built Swiss-editorial dashboard at: {index_path}")


if __name__ == "__main__":
    main()
