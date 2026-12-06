"""Phase 8 Part E: Export Master Zero-GPU Portable Test Bundle, Manifest, Report, & HTML."""

import argparse
import base64
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.evaluate_test import LOCKED_SUB08_TEST_SHA256, _load_test_k_reps
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.models.hygiene_aes import ArtifactAnomalyAE
from src.models.layout_vae import EarlyLayoutMLP
from src.utils.config import load_config
from src.utils.paths import PATHS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _b64_png(path: Path) -> str:
    if not path.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _write_cpu_demo_script(bundle_dir: Path) -> None:
    script = '''"""Standalone Zero-GPU CPU Live Replay & Test Verification for NeuroAlign-LDM Phase 8."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_bag, compute_pixcorr, compute_ssim
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.models.hygiene_aes import score_eeg_anomalies
from src.models.layout_vae import EarlyLayoutMLP


def main() -> None:
    t0 = time.perf_counter()
    bundle = Path(__file__).resolve().parent
    models = bundle / "portable_cpu_models"
    pack = np.load(bundle / "sample_test_pack.npz", allow_pickle=False)

    test_idx = pack["test_indices_20"].astype(np.int64)
    clip_te200 = pack["clip_test_norm_200"].astype(np.float32)

    # 1. Live CPU Brain-CLIP across k=1, 4, 16, 80
    ft = torch.load(models / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb = BrainCLIP(**ft["model_kwargs"]).eval()
    bb.load_state_dict(ft["backbone_state_dict"])
    ad = SpatiotemporalSubjectAdapter(63, 5).eval()
    ad.load_state_dict(ft["adapter_state_dict"])

    ret_by_k = {}
    z_k80 = None
    with torch.no_grad():
        for k in (1, 4, 16, 80):
            xk = torch.from_numpy(pack[f"eeg_k{k}_20"].astype(np.float32))
            zk = F.normalize(bb(ad(xk)).float(), dim=-1)
            if k == 80:
                z_k80 = zk
            sims = zk.numpy() @ clip_te200.T
            ranks = np.argsort(-sims, axis=1)
            top1 = float(np.mean(ranks[:, 0] == test_idx) * 100.0)
            top5 = float(np.mean([int(test_idx[i] in ranks[i, :5]) for i in range(len(test_idx))]) * 100.0)
            ret_by_k[f"k{k}"] = {"top1_pct": round(top1, 2), "top5_pct": round(top5, 2)}

        # 2. Live CPU Noise-Regularized Flow Prior (k=8 samples, w_prior=1.5)
        fp = torch.load(models / "flow_prior_best.pt", map_location="cpu", weights_only=False)
        prior = RectifiedFlowPrior(**fp["model_config"]).eval()
        prior.load_state_dict(fp["state_dict"])
        z_prior, _, u_flow = prior.sample_trajectories(
            z_k80,
            steps=int(fp["locked_inference"]["ode_steps"]),
            solver=str(fp["locked_inference"]["solver"]),
            guidance_scale=1.5,
            n_samples=8,
            seed=42,
            cfg_rescale=float(fp["locked_inference"].get("cfg_rescale", 0.85)),
        )

        # 3. Live CPU Early Layout Pathway (50-250ms Visual-17 -> PCA256 -> VAE 4x16x16)
        lay = torch.load(models / "sub-08_best_layout.pt", map_location="cpu", weights_only=False)
        pca = joblib.load(models / "vae_pca256_model.joblib")
        xe = pack["eeg_early_k80_20"].astype(np.float32).reshape(len(test_idx), -1)
        payload = lay["payload"]
        if payload["type"] == "mlp":
            out_dim = 256 if payload["target"] == "pca256" else 1024
            mlp = EarlyLayoutMLP(in_dim=xe.shape[1], out_dim=out_dim, hidden_dim=512, dropout=0.3).eval()
            mlp.load_state_dict(payload["state_dict"])
            p_raw = mlp(torch.from_numpy(xe)).numpy()
        else:
            p_raw = xe @ payload["coef"].T + payload["intercept"]
        if payload["target"] == "pca256":
            p_raw = pca.inverse_transform(p_raw)
        layout_latents = p_raw.reshape(-1, 4, 16, 16)

    # 4. Live CPU Artifact Anomaly AE on k=1 full epochs
    ae_scores, ae_flags, ae_thresh = score_eeg_anomalies(
        models / "sub-08_anomaly_ae.pt",
        pack["eeg_full200_k1_20"].astype(np.float32),
        batch_size=20,
        device="cpu",
    )

    # 5. Live CPU Image Metric & BAG Verification on the 20 unseen test images
    gt01 = pack["gt_64_20"].astype(np.float32) / 255.0
    lk01 = pack["locked_64_20"].astype(np.float32) / 255.0
    dl01 = pack["dual_64_20"].astype(np.float32) / 255.0
    sh01 = pack["shuffled_64_20"].astype(np.float32) / 255.0
    or01 = pack["oracle_64_20"].astype(np.float32) / 255.0

    pc_lk = float(np.mean([compute_pixcorr(lk01[i], gt01[i]) for i in range(len(gt01))]))
    pc_dl = float(np.mean([compute_pixcorr(dl01[i], gt01[i]) for i in range(len(gt01))]))
    pc_sh = float(np.mean([compute_pixcorr(sh01[i], gt01[i]) for i in range(len(gt01))]))
    pc_or = float(np.mean([compute_pixcorr(or01[i], gt01[i]) for i in range(len(gt01))]))

    ss_lk = float(np.mean([compute_ssim(lk01[i], gt01[i]) for i in range(len(gt01))]))
    ss_dl = float(np.mean([compute_ssim(dl01[i], gt01[i]) for i in range(len(gt01))]))
    ss_sh = float(np.mean([compute_ssim(sh01[i], gt01[i]) for i in range(len(gt01))]))
    ss_or = float(np.mean([compute_ssim(or01[i], gt01[i]) for i in range(len(gt01))]))

    out = {
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_runtime_sec": round(time.perf_counter() - t0, 3),
        "n_test_trials": int(len(test_idx)),
        "retrieval_200way_on_20pack": ret_by_k,
        "live_prior_norm_mean": round(float(z_prior.norm(dim=-1).mean().item()), 3),
        "live_mean_u_flow": round(float(u_flow.mean().item()), 4),
        "live_layout_shape": list(layout_latents.shape),
        "live_anomaly_ae": {
            "threshold": round(float(ae_thresh), 4),
            "mean_score": round(float(np.mean(ae_scores)), 4),
            "n_flagged": int(np.sum(ae_flags)),
        },
        "pack20_recomputed_image_bag": {
            "pixcorr64_semantic": round(pc_lk, 4),
            "pixcorr64_dual": round(pc_dl, 4),
            "pixcorr64_shuffled": round(pc_sh, 4),
            "pixcorr64_bag_dual": round(compute_bag(pc_dl, pc_sh, pc_or), 4),
            "ssim64_semantic": round(ss_lk, 4),
            "ssim64_dual": round(ss_dl, 4),
            "ssim64_shuffled": round(ss_sh, 4),
            "ssim64_bag_semantic": round(compute_bag(ss_lk, ss_sh, ss_or), 4),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
'''
    (bundle_dir / "run_cpu_demo_final.py").write_text(script, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Phase 8 Master Zero-GPU Final Bundle.")
    parser.parse_args()

    bundle_dir = PATHS.outputs / "final_bundle_phase8_test"
    models_dir = bundle_dir / "portable_cpu_models"
    figs_dir = bundle_dir / "figures"
    for d in (bundle_dir, models_dir, figs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Load locked Phase 8 metrics JSONs
    with (PATHS.metrics / "phase8_test_retrieval_biology.json").open("r", encoding="utf-8") as f:
        ret_bio = json.load(f)
    with (PATHS.metrics / "phase8_test_reconstruction_ladder.json").open("r", encoding="utf-8") as f:
        ladder = json.load(f)
    with (PATHS.metrics / "phase8_test_uncertainty_memorization.json").open("r", encoding="utf-8") as f:
        unc_mem = json.load(f)

    # Verify SHA-256 lock on sub-08/test_eeg.npy
    sub08_sha = _sha256_file(PATHS.processed / "sub-08" / "test_eeg.npy")
    if sub08_sha != LOCKED_SUB08_TEST_SHA256:
        raise RuntimeError(f"sub-08 test_eeg.npy SHA-256 changed: {sub08_sha}")

    # 2. Gather hashes of splits, norm stats, all 10 test_eeg.npy, and all final checkpoints
    all_configs = {
        name: load_config(f"{name}.yaml")
        for name in (
            "preprocess",
            "stage_hygiene_layout",
            "stage_brain_clip",
            "stage_multisubject",
            "stage_flow_prior",
            "stage_generation_eval",
        )
    }
    subjects = list(all_configs["stage_multisubject"]["subjects"])

    test_hashes = {
        f"data/processed/{sub}/test_eeg.npy": _sha256_file(PATHS.processed / sub / "test_eeg.npy")
        for sub in subjects
    }
    artifact_hashes = {
        "data/targets/splits.json": _sha256_file(PATHS.splits),
        "data/targets/clip_vith14_norm_stats.json": _sha256_file(PATHS.targets / "clip_vith14_norm_stats.json"),
    }
    ckpt_rel_paths = [
        "brain_clip_pilot/sub-08_best.pt",
        "brain_clip_10sub/unified_best.pt",
        "brain_clip_10sub/sub-08_finetuned.pt",
        "layout/sub-08_best_layout.pt",
        "hygiene/sub-08_anomaly_ae.pt",
        "flow_prior/flow_prior_best.pt",
        "loso/backbone_9sub.pt",
    ] + [f"brain_clip_ensemble/member_{i}.pt" for i in range(5)]

    for rel in ckpt_rel_paths:
        p = PATHS.checkpoints / rel
        if p.is_file():
            artifact_hashes[f"outputs/checkpoints/{rel}"] = _sha256_file(p)

    # Copy portable CPU checkpoints
    portable_sources = [
        (PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", "sub-08_finetuned.pt"),
        (PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt", "unified_best.pt"),
        (PATHS.checkpoints / "layout" / "sub-08_best_layout.pt", "sub-08_best_layout.pt"),
        (PATHS.targets / "vae_pca256_model.joblib", "vae_pca256_model.joblib"),
        (PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt", "flow_prior_best.pt"),
        (PATHS.checkpoints / "hygiene" / "sub-08_anomaly_ae.pt", "sub-08_anomaly_ae.pt"),
    ]
    for src_p, dst_name in portable_sources:
        shutil.copy2(src_p, models_dir / dst_name)

    # 3. Compute exact parameter counts & architectures
    ft_ck = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    fp_ck = torch.load(PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt", map_location="cpu", weights_only=False)
    ae_ck = torch.load(PATHS.checkpoints / "hygiene" / "sub-08_anomaly_ae.pt", map_location="cpu", weights_only=False)
    lay_ck = torch.load(PATHS.checkpoints / "layout" / "sub-08_best_layout.pt", map_location="cpu", weights_only=False)

    param_counts = {
        "BrainCLIP": _count_params(BrainCLIP(**ft_ck["model_kwargs"])),
        "SpatiotemporalSubjectAdapter": _count_params(SpatiotemporalSubjectAdapter(63, 5)),
        "RectifiedFlowPrior": _count_params(RectifiedFlowPrior(**fp_ck["model_config"])),
        "ArtifactAnomalyAE": _count_params(ArtifactAnomalyAE(**ae_ck["model_config"])),
        "EarlyLayoutMLP": _count_params(
            EarlyLayoutMLP(
                in_dim=17 * (int(lay_ck["early_sample_slice"][1]) - int(lay_ck["early_sample_slice"][0])),
                out_dim=256 if lay_ck["payload"]["target"] == "pca256" else 1024,
                hidden_dim=512,
                dropout=0.3,
            )
        )
        if lay_ck["payload"]["type"] == "mlp"
        else 0,
    }

    # 4. Collect Hardware Logs Phases 1-8 + Installed Packages
    hw_logs: Dict[str, Any] = {
        "phase8_test_eval": {
            "batch_size": ladder["batch_size_used"],
            "peak_vram_gb": ladder["peak_vram_gb"],
            "s_per_img_by_cond": ladder["s_per_img_by_cond"],
        }
    }
    for key, fname in (
        ("phase5_hardware_benchmark", "phase5_hardware_benchmark.json"),
        ("phase5_unified_val", "phase5_unified_val.json"),
        ("phase6_flow_prior_val", "phase6_flow_prior_val.json"),
        ("phase7_val_sweep", "phase7_val_sweep.json"),
        ("phase4c_brain_clip", "sub-08_phase4c_brain_clip.json"),
    ):
        fp = PATHS.metrics / fname
        if fp.is_file():
            with fp.open("r", encoding="utf-8") as f:
                hw_logs[key] = json.load(f)

    dists = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in importlib.metadata.distributions()
        if d.metadata.get("Name")
    )
    (bundle_dir / "requirements_snapshot.txt").write_text("\n".join(dists) + "\n", encoding="utf-8")

    pkg_versions = {}
    for pkg in ("torch", "diffusers", "transformers", "open_clip", "mne", "scikit-learn", "streamlit", "lpips", "pytorch_msssim", "scipy", "joblib", "pillow"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkg_versions[pkg] = "not-found"

    # 5. Build 20-trial CPU sample_test_pack.npz cleanly
    pack_idx = np.asarray(unc_mem["test_subset_40_indices"][:20], dtype=np.int64)
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    gt_rel = list(splits["test"]["image_paths"])
    concepts_20 = np.asarray([Path(gt_rel[int(i)]).parent.name for i in pack_idx])

    k_arrays = {
        k: _load_test_k_reps(
            "sub-08", k=k, channel_mode="all63", rng=(np.random.default_rng(42) if k < 80 else None)
        )[pack_idx].astype(np.float16)
        for k in (1, 4, 16, 80)
    }
    te_mmap = np.load(PATHS.processed / "sub-08" / "test_eeg.npy", mmap_mode="r")
    vis17 = resolve_channel_indices("sub-08", lay_ck["channel_mode"])
    t0_e, t1_e = [int(v) for v in lay_ck["early_sample_slice"]]
    early_raw = np.mean(te_mmap[pack_idx][:, :, vis17, t0_e:t1_e], axis=1, dtype=np.float32)
    early_std = standardize_per_trial_per_channel(early_raw).astype(np.float16)
    full200_k1 = standardize_per_trial_per_channel(np.asarray(te_mmap[pack_idx, 0, :, :], dtype=np.float32)).astype(np.float16)
    clip_te200 = np.load(PATHS.targets / "clip_vith14_test_norm.npy").astype(np.float16)

    recon_root = PATHS.reconstructions / "test_locked"

    def _pack_imgs(folder_or_paths: List[Path]) -> np.ndarray:
        out = np.empty((len(folder_or_paths), 64, 64, 3), dtype=np.uint8)
        for j, p in enumerate(folder_or_paths):
            with Image.open(p) as im:
                out[j] = np.asarray(im.convert("RGB").resize((64, 64), Image.BICUBIC), dtype=np.uint8)
        return out

    np.savez_compressed(
        bundle_dir / "sample_test_pack.npz",
        test_indices_20=pack_idx,
        concepts_20=concepts_20,
        eeg_k1_20=k_arrays[1],
        eeg_k4_20=k_arrays[4],
        eeg_k16_20=k_arrays[16],
        eeg_k80_20=k_arrays[80],
        eeg_early_k80_20=early_std,
        eeg_full200_k1_20=full200_k1,
        clip_test_norm_200=clip_te200,
        gt_64_20=_pack_imgs([PATHS.imgs / gt_rel[int(i)] for i in pack_idx]),
        locked_64_20=_pack_imgs([recon_root / "neuroalign_locked_semantic" / f"img_{int(i):03d}.png" for i in pack_idx]),
        dual_64_20=_pack_imgs([recon_root / "neuroalign_dual_sdedit" / f"img_{int(i):03d}.png" for i in pack_idx]),
        shuffled_64_20=_pack_imgs([recon_root / "shuffled_eeg" / f"img_{int(i):03d}.png" for i in pack_idx]),
        oracle_64_20=_pack_imgs([recon_root / "oracle_clip" / f"img_{int(i):03d}.png" for i in pack_idx]),
    )

    _write_cpu_demo_script(bundle_dir)

    # 6. Copy Phase 8 publication figures (+ key earlier phase figures)
    pub_figs = [
        "phase8_test_hero_grid.png",
        "phase8_test_ambiguity_maps.png",
        "phase8_test_bag_summary.png",
        "phase8_test_uncertainty_snr.png",
        "phase8_test_memorization_check.png",
        "phase8_test_semantic_distance.png",
        "phase8_test_rep_sweep.png",
        "phase8_test_scalp_saliency.png",
        "sub-08_phase3_erp_topomaps.png",
        "phase5_loso_learning_curve.png",
        "phase7_sdedit_tinit_sweep.png",
        "phase7_cfg_sweep.png",
    ]
    for fn in pub_figs:
        sp = PATHS.figures / fn
        if sp.is_file():
            shutil.copy2(sp, figs_dir / fn)

    # 7. Save final_test_results.json & reproducibility_manifest_final.json
    final_results = {
        "sub08_test_eeg_sha256_locked": sub08_sha,
        "locked_phase7_params": ladder["locked_params"],
        "retrieval_and_biology": ret_bio,
        "reconstruction_ladder_and_bag": ladder,
        "uncertainty_and_memorization": unc_mem,
    }
    with (bundle_dir / "final_test_results.json").open("w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    manifest = {
        "project": "NeuroAlign-LDM",
        "phase": "Phase 8: Final Locked 200-Concept Test Evaluation & Master Bundle",
        "python": sys.version,
        "platform": platform.platform(),
        "package_versions": pkg_versions,
        "parameter_counts": param_counts,
        "configs": all_configs,
        "test_eeg_sha256": test_hashes,
        "artifact_and_checkpoint_sha256": artifact_hashes,
        "hardware_rtx4050_logs": hw_logs,
    }
    with (bundle_dir / "reproducibility_manifest_final.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 8. Write FINAL_TEST_REPORT.md cleanly from exact Phase 8 numbers
    rungs = ladder["rungs"]
    bag = ladder["comparisons_and_bag"]
    swav_name = ladder.get("swav_backbone", "ResNet50_ImageNetV2")
    s08 = ret_bio["sub08_rep_comparison"]
    rep10 = ret_bio["rep_sweep_10sub"]
    loso = ret_bio["loso_sub10_test"]
    bio = ret_bio["biological_audits_sub08"]
    usnr = unc_mem["uncertainty_and_snr"]
    mem = unc_mem["anti_memorization"]
    sem_q = ret_bio["semantic_distance_test"]["quartiles_k80"]

    def _ci_fmt(d: Dict[str, Any], fmt: str = ".4f") -> str:
        return f"{d['mean']:{fmt}} [{d['ci95_low']:{fmt}}, {d['ci95_high']:{fmt}}]"

    order_rungs = [
        ("1. Early Layout VAE Only (50-250ms)", "vae_layout_only"),
        ("2. Raw Brain-CLIP Direct (No Prior)", "raw_brain_clip_no_prior"),
        ("3. Phase 4 Pilot (1-Sub) + Flow Prior", "pilot_1sub_flow_prior"),
        ("4. Phase 5 Unified (10-Sub) + Flow Prior", "unified_10sub_flow_prior"),
        ("5. NeuroAlign Semantic (`t=1.00`, k=80)", "neuroalign_locked_semantic"),
        ("6. NeuroAlign Dual SDEdit (`t=0.85`, k=80)", "neuroalign_dual_sdedit"),
        ("7. NeuroAlign Matched `k=4` (`t=1.00`)", "neuroalign_matched_k4"),
        ("8. Shuffled EEG Control (Derangement)", "shuffled_eeg"),
        ("9. Gaussian Noise EEG Control", "noise_eeg"),
        ("10. Oracle OpenAI/CLIP Upper Bound", "oracle_clip"),
    ]
    ladder_lines = []
    for label, rk in order_rungs:
        r = rungs[rk]
        ladder_lines.append(
            f"| {label} | {_ci_fmt(r['pixcorr_64'])} | {_ci_fmt(r['ssim'])} | "
            f"{_ci_fmt(r['clip_vitl14_cos'])} | {_ci_fmt(r['clip_vitl14_2way'], '.2f')} | "
            f"{_ci_fmt(r['inception_2way'], '.2f')} | {_ci_fmt(r['alexnet2_2way'], '.2f')} | "
            f"{_ci_fmt(r['alexnet5_2way'], '.2f')} | {_ci_fmt(r['effnet_b1_dist'])} | "
            f"{_ci_fmt(r['swav_dist'])} |"
        )
    ladder_md = "\n".join(ladder_lines)

    md = f"""# NeuroAlign-LDM — Final Locked 200-Concept Test Evaluation Report

- **Locked `sub-08/test_eeg.npy` SHA-256**: `{sub08_sha}` (unchanged pre/post evaluation; zero post-hoc tuning)
- **Frozen Phase 7 Hyperparameters**: `w_prior={ladder['locked_params']['w_prior']}`, `prior_n_samples={ladder['locked_params']['prior_n_samples']}`, `norm_mode={ladder['locked_params']['norm_mode']}`, `w_sd={ladder['locked_params']['guidance_scale']}`, `ip_adapter_scale={ladder['locked_params']['ip_adapter_scale']}`, `steps={ladder['locked_params']['num_inference_steps']}`, `batch_size={ladder['batch_size_used']}`, `t_init=1.00 / 0.85`
- **Hardware Performance**: Peak RTX 4050 VRAM `{ladder['peak_vram_gb']:.2f} GB` (`<= 5.20 GB` strict cutoff)

## Pillar 1 — Zero-Shot 200-Concept Brain Retrieval & Generalization

| Repetitions (`k`) | 10-Sub Ensemble 200-Way Top-1 | `sub-08` Ridge-63 | `sub-08` Pilot (1-Sub) | `sub-08` Fine-Tuned | `sub-08` 5-Seed Ensemble | `sub-08` Flow Prior | `sub-08` FT 2-Way / Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `k=1` (Single Trial) | {rep10['k1']['ensemble_mean10']['200way_top1']:.2f}% | {s08['k1']['ridge_all63']['200way_top1']['mean']:.2f}% | {s08['k1']['pilot_1sub']['200way_top1']['mean']:.2f}% | {s08['k1']['sub08_finetuned']['200way_top1']['mean']:.2f}% | {s08['k1']['ensemble_5seed']['200way_top1']['mean']:.2f}% | {s08['k1']['flow_prior_w1.5_k8']['200way_top1']['mean']:.2f}% | {s08['k1']['sub08_finetuned']['2way_top1']['mean']:.2f}% / {s08['k1']['sub08_finetuned']['200way_top5']['mean']:.2f}% |
| `k=4` | {rep10['k4']['ensemble_mean10']['200way_top1']:.2f}% | {s08['k4']['ridge_all63']['200way_top1']['mean']:.2f}% | {s08['k4']['pilot_1sub']['200way_top1']['mean']:.2f}% | {s08['k4']['sub08_finetuned']['200way_top1']['mean']:.2f}% | {s08['k4']['ensemble_5seed']['200way_top1']['mean']:.2f}% | {s08['k4']['flow_prior_w1.5_k8']['200way_top1']['mean']:.2f}% | {s08['k4']['sub08_finetuned']['2way_top1']['mean']:.2f}% / {s08['k4']['sub08_finetuned']['200way_top5']['mean']:.2f}% |
| `k=16` | {rep10['k16']['ensemble_mean10']['200way_top1']:.2f}% | {s08['k16']['ridge_all63']['200way_top1']['mean']:.2f}% | {s08['k16']['pilot_1sub']['200way_top1']['mean']:.2f}% | {s08['k16']['sub08_finetuned']['200way_top1']['mean']:.2f}% | {s08['k16']['ensemble_5seed']['200way_top1']['mean']:.2f}% | {s08['k16']['flow_prior_w1.5_k8']['200way_top1']['mean']:.2f}% | {s08['k16']['sub08_finetuned']['2way_top1']['mean']:.2f}% / {s08['k16']['sub08_finetuned']['200way_top5']['mean']:.2f}% |
| `k=80` | {rep10['k80']['ensemble_mean10']['200way_top1']:.2f}% | {s08['k80']['ridge_all63']['200way_top1']['mean']:.2f}% | {s08['k80']['pilot_1sub']['200way_top1']['mean']:.2f}% | {s08['k80']['sub08_finetuned']['200way_top1']['mean']:.2f}% | {s08['k80']['ensemble_5seed']['200way_top1']['mean']:.2f}% | {s08['k80']['flow_prior_w1.5_k8']['200way_top1']['mean']:.2f}% | {s08['k80']['sub08_finetuned']['2way_top1']['mean']:.2f}% / {s08['k80']['sub08_finetuned']['200way_top5']['mean']:.2f}% |

- **9-vs-1 LOSO Locked Test (`sub-10`)**:
  - `k=4`: Zero-Shot Identity `{loso['k4']['zero_shot_identity']['200way_top1']['mean']:.2f}%` -> Mean Adapter `{loso['k4']['zero_shot_mean_adapter']['200way_top1']['mean']:.2f}%` -> FiLM K20/50/200 `{loso['k4']['film_K20']['200way_top1']['mean']:.2f}% / {loso['k4']['film_K50']['200way_top1']['mean']:.2f}% / {loso['k4']['film_K200']['200way_top1']['mean']:.2f}%` -> LowRank K200 `{loso['k4']['lowrank_K200']['200way_top1']['mean']:.2f}%` -> Spatiotemporal K200 `{loso['k4']['spatiotemporal_K200']['200way_top1']['mean']:.2f}%`.
  - `k=80`: Zero-Shot Identity `{loso['k80']['zero_shot_identity']['200way_top1']['mean']:.2f}%` -> Mean Adapter `{loso['k80']['zero_shot_mean_adapter']['200way_top1']['mean']:.2f}%` -> Spatiotemporal K200 `{loso['k80']['spatiotemporal_K200']['200way_top1']['mean']:.2f}%`.
- **Semantic Distance Quartiles (`k=80`)**: Spearman `rho_top1={ret_bio['semantic_distance_test']['spearman_rho_top1']:.3f}`, `rho_vitl14_cos={ret_bio['semantic_distance_test']['spearman_rho_vitl14_cos']:.3f}`. Q1 (closest) Top-1 `{sem_q[0]['top1']:.2f}%` / ViT-L 2-way `{sem_q[0].get('vitl14_2way', 0):.2f}%`; Q4 (farthest) Top-1 `{sem_q[3]['top1']:.2f}%` / ViT-L 2-way `{sem_q[3].get('vitl14_2way', 0):.2f}%`.

## Pillar 2 — Biological Fidelity & Spatial Provenance (`sub-08`)
- **63-Channel vs Posterior-17 Masked (`sub-08_finetuned`)**: `k=80` Top-1 `{bio['k80_all_top1']:.2f}%` (All-63) vs `{bio['visual17_masked_k80']['200way_top1']['mean']:.2f}%` (Visual-17 masked); `k=4` Top-1 `{s08['k4']['sub08_finetuned']['200way_top1']['mean']:.2f}%` vs `{bio['visual17_masked_k4']['200way_top1']['mean']:.2f}%`.
- **Test Saliency Ratio**: Posterior-17 / Frontal-6 gradient saliency ratio = **`{bio['posterior_to_frontal_ratio']:.2f}x`**.
- **Anomaly-AE Audit (`16,000` single trials)**: Flagged `{bio['anomaly_ae_16k']['flag_rate'] * 100.0:.2f}%` (`{bio['anomaly_ae_16k']['n_flagged']} / {bio['anomaly_ae_16k']['n_trials']}`); excluding flagged trials gives `k=80` clean Top-1 `{bio['k80_clean_top1']:.2f}%` vs all `{bio['k80_all_top1']:.2f}%`, `k=1` clean `{bio['k1_clean_top1']:.2f}%` vs all `{bio['k1_rep0_all_top1']:.2f}%`.

## Pillar 3 — Master 10-Condition Progressive Ablation & Attribution Ladder (Strictly Non-Circular `N=200`)

| Condition | PixCorr64 [95% CI] | SSIM [95% CI] | ViT-L/14 Cos [95% CI] | ViT-L/14 2-Way [95% CI] | Inception 2-Way [95% CI] | AlexNet(2) 2-Way | AlexNet(5) 2-Way | EffNet-B1 Dist | {swav_name} Dist |
|---|---|---|---|---|---|---|---|---|---|
{ladder_md}

### Causal Attribution (`BAG`) & Paired Wilcoxon Tests
- **ViT-L/14 2-Way**: `BAG (vs Shuffled) = {bag['clip_vitl14_2way']['bag_locked_vs_shuffled']:.3f}` (`p={bag['clip_vitl14_2way']['p_locked_vs_shuffled']:.2e}`), `BAG (vs Noise) = {bag['clip_vitl14_2way']['bag_locked_vs_noise']:.3f}` (`p={bag['clip_vitl14_2way']['p_locked_vs_noise']:.2e}`).
- **ViT-L/14 Cosine**: `BAG (vs Shuffled) = {bag['clip_vitl14_cos']['bag_locked_vs_shuffled']:.3f}` (`p={bag['clip_vitl14_cos']['p_locked_vs_shuffled']:.2e}`).
- **Inception-v3 2-Way**: `BAG (vs Shuffled) = {bag['inception_2way']['bag_locked_vs_shuffled']:.3f}` (`p={bag['inception_2way']['p_locked_vs_shuffled']:.2e}`).
- **AlexNet(2) / AlexNet(5) 2-Way**: `BAG = {bag['alexnet2_2way']['bag_locked_vs_shuffled']:.3f}` / `{bag['alexnet5_2way']['bag_locked_vs_shuffled']:.3f}`.
- **Dual-Pathway SDEdit (`t=0.85`) PixCorr64 / SSIM**: PixCorr64 `BAG (vs Shuffled) = {bag['pixcorr_64']['bag_dual_vs_shuffled']:.3f}`, SSIM `BAG = {bag['ssim']['bag_dual_vs_shuffled']:.3f}` (`p_dual_vs_semantic PixCorr64 = {bag['pixcorr_64']['p_dual_vs_semantic']:.2e}`).

## Honest Self-Critique — Uncertainty, SNR & Anti-Memorization
- **SNR & Uncertainty**: `u_flow` vs Split-Half SNR `r={usnr['u_flow_200']['r_vs_snr_splithalf']:.3f}` (`p={usnr['u_flow_200']['p_vs_snr_splithalf']:.4f}`), vs ViT-L/14 Cos `r={usnr['u_flow_200']['r_vs_vitl14_cos']:.3f}` (Bottom-25% failure AUROC `{usnr['u_flow_200']['bottom25_failure_auroc']:.3f}`). 8-seed `u_img_clip` (`N=40`): vs ViT-L/14 Cos `r={usnr['u_img_clip_40']['r_vs_vitl14_cos']:.3f}`, failure AUROC `{usnr['u_img_clip_40']['bottom25_failure_auroc']:.3f}`.
- **Anti-Memorization (`14,540` Training Images)**: Recon vs True Test ViT-L/14 Cos `{mem['mean_cos_recon_vs_true_test']:.4f}` vs Nearest-Train Cos `{mem['mean_cos_recon_vs_nearest_train']:.4f}`; Recon vs True Test PixCorr64 `{mem['mean_pixcorr_recon_vs_true_test']:.4f}` vs Nearest-Train `{mem['mean_pixcorr_recon_vs_nearest_train']:.4f}` (Max NN PixCorr `{mem['max_pixcorr_nearest_train']:.4f}`, Copies `>0.75`: **`{mem['n_copies_pixcorr_gt_075']} / 200`**).
- **Limitations**: Semantic retrieval accuracy still scales strongly with repetition averaging (`k=1` vs `k=80`); low-level spatial fidelity from 63-channel scalp EEG (`PixCorr`, `SSIM`) remains inherently bounded compared to 7T fMRI due to skull volume conduction; diffusion hallucination adds realistic fine texture beyond true visual detail (quantified via 8-seed `u_img`).
"""
    (bundle_dir / "FINAL_TEST_REPORT.md").write_text(md, encoding="utf-8")

    # 9. Self-contained HTML presentation embedding all key figures cleanly
    fig_sections = [
        ("Master 200-Concept Test Reconstruction Grid (8 Hits + 2 Honest Failures)", "phase8_test_hero_grid.png"),
        ("Brain-Attributable Gain (BAG) Across Independent Evaluators", "phase8_test_bag_summary.png"),
        ("Zero-Shot Test Scaling Across k = 1, 4, 16, 80 Repetitions", "phase8_test_rep_sweep.png"),
        ("Test Saliency Scalp Topomap & Posterior-17 Comparison", "phase8_test_scalp_saliency.png"),
        ("8-Seed Generative Ambiguity Heatmaps", "phase8_test_ambiguity_maps.png"),
        ("EEG Split-Half SNR vs. Generative Uncertainty", "phase8_test_uncertainty_snr.png"),
        ("Anti-Memorization Nearest-Training-Neighbor Audit", "phase8_test_memorization_check.png"),
        ("Zero-Shot Generalization by Semantic Distance Quartile", "phase8_test_semantic_distance.png"),
        ("Phase 3 Bio-Audit: Grand-Average Visual ERP & Topomaps", "sub-08_phase3_erp_topomaps.png"),
        ("Phase 5: 9-vs-1 LOSO Learning Curve", "phase5_loso_learning_curve.png"),
        ("Phase 7 (Val Sweep): Dual-Pathway SDEdit t_init Sweep", "phase7_sdedit_tinit_sweep.png"),
        ("Phase 7 (Val Sweep): SD 1.5 CFG Guidance Scale Sweep", "phase7_cfg_sweep.png"),
    ]
    fig_html = ""
    for title_f, fname_f in fig_sections:
        b64 = _b64_png(figs_dir / fname_f)
        if b64:
            fig_html += f'  <h2>{title_f}</h2>\n  <img src="{b64}" alt="{title_f}"/>\n'

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>NeuroAlign-LDM — Final Locked Phase 8 Test Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px auto; max-width: 1200px; background: #0d1117; color: #e6edf3; line-height: 1.55; padding: 0 18px; }}
  h1, h2 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 6px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 6px; background: #238636; color: #fff; font-size: 12px; font-weight: 600; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 20px 0; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .metric {{ font-size: 22px; font-weight: 700; color: #3fb950; margin-top: 4px; }}
  img {{ max-width: 100%; border-radius: 8px; border: 1px solid #30363d; margin: 10px 0 22px 0; }}
  code {{ background: #161b22; padding: 2px 5px; border-radius: 4px; }}
</style></head><body>
  <span class="badge">PHASE 8 FINAL &middot; LOCKED 200-CONCEPT TEST &middot; NON-CIRCULAR AUDIT</span>
  <h1>NeuroAlign-LDM &mdash; Final Locked Test Results &amp; Scientific Portfolio</h1>
  <p><b>SHA-256 Lock (<code>sub-08/test_eeg.npy</code>):</b> <code>{sub08_sha}</code> | <b>Peak RTX 4050 VRAM:</b> <code>{ladder['peak_vram_gb']:.2f} GB</code> | <b>Frozen Phase 7 Params:</b> <code>w_prior={ladder['locked_params']['w_prior']}, k={ladder['locked_params']['prior_n_samples']}, norm={ladder['locked_params']['norm_mode']}, w_sd={ladder['locked_params']['guidance_scale']}, t_init=1.00 / 0.85</code></p>
  <div class="cards">
    <div class="card"><div>200-Way Test Top-1 (sub-08 k=80)</div><div class="metric">{s08['k80']['sub08_finetuned']['200way_top1']['mean']:.2f}% (Ens {s08['k80']['ensemble_5seed']['200way_top1']['mean']:.2f}%)</div></div>
    <div class="card"><div>OpenAI ViT-L/14 2-Way (Semantic)</div><div class="metric">{rungs['neuroalign_locked_semantic']['clip_vitl14_2way']['mean']:.2f}% (BAG {bag['clip_vitl14_2way']['bag_locked_vs_shuffled']:.3f})</div></div>
    <div class="card"><div>Inception-v3 2-Way (Semantic)</div><div class="metric">{rungs['neuroalign_locked_semantic']['inception_2way']['mean']:.2f}% (BAG {bag['inception_2way']['bag_locked_vs_shuffled']:.3f})</div></div>
    <div class="card"><div>Post-17 / Frontal-6 Saliency</div><div class="metric">{bio['posterior_to_frontal_ratio']:.2f}x</div></div>
    <div class="card"><div>Anti-Memorization Copies (&gt;0.75)</div><div class="metric">{mem['n_copies_pixcorr_gt_075']} / 200</div></div>
  </div>
{fig_html}
</body></html>"""
    (bundle_dir / "present_final.html").write_text(html, encoding="utf-8")

    bundle_mb = round(sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file()) / (1024**2), 3)
    print(f"[Phase 8 Bundle Export] Saved Master Zero-GPU Bundle at {bundle_dir} ({bundle_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
