"""Phase 5 Comprehensive Val-Only Audit & Zero-GPU Portable Presentation Bundle.

CRITICAL GUARDRAIL: Never evaluates any Phase 5 model on `test_eeg.npy` of any subject.
All retrieval, RSA, uncertainty, layout, and LOSO checks run strictly on `val_eeg.npy`.
`sub-08/test_eeg.npy` is checked exclusively by header + SHA-256 lock verification.
"""

import argparse
import base64
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.data.dataloader import (
    resolve_channel_indices,
    standardize_per_trial_per_channel,
)
from src.eval.pilot_full_audit import (
    _build_val_concept_groups,
    _l2_normalize,
    _nway_retrieval,
    _sha256_file,
)
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.layout_vae import EarlyLayoutMLP
from src.utils.config import load_config
from src.utils.paths import PATHS
from src.utils.seed import set_seed

LOCKED_SUB08_TEST_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


@torch.inference_mode()
def _extract_val_predictions(
    subjects: List[str],
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]]:
    """Compute unified + 5-member ensemble val predictions strictly on `val_eeg.npy`."""
    unified_ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    bb_uni = BrainCLIP(**unified_ckpt["model_kwargs"]).to(device).eval()
    bb_uni.load_state_dict(unified_ckpt["backbone_state_dict"])
    ads_uni = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
    ads_uni.load_state_dict(unified_ckpt["adapters_state_dict"])

    ens_paths = [PATHS.checkpoints / "brain_clip_ensemble" / f"member_{i}.pt" for i in range(5)]
    ens_models: List[Tuple[BrainCLIP, nn.ModuleList]] = []
    for p in ens_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        bb = BrainCLIP(**ck["model_kwargs"]).to(device).eval()
        bb.load_state_dict(ck["backbone_state_dict"])
        ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in subjects]).to(device).eval()
        ads.load_state_dict(ck["adapters_state_dict"])
        ens_models.append((bb, ads))

    uni_preds: Dict[str, Dict[str, np.ndarray]] = {}
    ens_preds: Dict[str, Dict[str, np.ndarray]] = {}

    for s_idx, sub in enumerate(subjects):
        ch_idx = resolve_channel_indices(sub, "all63")
        vm = np.load(PATHS.processed / sub / "val_eeg.npy", mmap_mode="r")
        k4 = standardize_per_trial_per_channel(
            np.mean(vm[:, :4][:, :, ch_idx, 40:160], axis=1, dtype=np.float32)
        )
        k1 = standardize_per_trial_per_channel(
            np.asarray(vm[:, 0, ch_idx, 40:160], dtype=np.float32)
        )

        uni_preds[sub] = {}
        ens_preds[sub] = {}
        for k_name, arr in (("k4", k4), ("k1", k1)):
            # Unified predictions
            u_list = []
            for start in range(0, len(arr), 512):
                xb = torch.from_numpy(arr[start : start + 512]).to(device)
                u_list.append(bb_uni(ads_uni[s_idx](xb)).float().cpu().numpy())
            uni_preds[sub][k_name] = _l2_normalize(np.concatenate(u_list, axis=0))

            # Ensemble mean predictions
            m_stack = []
            for bb_m, ads_m in ens_models:
                e_list = []
                for start in range(0, len(arr), 512):
                    xb = torch.from_numpy(arr[start : start + 512]).to(device)
                    e_list.append(bb_m(ads_m[s_idx](xb)).float().cpu().numpy())
                m_stack.append(_l2_normalize(np.concatenate(e_list, axis=0)))
            ens_preds[sub][k_name] = _l2_normalize(np.mean(np.stack(m_stack, axis=0), axis=0))

    del bb_uni, ads_uni, ens_models
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return uni_preds, ens_preds


def _build_portable_cpu_bundle(
    bundle_dir: Path,
    subjects: List[str],
    clip_val: np.ndarray,
    splits: Dict[str, Any],
) -> Dict[str, Any]:
    """Create self-contained CPU-only demo models, 10-trial NPZ pack, and standalone script."""
    portable_dir = bundle_dir / "portable_cpu_models"
    portable_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = bundle_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Unified portable weights
    uni_ckpt = torch.load(
        PATHS.checkpoints / "brain_clip_10sub" / "unified_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    torch.save(
        {
            "model_kwargs": uni_ckpt["model_kwargs"],
            "subjects": uni_ckpt["subjects"],
            "backbone_state_dict": uni_ckpt["backbone_state_dict"],
            "adapters_state_dict": uni_ckpt["adapters_state_dict"],
        },
        portable_dir / "unified_10sub_cpu.pt",
    )

    # 2. Compact 5-member ensemble portable weights (copy/re-save cleanly on CPU)
    ens_states = []
    for i in range(5):
        ck = torch.load(
            PATHS.checkpoints / "brain_clip_ensemble" / f"member_{i}.pt",
            map_location="cpu",
            weights_only=False,
        )
        ens_states.append(
            {
                "member_idx": i,
                "seed": ck["seed"],
                "model_kwargs": ck["model_kwargs"],
                "backbone_state_dict": ck["backbone_state_dict"],
                "adapters_state_dict": ck["adapters_state_dict"],
            }
        )
    torch.save({"subjects": subjects, "members": ens_states}, portable_dir / "ensemble_5_cpu.pt")

    # 3. Copy/save layout regressor
    shutil.copy2(
        PATHS.checkpoints / "layout" / "multisubject_layout_best.pt",
        portable_dir / "multisubject_layout_cpu.pt",
    )
    shutil.copy2(PATHS.targets / "vae_pca256_model.joblib", portable_dir / "vae_pca256_model.joblib")

    # 4. Copy Phase 5 figures into bundle/figures
    for fig_name in (
        "phase5_unified_learning_curves.png",
        "phase5_ensemble_uncertainty_val.png",
        "phase5_loso_calibration_curve.png",
    ):
        src = PATHS.figures / fig_name
        if src.exists():
            shutil.copy2(src, fig_dir / fig_name)

    # 5. Export compact 10-trial unseen validation sample pack (zero test data!)
    rng = np.random.default_rng(42)
    val_groups, _ = _build_val_concept_groups(splits)
    sample_idx = np.array([int(rng.choice(g)) for g in val_groups[:10]], dtype=np.int64)

    sub08_vm = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
    sub10_vm = np.load(PATHS.processed / "sub-10" / "val_eeg.npy", mmap_mode="r")
    ch08_63 = resolve_channel_indices("sub-08", "all63")
    ch10_63 = resolve_channel_indices("sub-10", "all63")

    eeg08_10 = standardize_per_trial_per_channel(
        np.mean(sub08_vm[sample_idx, :4][:, :, ch08_63, 40:160], axis=1, dtype=np.float32)
    )
    eeg10_10 = standardize_per_trial_per_channel(
        np.mean(sub10_vm[sample_idx, :4][:, :, ch10_63, 40:160], axis=1, dtype=np.float32)
    )

    tf = transforms.Compose([
        transforms.Resize(64, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(64),
        transforms.PILToTensor(),
    ])
    gt_imgs = []
    rel_paths = []
    for idx in sample_idx:
        rel = splits["val"]["image_paths"][int(idx)]
        rel_paths.append(rel)
        with Image.open(PATHS.imgs / rel) as im:
            gt_imgs.append(tf(im.convert("RGB")).permute(1, 2, 0).numpy())

    pack_path = bundle_dir / "sample_val_pack_phase5.npz"
    np.savez_compressed(
        pack_path,
        sample_indices=sample_idx,
        image_paths=np.asarray(rel_paths),
        sub08_eeg_k4=eeg08_10,
        sub10_eeg_k4=eeg10_10,
        clip_targets_sample=clip_val[sample_idx].astype(np.float32),
        clip_targets_gallery=clip_val[np.array([int(g[0]) for g in val_groups[:50]])].astype(np.float32),
        gt_imgs_u8=np.stack(gt_imgs, axis=0),
    )

    # 6. Write zero-GPU standalone CPU demo runner
    demo_script = bundle_dir / "run_cpu_demo_phase5.py"
    demo_script.write_text(
        '''"""Standalone Zero-GPU CPU Presentation Demo for Phase 5 Multi-Subject Bundle."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP


def main() -> None:
    bundle = Path(__file__).resolve().parent
    pack = np.load(bundle / "sample_val_pack_phase5.npz", allow_pickle=False)
    x08 = torch.from_numpy(pack["sub08_eeg_k4"]).float()
    clip_gt = pack["clip_targets_sample"]
    gallery = pack["clip_targets_gallery"]

    uni = torch.load(bundle / "portable_cpu_models" / "unified_10sub_cpu.pt", map_location="cpu", weights_only=False)
    bb = BrainCLIP(**uni["model_kwargs"]).eval()
    bb.load_state_dict(uni["backbone_state_dict"])
    ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in uni["subjects"]]).eval()
    ads.load_state_dict(uni["adapters_state_dict"])
    sub08_idx = uni["subjects"].index("sub-08")

    with torch.no_grad():
        z_uni = bb(ads[sub08_idx](x08)).numpy()
    z_uni = z_uni / np.clip(np.linalg.norm(z_uni, axis=-1, keepdims=True), 1e-12, None)
    uni_cos = float(np.mean(np.sum(z_uni * clip_gt, axis=1)))

    ens_bundle = torch.load(bundle / "portable_cpu_models" / "ensemble_5_cpu.pt", map_location="cpu", weights_only=False)
    m_preds = []
    for m in ens_bundle["members"]:
        bb_m = BrainCLIP(**m["model_kwargs"]).eval()
        bb_m.load_state_dict(m["backbone_state_dict"])
        ads_m = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in ens_bundle["subjects"]]).eval()
        ads_m.load_state_dict(m["adapters_state_dict"])
        with torch.no_grad():
            zm = bb_m(ads_m[sub08_idx](x08)).numpy()
        zm = zm / np.clip(np.linalg.norm(zm, axis=-1, keepdims=True), 1e-12, None)
        m_preds.append(zm)
    stack_m = np.stack(m_preds, axis=0)
    z_ens = stack_m.mean(axis=0)
    z_ens = z_ens / np.clip(np.linalg.norm(z_ens, axis=-1, keepdims=True), 1e-12, None)
    ens_cos = float(np.mean(np.sum(z_ens * clip_gt, axis=1)))
    u_pred = float(np.mean(1.0 - np.sum(stack_m * z_ens[None, :, :], axis=-1)))

    # 10-way cosine retrieval accuracy on packed val trials
    gt_norm = clip_gt / np.clip(np.linalg.norm(clip_gt, axis=-1, keepdims=True), 1e-12, None)
    sims = z_ens @ gt_norm.T
    top1_10way = float(np.mean(np.argmax(sims, axis=1) == np.arange(len(x08))) * 100.0)

    summary = {
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "n_val_samples": int(len(x08)),
        "unified_sub08_cosine": round(uni_cos, 4),
        "ensemble_sub08_cosine": round(ens_cos, 4),
        "ensemble_mean_u_pred": round(u_pred, 4),
        "ensemble_10way_top1_pct": round(top1_10way, 2),
        "gallery_size": int(len(gallery)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
''',
        encoding="utf-8",
    )

    return {
        "portable_dir": str(portable_dir.relative_to(PATHS.root)).replace("\\", "/"),
        "sample_pack_mb": round(pack_path.stat().st_size / (1024**2), 3),
        "demo_script": str(demo_script.relative_to(PATHS.root)).replace("\\", "/"),
    }


def _img_to_b64_uri(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 Comprehensive Val-Only Audit & Bundle.")
    args = parser.parse_args()
    _ = args

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config("stage_multisubject.yaml")
    subjects: List[str] = list(cfg["subjects"])

    # Guardrail 1: Verify sub-08 test_eeg.npy SHA-256 unchanged.
    sub08_test_path = PATHS.processed / "sub-08" / "test_eeg.npy"
    sub08_test_sha = _sha256_file(sub08_test_path)
    if sub08_test_sha != LOCKED_SUB08_TEST_SHA256:
        raise RuntimeError(
            f"TEST-SET LOCK VIOLATION: sub-08/test_eeg.npy sha256={sub08_test_sha} "
            f"!= expected {LOCKED_SUB08_TEST_SHA256}"
        )

    # Load logged Phase 5 JSON metrics.
    with (PATHS.metrics / "phase5_hardware_benchmark.json").open("r", encoding="utf-8") as f:
        hw_metrics = json.load(f)
    with (PATHS.metrics / "phase5_subject_qc_table.json").open("r", encoding="utf-8") as f:
        qc_metrics = json.load(f)
    with (PATHS.metrics / "phase5_unified_val.json").open("r", encoding="utf-8") as f:
        uni_metrics = json.load(f)
    with (PATHS.metrics / "phase5_loso_val.json").open("r", encoding="utf-8") as f:
        loso_metrics = json.load(f)
    with (PATHS.metrics / "phase5_ensemble_val.json").open("r", encoding="utf-8") as f:
        ens_metrics = json.load(f)
    with (PATHS.metrics / "phase5_fmri_ablation_val.json").open("r", encoding="utf-8") as f:
        fmri_metrics = json.load(f)
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)

    clip_val = np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32)
    val_groups, _ = _build_val_concept_groups(splits)

    # Check 3: Multi-way retrieval (2-way, 50-way, 200-way) & 10x10 Cross-Subject RSA on VAL ONLY.
    print("[Audit] Computing 2-way/50-way/200-way retrieval & 10x10 cross-subject alignment on VAL...", flush=True)
    uni_preds, ens_preds = _extract_val_predictions(subjects, device)

    multiway_val: Dict[str, Any] = {}
    for s in subjects:
        multiway_val[s] = {
            "unified_k4": {
                "2way": _nway_retrieval(uni_preds[s]["k4"], clip_val, val_groups, 2),
                "50way": _nway_retrieval(uni_preds[s]["k4"], clip_val, val_groups, 50),
                "200way": _nway_retrieval(uni_preds[s]["k4"], clip_val, val_groups, 200),
            },
            "ensemble_k4": {
                "2way": _nway_retrieval(ens_preds[s]["k4"], clip_val, val_groups, 2),
                "50way": _nway_retrieval(ens_preds[s]["k4"], clip_val, val_groups, 50),
                "200way": _nway_retrieval(ens_preds[s]["k4"], clip_val, val_groups, 200),
            },
            "ensemble_k1": {
                "2way": _nway_retrieval(ens_preds[s]["k1"], clip_val, val_groups, 2),
                "50way": _nway_retrieval(ens_preds[s]["k1"], clip_val, val_groups, 50),
                "200way": _nway_retrieval(ens_preds[s]["k1"], clip_val, val_groups, 200),
            },
        }

    # 10x10 cross-subject embedding cosine similarity matrix across 2000 val images.
    rsa_mat = np.zeros((len(subjects), len(subjects)), dtype=np.float32)
    for i, si in enumerate(subjects):
        for j, sj in enumerate(subjects):
            rsa_mat[i, j] = float(np.mean(np.sum(ens_preds[si]["k4"] * ens_preds[sj]["k4"], axis=-1)))
    off_diag_rsa = float(np.mean(rsa_mat[~np.eye(len(subjects), dtype=bool)]))

    # Check 7: Run unit tests via pytest subprocess.
    pytest_exe = PATHS.root / ".venv" / "Scripts" / "pytest.exe"
    test_cmd = [
        str(pytest_exe),
        "tests/test_splits.py",
        "tests/test_preprocessing.py",
        "tests/test_dataloader.py",
        "tests/test_multisubject.py",
        "-q",
    ]
    proc = subprocess.run(test_cmd, cwd=str(PATHS.root), capture_output=True, text=True)

    # Check 8: Reproducibility manifest + portable CPU bundle + HTML presentation.
    bundle_dir = PATHS.outputs / "pilot_bundle_phase5_multisubject"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    bundle_info = _build_portable_cpu_bundle(bundle_dir, subjects, clip_val, splits)

    ckpt_hashes: Dict[str, str] = {}
    for p in sorted((PATHS.checkpoints).rglob("*.pt")):
        rel = str(p.relative_to(PATHS.root)).replace("\\", "/")
        ckpt_hashes[rel] = _sha256_file(p)

    manifest = {
        "phase": "Phase 5: 10-Subject Unified, Ensemble Uncertainty, & LOSO",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sub08_test_eeg_sha256_locked": sub08_test_sha,
        "sub08_test_lock_verified": sub08_test_sha == LOCKED_SUB08_TEST_SHA256,
        "pytest_returncode": proc.returncode,
        "pytest_summary": proc.stdout.strip(),
        "checkpoint_sha256": ckpt_hashes,
        "bundle_info": bundle_info,
    }
    with (bundle_dir / "reproducibility_manifest_phase5.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    mean_ens_2way = float(np.mean([multiway_val[s]["ensemble_k4"]["2way"]["top1"] for s in subjects]))
    mean_ens_50way = float(np.mean([multiway_val[s]["ensemble_k4"]["50way"]["top1"] for s in subjects]))
    mean_ens_200way = float(np.mean([multiway_val[s]["ensemble_k4"]["200way"]["top1"] for s in subjects]))

    audit_full = {
        "guardrail_test_lock_verified": True,
        "sub08_test_eeg_sha256": sub08_test_sha,
        "hardware": hw_metrics,
        "subject_qc": qc_metrics,
        "unified": uni_metrics,
        "loso": loso_metrics,
        "ensemble": ens_metrics,
        "fmri_optional": fmri_metrics,
        "multiway_val": multiway_val,
        "cross_subject_rsa_matrix": rsa_mat.tolist(),
        "cross_subject_mean_offdiag_cosine": off_diag_rsa,
        "mean_ensemble_val_k4_retrieval": {
            "2way_top1": mean_ens_2way,
            "50way_top1": mean_ens_50way,
            "200way_top1": mean_ens_200way,
        },
        "pytest": {"returncode": proc.returncode, "output": proc.stdout.strip()},
    }
    with (bundle_dir / "phase5_audit_full.json").open("w", encoding="utf-8") as f:
        json.dump(audit_full, f, indent=2)

    # Markdown report
    sub08_uni = uni_metrics["sub08_before_finetune"]["k4"]["top1"]
    sub08_ft = uni_metrics["sub08_after_finetune"]["k4"]["top1"]
    sub08_ens = ens_metrics["sub08_ensemble_k4"]["top1"]
    mean_uni = uni_metrics["unified_val"]["mean_k4"]["top1"]
    mean_ens = ens_metrics["ensemble_mean_k4"]["top1"]
    loso_id = loso_metrics["zero_shot"]["identity"]["k4"]["top1"]
    loso_mean = loso_metrics["zero_shot"]["mean_adapter"]["k4"]["top1"]
    loso_lr200 = loso_metrics["calibration"]["lowrank_K200"]["k4_top1_mean"]
    loso_sp200 = loso_metrics["calibration"]["spatiotemporal_K200"]["k4_top1_mean"]
    auroc = ens_metrics["uncertainty_sub08_k4"]["failure_auroc"]
    r_snr = ens_metrics["uncertainty_sub08_k4"]["spearman_u_vs_rep_snr"]

    md_text = f"""# Phase 5 Multi-Subject Audit Report (Val-Only, Zero Test Leakage)

- **Test-Set Lock Verified (`sub-08/test_eeg.npy` SHA-256)**: `{sub08_test_sha}`
- **Hardware Profile**: `{hw_metrics['gpu_name']}`, `bs={hw_metrics['optimal_batch_size']}`, `samples/s={hw_metrics['samples_per_sec']}`, `preproc_workers={hw_metrics['preproc_workers']}`
- **Pytest Suite**: Exit code `{proc.returncode}` (`{proc.stdout.strip()}`)

## Headline Validation Metrics (Unseen 200 Concepts / 2,000 Images)
| Metric | Result |
|---|---|
| 10-Subject Unified `val k=4` Mean 200-Way Top-1 | **{mean_uni:.2f}%** |
| 5-Member Ensemble `val k=4` Mean 200-Way Top-1 | **{mean_ens:.2f}%** |
| Ensemble `val k=4` Mean 2-Way / 50-Way / 200-Way Top-1 | **{mean_ens_2way:.2f}% / {mean_ens_50way:.2f}% / {mean_ens_200way:.2f}%** |
| `sub-08` Phase 4 Pilot Baseline -> Unified -> Fine-Tune -> Ensemble | **21.73% -> {sub08_uni:.2f}% -> {sub08_ft:.2f}% -> {sub08_ens:.2f}%** |
| Ensemble `u_pred` Failure AUROC / Spearman vs EEG SNR | **{auroc:.3f} / {r_snr:.3f}** |
| LOSO Held-Out `sub-10` Zero-Shot (Identity / MeanAdapter) | **{loso_id:.2f}% / {loso_mean:.2f}%** |
| LOSO Held-Out `sub-10` K=200 Calibration (LowRank / Spatiotemporal) | **{loso_lr200:.2f}% / {loso_sp200:.2f}%** |
| Cross-Subject Inter-Subject CLIP Cosine Consistency (Off-Diag Mean) | **{off_diag_rsa:.4f}** |
| Optional THINGS-fMRI Status | `{fmri_metrics['status']}` |
"""
    (bundle_dir / "PHASE5_AUDIT_REPORT.md").write_text(md_text, encoding="utf-8")

    # Self-contained HTML presentation
    fig1_b64 = _img_to_b64_uri(bundle_dir / "figures" / "phase5_unified_learning_curves.png")
    fig2_b64 = _img_to_b64_uri(bundle_dir / "figures" / "phase5_ensemble_uncertainty_val.png")
    fig3_b64 = _img_to_b64_uri(bundle_dir / "figures" / "phase5_loso_calibration_curve.png")

    qc_by_sub = {r["subject"]: r for r in qc_metrics["subjects_ranked"]}
    qc_rows = ""
    for sub in subjects:
        q = qc_by_sub[sub]
        ens_200 = multiway_val[sub]["ensemble_k4"]["200way"]["top1"]
        uni_200 = multiway_val[sub]["unified_k4"]["200way"]["top1"]
        qc_rows += (
            f"<tr><td>{sub}</td><td>{q['val_noise_ceiling_peak_r_sb']:.3f}</td>"
            f"<td>{q['ridge_val_floor']['all63_40way_top1']:.1f}%</td><td>{uni_200:.2f}%</td><td><b>{ens_200:.2f}%</b></td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NeuroAlign-LDM Phase 5 Val Audit Presentation</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1120px; background: #0d1117; color: #e6edf3; line-height: 1.5; }}
  h1, h2 {{ color: #58a6ff; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 18px 0; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }}
  .metric {{ font-size: 24px; font-weight: 700; color: #3fb950; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; background: #161b22; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 10px; text-align: left; }}
  th {{ background: #21262d; color: #79c0ff; }}
  img {{ max-width: 100%; border-radius: 8px; border: 1px solid #30363d; margin: 12px 0; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; background: #1f6feb; color: #fff; font-size: 12px; }}
</style>
</head>
<body>
  <span class="badge">VAL-ONLY AUDIT &middot; TEST-SET LOCKED</span>
  <h1>NeuroAlign-LDM &mdash; Phase 5 Multi-Subject, Ensemble &amp; LOSO Audit</h1>
  <p><b>Test-Set Lock SHA-256 (<code>sub-08/test_eeg.npy</code>):</b> <code>{sub08_test_sha}</code> &nbsp;|&nbsp; <b>Pytest:</b> exit <code>{proc.returncode}</code></p>

  <div class="cards">
    <div class="card"><div>10-Sub Ensemble Mean (200-way k=4)</div><div class="metric">{mean_ens:.2f}%</div></div>
    <div class="card"><div>sub-08 Pilot &rarr; Ensemble</div><div class="metric">21.73% &rarr; {sub08_ens:.2f}%</div></div>
    <div class="card"><div>Uncertainty Failure AUROC</div><div class="metric">{auroc:.3f}</div></div>
    <div class="card"><div>LOSO sub-10 (0 &rarr; K=200)</div><div class="metric">{loso_mean:.2f}% &rarr; {loso_sp200:.2f}%</div></div>
  </div>

  <h2>Per-Subject Preprocessing QC &amp; 200-Way Val Retrieval (k=4)</h2>
  <table>
    <tr><th>Subject</th><th>Val Split-Half r</th><th>Ridge40 Top-1 (all63)</th><th>Unified Top-1</th><th>Ensemble Top-1</th></tr>
    {qc_rows}
  </table>

  <h2>Unified 10-Subject Learning Curves</h2>
  <img src="{fig1_b64}" alt="Unified learning curves"/>

  <h2>5-Seed Concept-Bootstrapped Ensemble Uncertainty</h2>
  <img src="{fig2_b64}" alt="Ensemble uncertainty"/>

  <h2>LOSO 9-vs-1 Transfer &amp; K-Shot Calibration Curve (Held-Out sub-10)</h2>
  <img src="{fig3_b64}" alt="LOSO curve"/>
</body>
</html>
"""
    (bundle_dir / "present_phase5.html").write_text(html, encoding="utf-8")
    print(f"[Audit] Phase 5 audit + portable bundle written to {bundle_dir}", flush=True)


if __name__ == "__main__":
    main()
