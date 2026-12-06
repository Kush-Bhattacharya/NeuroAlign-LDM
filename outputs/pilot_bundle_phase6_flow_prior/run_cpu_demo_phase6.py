"""Standalone Zero-GPU CPU Presentation Demo for Phase 6 Rectified Flow Prior."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior


def main() -> None:
    t0 = time.perf_counter()
    bundle = Path(__file__).resolve().parent
    models_dir = bundle / "portable_cpu_models"
    pack = np.load(bundle / "sample_val_pack_phase6.npz", allow_pickle=False)

    uni_ckpt = torch.load(models_dir / "unified_best.pt", map_location="cpu", weights_only=False)
    prior_ckpt = torch.load(models_dir / "flow_prior_best.pt", map_location="cpu", weights_only=False)

    bb = BrainCLIP(**uni_ckpt["model_kwargs"]).eval()
    bb.load_state_dict(uni_ckpt["backbone_state_dict"])
    ads = nn.ModuleList([SpatiotemporalSubjectAdapter(63, 5) for _ in uni_ckpt["subjects"]]).eval()
    ads.load_state_dict(uni_ckpt["adapters_state_dict"])
    sub08_idx = uni_ckpt["subjects"].index("sub-08")

    prior = RectifiedFlowPrior(**prior_ckpt["model_config"]).eval()
    prior.load_state_dict(prior_ckpt["state_dict"])
    inf_cfg = prior_ckpt["locked_inference"]

    x20 = torch.from_numpy(pack["sub08_eeg_k4_20"].astype(np.float32))
    gallery_norm = pack["gallery_200_clip_norm"].astype(np.float32)
    sample_positions = pack["sample_indices"]
    gallery_indices = pack["gallery_200_idx"]
    # Map each of the 20 samples into its exact concept row inside gallery_200
    pos_map = {int(g): i for i, g in enumerate(gallery_indices)}
    gt_rows = np.array([pos_map[int(s)] for s in sample_positions], dtype=np.int64)

    with torch.no_grad():
        c_eeg = F.normalize(bb(ads[sub08_idx](x20)).float(), dim=-1)
        z_1s, _, _ = prior.sample_trajectories(
            c_eeg,
            steps=int(inf_cfg["ode_steps"]),
            solver=str(inf_cfg["solver"]),
            guidance_scale=float(inf_cfg["w_prior"]),
            n_samples=1,
            seed=42,
        )
        z_8s, _, u_flow = prior.sample_trajectories(
            c_eeg,
            steps=int(inf_cfg["ode_steps"]),
            solver=str(inf_cfg["solver"]),
            guidance_scale=float(inf_cfg["w_prior"]),
            n_samples=8,
            seed=42,
        )

    def _top1_top5(z_arr: np.ndarray) -> tuple[float, float]:
        z_u = z_arr / np.clip(np.linalg.norm(z_arr, axis=-1, keepdims=True), 1e-12, None)
        sims = z_u @ gallery_norm.T
        ranks = np.argsort(-sims, axis=1)
        t1 = float(np.mean(ranks[:, 0] == gt_rows) * 100.0)
        t5 = float(np.mean([gt_rows[i] in ranks[i, :5] for i in range(len(gt_rows))]) * 100.0)
        return t1, t5

    raw_t1, raw_t5 = _top1_top5(c_eeg.numpy())
    p1_t1, p1_t5 = _top1_top5(z_1s.numpy())
    p8_t1, p8_t5 = _top1_top5(z_8s.numpy())

    # Full 200-way retrieval from precomputed 200-concept val gallery inside the NPZ pack
    g_raw = pack["precomp_raw_200"].astype(np.float32)
    g_p1 = pack["precomp_prior_1s_200"].astype(np.float32)
    g_p8 = pack["precomp_prior_8s_200"].astype(np.float32)

    def _full200(z_arr: np.ndarray) -> float:
        z_u = z_arr / np.clip(np.linalg.norm(z_arr, axis=-1, keepdims=True), 1e-12, None)
        sims = z_u @ gallery_norm.T
        return float(np.mean(np.argmax(sims, axis=1) == np.arange(len(gallery_norm))) * 100.0)

    elapsed = time.perf_counter() - t0
    out = {
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_latency_sec": round(elapsed, 3),
        "n_live_eeg_samples": int(len(x20)),
        "ode_settings": inf_cfg,
        "live_20_in_200_gallery": {
            "raw_top1_pct": round(raw_t1, 2),
            "prior_1s_top1_pct": round(p1_t1, 2),
            "prior_8s_top1_pct": round(p8_t1, 2),
            "prior_8s_top5_pct": round(p8_t5, 2),
        },
        "precomp_200way_val": {
            "raw_top1_pct": round(_full200(g_raw), 2),
            "prior_1s_top1_pct": round(_full200(g_p1), 2),
            "prior_8s_top1_pct": round(_full200(g_p8), 2),
        },
        "output_l2_norm": {
            "prior_1s_mean": round(float(z_1s.norm(dim=-1).mean().item()), 3),
            "prior_8s_mean": round(float(z_8s.norm(dim=-1).mean().item()), 3),
            "target_mean_norm": round(float(prior_ckpt["target_norm_stats"]["mean"]), 3),
        },
        "mean_u_flow": round(float(u_flow.mean().item()), 4),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
