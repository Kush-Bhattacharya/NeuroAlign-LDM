"""Standalone Zero-GPU CPU Presentation Demo for Phase 7 Dual-Pathway NeuroAlign-LDM."""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_bag, compute_pixcorr, compute_ssim
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.models.layout_vae import EarlyLayoutMLP


def main() -> None:
    t0 = time.perf_counter()
    bundle = Path(__file__).resolve().parent
    models = bundle / "portable_cpu_models"
    gallery = bundle / "portable_val_gallery"
    pack = np.load(bundle / "sample_val_pack_phase7.npz", allow_pickle=False)

    with (bundle / "reproducibility_manifest_phase7.json").open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    locked = manifest["locked_phase7"]

    # 1. Live CPU Brain-CLIP + Flow Prior + Early Layout forward on 12 unseen val trials
    ft = torch.load(models / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb = BrainCLIP(**ft["model_kwargs"]).eval()
    bb.load_state_dict(ft["backbone_state_dict"])
    ad = SpatiotemporalSubjectAdapter(63, 5).eval()
    ad.load_state_dict(ft["adapter_state_dict"])

    fp = torch.load(models / "flow_prior_best.pt", map_location="cpu", weights_only=False)
    prior = RectifiedFlowPrior(**fp["model_config"]).eval()
    prior.load_state_dict(fp["state_dict"])

    lay_ck = torch.load(models / "sub-08_best_layout.pt", map_location="cpu", weights_only=False)
    pca = joblib.load(models / "vae_pca256_model.joblib")

    x_post = torch.from_numpy(pack["eeg_post_k4_12"].astype(np.float32))
    x_early = pack["eeg_early_k4_12"].astype(np.float32).reshape(len(x_post), -1)

    with torch.no_grad():
        c_raw = F.normalize(bb(ad(x_post)).float(), dim=-1)
        z_prior, _, u_flow = prior.sample_trajectories(
            c_raw,
            steps=int(fp["locked_inference"]["ode_steps"]),
            solver=str(fp["locked_inference"]["solver"]),
            guidance_scale=float(locked["w_prior"]),
            n_samples=int(locked["prior_n_samples"]),
            seed=42,
            cfg_rescale=float(fp["locked_inference"].get("cfg_rescale", 0.85)),
        )
        if lay_ck["payload"]["type"] == "mlp":
            mlp = EarlyLayoutMLP(in_dim=x_early.shape[1], out_dim=256, hidden_dim=512, dropout=0.3).eval()
            mlp.load_state_dict(lay_ck["payload"]["state_dict"])
            p_lat = pca.inverse_transform(mlp(torch.from_numpy(x_early)).numpy()).reshape(-1, 4, 16, 16)
        else:
            p_lat = pca.inverse_transform(x_early @ lay_ck["payload"]["coef"].T + lay_ck["payload"]["intercept"]).reshape(-1, 4, 16, 16)

    # 2. Recompute PixCorr/SSIM & BAG strictly from pre-rendered WebP gallery on CPU
    with (gallery / "val_metrics_table.json").open("r", encoding="utf-8") as f:
        rows = json.load(f)

    def _load01(p: Path) -> np.ndarray:
        return np.asarray(Image.open(p).convert("RGB").resize((64, 64), Image.BICUBIC), dtype=np.float32) / 255.0

    pc_lock, pc_shuf, pc_ora, ss_lock, ss_shuf, ss_ora = [], [], [], [], [], []
    for r in rows:
        d = gallery / r["folder"]
        gt = _load01(d / "gt.webp")
        lk = _load01(d / "locked.webp")
        sh = _load01(d / "shuffled.webp")
        ora = _load01(d / "oracle.webp")
        pc_lock.append(compute_pixcorr(lk, gt))
        pc_shuf.append(compute_pixcorr(sh, gt))
        pc_ora.append(compute_pixcorr(ora, gt))
        ss_lock.append(compute_ssim(lk, gt))
        ss_shuf.append(compute_ssim(sh, gt))
        ss_ora.append(compute_ssim(ora, gt))

    out = {
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_runtime_sec": round(time.perf_counter() - t0, 3),
        "n_live_trials": int(len(x_post)),
        "locked_phase7": locked,
        "live_prior_norm_mean": round(float(z_prior.norm(dim=-1).mean().item()), 3),
        "live_layout_shape": list(p_lat.shape),
        "live_mean_u_flow": round(float(u_flow.mean().item()), 4),
        "gallery_12_recomputed": {
            "pixcorr64_locked": round(float(np.mean(pc_lock)), 4),
            "pixcorr64_shuffled": round(float(np.mean(pc_shuf)), 4),
            "pixcorr64_bag": round(compute_bag(np.mean(pc_lock), np.mean(pc_shuf), np.mean(pc_ora)), 4),
            "ssim64_locked": round(float(np.mean(ss_lock)), 4),
            "ssim64_bag": round(compute_bag(np.mean(ss_lock), np.mean(ss_shuf), np.mean(ss_ora)), 4),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
