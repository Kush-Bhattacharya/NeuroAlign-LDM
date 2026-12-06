"""Standalone Zero-GPU CPU Live Replay & Test Verification for NeuroAlign-LDM Phase 8."""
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
