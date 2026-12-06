"""Standalone Zero-GPU CPU Presentation Demo for Phase 5 Multi-Subject Bundle."""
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
