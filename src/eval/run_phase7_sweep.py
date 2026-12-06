"""Step 3: Staged Non-Circular Validation Hyperparameter Sweep (50 Stratified Val Concepts)."""

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from src.data.dataloader import resolve_channel_indices, standardize_per_trial_per_channel
from src.eval.generate_ldm import DualPathwayLDMGenerator
from src.eval.metrics import IndependentImageEvaluator
from src.eval.pilot_full_audit import _build_val_concept_groups, _l2_normalize
from src.models.adapters import SpatiotemporalSubjectAdapter
from src.models.brain_clip import BrainCLIP
from src.models.flow_prior import RectifiedFlowPrior
from src.models.layout_vae import EarlyLayoutMLP
from src.utils.paths import PATHS
from src.utils.seed import set_seed


def select_stratified_val_50(seed: int = 42) -> Dict[str, Any]:
    """Select 50 deterministic val concepts (1 k=4 image each) stratified across semantic quartiles Q1-Q4."""
    with PATHS.splits.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    clip_tr = _l2_normalize(np.load(PATHS.targets / "clip_vith14_train_norm.npy").astype(np.float32))
    clip_va = _l2_normalize(np.load(PATHS.targets / "clip_vith14_val_norm.npy").astype(np.float32))
    val_groups, val_concepts = _build_val_concept_groups(splits)

    min_dists = np.zeros(len(val_groups), dtype=np.float64)
    for c_i, grp in enumerate(val_groups):
        c_proto = _l2_normalize(np.mean(clip_va[grp], axis=0, keepdims=True))
        min_dists[c_i] = 1.0 - float(np.max(c_proto @ clip_tr.T))

    order = np.argsort(min_dists)
    rng = np.random.default_rng(seed)
    counts_per_q = [13, 13, 12, 12]
    chosen_indices: List[int] = []
    chosen_concepts: List[str] = []
    chosen_quartiles: List[str] = []

    n_c = len(val_groups)
    for q_i, n_pick in enumerate(counts_per_q):
        s_i = q_i * (n_c // 4)
        e_i = (q_i + 1) * (n_c // 4) if q_i < 3 else n_c
        q_pool = order[s_i:e_i]
        picked_c = np.sort(rng.choice(q_pool, size=n_pick, replace=False))
        for c_id in picked_c:
            img_idx = int(val_groups[int(c_id)][0])
            chosen_indices.append(img_idx)
            chosen_concepts.append(val_concepts[int(c_id)])
            chosen_quartiles.append(f"Q{q_i + 1}")

    return {
        "indices": chosen_indices,
        "concepts": chosen_concepts,
        "quartiles": chosen_quartiles,
        "image_paths": [splits["val"]["image_paths"][i] for i in chosen_indices],
    }


@torch.inference_mode()
def predict_sub08_layout_for_indices(indices: Sequence[int]) -> np.ndarray:
    """Predict `(N, 4, 16, 16)` early `[50, 90]` visual17 layout for `sub-08` `val_eeg`."""
    ckpt = torch.load(PATHS.checkpoints / "layout" / "sub-08_best_layout.pt", map_location="cpu", weights_only=False)
    t0, t1 = [int(v) for v in ckpt["early_sample_slice"]]
    ch_idx = resolve_channel_indices("sub-08", ckpt["channel_mode"])
    vm = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
    x_raw = np.mean(vm[np.asarray(indices, dtype=np.int64), :4][:, :, ch_idx, t0:t1], axis=1, dtype=np.float32)
    x_std = standardize_per_trial_per_channel(x_raw).reshape(len(indices), -1)

    payload = ckpt["payload"]
    if payload["type"] == "mlp":
        out_dim = 256 if payload["target"] == "pca256" else 1024
        mlp = EarlyLayoutMLP(in_dim=x_std.shape[1], out_dim=out_dim, hidden_dim=512, dropout=0.3).eval()
        mlp.load_state_dict(payload["state_dict"])
        pred = mlp(torch.from_numpy(x_std)).numpy()
    else:
        pred = x_std @ payload["coef"].T + payload["intercept"]

    if payload["target"] == "pca256":
        pca = joblib.load(PATHS.targets / "vae_pca256_model.joblib")
        pred = pca.inverse_transform(pred)
    return pred.reshape(-1, 4, 16, 16).astype(np.float32)


@torch.inference_mode()
def precompute_val50_conditioning(
    indices: Sequence[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Precompute layout, raw Brain-CLIP, Flow Prior variants, & Phase 5/6 uncertainties for val_sweep_50."""
    idx_arr = np.asarray(indices, dtype=np.int64)
    layout_50 = predict_sub08_layout_for_indices(indices)

    ch_63 = resolve_channel_indices("sub-08", "all63")
    vm = np.load(PATHS.processed / "sub-08" / "val_eeg.npy", mmap_mode="r")
    eeg_k4 = standardize_per_trial_per_channel(
        np.mean(vm[idx_arr, :4][:, :, ch_63, 40:160], axis=1, dtype=np.float32)
    )

    # sub-08_finetuned.pt encoding (20.25% 200-way post-prior retrieval, aligned seamlessly with flow_prior_best.pt)
    ft_ckpt = torch.load(PATHS.checkpoints / "brain_clip_10sub" / "sub-08_finetuned.pt", map_location="cpu", weights_only=False)
    bb_ft = BrainCLIP(**ft_ckpt["model_kwargs"]).to(device).eval()
    bb_ft.load_state_dict(ft_ckpt["backbone_state_dict"])
    ad_ft = SpatiotemporalSubjectAdapter(63, 5).to(device).eval()
    ad_ft.load_state_dict(ft_ckpt["adapter_state_dict"])

    xb = torch.from_numpy(eeg_k4).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        c_ft = F.normalize(bb_ft(ad_ft(xb)).float(), dim=-1)
    raw_clip_50 = c_ft.cpu().numpy()

    # Phase 6 Flow Prior embeddings across sweep settings
    p_ckpt = torch.load(PATHS.checkpoints / "flow_prior" / "flow_prior_best.pt", map_location="cpu", weights_only=False)
    prior = RectifiedFlowPrior(**p_ckpt["model_config"]).to(device).eval()
    prior.load_state_dict(p_ckpt["state_dict"])
    cfg_rescale = float(p_ckpt["locked_inference"].get("cfg_rescale", 0.85))
    solver = str(p_ckpt["locked_inference"].get("solver", "euler"))
    steps = int(p_ckpt["locked_inference"].get("ode_steps", 15))

    prior_embeds: Dict[str, np.ndarray] = {}
    u_flows: Dict[str, np.ndarray] = {}
    for tag, w_p, n_s in (
        ("w1.5_k8", 1.5, 8),
        ("w2.0_k8", 2.0, 8),
        ("w3.0_k8", 3.0, 8),
        ("w2.0_k1", 2.0, 1),
    ):
        zm, _, uf = prior.sample_trajectories(
            c_eeg=c_ft,
            steps=steps,
            solver=solver,
            guidance_scale=w_p,
            n_samples=n_s,
            seed=42,
            cfg_rescale=cfg_rescale,
        )
        prior_embeds[tag] = zm.cpu().numpy()
        u_flows[tag] = uf.cpu().numpy()

    del bb_ft, ad_ft, prior, xb, c_ft
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "eeg_k4": eeg_k4,
        "layout_4x16": layout_50,
        "raw_clip": raw_clip_50,
        "prior_embeds": prior_embeds,
        "u_flows": u_flows,
        "target_mean_norm": float(p_ckpt["target_norm_stats"]["mean"]),
    }


def _compact_row(summary: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(meta)
    for k in (
        "pixcorr_64",
        "pixcorr_425",
        "ssim",
        "clip_vitl14_cos",
        "clip_vitl14_2way",
        "inception_cos",
        "inception_2way",
        "alexnet2_2way",
        "alexnet5_2way",
        "effnet_b1_dist",
        "effnet_b1_corr",
        "swav_dist",
        "swav_corr",
    ):
        out[k] = summary[k]["mean"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7: Staged Non-Circular Val Sweep (val_sweep_50).")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Phase 7 generation sweep.")

    val50 = select_stratified_val_50(seed=42)
    gt_imgs = [Image.open(PATHS.imgs / rel).convert("RGB") for rel in val50["image_paths"]]

    cfg_path = PATHS.configs / "stage_generation_eval.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg["val_sweep_50"] = {
        "n_concepts": len(val50["indices"]),
        "indices": val50["indices"],
        "concepts": val50["concepts"],
        "quartiles": val50["quartiles"],
    }
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print("[Phase 7 Sweep] Precomputing 50 val conditioning vectors & layouts...", flush=True)
    cond = precompute_val50_conditioning(val50["indices"], device)

    evaluator = IndependentImageEvaluator(device=device, batch_size=25)
    evaluator.cache_ground_truth("val50", gt_imgs)

    gen = DualPathwayLDMGenerator(device=device, target_mean_norm=cond["target_mean_norm"])
    bs = int(args.batch_size)

    # ------------------------------------------------------------------
    # Stage 7.1: Flow Prior Operating Point & Norm Mode (t_init=1.0, w_sd=5.0, ip=1.0)
    # ------------------------------------------------------------------
    print("\n=== Stage 7.1: Flow Prior Operating Point & Norm Fix ===", flush=True)
    s71_configs = [
        ("prior_w1.5_k8_raw", "w1.5_k8", 1.5, 8, "raw"),
        ("prior_w2.0_k8_raw", "w2.0_k8", 2.0, 8, "raw"),
        ("prior_w3.0_k8_raw", "w3.0_k8", 3.0, 8, "raw"),
        ("prior_w3.0_k8_norm22.2", "w3.0_k8", 3.0, 8, "match_target"),
        ("prior_w2.0_k8_norm22.2", "w2.0_k8", 2.0, 8, "match_target"),
        ("prior_w2.0_k1_raw", "w2.0_k1", 2.0, 1, "raw"),
    ]
    stage71_rows: List[Dict[str, Any]] = []
    stage71_imgs: Dict[str, List[Image.Image]] = {}
    peak_vram_all = 0.0

    for name, emb_key, wp, ns, nmode in s71_configs:
        imgs, spimg, pv = gen.generate(
            embeds=cond["prior_embeds"][emb_key],
            layout_4x16=None,
            t_init=1.0,
            guidance_scale=5.0,
            ip_adapter_scale=1.0,
            norm_mode=nmode,
            num_inference_steps=25,
            batch_size=bs,
        )
        peak_vram_all = max(peak_vram_all, pv)
        ev = evaluator.evaluate(imgs, gt_cache_key="val50", n_boot=250)
        row = _compact_row(
            ev,
            {
                "name": name,
                "emb_key": emb_key,
                "w_prior": wp,
                "n_samples": ns,
                "norm_mode": nmode,
                "s_per_img": round(spimg, 3),
                "peak_vram_gb": round(pv, 3),
            },
        )
        row["sem_score"] = round(row["clip_vitl14_2way"] + 0.5 * row["inception_2way"] + 20.0 * row["clip_vitl14_cos"], 3)
        stage71_rows.append(row)
        stage71_imgs[name] = imgs
        print(
            f"  {name:24s} | CLIP-L={row['clip_vitl14_2way']:5.1f}% (cos={row['clip_vitl14_cos']:.3f}) | "
            f"IncV3={row['inception_2way']:5.1f}% | Pix64={row['pixcorr_64']:.3f} | SSIM={row['ssim']:.3f} | {spimg:.2f}s/img",
            flush=True,
        )

    win71 = max(stage71_rows, key=lambda r: r["sem_score"])
    win_emb = cond["prior_embeds"][win71["emb_key"]]
    win_norm = str(win71["norm_mode"])
    print(f"-> Stage 7.1 Winner: {win71['name']} (sem_score={win71['sem_score']})", flush=True)

    # ------------------------------------------------------------------
    # Stage 7.2: Dual-Pathway SDEdit t_init Sweep [0.55, 0.70, 0.85, 0.92, 1.00]
    # ------------------------------------------------------------------
    print("\n=== Stage 7.2: Dual-Pathway SDEdit t_init Sweep ===", flush=True)
    stage72_rows: List[Dict[str, Any]] = []
    stage72_imgs: Dict[float, List[Image.Image]] = {}

    for t_init in (0.55, 0.70, 0.85, 0.92, 1.00):
        if abs(t_init - 1.0) < 1e-6:
            imgs = stage71_imgs[win71["name"]]
            spimg, pv = win71["s_per_img"], win71["peak_vram_gb"]
        else:
            imgs, spimg, pv = gen.generate(
                embeds=win_emb,
                layout_4x16=cond["layout_4x16"],
                t_init=t_init,
                guidance_scale=5.0,
                ip_adapter_scale=1.0,
                norm_mode=win_norm,
                num_inference_steps=25,
                batch_size=bs,
            )
        peak_vram_all = max(peak_vram_all, pv)
        ev = evaluator.evaluate(imgs, gt_cache_key="val50", n_boot=250)
        row = _compact_row(
            ev,
            {
                "t_init": float(t_init),
                "s_per_img": round(spimg, 3),
                "peak_vram_gb": round(pv, 3),
            },
        )
        stage72_rows.append(row)
        stage72_imgs[float(t_init)] = imgs
        print(
            f"  t_init={t_init:4.2f} | CLIP-L={row['clip_vitl14_2way']:5.1f}% (cos={row['clip_vitl14_cos']:.3f}) | "
            f"IncV3={row['inception_2way']:5.1f}% | Alex2={row['alexnet2_2way']:5.1f}% | "
            f"Pix64={row['pixcorr_64']:.3f} | SSIM={row['ssim']:.3f}",
            flush=True,
        )

    # Balanced selection across normalized high-level semantic + low-level structural scores
    def _minmax(vals: List[float]) -> np.ndarray:
        a = np.asarray(vals, dtype=np.float64)
        span = a.max() - a.min()
        return (a - a.min()) / span if span > 1e-9 else np.ones_like(a)

    hi_n = 0.65 * _minmax([r["clip_vitl14_2way"] for r in stage72_rows]) + 0.35 * _minmax([r["inception_2way"] for r in stage72_rows])
    lo_n = (
        0.45 * _minmax([r["pixcorr_64"] for r in stage72_rows])
        + 0.30 * _minmax([r["ssim"] for r in stage72_rows])
        + 0.25 * _minmax([r["alexnet2_2way"] for r in stage72_rows])
    )
    bal_scores = 0.60 * hi_n + 0.40 * lo_n
    for r, bs_val in zip(stage72_rows, bal_scores.tolist()):
        r["balanced_score"] = round(bs_val, 4)
    win72 = stage72_rows[int(np.argmax(bal_scores))]
    win_tinit = float(win72["t_init"])
    print(f"-> Stage 7.2 Winner: t_init={win_tinit:.2f} (balanced={win72['balanced_score']})", flush=True)

    # Plot Stage 7.2 Pareto curve
    fig, ax1 = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    ts = [r["t_init"] for r in stage72_rows]
    ax1.plot(ts, [r["clip_vitl14_2way"] for r in stage72_rows], marker="o", lw=2, color="#1f77b4", label="OpenAI ViT-L/14 2-Way (%)")
    ax1.plot(ts, [r["inception_2way"] for r in stage72_rows], marker="s", lw=2, color="#2ca02c", label="Inception-v3 2-Way (%)")
    ax1.plot(ts, [r["alexnet2_2way"] for r in stage72_rows], marker="^", ls="--", lw=1.6, color="#ff7f0e", label="AlexNet(2) 2-Way (%)")
    ax1.set_xlabel("SDEdit Initialization Strength t_init (1.00 = Pure Semantic DDIM)")
    ax1.set_ylabel("2-Way Identification Accuracy (%)")
    ax1.axvline(win_tinit, color="red", ls=":", label=f"Locked t_init={win_tinit:.2f}")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(ts, [r["pixcorr_64"] for r in stage72_rows], marker="D", ls="-.", lw=1.8, color="#9467bd", label="PixCorr 64x64")
    ax2.plot(ts, [r["ssim"] for r in stage72_rows], marker="v", ls="-.", lw=1.6, color="#8c564b", label="SSIM")
    ax2.set_ylabel("Low-Level Fidelity (PixCorr / SSIM)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="best")
    plt.title("Stage 7.2: SDEdit t_init Low-Level vs. High-Level Trade-off (val_sweep_50)")
    plt.tight_layout()
    PATHS.figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(PATHS.figures / "phase7_sdedit_tinit_sweep.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Stage 7.3: SD 1.5 CFG Scale (w_sd) & IP-Adapter Scale
    # ------------------------------------------------------------------
    print("\n=== Stage 7.3: SD 1.5 CFG Scale (w_sd) & IP-Adapter Scale ===", flush=True)
    stage73_rows: List[Dict[str, Any]] = []
    layout_for_73 = None if abs(win_tinit - 1.0) < 1e-6 else cond["layout_4x16"]

    for w_sd in (1.5, 3.0, 5.0, 7.0):
        if abs(w_sd - 5.0) < 1e-6:
            imgs = stage72_imgs[win_tinit]
            spimg, pv = win72["s_per_img"], win72["peak_vram_gb"]
        else:
            imgs, spimg, pv = gen.generate(
                embeds=win_emb,
                layout_4x16=layout_for_73,
                t_init=win_tinit,
                guidance_scale=w_sd,
                ip_adapter_scale=1.0,
                norm_mode=win_norm,
                num_inference_steps=25,
                batch_size=bs,
            )
        peak_vram_all = max(peak_vram_all, pv)
        ev = evaluator.evaluate(imgs, gt_cache_key="val50", n_boot=250)
        row = _compact_row(ev, {"w_sd": w_sd, "ip_scale": 1.0, "s_per_img": round(spimg, 3), "peak_vram_gb": round(pv, 3)})
        row["cfg_score"] = round(row["clip_vitl14_2way"] + 0.5 * row["inception_2way"] + 20.0 * row["clip_vitl14_cos"] + 5.0 * row["ssim"], 3)
        stage73_rows.append(row)
        print(
            f"  w_sd={w_sd:3.1f} ip=1.0 | CLIP-L={row['clip_vitl14_2way']:5.1f}% (cos={row['clip_vitl14_cos']:.3f}) | "
            f"IncV3={row['inception_2way']:5.1f}% | Pix64={row['pixcorr_64']:.3f} | SSIM={row['ssim']:.3f}",
            flush=True,
        )

    best_w_sd = max(stage73_rows, key=lambda r: r["cfg_score"])["w_sd"]
    imgs_ip08, sp08, pv08 = gen.generate(
        embeds=win_emb,
        layout_4x16=layout_for_73,
        t_init=win_tinit,
        guidance_scale=best_w_sd,
        ip_adapter_scale=0.8,
        norm_mode=win_norm,
        num_inference_steps=25,
        batch_size=bs,
    )
    peak_vram_all = max(peak_vram_all, pv08)
    ev08 = evaluator.evaluate(imgs_ip08, gt_cache_key="val50", n_boot=250)
    row08 = _compact_row(ev08, {"w_sd": best_w_sd, "ip_scale": 0.8, "s_per_img": round(sp08, 3), "peak_vram_gb": round(pv08, 3)})
    row08["cfg_score"] = round(row08["clip_vitl14_2way"] + 0.5 * row08["inception_2way"] + 20.0 * row08["clip_vitl14_cos"] + 5.0 * row08["ssim"], 3)
    stage73_rows.append(row08)
    print(
        f"  w_sd={best_w_sd:3.1f} ip=0.8 | CLIP-L={row08['clip_vitl14_2way']:5.1f}% (cos={row08['clip_vitl14_cos']:.3f}) | "
        f"IncV3={row08['inception_2way']:5.1f}% | Pix64={row08['pixcorr_64']:.3f} | SSIM={row08['ssim']:.3f}",
        flush=True,
    )

    win73 = max(stage73_rows, key=lambda r: r["cfg_score"])
    gen.close()

    # Plot Stage 7.3 CFG curve
    ip1_rows = [r for r in stage73_rows if r["ip_scale"] == 1.0]
    fig, ax1 = plt.subplots(figsize=(8.0, 4.5), dpi=150)
    ws = [r["w_sd"] for r in ip1_rows]
    ax1.plot(ws, [r["clip_vitl14_2way"] for r in ip1_rows], marker="o", lw=2, label="OpenAI ViT-L/14 2-Way (%)")
    ax1.plot(ws, [r["inception_2way"] for r in ip1_rows], marker="s", lw=2, label="Inception-v3 2-Way (%)")
    ax1.scatter([row08["w_sd"]], [row08["clip_vitl14_2way"]], marker="*", s=140, color="red", label=f"ip_scale=0.8 CLIP-L ({row08['clip_vitl14_2way']:.1f}%)")
    ax1.set_xlabel("SD 1.5 Classifier-Free Guidance Scale (w_sd)")
    ax1.set_ylabel("2-Way Identification Accuracy (%)")
    ax1.axvline(win73["w_sd"], color="black", ls=":", label=f"Locked w_sd={win73['w_sd']:.1f}, ip={win73['ip_scale']:.1f}")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)
    plt.title("Stage 7.3: SD 1.5 CFG & IP-Adapter Scale Sweep (val_sweep_50)")
    plt.tight_layout()
    fig.savefig(PATHS.figures / "phase7_cfg_sweep.png", bbox_inches="tight")
    plt.close(fig)

    locked = {
        "w_prior": float(win71["w_prior"]),
        "prior_n_samples": int(win71["n_samples"]),
        "prior_emb_key": str(win71["emb_key"]),
        "norm_mode": str(win71["norm_mode"]),
        "t_init": float(win72["t_init"]),
        "guidance_scale": float(win73["w_sd"]),
        "ip_adapter_scale": float(win73["ip_scale"]),
        "num_inference_steps": 25,
        "batch_size": bs,
        "s_per_img": float(win73["s_per_img"]),
        "peak_vram_gb": round(peak_vram_all, 3),
    }

    cfg["diffusion"]["sdedit_t_init"] = locked["t_init"]
    cfg["diffusion"]["cfg_scale"] = locked["guidance_scale"]
    cfg["diffusion"]["ip_adapter_scale"] = locked["ip_adapter_scale"]
    cfg["diffusion"]["batch_size"] = locked["batch_size"]
    cfg["locked_phase7"] = locked
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    out_json = {
        "val_sweep_50": val50,
        "peak_vram_gb": round(peak_vram_all, 3),
        "stage_7_1_prior": stage71_rows,
        "stage_7_2_tinit": stage72_rows,
        "stage_7_3_cfg": stage73_rows,
        "locked_phase7": locked,
    }
    PATHS.metrics.mkdir(parents=True, exist_ok=True)
    with (PATHS.metrics / "phase7_val_sweep.json").open("w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    print(f"\n[Phase 7 Sweep Complete] Locked: {json.dumps(locked)}", flush=True)


if __name__ == "__main__":
    main()
