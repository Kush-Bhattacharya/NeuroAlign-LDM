"""Step 2 (Track 2): Harvest & compress pre-rendered trial strips and sweeps into panel_assets.json.

Strictly CPU-only (zero GPU, zero inference). Reads ONLY pre-rendered images & metrics
already on disk so panel.html displays genuine outputs and clearly marks unrendered states.
"""

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.paths import PATHS


def _compress_webp_b64(img_path: Path, size: int = 192, quality: int = 78) -> str:
    with Image.open(img_path) as im:
        buf = io.BytesIO()
        im.convert("RGB").resize((size, size), Image.BICUBIC).save(buf, format="WEBP", quality=quality)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _png_b64(img_path: Path, max_w: int = 900) -> str:
    with Image.open(img_path) as im:
        w, h = im.size
        if w > max_w:
            nh = max(1, int(round(h * (max_w / float(w)))))
            im = im.resize((max_w, nh), Image.BICUBIC)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="WEBP", quality=82)
        return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    out_path = PATHS.outputs / "presentation" / "panel_assets.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    demo_dir = PATHS.demo_cache
    demo_idx_file = demo_dir / "demo_index.json"
    val_gallery_file = PATHS.outputs / "pilot_bundle_phase7_generation" / "portable_val_gallery" / "val_metrics_table.json"
    p7_sweep_file = PATHS.metrics / "phase7_val_sweep.json"
    p8_ladder_file = PATHS.metrics / "phase8_test_reconstruction_ladder.json"
    p6_val_file = PATHS.metrics / "phase6_flow_prior_val.json"

    with p7_sweep_file.open("r", encoding="utf-8") as f:
        p7_sweep = json.load(f)
    with p6_val_file.open("r", encoding="utf-8") as f:
        p6_val = json.load(f)

    p8_ladder = None
    if p8_ladder_file.is_file():
        with p8_ladder_file.open("r", encoding="utf-8") as f:
            p8_ladder = json.load(f)

    selected_trials: List[Dict[str, Any]] = []
    active_split = "test"
    split_source = "outputs/demo_cache/demo_index.json"

    if demo_idx_file.is_file() and p8_ladder is not None:
        with demo_idx_file.open("r", encoding="utf-8") as f:
            didx = json.load(f)["trials"]
        # Deterministic selection among full-CFG-slider test trials: Top-2 Hits, Median, High-U, Bottom Failure
        cfg_pool = sorted([t for t in didx if t.get("has_cfg_slider")], key=lambda t: float(t["vitl14_cos"]), reverse=True)
        pick_indices = [0, 1, len(cfg_pool) // 2, len(cfg_pool) - 3, len(cfg_pool) - 1]
        picked = [cfg_pool[i] for i in pick_indices]
        k4_dir = PATHS.reconstructions / "test_locked" / "neuroalign_matched_k4"

        for row in picked:
            tdir = demo_dir / "trials" / row["folder"]
            imgs: Dict[str, Any] = {}
            for key, fn in (
                ("gt", "gt.webp"),
                ("oracle", "oracle.webp"),
                ("layout_vae", "layout_vae.webp"),
                ("no_prior", "no_prior.webp"),
                ("locked_t1.0", "locked_t1.0.webp"),
                ("dual_t0.85", "dual_t0.85.webp"),
                ("shuffled", "shuffled.webp"),
                ("noise", "noise.webp"),
                ("nearest_train", "nearest_train.webp"),
                ("ambiguity_heatmap", "ambiguity_heatmap.webp"),
                ("cfg_w1.5", "cfg_w1.5.webp"),
                ("cfg_w3.0", "cfg_w3.0.webp"),
                ("cfg_w5.0", "cfg_w5.0.webp"),
                ("cfg_w7.0", "cfg_w7.0.webp"),
            ):
                fp = tdir / fn
                imgs[key] = _compress_webp_b64(fp, size=192, quality=78) if fp.is_file() else None

            k4_fp = k4_dir / f"img_{int(row['test_idx']):03d}.png"
            imgs["matched_k4"] = _compress_webp_b64(k4_fp, size=192, quality=78) if k4_fp.is_file() else None

            selected_trials.append(
                {
                    "id": int(row["test_idx"]),
                    "concept": row["concept"],
                    "split": "test",
                    "reliability_tier": row["reliability_tier"],
                    "vitl14_cos": row["vitl14_cos"],
                    "pixcorr64": row["pixcorr64"],
                    "ssim": row["ssim"],
                    "u_flow": row["u_flow"],
                    "u_img": row["u_img"],
                    "snr_splithalf": row["snr_splithalf"],
                    "nearest_train_cos": row["nearest_train_cos"],
                    "top5_by_k": row["top5_concepts_by_k"],
                    "images": imgs,
                }
            )
    elif val_gallery_file.is_file():
        active_split = "val"
        split_source = "outputs/pilot_bundle_phase7_generation/portable_val_gallery/val_metrics_table.json"
        vdir = val_gallery_file.parent
        with val_gallery_file.open("r", encoding="utf-8") as f:
            vrows = json.load(f)
        vrows_sorted = sorted(vrows, key=lambda r: float(r.get("vitl14_cos", 0.0)), reverse=True)
        for row in [vrows_sorted[0], vrows_sorted[len(vrows_sorted) // 2], vrows_sorted[-1]]:
            tdir = vdir / row["folder"]
            imgs = {}
            for key, fn in (
                ("gt", "gt.webp"), ("oracle", "oracle.webp"), ("layout_vae", "layout.webp"),
                ("no_prior", "raw.webp"), ("locked_t1.0", "locked.webp"), ("shuffled", "shuffled.webp"),
                ("ambiguity_heatmap", "ambiguity_heatmap.webp"),
            ):
                fp = tdir / fn
                imgs[key] = _compress_webp_b64(fp, size=192, quality=78) if fp.is_file() else None
            selected_trials.append(
                {
                    "id": int(row["val_idx"]),
                    "concept": row["concept"],
                    "split": "val",
                    "reliability_tier": row.get("tier", "val_sweep_50"),
                    "vitl14_cos": row.get("vitl14_cos"),
                    "u_flow": row.get("u_flow"),
                    "u_img": row.get("u_img"),
                    "images": imgs,
                }
            )

    # Control availability inventory (honest mapping of what was pre-rendered vs sweep metrics only)
    controls_meta = {
        "active_split": active_split,
        "split_source": split_source,
        "w_sd": {
            "values": [1.5, 3.0, 5.0, 7.0],
            "locked": 7.0,
            "criterion": "Max composite perceptual+semantic cfg_score (122.996) on val_sweep_50",
            "criterion_split": "val",
            "prerendered_images": True,
            "sweep_metrics_val": p7_sweep["stage_7_3_cfg"],
        },
        "t_init": {
            "values": [0.75, 0.85, 0.92, 1.0],
            "prerendered_values": [0.85, 1.0],
            "locked": 1.0,
            "dual_elbow": 0.85,
            "criterion": "Max balanced_score (0.645) at t_init=1.00; low/high Pareto elbow at t_init=0.85 on val_sweep_50",
            "criterion_split": "val",
            "sweep_metrics_val": p7_sweep["stage_7_2_tinit"],
        },
        "w_prior": {
            "values": [1.0, 1.5, 2.0, 3.0],
            "prerendered_values": [1.5],
            "locked": 1.5,
            "criterion": "Highest CLIP ViT-L/14 2-Way (79.3%) & cosine (0.583) on val_sweep_50",
            "criterion_split": "val",
            "sweep_metrics_val": p7_sweep["stage_7_1_prior"],
        },
        "prior_n_samples": {
            "values": [1, 8],
            "prerendered_values": [8],
            "locked": 8,
            "criterion": "Noise suppression & multi-way val cosine stability (Phase 6 & Phase 7)",
            "criterion_split": "val",
            "sweep_metrics_val": p6_val["ode_sweep"],
        },
        "k_reps": {
            "values": [1, 4, 16, 80],
            "prerendered_recon_values": [4, 80],
            "live_retrieval_values": [1, 4, 16, 80],
            "locked_full": 80,
            "criterion": "Matched clinical k=4 vs full-session k=80 test comparison",
            "criterion_split": "test",
        },
        "honesty_controls": ["Real", "Shuffled", "Noise", "Oracle"],
    }

    # Pre-rendered summary figures (compressed WebP for optional lightbox / preview)
    key_figs = {}
    for fn in ("phase8_test_bag_summary.png", "phase8_test_scalp_saliency.png"):
        fp = PATHS.figures / fn
        if fp.is_file():
            key_figs[fn] = _png_b64(fp, max_w=720)

    payload = {
        "active_split": active_split,
        "split_source": split_source,
        "n_trials": len(selected_trials),
        "trials": selected_trials,
        "controls": controls_meta,
        "test_ladder_rungs": {
            rn: {
                mk: p8_ladder["rungs"][rn][mk]["mean"]
                for mk in ("pixcorr_64", "ssim", "clip_vitl14_cos", "clip_vitl14_2way", "inception_2way", "alexnet2_2way", "alexnet5_2way", "effnet_b1_dist", "swav_dist")
            }
            for rn in p8_ladder["rungs"]
        } if p8_ladder else {},
        "test_bag": p8_ladder["comparisons_and_bag"] if p8_ladder else {},
        "figures": key_figs,
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    size_mb = out_path.stat().st_size / (1024**2)
    print(f"[export_panel_assets] wrote {out_path} ({size_mb:.3f} MB, trials={len(selected_trials)}, split={active_split})", flush=True)


if __name__ == "__main__":
    main()
