"""Offline zero-GPU unit tests for Phase 8 Streamlit demo and demo_cache integrity."""

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

from app.demo import (
    filter_trials,
    load_demo_bundle,
    resolve_trial_image_path,
)
from src.utils.paths import PATHS


def test_demo_cache_and_zero_gpu_offline() -> None:
    """Verify demo_cache (<35 MB, 32 trials, WebPs) and app.demo import with CUDA disabled."""
    demo_dir = PATHS.demo_cache
    assert (demo_dir / "demo_index.json").is_file(), "demo_index.json missing"
    assert (demo_dir / "demo_metadata.npz").is_file(), "demo_metadata.npz missing"

    total_bytes = sum(f.stat().st_size for f in demo_dir.rglob("*") if f.is_file())
    size_mb = total_bytes / (1024**2)
    assert size_mb < 35.0, f"demo_cache exceeds 35 MB budget: {size_mb:.2f} MB"

    index_data, meta = load_demo_bundle(demo_dir)
    trials = index_data["trials"]
    assert index_data["n_trials"] == 32 and len(trials) == 32
    assert meta["erp_post5_32"].shape == (32, 200)
    assert meta["topo_170ms_32"].shape == (32, 63)
    assert len(meta["ch_names"]) == 63

    n_cfg = sum(1 for t in trials if t.get("has_cfg_slider"))
    assert n_cfg == 16, f"Expected 16 CFG slider trials, found {n_cfg}"

    required_webp = (
        "gt.webp",
        "oracle.webp",
        "layout_vae.webp",
        "no_prior.webp",
        "locked_t1.0.webp",
        "dual_t0.85.webp",
        "shuffled.webp",
        "noise.webp",
        "nearest_train.webp",
        "seed_0.webp",
        "ambiguity_heatmap.webp",
    )
    for t in trials:
        tdir = demo_dir / "trials" / t["folder"]
        for fn in required_webp:
            assert (tdir / fn).is_file(), f"Missing {fn} in {tdir}"
        assert set(t["top5_concepts_by_k"].keys()) == {"k1", "k4", "k16", "k80"}
        if t["has_cfg_slider"]:
            for w in (1.5, 3.0, 5.0, 7.0):
                assert (tdir / f"cfg_w{w:.1f}.webp").is_file()

    # Check UI selection logic on first trial
    t0 = trials[0]
    p_shuf, _ = resolve_trial_image_path(demo_dir / "trials" / t0["folder"], "Shuffled EEG", "NeuroAlign Semantic", 7.0, True)
    assert p_shuf.name == "shuffled.webp"
    p_cfg, _ = resolve_trial_image_path(demo_dir / "trials" / t0["folder"], "Real EEG", "NeuroAlign Semantic (t_init=1.00)", 3.0, bool(t0["has_cfg_slider"]))
    assert p_cfg.exists()
    with Image.open(p_cfg) as im:
        assert im.size == (256, 256)

    assert len(filter_trials(trials, "All 32")) == 32

    # Subprocess check strictly with CUDA_VISIBLE_DEVICES="-1"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    code = (
        "import torch, app.demo as d; "
        "assert not torch.cuda.is_available(); "
        "idx, meta = d.load_demo_bundle(); "
        "assert idx['n_trials'] == 32; "
        "print('OFFLINE_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "OFFLINE_OK" in proc.stdout
