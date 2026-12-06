"""Verification tests for the separate outputs/valli_presentation bundle (zero network, 512x512 assets, test lock)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from PIL import Image
from pptx import Presentation

from src.utils.paths import PATHS

VALLI_ROOT = PATHS.outputs / "valli_presentation"
DEMO_DIR = VALLI_ROOT / "demo_bundle"
PRE_DIR = DEMO_DIR / "precomputed"
FIG_DIR = VALLI_ROOT / "figures"

EXPECTED_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


def test_test_eeg_sha256_locked() -> None:
    """Confirm sub-08/test_eeg.npy remained byte-for-byte unchanged."""
    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_SHA256


def test_precomputed_combos_and_512px_resolution() -> None:
    """Every precomputed trial combo exists on disk and all canonical PNGs are strictly 512x512."""
    idx_path = PRE_DIR / "bundle_index.json"
    assert idx_path.is_file()
    bundle = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(bundle["trials"]) == 32
    assert len(bundle["game_rounds"]) == 5
    assert any(not r["model_top_is_gt"] for r in bundle["game_rounds"]), "Game must include >=1 honest model miss"

    required_pngs = [
        "gt.png",
        "locked_t1.0.png",
        "dual_t0.85.png",
        "no_prior.png",
        "layout_vae.png",
        "matched_k4.png",
        "shuffled.png",
        "noise.png",
        "oracle.png",
        "nearest_train.png",
        "ambiguity_heatmap.png",
        "seed_0.png",
        "seed_1.png",
        "seed_2.png",
        "seed_3.png",
    ]
    for tr in bundle["trials"]:
        tdir = PRE_DIR / "trials" / tr["folder"]
        assert tdir.is_dir()
        for fn in required_pngs:
            fp = tdir / fn
            assert fp.is_file(), f"Missing {fp}"
            with Image.open(fp) as im:
                assert im.size == (512, 512), f"Expected 512x512 for {fp}, got {im.size}"
        if tr["has_cfg_slider"]:
            for wv in (1.5, 3.0, 5.0, 7.0):
                fp = tdir / f"cfg_w{wv:.1f}.png"
                assert fp.is_file(), f"Missing CFG image {fp}"
                with Image.open(fp) as im:
                    assert im.size == (512, 512), f"Expected 512x512 for {fp}, got {im.size}"


def test_html_bundles_offline_and_under_60mb() -> None:
    """Both single-file HTML bundles exist, stay <= 60 MB, and make zero external network requests."""
    for name in ("demo_panel.html", "game.html"):
        hp = DEMO_DIR / name
        assert hp.is_file(), f"Missing HTML bundle {hp}"
        size_mb = hp.stat().st_size / (1024.0 * 1024.0)
        assert size_mb <= 60.0, f"{name} exceeded 60 MB: {size_mb:.2f} MB"

        text = hp.read_text(encoding="utf-8")
        # Ignore W3C SVG XML namespace URL if present in inline SVGs; forbid any real external URLs/scripts/links
        cleaned = text.replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"https?://", cleaned, flags=re.IGNORECASE), f"External HTTP/HTTPS URL found in {name}"
        assert "<script src=" not in cleaned.lower(), f"External script src found in {name}"
        assert "<link " not in cleaned.lower(), f"External link tag found in {name}"


def test_figures_and_deck_exist() -> None:
    """Confirm SVG + 300-dpi PNG figures, FIGURE_NUMBERS.md, slides.md, and 29-slide slides.pptx exist."""
    assert (FIG_DIR / "FIGURE_NUMBERS.md").is_file()
    for fig_stem in (
        "D1_rsvp_timeline",
        "D2_data_flow",
        "D3_sample_strip_erp",
        "R1_related_work_timeline",
        "E1_biological_validity",
        "E2_noise_ceiling_and_corr",
        "P1_eight_phase_flow",
        "P2_test_architecture",
        "A1_retrieval_scaling",
        "A2_subject_scaling_loso",
        "A3_reconstruction_grid",
        "A4_bag_and_metrics",
        "M1_gate_timeline",
        "B15_val_sweep_1d_slices",
        "B18_master_ablation_table",
    ):
        assert (FIG_DIR / f"{fig_stem}.png").is_file(), f"Missing PNG {fig_stem}"
        assert (FIG_DIR / f"{fig_stem}.svg").is_file(), f"Missing SVG {fig_stem}"

    assert (VALLI_ROOT / "slides.md").is_file()
    pptx_path = VALLI_ROOT / "slides.pptx"
    assert pptx_path.is_file()
    prs = Presentation(str(pptx_path))
    assert len(prs.slides) == 29  # 23 main + 6 backup slides
