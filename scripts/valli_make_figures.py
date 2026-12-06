"""Build all @valli presentation figures (SVG + 300-dpi PNG) and FIGURE_NUMBERS.md strictly on CPU."""

from __future__ import annotations

import hashlib
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from scripts.valli_figs_part1 import (
    build_d1_rsvp_timeline,
    build_d2_data_flow,
    build_d3_sample_strip_erp,
    build_e1_and_e2_eda,
    build_p1_p2_m1,
    build_r1_timeline,
    build_stimuli_mosaic_and_hero,
)
from scripts.valli_figs_part2 import (
    build_a1_decoding,
    build_a2_scaling_loso,
    build_a3_reconstruction_grid,
    build_a4_bag_and_metrics,
    build_backup_b1_to_b10,
    build_backup_b11_to_b18,
)
from scripts.valli_style import (
    EXPECTED_TEST_SHA256,
    VALLI_FIG_DIR,
    NumberRegistry,
    apply_paper_style,
)
from src.utils.paths import PATHS


def verify_test_lock() -> str:
    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_TEST_SHA256, f"sub-08 test_eeg.npy SHA-256 mismatch: {sha}"
    return sha


def main() -> None:
    apply_paper_style()
    VALLI_FIG_DIR.mkdir(parents=True, exist_ok=True)
    reg = NumberRegistry()

    print("[1/4] Building stimuli mosaic, hero, D1-D3, R1...")
    build_stimuli_mosaic_and_hero(reg)
    build_d1_rsvp_timeline(reg)
    build_d2_data_flow(reg)
    build_d3_sample_strip_erp(reg)
    build_r1_timeline(reg)

    print("[2/4] Building E1, E2, P1, P2, M1...")
    build_e1_and_e2_eda(reg)
    build_p1_p2_m1(reg)

    print("[3/4] Building A1-A4 and B1-B18...")
    build_a1_decoding(reg)
    build_a2_scaling_loso(reg)
    build_a3_reconstruction_grid(reg)
    build_a4_bag_and_metrics(reg)
    build_backup_b1_to_b10(reg)
    build_backup_b11_to_b18(reg)

    print("[4/4] Writing FIGURE_NUMBERS.md and verifying test-set SHA-256...")
    reg.write_markdown(VALLI_FIG_DIR / "FIGURE_NUMBERS.md")
    sha = verify_test_lock()
    pngs = sorted(VALLI_FIG_DIR.glob("*.png"))
    svgs = sorted(VALLI_FIG_DIR.glob("*.svg"))
    print(f"Done: {len(pngs)} PNGs + {len(svgs)} SVGs saved to {VALLI_FIG_DIR}")
    print(f"Verified sub-08/test_eeg.npy SHA-256 = {sha}")


if __name__ == "__main__":
    main()
