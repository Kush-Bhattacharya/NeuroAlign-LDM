"""Shared Okabe-Ito publication figure styling and number-logging helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.paths import PATHS

# Separate output root preserving existing repo outputs untouched
VALLI_ROOT = PATHS.outputs / "valli_presentation"
VALLI_FIG_DIR = VALLI_ROOT / "figures"
VALLI_DEMO_DIR = VALLI_ROOT / "demo_bundle"

# Exact Okabe-Ito palette matching @valli specification
OKABE = {
    "real": "#0072B2",       # Blue solid - Real EEG (ours)
    "shuffled": "#999999",   # Grey solid - Shuffled EEG
    "noise": "#E69F00",      # Orange solid - Noise EEG
    "oracle": "#000000",     # Black dashed - Oracle CLIP
    "early": "#009E73",      # Green shaded/accent - Early window (layout)
    "late": "#CC79A7",       # Purple shaded/accent - Late window (meaning)
    "red": "#D55E00",        # Vermilion accent (fails/warnings/highlights)
    "sky": "#56B4E9",        # Sky blue (auxiliary/paired series)
    "yellow": "#F0E442",     # Yellow highlight
    "dark": "#1A1A1A",       # Ink text
    "muted": "#555555",      # Muted annotation grey
    "frozen_fill": "#EAECEE",
    "frozen_edge": "#7F8C8D",
    "train_fill": "#D6EAF8",
    "train_edge": "#0072B2",
}

EXPECTED_TEST_SHA256 = "0b0100913788be7beb8c53ffd8448688f64afce59054137eb7785d5e61c6daa9"


class NumberRegistry:
    """Tracks every plotted number and its source file for FIGURE_NUMBERS.md."""

    def __init__(self) -> None:
        self.entries: List[Dict[str, str]] = []

    def log(self, fig_id: str, metric: str, value: Any, source: str, note: str = "") -> None:
        self.entries.append(
            {
                "fig_id": str(fig_id),
                "metric": str(metric),
                "value": str(value),
                "source": str(source),
                "note": str(note),
            }
        )

    def write_markdown(self, out_path: Path) -> None:
        lines = [
            "# FIGURE_NUMBERS.md — Ground-Truth Provenance for Every Plotted Number",
            "",
            "Every figure under `outputs/valli_presentation/figures/` is generated solely from verified repository artifacts.",
            "",
            "| Figure | Metric / Item | Value | Source File | Notes |",
            "| --- | --- | --- | --- | --- |",
        ]
        for row in self.entries:
            val = row["value"].replace("|", "/")
            note = row["note"].replace("|", "/")
            lines.append(f"| {row['fig_id']} | {row['metric']} | {val} | `{row['source']}` | {note} |")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_paper_style() -> None:
    """Configure flat 2D white-background scientific styling with >= 12-14 pt typography."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 13,
            "axes.labelsize": 14,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 1.1,
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "text.color": "#1A1A1A",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_ax(ax: plt.Axes) -> None:
    """Apply flat clean axis styling (no top/right spines, crisp subtle y-grid)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, color="#CCCCCC")
    ax.set_axisbelow(True)


def add_panel_letter(ax: plt.Axes, letter: str, x: float = -0.10, y: float = 1.07) -> None:
    """Add bold 18 pt top-left panel letter A/B/C/D."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#1A1A1A",
    )


def save_fig(fig: plt.Figure, name: str, out_dir: Path = VALLI_FIG_DIR) -> Tuple[Path, Path]:
    """Save figure cleanly as both SVG and 300-dpi PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{name}.svg"
    png_path = out_dir / f"{name}.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.18, facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)
    return svg_path, png_path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def metric_dir(fname: str) -> Any:
    return load_json(PATHS.metrics / fname)
