"""Centralized LaTeX equation registry and 300-DPI STIX equation renderer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.paths import PATHS

EQ_DIR = PATHS.outputs / "research_paper" / "eq_cache"

# Canonical Equation Registry: (num, id, latex_body, description)
EQUATION_REGISTRY: List[Tuple[int, str, str, str]] = [
    (
        1,
        "eq_snr_scaling",
        r"\mathrm{SNR}(R) = \mathrm{SNR}_{1}\,\sqrt{R}",
        "Evoked event-related potential SNR scaling across R averaged trial repetitions",
    ),
    (
        2,
        "eq_car",
        r"x_{c}^{\mathrm{CAR}}(t) = x_{c}(t) - \frac{1}{C}\sum_{j=1}^{C} x_{j}(t), \qquad C = 63",
        "Common Average Referencing across scalp channels",
    ),
    (
        3,
        "eq_mvnn",
        r"\Sigma_{s}^{-1/2} = Q\,\mathrm{diag}\!\left(\max(\lambda_{i},\,10^{-5})^{-1/2}\right)Q^{\top}, \qquad \tilde{X}_{s} = \Sigma_{s}^{-1/2} X_{s}",
        "Session-wise rank-safe Multivariate Noise Normalization fit strictly on training trials",
    ),
    (
        4,
        "eq_spearman_brown",
        r"r_{\mathrm{SB}}(t) = \frac{2\,r_{A,B}(t)}{1 + \max(r_{A,B}(t),\, -0.95)}",
        "Spearman-Brown split-half EEG reliability noise ceiling at latency t",
    ),
    (
        5,
        "eq_trial_std",
        r"\hat{x}_{c,t}^{(k)} = \frac{\bar{x}_{c,t}^{(k)} - \mu_{c}^{(k)}}{\max(\sigma_{c}^{(k)},\, 10^{-6})}, \qquad \bar{x}_{c,t}^{(k)} = \frac{1}{k}\sum_{r \in S_{k}} x_{c,t}^{(r)}",
        "Post-averaging per-trial per-channel standardization unifying k=1..80 inputs",
    ),
    (
        6,
        "eq_n2n",
        r"\mathcal{L}_{\mathrm{N2N}}(\phi) = \left\| f_{\phi}\!\left(x^{(r)}\right) - \frac{1}{R-1}\sum_{j \neq r} x^{(j)} \right\|_{2}^{2}",
        "Noise2Noise 1-D convolutional denoising autoencoder objective",
    ),
    (
        7,
        "eq_brain_clip",
        r"\mathcal{L}_{\mathrm{BrainCLIP}} = -\frac{1}{B}\sum_{i=1}^{B}\log\frac{\exp(s_{ii}/\tau)}{\exp(s_{ii}/\tau) + \sum_{j:\,c_{j}\neq c_{i}}\exp(s_{ij}/\tau)} + 0.1\,\left(1 - \frac{1}{B}\sum_{i=1}^{B} \hat{z}_{i}^{\top}\hat{y}_{i}\right)",
        "Masked concept-unique InfoNCE plus auxiliary cosine alignment loss",
    ),
    (
        8,
        "eq_wang_isola",
        r"\mathcal{L}_{\mathrm{align}} = \mathbb{E}\!\left[\|\hat{z} - \hat{y}\|_{2}^{2}\right], \qquad \mathcal{L}_{\mathrm{unif}} = \log\,\mathbb{E}_{i \neq j}\!\left[\exp\!\left(-2\|\hat{z}_{i} - \hat{z}_{j}\|_{2}^{2}\right)\right]",
        "Wang-Isola hyperspherical alignment and uniformity metrics",
    ),
    (
        9,
        "eq_adapters",
        r"W_{\mathrm{low}} = I + B A\;(B \in \mathbb{R}^{63\times 4},\,A \in \mathbb{R}^{4\times 63}), \qquad \mathrm{FiLM}(x) = (1 + \gamma)\odot x + \beta",
        "Zero-initialized low-rank and affine FiLM calibration adapters",
    ),
    (
        10,
        "eq_coord_scale",
        r"s_{\mathrm{coord}} = \frac{\sqrt{1024}}{\bar{\mu}_{\mathrm{raw}}} = \frac{32}{22.2000} = 1.441440, \qquad z_{1}^{\mathrm{scaled}} = s_{\mathrm{coord}}\,z_{1}^{\mathrm{raw}}",
        "Isotropic coordinate scaling harmonizing OpenCLIP ViT-H/14 targets with N(0,I) noise",
    ),
    (
        11,
        "eq_flow_loss",
        r"\mathcal{L}_{\mathrm{Flow}}(\theta) = \mathbb{E}_{t,x_{0},z_{1},\eta}\!\left[\left\| v_{\theta}(z_{t}, t, c_{\mathrm{eeg}} + \sigma_{\mathrm{cond}}\eta) - (z_{1}^{\mathrm{scaled}} - x_{0}) \right\|_{2}^{2}\right] + 0.55\,\mathcal{L}_{\mathrm{NCE}}^{\mathrm{ctr}} + 1.0\,\mathcal{L}_{\mathrm{cos}}^{\mathrm{ctr}}",
        "Noise-regularized Rectified Flow velocity matching with centered contrast and direction terms",
    ),
    (
        12,
        "eq_flow_ode",
        r"v_{\mathrm{cfg}} = v_{\mathrm{uncond}} + w_{\mathrm{prior}}\!\left(v_{\mathrm{cond}} - v_{\mathrm{uncond}}\right), \qquad \hat{v} = v_{\mathrm{cfg}} \cdot \frac{\|v_{\mathrm{cond}}\|_{2}}{\|v_{\mathrm{cfg}}\|_{2}}, \qquad z_{\mathrm{raw}} = \frac{z_{1}^{\mathrm{ODE}}}{s_{\mathrm{coord}}}",
        "Norm-rescaled Classifier-Free Guidance ODE velocity and inverse target scale",
    ),
    (
        13,
        "eq_sdedit",
        r"z_{t_{0}} = \sqrt{\bar{\alpha}_{t_{0}}}\,\mathrm{Up}_{64\times 64}\!\left(\hat{z}_{\mathrm{lay}}^{(4\times 16\times 16)}\right) + \sqrt{1 - \bar{\alpha}_{t_{0}}}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)",
        "Early-EEG structural SDEdit initialization in pre-scaled SD-VAE latent space at strength t_init",
    ),
    (
        14,
        "eq_sd_cfg",
        r"\tilde{\epsilon}_{\psi}(z_{\tau}, \tau, c_{\mathrm{prior}}) = \epsilon_{\psi}(z_{\tau}, \tau, \emptyset) + w_{\mathrm{sd}}\!\left(\epsilon_{\psi}(z_{\tau}, \tau, c_{\mathrm{prior}}) - \epsilon_{\psi}(z_{\tau}, \tau, \emptyset)\right)",
        "Frozen Stable Diffusion 1.5 + IP-Adapter Classifier-Free Guidance field",
    ),
    (
        15,
        "eq_bag",
        r"\mathrm{BAG}(M) = \frac{M_{\mathrm{real}} - M_{\mathrm{shuffled}}}{M_{\mathrm{oracle}} - M_{\mathrm{shuffled}}}",
        "Brain-Attributable Gain normalizing real decoding between shuffled chance and Oracle ceiling",
    ),
    (
        16,
        "eq_uncertainty",
        r"u_{\mathrm{pred}} = \frac{1}{5}\sum_{m=1}^{5}\left(1 - \hat{z}_{m}^{\top}\bar{z}\right), \qquad u_{\mathrm{flow}} = \frac{1}{K}\sum_{k=1}^{K}\left(1 - \hat{c}_{k}^{\top}\bar{c}\right), \qquad u_{\mathrm{img}} = 1 - \frac{1}{S}\sum_{s=1}^{S}\phi_{\mathrm{L}}(\hat{I}_{s})^{\top}\bar{\phi}_{\mathrm{L}}",
        "Disentangled epistemic (u_pred), prior trajectory (u_flow), and 8-seed image (u_img) uncertainties",
    ),
]


def render_all_equations(out_dir: Path = EQ_DIR) -> Dict[str, Path]:
    """Render every registered equation to transparent 300-DPI STIX mathtext PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "mathtext.fontset": "stix",
            "font.family": "Times New Roman",
        }
    )
    rendered: Dict[str, Path] = {}
    for num, eq_id, tex, _ in EQUATION_REGISTRY:
        fig = plt.figure(figsize=(8.0, 1.0), dpi=300)
        fig.patch.set_alpha(0.0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"${tex}$", fontsize=14, ha="center", va="center", color="#000000")
        out_p = out_dir / f"{eq_id}.png"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.05, transparent=True)
        plt.close(fig)
        rendered[eq_id] = out_p
    return rendered


if __name__ == "__main__":
    out = render_all_equations()
    print(f"Rendered {len(out)} STIX 300-DPI equations to {EQ_DIR}")
