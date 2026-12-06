"""Build zero-network single-file HTML bundles (demo_panel.html & game.html <= 60 MB)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

from PIL import Image

from scripts.valli_style import EXPECTED_TEST_SHA256, VALLI_DEMO_DIR, VALLI_FIG_DIR
from src.utils.paths import PATHS


def _webp_b64(img_path: Path, size: int = 256, quality: int = 80) -> str:
    buf = io.BytesIO()
    with Image.open(img_path) as im:
        im.convert("RGB").resize((size, size), Image.BICUBIC).save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _webp_b64_aspect(img_path: Path, max_w: int = 680, quality: int = 82) -> str:
    buf = io.BytesIO()
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        if im.width > max_w:
            nh = max(1, int(round(im.height * (max_w / im.width))))
            im = im.resize((max_w, nh), Image.BICUBIC)
        im.save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_demo_panel_html(bundle: Dict[str, Any], thumbs: Dict[str, str], out_html: Path) -> None:
    """Compile self-contained offline demo_panel.html in flat white Okabe-Ito scientific style."""
    pre_trials_dir = VALLI_DEMO_DIR / "precomputed" / "trials"
    shared_imgs = {
        "early_late_fig": _webp_b64_aspect(VALLI_FIG_DIR / "P2_test_architecture.png", max_w=720),
        "flow_prior_fig": _webp_b64_aspect(VALLI_FIG_DIR / "B12_flow_norm_restoration.png", max_w=680),
        "bag_summary_fig": _webp_b64_aspect(VALLI_FIG_DIR / "A4_bag_and_metrics.png", max_w=720),
    }

    trials_payload = []
    for tr in bundle["trials"]:
        td = pre_trials_dir / tr["folder"]
        imgs = {
            "gt": _webp_b64(td / "gt.png", size=256, quality=80),
            "locked": _webp_b64(td / "locked_t1.0.png", size=256, quality=80),
            "dual": _webp_b64(td / "dual_t0.85.png", size=256, quality=80),
            "no_prior": _webp_b64(td / "no_prior.png", size=256, quality=80),
            "layout_vae": _webp_b64(td / "layout_vae.png", size=256, quality=80),
            "matched_k4": _webp_b64(td / "matched_k4.png", size=256, quality=80),
            "shuffled": _webp_b64(td / "shuffled.png", size=256, quality=80),
            "noise": _webp_b64(td / "noise.png", size=256, quality=80),
            "oracle": _webp_b64(td / "oracle.png", size=256, quality=80),
            "nearest_train": _webp_b64(td / "nearest_train.png", size=256, quality=80),
            "heatmap": _webp_b64(td / "ambiguity_heatmap.png", size=256, quality=80),
            "raw_3ch": _webp_b64_aspect(td / "raw_3ch.png", max_w=660, quality=82),
            "erp": _webp_b64_aspect(td / "erp_plot.png", max_w=660, quality=82),
            "topo": _webp_b64_aspect(td / "topo_170ms.png", max_w=260, quality=82),
            "seeds": [_webp_b64(td / f"seed_{i}.png", size=192, quality=76) for i in range(4)],
        }
        if tr["has_cfg_slider"]:
            imgs["cfg"] = {
                "1.5": _webp_b64(td / "cfg_w1.5.png", size=256, quality=80),
                "3.0": _webp_b64(td / "cfg_w3.0.png", size=256, quality=80),
                "5.0": _webp_b64(td / "cfg_w5.0.png", size=256, quality=80),
                "7.0": imgs["locked"],
            }
        else:
            imgs["cfg"] = None

        entry = {k: v for k, v in tr.items()}
        entry["imgs"] = imgs
        trials_payload.append(entry)

    payload_json = json.dumps(
        {
            "trials": trials_payload,
            "val_cfg_curve": bundle["val_cfg_curve"],
            "test_k_curve": bundle["test_k_curve"],
            "dataset_bag": bundle["dataset_bag"],
            "thumbs": thumbs,
            "shared": shared_imgs,
        },
        separators=(",", ":"),
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NeuroAlign-LDM — Offline Demo Panel (32 Held-Out Test Trials)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 18px 24px; background: #FFFFFF; color: #1A1A1A;
    font-family: Arial, Helvetica, sans-serif; font-size: 14px; line-height: 1.45;
  }}
  h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  h2 {{ margin: 0 0 8px 0; font-size: 16px; border-bottom: 1px solid #DDDDDD; padding-bottom: 4px; }}
  .subtitle {{ color: #444444; font-size: 14px; margin-bottom: 14px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; padding: 10px 12px; border: 1px solid #CCCCCC; background: #FAFAFA; }}
  .btn {{
    border: 1px solid #0072B2; background: #FFFFFF; color: #0072B2;
    padding: 8px 14px; font-size: 14px; font-weight: bold; cursor: pointer;
  }}
  .btn.active, .btn:hover {{ background: #0072B2; color: #FFFFFF; }}
  .btn-warn {{ border-color: #D55E00; color: #D55E00; }}
  .btn-warn.active, .btn-warn:hover {{ background: #D55E00; color: #FFFFFF; }}
  .grid {{ display: grid; grid-template-columns: 310px 1fr 340px; gap: 16px; align-items: start; }}
  @media (max-width: 1180px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .panel {{ border: 1px solid #CCCCCC; padding: 12px; background: #FFFFFF; }}
  .control-block {{ margin-bottom: 14px; padding-bottom: 10px; border-bottom: 1px solid #EEEEEE; }}
  label {{ display: block; font-weight: bold; margin-bottom: 4px; font-size: 14px; }}
  select, input[type=range] {{ width: 100%; font-size: 14px; }}
  .center-imgs {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; text-align: center; }}
  .center-imgs img {{ width: 100%; max-width: 256px; height: auto; border: 1px solid #CCCCCC; display: block; margin: 0 auto 4px auto; }}
  .img-label {{ font-weight: bold; font-size: 14px; }}
  .badge {{ display: inline-block; padding: 4px 10px; font-weight: bold; font-size: 14px; border: 1px solid #1A1A1A; margin-bottom: 8px; }}
  .badge-high {{ background: #E8F8F5; color: #00664B; border-color: #009E73; }}
  .badge-mod {{ background: #FEF5E7; color: #8A5300; border-color: #E69F00; }}
  .badge-low {{ background: #FDEDEC; color: #922B21; border-color: #D55E00; }}
  .ret-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 6px; padding: 4px; border: 1px solid #EEEEEE; }}
  .ret-row.gt {{ border: 2px solid #009E73; background: #F4FBF8; }}
  .ret-row img {{ width: 42px; height: 42px; object-fit: cover; border: 1px solid #CCCCCC; }}
  .bar-bg {{ flex: 1; height: 10px; background: #EEEEEE; }}
  .bar-fill {{ height: 10px; background: #0072B2; }}
  .seeds-strip {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 8px; text-align: center; }}
  .seeds-strip img {{ width: 100%; border: 1px solid #CCCCCC; }}
  .bottom-grid {{ display: grid; grid-template-columns: 1.7fr 1fr; gap: 16px; margin-top: 16px; }}
  .bottom-grid img {{ width: 100%; border: 1px solid #CCCCCC; background: #FFFFFF; }}
  .modal-panel {{ margin-top: 16px; border: 2px solid #0072B2; padding: 14px; background: #FFFFFF; display: none; }}
  .modal-panel.open {{ display: block; }}
  .cols-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; text-align: center; }}
  .cols-4 img {{ width: 100%; max-width: 240px; border: 1px solid #CCCCCC; }}
  .bag-row {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; }}
  .bag-lbl {{ width: 170px; font-weight: bold; font-size: 14px; }}
  .note {{ font-size: 14px; color: #444444; }}
  .svg-chart {{ width: 100%; height: 115px; border: 1px solid #EEEEEE; background: #FFFFFF; margin-top: 6px; }}
</style>
</head>
<body>
  <h1>NeuroAlign-LDM — Offline Test-Set Explorer (Locked `sub-08`, N=32 Curated Test Trials)</h1>
  <div class="subtitle">
    100% Zero-GPU Precomputed Replay | Frozen Phase 7 settings: <b>w_prior=1.5</b>, <b>w_sd=7.0</b>, <b>t_init=1.00 (Semantic) / 0.85 (Dual)</b> |
    Brain-CLIP input: <b>all 63 ch, 0-600 ms [40:160]</b>; Early Layout MLP: <b>17 posterior ch, 50-250 ms</b>.
  </div>

  <div class="toolbar">
    <span id="trialStats" style="font-weight:bold;"></span>
    <button class="btn" id="btnHonesty" onclick="toggleDrawer('honestyDrawer')">Honesty Controls &amp; BAG</button>
    <button class="btn" id="btnWalk" onclick="toggleDrawer('walkDrawer')">Show the Whole Project (12 Steps)</button>
  </div>

  <div class="grid">
    <!-- Left Column: Trial Picker & 3 Controls -->
    <div class="panel">
      <h2>Controls</h2>
      <div class="control-block">
        <label for="trialSelect">Held-Out Test Trial (sub-08)</label>
        <select id="trialSelect" onchange="onTrialChange()"></select>
        <div class="note" id="rankBadge" style="margin-top:6px;"></div>
      </div>

      <div class="control-block">
        <label for="cfgSlider">CFG Guidance Scale w_sd: <span id="cfgVal">7.0</span></label>
        <input id="cfgSlider" type="range" min="0" max="3" step="1" value="3" oninput="render()" />
        <div class="note" id="cfgNote">Swept in Phase 7 Val-50: 1.5, 3.0, 5.0, 7.0 (locked)</div>
        <div id="cfgChart" class="svg-chart"></div>
      </div>

      <div class="control-block">
        <label for="repSlider">Repetitions Averaged k: <span id="repVal">80</span></label>
        <input id="repSlider" type="range" min="0" max="3" step="1" value="3" oninput="render()" />
        <div class="note" id="repNote">Stops: 1 / 4 / 16 / 80 (images precomputed for k=4 and k=80)</div>
        <div id="repChart" class="svg-chart"></div>
      </div>

      <div class="control-block" style="border-bottom:none;">
        <label>Pipeline Pathway Toggle</label>
        <div style="display:grid; grid-template-columns:1fr; gap:6px;">
          <button class="btn active" id="pw_dual" onclick="setPathway('dual')">Dual-Pathway SDEdit (t=0.85)</button>
          <button class="btn" id="pw_locked" onclick="setPathway('locked')">Semantic Prior Only (t=1.00)</button>
          <button class="btn" id="pw_no_prior" onclick="setPathway('no_prior')">No-Prior Brain-CLIP</button>
          <button class="btn" id="pw_layout" onclick="setPathway('layout_vae')">Early Layout VAE (50-250 ms)</button>
        </div>
        <div class="note" id="pwCaption" style="margin-top:6px;"></div>
      </div>
    </div>

    <!-- Centre Column: GT | Layout VAE | Reconstruction -->
    <div class="panel">
      <h2>Reconstruction Comparison (Unseen Test Split)</h2>
      <div class="center-imgs">
        <div>
          <img id="imgGT" alt="Ground Truth" />
          <div class="img-label">Ground Truth Photo</div>
          <div class="note" id="lblGT"></div>
        </div>
        <div>
          <img id="imgLayout" alt="Early Layout VAE" />
          <div class="img-label">VAE-Only (Early 50-250 ms)</div>
          <div class="note">Structure guide only</div>
        </div>
        <div>
          <img id="imgRecon" alt="Our Reconstruction" />
          <div class="img-label" id="lblReconTitle">Our Reconstruction</div>
          <div class="note" id="lblReconSub"></div>
        </div>
      </div>

      <div style="margin-top:14px;">
        <h2>8-Seed Generator Variance &amp; Sample Progression</h2>
        <div class="seeds-strip">
          <div><img id="seed0" /><div class="note">Seed 1</div></div>
          <div><img id="seed1" /><div class="note">Seed 2</div></div>
          <div><img id="seed2" /><div class="note">Seed 3</div></div>
          <div><img id="seed3" /><div class="note">Seed 4</div></div>
          <div><img id="imgHeatmap" /><div class="note"><b>Pixel Std Map</b></div></div>
        </div>
      </div>
    </div>

    <!-- Right Column: Top-5 Retrieval + Reliability -->
    <div class="panel">
      <h2>Reliability &amp; Uncertainty</h2>
      <div id="relBadge" class="badge badge-high"></div>
      <div id="metricReadout" class="note" style="margin-bottom:10px;"></div>

      <h2>Top-5 Retrieved Concepts (200-Way, <span id="retKLabel">k=80</span>)</h2>
      <div id="top5List"></div>

      <div style="margin-top:12px;">
        <h2>Nearest Training Photo (14,540 imgs)</h2>
        <div style="display:flex; gap:10px; align-items:center;">
          <img id="imgNN" style="width:96px; height:96px; border:1px solid #CCCCCC;" />
          <div class="note" id="lblNN"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Bottom Row: Posterior ERP & 170 ms Topomap -->
  <div class="bottom-grid">
    <div class="panel">
      <h2>Posterior ERP Waveform (O1, Oz, O2, PO7, PO8; Early #009E73 / Late #CC79A7 Shaded)</h2>
      <img id="imgERP" alt="Posterior ERP" />
    </div>
    <div class="panel" style="text-align:center;">
      <h2>170 ms Scalp Topomap</h2>
      <img id="imgTopo" alt="170 ms Topomap" style="max-width:250px;" />
    </div>
  </div>

  <!-- Honesty & BAG Drawer -->
  <div id="honestyDrawer" class="modal-panel">
    <h2>Honesty Controls &amp; Brain-Attributable Gain (BAG)</h2>
    <div class="note" style="margin-bottom:10px;">
      <b>BAG(M) = (M_real - M_shuffled) / (M_oracle - M_shuffled)</b> — 0 = the generator made it up, 1 = as good as the true image embedding (locked test N=200).
    </div>
    <div class="cols-4">
      <div><img id="honReal" /><div class="img-label" style="color:#0072B2;">Real EEG (ours)</div></div>
      <div><img id="honShuf" /><div class="img-label" style="color:#999999;">Shuffled EEG</div></div>
      <div><img id="honNoise" /><div class="img-label" style="color:#E69F00;">Variance-Matched Noise</div></div>
      <div><img id="honOracle" /><div class="img-label">Oracle CLIP (Upper Bound)</div></div>
    </div>
    <div style="margin-top:14px;" id="bagBars"></div>
  </div>

  <!-- 12-Step Walkthrough Drawer -->
  <div id="walkDrawer" class="modal-panel">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <h2 id="walkTitle" style="border:none; margin:0;">Show the Whole Project (12 Steps)</h2>
      <div style="display:flex; gap:8px;">
        <button class="btn" onclick="walkStep(-1)">Prev</button>
        <button class="btn" id="btnAutoPlay" onclick="toggleAutoPlay()">Auto-Play (4s)</button>
        <button class="btn" onclick="walkStep(1)">Next</button>
      </div>
    </div>
    <div id="walkBody" style="margin-top:12px;"></div>
  </div>

<script>
const DATA = {payload_json};
const CFG_VALS = [1.5, 3.0, 5.0, 7.0];
const REP_VALS = [1, 4, 16, 80];
const PW_CAPTIONS = {{
  dual: "Early EEG (50-250 ms) sets layout via SDEdit (t_init=0.85) + Late Brain-CLIP sets meaning.",
  locked: "Late Brain-CLIP (0-600 ms [40:160]) + Flow Prior guides SD 1.5 from pure noise (t_init=1.00).",
  no_prior: "Raw unit Brain-CLIP vector without Flow Prior (norm collapse hurts IP-Adapter fidelity).",
  layout_vae: "Early posterior Ridge/MLP PCA-256 layout decode only (no semantic IP-Adapter)."
}};

let activePathway = "dual";
let activeStep = 0;
let autoTimer = null;

function init() {{
  const sel = document.getElementById("trialSelect");
  DATA.trials.forEach((tr, i) => {{
    const opt = document.createElement("option");
    opt.value = i;
    const hitTag = tr.rank_200_k80 === 1 ? "HIT #1" : (tr.rank_200_k80 <= 5 ? "Top-5 #" + tr.rank_200_k80 : "Miss #" + tr.rank_200_k80);
    opt.textContent = `[${{String(tr.test_idx).padStart(3, "0")}}] ${{tr.label}} — ${{hitTag}} (${{tr.reliability_tier}})`;
    sel.appendChild(opt);
  }});
  renderBagBars();
  render();
}}

function setPathway(pw) {{
  activePathway = pw;
  ["dual", "locked", "no_prior", "layout_vae"].forEach(k => {{
    const el = document.getElementById(k === "layout_vae" ? "pw_layout" : "pw_" + k);
    if (el) el.classList.toggle("active", k === pw);
  }});
  render();
}}

function toggleDrawer(id) {{
  const el = document.getElementById(id);
  el.classList.toggle("open");
}}

function onTrialChange() {{
  render();
  if (document.getElementById("walkDrawer").classList.contains("open")) renderWalk();
}}

function drawCfgSvg(activeW, hasCfg) {{
  const pts = DATA.val_cfg_curve;
  const W = 280, H = 105;
  let path = "";
  pts.forEach((p, idx) => {{
    const x = 34 + (idx / 3) * (W - 54);
    const y = H - 22 - ((p.vitl14_2way - 73) / 8) * (H - 36);
    path += (idx === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1);
  }});
  let dots = pts.map((p, idx) => {{
    const x = 34 + (idx / 3) * (W - 54);
    const y = H - 22 - ((p.vitl14_2way - 73) / 8) * (H - 36);
    const isAct = hasCfg ? (Math.abs(p.w_sd - activeW) < 0.1) : (p.w_sd === 7.0);
    return `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{isAct ? 6 : 3.5}}" fill="${{isAct ? '#D55E00' : '#0072B2'}}" /><text x="${{x.toFixed(1)}}" y="${{H - 5}}" font-size="10" text-anchor="middle">${{p.w_sd}}</text>`;
  }}).join("");
  document.getElementById("cfgChart").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="105"><text x="6" y="13" font-size="10" fill="#444">Val ViT-L 2-way (%)</text><path d="${{path}}" fill="none" stroke="#0072B2" stroke-width="2" />${{dots}}</svg>`;
}}

function drawRepSvg(activeK) {{
  const pts = DATA.test_k_curve;
  const W = 280, H = 105;
  const chanceY = H - 22 - (0.5 / 48) * (H - 36);
  let path = "";
  pts.forEach((p, idx) => {{
    const x = 34 + (idx / 3) * (W - 54);
    const y = H - 22 - (p.top1 / 48) * (H - 36);
    path += (idx === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1);
  }});
  let dots = pts.map((p, idx) => {{
    const x = 34 + (idx / 3) * (W - 54);
    const y = H - 22 - (p.top1 / 48) * (H - 36);
    const isAct = p.k === activeK;
    return `<circle cx="${{x.toFixed(1)}}" cy="${{y.toFixed(1)}}" r="${{isAct ? 6 : 3.5}}" fill="${{isAct ? '#D55E00' : '#0072B2'}}" /><text x="${{x.toFixed(1)}}" y="${{H - 5}}" font-size="10" text-anchor="middle">k=${{p.k}}</text>`;
  }}).join("");
  document.getElementById("repChart").innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" width="100%" height="105"><text x="6" y="13" font-size="10" fill="#444">Test 200-way Top-1 (%)</text><line x1="30" y1="${{chanceY.toFixed(1)}}" x2="${{W-10}}" y2="${{chanceY.toFixed(1)}}" stroke="#999" stroke-dasharray="3,3" /><path d="${{path}}" fill="none" stroke="#0072B2" stroke-width="2" />${{dots}}</svg>`;
}}

function renderBagBars() {{
  let html = "";
  Object.entries(DATA.dataset_bag).forEach(([name, val]) => {{
    const pct = Math.min(100, Math.max(0, val * 100));
    html += `<div class="bag-row"><div class="bag-lbl">${{name}}</div><div class="bar-bg"><div class="bar-fill" style="width:${{pct.toFixed(1)}}%;"></div></div><div style="width:60px; text-align:right; font-weight:bold;">${{val.toFixed(3)}}</div></div>`;
  }});
  document.getElementById("bagBars").innerHTML = html;
}}

function render() {{
  const ti = parseInt(document.getElementById("trialSelect").value, 10) || 0;
  const tr = DATA.trials[ti];
  const cfgIdx = parseInt(document.getElementById("cfgSlider").value, 10);
  const repIdx = parseInt(document.getElementById("repSlider").value, 10);
  const wVal = CFG_VALS[cfgIdx];
  const kVal = REP_VALS[repIdx];

  document.getElementById("cfgVal").textContent = wVal.toFixed(1);
  document.getElementById("repVal").textContent = kVal;
  document.getElementById("retKLabel").textContent = "k=" + kVal;
  document.getElementById("pwCaption").textContent = PW_CAPTIONS[activePathway];
  document.getElementById("rankBadge").innerHTML = `200-Way Test Rank (k=80): <b>#${{tr.rank_200_k80}} / 200</b>`;
  document.getElementById("trialStats").textContent = `Trial #${{tr.test_idx}} (${{tr.label}}) | ViT-L 2-way: ${{tr.metrics_trial.sem_vitl_2way.toFixed(1)}}%`;

  document.getElementById("imgGT").src = tr.imgs.gt;
  document.getElementById("lblGT").textContent = tr.label;
  document.getElementById("imgLayout").src = tr.imgs.layout_vae;

  let reconSrc = tr.imgs[activePathway];
  let reconNote = "k=80 locked";
  if (activePathway === "locked") {{
    if (kVal === 4) {{
      reconSrc = tr.imgs.matched_k4;
      reconNote = "Matched k=4 reconstruction (w=7.0)";
    }} else if (tr.has_cfg_slider && tr.imgs.cfg) {{
      reconSrc = tr.imgs.cfg[wVal.toFixed(1)];
      reconNote = `Semantic Prior w_sd=${{wVal.toFixed(1)}}`;
    }} else if (wVal !== 7.0) {{
      reconNote = "CFG slider cached on 16 subset trials (showing w=7.0)";
    }}
  }}
  document.getElementById("imgRecon").src = reconSrc;
  document.getElementById("lblReconSub").textContent = reconNote;

  for (let i = 0; i < 4; i++) document.getElementById("seed" + i).src = tr.imgs.seeds[i];
  document.getElementById("imgHeatmap").src = tr.imgs.heatmap;

  const badge = document.getElementById("relBadge");
  badge.textContent = tr.reliability_tier;
  badge.className = "badge " + (tr.reliability_tier.startsWith("High") ? "badge-high" : (tr.reliability_tier.startsWith("Mod") ? "badge-mod" : "badge-low"));
  document.getElementById("metricReadout").innerHTML = `8-seed u_img: <b>${{tr.u_img.toFixed(3)}}</b> | u_flow: <b>${{tr.u_flow.toFixed(3)}}</b> | SNR: <b>${{tr.snr_splithalf.toFixed(3)}}</b> | PixCorr64: <b>${{tr.pixcorr64.toFixed(3)}}</b>`;

  const top5 = tr.top5_concepts_by_k["k" + kVal] || [];
  let tHtml = "";
  top5.forEach((row, r_i) => {{
    const isGt = row.concept === tr.concept;
    const pct = Math.min(100, Math.max(8, row.score * 320));
    const th = DATA.thumbs[row.concept] || "";
    const lbl = row.concept.includes("_") ? row.concept.split("_").slice(1).join(" ") : row.concept;
    tHtml += `<div class="ret-row ${{isGt ? 'gt' : ''}}"><img src="${{th}}" /><div style="flex:1;"><div style="font-weight:bold;">#${{r_i+1}} ${{lbl}} (${{row.score.toFixed(3)}})</div><div class="bar-bg"><div class="bar-fill" style="width:${{pct.toFixed(0)}}%; background:${{isGt ? '#009E73' : '#0072B2'}};"></div></div></div></div>`;
  }});
  document.getElementById("top5List").innerHTML = tHtml;

  document.getElementById("imgNN").src = tr.imgs.nearest_train;
  document.getElementById("lblNN").innerHTML = `<b>${{tr.nn_train_concept}}</b><br/>ViT-L cos=${{tr.nearest_train_cos.toFixed(3)}}<br/>PixCorr64=${{tr.nn_train_pixcorr.toFixed(3)}}`;

  document.getElementById("imgERP").src = tr.imgs.erp;
  document.getElementById("imgTopo").src = tr.imgs.topo;

  document.getElementById("honReal").src = tr.imgs.dual;
  document.getElementById("honShuf").src = tr.imgs.shuffled;
  document.getElementById("honNoise").src = tr.imgs.noise;
  document.getElementById("honOracle").src = tr.imgs.oracle;

  drawCfgSvg(wVal, tr.has_cfg_slider);
  drawRepSvg(kVal);
  if (document.getElementById("walkDrawer").classList.contains("open")) renderWalk();
}}

function getSteps(tr) {{
  return [
    {{ t: "1. Stimulus Shown", cap: "The viewer saw this unseen THINGS test photo for 100 ms in RSVP.", imgs: [tr.imgs.gt] }},
    {{ t: "2. Raw Single-Trial EEG (3 Occipital Ch)", cap: "Clean single-trial MVNN amplitude across O1, Oz, PO8 before multi-trial averaging.", imgs: [tr.imgs.raw_3ch] }},
    {{ t: "3. Grand ERP & 170 ms Topomap", cap: "Averaging k=80 trials isolates P100/N170 visual components over occipital cortex.", imgs: [tr.imgs.erp, tr.imgs.topo] }},
    {{ t: "4. Dual Time Windows", cap: "Early window (50-250 ms) feeds Layout MLP; Brain-CLIP encodes full post-stim 0-600 ms.", imgs: [DATA.shared.early_late_fig] }},
    {{ t: "5. Brain-CLIP Top-5 Retrieval", cap: `Test rank for '${{tr.label}}' is #${{tr.rank_200_k80}} / 200 (chance = 0.5%).`, imgs: [tr.imgs.erp] }},
    {{ t: "6. Flow Prior Norm & Rank Restoration", cap: "15-step Rectified Flow lifts unit vectors back onto OpenCLIP ViT-H/14 target norm (~22.2).", imgs: [DATA.shared.flow_prior_fig] }},
    {{ t: "7. Early Layout Latent Preview", cap: "PCA-256 layout decoder reconstructs coarse low-frequency spatial layout for SDEdit.", imgs: [tr.imgs.layout_vae] }},
    {{ t: "8. Diffusion Sampling Across 4 Seeds", cap: "Frozen SD 1.5 + IP-Adapter turns the flow vector + layout init into coherent images.", imgs: tr.imgs.seeds }},
    {{ t: "9. Final Dual vs Semantic vs Ground Truth", cap: "Combining early layout (t_init=0.85) with late flow prior improves spatial alignment.", imgs: [tr.imgs.gt, tr.imgs.layout_vae, tr.imgs.dual] }},
    {{ t: "10. 8-Seed Uncertainty Heatmap", cap: `Pixel std across 8 diffusion seeds (u_img=${{tr.u_img.toFixed(3)}}) exposes generator guesswork.`, imgs: [tr.imgs.dual, tr.imgs.heatmap] }},
    {{ t: "11. Honesty Attribution Check", cap: "Shuffled and noise EEG drop to chance; BAG scores verify genuine brain causality.", imgs: [DATA.shared.bag_summary_fig] }},
    {{ t: "12. Nearest Training Neighbour (No Copying)", cap: `Closest training photo ('${{tr.nn_train_concept}}', PixCorr=${{tr.nn_train_pixcorr.toFixed(3)}}) confirms generalization.`, imgs: [tr.imgs.gt, tr.imgs.dual, tr.imgs.nearest_train] }}
  ];
}}

function renderWalk() {{
  const ti = parseInt(document.getElementById("trialSelect").value, 10) || 0;
  const tr = DATA.trials[ti];
  const steps = getSteps(tr);
  const st = steps[activeStep];
  document.getElementById("walkTitle").textContent = `Show the Whole Project — Step ${{activeStep + 1}} / 12`;
  const imgHtml = st.imgs.map(s => `<img src="${{s}}" style="max-height:250px; max-width:100%; border:1px solid #CCC;" />`).join("");
  document.getElementById("walkBody").innerHTML = `<div style="font-size:16px; font-weight:bold; color:#0072B2;">${{st.t}}</div><div style="margin:6px 0 12px 0;">${{st.cap}}</div><div style="display:flex; flex-wrap:wrap; gap:12px; justify-content:center;">${{imgHtml}}</div>`;
}}

function walkStep(delta) {{
  activeStep = (activeStep + delta + 12) % 12;
  renderWalk();
}}

function toggleAutoPlay() {{
  const btn = document.getElementById("btnAutoPlay");
  if (autoTimer) {{
    clearInterval(autoTimer);
    autoTimer = null;
    btn.textContent = "Auto-Play (4s)";
  }} else {{
    autoTimer = setInterval(() => walkStep(1), 4000);
    btn.textContent = "Stop Auto-Play";
  }}
}}

init();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def build_game_html(bundle: Dict[str, Any], out_html: Path) -> None:
    """Compile self-contained 5-round 'Can you read a brain?' game HTML."""
    rounds_json = json.dumps(bundle["game_rounds"], separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>NeuroAlign-LDM — Can You Read a Brain? (5-Round Challenge)</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px 26px; background: #FFFFFF; color: #1A1A1A; font-family: Arial, Helvetica, sans-serif; font-size: 14px; }}
  h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0072B2; padding-bottom: 10px; margin-bottom: 16px; }}
  .scorebox {{ display: flex; gap: 16px; font-size: 16px; font-weight: bold; }}
  .main-grid {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 18px; align-items: start; }}
  .card {{ border: 1px solid #CCCCCC; padding: 14px; background: #FFFFFF; }}
  .options-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .opt-btn {{
    border: 2px solid #CCCCCC; background: #FAFAFA; padding: 10px; cursor: pointer; text-align: center; font-size: 14px; font-weight: bold;
  }}
  .opt-btn:hover {{ border-color: #0072B2; }}
  .opt-btn.selected {{ border-color: #0072B2; background: #EBF5FB; }}
  .opt-btn.correct {{ border-color: #009E73; background: #E8F8F5; }}
  .opt-btn.wrong {{ border-color: #D55E00; background: #FDEDEC; }}
  .opt-btn img {{ width: 100%; max-width: 170px; height: 150px; object-fit: cover; display: block; margin: 0 auto 6px auto; border: 1px solid #DDDDDD; }}
  .btn {{ border: 1px solid #0072B2; background: #0072B2; color: #FFFFFF; padding: 10px 18px; font-size: 14px; font-weight: bold; cursor: pointer; margin-top: 12px; }}
  .btn:disabled {{ background: #CCCCCC; border-color: #CCCCCC; cursor: default; }}
  .reveal-box {{ margin-top: 14px; border: 2px solid #009E73; padding: 12px; display: none; }}
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>Can You Read a Brain? (THINGS-EEG2 Held-Out Test, sub-08)</h1>
      <div style="color:#444;">Each round shows one unseen test trial's EEG + 4 choices (GT + closest CLIP neighbour + 2 random). Includes at least 1 honest model miss.</div>
    </div>
    <div class="scorebox">
      <div style="color:#0072B2;">Audience: <span id="audScore">0</span> / <span id="doneCount">0</span></div>
      <div style="color:#009E73;">NeuroAlign: <span id="modScore">0</span> / <span id="doneCount2">0</span></div>
    </div>
  </div>

  <div class="main-grid">
    <div class="card">
      <h2 id="roundTitle" style="margin-top:0;">Round 1 of 5</h2>
      <img id="gErp" style="width:100%; border:1px solid #CCCCCC;" alt="ERP trace" />
      <div style="display:flex; align-items:center; gap:14px; margin-top:10px;">
        <img id="gTopo" style="width:150px; border:1px solid #CCCCCC;" alt="170 ms Topomap" />
        <div>
          <b>Clues to read the ERP:</b><br/>
          &bull; Green (50-250 ms): early coarse layout.<br/>
          &bull; Purple (150-350 ms): object meaning / N170 peak.<br/>
          &bull; Occipital hot/cool poles mark visual cortex drive.
        </div>
      </div>
    </div>

    <div class="card">
      <h2 style="margin-top:0;">Which Photo Did the Person See? (Pick A, B, C, or D)</h2>
      <div id="optGrid" class="options-grid"></div>
      <div style="display:flex; gap:10px;">
        <button class="btn" id="btnReveal" disabled onclick="revealRound()">Reveal Answer</button>
        <button class="btn" id="btnNext" style="display:none; background:#009E73; border-color:#009E73;" onclick="nextRound()">Next Round</button>
      </div>
      <div id="revealBox" class="reveal-box">
        <div style="display:flex; gap:14px; align-items:center;">
          <img id="gRecon" style="width:170px; height:170px; border:1px solid #CCC;" alt="NeuroAlign reconstruction" />
          <div id="revealText"></div>
        </div>
      </div>
    </div>
  </div>

<script>
const ROUNDS = {rounds_json};
const LETTERS = ["A", "B", "C", "D"];
let idx = 0, picked = null, audScore = 0, modScore = 0, revealed = false;

function renderRound() {{
  const r = ROUNDS[idx];
  picked = null; revealed = false;
  document.getElementById("roundTitle").textContent = `Round ${{r.round_num}} of ${{ROUNDS.length}} (Unseen Test Trial #${{r.trial_idx}})`;
  document.getElementById("gErp").src = r.erp_b64;
  document.getElementById("gTopo").src = r.topo_b64;
  document.getElementById("revealBox").style.display = "none";
  document.getElementById("btnReveal").disabled = true;
  document.getElementById("btnNext").style.display = "none";

  let html = "";
  r.options.forEach((o, i) => {{
    html += `<button class="opt-btn" id="opt_${{i}}" onclick="selectOpt(${{i}})"><img src="${{o.thumb_b64}}" /><div>${{LETTERS[i]}}. ${{o.label}}</div></button>`;
  }});
  document.getElementById("optGrid").innerHTML = html;
}}

function selectOpt(i) {{
  if (revealed) return;
  picked = i;
  for (let j = 0; j < 4; j++) document.getElementById("opt_" + j).classList.toggle("selected", j === i);
  document.getElementById("btnReveal").disabled = false;
}}

function revealRound() {{
  if (revealed || picked === null) return;
  revealed = true;
  const r = ROUNDS[idx];
  const userRight = r.options[picked].is_gt;
  if (userRight) audScore += 1;
  if (r.model_top_is_gt) modScore += 1;

  r.options.forEach((o, j) => {{
    const el = document.getElementById("opt_" + j);
    if (o.is_gt) el.classList.add("correct");
    else if (j === picked) el.classList.add("wrong");
  }});

  document.getElementById("audScore").textContent = audScore;
  document.getElementById("modScore").textContent = modScore;
  document.getElementById("doneCount").textContent = idx + 1;
  document.getElementById("doneCount2").textContent = idx + 1;

  const rankHtml = r.model_ranking.map((m, mi) => `#${{mi+1}} ${{m.label}} (${{m.score.toFixed(3)}})${{m.is_gt ? " &larr; GT" : ""}}`).join("<br/>");
  const modNote = r.model_top_is_gt ? "<b style='color:#009E73;'>Model top choice: HIT</b>" : "<b style='color:#D55E00;'>Honest Model Miss</b> (closest visual/semantic neighbour scored higher)";
  document.getElementById("gRecon").src = r.recon_b64;
  document.getElementById("revealText").innerHTML = `<div style="font-size:16px; font-weight:bold;">True Photo: ${{r.gt_label}} (Full 200-way rank: #${{r.rank_200_k80}})</div><div style="margin:6px 0;">${{modNote}}</div><div style="font-size:13px;"><b>Brain-CLIP Ranking of the 4 Choices:</b><br/>${{rankHtml}}</div>`;
  document.getElementById("revealBox").style.display = "block";
  document.getElementById("btnNext").style.display = idx < ROUNDS.length - 1 ? "inline-block" : "none";
}}

function nextRound() {{
  if (idx < ROUNDS.length - 1) {{
    idx += 1;
    renderRound();
  }}
}}

renderRound();
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    bundle = json.loads((VALLI_DEMO_DIR / "precomputed" / "bundle_index.json").read_text(encoding="utf-8"))
    thumbs = json.loads((VALLI_DEMO_DIR / "precomputed" / "concept_thumbs.json").read_text(encoding="utf-8"))

    panel_out = VALLI_DEMO_DIR / "demo_panel.html"
    game_out = VALLI_DEMO_DIR / "game.html"
    build_demo_panel_html(bundle, thumbs, panel_out)
    build_game_html(bundle, game_out)

    sha = hashlib.sha256((PATHS.processed / "sub-08" / "test_eeg.npy").read_bytes()).hexdigest()
    assert sha == EXPECTED_TEST_SHA256, f"test_eeg SHA256 changed: {sha}"
    print(f"Built {panel_out} ({panel_out.stat().st_size / 1e6:.2f} MB)")
    print(f"Built {game_out} ({game_out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
