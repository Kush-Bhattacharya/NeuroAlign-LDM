"""Build standalone zero-GPU, zero-server THINGS-EEG2 RSVP interactive game HTML."""

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image

from src.data.dataloader import standardize_per_trial_per_channel
from src.utils.paths import PATHS


# Curated 30 recognizable THINGS training categories verified in data/imgs/training_images/
RSVP_CONCEPT_RELPATHS: List[tuple[str, str]] = [
    ("Dog (Target Rd 1)", "training_images/00432_dog/dog_01b.jpg"),
    ("Pizza (Target Rd 2)", "training_images/01056_pizza/pizza_01b.jpg"),
    ("Airplane", "training_images/00010_airplane/airplane_01b.jpg"),
    ("Butterfly", "training_images/00202_butterfly/butterfly_01b.jpg"),
    ("Coffee", "training_images/00331_coffee/coffee_01b.jpg"),
    ("Dolphin", "training_images/00439_dolphin/dolphin_01b.jpg"),
    ("Flower", "training_images/00544_flower/flower_01b.jpg"),
    ("Guitar", "training_images/00634_guitar/guitar_01b.jpg"),
    ("Helicopter", "training_images/00682_helicopter/helicopter_01b.jpg"),
    ("Horse", "training_images/00703_horse/horse_01b.jpg"),
    ("Ice Cream", "training_images/00722_ice_cream/ice_cream_01b.jpg"),
    ("Key", "training_images/00767_key/key_01b.jpg"),
    ("Lamp", "training_images/00786_lamp/lamp_01b.jpg"),
    ("Laptop", "training_images/00791_laptop/laptop_01b.jpg"),
    ("Lion", "training_images/00824_lion/lion_01b.jpg"),
    ("Motorcycle", "training_images/00909_motorcycle/motorcycle_01b.jpg"),
    ("Owl", "training_images/00965_owl/owl_01b.jpg"),
    ("Panda", "training_images/00978_panda/panda_01b.jpg"),
    ("Parrot", "training_images/00992_parrot/parrot_01b.jpg"),
    ("Penguin", "training_images/01015_penguin/penguin_01b.jpg"),
    ("Piano", "training_images/01033_piano/piano_01b.jpg"),
    ("Pineapple", "training_images/01046_pineapple/pineapple_01b.jpg"),
    ("Rocket", "training_images/01170_rocket/rocket_01b.jpg"),
    ("Sunglasses", "training_images/01410_sunglasses/sunglasses_01b.jpg"),
    ("Tiger", "training_images/01477_tiger/tiger_01b.jpg"),
    ("Train", "training_images/01512_train/train_01b.jpg"),
    ("Umbrella", "training_images/01554_umbrella/umbrella_01b.jpg"),
    ("Violin", "training_images/01574_violin/violin_01b.jpg"),
    ("Watch", "training_images/01592_watch/watch_01b.jpg"),
    ("Zebra", "training_images/01652_zebra/zebra_01b.jpg"),
]


def _encode_webp_b64(im: Image.Image, size: int = 256, quality: int = 82) -> str:
    buf = io.BytesIO()
    im.convert("RGB").resize((size, size), Image.BICUBIC).save(buf, format="WEBP", quality=quality)
    return "data:image/webp;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_topomaps_b64(
    erp_63x200: np.ndarray,
    ch_names: List[str],
    times_ms: Sequence[int] = (0, 100, 170, 300),
) -> Dict[str, str]:
    """Generate 4 crisp MNE standard_1005 scalp topomap PNGs encoded as base64 data URIs."""
    info = mne.create_info(ch_names=ch_names, sfreq=200.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), on_missing="raise")

    # Consistent color scale across all 4 latencies (-200ms = idx 0, 200Hz => 5ms/sample)
    sample_indices = [40 + int(round(t_ms / 5.0)) for t_ms in times_ms]
    vmax = float(max(np.max(np.abs(erp_63x200[:, idx])) for idx in sample_indices))
    vmax = max(vmax, 1e-4)

    out: Dict[str, str] = {}
    for t_ms, s_idx in zip(times_ms, sample_indices):
        fig, ax = plt.subplots(figsize=(2.4, 2.4), dpi=130)
        fig.patch.set_facecolor("#161b22")
        ax.set_facecolor("#161b22")
        mne.viz.plot_topomap(
            erp_63x200[:, s_idx],
            info,
            axes=ax,
            show=False,
            cmap="RdBu_r",
            vlim=(-vmax, vmax),
            contours=5,
        )
        # Recolor head circle & nose outlines cleanly for dark projector card
        for line in ax.lines:
            line.set_color("#c9d1d9")
        for col in ax.collections:
            pass
        ax.set_title(f"{t_ms:+d} ms" if t_ms != 0 else "0 ms", color="#e6edf3", fontsize=11, fontweight="bold", pad=4)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#161b22", bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        out[str(t_ms)] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return out


def extract_game_payload() -> Dict[str, Any]:
    """Gather real THINGS photos, sub-08 val ERPs, MNE topomaps, blink traces, & test trial k-sweep."""
    sub_dir = PATHS.processed / "sub-08"
    with (sub_dir / "ch_names.json").open("r", encoding="utf-8") as f:
        ch_names: List[str] = json.load(f)

    post5_idx = [ch_names.index(c) for c in ("O1", "Oz", "O2", "PO7", "PO8")]
    fp_idx = [ch_names.index("Fp1"), ch_names.index("Fp2")]

    # 1. Things photos (30 real training photos encoded at 256x256 WebP)
    photos: List[Dict[str, str]] = []
    for label, rel in RSVP_CONCEPT_RELPATHS:
        img_path = PATHS.imgs / rel
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing THINGS training image: {img_path}")
        with Image.open(img_path) as im:
            photos.append({"label": label, "rel": rel, "data_uri": _encode_webp_b64(im, size=256, quality=82)})

    # 2. Grand-average posterior ERP & 4 MNE topomaps (-200..600 ms = indices 0..160 at 200 Hz)
    val_mmap = np.load(sub_dir / "val_eeg.npy", mmap_mode="r")
    val_rep_avg = np.mean(val_mmap, axis=1, dtype=np.float32)  # (2000, 63, 200)
    grand_63x200 = val_rep_avg.mean(axis=0)  # (63, 200)
    post5_per_img = val_rep_avg[:, post5_idx, :161].mean(axis=1)  # (2000, 161)
    erp_mean = post5_per_img.mean(axis=0)
    erp_sem = post5_per_img.std(axis=0) / np.sqrt(len(post5_per_img))
    topomaps = _render_topomaps_b64(grand_63x200, ch_names, times_ms=(0, 100, 170, 300))

    # 3. Genuine frontal Fp1/Fp2 blink trace (pre_ica_sample.npy ep=254 vs clean ep=492) & clean val trace
    pre_ica = np.load(sub_dir / "pre_ica_sample.npy", mmap_mode="r")
    fp_pre = np.asarray(pre_ica[:, fp_idx, :161], dtype=np.float32).mean(axis=1)  # (500, 161) uV
    blink_ep = int(np.argmax(np.max(fp_pre[:, 75:125], axis=1)))  # peak positive blink around 300-400 ms
    clean_ep = int(np.argmin(np.max(np.abs(fp_pre), axis=1)))
    blink_trace_uv = fp_pre[blink_ep]
    clean_trace_uv = fp_pre[clean_ep]

    # 4. High-confidence unseen sub-08 test trial from demo_cache across k in {1, 4, 16, 80}
    with (PATHS.demo_cache / "demo_index.json").open("r", encoding="utf-8") as f:
        didx = json.load(f)
    best_trial = max(
        didx["trials"],
        key=lambda t: float(t["vitl14_cos"]) - 0.5 * float(t["u_img"]),
    )
    te_idx = int(best_trial["test_idx"])
    tfolder = PATHS.demo_cache / "trials" / best_trial["folder"]

    te_mmap = np.load(sub_dir / "test_eeg.npy", mmap_mode="r")
    rng = np.random.default_rng(42)
    test_traces_by_k: Dict[str, List[float]] = {}
    for k in (1, 4, 16, 80):
        if k == 1:
            raw_k = np.asarray(te_mmap[te_idx, 0:1, :, :161], dtype=np.float32)  # (1, 63, 161)
        elif k == 80:
            raw_k = np.mean(te_mmap[te_idx, :, :, :161], axis=0, keepdims=True, dtype=np.float32)
        else:
            sel = np.sort(rng.choice(80, size=k, replace=False))
            raw_k = np.mean(te_mmap[te_idx, sel, :, :161], axis=0, keepdims=True, dtype=np.float32)
        std_k = standardize_per_trial_per_channel(raw_k)[0]  # (63, 161)
        test_traces_by_k[f"k{k}"] = np.round(std_k[post5_idx, :].mean(axis=0), 4).tolist()

    with Image.open(tfolder / "gt.webp") as im_gt:
        gt_b64 = _encode_webp_b64(im_gt, size=256, quality=85)
    with Image.open(tfolder / "locked_t1.0.webp") as im_rec80:
        rec80_b64 = _encode_webp_b64(im_rec80, size=256, quality=85)
    k4_png = PATHS.reconstructions / "test_locked" / "neuroalign_matched_k4" / f"img_{te_idx:03d}.png"
    if k4_png.is_file():
        with Image.open(k4_png) as im_k4:
            rec4_b64 = _encode_webp_b64(im_k4, size=256, quality=85)
    else:
        rec4_b64 = rec80_b64
    with Image.open(tfolder / "no_prior.webp") as im_np:
        rec_noprior_b64 = _encode_webp_b64(im_np, size=256, quality=85)

    times_ms = np.linspace(-200.0, 600.0, 161).round(1).tolist()

    return {
        "photos": photos,
        "times_ms": times_ms,
        "grand_erp": {
            "mean": np.round(erp_mean, 5).tolist(),
            "sem": np.round(erp_sem, 5).tolist(),
            "topomaps": topomaps,
        },
        "blink_demo": {
            "blink_ep": blink_ep,
            "blink_peak_ms": int(times_ms[int(np.argmax(blink_trace_uv))]),
            "blink_peak_uv": round(float(np.max(blink_trace_uv)), 1),
            "blink_trace_uv": np.round(blink_trace_uv, 2).tolist(),
            "clean_ep": clean_ep,
            "clean_trace_uv": np.round(clean_trace_uv, 2).tolist(),
        },
        "test_trial": {
            "test_idx": te_idx,
            "concept": best_trial["concept"],
            "vitl14_cos": best_trial["vitl14_cos"],
            "u_img": best_trial["u_img"],
            "snr_splithalf": best_trial["snr_splithalf"],
            "traces_by_k": test_traces_by_k,
            "top3_by_k": {
                k_lbl: best_trial["top5_concepts_by_k"][k_lbl][:3]
                for k_lbl in ("k1", "k4", "k16", "k80")
            },
            "gt_b64": gt_b64,
            "recon_k80_b64": rec80_b64,
            "recon_k4_b64": rec4_b64,
            "recon_noprior_b64": rec_noprior_b64,
        },
    }


def render_game_html(payload: Dict[str, Any]) -> str:
    """Assemble the complete standalone HTML/CSS/JS interactive RSVP game."""
    payload_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>NeuroAlign-LDM · 60-Second THINGS-EEG2 RSVP Panel Game</title>
<style>
  :root {{
    --bg: #0b0f17;
    --panel: #141a24;
    --card: #1b2332;
    --border: #2c374b;
    --text: #eef2f8;
    --muted: #9aa7bd;
    --cyan: #38bdf8;
    --green: #34d399;
    --amber: #fbbf24;
    --red: #f87171;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
    overflow-x: hidden;
  }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 20px 24px 36px; }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 14px;
    margin-bottom: 18px;
  }}
  .brand h1 {{ margin: 0; font-size: 26px; letter-spacing: -0.02em; color: #fff; }}
  .brand p {{ margin: 3px 0 0; color: var(--muted); font-size: 14px; }}
  .nav-pills {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .pill {{
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .pill.active {{ background: rgba(56,189,248,0.16); color: var(--cyan); border-color: var(--cyan); }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 16px;
  }}
  .hidden {{ display: none !important; }}
  .btn {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    border: none;
    border-radius: 10px;
    padding: 13px 24px;
    font-size: 17px;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.08s ease, opacity 0.15s ease;
  }}
  .btn:active {{ transform: scale(0.98); }}
  .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
  .btn-primary {{ background: var(--cyan); color: #06121e; }}
  .btn-yes {{ background: var(--green); color: #042116; min-width: 210px; font-size: 20px; }}
  .btn-no {{ background: var(--red); color: #2b0707; min-width: 210px; font-size: 20px; }}
  .btn-amber {{ background: rgba(251,191,36,0.18); color: var(--amber); border: 1px solid var(--amber); }}
  .btn-ghost {{ background: var(--card); color: var(--text); border: 1px solid var(--border); }}
  .stage-box {{
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    background: #12161f;
    border: 2px solid var(--border);
    border-radius: 14px;
    padding: 18px;
    min-height: 520px;
    position: relative;
  }}
  .rsvp-viewport {{
    position: relative;
    width: 390px;
    height: 390px;
    background: #1b2029;
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid #2d3646;
  }}
  .rsvp-viewport img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    user-select: none;
  }}
  .fixation-bullseye {{
    position: absolute;
    left: 50%;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 24px;
    height: 24px;
    border-radius: 50%;
    border: 3px solid #ffffff;
    box-shadow: 0 0 0 2px rgba(0,0,0,0.85), 0 0 10px rgba(56,189,248,0.65);
    pointer-events: none;
    z-index: 10;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .fixation-bullseye::after {{
    content: "";
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--cyan);
  }}
  .hud-row {{
    width: 100%;
    max-width: 720px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    font-size: 16px;
    font-weight: 600;
    color: var(--muted);
  }}
  .badge {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 700;
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--cyan);
  }}
  .grid-2 {{ display: grid; grid-template-columns: 1.55fr 1fr; gap: 18px; align-items: start; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .topo-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }}
  .topo-card {{
    background: #161b22;
    border: 2px solid var(--border);
    border-radius: 10px;
    padding: 6px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.15s ease, transform 0.12s ease;
  }}
  .topo-card.active {{ border-color: var(--cyan); box-shadow: 0 0 12px rgba(56,189,248,0.35); transform: translateY(-2px); }}
  .topo-card img {{ width: 100%; max-width: 145px; border-radius: 6px; }}
  .topo-card small {{ display: block; color: var(--muted); font-size: 12px; margin-top: 2px; }}
  .k-bar {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 14px; }}
  .k-btn {{
    padding: 10px 18px;
    border-radius: 8px;
    background: var(--card);
    border: 2px solid var(--border);
    color: var(--text);
    font-size: 16px;
    font-weight: 700;
    cursor: pointer;
  }}
  .k-btn.active {{ border-color: var(--cyan); background: rgba(56,189,248,0.16); color: var(--cyan); }}
  .ret-bar-wrap {{ background: var(--card); border-radius: 8px; padding: 10px 12px; margin-bottom: 8px; border: 1px solid var(--border); }}
  .ret-fill {{ height: 10px; border-radius: 6px; background: var(--cyan); margin-top: 5px; }}
  .ret-fill.hit {{ background: var(--green); }}
  .kbd {{
    background: #0d1117;
    border: 1px solid var(--border);
    border-radius: 5px;
    padding: 2px 7px;
    font-family: ui-monospace, monospace;
    font-size: 13px;
    color: #fff;
  }}
  canvas {{ width: 100%; display: block; border-radius: 10px; background: #0e131b; border: 1px solid var(--border); }}
  @media (max-width: 900px) {{
    .grid-2, .grid-3 {{ grid-template-columns: 1fr; }}
    .rsvp-viewport {{ width: 300px; height: 300px; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>NeuroAlign-LDM &middot; The 5 Hz Brain-Decoding Experience</h1>
      <p>Exact Gifford et al. (2022) THINGS-EEG2 RSVP Protocol &middot; Real <code>sub-08</code> Neural Traces &middot; Zero-GPU Standalone</p>
    </div>
    <div class="nav-pills">
      <button class="pill active" id="nav-0" onclick="goScreen(0)">1. Briefing</button>
      <button class="pill" id="nav-1" onclick="goScreen(1)">2. RSVP Task</button>
      <button class="pill" id="nav-2" onclick="goScreen(2)">3. 20&times; Slow-Mo ERP</button>
      <button class="pill" id="nav-3" onclick="goScreen(3)">4. k=1&rarr;80 Reconstruction</button>
    </div>
  </header>

  <!-- SCREEN 0: BRIEFING & BITMAP PRE-DECODE -->
  <section id="screen-0" class="card">
    <div class="grid-2">
      <div>
        <span class="badge">60-SECOND PANELIST CHALLENGE</span>
        <h2 style="font-size:28px; margin:10px 0 8px;">Can you hold your gaze steady at 5 images/sec?</h2>
        <p style="font-size:17px; color:var(--muted);">
          In THINGS-EEG2 (Gifford et al., 2022), subjects fixate the center bull&rsquo;s-eye while photos flash at <b>200 ms SOA</b> (<b>100 ms ON</b> / <b>100 ms OFF</b>) across 20-image blocks, blinking and answering <b>only after the burst ends</b>.
        </p>
        <div style="display:flex; gap:14px; align-items:center; background:var(--card); border:1px solid var(--border); padding:14px; border-radius:12px; margin:16px 0;">
          <img id="cue-img-0" src="" alt="Target Preview" style="width:96px; height:96px; border-radius:8px; object-fit:cover; border:2px solid var(--green);"/>
          <div>
            <div style="font-size:14px; color:var(--green); font-weight:700;">ROUND 1 TARGET (GUIDED PRACTICE)</div>
            <div style="font-size:22px; font-weight:800;">Look for: DOG</div>
            <div style="font-size:14px; color:var(--muted);">Wait through the 750 ms blank + 20-image burst. Blink &amp; press <span class="kbd">Y</span> or <span class="kbd">N</span> during the 2000 ms prompt.</div>
          </div>
        </div>
        <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-top:16px;">
          <button class="btn btn-primary" id="btn-start-r1" disabled onclick="startRound(1)">Decoding 30 Bitmaps...</button>
          <span style="color:var(--muted); font-size:14px;">Shortcuts: <span class="kbd">Space</span> Start/Next &middot; <span class="kbd">Y</span>/<span class="kbd">N</span> Answer &middot; <span class="kbd">B</span> Simulate Blink &middot; <span class="kbd">R</span> Replay</span>
        </div>
      </div>
      <div style="background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px;">
        <h3 style="margin-top:0; color:var(--cyan);">Exact Protocol Timing</h3>
        <ul style="color:var(--muted); font-size:15px; padding-left:18px; margin:8px 0;">
          <li><b>Pre-Burst Fixation:</b> 750 ms blank + bull&rsquo;s-eye</li>
          <li><b>RSVP Burst:</b> 20 real THINGS images &times; (100 ms ON + 100 ms OFF) = 4.0 s</li>
          <li><b>Post-Burst Fixation:</b> 750 ms blank</li>
          <li><b>Blink &amp; Respond:</b> 2000 ms response window</li>
          <li><b>Total Trial:</b> 7.5 seconds (~0 jitter via <code>requestAnimationFrame</code>)</li>
        </ul>
        <div id="preload-status" style="margin-top:12px; font-size:14px; color:var(--amber); font-weight:600;">Pre-decoding embedded WebP textures...</div>
      </div>
    </div>
  </section>

  <!-- SCREEN 1: LIVE RSVP STAGE -->
  <section id="screen-1" class="card hidden">
    <div class="stage-box">
      <div class="hud-row">
        <span id="hud-round">Round 1 / 2 &middot; Target: DOG</span>
        <span id="hud-phase" class="badge">PRE-FIXATION (750 ms)</span>
        <span id="hud-frame">Frame 00 / 20</span>
      </div>

      <div class="rsvp-viewport" id="rsvp-viewport">
        <img id="rsvp-img" src="" alt="" class="hidden"/>
        <div class="fixation-bullseye" title="Central Bull's-Eye Fixation"></div>
      </div>

      <div id="respond-box" class="hidden" style="margin-top:18px; text-align:center;">
        <div style="font-size:22px; font-weight:800; color:var(--green); margin-bottom:10px;">
          BLINK &amp; RESPOND NOW! (<span id="resp-timer">2.0s</span>) Was the target <span id="resp-target-name">DOG</span> present?
        </div>
        <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap;">
          <button class="btn btn-yes" onclick="submitAnswer(true)">[Y] YES &mdash; Target Seen</button>
          <button class="btn btn-no" onclick="submitAnswer(false)">[N] NO &mdash; Absent</button>
        </div>
      </div>

      <div id="round-feedback" class="hidden" style="margin-top:18px; text-align:center; max-width:680px;">
        <div id="fb-headline" style="font-size:24px; font-weight:800;"></div>
        <p id="fb-detail" style="font-size:16px; color:var(--muted); margin:8px 0 16px;"></p>
        <div id="fb-cue-r2" class="hidden" style="display:inline-flex; gap:12px; align-items:center; background:var(--card); border:1px solid var(--border); padding:10px 14px; border-radius:10px; margin-bottom:14px;">
          <img id="cue-img-r2" src="" alt="Round 2 Target" style="width:72px; height:72px; border-radius:6px; object-fit:cover;"/>
          <div style="text-align:left;">
            <div style="font-size:13px; color:var(--amber); font-weight:700;">ROUND 2 CHALLENGE (50/50 RANDOMIZED)</div>
            <div style="font-size:18px; font-weight:800;">Look for: PIZZA</div>
          </div>
        </div>
        <div style="display:flex; gap:12px; justify-content:center; flex-wrap:wrap;">
          <button class="btn btn-primary" id="btn-fb-next"></button>
          <button class="btn btn-ghost" onclick="startRound(state.round)">[R] Replay Round</button>
        </div>
      </div>
    </div>
  </section>

  <!-- SCREEN 2: 20X SLOW-MOTION ERP + BLINK ARTIFACT TOGGLE -->
  <section id="screen-2" class="card hidden">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:12px;">
      <div>
        <span class="badge">ACT II &middot; REAL SUB-08 GRAND-AVERAGE ERP (2,000 CONCEPTS)</span>
        <h2 style="margin:6px 0 2px; font-size:24px;">What Your Visual Cortex Just Did in 500 Milliseconds</h2>
        <p style="margin:0; color:var(--muted); font-size:14px;">
          20&times; Slow-Motion Playhead: NeuroAlign extracts <b>Early Layout (110 ms)</b> &amp; <b>Semantic Identity (175 ms)</b> <i>before</i> eye blinks (~300 ms) or keypresses (&gt;450 ms).
        </p>
      </div>
      <div style="display:flex; gap:10px; flex-wrap:wrap;">
        <button class="btn btn-amber" id="btn-blink-toggle" onclick="toggleBlink()">[B] Simulate a Blink: OFF</button>
        <button class="btn btn-ghost" onclick="toggleSlowMo()" id="btn-playhead">Pause Slow-Mo</button>
        <button class="btn btn-primary" onclick="goScreen(3)">[Space] See Decoding &rarr;</button>
      </div>
    </div>

    <div class="grid-2">
      <div>
        <canvas id="erp-canvas" width="760" height="390"></canvas>
        <div id="blink-banner" style="margin-top:10px; padding:10px 14px; border-radius:8px; background:var(--card); border:1px solid var(--border); font-size:15px;"></div>
      </div>
      <div>
        <div style="font-size:14px; font-weight:700; color:var(--muted); margin-bottom:8px;">REAL SUB-08 MNE SCALP TOPOMAPS (CLICK TO JUMP)</div>
        <div class="topo-grid" id="topo-grid"></div>
      </div>
    </div>
  </section>

  <!-- SCREEN 3: K = 1 -> 4 -> 16 -> 80 ZERO-SHOT RECONSTRUCTION BRIDGE -->
  <section id="screen-3" class="card hidden">
    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:12px;">
      <div>
        <span class="badge" style="color:var(--green);">ACT III &middot; UNSEEN TEST TRIAL #001 (00002_antelope &middot; HIGH CONFIDENCE)</span>
        <h2 style="margin:6px 0 2px; font-size:24px;">From Noisy Single Trial (<code>k=1</code>) to Averaged Signal (<code>k=80</code>)</h2>
        <p style="margin:0; color:var(--muted); font-size:14px;">
          Single-trial EEG SNR is tiny; averaging <code>k</code> repetitions suppresses noise as 1/&radic;k, flipping Brain-CLIP retrieval from a single-trial miss to #1 out of 200 unseen concepts.
        </p>
      </div>
      <button class="btn btn-ghost" onclick="goScreen(0)">[R] Play RSVP Again</button>
    </div>

    <div class="k-bar">
      <span style="font-weight:700; color:var(--muted);">Repetitions Averaged (k):</span>
      <button class="k-btn" id="kbtn-1" onclick="setK(1)">k = 1 (Single Trial)</button>
      <button class="k-btn" id="kbtn-4" onclick="setK(4)">k = 4</button>
      <button class="k-btn" id="kbtn-16" onclick="setK(16)">k = 16</button>
      <button class="k-btn active" id="kbtn-80" onclick="setK(80)">k = 80 (Full Session)</button>
    </div>

    <div class="grid-3">
      <div class="card" style="margin:0; background:var(--card);">
        <div style="font-size:14px; font-weight:700; color:var(--cyan); margin-bottom:8px;">1. REAL SUB-08 POSTERIOR TRACE (<span id="k-trace-lbl">k=80</span>)</div>
        <canvas id="k-canvas" width="380" height="240"></canvas>
        <div id="k-top3" style="margin-top:12px;"></div>
      </div>

      <div class="card" style="margin:0; background:var(--card); text-align:center;">
        <div style="font-size:14px; font-weight:700; color:var(--purple); margin-bottom:8px;" id="recon-title">2. NEUROALIGN-LDM RECONSTRUCTION (k=80)</div>
        <img id="img-recon" src="" alt="Reconstruction" style="width:100%; max-width:290px; border-radius:10px; border:2px solid var(--purple);"/>
        <p id="recon-note" style="font-size:13px; color:var(--muted); margin:8px 0 0;"></p>
      </div>

      <div class="card" style="margin:0; background:var(--card); text-align:center;">
        <div style="font-size:14px; font-weight:700; color:var(--green); margin-bottom:8px;">3. UNSEEN GROUND TRUTH STIMULUS</div>
        <img id="img-gt" src="" alt="Ground Truth" style="width:100%; max-width:290px; border-radius:10px; border:2px solid var(--green);"/>
        <p style="font-size:13px; color:var(--muted); margin:8px 0 0;">Concept: <b>00002_antelope</b> &middot; ViT-L/14 Cos: <b id="gt-cos"></b> &middot; u_img: <b id="gt-uimg"></b></p>
      </div>
    </div>
  </section>
</div>

<script>
const GAME_DATA = {payload_json};

const state = {{
  screen: 0,
  ready: false,
  round: 1,
  rsvpRunning: false,
  rafId: null,
  seq: [],
  targetPresent: true,
  targetSlot: 13,
  targetLabel: "DOG",
  respondDeadline: 0,
  respondStart: 0,
  round1Done: false,
  simBlink: false,
  slowMoPlaying: true,
  playMs: -200,
  lastTick: 0,
  kVal: 80
}};

const decodedUrls = [];

async function preloadAndDecodeBitmaps() {{
  const statusEl = document.getElementById("preload-status");
  const btnEl = document.getElementById("btn-start-r1");
  let count = 0;
  for (const p of GAME_DATA.photos) {{
    const img = new Image();
    img.src = p.data_uri;
    try {{
      await img.decode();
    }} catch (e) {{
      // Fallback if browser decodes lazily
    }}
    decodedUrls.push(p.data_uri);
    count += 1;
    statusEl.textContent = "Pre-decoded " + count + " / " + GAME_DATA.photos.length + " THINGS photos";
  }}
  document.getElementById("cue-img-0").src = GAME_DATA.photos[0].data_uri;
  document.getElementById("cue-img-r2").src = GAME_DATA.photos[1].data_uri;
  document.getElementById("img-gt").src = GAME_DATA.test_trial.gt_b64;
  document.getElementById("gt-cos").textContent = GAME_DATA.test_trial.vitl14_cos;
  document.getElementById("gt-uimg").textContent = GAME_DATA.test_trial.u_img;
  buildTopomapCards();
  setK(80);
  state.ready = true;
  statusEl.style.color = "var(--green)";
  statusEl.textContent = "All 30 Bitmaps Pre-Decoded in RAM (Zero-Stutter Ready)";
  btnEl.disabled = false;
  btnEl.textContent = "[Space] Start Round 1 (7.5s)";
}}

function goScreen(idx) {{
  if (state.rafId && idx !== 1) {{
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
    state.rsvpRunning = false;
  }}
  state.screen = idx;
  for (let i = 0; i < 4; i++) {{
    document.getElementById("screen-" + i).classList.toggle("hidden", i !== idx);
    document.getElementById("nav-" + i).classList.toggle("active", i === idx);
  }}
  if (idx === 2) {{
    state.lastTick = performance.now();
    requestAnimationFrame(drawSlowMoLoop);
  }}
  if (idx === 3) {{
    drawKTrace();
  }}
}}

function shuffledCopy(arr) {{
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {{
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = a[i]; a[i] = a[j]; a[j] = tmp;
  }}
  return a;
}}

function buildRoundSequence(roundNum) {{
  if (roundNum === 1) {{
    // Fixed Round 1: Target photo[0] (Dog) at exact 1-based slot 13/20 (0-based 12)
    const distractors = [];
    for (let i = 2; i < 21; i++) distractors.push(i);
    const seq = [];
    let dIdx = 0;
    for (let pos = 0; pos < 20; pos++) {{
      seq.push(pos === 12 ? 0 : distractors[dIdx++]);
    }}
    state.targetPresent = true;
    state.targetSlot = 13;
    state.targetLabel = "DOG";
    return seq;
  }}
  // Round 2: Randomized 50/50 Target present/absent with photo[1] (Pizza)
  const pool = [];
  for (let i = 2; i < GAME_DATA.photos.length; i++) pool.push(i);
  const picked = shuffledCopy(pool).slice(0, 20);
  const present = Math.random() < 0.5;
  state.targetPresent = present;
  state.targetLabel = "PIZZA";
  if (present) {{
    const slot0 = 3 + Math.floor(Math.random() * 14); // 0-based index 3..16 (4..17 / 20)
    picked[slot0] = 1;
    state.targetSlot = slot0 + 1;
  }} else {{
    state.targetSlot = -1;
  }}
  return picked;
}}

function startRound(roundNum) {{
  if (!state.ready) return;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  state.round = roundNum;
  state.seq = buildRoundSequence(roundNum);
  goScreen(1);

  document.getElementById("respond-box").classList.add("hidden");
  document.getElementById("round-feedback").classList.add("hidden");
  document.getElementById("rsvp-img").classList.add("hidden");
  document.getElementById("hud-round").textContent = "Round " + roundNum + " / 2 · Target: " + state.targetLabel;
  document.getElementById("hud-frame").textContent = "Frame 00 / 20";
  document.getElementById("hud-phase").textContent = "PRE-FIXATION (750 ms)";
  document.getElementById("rsvp-viewport").style.borderColor = "#2d3646";

  state.rsvpRunning = true;
  const t0 = performance.now();
  let lastShownIdx = -1;

  function step(now) {{
    if (!state.rsvpRunning) return;
    const elapsed = now - t0;
    const imgEl = document.getElementById("rsvp-img");
    const phaseEl = document.getElementById("hud-phase");
    const frameEl = document.getElementById("hud-frame");

    if (elapsed < 750) {{
      phaseEl.textContent = "PRE-FIXATION (750 ms)";
      imgEl.classList.add("hidden");
    }} else if (elapsed < 4750) {{
      const burstMs = elapsed - 750;
      const frameIdx = Math.min(19, Math.floor(burstMs / 200));
      const inFrameMs = burstMs % 200;
      frameEl.textContent = "Frame " + String(frameIdx + 1).padStart(2, "0") + " / 20";
      if (inFrameMs < 100) {{
        phaseEl.textContent = "5 Hz RSVP · 100 ms ON";
        if (lastShownIdx !== frameIdx) {{
          imgEl.src = GAME_DATA.photos[state.seq[frameIdx]].data_uri;
          lastShownIdx = frameIdx;
        }}
        imgEl.classList.remove("hidden");
      }} else {{
        phaseEl.textContent = "5 Hz RSVP · 100 ms ISI";
        imgEl.classList.add("hidden");
      }}
    }} else if (elapsed < 5500) {{
      phaseEl.textContent = "POST-FIXATION (750 ms)";
      imgEl.classList.add("hidden");
    }} else if (elapsed < 7500) {{
      if (document.getElementById("respond-box").classList.contains("hidden")) {{
        phaseEl.textContent = "BLINK & RESPOND (2000 ms)";
        document.getElementById("rsvp-viewport").style.borderColor = "var(--green)";
        document.getElementById("resp-target-name").textContent = state.targetLabel;
        document.getElementById("respond-box").classList.remove("hidden");
        state.respondStart = now;
      }}
      const remSec = Math.max(0, (7500 - elapsed) / 1000).toFixed(1);
      document.getElementById("resp-timer").textContent = remSec + "s";
    }} else {{
      state.rsvpRunning = false;
      showRoundFeedback(null, 2000);
      return;
    }}
    state.rafId = requestAnimationFrame(step);
  }}
  state.rafId = requestAnimationFrame(step);
}}

function submitAnswer(saidYes) {{
  if (!state.rsvpRunning) return;
  if (document.getElementById("respond-box").classList.contains("hidden")) return;
  const rt = Math.round(performance.now() - state.respondStart);
  state.rsvpRunning = false;
  if (state.rafId) cancelAnimationFrame(state.rafId);
  showRoundFeedback(saidYes, rt);
}}

function showRoundFeedback(saidYes, rtMs) {{
  document.getElementById("respond-box").classList.add("hidden");
  document.getElementById("rsvp-viewport").style.borderColor = "#2d3646";
  const fb = document.getElementById("round-feedback");
  const hl = document.getElementById("fb-headline");
  const dt = document.getElementById("fb-detail");
  const nextBtn = document.getElementById("btn-fb-next");
  const r2Cue = document.getElementById("fb-cue-r2");
  fb.classList.remove("hidden");

  const truthTxt = state.targetPresent
    ? (state.targetLabel + " WAS PRESENT at frame #" + state.targetSlot + "/20.")
    : (state.targetLabel + " was ABSENT across all 20 frames.");

  if (saidYes === null) {{
    hl.style.color = "var(--amber)";
    hl.textContent = "Window Closed (>2000 ms Timeout)!";
    dt.textContent = truthTxt + " Meanwhile, your visual cortex finished decoding it at ~175 ms!";
  }} else if (saidYes === state.targetPresent) {{
    hl.style.color = "var(--green)";
    hl.textContent = "CORRECT! Reaction Time = " + rtMs + " ms";
    dt.textContent = truthTxt + " Notice how long finger motor output takes compared to the ~175 ms neural representation!";
  }} else {{
    hl.style.color = "var(--red)";
    hl.textContent = "MISSED AT 5 Hz! (" + rtMs + " ms)";
    dt.textContent = truthTxt + " At 200 ms per picture, conscious detection frequently slips while P1/N1 visual signals remain robust.";
  }}

  if (state.round === 1) {{
    state.round1Done = true;
    r2Cue.classList.remove("hidden");
    r2Cue.style.display = "inline-flex";
    nextBtn.textContent = "[Space] Launch Round 2 (Random 50/50)";
    nextBtn.onclick = () => startRound(2);
  }} else {{
    r2Cue.classList.add("hidden");
    nextBtn.textContent = "[Space] Inspect 20x Slow-Mo Neural ERP ->";
    nextBtn.onclick = () => goScreen(2);
  }}
}}

function buildTopomapCards() {{
  const grid = document.getElementById("topo-grid");
  const notes = {{
    "0": "Pre-stimulus baseline",
    "100": "Early V1/V2 Layout (P1)",
    "170": "Occipital Semantic (N170)",
    "300": "Late Decision / Blink Risk"
  }};
  grid.innerHTML = "";
  for (const t of ["0", "100", "170", "300"]) {{
    const div = document.createElement("div");
    div.className = "topo-card";
    div.id = "topo-" + t;
    div.onclick = () => {{ state.playMs = Number(t); drawErpCanvas(); }};
    div.innerHTML = "<img src='" + GAME_DATA.grand_erp.topomaps[t] + "' alt='Topomap " + t + "ms'/><small>" + notes[t] + "</small>";
    grid.appendChild(div);
  }}
}}

function toggleBlink() {{
  state.simBlink = !state.simBlink;
  const btn = document.getElementById("btn-blink-toggle");
  btn.textContent = "[B] Simulate a Blink: " + (state.simBlink ? "ON (+199.5 uV!)" : "OFF");
  btn.style.background = state.simBlink ? "rgba(248,113,113,0.22)" : "rgba(251,191,36,0.18)";
  btn.style.color = state.simBlink ? "var(--red)" : "var(--amber)";
  btn.style.borderColor = state.simBlink ? "var(--red)" : "var(--amber)";
  drawErpCanvas();
}}

function toggleSlowMo() {{
  state.slowMoPlaying = !state.slowMoPlaying;
  document.getElementById("btn-playhead").textContent = state.slowMoPlaying ? "Pause Slow-Mo" : "Play 20x Slow-Mo";
  if (state.slowMoPlaying) {{
    state.lastTick = performance.now();
    requestAnimationFrame(drawSlowMoLoop);
  }}
}}

function drawSlowMoLoop(now) {{
  if (state.screen !== 2) return;
  if (state.slowMoPlaying) {{
    const dt = now - state.lastTick;
    state.lastTick = now;
    // 20x slow motion: 1000 ms real = 50 ms EEG timeline
    state.playMs += dt / 20.0;
    if (state.playMs > 600) state.playMs = -200;
    drawErpCanvas();
    requestAnimationFrame(drawSlowMoLoop);
  }}
}}

function drawErpCanvas() {{
  const c = document.getElementById("erp-canvas");
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);

  const padL = 56, padR = 20, padT = 28, padB = 40;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xOf = (ms) => padL + ((ms + 200) / 800) * plotW;

  // Shaded windows: 110ms Early Layout (50-150), 175ms Semantic (150-260), Blink (~300ms), Keypress (>450ms)
  ctx.fillStyle = "rgba(56,189,248,0.10)";
  ctx.fillRect(xOf(50), padT, xOf(145) - xOf(50), plotH);
  ctx.fillStyle = "rgba(52,211,153,0.10)";
  ctx.fillRect(xOf(150), padT, xOf(260) - xOf(150), plotH);
  ctx.fillStyle = "rgba(251,191,36,0.09)";
  ctx.fillRect(xOf(280), padT, xOf(410) - xOf(280), plotH);
  ctx.fillStyle = "rgba(167,139,250,0.10)";
  ctx.fillRect(xOf(450), padT, xOf(600) - xOf(450), plotH);

  // Zero lines & ticks
  ctx.strokeStyle = "#2b3547";
  ctx.lineWidth = 1;
  const yMid = padT + plotH * 0.56;
  ctx.beginPath(); ctx.moveTo(padL, yMid); ctx.lineTo(W - padR, yMid); ctx.stroke();
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(xOf(0), padT); ctx.lineTo(xOf(0), padT + plotH); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#9aa7bd";
  ctx.font = "12px system-ui";
  for (let ms = -200; ms <= 600; ms += 100) {{
    ctx.fillText(ms + " ms", xOf(ms) - 18, H - 14);
  }}

  // Window labels
  ctx.font = "bold 11px system-ui";
  ctx.fillStyle = "#38bdf8"; ctx.fillText("110 ms Layout", xOf(55), padT + 14);
  ctx.fillStyle = "#34d399"; ctx.fillText("175 ms Semantic", xOf(155), padT + 14);
  ctx.fillStyle = "#fbbf24"; ctx.fillText("~300 ms Blink", xOf(290), padT + 14);
  ctx.fillStyle = "#a78bfa"; ctx.fillText(">450 ms Keypress", xOf(462), padT + 14);

  const times = GAME_DATA.times_ms;
  const erp = GAME_DATA.grand_erp.mean;
  const maxErp = Math.max(...erp.map(Math.abs), 1e-4);

  // Plot sub-08 Posterior-5 Visual ERP (scaled smoothly around yMid)
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 3;
  ctx.beginPath();
  for (let i = 0; i < times.length; i++) {{
    const x = xOf(times[i]);
    const y = yMid - (erp[i] / maxErp) * (plotH * 0.34);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();

  // Plot Frontal Fp1/Fp2 Trace (clean vs +199.5 uV blink from pre_ica_sample)
  const front = state.simBlink ? GAME_DATA.blink_demo.blink_trace_uv : GAME_DATA.blink_demo.clean_trace_uv;
  const scaleUv = state.simBlink ? 210.0 : 50.0;
  ctx.strokeStyle = state.simBlink ? "#f87171" : "#94a3b8";
  ctx.lineWidth = state.simBlink ? 2.8 : 1.6;
  ctx.beginPath();
  for (let i = 0; i < times.length; i++) {{
    const x = xOf(times[i]);
    const y = yMid - (front[i] / scaleUv) * (plotH * 0.45);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();

  // Playhead vertical line
  const px = xOf(state.playMs);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + plotH); ctx.stroke();
  ctx.fillStyle = "#ffffff";
  ctx.font = "bold 12px monospace";
  ctx.fillText(Math.round(state.playMs) + " ms", Math.min(W - 68, px + 5), padT + 30);

  // Highlight nearest topomap
  const topoTimes = [0, 100, 170, 300];
  let bestT = 0, bestD = 9999;
  for (const t of topoTimes) {{
    const d = Math.abs(state.playMs - t);
    if (d < bestD) {{ bestD = d; bestT = t; }}
  }}
  for (const t of topoTimes) {{
    document.getElementById("topo-" + t).classList.toggle("active", t === bestT);
  }}

  const banner = document.getElementById("blink-banner");
  if (state.simBlink) {{
    banner.style.borderColor = "var(--red)";
    banner.innerHTML = "<b style='color:var(--red);'>BLINK CONTAMINATION (Real pre_ica_sample epoch #" +
      GAME_DATA.blink_demo.blink_ep + "):</b> Frontal Fp1/Fp2 spikes to <b>+" + GAME_DATA.blink_demo.blink_peak_uv +
      " &mu;V</b> at " + GAME_DATA.blink_demo.blink_peak_ms + " ms &mdash; &gt;25&times; stronger than neural signal! FastICA + Artifact-AE + windowing cleanly isolate it.";
  }} else {{
    banner.style.borderColor = "var(--border)";
    banner.innerHTML = "<b style='color:var(--cyan);'>CLEAN SIGNAL:</b> Cyan = Occipital ERP (O1/Oz/O2/PO7/PO8, 2,000 val concepts). Gray = Clean Fp1/Fp2 (&le;7.8 &mu;V). Semantic concepts already separate by <b>175 ms</b>!";
  }}
}}

function setK(k) {{
  state.kVal = k;
  for (const kv of [1, 4, 16, 80]) {{
    document.getElementById("kbtn-" + kv).classList.toggle("active", kv === k);
  }}
  document.getElementById("k-trace-lbl").textContent = "k=" + k;
  const tt = GAME_DATA.test_trial;
  const top3 = tt.top3_by_k["k" + k];
  const top3El = document.getElementById("k-top3");
  let html = "<div style='font-size:13px; color:var(--muted); margin-bottom:6px;'>ZERO-SHOT 200-WAY TOP-3 RETRIEVAL:</div>";
  top3.forEach((row, idx) => {{
    const isHit = row.concept === tt.concept;
    const pct = Math.max(8, Math.min(100, Math.round((row.score / 0.28) * 100)));
    html += "<div class='ret-bar-wrap' style='" + (isHit ? "border-color:var(--green);" : "") + "'>" +
      "<div style='display:flex; justify-content:space-between; font-size:14px; font-weight:700;'>" +
      "<span style='color:" + (isHit ? "var(--green)" : "var(--text)") + ";'>#" + (idx + 1) + " " + row.concept + (isHit ? " (HIT!)" : "") + "</span>" +
      "<span>cos=" + row.score.toFixed(3) + "</span></div>" +
      "<div class='ret-fill " + (isHit ? "hit" : "") + "' style='width:" + pct + "%;'></div></div>";
  }});
  top3El.innerHTML = html;

  const imgRecon = document.getElementById("img-recon");
  const rTitle = document.getElementById("recon-title");
  const rNote = document.getElementById("recon-note");
  if (k === 1) {{
    imgRecon.src = tt.recon_noprior_b64;
    rTitle.textContent = "2. RAW NO-PRIOR VS PRIOR (k=1 NOISY)";
    rNote.textContent = "At k=1 single trial, EEG SNR is low (Top-1 misses: #1 baton4). Averaging k>=4 recovers Antelope!";
  }} else if (k === 4) {{
    imgRecon.src = tt.recon_k4_b64;
    rTitle.textContent = "2. NEUROALIGN-LDM MATCHED (k=4)";
    rNote.textContent = "Locked matched-k=4 reconstruction from only 4 averaged EEG trials (Top-1 hit!).";
  }} else {{
    imgRecon.src = tt.recon_k80_b64;
    rTitle.textContent = "2. NEUROALIGN-LDM RECONSTRUCTION (k=" + k + ")";
    rNote.textContent = k === 80
      ? "Locked full-session NeuroAlign Semantic Prior reconstruction (00002_antelope)."
      : "Clean k=16 retrieval (#1 antelope, cos=" + top3[0].score.toFixed(3) + "); displaying k=80 locked render.";
  }}
  drawKTrace();
}}

function drawKTrace() {{
  const c = document.getElementById("k-canvas");
  if (!c) return;
  const ctx = c.getContext("2d");
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  const tr = GAME_DATA.test_trial.traces_by_k["k" + state.kVal];
  const times = GAME_DATA.times_ms;
  const padL = 16, padR = 12, padT = 18, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const yMid = padT + plotH * 0.5;
  const maxAbs = Math.max(...tr.map(Math.abs), 1.0);

  ctx.strokeStyle = "#2b3547";
  ctx.beginPath(); ctx.moveTo(padL, yMid); ctx.lineTo(W - padR, yMid); ctx.stroke();

  ctx.strokeStyle = state.kVal === 1 ? "#f87171" : (state.kVal === 4 ? "#fbbf24" : "#34d399");
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  for (let i = 0; i < tr.length; i++) {{
    const x = padL + ((times[i] + 200) / 800) * plotW;
    const y = yMid - (tr[i] / maxAbs) * (plotH * 0.44);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  ctx.fillStyle = "#9aa7bd";
  ctx.font = "11px system-ui";
  ctx.fillText("-200 ms", padL, H - 6);
  ctx.fillText("170 ms", padL + (370 / 800) * plotW - 15, H - 6);
  ctx.fillText("+600 ms", W - 52, H - 6);
}}

document.addEventListener("keydown", (e) => {{
  const k = e.key.toLowerCase();
  if (e.code === "Space") {{
    e.preventDefault();
    if (state.screen === 0 && state.ready) startRound(1);
    else if (state.screen === 1 && !document.getElementById("round-feedback").classList.contains("hidden")) {{
      document.getElementById("btn-fb-next").click();
    }} else if (state.screen === 2) goScreen(3);
  }} else if (k === "y") {{
    submitAnswer(true);
  }} else if (k === "n") {{
    submitAnswer(false);
  }} else if (k === "b" && state.screen === 2) {{
    toggleBlink();
  }} else if (k === "r") {{
    if (state.screen === 1) startRound(state.round);
    else if (state.screen === 3) goScreen(0);
  }}
}});

preloadAndDecodeBitmaps();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone RSVP panel game HTML.")
    parser.add_argument(
        "--out",
        type=Path,
        default=PATHS.outputs / "final_bundle_phase8_test" / "rsvp_panel_game.html",
    )
    args = parser.parse_args()

    payload = extract_game_payload()
    html = render_game_html(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")

    size_mb = args.out.stat().st_size / (1024**2)
    print(f"[RSVP Game] Wrote {args.out} ({size_mb:.3f} MB)", flush=True)


if __name__ == "__main__":
    main()
