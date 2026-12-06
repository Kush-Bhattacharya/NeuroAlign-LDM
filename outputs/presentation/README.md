# NeuroAlign-LDM Presentation Bundle

All deliverables in `outputs/presentation/` were generated strictly on CPU from ground-truth repository artifacts (`outputs/presentation/facts.json` and `outputs/presentation/panel_assets.json`).

## One-Command Rebuild (Zero GPU)

```powershell
Set-Location "C:\Users\Kush\Downloads\NeuroAlign-LDM"
$env:CUDA_VISIBLE_DEVICES="-1"
.\.venv\Scripts\python.exe scripts/extract_facts.py
.\.venv\Scripts\python.exe scripts/export_panel_assets.py
.\.venv\Scripts\python.exe scripts/build_presentation.py
```

*(Running `build_presentation.py` directly after `extract_facts.py` will also rebuild `panel_assets.json` automatically if missing or stale.)*

## Files Generated

- `facts.json` & `inventory.md`: Complete provenance ledger (`{key, value, unit, split, subject, phase, source_path, source_locator}`) plus all 6 YAML configs across Phases 1–8.
- `slides.md` & **`slides.pptx`**: 18-slide main widescreen 16:9 PowerPoint deck + 1 backup slide (<=15 words/bullet, embedded crisp figures, 3–5 sentence speaker notes).
- `report.md`, **`report.docx`**, & **`report.pdf`**: Styled academic report (`2,500–4,000` prose words) + embedded figures, tables, References, and complete hyperparameter Appendix.
- `panel.html`: Standalone zero-network interactive panel (`file://` safe; click/hover diagram nodes, inspect 5 locked test trials, sweep pre-rendered controls, toggle Real/Shuffled/Noise/Oracle BAG).
- `panel_static.svg` & `panel_static.png`: 16:9 static exports (`1280x720` SVG & `1920x1080` PNG) ready to drop directly into PowerPoint, Keynote, or Google Slides.
- `verification.md`: Claim-to-source audit table and 8 automated integrity assertions.

## Embedding `panel.html` in Reveal.js / Browser

- Double-click `outputs/presentation/panel.html` offline in Chrome, Edge, or Firefox.
- Or embed in Reveal.js slides: `<iframe data-src="panel.html" width="1280" height="720" frameborder="0"></iframe>`.
