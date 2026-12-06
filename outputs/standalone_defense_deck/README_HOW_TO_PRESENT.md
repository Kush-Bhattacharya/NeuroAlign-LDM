# NeuroAlign-LDM — Standalone Presentation Deck

This folder is **100% self-contained** (`index.html`, `rsvp_panel_game.html`, `assets/`, and `serve_presentation.py`).
You can copy JUST this `standalone_defense_deck/` folder to any USB drive or presentation laptop and run the complete 27-slide academic defense + live panelist game with **zero GPU, zero internet access, and zero third-party Python packages**.

## Quick Launch (Windows / Mac / Linux)

- **Windows Double-Click:** Double-click `START_PRESENTATION.bat`.
- **Any OS Terminal:**
  ```bash
  python serve_presentation.py
  ```
  (Use `--port 8090` if port `8080` is occupied, or `--no-open` if launching headless.)

## Three-Screen Live Sync Architecture (Same Wi-Fi)

When `serve_presentation.py` starts, it prints your exact URLs using your machine's local LAN IP:

1. **Laptop Presenter View (with speaker notes & glossary):**
   `http://localhost:8080/`
2. **External Monitor / Projector (clean audience view):**
   `http://localhost:8080/?mode=audience`
3. **Phone / Tablet Wi-Fi Remote (pocket clicker + condensed notes):**
   `http://<YOUR_LAN_IP>:8080/?mode=remote`
4. **Live Panelist RSVP Experience (adjacent browser tab):**
   `http://localhost:8080/rsvp_panel_game.html`

> **How multi-device sync works:** The deck syncs slide index (`idx`) and mode (`subMode`) across browser tabs on one machine via `BroadcastChannel` + `localStorage`, and across devices on Wi-Fi via `GET / POST /api/state` built into `serve_presentation.py`.

## Keyboard Shortcuts Inside the Deck

- `ArrowRight` / `Space` / `PageDown`: Next slide
- `ArrowLeft` / `PageUp`: Previous slide
- `Home` / `End`: Jump to Slide 1 / Slide 27
- `G`: Toggle 27-slide thumbnail navigator
- `P` / `A` / `M`: Switch Presenter / Audience / Phone Remote view
- `R` (or Slide 3 button): Launch `rsvp_panel_game.html` in an adjacent tab

## Folder Contents

- `index.html`: 27-slide offline academic defense presentation deck
- `rsvp_panel_game.html`: Self-contained 60-second Gifford et al. (2022) THINGS-EEG2 RSVP challenge
- `assets/`: All 42 verified 300-DPI paper diagrams, phase experimental plots, and diagnostic visuals
- `serve_presentation.py`: Zero-dependency Python 3 standard-library HTTP + `/api/state` sync server
- `START_PRESENTATION.bat`: One-click Windows launcher
