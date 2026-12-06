"""Zero-dependency Wi-Fi presenter & multi-screen sync server for NeuroAlign-LDM."""

from __future__ import annotations

import argparse
from functools import partial
import http.server
import json
from pathlib import Path
import socket
import threading
import webbrowser


SCRIPT_DIR = Path(__file__).resolve().parent
STATE_LOCK = threading.Lock()
PRESENTATION_STATE = {
    "idx": 0,
    "subMode": 0,
    "ts": 0,
    "slideZoom": 1.0,
    "slidePanX": 0.0,
    "slidePanY": 0.0,
    "lightbox": {
        "open": False,
        "figIdx": None,
        "zoom": 1.0,
        "panX": 0.0,
        "panY": 0.0,
    },
}


def detect_lan_ip() -> str:
    """Return local Wi-Fi IPv4 address for phone/tablet remote sync, or 127.0.0.1."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        return ip or "127.0.0.1"
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


class DefenseHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Static file handler + thread-safe GET/POST /api/state live presenter sync."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # Keep console readable during presentation Q&A
        return

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path == "/api/state":
            with STATE_LOCK:
                snap = dict(PRESENTATION_STATE)
            self._send_json(snap, status=200)
            return
        if clean_path == "/":
            self.path = "/index.html"
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path != "/api/state":
            self._send_json({"error": "Not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            with STATE_LOCK:
                if "idx" in data and isinstance(data["idx"], int):
                    PRESENTATION_STATE["idx"] = max(0, int(data["idx"]))
                if "subMode" in data and isinstance(data["subMode"], int):
                    PRESENTATION_STATE["subMode"] = int(data["subMode"])
                if "ts" in data:
                    PRESENTATION_STATE["ts"] = int(data["ts"])
                if "slideZoom" in data and isinstance(data["slideZoom"], (int, float)):
                    PRESENTATION_STATE["slideZoom"] = max(0.5, min(4.0, float(data["slideZoom"])))
                if "slidePanX" in data and isinstance(data["slidePanX"], (int, float)):
                    PRESENTATION_STATE["slidePanX"] = max(-2.0, min(2.0, float(data["slidePanX"])))
                if "slidePanY" in data and isinstance(data["slidePanY"], (int, float)):
                    PRESENTATION_STATE["slidePanY"] = max(-2.0, min(2.0, float(data["slidePanY"])))
                if "lightbox" in data and isinstance(data["lightbox"], dict):
                    lb = data["lightbox"]
                    fig_idx = lb.get("figIdx")
                    PRESENTATION_STATE["lightbox"] = {
                        "open": bool(lb.get("open", False)),
                        "figIdx": int(fig_idx) if isinstance(fig_idx, int) else None,
                        "zoom": max(0.5, min(5.0, float(lb.get("zoom", 1.0)))),
                        "panX": max(-3.0, min(3.0, float(lb.get("panX", 0.0)))),
                        "panY": max(-3.0, min(3.0, float(lb.get("panY", 0.0)))),
                    }
                snap = dict(PRESENTATION_STATE)
            self._send_json({"ok": True, "state": snap}, status=200)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve NeuroAlign-LDM standalone defense deck.")
    parser.add_argument("--port", type=int, default=8080, help="TCP port (default: 8080)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--no-open", action="store_true", help="Do not launch browser automatically")
    args = parser.parse_args()

    lan_ip = detect_lan_ip()
    handler = partial(DefenseHTTPHandler, directory=str(SCRIPT_DIR))
    server = ReusableThreadingHTTPServer((args.host, args.port), handler)

    local_url = f"http://localhost:{args.port}/"
    proj_url = f"http://localhost:{args.port}/?mode=audience"
    remote_url = f"http://{lan_ip}:{args.port}/?mode=remote"
    game_url = f"http://localhost:{args.port}/rsvp_panel_game.html"

    print("=" * 72)
    print("  NeuroAlign-LDM Standalone Academic Defense Server (Zero-GPU)")
    print("=" * 72)
    print(f"  Serving folder         : {SCRIPT_DIR}")
    print(f"  Laptop Presenter View  : {local_url}")
    print(f"  External Projector     : {proj_url}")
    print(f"  Phone / Tablet Remote  : {remote_url}")
    print(f"  Interactive RSVP Game  : {game_url}")
    print("-" * 72)
    print("  Shortcuts inside Deck  : ArrowLeft/Right, Space, G (Grid), R (Game)")
    print("  Press Ctrl+C in this window to stop the server.")
    print("=" * 72, flush=True)

    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(local_url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped cleanly.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
