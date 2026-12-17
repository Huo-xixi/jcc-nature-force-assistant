"""Loopback-only offline full-pipeline replay server (S18 archived video demo).

Serves:
- GET /                 -> replay_viewer.html
- GET /api/bundle       -> precomputed replay_bundle.json (Phase Gate + v2/v3 + Shop + Equipment + 38 Lineups)
- GET /api/catalog      -> 38 S18 lineups / champions / items catalog
- GET /video            -> Range-enabled original MP4 stream
- GET /frames/<file>    -> extracted sampled JPEG frames
- POST /api/recommend   -> live lineup re-ranking with manual extra champions/items
"""
import argparse
import json
import mimetypes
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from vision.live.recommend import Lineups
from vision.piece_pipeline.common import PROJECT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-dir", type=Path, default=PROJECT / "artifacts/blind_video16_20261214")
    p.add_argument("--port", type=int, default=8776)
    args = p.parse_args()

    art_dir = args.artifact_dir.resolve()
    bundle_path = art_dir / "offline_replay_v3" / "replay_bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing replay bundle: {bundle_path}. Run scripts/next_stage/build_offline_replay_v3.py first.")

    bundle_bytes = bundle_path.read_bytes()
    bundle = json.loads(bundle_bytes.decode("utf-8"))
    video_path = Path(bundle["source"]["source"])
    frames_dir = art_dir / "frames"
    viewer_path = Path(__file__).with_name("replay_viewer.html")
    lineups = Lineups()
    catalog_bytes = json.dumps(lineups.catalog(), ensure_ascii=False).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, mime="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def stream_file(self, path: Path, forced_mime: str | None = None):
            if not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            header = self.headers.get("Range")
            if header:
                m = re.fullmatch(r"bytes=(\d+)-(\d*)", header)
                if not m:
                    self.send_error(416)
                    return
                start = int(m[1])
                end = min(int(m[2]), end) if m[2] else end
                if start > end:
                    self.send_error(416)
                    return
            self.send_response(206 if header else 200)
            mime = forced_mime or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            try:
                with path.open("rb") as stream:
                    stream.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        chunk = stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_GET(self):
            route = self.path.split("?")[0]
            if route == "/":
                return self.reply(200, viewer_path.read_bytes(), "text/html; charset=utf-8")
            if route == "/api/bundle":
                return self.reply(200, bundle_bytes, "application/json; charset=utf-8")
            if route == "/api/catalog":
                return self.reply(200, catalog_bytes, "application/json; charset=utf-8")
            if route == "/video":
                return self.stream_file(video_path, "video/mp4")
            if route.startswith("/frames/"):
                fname = Path(route).name
                if re.fullmatch(r"\d{8}\.jpg", fname):
                    return self.stream_file(frames_dir / fname, "image/jpeg")
            self.reply(404, {"error": "Not found"})

        def do_POST(self):
            route = self.path.split("?")[0]
            if route != "/api/recommend":
                return self.reply(404, {"error": "Not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 32768:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                idx = int(payload.get("frame_idx", 0))
                mode = payload.get("mode", "v3")
                extra_champions = payload.get("champion_ids", [])
                extra_items = payload.get("item_ids", [])
                if not (0 <= idx < len(bundle["frames"])):
                    raise ValueError("Invalid frame_idx")
                if mode not in ("v2", "v3"):
                    raise ValueError("Invalid mode")
                frame_state = bundle["frames"][idx][mode]
                rec_input = {
                    "champions": frame_state.get("champions", {}),
                    "pieces": [],
                    "equipment": frame_state.get("equipment", []),
                    "shop": frame_state.get("shop", {}),
                }
                report = lineups.recommend(rec_input, extra_champions, extra_items)
                self.reply(200, report)
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, {"error": str(exc)})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Offline full-pipeline replay ready: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
