from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scivid.assembler import MasterAssembler
from scivid.audio_ingest import Timeline, ZoomIngestor
from scivid.deck_builder import DeckBuilder
from scivid.manifest import BeatLinter, ManifestLoader
from scivid.packager import ReleasePackager
from scivid.themes import load_theme


MEDIA_SUFFIXES = {".mp4", ".gif", ".html", ".png", ".jpg", ".jpeg", ".webm", ".svg", ".pptx"}
PROFILES = {"proxy", "master", "uhd", "4k"}


class StudioServer:
    def __init__(self, manifest_path, host="127.0.0.1", port=8765, slurm=False):
        self.manifest_path = Path(manifest_path).resolve()
        self.host = str(host or "127.0.0.1")
        self.port = int(port)
        self.slurm = bool(slurm)
        self.studio_dir = Path(__file__).resolve().parent
        self.httpd = None
        self._build_lock = threading.Lock()
        self._build_thread = None
        if not self.host:
            raise ValueError("host is required")
        if self.port < 0 or self.port > 65535:
            raise ValueError("port must sit between 0 and 65535")
        if not self.manifest_path.is_file():
            raise ValueError(f"missing manifest: {self.manifest_path}")

    @property
    def project_dir(self):
        return self.manifest_path.parent

    def bind(self):
        handler = self._handler_class()
        ThreadingHTTPServer.allow_reuse_address = True
        self.httpd = ThreadingHTTPServer((self.host, self.port), handler)
        self.port = int(self.httpd.server_address[1])
        return self.port

    def announce(self):
        url = f"http://{self.host}:{self.port}"
        tunnel = f"ssh -fN -L {self.port}:127.0.0.1:{self.port} <remote-host>"
        print(f"Studio: {url}")
        print(f"Prompt cards: {url}/prompt-cards")
        print(tunnel)
        return url

    def serve(self):
        if self.httpd is None:
            self.bind()
        self.announce()
        self.httpd.serve_forever()

    def project_payload(self):
        manifest = ManifestLoader(self.manifest_path).load()
        issues = BeatLinter().lint(manifest)
        packager = ReleasePackager(manifest)
        chapters = packager.build_chapters()
        theme = load_theme(manifest.theme)
        return {
            "manifest": ManifestLoader(self.manifest_path)._to_mapping(manifest),
            "lint": [{"scene_id": item.scene_id, "level": item.level, "message": item.message} for item in issues],
            "lint_ok": BeatLinter().passed(issues),
            "timeline": self._read_json(self.project_dir / "build" / "timeline.json"),
            "status": self._read_json(self.project_dir / "build" / "status.json"),
            "proxies": self.list_proxies(),
            "decks": self.deck_links(),
            "youtube": {
                "title": manifest.youtube_title or manifest.title,
                "chapters": chapters,
                "description": packager.build_description(chapters)},
            "theme": theme.as_dict()}

    def list_proxies(self):
        root = self.project_dir.resolve()
        found = []
        folders = [
            root / "build" / "proxies",
            root / "build" / "scenes",
            root / "build" / "decks" / "gifs",
            root / "build"]
        seen = set()
        for folder in folders:
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in {".mp4", ".gif"}:
                    continue
                rel = str(path.resolve().relative_to(root)).replace("\\", "/")
                if rel in seen:
                    continue
                seen.add(rel)
                found.append(rel)
        return found

    def deck_links(self):
        root = self.project_dir.resolve()
        html_path = root / "build" / "decks" / "presenter.html"
        pptx_path = root / "build" / "decks" / "slides.pptx"
        return {
            "html": "build/decks/presenter.html" if html_path.is_file() else "",
            "pptx": "build/decks/slides.pptx" if pptx_path.is_file() else ""}

    def save_manifest(self, payload):
        raw = payload.get("manifest") if isinstance(payload, dict) and "manifest" in payload else payload
        if not isinstance(raw, dict):
            raise ValueError("project body must be a mapping")
        loader = ManifestLoader(self.manifest_path)
        manifest = loader._from_mapping(raw)
        issues = BeatLinter().lint(manifest)
        loader.save(manifest)
        return manifest, issues

    def run_decks(self):
        manifest = ManifestLoader(self.manifest_path).load()
        result = DeckBuilder(manifest, load_theme(manifest.theme)).build()
        return {"html": str(result["html"]), "pptx": str(result["pptx"])}

    def run_ingest(self, payload):
        payload = payload or {}
        manifest = ManifestLoader(self.manifest_path).load()
        source = payload.get("source") or str(self.project_dir / "zoom" / "screen.mp4")
        cam = payload.get("cam") or ""
        transcript = payload.get("transcript") or ""
        speedup = payload.get("speedup", None)
        fps = int(payload.get("fps", 60))
        ingestor = ZoomIngestor(
            manifest, source, cam=cam or None, transcript=transcript or None,
            speedup=speedup, fps=fps)
        timeline = ingestor.ingest()
        return {"timeline": str(self.project_dir / "build" / "timeline.json"), "cues": timeline.as_list()}

    def select_take(self, payload):
        payload = payload or {}
        cue_id = str(payload.get("cue_id") or "")
        take_name = str(payload.get("take_name") or payload.get("take") or "")
        clip_path = payload.get("clip_path") or ""
        if not cue_id or not take_name:
            raise ValueError("cue_id and take_name are required")
        path = self.project_dir / "build" / "timeline.json"
        timeline = Timeline.load(path)
        cue = timeline.cue(cue_id)
        cue.retake_selected = take_name
        if clip_path:
            cue.clip_path = str(clip_path)
        timeline.save(path)
        return cue.as_dict()

    def start_build(self, payload):
        payload = payload or {}
        profile = str(payload.get("profile") or "proxy")
        if profile not in PROFILES:
            raise ValueError(f"unknown profile: {profile}")
        if self.slurm:
            return self._submit_slurm(profile)
        with self._build_lock:
            if self._build_thread is not None and self._build_thread.is_alive():
                raise ValueError("a build is already running")
            self._write_status(profile, "queued", 0.01, "", "build queued")
            self._build_thread = threading.Thread(
                target=self._build_worker, args=(profile,), daemon=True)
            self._build_thread.start()
        return {"state": "queued", "profile": profile}

    def resolve_media(self, url_path):
        if not url_path.startswith("/media/"):
            raise ValueError("bad media path")
        rel = unquote(url_path[len("/media/"):]).replace("\\", "/")
        if rel.startswith("/") or rel.startswith("~"):
            raise ValueError("absolute media path")
        parts = [part for part in rel.split("/") if part not in ("", ".")]
        if any(part == ".." for part in parts):
            raise ValueError("path escape")
        root = self.project_dir.resolve()
        target = root.joinpath(*parts).resolve() if parts else root
        if target != root and root not in target.parents:
            raise ValueError("path escape")
        if not target.is_file():
            raise FileNotFoundError(rel)
        if target.suffix.lower() not in MEDIA_SUFFIXES:
            raise ValueError("media type blocked")
        return target

    def _submit_slurm(self, profile):
        sbatch = shutil.which("sbatch")
        script = ROOT / "slurm" / "run_pipeline.sbatch"
        if not sbatch:
            raise ValueError("sbatch is required when --slurm is set")
        if not script.is_file():
            raise ValueError(f"missing submit script: {script}")
        self._write_status(profile, "queued", 0.01, "", "sbatch submitted")
        env = os.environ.copy()
        env["PROJECT_YAML"] = str(self.manifest_path)
        env["SCIVID_PROFILE"] = profile
        subprocess.Popen(
            [sbatch, str(script)], cwd=str(ROOT), env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"state": "queued", "profile": profile, "slurm": True}

    def _build_worker(self, profile):
        try:
            manifest = ManifestLoader(self.manifest_path).load()
            master = MasterAssembler(manifest, profile=profile).build(dry_fallback=False)
            self._publish_proxies(profile, master)
        except Exception as exc:
            self._write_status(profile, "failed", 0.0, "", str(exc))

    def _publish_proxies(self, profile, master):
        root = self.project_dir
        dest = root / "build" / "proxies"
        dest.mkdir(parents=True, exist_ok=True)
        scenes = root / "build" / "scenes"
        if scenes.is_dir():
            for path in scenes.glob("*.mp4"):
                shutil.copy2(path, dest / path.name)
                print(f"---> saved video: {dest / path.name}")
        master = Path(master)
        if master.is_file():
            shutil.copy2(master, dest / master.name)
            print(f"---> saved video: {dest / master.name}")

    def _write_status(self, profile, state, progress, scene_id, message):
        path = self.project_dir / "build" / "status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": state, "progress": float(progress), "scene_id": scene_id,
            "message": message, "profile": profile, "updated_unix": time.time()}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"---> saved data: {path}")
        return path

    def _read_json(self, path):
        path = Path(path)
        if not path.is_file():
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _handler_class(self):
        studio = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                studio.dispatch_get(self)

            def do_POST(self):
                studio.dispatch_post(self)

            def log_message(self, fmt, *args):
                return

        return Handler

    def dispatch_get(self, handler):
        path = urlparse(handler.path).path
        try:
            if path == "/":
                self._send_file(handler, self.studio_dir / "index.html", "text/html; charset=utf-8")
            elif path == "/prompt-cards":
                self._send_file(handler, self.studio_dir / "prompt_cards.html", "text/html; charset=utf-8")
            elif path == "/api/project":
                self._send_json(handler, 200, self.project_payload())
            elif path == "/api/events":
                self._send_events(handler)
            elif path.startswith("/media/"):
                self._send_media(handler, path)
            else:
                self._send_json(handler, 404, {"error": "not found"})
        except FileNotFoundError as exc:
            self._send_json(handler, 404, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(handler, 403, {"error": str(exc)})
        except Exception as exc:
            self._send_json(handler, 500, {"error": str(exc)})

    def dispatch_post(self, handler):
        path = urlparse(handler.path).path
        try:
            payload = self._read_body(handler)
            if path == "/api/project":
                manifest, issues = self.save_manifest(payload)
                self._send_json(handler, 200, {
                    "ok": True,
                    "lint_ok": BeatLinter().passed(issues),
                    "lint": [{"scene_id": item.scene_id, "level": item.level, "message": item.message} for item in issues],
                    "manifest": ManifestLoader(self.manifest_path)._to_mapping(manifest)})
            elif path == "/api/action/decks":
                self._send_json(handler, 200, self.run_decks())
            elif path == "/api/action/ingest":
                self._send_json(handler, 200, self.run_ingest(payload))
            elif path == "/api/action/select-take":
                self._send_json(handler, 200, self.select_take(payload))
            elif path == "/api/action/build":
                self._send_json(handler, 202, self.start_build(payload))
            else:
                self._send_json(handler, 404, {"error": "not found"})
        except ValueError as exc:
            self._send_json(handler, 400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(handler, 500, {"error": str(exc)})

    def _send_events(self, handler):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Pragma", "no-store")
        handler.send_header("Connection", "keep-alive")
        handler.end_headers()
        try:
            while True:
                status = self._read_json(self.project_dir / "build" / "status.json")
                if status is None:
                    status = {"state": "idle", "progress": 0.0, "scene_id": "", "message": "", "profile": ""}
                blob = json.dumps(status).encode("utf-8")
                handler.wfile.write(b"data: " + blob + b"\n\n")
                handler.wfile.flush()
                time.sleep(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _send_media(self, handler, path):
        target = self.resolve_media(path)
        kind = {
            ".mp4": "video/mp4", ".gif": "image/gif", ".html": "text/html; charset=utf-8",
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webm": "video/webm", ".svg": "image/svg+xml",
            ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        }.get(target.suffix.lower(), "application/octet-stream")
        self._send_file(handler, target, kind)

    def _read_body(self, handler):
        length = int(handler.headers.get("Content-Length") or 0)
        if length < 0 or length > 2_000_000:
            raise ValueError("body is too large")
        if length == 0:
            return {}
        raw = handler.rfile.read(length)
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("body must be a JSON object")
        return data

    def _send_json(self, handler, code, payload):
        body = json.dumps(payload).encode("utf-8")
        handler.send_response(code)
        handler.send_header("Content-Type", "application/json; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def _send_file(self, handler, path, content_type):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        data = path.read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the 3-view Studio")
    parser.add_argument("manifest_path")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--slurm", action="store_true")
    args = parser.parse_args()
    StudioServer(args.manifest_path, host=args.host, port=args.port, slurm=args.slurm).serve()
