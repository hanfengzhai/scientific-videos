from pathlib import Path
import json, shutil, threading, time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from studio.server import StudioServer


ROOT = Path(__file__).resolve().parents[1]


def _copy_example(tmp_path):
    src = ROOT / "examples" / "yield_surface"
    dest = tmp_path / "yield_surface"
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("build", "*.mp4"))
    return dest / "video.yaml"


def _start(yaml_path):
    server = StudioServer(yaml_path, host="127.0.0.1", port=0)
    server.bind()
    thread = threading.Thread(target=server.httpd.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.05)
    return server, thread


def _stop(server):
    server.httpd.shutdown()
    server.httpd.server_close()


def _get(url):
    with urlopen(url, timeout=5) as handle:
        return handle.status, handle.read(), handle.headers.get("Content-Type", "")


def _post(url, payload):
    body = json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    with urlopen(request, timeout=5) as handle:
        return handle.status, json.loads(handle.read().decode("utf-8"))


def test_studio_serves_index_and_project(tmp_path):
    yaml_path = _copy_example(tmp_path)
    server, _thread = _start(yaml_path)
    try:
        base = f"http://127.0.0.1:{server.port}"
        status, body, content_type = _get(base + "/")
        assert status == 200
        assert "text/html" in content_type
        page = body.decode("utf-8")
        assert "Storyboard" in page
        assert "Cue cards" in page
        assert "Preview" in page
        status, body, _ = _get(base + "/prompt-cards")
        assert status == 200
        cards = body.decode("utf-8")
        assert "Say RETAKE" in cards
        status, body, _ = _get(base + "/api/project")
        assert status == 200
        payload = json.loads(body.decode("utf-8"))
        assert payload["manifest"]["slug"] == "yield_surface"
        assert payload["lint"]
        assert "proxies" in payload
        assert "youtube" in payload
    finally:
        _stop(server)


def test_studio_post_project_validates_and_saves(tmp_path):
    yaml_path = _copy_example(tmp_path)
    server, _thread = _start(yaml_path)
    try:
        base = f"http://127.0.0.1:{server.port}"
        _status, body, _ = _get(base + "/api/project")
        payload = json.loads(body.decode("utf-8"))
        manifest = payload["manifest"]
        manifest["title"] = "Yield surfaces in principal stress space"
        status, saved = _post(base + "/api/project", manifest)
        assert status == 200
        assert saved["ok"] is True
        assert saved["manifest"]["title"] == "Yield surfaces in principal stress space"
        reloaded = yaml_path.read_text(encoding="utf-8")
        assert "Yield surfaces in principal stress space" in reloaded
        bad = dict(manifest)
        bad["mode"] = "trio"
        try:
            _post(base + "/api/project", bad)
            raise AssertionError("invalid mode should fail")
        except HTTPError as exc:
            assert exc.code == 400
    finally:
        _stop(server)


def test_studio_rejects_media_path_traversal(tmp_path):
    yaml_path = _copy_example(tmp_path)
    secret = yaml_path.parent / "build"
    secret.mkdir(parents=True, exist_ok=True)
    (secret / "note.mp4").write_bytes(b"not-a-real-video")
    server, _thread = _start(yaml_path)
    try:
        base = f"http://127.0.0.1:{server.port}"
        for path in ("/media/../video.yaml", "/media/../../README.md", "/media/%2e%2e/video.yaml"):
            try:
                _get(base + path)
                raise AssertionError(f"traversal should fail: {path}")
            except HTTPError as exc:
                assert exc.code in (403, 404)
        try:
            server.resolve_media("/media/../video.yaml")
            raise AssertionError("resolve_media should reject parent paths")
        except ValueError:
            pass
    finally:
        _stop(server)
