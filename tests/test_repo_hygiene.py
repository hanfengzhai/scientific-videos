from pathlib import Path
import re, subprocess


ROOT = Path(__file__).resolve().parents[1]
SIZE_LIMIT = 1 * 1024 * 1024
WHITELIST = {
    "examples/yield_surface/references/Chap14_Graphical_Representation_v03.pdf"}
MACHINE_PATTERNS = (
    re.compile(r"/home/[a-zA-Z0-9._-]+/"),
    re.compile(r"/Users/[a-zA-Z0-9._-]+/"),
    re.compile(r"[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+"),
    re.compile(r"\bm[1-4]\s+mac\b", re.IGNORECASE),
    re.compile(r"\bmac" + r"book\b", re.IGNORECASE),
    re.compile(r"\bm" + r"c[1-9]\b", re.IGNORECASE),
    re.compile(r"\bsher" + r"lock\b", re.IGNORECASE),
    re.compile(r"\bmar" + r"lowe\b", re.IGNORECASE),
    re.compile(r"ssh\s+-fN\s+-L\s+\S+\s+(?!<)[A-Za-z0-9._-]+"),
)
VIDEO_URL_RE = re.compile(
    r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)",
    re.IGNORECASE,
)


def _tracked_files():
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=str(ROOT),
        check=True, capture_output=True)
    names = [item.decode("utf-8") for item in result.stdout.split(b"\0") if item]
    return names


def test_git_ls_files_has_no_tex():
    tracked = _tracked_files()
    tex = [name for name in tracked if name.endswith(".tex")]
    assert tex == []


def test_src_has_no_hardcoded_plasticity_lecture():
    tracked = _tracked_files()
    hits = []
    for name in tracked:
        if not name.startswith("src/scivid/"):
            continue
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        if "plasticity_lecture" in text:
            hits.append(name)
    assert hits == []


def test_no_yield_surface_gpt_images():
    tracked = _tracked_files()
    hits = [name for name in tracked if "YieldSurface_GPT" in name]
    assert hits == []


def test_tracked_files_stay_under_one_mib():
    tracked = _tracked_files()
    oversized = []
    for name in tracked:
        if name in WHITELIST:
            continue
        path = ROOT / name
        size = path.stat().st_size
        if size > SIZE_LIMIT:
            oversized.append((name, size))
    assert oversized == []


def test_no_specific_machine_or_internal_host_names():
    tracked = _tracked_files()
    hits = []
    for name in tracked:
        path = ROOT / name
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".mp4", ".pdf", ".pptx"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for pattern in MACHINE_PATTERNS:
            if pattern.search(text):
                hits.append((name, pattern.pattern))
    assert hits == []


def test_video_scenes_contain_no_urls():
    scene_files = list((ROOT / "projects").glob("*/scenes/*.py")) + list((ROOT / "examples").glob("*/scenes/*.py"))
    assert scene_files, "Expected at least one video scene module"
    hits = []
    for path in scene_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        match = VIDEO_URL_RE.search(text)
        if match:
            hits.append((str(path.relative_to(ROOT)), match.group(0)))
    assert hits == []


def test_beat_linter_rejects_urls_in_video_text():
    from scivid.manifest import BeatLinter, SceneSpec, VideoManifest

    bad_scene = SceneSpec(
        id="s01_bad_url",
        kind="manim_2d",
        title="Closing",
        on_screen="Visit example.com for slides",
        beats=("Open https://github.com/example/repo now.",),
    )
    manifest = VideoManifest(
        slug="url_check", title="URL Check", mode="solo",
        voice_mode="cloned", theme="slate_3b1b", scenes=(bad_scene,),
    )
    linter = BeatLinter()
    issues = linter.lint(manifest)
    assert not linter.passed(issues)
    assert any("URL" in item.message for item in issues)
