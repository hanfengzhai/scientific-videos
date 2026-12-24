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
