from pathlib import Path
import pytest

from scivid.manifest import BeatLinter, ManifestLoader, SceneSpec, SlideSpec, VideoManifest


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    ROOT / "templates" / "research_paper" / "video.yaml",
    ROOT / "templates" / "ta_concept" / "video.yaml",
    ROOT / "examples" / "yield_surface" / "video.yaml")


def _scene(**kwargs):
    payload = {
        "id": "s01", "kind": "slide_zoom", "title": "Short beat",
        "duration_s": 8.0, "speaker": "host", "voice_kind": "human",
        "voice_sources": ("human",), "beat_kind": "standard",
        "on_screen": "Short beat", "equation": "",
        "slide": SlideSpec(title="Short beat", body="Short beat")}
    payload.update(kwargs)
    return SceneSpec(**payload)


def _manifest(scene):
    return VideoManifest(
        slug="lint_case", title="Lint case", mode="solo",
        voice_mode="solo_human", theme="slate_3b1b", scenes=(scene,))


@pytest.mark.parametrize("path", MANIFESTS)
def test_shipped_manifests_load_and_pass_linter(path):
    manifest = ManifestLoader(path).load()
    issues = BeatLinter().lint(manifest)
    assert manifest.scenes
    assert BeatLinter().passed(issues)
    assert all(item.level in ("PASS", "WARN") for item in issues)


def test_soft_word_cap_warns_above_twelve():
    text = "one two three four five six seven eight nine ten eleven twelve thirteen"
    issues = BeatLinter().lint(_manifest(_scene(on_screen=text, title=text)))
    assert any(item.level == "WARN" and "soft cap 12" in item.message for item in issues)
    assert BeatLinter().passed(issues)


def test_standard_hard_cap_fails_above_sixteen():
    text = " ".join(["word"] * 17)
    issues = BeatLinter().lint(_manifest(_scene(on_screen=text, title=text)))
    assert any(item.level == "FAIL" and "hard cap 16" in item.message for item in issues)
    assert not BeatLinter().passed(issues)


def test_worked_example_hard_cap_fails_above_twenty_four():
    text = " ".join(["word"] * 25)
    issues = BeatLinter().lint(_manifest(_scene(
        on_screen=text, title=text, beat_kind="worked_example")))
    assert any(item.level == "FAIL" and "hard cap 24" in item.message for item in issues)
    assert not BeatLinter().passed(issues)


def test_worked_example_allows_twenty_four_words():
    text = " ".join(["word"] * 24)
    issues = BeatLinter().lint(_manifest(_scene(
        on_screen=text, title=text, beat_kind="worked_example")))
    assert not any(item.level == "FAIL" for item in issues)


def test_two_equations_fail():
    issues = BeatLinter().lint(_manifest(_scene(
        equation=r"\sigma_Y",
        slide=SlideSpec(title="Short beat", body="Short beat", equation=r"\tau_Y"))))
    assert any(item.level == "FAIL" and "equations" in item.message for item in issues)
    assert not BeatLinter().passed(issues)


def test_mixed_human_and_cloned_voice_fails():
    issues = BeatLinter().lint(_manifest(_scene(
        voice_kind="human", voice_sources=("human", "cloned"))))
    assert any(item.level == "FAIL" and "cloned" in item.message for item in issues)
    assert not BeatLinter().passed(issues)


def test_loader_rejects_unknown_mode(tmp_path):
    src = ROOT / "examples" / "yield_surface" / "video.yaml"
    raw = src.read_text(encoding="utf-8").replace("mode: solo", "mode: trio", 1)
    path = tmp_path / "video.yaml"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="unknown mode"):
        ManifestLoader(path).load()


def test_complex_words_fail_in_on_screen_and_beats():
    scene = _scene(
        on_screen="We utilize a closed-form rule",
        title="We utilize a closed-form rule",
        beats=("The temperature obeys the law and propagates outward.",),
    )
    issues = BeatLinter().lint(_manifest(scene))
    fails = [item.message for item in issues if item.level == "FAIL"]
    assert not BeatLinter().passed(issues)
    assert any("utilize" in msg and "'use'" in msg for msg in fails)
    assert any("closed-form" in msg and "'exact'" in msg for msg in fails)
    assert any("obeys" in msg and "'follows'" in msg for msg in fails)
    assert any("propagates" in msg and "'spreads'" in msg for msg in fails)
    assert any("outward" in msg and "'out'" in msg for msg in fails)


def test_simplest_word_replacements_pass():
    scene = _scene(
        on_screen="We use an exact rule",
        title="We use an exact rule",
        beats=(r"The temperature follows the law and spreads out when $\exists x$.",),
    )
    issues = BeatLinter().lint(_manifest(scene))
    assert BeatLinter().passed(issues)
    assert all(item.level != "FAIL" for item in issues)


def test_duo_conversation_beats_parse_and_roundtrip(tmp_path):
    scene = SceneSpec(
        id="s01_duo", kind="manim_2d", title="Team intro",
        duration_s=20.0, speaker="host", voice_kind="cloned",
        on_screen="Heat moves along a thin bar",
        beats=(
            {"speaker": "host", "text": "Imagine heating the middle of a thin metal bar."},
            {"speaker": "co_author", "text": "Right away, heat flows out toward both cold ends."},
        ),
    )
    assert scene.beats == (
        "Imagine heating the middle of a thin metal bar.",
        "Right away, heat flows out toward both cold ends.",
    )
    assert scene.beat_speakers == ("host", "co_author")
    assert scene.beat_speaker(0) == "host"
    assert scene.beat_speaker(1) == "co_author"
    manifest = VideoManifest(
        slug="duo_case", title="Duo case", mode="duo_conversation",
        voice_mode="duo_conversation", theme="slate_3b1b", scenes=(scene,))
    yaml_path = tmp_path / "video.yaml"
    ManifestLoader(yaml_path).save(manifest)
    reloaded = ManifestLoader(yaml_path).load()
    assert reloaded.scenes[0].beats == scene.beats
    assert reloaded.scenes[0].beat_speakers == ("host", "co_author")
    assert BeatLinter().passed(BeatLinter().lint(reloaded))
