from pathlib import Path
import json, shutil, subprocess
import pytest

from scivid.audio_ingest import Timeline, ZoomIngestor
from scivid.manim_runner import SCALE_MAX, SCALE_MIN, TimelineHelper
from scivid.manifest import ManifestLoader
from scivid.normalizer import AUDIO_RATE, ClipNormalizer
from scivid.themes import load_theme


ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(
    not FFMPEG or not FFPROBE, reason="ffmpeg is required for clip tests")


def _run(cmd):
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise AssertionError(result.stderr[-2000:] or "ffmpeg failed")
    return result


def _silent_clip(path, width=640, height=360, fps=24, duration=1.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        FFMPEG, "-y", "-f", "lavfi",
        "-i", f"color=c=black:s={width}x{height}:r={fps}:d={duration:.2f}",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])
    return path


def _tone_clip(path, width=640, height=360, fps=25, duration=1.0, color="blue"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _run([
        FFMPEG, "-y",
        "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.2f}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration:.2f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)])
    return path


def _copy_example(tmp_path):
    src = ROOT / "examples" / "yield_surface"
    dest = tmp_path / "yield_surface"
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("build", "*.mp4"))
    return dest / "video.yaml"


@needs_ffmpeg
def test_inject_silence_adds_48khz_stereo(tmp_path):
    src = _silent_clip(tmp_path / "silent.mp4")
    dst = tmp_path / "with_silence.mp4"
    normalizer = ClipNormalizer(width=640, height=360, fps=60)
    info = normalizer.probe(src)
    assert info["has_audio"] is False
    normalizer.inject_silence(src, dst)
    out = normalizer.probe(dst)
    assert out["has_audio"] is True
    assert out["sample_rate"] == AUDIO_RATE
    assert out["channels"] == 2


@needs_ffmpeg
def test_normalize_enforces_60fps_even_yuv420p(tmp_path):
    src = _tone_clip(tmp_path / "mismatch.mp4", width=640, height=360, fps=25)
    dst = tmp_path / "normalized.mp4"
    normalizer = ClipNormalizer(width=854, height=480, fps=60)
    normalizer.normalize(src, dst)
    info = normalizer.probe(dst)
    assert info["width"] == 854
    assert info["height"] == 480
    assert info["width"] % 2 == 0 and info["height"] % 2 == 0
    assert abs(info["fps"] - 60.0) < 0.05
    assert info["pix_fmt"] == "yuv420p"
    assert info["sample_rate"] == AUDIO_RATE


@needs_ffmpeg
def test_pip_filter_has_no_white_drawbox_and_uses_22_percent():
    normalizer = ClipNormalizer(width=1920, height=1080, fps=60)
    theme = load_theme("slate_3b1b")
    assert theme.zoom_pip_width == 0.22
    filt = normalizer.pip_filter(theme)
    assert "drawbox" not in filt
    assert "white" not in filt.lower()
    pip_w = int(1920 * 0.22)
    if pip_w % 2:
        pip_w -= 1
    assert f"scale={pip_w}:" in filt


@needs_ffmpeg
def test_normalize_silent_clip_handles_neg_inf_loudness(tmp_path):
    src = tmp_path / "silent_only.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=0x11151C:s=320x180:r=24:d=1.0",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
        check=True, capture_output=True)
    dst = tmp_path / "norm_silent.mp4"
    normalizer = ClipNormalizer(width=640, height=360, fps=30)
    normalizer.normalize(src, dst)
    info = normalizer.probe(dst)
    assert info["has_audio"] is True
    assert info["sample_rate"] == 48000
    assert info["width"] == 640 and info["height"] == 360
    assert info["pix_fmt"] == "yuv420p"


@needs_ffmpeg
def test_composite_pip_writes_even_yuv420p(tmp_path):
    base = _tone_clip(tmp_path / "base.mp4", width=640, height=360, fps=30, color="black")
    cam = _tone_clip(tmp_path / "cam.mp4", width=320, height=180, fps=30, color="red")
    dst = tmp_path / "pip.mp4"
    normalizer = ClipNormalizer(width=640, height=360, fps=60)
    normalizer.composite_pip(base, cam, dst, load_theme("paper_light"))
    info = normalizer.probe(dst)
    assert info["width"] == 640 and info["height"] == 360
    assert info["pix_fmt"] == "yuv420p"
    assert abs(info["fps"] - 60.0) < 0.05


@needs_ffmpeg
def test_zoom_ingestor_retake_selects_take_2(tmp_path):
    yaml_path = _copy_example(tmp_path)
    manifest = ManifestLoader(yaml_path).load()
    source = _tone_clip(
        yaml_path.parent / "zoom" / "screen.mp4",
        width=640, height=360, fps=30, duration=8.0)
    transcript = yaml_path.parent / "zoom" / "screen.vtt"
    transcript.write_text(
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.200\n"
        "Plastic flow stays after unload\n\n"
        "00:00:01.200 --> 00:00:02.000\n"
        "RETAKE s01_plastic\n\n"
        "00:00:02.000 --> 00:00:03.200\n"
        "Plastic flow stays after unload\n\n"
        "00:00:03.200 --> 00:00:04.400\n"
        "A yield surface splits the stresses\n\n"
        "00:00:04.400 --> 00:00:05.400\n"
        "von Mises uses distortional energy\n\n"
        "00:00:05.400 --> 00:00:06.400\n"
        "Tresca uses the largest shear\n\n"
        "00:00:06.400 --> 00:00:07.200\n"
        "Cylinder versus hexagon in 3D\n\n"
        "00:00:07.200 --> 00:00:08.000\n"
        "Pick the surface that fits the metal\n",
        encoding="utf-8")
    timeline = ZoomIngestor(manifest, source, transcript=transcript, fps=60).ingest()
    cue = timeline.cue("s01_plastic")
    assert cue.retake_selected == "take_2"
    assert cue.duration > 0.0
    saved = Timeline.load(yaml_path.parent / "build" / "timeline.json")
    assert saved.cue("s01_plastic").retake_selected == "take_2"
    payload = json.loads((yaml_path.parent / "build" / "timeline.json").read_text(encoding="utf-8"))
    row = payload["cues"][0]
    for key in ("cue_id", "duration_s", "start_s", "end_s", "speaker", "clip_path", "retake_selected"):
        assert key in row


def test_timeline_helper_clamps_scale_to_range(tmp_path):
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps({"cues": [{
        "cue_id": "s01", "duration_s": 2.0, "start_s": 0.0, "end_s": 2.0,
        "speaker": "host", "clip_path": "clip.mp4", "retake_selected": "take_1"}]}),
        encoding="utf-8")
    helper = TimelineHelper(path, default_s=8.0)
    duration = helper.cue_duration("s01")
    assert duration == 2.0
    short = helper.scaled_run_time(2.0, duration)
    assert short / 2.0 == pytest.approx(SCALE_MIN)
    long = helper.scaled_run_time(2.0, 40.0)
    assert long / 2.0 == pytest.approx(SCALE_MAX)
    mid = helper.scaled_run_time(2.0, 8.0)
    scale = mid / 2.0
    assert SCALE_MIN <= scale <= SCALE_MAX


def test_manim_runner_enforces_latex_tex_not_pango_text():
    from pathlib import Path
    from scivid.manim_runner import _escape_latex_text
    from scivid.voice import EdgeTtsVoice, F5TtsVoice, PrebuiltVoice, load_voice_backend

    src = (Path(__file__).resolve().parents[1] / "src" / "scivid" / "manim_runner.py").read_text(encoding="utf-8")
    assert "manim.Text(" not in src
    assert "manim.Tex(" in src
    assert _escape_latex_text("100% H_2 & O") == r"100\% H\_2 \& O"
    assert isinstance(load_voice_backend("edge_tts"), EdgeTtsVoice)
    assert isinstance(load_voice_backend("f5_tts"), F5TtsVoice)
    assert isinstance(load_voice_backend("prebuilt"), PrebuiltVoice)


def test_f5_tts_voice_resolves_sidecar_and_validates_inputs(tmp_path):
    from scivid.cli import SciVidCLI
    from scivid.voice import F5TtsVoice, PrebuiltVoice

    ref_wav = tmp_path / "speaker_ref.wav"
    ref_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    ref_txt = tmp_path / "speaker_ref.txt"
    ref_txt.write_text("Hello world sample sentence.\n", encoding="utf-8")

    backend = F5TtsVoice(ref_audio=str(ref_wav), speed=0.95)
    resolved_audio, resolved_text = backend.resolve_reference(speaker="host")
    assert resolved_audio == ref_wav
    assert resolved_text == "Hello world sample sentence."

    with pytest.raises(ValueError, match="voice reference clip is required"):
        F5TtsVoice(ref_audio="").resolve_reference()
    with pytest.raises(ValueError, match="missing voice reference clip"):
        F5TtsVoice(ref_audio=str(tmp_path / "missing.wav")).resolve_reference()
    with pytest.raises(ValueError, match="real human voice and cloned voice"):
        backend.synthesize(
            "test", 3.0, tmp_path / "out.wav",
            voice_kind="cloned", voice_sources=("human", "cloned"))

    pre_dir = tmp_path / "pre"
    pre_dir.mkdir()
    src_wav = pre_dir / "s01_voice.wav"
    src_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    out_wav = tmp_path / "dst" / "s01_voice.wav"
    prebuilt = PrebuiltVoice(voice_dir=str(pre_dir))
    res = prebuilt.synthesize("hello", 2.0, out_wav, voice_kind="cloned", voice_sources=("cloned",))
    assert out_wav.is_file()
    assert res["backend"] == "prebuilt"

    parsed = SciVidCLI(["voice", "video.yaml", "--voice", "f5_tts", "--voice-ref", str(ref_wav)]).parser.parse_args(
        ["voice", "video.yaml", "--voice", "f5_tts", "--voice-ref", str(ref_wav)])
    assert parsed.command == "voice"
    assert parsed.voice == "f5_tts"
    assert parsed.voice_ref == str(ref_wav)


@needs_ffmpeg
def test_sentence_beats_write_exact_timings_json(tmp_path):
    from scivid.assembler import MasterAssembler
    from scivid.manifest import SceneSpec, VideoManifest

    proj = tmp_path / "demo_beats"
    proj.mkdir()
    scene = SceneSpec(
        id="s01_intro", kind="manim_2d", title="Open clearly",
        duration_s=6.0, speaker="host", voice_kind="cloned",
        voice_sources=("cloned",), on_screen="Simple words build flow",
        beats=("First short sentence.", "Second linked sentence."))
    assert scene.narration == "First short sentence. Second linked sentence."
    manifest = VideoManifest(
        slug="demo_beats", title="Demo Beats", mode="solo",
        voice_mode="cloned", theme="slate_3b1b", scenes=(scene,),
        path=str(proj / "video.yaml"))
    asm = MasterAssembler(manifest, profile="proxy", voice_backend="silent", fit_voice=True)
    tl = asm.synthesize_voices()
    beats_json = proj / "build" / "scenes" / "s01_intro_beats.json"
    assert beats_json.is_file()
    payload = json.loads(beats_json.read_text(encoding="utf-8"))
    assert len(payload["beats"]) == 2
    assert payload["beats"][0]["start_s"] == pytest.approx(0.14, abs=0.02)
    assert payload["beats"][1]["start_s"] > payload["beats"][0]["end_s"]
    assert tl.cue("s01_intro").duration_s > 4.0
    srt_path, _ = asm.write_subtitles(tl)
    srt_text = srt_path.read_text(encoding="utf-8")
    assert "First short sentence." in srt_text
    assert "Second linked sentence." in srt_text


def test_scientific_tts_pronunciation_normalization():
    from scivid.voice import _pronounce_for_tts

    spoken = (
        "Backward Euler, Fourier, Crank-Nicolson, and Courant-Friedrichs-Lewy "
        "solve PDEs with matrix A and u sub x x using 64-bit step h for Cauchy."
    )
    out = _pronounce_for_tts(spoken)
    assert "Oiler" in out
    assert "Foor-yay" in out
    assert "Crank Nicholson" in out
    assert "Koo-rahnt Freed-riks Lay-vee" in out
    assert "P D E's" in out
    assert "matrix A" in out
    assert "sixty-four-bit" in out
    assert "u sub double x" in out
    assert "aitch" in out
    assert "Co-shee" in out
    assert "Euler" not in out


def test_caption_wrapper_respects_phrase_boundaries_and_two_line_limit():
    from scivid.assembler import MasterAssembler

    samples = [
        "Watching waves stay calm or blow up makes even more sense when you change the grid spacing and time step yourself.",
        "Moving those four neighbors over and dividing by four shows each temperature u sub i j equals the average of its four neighbors plus a quarter of h squared times heat f sub i j.",
        "Only three center diagonals hold numbers, so this tridiagonal matrix solves in one fast forward-and-back sweep, and the same rule extends to a flat plate.",
        "Whether this explicit step stays smooth depends on one ratio r, spread rate alpha times time step delta t over grid spacing h squared.",
        "An implicit step like Backward Euler fixes this by linking future neighbors together, solving a fast tridiagonal system with that same three-diagonal pattern.",
    ]
    for sentence in samples:
        chunks = MasterAssembler._wrap_caption_chunks(sentence, 0.0, 6.0)
        assert len(chunks) >= 2
        rejoined = " ".join(c[2].replace("\n", " ") for c in chunks)
        assert rejoined == sentence
        for _, _, text in chunks:
            lines = text.split("\n")
            assert len(lines) <= 2
            assert all(len(line) <= 44 for line in lines)
            assert not lines[0].endswith((" blow", " each", " tridiagonal", " sub", " matrix", " the", " delta", " Backward", " two"))


def test_compress_internal_pauses_shortens_long_mid_beat_silence(tmp_path):
    import numpy as np
    import wave
    from scivid.voice import compress_internal_pauses

    sr = 48000
    t = np.linspace(0.0, 0.30, int(0.30 * sr), endpoint=False)
    tone = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    silence = np.zeros(int(0.45 * sr), dtype=np.float32)
    mono = np.concatenate([tone, silence, tone])
    stereo = np.stack([mono, mono], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wav_path = tmp_path / "laggy.wav"
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())

    n_fixed = compress_internal_pauses(wav_path, max_pause_s=0.19, keep_pause_s=0.135)
    assert n_fixed == 1
    with wave.open(str(wav_path), "rb") as handle:
        dur_after = handle.getnframes() / float(handle.getframerate())
    # Original was 1.05s (0.30 + 0.45 + 0.30); compressed should be ~0.735s
    assert 0.70 <= dur_after <= 0.78


@needs_ffmpeg
def test_concat_copy_produces_zero_start_offset_and_matched_av_duration(tmp_path):
    from scivid.assembler import MasterAssembler
    from scivid.manifest import SceneSpec, VideoManifest

    proj = tmp_path / "join_sync"
    proj.mkdir()
    c1 = _tone_clip(proj / "c1.mp4", width=640, height=360, fps=60, duration=1.5, color="black")
    c2 = _tone_clip(proj / "c2.mp4", width=640, height=360, fps=60, duration=1.5, color="blue")
    scene = SceneSpec(
        id="s01", kind="manim_2d", title="One", duration_s=3.0,
        speaker="host", voice_kind="cloned", voice_sources=("cloned",),
        on_screen="Simple line", beats=("Simple line.",))
    manifest = VideoManifest(
        slug="join_sync", title="Join Sync", mode="solo",
        voice_mode="cloned", theme="slate_3b1b", scenes=(scene,),
        path=str(proj / "video.yaml"))
    asm = MasterAssembler(manifest, profile="proxy", voice_backend="silent")
    asm.build_dir.mkdir(parents=True, exist_ok=True)
    out = proj / "joined.mp4"
    asm._concat_copy([c1, c2], out)
    res = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "stream=codec_type,start_time,duration", "-of", "json", str(out)],
        check=True, capture_output=True, text=True)
    streams = {s["codec_type"]: s for s in json.loads(res.stdout)["streams"]}
    assert float(streams["video"]["start_time"]) == pytest.approx(0.0, abs=0.005)
    assert float(streams["audio"]["start_time"]) == pytest.approx(0.0, abs=0.005)
    assert abs(float(streams["video"]["duration"]) - float(streams["audio"]["duration"])) < 0.04
