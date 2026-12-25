from pathlib import Path
import json, os, shutil, subprocess, sys

from scivid.manifest import load_profile
from scivid.normalizer import even_size, hex_to_ffmpeg
from scivid.themes import load_theme


LMODERN_PREAMBLE = (
    "\\usepackage[T1]{fontenc}\n"
    "\\usepackage{lmodern}\n"
    "\\usepackage{amsmath,amssymb}\n"
)
FONT_NAME = "Latin Modern Roman"
FONT_SIZE = 44
SCALE_MIN = 0.75
SCALE_MAX = 1.35


def _tex_bin_dirs():
    dirs = []
    tiny = Path.home() / ".TinyTeX" / "bin" / "x86_64-linux"
    if tiny.is_dir():
        dirs.append(str(tiny))
    for tool in ("dvisvgm", "pdflatex", "latex"):
        found = shutil.which(tool)
        if found:
            parent = str(Path(found).resolve().parent)
            if parent not in dirs:
                dirs.append(parent)
    return dirs


def _escape_latex_text(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}"}
    return "".join(replacements.get(ch, ch) for ch in str(text))


def _which_optional(name):
    return shutil.which(name) or ""


def _smooth_clamp(value, lo, hi):
    value = float(value)
    lo = float(lo)
    hi = float(hi)
    if hi < lo:
        raise ValueError("clamp bounds are reversed")
    if value <= lo:
        return lo
    if value >= hi:
        return hi
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)
    if half <= 0.0:
        return lo
    t = (value - mid) / half
    eased = mid + half * (1.5 * t - 0.5 * t * t * t)
    if eased < lo:
        return lo
    if eased > hi:
        return hi
    return eased


class TimelineHelper:
    def __init__(self, timeline_path=None, default_s=8.0):
        self.timeline_path = Path(timeline_path) if timeline_path else None
        self.default_s = float(default_s)
        if self.default_s <= 0.0:
            raise ValueError("default_s must be positive")
        self.cues = {}
        self._load()

    def cue_duration(self, scene_id, default_s=None):
        fallback = self.default_s if default_s is None else float(default_s)
        if fallback <= 0.0:
            raise ValueError("default duration must be positive")
        row = self.cues.get(str(scene_id))
        if not row:
            return fallback
        duration = float(row.get("duration_s", fallback))
        if duration <= 0.0:
            return fallback
        return duration

    def scaled_run_time(self, base_s, target_s):
        base_s = float(base_s)
        target_s = float(target_s)
        if base_s <= 0.0:
            raise ValueError("base_s must be positive")
        if target_s <= 0.0:
            raise ValueError("target_s must be positive")
        scale = target_s / self.default_s
        scale = _smooth_clamp(scale, SCALE_MIN, SCALE_MAX)
        return base_s * scale

    def _load(self):
        if self.timeline_path is None or not self.timeline_path.is_file():
            return
        with open(self.timeline_path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        rows = raw.get("cues") if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            raise ValueError("timeline.json must contain a cue list")
        for item in rows:
            if not isinstance(item, dict):
                continue
            cue_id = str(item.get("cue_id", "")).strip()
            if cue_id:
                self.cues[cue_id] = item


class ManimSceneBuilder:
    def __init__(self, manifest, tokens=None, profile="proxy"):
        self.manifest = manifest
        self.tokens = tokens or load_theme(manifest.theme)
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.manim_dir = self.build_dir / "manim"

    def latex_preamble(self):
        return LMODERN_PREAMBLE

    def style_payload(self):
        payload = self.tokens.as_dict()
        payload["preamble"] = self.latex_preamble()
        payload["font_size"] = FONT_SIZE
        return payload

    def write_style_json(self):
        self.manim_dir.mkdir(parents=True, exist_ok=True)
        path = self.manim_dir / "style_tokens.json"
        tmp = self.manim_dir / f".style_tokens.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.style_payload(), handle, indent=2)
        os.replace(tmp, path)
        print(f"---> saved data: {path}")
        return path

    def timeline_path(self):
        return self.build_dir / "timeline.json"

    def resolve_scene_file(self, scene):
        spec = (scene.manim_scene or "").strip()
        if not spec:
            return None, "TitleEquationScene"
        if ":" in spec:
            rel, class_name = spec.split(":", 1)
        else:
            rel, class_name = spec, ""
        path = Path(rel)
        if not path.is_absolute():
            path = self.project_dir / path
        if not class_name:
            class_name = "TitleEquationScene"
        return path, class_name

    def write_fallback_module(self, scene):
        self.manim_dir.mkdir(parents=True, exist_ok=True)
        path = self.manim_dir / f"{scene.id}_fallback.py"
        title = (scene.on_screen or scene.title or scene.id).replace("\\", "\\\\").replace('"', '\\"')
        equation = (scene.equation or scene.slide.equation or "").replace("\\", "\\\\").replace('"', '\\"')
        text = (
            "from scivid.manim_runner import TitleEquationScene\n\n"
            "class TitleEquationSceneBeat(TitleEquationScene):\n"
            f"    scene_id = {scene.id!r}\n"
            f"    default_duration_s = {float(scene.duration_s)!r}\n"
            f"    headline = \"{title}\"\n"
            f"    equation = \"{equation}\"\n"
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"---> saved data: {path}")
        return path, "TitleEquationSceneBeat"

    def scene_env(self, scene, duration_s, style_path):
        env = os.environ.copy()
        env["SCIVID_PROJECT_DIR"] = str(self.project_dir)
        env["SCIVID_TIMELINE"] = str(self.timeline_path())
        env["SCIVID_BEATS_JSON"] = str(self.build_dir / "scenes" / f"{scene.id}_beats.json")
        env["SCIVID_STYLE_JSON"] = str(style_path)
        env["SCIVID_SCENE_ID"] = scene.id
        env["SCIVID_DURATION_S"] = f"{float(duration_s):.6f}"
        env["SCIVID_THEME"] = self.tokens.name
        src_root = str(Path(__file__).resolve().parents[1])
        proj_root = str(self.project_dir)
        old = env.get("PYTHONPATH", "")
        parts = [src_root, proj_root] + ([old] if old else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        tex_dirs = _tex_bin_dirs()
        if tex_dirs:
            cur_path = env.get("PATH", "")
            env["PATH"] = os.pathsep.join(tex_dirs) + (os.pathsep + cur_path if cur_path else "")
        return env


class ManimRunner:
    def __init__(self, manifest, profile="proxy", tokens=None):
        self.manifest = manifest
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.tokens = tokens or load_theme(manifest.theme)
        self.builder = ManimSceneBuilder(manifest, tokens=self.tokens, profile=self.profile)
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.manim_dir = self.build_dir / "manim"

    def manim_available(self):
        if _which_optional("manim"):
            return True
        try:
            import manim  # noqa: F401
            return True
        except ImportError:
            return False

    def render_all(self, dry_fallback=False):
        self.manim_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for scene in self.manifest.scenes:
            if not str(scene.kind).startswith("manim"):
                continue
            outputs.append(self.render_scene(scene, duration_s=scene.duration_s, dry_fallback=dry_fallback))
        return outputs

    def render_scene(self, scene, duration_s=None, dry_fallback=False):
        duration = float(scene.duration_s if duration_s is None else duration_s)
        dst = self.manim_dir / f"{scene.id}.mp4"
        self.manim_dir.mkdir(parents=True, exist_ok=True)
        if dry_fallback or not self.manim_available():
            return self.make_animated_card(dst, duration, title=scene.on_screen or scene.title)
        try:
            return self._render_manim(scene, duration, dst)
        except Exception as exc:
            print(f"[manim error] {scene.id}: {exc}", file=sys.stderr)
            return self.make_animated_card(dst, duration, title=scene.on_screen or scene.title)

    def make_animated_card(self, dst, duration_s, title=""):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = _which_optional("ffmpeg")
        if not ffmpeg:
            raise ValueError("ffmpeg is required for the theme card fallback")
        width = even_size(self.profile.width)
        height = even_size(self.profile.height)
        fps = int(self.profile.fps)
        dur = max(0.4, float(duration_s))
        fade = min(0.45, 0.25 * dur)
        color = hex_to_ffmpeg(self.tokens.bg)
        fade_out_start = max(0.0, dur - fade)
        vf = (
            f"fade=t=in:st=0:d={fade:.3f},"
            f"fade=t=out:st={fade_out_start:.3f}:d={fade:.3f}"
        )
        cmd = [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={dur:.4f}",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-vf", vf, "-t", f"{dur:.4f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.profile.crf),
            "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest",
            "-movflags", "+faststart", str(dst)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg animated card failed")
        print(f"---> saved video: {dst}")
        return dst

    def _render_manim(self, scene, duration_s, dst):
        style_path = self.builder.write_style_json()
        scene_path, class_name = self.builder.resolve_scene_file(scene)
        if scene_path is None or not scene_path.is_file():
            scene_path, class_name = self.builder.write_fallback_module(scene)
        media_dir = self.manim_dir / "media" / scene.id
        media_dir.mkdir(parents=True, exist_ok=True)
        quality = "-ql" if self.profile.name == "proxy" else "-qh"
        manim_bin = _which_optional("manim")
        if manim_bin:
            cmd = [
                manim_bin, quality, "--format", "mp4", "--media_dir", str(media_dir),
                str(scene_path), class_name]
        else:
            python = _which_optional("python3") or _which_optional("python")
            if not python:
                raise ValueError("manim is installed without a python executable")
            cmd = [
                python, "-m", "manim", quality, "--format", "mp4",
                "--media_dir", str(media_dir), str(scene_path), class_name]
        env = self.builder.scene_env(scene, duration_s, style_path)
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(self.project_dir))
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "manim render failed")
        found = self._find_rendered_mp4(media_dir, class_name)
        if found is None:
            raise ValueError(f"manim wrote no mp4 for {scene.id}")
        shutil.copy2(found, dst)
        print(f"---> saved video: {dst}")
        return dst

    def _find_rendered_mp4(self, media_dir, class_name):
        matches = [
            p for p in sorted(Path(media_dir).rglob(f"{class_name}.mp4"))
            if "partial_movie_files" not in p.parts and p.stat().st_size > 1024]
        if matches:
            return matches[-1]
        matches = [
            p for p in sorted(Path(media_dir).rglob("*.mp4"))
            if "partial_movie_files" not in p.parts and p.stat().st_size > 1024]
        if matches:
            return matches[-1]
        return None


def _load_style_tokens():
    path = os.environ.get("SCIVID_STYLE_JSON", "")
    if path and Path(path).is_file():
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, dict):
            return raw
    theme_name = os.environ.get("SCIVID_THEME", "slate_3b1b")
    try:
        return load_theme(theme_name).as_dict()
    except ValueError:
        return load_theme("slate_3b1b").as_dict()


def _load_timeline_helper(default_s):
    path = os.environ.get("SCIVID_TIMELINE", "")
    duration = float(os.environ.get("SCIVID_DURATION_S", default_s) or default_s)
    return TimelineHelper(path if path else None, default_s=duration)


def _load_beats_timings():
    path = os.environ.get("SCIVID_BEATS_JSON", "")
    if path and Path(path).is_file():
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        rows = raw.get("beats") if isinstance(raw, dict) else raw
        if isinstance(rows, list):
            return rows
    return []


def _hex_to_manim(manim, color):
    return manim.ManimColor(color)


_SCENE_CLASSES = None


def _import_manim():
    try:
        import manim
    except ImportError as exc:
        raise ValueError("manim is required to construct SciVid scenes") from exc
    return manim


def _apply_lmodern(manim):
    template = manim.TexTemplate()
    template.add_to_preamble(LMODERN_PREAMBLE)
    manim.config.tex_template = template
    return template


def _build_scene_classes():
    manim = _import_manim()
    _apply_lmodern(manim)

    class SciVidScene(manim.Scene):
        scene_id = ""
        default_duration_s = 8.0

        def setup(self):
            self.tokens = _load_style_tokens()
            self.scene_id = self.scene_id or os.environ.get("SCIVID_SCENE_ID", "") or self.__class__.__name__
            self.timeline = _load_timeline_helper(self.default_duration_s)
            self.beats = _load_beats_timings()
            self.camera.background_color = _hex_to_manim(manim, self.tokens["bg"])
            self._used_s = 0.0
            self._ambient_active = False
            self.font_name = FONT_NAME
            self.font_size = int(self.tokens.get("font_size", FONT_SIZE))

        def begin_ambient_camera_rotation(self, rate=0.02, about="theta"):
            self._ambient_active = True
            return super().begin_ambient_camera_rotation(rate=rate, about=about)

        def stop_ambient_camera_rotation(self, about="theta"):
            self._ambient_active = False
            return super().stop_ambient_camera_rotation(about=about)

        def get_moving_mobjects(self, *animations):
            if getattr(self, "_ambient_active", False) or len(self.updaters) > 0:
                return self.get_mobject_family_members()
            return super().get_moving_mobjects(*animations)

        def beat_window(self, idx, total_beats=4):
            if 0 <= int(idx) < len(self.beats):
                row = self.beats[int(idx)]
                return float(row["start_s"]), float(row["end_s"])
            total = max(1, int(total_beats))
            usable = max(3.0, self.cue_seconds() - 0.90)
            step = usable / total
            start = 0.35 + int(idx) * step
            return start, start + step

        def play_to(self, target_s, *animations, min_s=0.20, **kwargs):
            dt = max(float(min_s), float(target_s) - self._used_s)
            if animations:
                self.play(*animations, run_time=dt, **kwargs)
            else:
                self.wait(dt, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
            self._used_s += dt
            return dt

        def play_for_beat(self, idx, *animations, total_beats=4, frac=1.0, min_s=0.20, max_anim_s=1.50, **kwargs):
            start_s, end_s = self.beat_window(idx, total_beats=total_beats)
            target_s = start_s + float(frac) * (end_s - start_s)
            dt = max(float(min_s), float(target_s) - self._used_s)
            if animations:
                if max_anim_s is not None and dt > float(max_anim_s):
                    anim_dt = float(max_anim_s)
                    self.play(*animations, run_time=anim_dt, **kwargs)
                    self._used_s += anim_dt
                    rem = dt - anim_dt
                    min_frame_s = max(0.05, 1.5 / max(1.0, float(getattr(self.camera, "frame_rate", 30))))
                    if rem >= min_frame_s:
                        self.wait(rem, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
                        self._used_s += rem
                    return dt
                self.play(*animations, run_time=dt, **kwargs)
            else:
                self.wait(dt, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
            self._used_s += dt
            return dt

        def fade_out_at_end(self, *animations, fade_s=0.75, margin_s=0.12):
            t_end = self.cue_seconds() - float(margin_s)
            hold_until = t_end - float(fade_s)
            if hold_until > self._used_s + 0.05:
                self.play_to(hold_until)
            if animations:
                self.play_to(t_end, *animations)
            self.pad_to_cue()

        def ink(self):
            return _hex_to_manim(manim, self.tokens["ink"])

        def accent(self):
            return _hex_to_manim(manim, self.tokens["accent"])

        def accent_alt(self):
            return _hex_to_manim(manim, self.tokens["accent_alt"])

        def highlight(self):
            return _hex_to_manim(manim, self.tokens["highlight"])

        def cue_seconds(self):
            return self.timeline.cue_duration(self.scene_id)

        def make_text(self, text, color=None):
            return manim.Tex(
                _escape_latex_text(text), font_size=self.font_size,
                color=color if color is not None else self.ink())

        def make_math(self, tex, color=None):
            blob = str(tex).strip()
            if blob.startswith("$") and blob.endswith("$"):
                blob = blob[1:-1]
            return manim.MathTex(
                blob, font_size=self.font_size,
                color=color if color is not None else self.accent())

        def play_timed(self, *animations, base_s=1.0):
            target = self.cue_seconds()
            run_time = self.timeline.scaled_run_time(base_s, target)
            if animations:
                self.play(*animations, run_time=run_time)
            else:
                self.wait(run_time)
            self._used_s += run_time
            return run_time

        def wait_timed(self, base_s=1.0):
            return self.play_timed(base_s=base_s)

        def pad_to_cue(self):
            remain = self.cue_seconds() - self._used_s
            min_frame_s = max(0.05, 1.5 / max(1.0, float(getattr(self.camera, "frame_rate", 30))))
            if remain >= min_frame_s:
                self.wait(remain, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
                self._used_s += remain
            return remain

    class SciVid3DScene(manim.ThreeDScene):
        scene_id = ""
        default_duration_s = 8.0

        def setup(self):
            self.tokens = _load_style_tokens()
            self.scene_id = self.scene_id or os.environ.get("SCIVID_SCENE_ID", "") or self.__class__.__name__
            self.timeline = _load_timeline_helper(self.default_duration_s)
            self.beats = _load_beats_timings()
            self.camera.background_color = _hex_to_manim(manim, self.tokens["bg"])
            self._used_s = 0.0
            self._ambient_active = False
            self.font_name = FONT_NAME
            self.font_size = int(self.tokens.get("font_size", FONT_SIZE))

        def begin_ambient_camera_rotation(self, rate=0.02, about="theta"):
            self._ambient_active = True
            return super().begin_ambient_camera_rotation(rate=rate, about=about)

        def stop_ambient_camera_rotation(self, about="theta"):
            self._ambient_active = False
            return super().stop_ambient_camera_rotation(about=about)

        def get_moving_mobjects(self, *animations):
            if getattr(self, "_ambient_active", False) or len(self.updaters) > 0:
                return self.get_mobject_family_members()
            return super().get_moving_mobjects(*animations)

        def beat_window(self, idx, total_beats=4):
            if 0 <= int(idx) < len(self.beats):
                row = self.beats[int(idx)]
                return float(row["start_s"]), float(row["end_s"])
            total = max(1, int(total_beats))
            usable = max(3.0, self.cue_seconds() - 0.90)
            step = usable / total
            start = 0.35 + int(idx) * step
            return start, start + step

        def play_to(self, target_s, *animations, min_s=0.20, **kwargs):
            dt = max(float(min_s), float(target_s) - self._used_s)
            if animations:
                self.play(*animations, run_time=dt, **kwargs)
            else:
                self.wait(dt, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
            self._used_s += dt
            return dt

        def play_for_beat(self, idx, *animations, total_beats=4, frac=1.0, min_s=0.20, max_anim_s=1.50, **kwargs):
            start_s, end_s = self.beat_window(idx, total_beats=total_beats)
            target_s = start_s + float(frac) * (end_s - start_s)
            dt = max(float(min_s), float(target_s) - self._used_s)
            if animations:
                if max_anim_s is not None and dt > float(max_anim_s):
                    anim_dt = float(max_anim_s)
                    self.play(*animations, run_time=anim_dt, **kwargs)
                    self._used_s += anim_dt
                    rem = dt - anim_dt
                    min_frame_s = max(0.05, 1.5 / max(1.0, float(getattr(self.camera, "frame_rate", 30))))
                    if rem >= min_frame_s:
                        self.wait(rem, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
                        self._used_s += rem
                    return dt
                self.play(*animations, run_time=dt, **kwargs)
            else:
                self.wait(dt, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
            self._used_s += dt
            return dt

        def fade_out_at_end(self, *animations, fade_s=0.75, margin_s=0.12):
            t_end = self.cue_seconds() - float(margin_s)
            hold_until = t_end - float(fade_s)
            if hold_until > self._used_s + 0.05:
                self.play_to(hold_until)
            if animations:
                self.play_to(t_end, *animations)
            self.pad_to_cue()

        def ink(self):
            return _hex_to_manim(manim, self.tokens["ink"])

        def accent(self):
            return _hex_to_manim(manim, self.tokens["accent"])

        def accent_alt(self):
            return _hex_to_manim(manim, self.tokens["accent_alt"])

        def highlight(self):
            return _hex_to_manim(manim, self.tokens["highlight"])

        def cue_seconds(self):
            return self.timeline.cue_duration(self.scene_id)

        def make_text(self, text, color=None):
            return manim.Tex(
                _escape_latex_text(text), font_size=self.font_size,
                color=color if color is not None else self.ink())

        def make_math(self, tex, color=None):
            blob = str(tex).strip()
            if blob.startswith("$") and blob.endswith("$"):
                blob = blob[1:-1]
            return manim.MathTex(
                blob, font_size=self.font_size,
                color=color if color is not None else self.accent())

        def play_timed(self, *animations, base_s=1.0):
            target = self.cue_seconds()
            run_time = self.timeline.scaled_run_time(base_s, target)
            if animations:
                self.play(*animations, run_time=run_time)
            else:
                self.wait(run_time)
            self._used_s += run_time
            return run_time

        def wait_timed(self, base_s=1.0):
            return self.play_timed(base_s=base_s)

        def pad_to_cue(self):
            remain = self.cue_seconds() - self._used_s
            min_frame_s = max(0.05, 1.5 / max(1.0, float(getattr(self.camera, "frame_rate", 30))))
            if remain >= min_frame_s:
                self.wait(remain, frozen_frame=(not (self._ambient_active or bool(self.updaters))))
                self._used_s += remain
            return remain

        def make_equal_axes(self, half_span=2.0, axis_length=6.0):
            span = float(half_span)
            length = float(axis_length)
            if span <= 0.0 or length <= 0.0:
                raise ValueError("3D axis span and length must be positive")
            axes = manim.ThreeDAxes(
                x_range=[-span, span, span],
                y_range=[-span, span, span],
                z_range=[-span, span, span],
                x_length=length, y_length=length, z_length=length)
            return axes

        def make_unit_box(self, side=4.0):
            side = float(side)
            if side <= 0.0:
                raise ValueError("box side must be positive")
            box = manim.Cube(side_length=side)
            box.set_fill(opacity=0.0)
            box.set_stroke(color=self.ink(), width=2.0, opacity=0.85)
            return box

    class TitleEquationScene(SciVidScene):
        headline = ""
        equation = ""

        def construct(self):
            title = self.headline or os.environ.get("SCIVID_SCENE_ID", "Title")
            headline = self.make_text(title, color=self.ink())
            headline.to_edge(manim.UP, buff=0.8)
            pieces = [headline]
            eq_text = (self.equation or "").strip()
            if eq_text:
                equation = self.make_math(eq_text, color=self.accent())
                equation.next_to(headline, manim.DOWN, buff=0.7)
                pieces.append(equation)
            self.play_timed(manim.FadeIn(headline), base_s=0.8)
            if eq_text:
                self.play_timed(manim.Write(pieces[1]), base_s=1.2)
            self.pad_to_cue()

    return {
        "SciVidScene": SciVidScene,
        "SciVid3DScene": SciVid3DScene,
        "TitleEquationScene": TitleEquationScene}


def __getattr__(name):
    global _SCENE_CLASSES
    if name in ("SciVidScene", "SciVid3DScene", "TitleEquationScene"):
        if _SCENE_CLASSES is None:
            _SCENE_CLASSES = _build_scene_classes()
        return _SCENE_CLASSES[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
