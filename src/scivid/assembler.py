from pathlib import Path
import json, re, shutil, subprocess, time

from scivid.audio_ingest import Timeline, TimelineCue
from scivid.manifest import ManifestLoader, load_profile
from scivid.normalizer import AUDIO_RATE, ClipNormalizer, which_tool
from scivid.themes import load_theme
from scivid.voice import SilentPlaceholderVoice, load_voice_backend, reject_mixed_voice


DEFAULT_LEAD_S = 0.14
DEFAULT_BEAT_GAP_S = 0.28
DEFAULT_TAIL_PAD_S = 0.32
DEFAULT_OUTRO_TAIL_PAD_S = 0.55


class MasterAssembler:
    def __init__(self, manifest, profile="master", burn_subtitles=None,
                 voice_backend="silent", fit_voice=False, voice_options=None):
        self.manifest = manifest
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.theme = load_theme(manifest.theme)
        self.burn_subtitles = manifest.burn_subtitles if burn_subtitles is None else bool(burn_subtitles)
        self.voice_backend = str(voice_backend or "silent")
        self.fit_voice = bool(fit_voice)
        self.voice_options = dict(voice_options or {})
        self._voice_engine = None
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.normalizer = ClipNormalizer(
            width=self.profile.width, height=self.profile.height,
            fps=self.profile.fps, lufs=manifest.lufs, crf=self.profile.crf)
        self.ffmpeg = which_tool("ffmpeg")
        self.transition_s = float(manifest.transition_s)
        if self.transition_s < 0.0:
            raise ValueError("transition_s must be >= 0")

    def synthesize_voices(self, pad_s=None, min_duration_s=5.0,
                          lead_s=DEFAULT_LEAD_S, beat_gap_s=DEFAULT_BEAT_GAP_S):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        work = self.build_dir / "scenes"
        work.mkdir(parents=True, exist_ok=True)
        cues = []
        cursor = 0.0
        last_idx = len(self.manifest.scenes) - 1
        for idx, scene in enumerate(self.manifest.scenes):
            reject_mixed_voice(scene.voice_kind, scene.voice_sources)
            wav, speech_dur = self._synthesize_scene_voice(
                scene, scene.duration_s, work, lead_s=lead_s, beat_gap_s=beat_gap_s)
            if pad_s is not None:
                total_pad = float(pad_s)
            else:
                tail = DEFAULT_OUTRO_TAIL_PAD_S if idx == last_idx else DEFAULT_TAIL_PAD_S
                total_pad = float(lead_s) + float(tail)
            duration = max(float(min_duration_s), float(speech_dur) + total_pad)
            cues.append(TimelineCue(
                cue_id=scene.id, duration_s=duration, start_s=cursor,
                end_s=cursor + duration, speaker=scene.speaker,
                clip_path="", retake_selected="take_1"))
            cursor += duration
        timeline = Timeline(cues)
        timeline.save(self.build_dir / "timeline.json")
        return timeline

    def build(self, dry_fallback=False):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        self.write_status("running", 0.02, "", "load timeline")
        timeline = self.load_timeline()
        scene_clips = []
        n_scenes = max(1, len(self.manifest.scenes))
        for index, scene in enumerate(self.manifest.scenes):
            reject_mixed_voice(scene.voice_kind, scene.voice_sources)
            self.write_status("running", 0.05 + 0.70 * index / n_scenes, scene.id, "normalize scene")
            clip = self.prepare_scene(scene, timeline, dry_fallback=dry_fallback)
            actual_dur = float(self.normalizer.probe(clip)["duration_s"])
            try:
                timeline.cue(scene.id).duration_s = actual_dur
            except ValueError:
                pass
            scene_clips.append(clip)
        self.write_status("running", 0.80, "", "join scenes")
        cursor = 0.0
        for cue in timeline.cues:
            cue.start_s = cursor
            cue.end_s = cursor + float(cue.duration_s)
            cursor = cue.end_s
        timeline.save(self.build_dir / "timeline.json")
        joined = self.build_dir / f"{self.profile.name}_joined.mp4"
        self.join_scenes(scene_clips, joined)
        srt_path, ass_path = self.write_subtitles(timeline)
        master = self.build_dir / f"{self.manifest.slug}_{self.profile.name}.mp4"
        if self.burn_subtitles:
            self.burn_ass(joined, ass_path, master)
        else:
            shutil.copy2(joined, master)
            print(f"---> saved video: {master}")
        sidecar = master.with_suffix(".srt")
        shutil.copy2(srt_path, sidecar)
        print(f"---> saved data: {sidecar}")
        self.write_status("done", 1.0, "", str(master))
        return master

    def load_timeline(self):
        path = self.build_dir / "timeline.json"
        if path.is_file():
            return Timeline.load(path)
        cues = []
        cursor = 0.0
        for scene in self.manifest.scenes:
            duration = float(scene.duration_s)
            cues.append(TimelineCue(
                cue_id=scene.id, duration_s=duration, start_s=cursor,
                end_s=cursor + duration, speaker=scene.speaker,
                clip_path="", retake_selected="take_1"))
            cursor += duration
        return Timeline(cues)

    def prepare_scene(self, scene, timeline, dry_fallback=False):
        cue = None
        try:
            cue = timeline.cue(scene.id)
        except ValueError:
            cue = None
        duration = float(cue.duration_s if cue else scene.duration_s)
        raw = self._find_source_clip(scene, cue)
        work = self.build_dir / "scenes"
        work.mkdir(parents=True, exist_ok=True)
        voice_wav = None
        is_last_scene = bool(self.manifest.scenes and self.manifest.scenes[-1].id == scene.id)
        if self.voice_backend != "silent" and not self._is_human_zoom_clip(scene, raw):
            voice_wav, speech_dur = self._synthesize_scene_voice(scene, duration, work)
            tail_pad = DEFAULT_OUTRO_TAIL_PAD_S if is_last_scene else DEFAULT_TAIL_PAD_S
            lead_s = self._scene_lead_s(scene, work)
            if self.fit_voice:
                duration = max(5.0, speech_dur + lead_s + tail_pad)
            else:
                duration = max(duration, speech_dur + lead_s + tail_pad)
        if cue is not None:
            cue.duration_s = float(duration)
        if raw is None:
            if not dry_fallback and (scene.kind.startswith("manim") or scene.kind == "slide_zoom"):
                try:
                    from scivid.manim_runner import ManimRunner
                    raw = ManimRunner(
                        self.manifest, profile=self.profile, tokens=self.theme).render_scene(
                        scene, duration_s=duration, dry_fallback=False)
                except Exception:
                    raw = self._placeholder_voice_clip(scene, duration, work)
            else:
                raw = work / f"{scene.id}_card.mp4"
                self.normalizer.make_theme_card(raw, self.theme, duration, title=scene.title)
        if voice_wav is not None and voice_wav.is_file():
            muxed = work / f"{scene.id}_voiced.mp4"
            raw = self._mux_voice(raw, voice_wav, muxed, duration)
        norm = work / f"{scene.id}_norm.mp4"
        self.normalizer.normalize(raw, norm, duration_s=duration)
        cam = self._find_cam(scene)
        if scene.zoom_pip and cam is not None:
            pip = work / f"{scene.id}_pip.mp4"
            self.normalizer.composite_pip(norm, cam, pip, self.theme)
            return pip
        return norm

    def join_scenes(self, clips, dst):
        dst = Path(dst)
        if not clips:
            raise ValueError("no scene clips to join")
        if len(clips) == 1 or self.transition_s <= 0.0:
            self._concat_copy(clips, dst)
            return dst
        self._xfade_join(clips, dst)
        return dst

    @staticmethod
    def _indivisible_spans(text):
        """Return character spans [start, end) where a subtitle break must never occur."""
        patterns = (
            r"\b(?:two|step|grid spacing|spacing)\s+h\b",
            r"\bh\s+(?:squared|cubed)\b",
            r"\bh\s+to\s+the\s+fourth\b",
            r"\bk\s+star\b",
            r"\bn\s+plus\s+one\b",
            r"\bu\s+(?:zero|one|two|three|four)\b",
            r"\bu\s+(?:at|of)\s+[a-z0-9]+\b",
            r"\bE\s+of\s+h\b",
            r"\bi,\s*j\b",
            r"\bTaylor\s+series\b",
            r"\bdelta\s+t\b",
            r"\bBackward\s+Euler\b",
            r"\bCrank-Nicolson\b",
            r"\bLax-Wendroff\b",
            r"\bVon\s+Neumann\b",
            r"\b[uxfr]\s+sub\s+[a-z]+(?:\s+(?:plus|minus|double)\s+[a-z]+|\s+j)?\b",
            r"\bG\s+of\s+theta\b",
            r"\bmatrix\s+A\b",
            r"\bu\s+(?:double\s+)?prime\b",
            r"\bminus\s+u\s+double\s+prime\b",
            r"\b(?:zero|one)\s+point\s+(?:four|six|two\s+five)\b",
            r"\bone\s+half\b",
            r"\b(?:minus|plus)\s+(?:one|two|four)\b",
            r"\bcurve\s+point\b",
            r"\b(?:left|right)\s+neighbor\b",
            r"\b(?:left-side|right-side|left|right)\s+slope\b",
            r"\bstep\s+size(?:\s+h)?\b",
            r"\bwave\s+wiggle\b",
            r"\blive\s+tool\b",
            r"\bfour\s+neighbors\b",
            r"\bsharpest\s+zigzag\b",
            r"\btridiagonal\s+(?:matrix|system)\b",
            r"\bblow(?:s)?\s+up\b",
            r"\bsmooths\s+out\b",
            r"\bpoint\s+i\b",
            r"\brows\s+i\b",
            r"\bcolumns\s+j\b",
            r"\bratio\s+r\b",
            r"\br\s+equals\b",
            r"\bheat\s+[qf]\b",
            r"\bspot\s+x\b",
            r"\btemperature\s+u\b",
            r"\btime\s+step\b",
            r"\bmoment\s+by\s+moment\b",
            r"\bfixes\s+this\b",
            r"\bCrank-Nicolson\s+both\b",
        )
        spans = []
        for pat in patterns:
            for m in re.finditer(pat, text, flags=re.IGNORECASE):
                spans.append((m.start(), m.end()))
        return spans

    @classmethod
    def _find_clean_split(cls, text, target_idx, min_side=12, max_side=None):
        """Find a phrase-safe, balanced split index near target_idx."""
        articles_preps = {
            "a", "an", "the", "this", "that", "these", "those", "each", "every",
            "our", "your", "its", "their", "from", "to", "in", "on", "at", "by",
            "of", "for", "with", "into", "over", "under", "across", "near", "past",
            "and", "or", "yet", "so", "as", "like", "than", "sub", "minus", "plus",
            "where", "when", "whether",
        }
        modifiers_verbs = {
            "point", "matrix", "step", "rate", "heat", "bend", "slope", "spot",
            "two", "four", "delta", "backward", "right", "left", "left-side",
            "right-side", "curve", "sharpest", "both", "tridiagonal", "central",
            "forward", "explicit", "implicit", "scaled", "unknown", "flat", "cold",
            "smooth", "steady", "sharp", "wild", "calm", "blow", "blows", "smooths",
            "links", "linking", "holds", "shows", "gives", "builds", "keeps",
            "draws", "turns", "flips", "steps", "averaged", "future",
        }
        bad_right = {
            "up", "out", "in", "off", "over", "down", "on", "to", "a", "i", "j",
            "h", "t", "one", "two", "four", "five", "six", "half", "squared",
            "prime", "both", "times", "alone", "euler", "neighbor",
            "neighbors", "slope", "point", "zigzag",
        }
        spans = cls._indivisible_spans(text)

        def inside_indivisible(pos):
            return any(s < pos < e for s, e in spans)

        n = len(text)
        lo = max(min_side, target_idx - 28)
        hi = min(n - min_side, target_idx + 28)
        if max_side is not None:
            lo = max(lo, n - max_side)
            hi = min(hi, max_side)
        if lo >= hi:
            lo = max(min_side, min(target_idx, n - min_side))
            hi = max(lo + 1, min(n - min_side, target_idx + 12))

        # Tier 1: punctuation (comma/semicolon) outside weight lists and indivisible spans
        candidates = []
        for idx in range(lo, hi):
            if text[idx] in (",", ";") and idx + 1 < n and text[idx + 1] == " ":
                pos = idx + 1
                if inside_indivisible(pos):
                    continue
                left_s = text[:pos].strip()
                right_s = text[pos:].strip()
                if left_s.endswith("minus one,") and right_s.startswith("two,"):
                    continue
                if left_s.endswith("one,") and right_s.startswith("minus two"):
                    continue
                if max_side is not None and (len(left_s) > max_side or len(right_s) > max_side):
                    continue
                # Avoid severely lopsided splits when breaking a single cue onto two lines
                if max_side is not None and min(len(left_s), len(right_s)) > 0:
                    if max(len(left_s), len(right_s)) / min(len(left_s), len(right_s)) > 2.05:
                        continue
                candidates.append((abs(pos - target_idx), pos))
        if candidates:
            candidates.sort()
            return candidates[0][1]

        # Tier 2: natural clause/conjunction boundaries (split BEFORE the connector)
        connectors = (
            " and ", " yet ", " so ", " where ", " when ", " because ",
            " equals ", " gives ", " linking ", " making ", " solving ",
            " dividing ", " keeping ", " flipping ", " updating ",
            " holds ", " shows ", " builds ", " turns ", " multiplies ",
            " with ", " from ", " into ", " across ", " below ", " above ",
            " to ", " by ", " at ", " on ",
        )
        conn_cands = []
        for sep in connectors:
            pos = text.find(sep, lo, hi)
            while pos != -1:
                if not inside_indivisible(pos):
                    left_s = text[:pos].strip()
                    right_s = text[pos:].strip()
                    lw = left_s.split()[-1].lower().strip(",.;:") if left_s else ""
                    rw = right_s.split()[0].lower().strip(",.;:") if right_s else ""
                    if lw not in articles_preps and lw not in modifiers_verbs and rw not in bad_right:
                        if max_side is None or (len(left_s) <= max_side and len(right_s) <= max_side):
                            bal = 0.0
                            if max_side is not None and min(len(left_s), len(right_s)) > 0:
                                ratio = max(len(left_s), len(right_s)) / min(len(left_s), len(right_s))
                                if ratio > 2.0:
                                    bal = 40.0 * (ratio - 1.8)
                            conn_cands.append((bal + abs(pos - target_idx), pos))
                pos = text.find(sep, pos + 1, hi)
        if conn_cands:
            conn_cands.sort()
            return conn_cands[0][1]

        # Tier 3: phrase-safe space with strong penalties for articles/indivisible spans/imbalance
        space_cands = []
        for idx in range(lo, hi):
            if text[idx] != " ":
                continue
            left_s = text[:idx].strip()
            right_s = text[idx + 1 :].strip()
            if max_side is not None and (len(left_s) > max_side or len(right_s) > max_side):
                continue
            lw = left_s.split()[-1].lower().strip(",.;:") if left_s else ""
            rw = right_s.split()[0].lower().strip(",.;:") if right_s else ""
            penalty = 0.0
            if inside_indivisible(idx):
                penalty += 200.0
            if lw in articles_preps:
                penalty += 120.0
            elif lw in modifiers_verbs:
                penalty += 60.0
            if rw in bad_right:
                penalty += 90.0
            if max_side is not None and min(len(left_s), len(right_s)) > 0:
                ratio = max(len(left_s), len(right_s)) / min(len(left_s), len(right_s))
                if ratio > 1.85:
                    penalty += 35.0 * (ratio - 1.85)
            space_cands.append((penalty + abs(idx - target_idx), idx))
        if space_cands:
            space_cands.sort()
            return space_cands[0][1]
        return -1

    @classmethod
    def _format_two_lines(cls, text, max_line=42):
        clean = " ".join(str(text or "").split())
        if len(clean) <= max_line:
            return clean
        split = cls._find_clean_split(clean, len(clean) // 2, min_side=10, max_side=max_line)
        if split == -1:
            split = cls._find_clean_split(clean, len(clean) // 2, min_side=10, max_side=max_line + 2)
        if split == -1:
            return clean
        left = clean[:split].strip()
        right = clean[split:].strip()
        if left and right:
            return f"{left}\n{right}"
        return clean

    @classmethod
    def _wrap_caption_chunks(cls, text, start_s, end_s, max_chars=74, max_line=42):
        clean = " ".join(str(text or "").split())
        if not clean:
            return []
        if len(clean) <= max_chars:
            formatted = cls._format_two_lines(clean, max_line=max_line)
            lines = formatted.split("\n")
            if len(lines) <= 2 and all(len(ln) <= max_line for ln in lines):
                return [(float(start_s), float(end_s), formatted)]
        # Recursively split into balanced phrase-safe chunks so every cue fits cleanly in <=2 lines of <=42 chars
        n_parts = 3 if len(clean) > int(1.85 * max_chars) else 2
        target = len(clean) // n_parts
        split = cls._find_clean_split(clean, target, min_side=18)
        if split == -1:
            return [(float(start_s), float(end_s), cls._format_two_lines(clean, max_line=max_line))]
        left = clean[:split].strip()
        right = clean[split:].strip()
        if not left or not right or len(left) >= len(clean) or len(right) >= len(clean):
            return [(float(start_s), float(end_s), cls._format_two_lines(clean, max_line=max_line))]
        frac = len(left) / max(1, len(left) + len(right))
        t_mid = float(start_s) + frac * (float(end_s) - float(start_s))
        out = []
        out.extend(cls._wrap_caption_chunks(left, start_s, t_mid, max_chars=max_chars, max_line=max_line))
        out.extend(cls._wrap_caption_chunks(right, t_mid, end_s, max_chars=max_chars, max_line=max_line))
        return out

    def write_subtitles(self, timeline):
        srt_path = self.build_dir / "subtitles.srt"
        ass_path = self.build_dir / "subtitles.ass"
        lines = []
        ass_events = []
        cue_idx = 1
        fade = min(self.transition_s, 0.35) if len(self.manifest.scenes) > 1 and self.transition_s > 0.0 else 0.0
        for s_idx, scene in enumerate(self.manifest.scenes):
            try:
                cue = timeline.cue(scene.id)
                start_s, end_s = float(cue.start_s), float(cue.end_s)
            except ValueError:
                start_s, end_s = 0.0, float(scene.duration_s)
            shift = s_idx * fade
            base_start = max(0.0, start_s - shift)
            base_end = max(base_start + 0.1, end_s - shift)
            beats_path = self.build_dir / "scenes" / f"{scene.id}_beats.json"
            if not beats_path.is_file() and self.voice_options.get("voice_dir"):
                cand = Path(self.voice_options["voice_dir"]) / beats_path.name
                if cand.is_file():
                    beats_path = cand
            emitted = False
            if beats_path.is_file():
                try:
                    raw = json.loads(beats_path.read_text(encoding="utf-8"))
                    beats = raw.get("beats") if isinstance(raw, dict) else raw
                    if isinstance(beats, list) and beats:
                        before_idx = cue_idx
                        for row in beats:
                            b0 = base_start + float(row.get("start_s", 0.0))
                            b1 = min(base_end, base_start + float(row.get("end_s", 0.0)))
                            if b1 <= b0 + 0.05:
                                continue
                            for c0, c1, chunk in self._wrap_caption_chunks(row.get("text", ""), b0, b1):
                                lines.append(str(cue_idx))
                                lines.append(f"{self._srt_time(c0)} --> {self._srt_time(c1)}")
                                lines.append(chunk)
                                lines.append("")
                                ass_chunk = chunk.replace("\n", r"\N")
                                ass_events.append(
                                    f"Dialogue: 0,{self._ass_time(c0)},{self._ass_time(c1)},Default,,0,0,0,,{ass_chunk}")
                                cue_idx += 1
                        emitted = cue_idx > before_idx
                except Exception:
                    emitted = False
            if not emitted:
                text = (scene.on_screen or scene.title or scene.id).replace("\n", " ")
                lines.append(str(cue_idx))
                lines.append(f"{self._srt_time(base_start)} --> {self._srt_time(base_end)}")
                lines.append(text)
                lines.append("")
                ass_events.append(
                    f"Dialogue: 0,{self._ass_time(base_start)},{self._ass_time(base_end)},Default,,0,0,0,,{text}")
                cue_idx += 1
        with open(srt_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        print(f"---> saved data: {srt_path}")
        ink = self.theme.ink.lstrip("#")
        ass = [
            "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1920", "PlayResY: 1080", "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
            "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Default,Latin Modern Roman,48,&H00{ink[4:6]}{ink[2:4]}{ink[0:2]},"
            f"&H000000FF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,0,2,40,40,48,1",
            "", "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
        ass.extend(ass_events)
        with open(ass_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(ass) + "\n")
        print(f"---> saved data: {ass_path}")
        return srt_path, ass_path

    def burn_ass(self, src, ass_path, dst):
        dst = Path(dst)
        ass_escaped = str(Path(ass_path).resolve()).replace("\\", "/").replace(":", "\\:")
        cmd = [
            self.ffmpeg, "-y", "-i", str(src),
            "-vf", f"ass={ass_escaped}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.profile.crf),
            "-c:a", "copy", "-movflags", "+faststart", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def write_status(self, state, progress, scene_id, message):
        path = self.build_dir / "status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state": state, "progress": float(progress), "scene_id": scene_id,
            "message": message, "profile": self.profile.name, "updated_unix": time.time()}
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print(f"---> saved data: {path}")
        return path

    def _find_source_clip(self, scene, cue):
        candidates = []
        if cue and cue.clip_path:
            candidates.append(Path(cue.clip_path))
        candidates.extend([
            self.build_dir / "scenes" / f"{scene.id}.mp4",
            self.build_dir / "manim" / f"{scene.id}.mp4",
            self.project_dir / "zoom" / f"{scene.id}.mp4",
            self.project_dir / "assets" / f"{scene.id}.mp4"])
        for path in candidates:
            if path.is_file():
                return path
        return None

    def _find_cam(self, scene):
        for path in (
            self.project_dir / "zoom" / "cam.mp4",
            self.project_dir / "zoom" / f"{scene.id}_cam.mp4"):
            if path.is_file():
                return path
        return None

    def _is_human_zoom_clip(self, scene, raw):
        if raw is None:
            return False
        zoom_dir = (self.project_dir / "zoom").resolve()
        try:
            Path(raw).resolve().relative_to(zoom_dir)
            return True
        except ValueError:
            return False

    def _scene_lead_s(self, scene, work):
        beats_json = work / f"{scene.id}_beats.json"
        if beats_json.is_file():
            try:
                raw = json.loads(beats_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and "lead_s" in raw:
                    return max(0.0, float(raw["lead_s"]))
            except Exception:
                pass
        return DEFAULT_LEAD_S

    def _synthesize_scene_voice(self, scene, duration, work,
                                lead_s=DEFAULT_LEAD_S, beat_gap_s=DEFAULT_BEAT_GAP_S):
        if self._voice_engine is None:
            self._voice_engine = load_voice_backend(self.voice_backend, **self.voice_options)
        wav = work / f"{scene.id}_voice.wav"
        beats_json = work / f"{scene.id}_beats.json"
        if scene.beats and self.voice_backend != "prebuilt":
            return self._synthesize_scene_beats(
                scene, duration, work, wav, beats_json, lead_s=lead_s, beat_gap_s=beat_gap_s)
        spoken = scene.narration or scene.on_screen or scene.title
        self._voice_engine.synthesize(
            spoken, duration, wav, speaker=scene.speaker,
            voice_kind=scene.voice_kind, voice_sources=scene.voice_sources,
            allow_preview_human=True)
        speech_dur = float(self.normalizer.probe(wav)["duration_s"])
        if self.voice_backend == "prebuilt" and not beats_json.is_file():
            voice_dir = self.voice_options.get("voice_dir") or ""
            if voice_dir:
                cand = Path(voice_dir) / beats_json.name
                if cand.is_file():
                    shutil.copy2(cand, beats_json)
        return wav, speech_dur

    def _synthesize_scene_beats(self, scene, duration, work, out_wav, beats_json,
                                lead_s=DEFAULT_LEAD_S, beat_gap_s=DEFAULT_BEAT_GAP_S,
                                turn_gap_s=0.22):
        part_wavs = []
        records = []
        gaps = []
        cursor = float(lead_s)
        per_dur = max(2.0, float(duration) / max(1, len(scene.beats)))
        for idx, text in enumerate(scene.beats):
            speaker = scene.beat_speaker(idx)
            part = work / f"{scene.id}_b{idx:02d}.wav"
            self._voice_engine.synthesize(
                text, per_dur, part, speaker=speaker,
                voice_kind=scene.voice_kind, voice_sources=scene.voice_sources,
                allow_preview_human=True)
            seg_dur = float(self.normalizer.probe(part)["duration_s"])
            records.append({
                "index": idx, "speaker": speaker, "text": text,
                "start_s": round(cursor, 4),
                "end_s": round(cursor + seg_dur, 4),
                "duration_s": round(seg_dur, 4)})
            part_wavs.append(part)
            if idx < len(scene.beats) - 1:
                next_speaker = scene.beat_speaker(idx + 1)
                gap = float(turn_gap_s) if next_speaker != speaker else float(beat_gap_s)
                gaps.append(gap)
                cursor += seg_dur + gap
            else:
                cursor += seg_dur
        self._concat_beat_wavs(part_wavs, out_wav, gap_s=beat_gap_s, gaps=gaps)
        with open(beats_json, "w", encoding="utf-8") as handle:
            json.dump({"scene_id": scene.id, "lead_s": lead_s, "gap_s": beat_gap_s, "turn_gap_s": turn_gap_s, "beats": records}, handle, indent=2)
        print(f"---> saved data: {beats_json}")
        speech_dur = float(self.normalizer.probe(out_wav)["duration_s"])
        return out_wav, speech_dur

    def _concat_beat_wavs(self, part_wavs, out_wav, gap_s=0.20, gaps=None):
        if len(part_wavs) == 1:
            shutil.copy2(part_wavs[0], out_wav)
            print(f"---> saved data: {out_wav}")
            return out_wav
        inputs = []
        filters = []
        labels = []
        for idx, part in enumerate(part_wavs):
            inputs.extend(["-i", str(part)])
            cur_gap = float(gaps[idx]) if (gaps is not None and idx < len(gaps)) else float(gap_s)
            if idx < len(part_wavs) - 1 and cur_gap > 0.0:
                filters.append(
                    f"[{idx}:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
                    f"apad=pad_dur={cur_gap:.4f}[a{idx}]")
            else:
                filters.append(f"[{idx}:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo[a{idx}]")
            labels.append(f"[a{idx}]")
        filt = ";".join(filters) + f";{''.join(labels)}concat=n={len(part_wavs)}:v=0:a=1[aout]"
        cmd = [
            self.ffmpeg, "-y", *inputs, "-filter_complex", filt,
            "-map", "[aout]", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-c:a", "pcm_s16le", str(out_wav)]
        self._run(cmd)
        print(f"---> saved data: {out_wav}")
        return out_wav

    def _mux_voice(self, video_src, voice_wav, dst, duration):
        vid_info = self.normalizer.probe(video_src)
        target_dur = float(vid_info["duration_s"]) if vid_info["duration_s"] > 0.1 else float(duration)
        beats_json = Path(voice_wav).with_name(Path(voice_wav).name.replace("_voice.wav", "_beats.json"))
        lead_s = DEFAULT_LEAD_S
        if beats_json.is_file():
            try:
                raw = json.loads(beats_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and "lead_s" in raw:
                    lead_s = max(0.0, float(raw["lead_s"]))
            except Exception:
                pass
        lead_ms = int(round(lead_s * 1000.0))
        cmd = [
            self.ffmpeg, "-y", "-i", str(video_src), "-i", str(voice_wav),
            "-filter_complex",
            f"[1:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
            f"adelay={lead_ms}|{lead_ms},apad,atrim=0:{target_dur:.6f},asetpts=PTS-STARTPTS[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-movflags", "+faststart", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def _placeholder_voice_clip(self, scene, duration, work):
        voice = SilentPlaceholderVoice()
        wav = work / f"{scene.id}.wav"
        voice.synthesize(
            scene.on_screen or scene.title, duration, wav, speaker=scene.speaker,
            voice_kind="silent", voice_sources=("silent",))
        card = work / f"{scene.id}_card.mp4"
        self.normalizer.make_theme_card(card, self.theme, duration, title=scene.title)
        mixed = work / f"{scene.id}_voice.mp4"
        cmd = [
            self.ffmpeg, "-y", "-i", str(card), "-i", str(wav),
            "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-shortest", str(mixed)]
        self._run(cmd)
        print(f"---> saved video: {mixed}")
        return mixed

    def _concat_copy(self, clips, dst):
        """Join video losslessly while stitching ONE continuous exact-length audio track (zero AAC seam drift)."""
        dst = Path(dst)
        list_path = self.build_dir / "concat.txt"
        with open(list_path, "w", encoding="utf-8") as handle:
            for clip in clips:
                handle.write(f"file '{Path(clip).resolve()}'\n")
        if len(clips) == 1:
            cmd = [
                self.ffmpeg, "-y", "-i", str(clips[0]),
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-ar", str(AUDIO_RATE), "-ac", "2", "-movflags", "+faststart", str(dst)]
            self._run(cmd)
            print(f"---> saved video: {dst}")
            return dst
        video_only = self.build_dir / f".{dst.stem}_video_only.mp4"
        self._run([
            self.ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c:v", "copy", "-an", "-movflags", "+faststart", str(video_only)])
        # Build one sample-exact continuous audio stream aligned to each clip's probed video duration
        audio_inputs = []
        a_filters = []
        a_labels = []
        for idx, clip in enumerate(clips):
            clip_p = Path(clip)
            v_dur = float(self.normalizer.probe(clip_p)["duration_s"])
            # Prefer lossless source WAV when available to avoid extra AAC decode/encode generations!
            stem = clip_p.stem
            base_id = stem[:-5] if stem.endswith("_norm") else stem
            src_wav = clip_p.parent / f"{base_id}_voice.wav"
            beats_json = clip_p.parent / f"{base_id}_beats.json"
            if src_wav.is_file():
                lead_s = DEFAULT_LEAD_S
                if beats_json.is_file():
                    try:
                        raw = json.loads(beats_json.read_text(encoding="utf-8"))
                        if isinstance(raw, dict) and "lead_s" in raw:
                            lead_s = max(0.0, float(raw["lead_s"]))
                    except Exception:
                        pass
                lead_ms = int(round(lead_s * 1000.0))
                audio_inputs.extend(["-i", str(src_wav)])
                a_filters.append(
                    f"[{idx}:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
                    f"adelay={lead_ms}|{lead_ms},apad,atrim=0:{v_dur:.6f},asetpts=PTS-STARTPTS[a{idx}]")
            else:
                audio_inputs.extend(["-i", str(clip_p)])
                a_filters.append(
                    f"[{idx}:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
                    f"apad,atrim=0:{v_dur:.6f},asetpts=PTS-STARTPTS[a{idx}]")
            a_labels.append(f"[a{idx}]")
        joined_wav = self.build_dir / f".{dst.stem}_audio_joined.wav"
        filt = ";".join(a_filters) + f";{''.join(a_labels)}concat=n={len(clips)}:v=0:a=1[aout]"
        self._run([
            self.ffmpeg, "-y", *audio_inputs, "-filter_complex", filt,
            "-map", "[aout]", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-c:a", "pcm_s16le", str(joined_wav)])
        # One single two-pass linear loudnorm + single AAC 192k encode for pristine broadcast sound
        total_v_dur = float(self.normalizer.probe(video_only)["duration_s"])
        stats = self.normalizer.measure_loudness(joined_wav)
        if self.normalizer._is_silent_stats(stats):
            af_chain = f"apad=whole_dur={total_v_dur:.6f},atrim=0:{total_v_dur:.6f}"
        else:
            af_chain = (
                f"loudnorm=I={self.normalizer.lufs}:TP=-1.5:LRA=11.0:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true,"
                f"apad=whole_dur={total_v_dur:.6f},atrim=0:{total_v_dur:.6f}"
            )
        self._run([
            self.ffmpeg, "-y", "-i", str(video_only), "-i", str(joined_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-af", af_chain,
            "-c:a", "aac", "-b:a", "192k", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-movflags", "+faststart", str(dst)])
        for tmp in (video_only, joined_wav):
            if tmp.is_file():
                tmp.unlink()
        print(f"---> saved video: {dst}")
        return dst

    def _xfade_join(self, clips, dst):
        fade = min(self.transition_s, 0.35)
        inputs = []
        for clip in clips:
            inputs.extend(["-i", str(clip)])
        filters = []
        v_prev = "[0:v]"
        a_prev = "[0:a]"
        offset = 0.0
        durations = [self.normalizer.probe(clip)["duration_s"] for clip in clips]
        for index in range(1, len(clips)):
            offset += max(0.05, durations[index - 1] - fade)
            v_out = f"[v{index}]"
            a_out = f"[a{index}]"
            filters.append(
                f"{v_prev}[{index}:v]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}{v_out}")
            filters.append(
                f"{a_prev}[{index}:a]acrossfade=d={fade:.3f}{a_out}")
            v_prev, a_prev = v_out, a_out
        filt = ";".join(filters)
        cmd = [
            self.ffmpeg, "-y", *inputs, "-filter_complex", filt,
            "-map", v_prev, "-map", a_prev,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.profile.crf),
            "-pix_fmt", "yuv420p", "-r", str(self.profile.fps),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-movflags", "+faststart", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def _srt_time(self, seconds):
        ms_total = int(round(float(seconds) * 1000.0))
        hours, rem = divmod(ms_total, 3600 * 1000)
        minutes, rem = divmod(rem, 60 * 1000)
        secs, ms = divmod(rem, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"

    def _ass_time(self, seconds):
        cs_total = int(round(float(seconds) * 100.0))
        hours, rem = divmod(cs_total, 3600 * 100)
        minutes, rem = divmod(rem, 60 * 100)
        secs, cs = divmod(rem, 100)
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{cs:02d}"

    def _run(self, cmd):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg failed")
        return result


def assemble_from_yaml(path, profile="master", dry_fallback=False):
    manifest = ManifestLoader(path).load()
    return MasterAssembler(manifest, profile=profile).build(dry_fallback=dry_fallback)
