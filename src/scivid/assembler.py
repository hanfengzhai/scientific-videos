from pathlib import Path
import json, shutil, subprocess, time

from scivid.audio_ingest import Timeline, TimelineCue
from scivid.manifest import ManifestLoader, load_profile
from scivid.normalizer import AUDIO_RATE, ClipNormalizer, which_tool
from scivid.themes import load_theme
from scivid.voice import SilentPlaceholderVoice, load_voice_backend, reject_mixed_voice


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

    def synthesize_voices(self, pad_s=1.4, min_duration_s=5.0):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        work = self.build_dir / "scenes"
        work.mkdir(parents=True, exist_ok=True)
        cues = []
        cursor = 0.0
        for scene in self.manifest.scenes:
            reject_mixed_voice(scene.voice_kind, scene.voice_sources)
            wav, speech_dur = self._synthesize_scene_voice(scene, scene.duration_s, work)
            duration = max(float(min_duration_s), float(speech_dur) + float(pad_s))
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
            scene_clips.append(clip)
        self.write_status("running", 0.80, "", "join scenes")
        cursor = 0.0
        for cue in timeline.cues:
            cue.start_s = cursor
            cue.end_s = cursor + float(cue.duration_s)
            cursor = cue.end_s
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
        if self.voice_backend != "silent" and not self._is_human_zoom_clip(scene, raw):
            voice_wav, speech_dur = self._synthesize_scene_voice(scene, duration, work)
            if self.fit_voice:
                duration = max(5.0, speech_dur + 1.4)
            else:
                duration = max(duration, speech_dur + 1.0)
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

    def write_subtitles(self, timeline):
        srt_path = self.build_dir / "subtitles.srt"
        ass_path = self.build_dir / "subtitles.ass"
        lines = []
        ass_events = []
        for index, scene in enumerate(self.manifest.scenes, start=1):
            try:
                cue = timeline.cue(scene.id)
                start_s, end_s = cue.start_s, cue.end_s
            except ValueError:
                start_s, end_s = 0.0, scene.duration_s
            text = (scene.on_screen or scene.title or scene.id).replace("\n", " ")
            lines.append(str(index))
            lines.append(f"{self._srt_time(start_s)} --> {self._srt_time(end_s)}")
            lines.append(text)
            lines.append("")
            ass_events.append(
                f"Dialogue: 0,{self._ass_time(start_s)},{self._ass_time(end_s)},Default,,0,0,0,,{text}")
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

    def _synthesize_scene_voice(self, scene, duration, work, lead_s=0.35, beat_gap_s=0.20):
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
                                lead_s=0.35, beat_gap_s=0.20):
        part_wavs = []
        records = []
        cursor = float(lead_s)
        per_dur = max(2.0, float(duration) / max(1, len(scene.beats)))
        for idx, text in enumerate(scene.beats):
            part = work / f"{scene.id}_b{idx:02d}.wav"
            self._voice_engine.synthesize(
                text, per_dur, part, speaker=scene.speaker,
                voice_kind=scene.voice_kind, voice_sources=scene.voice_sources,
                allow_preview_human=True)
            seg_dur = float(self.normalizer.probe(part)["duration_s"])
            records.append({
                "index": idx, "text": text,
                "start_s": round(cursor, 4),
                "end_s": round(cursor + seg_dur, 4),
                "duration_s": round(seg_dur, 4)})
            part_wavs.append(part)
            cursor += seg_dur + float(beat_gap_s)
        self._concat_beat_wavs(part_wavs, out_wav, gap_s=beat_gap_s)
        with open(beats_json, "w", encoding="utf-8") as handle:
            json.dump({"scene_id": scene.id, "lead_s": lead_s, "gap_s": beat_gap_s, "beats": records}, handle, indent=2)
        print(f"---> saved data: {beats_json}")
        speech_dur = float(self.normalizer.probe(out_wav)["duration_s"])
        return out_wav, speech_dur

    def _concat_beat_wavs(self, part_wavs, out_wav, gap_s=0.20):
        if len(part_wavs) == 1:
            shutil.copy2(part_wavs[0], out_wav)
            print(f"---> saved data: {out_wav}")
            return out_wav
        inputs = []
        filters = []
        labels = []
        for idx, part in enumerate(part_wavs):
            inputs.extend(["-i", str(part)])
            if idx < len(part_wavs) - 1 and float(gap_s) > 0.0:
                filters.append(
                    f"[{idx}:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
                    f"apad=pad_dur={float(gap_s):.4f}[a{idx}]")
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
        lead_ms = 350
        cmd = [
            self.ffmpeg, "-y", "-i", str(video_src), "-i", str(voice_wav),
            "-filter_complex",
            f"[1:a]aresample={AUDIO_RATE},adelay={lead_ms}|{lead_ms},apad[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-t", f"{float(duration):.4f}", "-movflags", "+faststart", str(dst)]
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
        list_path = self.build_dir / "concat.txt"
        with open(list_path, "w", encoding="utf-8") as handle:
            for clip in clips:
                handle.write(f"file '{Path(clip).resolve()}'\n")
        cmd = [
            self.ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_path),
            "-c", "copy", str(dst)]
        self._run(cmd)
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
