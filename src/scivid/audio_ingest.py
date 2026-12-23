from dataclasses import dataclass
from pathlib import Path
import json, re, subprocess

from scivid.normalizer import AUDIO_RATE, ClipNormalizer, even_size, which_tool


SILENCE_MIN_S = 0.45
SILENCE_KEEP_S = 0.15
HIGHPASS_HZ = 80
SPEEDUP_MIN = 2.0
SPEEDUP_MAX = 2.8
RETAKE_RE = re.compile(r"\bRETAKE\s+([A-Za-z0-9_\-]+)\b", re.I)
VTT_TIME_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})\s+-->\s+(\d{2}):(\d{2}):(\d{2})[.,](\d{3})")


@dataclass
class TimelineCue:
    cue_id: str
    duration_s: float
    start_s: float
    end_s: float
    speaker: str
    clip_path: str
    retake_selected: str

    def __post_init__(self):
        if not self.cue_id:
            raise ValueError("cue_id is required")
        if float(self.duration_s) <= 0.0:
            raise ValueError("duration_s must be positive")
        if float(self.end_s) < float(self.start_s):
            raise ValueError("end_s must be >= start_s")

    @property
    def duration(self):
        return float(self.duration_s)

    def as_dict(self):
        return {
            "cue_id": self.cue_id, "duration_s": float(self.duration_s),
            "start_s": float(self.start_s), "end_s": float(self.end_s),
            "speaker": self.speaker, "clip_path": self.clip_path,
            "retake_selected": self.retake_selected}


class Timeline:
    def __init__(self, cues):
        self.cues = list(cues)
        ids = [item.cue_id for item in self.cues]
        if len(ids) != len(set(ids)):
            raise ValueError("timeline cue ids must be unique")

    def cue(self, cue_id):
        for item in self.cues:
            if item.cue_id == cue_id:
                return item
        raise ValueError(f"unknown cue: {cue_id}")

    def as_list(self):
        return [item.as_dict() for item in self.cues]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"cues": self.as_list()}, handle, indent=2)
        print(f"---> saved data: {path}")
        return path

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"missing timeline: {path}")
        with open(path, "r", encoding="utf-8") as handle:
            raw = json.load(handle)
        rows = raw.get("cues") if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            raise ValueError("timeline.json must hold a cues list")
        cues = []
        for row in rows:
            cues.append(TimelineCue(
                cue_id=str(row.get("cue_id", "")),
                duration_s=float(row.get("duration_s", row.get("duration", 0.0))),
                start_s=float(row.get("start_s", 0.0)),
                end_s=float(row.get("end_s", 0.0)),
                speaker=str(row.get("speaker", "host")),
                clip_path=str(row.get("clip_path", "")),
                retake_selected=str(row.get("retake_selected", "take_1"))))
        return cls(cues)


class ZoomIngestor:
    def __init__(self, manifest, source, cam=None, transcript=None, speedup=None, fps=60):
        self.manifest = manifest
        self.source = Path(source)
        self.cam = Path(cam) if cam else None
        self.transcript = Path(transcript) if transcript else None
        self.speedup = None if speedup is None else float(speedup)
        self.fps = int(fps)
        if self.fps not in (30, 60):
            raise ValueError("fps must be 30 or 60")
        if self.speedup is not None and not (SPEEDUP_MIN <= self.speedup <= SPEEDUP_MAX):
            raise ValueError("speedup must sit between 2.0 and 2.8")
        if not self.source.is_file():
            raise ValueError(f"missing Zoom source: {self.source}")
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.ffmpeg = which_tool("ffmpeg")
        self.ffprobe = which_tool("ffprobe")
        self.normalizer = ClipNormalizer(
            width=even_size(manifest.width), height=even_size(manifest.height),
            fps=self.fps, lufs=manifest.lufs)

    def ingest(self):
        self.build_dir.mkdir(parents=True, exist_ok=True)
        work = self.build_dir / "ingest"
        work.mkdir(parents=True, exist_ok=True)
        cfr = work / "screen_cfr.mp4"
        cleaned = work / "screen_clean.mp4"
        trimmed = work / "screen_trim.mp4"
        sped = work / "screen_speed.mp4"
        loud = work / "screen_loud.mp4"
        self.convert_cfr(self.source, cfr)
        self.clean_audio(cfr, cleaned)
        self.trim_silence(cleaned, trimmed)
        current = trimmed
        if self.speedup is not None:
            self.apply_speedup(trimmed, sped, self.speedup)
            current = sped
        stats = self.normalizer.measure_loudness(current)
        self.normalizer.apply_loudnorm(current, loud, stats=stats)
        takes = self.slice_takes(loud)
        timeline = self.build_timeline(takes)
        out = self.build_dir / "timeline.json"
        timeline.save(out)
        return timeline

    def convert_cfr(self, src, dst):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg, "-y", "-i", str(src),
            "-vf", f"fps={self.fps},format=yuv420p",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-r", str(self.fps),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def clean_audio(self, src, dst):
        dst = Path(dst)
        info = self.normalizer.probe(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not info["has_audio"]:
            self.normalizer.inject_silence(src, dst)
            return dst
        filt = f"highpass=f={HIGHPASS_HZ},afftdn=nf=-25"
        cmd = [
            self.ffmpeg, "-y", "-i", str(src), "-af", filt,
            "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def trim_silence(self, src, dst):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        filt = (
            f"silenceremove=start_periods=1:start_duration=0.05:start_threshold=-40dB:"
            f"stop_periods=-1:stop_duration={SILENCE_MIN_S}:stop_threshold=-40dB:"
            f"stop_silence={SILENCE_KEEP_S}")
        cmd = [
            self.ffmpeg, "-y", "-i", str(src), "-af", filt,
            "-vf", f"fps={self.fps},format=yuv420p",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(self.fps),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", "-shortest", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def _atempo_chain(self, speed):
        speed = float(speed)
        if speed <= 0.0:
            raise ValueError("speed must be positive")
        parts = []
        remain = speed
        while remain > 2.0 + 1e-9:
            parts.append("atempo=2.0")
            remain /= 2.0
        while remain < 0.5 - 1e-9:
            parts.append("atempo=0.5")
            remain /= 0.5
        parts.append(f"atempo={remain:.4f}")
        return ",".join(parts)

    def apply_speedup(self, src, dst, speed):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        audio = self._atempo_chain(speed)
        video = f"setpts=PTS/{float(speed):.4f}"
        cmd = [
            self.ffmpeg, "-y", "-i", str(src),
            "-filter_complex", f"[0:v]{video}[v];[0:a]{audio}[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(self.fps),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def parse_transcript(self, path=None):
        path = Path(path) if path else self.transcript
        if path is None or not path.is_file():
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
        cues = []
        if path.suffix.lower() in (".vtt", ".srt"):
            blocks = re.split(r"\n\s*\n", text.strip())
            for block in blocks:
                match = VTT_TIME_RE.search(block)
                if not match:
                    continue
                start = self._stamp(*match.groups()[:4])
                end = self._stamp(*match.groups()[4:])
                body = VTT_TIME_RE.sub("", block)
                body = re.sub(r"^\d+\s*", "", body).strip()
                cues.append({"start_s": start, "end_s": end, "text": body})
        else:
            for line in text.splitlines():
                line = line.strip()
                if line:
                    cues.append({"start_s": 0.0, "end_s": 0.0, "text": line})
        return cues

    def detect_retakes(self, cues):
        selected = {}
        counts = {}
        for cue in cues:
            match = RETAKE_RE.search(cue.get("text", ""))
            if not match:
                continue
            cue_id = match.group(1)
            counts[cue_id] = counts.get(cue_id, 0) + 1
            selected[cue_id] = f"take_{counts[cue_id] + 1}"
        return selected

    def energy_vad_windows(self, src, min_gap_s=0.45):
        info = self.normalizer.probe(src)
        duration = float(info["duration_s"] or 0.0)
        cmd = [
            self.ffmpeg, "-i", str(src), "-af",
            f"silencedetect=noise=-40dB:d={min_gap_s}", "-f", "null", "-"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", result.stderr)]
        ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", result.stderr)]
        windows = []
        cursor = 0.0
        for start, end in zip(starts, ends):
            if start - cursor >= 0.20:
                windows.append((cursor, start))
            cursor = end
        if duration - cursor >= 0.20:
            windows.append((cursor, duration))
        if not windows and duration > 0.0:
            windows = [(0.0, duration)]
        return windows

    def slice_takes(self, src):
        src = Path(src)
        takes_dir = self.build_dir / "takes"
        takes_dir.mkdir(parents=True, exist_ok=True)
        transcript = self.parse_transcript()
        retakes = self.detect_retakes(transcript)
        scenes = list(self.manifest.scenes)
        windows = self._windows_from_transcript(transcript, src)
        if not windows:
            windows = self.energy_vad_windows(src)
        if len(windows) < len(scenes):
            info = self.normalizer.probe(src)
            duration = float(info["duration_s"] or sum(scene.duration_s for scene in scenes))
            step = duration / max(1, len(scenes))
            windows = [(i * step, (i + 1) * step) for i in range(len(scenes))]
        takes = []
        for index, scene in enumerate(scenes):
            start_s, end_s = windows[min(index, len(windows) - 1)]
            take_name = retakes.get(scene.id, "take_1")
            clip = takes_dir / f"{scene.id}_{take_name}.mp4"
            self._cut(src, clip, start_s, end_s)
            takes.append({
                "scene": scene, "start_s": start_s, "end_s": end_s,
                "clip_path": str(clip), "retake_selected": take_name})
        return takes

    def build_timeline(self, takes):
        cues = []
        cursor = 0.0
        for item in takes:
            scene = item["scene"]
            duration = max(0.05, float(item["end_s"]) - float(item["start_s"]))
            cues.append(TimelineCue(
                cue_id=scene.id, duration_s=duration, start_s=cursor,
                end_s=cursor + duration, speaker=scene.speaker,
                clip_path=item["clip_path"], retake_selected=item["retake_selected"]))
            cursor += duration
        return Timeline(cues)

    def select_take(self, cue_id, take_name, clip_path=None):
        path = self.build_dir / "timeline.json"
        timeline = Timeline.load(path)
        cue = timeline.cue(cue_id)
        cue.retake_selected = str(take_name)
        if clip_path:
            cue.clip_path = str(clip_path)
        timeline.save(path)
        return cue

    def _windows_from_transcript(self, cues, src):
        if not cues:
            return []
        timed = [item for item in cues if item["end_s"] > item["start_s"]]
        if not timed:
            return []
        windows = []
        for item in timed:
            if RETAKE_RE.search(item.get("text", "")):
                continue
            windows.append((item["start_s"], item["end_s"]))
        return windows

    def _cut(self, src, dst, start_s, end_s):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dur = max(0.05, float(end_s) - float(start_s))
        cmd = [
            self.ffmpeg, "-y", "-ss", f"{float(start_s):.4f}", "-i", str(src),
            "-t", f"{dur:.4f}", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def _stamp(self, hh, mm, ss, ms):
        return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0

    def _run(self, cmd):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg failed")
        return result
