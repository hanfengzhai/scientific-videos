from pathlib import Path
import json, math, re, shutil, subprocess


AUDIO_RATE = 48000
AUDIO_LAYOUT = "stereo"
TARGET_LUFS = -14.0
TRUE_PEAK = -1.5
LOUDNESS_RANGE = 11.0


def even_size(value):
    value = int(value)
    if value < 2:
        raise ValueError("frame size must be at least 2")
    return value if value % 2 == 0 else value - 1


def hex_to_ffmpeg(color):
    if not isinstance(color, str) or not color.startswith("#") or len(color) != 7:
        raise ValueError("color must be #RRGGBB")
    return "0x" + color[1:]


def which_tool(name):
    path = shutil.which(name)
    if not path:
        raise ValueError(f"{name} is required")
    return path


class ClipNormalizer:
    def __init__(self, width=1920, height=1080, fps=60, lufs=TARGET_LUFS, crf=18):
        self.width = even_size(width)
        self.height = even_size(height)
        self.fps = int(fps)
        self.lufs = float(lufs)
        self.crf = int(crf)
        if self.fps not in (30, 60):
            raise ValueError("fps must be 30 or 60")
        if not (-24.0 <= self.lufs <= -8.0):
            raise ValueError("lufs must sit between -24 and -8")
        if not (0 <= self.crf <= 51):
            raise ValueError("crf must sit between 0 and 51")
        self.ffmpeg = which_tool("ffmpeg")
        self.ffprobe = which_tool("ffprobe")

    def probe(self, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f"missing clip: {path}")
        cmd = [
            self.ffprobe, "-v", "error", "-show_streams", "-show_format",
            "-of", "json", str(path)]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        data = json.loads(result.stdout or "{}")
        streams = data.get("streams") or []
        video = next((item for item in streams if item.get("codec_type") == "video"), None)
        audio = next((item for item in streams if item.get("codec_type") == "audio"), None)
        duration = 0.0
        if data.get("format", {}).get("duration"):
            duration = float(data["format"]["duration"])
        elif video and video.get("duration"):
            duration = float(video["duration"])
        return {
            "path": str(path), "has_video": video is not None, "has_audio": audio is not None,
            "width": int(video.get("width", 0)) if video else 0,
            "height": int(video.get("height", 0)) if video else 0,
            "fps": self._parse_fps(video.get("avg_frame_rate") if video else "0/1"),
            "pix_fmt": video.get("pix_fmt", "") if video else "",
            "sample_rate": int(audio.get("sample_rate", 0)) if audio else 0,
            "channels": int(audio.get("channels", 0)) if audio else 0,
            "duration_s": duration}

    def has_audio(self, path):
        return bool(self.probe(path)["has_audio"])

    def inject_silence(self, src, dst, duration_s=None):
        src, dst = Path(src), Path(dst)
        info = self.probe(src)
        if info["has_audio"]:
            self._copy(src, dst)
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        dur = float(duration_s if duration_s is not None else info["duration_s"] or 1.0)
        cmd = [
            self.ffmpeg, "-y", "-i", str(src),
            "-f", "lavfi", "-i", f"anullsrc=channel_layout={AUDIO_LAYOUT}:sample_rate={AUDIO_RATE}",
            "-t", f"{dur:.4f}", "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE),
            "-ac", "2", "-shortest", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def measure_loudness(self, path):
        path = Path(path)
        cmd = [
            self.ffmpeg, "-i", str(path), "-vn", "-af",
            f"loudnorm=I={self.lufs}:TP={TRUE_PEAK}:LRA={LOUDNESS_RANGE}:print_format=json",
            "-f", "null", "-"]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        blob = result.stderr
        match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", blob, re.S)
        if not match:
            raise ValueError(f"loudnorm measure failed for {path}")
        stats = json.loads(match.group(0))
        return {
            "input_i": stats.get("input_i", "-70.0"),
            "input_tp": stats.get("input_tp", "-70.0"),
            "input_lra": stats.get("input_lra", "0.0"),
            "input_thresh": stats.get("input_thresh", "-70.0"),
            "target_offset": stats.get("target_offset", "0.0")}

    def _is_silent_stats(self, stats):
        try:
            vals = [float(stats[k]) for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")]
        except (KeyError, TypeError, ValueError):
            return True
        if any(not math.isfinite(v) for v in vals):
            return True
        return vals[0] <= -70.0

    def apply_loudnorm(self, src, dst, stats=None):
        src, dst = Path(src), Path(dst)
        stats = stats or self.measure_loudness(src)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if self._is_silent_stats(stats):
            cmd = [
                self.ffmpeg, "-y", "-i", str(src),
                "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
            self._run(cmd)
            print(f"---> saved video: {dst}")
            return dst
        filt = (
            f"loudnorm=I={self.lufs}:TP={TRUE_PEAK}:LRA={LOUDNESS_RANGE}:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}:linear=true:print_format=summary")
        cmd = [
            self.ffmpeg, "-y", "-i", str(src), "-af", filt,
            "-c:v", "copy", "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def scale_pad_filter(self):
        return (
            f"scale={self.width}:{self.height}:force_original_aspect_ratio=decrease,"
            f"pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2:color=black,"
            f"fps={self.fps},format=yuv420p,setsar=1")

    def normalize(self, src, dst, duration_s=None):
        src, dst = Path(src), Path(dst)
        work = dst.parent / f".norm_{dst.stem}"
        work.mkdir(parents=True, exist_ok=True)
        with_audio = work / "with_audio.mp4"
        scaled = work / "scaled.mp4"
        self.inject_silence(src, with_audio, duration_s=duration_s)
        info = self.probe(with_audio)
        already_matched = (
            info["width"] == self.width
            and info["height"] == self.height
            and abs(float(info["fps"]) - float(self.fps)) < 0.05
            and info["pix_fmt"] == "yuv420p"
        )
        if already_matched:
            cmd = [
                self.ffmpeg, "-y", "-i", str(with_audio),
                "-c:v", "copy",
                "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
                "-movflags", "+faststart", str(scaled)]
        else:
            cmd = [
                self.ffmpeg, "-y", "-threads", "4", "-i", str(with_audio),
                "-vf", self.scale_pad_filter(),
                "-c:v", "libx264", "-preset", "veryfast", "-crf", str(self.crf),
                "-threads", "4", "-pix_fmt", "yuv420p", "-r", str(self.fps),
                "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
                "-movflags", "+faststart", str(scaled)]
        self._run(cmd)
        stats = self.measure_loudness(scaled)
        self.apply_loudnorm(scaled, dst, stats=stats)
        self._cleanup(work)
        return dst

    def pip_filter(self, theme, pip_width=None):
        width_frac = float(pip_width if pip_width is not None else theme.zoom_pip_width)
        if not (0.10 <= width_frac <= 0.40):
            raise ValueError("pip width must sit between 0.10 and 0.40")
        pip_w = even_size(self.width * width_frac)
        pip_h = even_size(pip_w * 9 / 16)
        radius = max(8, pip_w // 18)
        border = hex_to_ffmpeg(theme.accent)
        margin = max(16, self.width // 80)
        # Rounded alpha mask via geq; border uses theme accent. No white drawbox.
        return (
            f"[1:v]scale={pip_w}:{pip_h},format=rgba,"
            f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a='if(gt(pow(max(abs(X-{pip_w}/2)-({pip_w}/2-{radius}),0),2)"
            f"+pow(max(abs(Y-{pip_h}/2)-({pip_h}/2-{radius}),0),2),{radius}*{radius}),0,255)'[pip];"
            f"[pip]pad={pip_w + 4}:{pip_h + 4}:2:2:color={border}[framed];"
            f"[0:v][framed]overlay=W-w-{margin}:H-h-{margin}:format=auto,format=yuv420p")

    def composite_pip(self, base, cam, dst, theme, pip_width=None):
        base, cam, dst = Path(base), Path(cam), Path(dst)
        if not cam.is_file():
            raise ValueError(f"missing camera clip: {cam}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        filt = self.pip_filter(theme, pip_width=pip_width)
        if "drawbox" in filt or "white" in filt.lower():
            raise ValueError("PIP filter must not use a white drawbox")
        cmd = [
            self.ffmpeg, "-y", "-i", str(base), "-i", str(cam),
            "-filter_complex", filt + "[vout]",
            "-map", "[vout]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "fast", "-crf", str(self.crf),
            "-pix_fmt", "yuv420p", "-r", str(self.fps),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2",
            "-shortest", "-movflags", "+faststart", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def make_theme_card(self, dst, theme, duration_s, title=""):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        color = hex_to_ffmpeg(theme.bg)
        dur = max(0.2, float(duration_s))
        cmd = [
            self.ffmpeg, "-y",
            "-f", "lavfi", "-i", f"color=c={color}:s={self.width}x{self.height}:r={self.fps}:d={dur:.4f}",
            "-f", "lavfi", "-i", f"anullsrc=channel_layout={AUDIO_LAYOUT}:sample_rate={AUDIO_RATE}",
            "-t", f"{dur:.4f}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.crf),
            "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", "-shortest", str(dst)]
        self._run(cmd)
        print(f"---> saved video: {dst}")
        return dst

    def _parse_fps(self, rate):
        if not rate or rate in ("0/0", "N/A"):
            return 0.0
        if "/" in str(rate):
            num, den = str(rate).split("/", 1)
            den_f = float(den) if float(den) else 1.0
            return float(num) / den_f
        return float(rate)

    def _run(self, cmd):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg failed")
        return result

    def _copy(self, src, dst):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    def _cleanup(self, folder):
        folder = Path(folder)
        if folder.is_dir() and folder.name.startswith(".norm_"):
            shutil.rmtree(folder, ignore_errors=True)
