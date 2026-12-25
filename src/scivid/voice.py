from abc import ABC, abstractmethod
from pathlib import Path
import asyncio, json, os, re, shutil, subprocess, time, wave

from scivid.normalizer import AUDIO_RATE


HUMAN_KINDS = {"human"}
CLONED_KINDS = {"cloned"}


def reject_mixed_voice(voice_kind, voice_sources=()):
    kinds = set(voice_sources or ()) | {voice_kind}
    if HUMAN_KINDS.intersection(kinds) and CLONED_KINDS.intersection(kinds):
        raise ValueError("real human voice and cloned voice cannot share one segment")


class VoiceBackend(ABC):
    name = "base"

    def synthesize(self, text, duration_s, out_wav, speaker="host", voice_kind="cloned",
                   voice_sources=(), allow_preview_human=False):
        reject_mixed_voice(voice_kind, voice_sources)
        if voice_kind == "human" and not allow_preview_human:
            raise ValueError("human segments must come from Zoom ingest, not a cloned backend")
        if float(duration_s) <= 0.0:
            raise ValueError("duration_s must be positive")
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        return self._synthesize(text, float(duration_s), out_wav, speaker)

    @abstractmethod
    def _synthesize(self, text, duration_s, out_wav, speaker):
        raise ValueError("VoiceBackend._synthesize must be implemented")

    def write_subtitles(self, text, duration_s, out_srt, start_s=0.0):
        out_srt = Path(out_srt)
        out_srt.parent.mkdir(parents=True, exist_ok=True)
        end_s = float(start_s) + float(duration_s)
        body = (text or "").strip() or " "
        with open(out_srt, "w", encoding="utf-8") as handle:
            handle.write("1\n")
            handle.write(f"{self._srt_time(start_s)} --> {self._srt_time(end_s)}\n")
            handle.write(body + "\n")
        print(f"---> saved data: {out_srt}")
        return out_srt

    def _write_silence(self, out_wav, duration_s, sample_rate=AUDIO_RATE):
        n_frames = max(1, int(round(float(duration_s) * sample_rate)))
        with wave.open(str(out_wav), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(b"\x00\x00\x00\x00" * n_frames)
        print(f"---> saved data: {out_wav}")
        return out_wav

    def _srt_time(self, seconds):
        ms_total = int(round(float(seconds) * 1000.0))
        hours, rem = divmod(ms_total, 3600 * 1000)
        minutes, rem = divmod(rem, 60 * 1000)
        secs, ms = divmod(rem, 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


class SilentPlaceholderVoice(VoiceBackend):
    name = "silent"

    def _synthesize(self, text, duration_s, out_wav, speaker):
        self._write_silence(out_wav, duration_s)
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(text, duration_s, srt)
        return {"wav": str(out_wav), "srt": str(srt), "speaker": speaker, "backend": self.name}


class KokoroLocalVoice(VoiceBackend):
    name = "kokoro"

    def __init__(self, model_path=None, voice="af_heart"):
        self.model_path = model_path
        self.voice = voice

    def _synthesize(self, text, duration_s, out_wav, speaker):
        try:
            import kokoro_onnx
        except ImportError as exc:
            raise ValueError("kokoro-onnx is required for KokoroLocalVoice") from exc
        model = self.model_path or os.environ.get("KOKORO_MODEL")
        if not model:
            raise ValueError("KOKORO_MODEL or model_path is required")
        engine = kokoro_onnx.Kokoro(model, os.environ.get("KOKORO_VOICES", ""))
        samples, sample_rate = engine.create(text or " ", voice=self.voice, speed=1.0)
        self._write_pcm(out_wav, samples, int(sample_rate))
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(text, duration_s, srt)
        return {"wav": str(out_wav), "srt": str(srt), "speaker": speaker, "backend": self.name}

    def _write_pcm(self, out_wav, samples, sample_rate):
        import array
        pcm = array.array("h")
        for value in samples:
            clipped = max(-1.0, min(1.0, float(value)))
            pcm.append(int(clipped * 32767.0))
        stereo = array.array("h")
        for sample in pcm:
            stereo.append(sample)
            stereo.append(sample)
        with wave.open(str(out_wav), "wb") as handle:
            handle.setnchannels(2)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(stereo.tobytes())
        print(f"---> saved data: {out_wav}")
        return out_wav


class ApiTtsVoice(VoiceBackend):
    name = "api"

    def __init__(self, endpoint=None, api_key=None, timeout_s=60):
        self.endpoint = endpoint or os.environ.get("SCIVID_TTS_URL", "")
        self.api_key = api_key or os.environ.get("SCIVID_TTS_KEY", "")
        self.timeout_s = int(timeout_s)
        if not self.endpoint:
            raise ValueError("SCIVID_TTS_URL is required for ApiTtsVoice")

    def _synthesize(self, text, duration_s, out_wav, speaker):
        import urllib.request
        payload = json.dumps({
            "text": text or " ", "speaker": speaker, "duration_s": duration_s,
            "sample_rate": AUDIO_RATE}).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            data = response.read()
        with open(out_wav, "wb") as handle:
            handle.write(data)
        print(f"---> saved data: {out_wav}")
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(text, duration_s, srt)
        return {"wav": str(out_wav), "srt": str(srt), "speaker": speaker, "backend": self.name}


class EdgeTtsVoice(VoiceBackend):
    name = "edge_tts"
    DEFAULT_VOICES = {
        "ai_host": "en-US-AndrewNeural",
        "ai": "en-US-AndrewNeural",
        "host": "en-US-AndrewNeural",
        "human_zoom": "en-US-BrianNeural",
        "co_author": "en-US-EmmaNeural"}

    def __init__(self, voice=None, rate="+0%"):
        self.voice = voice
        self.rate = str(rate)

    def _synthesize(self, text, duration_s, out_wav, speaker):
        try:
            import edge_tts
        except ImportError as exc:
            raise ValueError("edge-tts is required for EdgeTtsVoice") from exc
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise ValueError("ffmpeg is required to convert EdgeTtsVoice audio to wav")
        spoken = (text or "").strip() or " "
        chosen = self.voice or self.DEFAULT_VOICES.get(speaker, "en-US-AndrewNeural")
        mp3_path = out_wav.with_suffix(".mp3")
        last_exc = None
        fallback_voices = (chosen, chosen, "en-US-GuyNeural", "en-US-ChristopherNeural")
        for attempt, voice_name in enumerate(fallback_voices):
            try:
                if mp3_path.is_file():
                    mp3_path.unlink()
                asyncio.run(edge_tts.Communicate(spoken, voice=voice_name, rate=self.rate).save(str(mp3_path)))
                if mp3_path.is_file() and mp3_path.stat().st_size > 200:
                    chosen = voice_name
                    last_exc = None
                    break
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        if last_exc is not None:
            raise ValueError(f"edge_tts failed after retries: {last_exc}") from last_exc
        cmd = [
            ffmpeg, "-y", "-i", str(mp3_path),
            "-ar", str(AUDIO_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if mp3_path.is_file():
            mp3_path.unlink()
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg edge_tts conversion failed")
        print(f"---> saved data: {out_wav}")
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(spoken, duration_s, srt)
        return {"wav": str(out_wav), "srt": str(srt), "speaker": speaker, "voice": chosen, "backend": self.name}


_SCIENTIFIC_TTS_PRONUNCIATION = (
    (r"\bEuler\b", "Oiler"),
    (r"\bCrank-Nicolson\b", "Crank Nicholson"),
    (r"\bLax-Wendroff\b", "Lax Wendroff"),
    (r"\bCourant-Friedrichs-Lewy\b", "Koo-rahnt Freed-riks Lay-vee"),
    (r"\bDirichlet\b", "Dee-rish-lay"),
    (r"\bNeumann\b", "Noy-mahn"),
    (r"\bCauchy\b", "Co-shee"),
    (r"\bGalerkin\b", "Guh-ler-kin"),
    (r"\bCéa's\b", "Say-ah's"),
    (r"\bCea's\b", "Say-ah's"),
    (r"\bCéa\b", "Say-ah"),
    (r"\bSobolev\b", "Soh-boh-lef"),
    (r"\bKronecker\b", "Krah-ni-ker"),
    (r"\bLegendre\b", "Luh-zhahn-druh"),
    (r"\bPoisson\b", "Pwah-sahn"),
    (r"\bvon Mises\b", "von Mee-ziss"),
    (r"\bisoparametric\b", "eye-so-para-metric"),
    (r"\bnabla\b", "nab-la"),
    (r"\btilde\b", "till-duh"),
    (r"\bsub a\b", "sub A"),
    (r"\bcorner a\b", "corner A"),
    (r"\bcorners a,", "corners A,"),
    (r"\bxi\b", "zai"),
    (r"\beta\b", "ee-ta"),
    (r"\bphi\b", "fye"),
    (r"\bOmega\b", "Oh-may-gah"),
    (r"\bLM\b", "L M"),
    (r"\bdet J\b", "determinant of J"),
    (r"\bdx\b", "d x"),
    (r"\bdA\b", "d A"),
    (r"\bFTCS\b", "F T C S"),
    (r"\bCFL\b", "C F L"),
    (r"\bFEM\b", "F E M"),
    (r"\bFDM\b", "F D M"),
    (r"\bPDEs\b", "P D E's"),
    (r"\bPDE\b", "P D E"),
    (r"\bODEs\b", "O D E's"),
    (r"\bODE\b", "O D E"),
    (r"\b64-bit\b", "sixty-four-bit"),
    (r"\bu sub x x\b", "u sub double x"),
    (r"\bh\b", "aitch"),
)


def _pronounce_for_tts(text):
    out = (text or "").strip() or " "
    for pattern, repl in _SCIENTIFIC_TTS_PRONUNCIATION:
        out = re.sub(pattern, repl, out)
    return out


def _trim_wav_silence(wav_path, ffmpeg_bin=None, threshold_db="-48dB"):
    ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    wav_path = Path(wav_path)
    if not ffmpeg or not wav_path.is_file():
        return wav_path
    tmp = wav_path.with_name(wav_path.stem + "_trim.wav")
    # Trim leading & trailing silence cleanly while keeping a 15ms smooth ramp
    filt = (
        f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={threshold_db},"
        f"areverse,"
        f"silenceremove=start_periods=1:start_duration=0.02:start_threshold={threshold_db},"
        f"areverse,"
        f"afade=t=in:st=0:d=0.015"
    )
    cmd = [
        ffmpeg, "-y", "-i", str(wav_path), "-af", filt,
        "-ar", str(AUDIO_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(tmp)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 4096:
        shutil.move(str(tmp), str(wav_path))
    elif tmp.is_file():
        tmp.unlink()
    return wav_path


def compress_internal_pauses(wav_path, max_pause_s=0.19, keep_pause_s=0.135, thresh_db=-36.0):
    """Shorten any internal mid-sentence silence longer than max_pause_s down to keep_pause_s."""
    wav_path = Path(wav_path)
    if not wav_path.is_file():
        return 0
    try:
        import numpy as np
    except ImportError:
        return 0
    with wave.open(str(wav_path), "rb") as handle:
        sr = handle.getframerate()
        ch = handle.getnchannels()
        sw = handle.getsampwidth()
        n_frames = handle.getnframes()
        if sw != 2 or n_frames <= 0:
            return 0
        raw = np.frombuffer(handle.readframes(n_frames), dtype=np.int16).reshape(-1, ch).astype(np.float32) / 32768.0
    mono = raw.mean(axis=1)
    win = max(1, int(0.01 * sr))
    n_win = len(mono) // win
    if n_win < 12:
        return 0
    rms = np.sqrt((mono[: n_win * win].reshape(n_win, win) ** 2).mean(axis=1) + 1e-12)
    silent = (20.0 * np.log10(rms)) < float(thresh_db)
    runs = []
    idx = 5
    while idx < n_win - 5:
        if silent[idx]:
            end = idx
            while end < n_win - 5 and silent[end]:
                end += 1
            if (end - idx) * 0.01 > float(max_pause_s):
                runs.append((idx * win, end * win))
            idx = end
        else:
            idx += 1
    if not runs:
        return 0
    keep_samp = max(1, int(float(keep_pause_s) * sr))
    xfade = max(1, int(0.015 * sr))
    chunks = []
    prev = 0
    for start_s, end_s in runs:
        left_end = start_s + keep_samp // 2
        right_start = end_s - (keep_samp - keep_samp // 2)
        if right_start <= left_end + xfade:
            continue
        chunks.append(raw[prev:left_end])
        ramp = np.linspace(0.0, 1.0, xfade, dtype=np.float32)[:, None]
        if left_end + xfade <= len(raw) and right_start >= xfade:
            blend = raw[left_end : left_end + xfade] * (1.0 - ramp) + raw[right_start - xfade : right_start] * ramp
            chunks.append(blend)
        prev = right_start
    chunks.append(raw[prev:])
    out = np.concatenate(chunks, axis=0)
    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(ch)
        handle.setsampwidth(sw)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())
    return len(runs)


def _resolve_ref_text(ref_audio, ref_text=""):
    text = (ref_text or "").lstrip("\ufeff").strip()
    if text:
        return text
    env_text = os.environ.get("SCIVID_VOICE_REF_TEXT", "").lstrip("\ufeff").strip()
    if env_text:
        return env_text
    sidecar = Path(ref_audio).with_suffix(".txt")
    if sidecar.is_file():
        return sidecar.read_text(encoding="utf-8-sig").strip()
    return ""


class F5TtsVoice(VoiceBackend):
    name = "f5_tts"

    def __init__(self, ref_audio=None, ref_text=None, speed=None, model_type=None,
                 nfe_step=48, cfg_strength=2.4, remove_silence=False, device=None,
                 ref_map=None, speed_map=None):
        self.ref_audio = ref_audio or os.environ.get("SCIVID_VOICE_REF", "")
        self.ref_text = "" if ref_text is None else str(ref_text)
        raw_speed = os.environ.get("SCIVID_VOICE_SPEED", "0.88") if speed is None else speed
        self.speed = float(raw_speed)
        if not (0.5 <= self.speed <= 1.8):
            raise ValueError("voice speed must sit between 0.5 and 1.8")
        self.model_type = str(model_type or os.environ.get("SCIVID_F5_MODEL", "F5TTS_v1_Base"))
        self.nfe_step = int(nfe_step)
        self.cfg_strength = float(cfg_strength)
        self.remove_silence = bool(remove_silence)
        self.device = device or os.environ.get("SCIVID_VOICE_DEVICE") or None
        self.ref_map = dict(ref_map or {})
        self.speed_map = {str(k): float(v) for k, v in (speed_map or {}).items()}
        self._engine = None

    def resolve_reference(self, speaker="host"):
        spk = str(speaker or "host")
        if spk in self.ref_map:
            entry = self.ref_map[spk]
            if isinstance(entry, (tuple, list)):
                audio_path = Path(entry[0])
                text_override = str(entry[1]) if len(entry) > 1 else ""
            else:
                audio_path = Path(entry)
                text_override = ""
            if not audio_path.is_file():
                raise ValueError(f"missing voice reference clip: {audio_path}")
            return audio_path, _resolve_ref_text(audio_path, text_override)
        key = f"SCIVID_VOICE_REF_{spk.upper()}"
        ref_path = os.environ.get(key, "") or self.ref_audio
        if not ref_path:
            raise ValueError(
                "voice reference clip is required (pass --voice-ref or set SCIVID_VOICE_REF)")
        audio_path = Path(ref_path)
        if not audio_path.is_file():
            raise ValueError(f"missing voice reference clip: {audio_path}")
        txt_key = f"SCIVID_VOICE_REF_TEXT_{spk.upper()}"
        txt_override = os.environ.get(txt_key, "") or (self.ref_text if ref_path == self.ref_audio else "")
        text = _resolve_ref_text(audio_path, txt_override)
        return audio_path, text

    def _get_engine(self):
        if self._engine is not None:
            return self._engine
        try:
            from f5_tts.api import F5TTS
        except ImportError as exc:
            raise ValueError(
                "f5-tts is required for F5TtsVoice (install optional extra 'voice-clone')") from exc
        kwargs = {"model": self.model_type}
        if self.device:
            kwargs["device"] = self.device
        self._engine = F5TTS(**kwargs)
        return self._engine

    def _synthesize(self, text, duration_s, out_wav, speaker):
        ref_audio, ref_text = self.resolve_reference(speaker=speaker)
        spoken = (text or "").strip() or " "
        tts_text = _pronounce_for_tts(spoken)
        engine = self._get_engine()
        raw_wav = out_wav.with_name(out_wav.stem + "_f5raw.wav")
        spk_speed = self.speed_map.get(str(speaker or "host"), self.speed)
        engine.infer(
            ref_file=str(ref_audio),
            ref_text=ref_text,
            gen_text=tts_text,
            file_wave=str(raw_wav),
            speed=spk_speed,
            cfg_strength=self.cfg_strength,
            nfe_step=self.nfe_step,
            remove_silence=self.remove_silence)
        if not raw_wav.is_file() or raw_wav.stat().st_size <= 44:
            raise ValueError(f"f5_tts produced empty audio for {out_wav.name}")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg, "-y", "-i", str(raw_wav),
                "-ar", str(AUDIO_RATE), "-ac", "2", "-c:a", "pcm_s16le", str(out_wav)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if raw_wav.is_file():
                raw_wav.unlink()
            if result.returncode != 0:
                raise ValueError(result.stderr[-2000:] or "ffmpeg f5_tts conversion failed")
            _trim_wav_silence(out_wav, ffmpeg_bin=ffmpeg)
            compress_internal_pauses(out_wav)
        else:
            shutil.move(str(raw_wav), str(out_wav))
        print(f"---> saved data: {out_wav}")
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(spoken, duration_s, srt)
        return {
            "wav": str(out_wav), "srt": str(srt), "speaker": speaker,
            "ref_audio": str(ref_audio), "backend": self.name}


class PrebuiltVoice(VoiceBackend):
    name = "prebuilt"

    def __init__(self, voice_dir=None):
        raw_dir = voice_dir or os.environ.get("SCIVID_VOICE_DIR", "")
        self.voice_dir = Path(raw_dir) if raw_dir else None

    def _synthesize(self, text, duration_s, out_wav, speaker):
        src = None
        if self.voice_dir is not None:
            candidate = self.voice_dir / out_wav.name
            if candidate.is_file():
                src = candidate
        if src is None and out_wav.is_file():
            src = out_wav
        if src is None:
            raise ValueError(f"missing prebuilt voice clip: {out_wav}")
        if src.resolve() != out_wav.resolve():
            shutil.copy2(src, out_wav)
        print(f"---> saved data: {out_wav}")
        srt = out_wav.with_suffix(".srt")
        self.write_subtitles(text, duration_s, srt)
        return {"wav": str(out_wav), "srt": str(srt), "speaker": speaker, "backend": self.name}


def load_voice_backend(name, **kwargs):
    table = {
        "silent": SilentPlaceholderVoice,
        "edge_tts": EdgeTtsVoice,
        "kokoro": KokoroLocalVoice,
        "api": ApiTtsVoice,
        "f5_tts": F5TtsVoice,
        "prebuilt": PrebuiltVoice}
    if name not in table:
        raise ValueError(f"unknown voice backend: {name}")
    cls = table[name]
    clean = {k: v for k, v in kwargs.items() if v is not None and v != ""}
    if cls is F5TtsVoice:
        allowed = {k: v for k, v in clean.items() if k in ("ref_audio", "ref_text", "speed", "model_type", "nfe_step", "cfg_strength", "remove_silence", "device", "ref_map", "speed_map")}
        return cls(**allowed)
    if cls is PrebuiltVoice:
        allowed = {k: v for k, v in clean.items() if k in ("voice_dir",)}
        return cls(**allowed)
    return cls()
