from abc import ABC, abstractmethod
from pathlib import Path
import asyncio, json, os, shutil, subprocess, time, wave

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


def load_voice_backend(name):
    table = {
        "silent": SilentPlaceholderVoice,
        "edge_tts": EdgeTtsVoice,
        "kokoro": KokoroLocalVoice,
        "api": ApiTtsVoice}
    if name not in table:
        raise ValueError(f"unknown voice backend: {name}")
    return table[name]()
