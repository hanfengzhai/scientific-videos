from dataclasses import dataclass, field
from pathlib import Path
import re

from scivid.themes import load_theme


ALLOWED_MODES = ("solo", "duo_conversation", "team_handoff")
ALLOWED_VOICE_MODES = ("solo_human", "cloned", "duo_conversation", "team_handoff")
ALLOWED_KINDS = ("manim_2d", "manim_3d", "slide_zoom")
ALLOWED_SPEAKERS = ("host", "ai_host", "human_zoom", "co_author", "ai")
ALLOWED_VOICE_KINDS = ("human", "cloned", "silent")
ALLOWED_BEAT_KINDS = ("standard", "worked_example")


def _require(cond, message):
    if not cond:
        raise ValueError(message)


@dataclass(frozen=True)
class LinkSpec:
    doi: str = ""
    arxiv: str = ""
    github: str = ""
    web: str = ""

    def __post_init__(self):
        for name in ("doi", "arxiv", "github", "web"):
            value = getattr(self, name)
            _require(isinstance(value, str), f"links.{name} must be a string")


@dataclass(frozen=True)
class RenderProfile:
    name: str
    width: int
    height: int
    fps: int
    crf: int = 18

    def __post_init__(self):
        _require(self.name in ("proxy", "master", "uhd"), "profile name must be proxy, master, or uhd")
        _require(self.width > 0 and self.height > 0, "profile size must be positive")
        _require(self.width % 2 == 0 and self.height % 2 == 0, "profile size must be even for yuv420p")
        _require(self.fps in (30, 60), "fps must be 30 or 60")
        _require(0 <= self.crf <= 51, "crf must sit between 0 and 51")


PROXY_PROFILE = RenderProfile(name="proxy", width=854, height=480, fps=30, crf=23)
MASTER_PROFILE = RenderProfile(name="master", width=1920, height=1080, fps=60, crf=18)
UHD_PROFILE = RenderProfile(name="uhd", width=3840, height=2160, fps=60, crf=18)


def load_profile(name):
    table = {"proxy": PROXY_PROFILE, "master": MASTER_PROFILE, "uhd": UHD_PROFILE, "4k": UHD_PROFILE}
    if name not in table:
        raise ValueError(f"unknown profile: {name}")
    return table[name]


@dataclass(frozen=True)
class BeatLinterConfig:
    max_equations: int = 1
    soft_word_limit: int = 12
    hard_word_limit: int = 16
    worked_example_word_limit: int = 24

    def __post_init__(self):
        _require(self.max_equations == 1, "equation hard cap is 1")
        _require(self.soft_word_limit == 12, "soft word warning is 12")
        _require(self.hard_word_limit == 16, "standard hard cap is 16")
        _require(self.worked_example_word_limit == 24, "worked_example hard cap is 24")


@dataclass(frozen=True)
class SlideSpec:
    title: str = ""
    body: str = ""
    equation: str = ""
    gif: str = ""
    image: str = ""

    def __post_init__(self):
        for name in ("title", "body", "equation", "gif", "image"):
            _require(isinstance(getattr(self, name), str), f"slide.{name} must be a string")


@dataclass(frozen=True)
class SceneSpec:
    id: str
    kind: str
    title: str = ""
    duration_s: float = 8.0
    speaker: str = "host"
    voice_kind: str = "human"
    voice_sources: tuple = ()
    beat_kind: str = "standard"
    on_screen: str = ""
    narration: str = ""
    beats: tuple = ()
    beat_speakers: tuple = ()
    equation: str = ""
    manim_scene: str = ""
    zoom_pip: bool = False
    slide: SlideSpec = field(default_factory=SlideSpec)

    def __post_init__(self):
        _require(bool(self.id) and re.match(r"^[A-Za-z0-9_\-]+$", self.id), "scene id must be a short slug")
        _require(self.kind in ALLOWED_KINDS, f"unknown scene kind: {self.kind}")
        _require(self.speaker in ALLOWED_SPEAKERS, f"unknown speaker: {self.speaker}")
        _require(self.voice_kind in ALLOWED_VOICE_KINDS, f"unknown voice_kind: {self.voice_kind}")
        _require(self.beat_kind in ALLOWED_BEAT_KINDS, f"unknown beat_kind: {self.beat_kind}")
        _require(isinstance(self.narration, str), "narration must be a string")
        clean_beats = []
        clean_speakers = []
        explicit_speakers = tuple(self.beat_speakers or ())
        for idx, item in enumerate(self.beats or ()):
            if isinstance(item, dict):
                txt = str(item.get("text", "")).strip()
                spk = str(item.get("speaker") or self.speaker).strip()
            else:
                txt = str(item).strip()
                spk = str(explicit_speakers[idx]).strip() if idx < len(explicit_speakers) else self.speaker
            if not txt:
                continue
            _require(spk in ALLOWED_SPEAKERS, f"unknown beat speaker: {spk}")
            clean_beats.append(txt)
            clean_speakers.append(spk)
        object.__setattr__(self, "beats", tuple(clean_beats))
        object.__setattr__(self, "beat_speakers", tuple(clean_speakers))
        if clean_beats and not self.narration.strip():
            object.__setattr__(self, "narration", " ".join(clean_beats))
        _require(float(self.duration_s) > 0.0, "duration_s must be positive")
        sources = tuple(self.voice_sources) if self.voice_sources else (self.voice_kind,)
        object.__setattr__(self, "voice_sources", sources)
        for src in sources:
            _require(src in ALLOWED_VOICE_KINDS, f"unknown voice source: {src}")
        if not isinstance(self.slide, SlideSpec):
            object.__setattr__(self, "slide", SlideSpec(**dict(self.slide)))

    def beat_speaker(self, index):
        if 0 <= int(index) < len(self.beat_speakers):
            return self.beat_speakers[int(index)]
        return self.speaker


@dataclass(frozen=True)
class VideoManifest:
    slug: str
    title: str
    mode: str
    voice_mode: str
    theme: str
    scenes: tuple
    links: LinkSpec = field(default_factory=LinkSpec)
    summary: str = ""
    youtube_title: str = ""
    fps: int = 60
    width: int = 1920
    height: int = 1080
    lufs: float = -14.0
    transition_s: float = 0.35
    burn_subtitles: bool = False
    path: str = ""

    def __post_init__(self):
        _require(bool(self.slug) and re.match(r"^[A-Za-z0-9_\-]+$", self.slug), "slug must be a short id")
        _require(bool(self.title), "title is required")
        _require(self.mode in ALLOWED_MODES, f"unknown mode: {self.mode}")
        _require(self.voice_mode in ALLOWED_VOICE_MODES, f"unknown voice_mode: {self.voice_mode}")
        load_theme(self.theme)
        _require(len(self.scenes) >= 1, "at least one scene is required")
        _require(self.fps in (30, 60), "fps must be 30 or 60")
        _require(self.width % 2 == 0 and self.height % 2 == 0, "frame size must be even")
        _require(self.width > 0 and self.height > 0, "frame size must be positive")
        ids = [scene.id for scene in self.scenes]
        _require(len(ids) == len(set(ids)), "scene ids must be unique")
        if not isinstance(self.links, LinkSpec):
            object.__setattr__(self, "links", LinkSpec(**dict(self.links)))
        object.__setattr__(self, "scenes", tuple(self.scenes))

    @property
    def project_dir(self):
        if self.path:
            return Path(self.path).resolve().parent
        return Path("projects") / self.slug

    def scene_by_id(self, scene_id):
        for scene in self.scenes:
            if scene.id == scene_id:
                return scene
        raise ValueError(f"unknown scene: {scene_id}")


class ManifestLoader:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.is_file():
            raise ValueError(f"missing manifest: {self.path}")
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("pyyaml is required to load video.yaml") from exc
        with open(self.path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if not isinstance(raw, dict):
            raise ValueError("video.yaml must be a mapping")
        return self._from_mapping(raw)

    def save(self, manifest):
        try:
            import yaml
        except ImportError as exc:
            raise ValueError("pyyaml is required to write video.yaml") from exc
        payload = self._to_mapping(manifest)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
        print(f"---> saved data: {self.path}")
        return self.path

    def _from_mapping(self, raw):
        links = LinkSpec(**(raw.get("links") or {}))
        scenes = []
        for item in raw.get("scenes") or []:
            slide_raw = item.get("slide") or {}
            slide = SlideSpec(
                title=str(slide_raw.get("title", "")),
                body=str(slide_raw.get("body", "")),
                equation=str(slide_raw.get("equation", "")),
                gif=str(slide_raw.get("gif", "")),
                image=str(slide_raw.get("image", "")))
            sources = item.get("voice_sources") or ()
            scenes.append(SceneSpec(
                id=str(item.get("id", "")),
                kind=str(item.get("kind", "")),
                title=str(item.get("title", "")),
                duration_s=float(item.get("duration_s", 8.0)),
                speaker=str(item.get("speaker", "host")),
                voice_kind=str(item.get("voice_kind", "human")),
                voice_sources=tuple(sources),
                beat_kind=str(item.get("beat_kind", "standard")),
                on_screen=str(item.get("on_screen", "")),
                narration=str(item.get("narration", "")),
                beats=tuple(item.get("beats") or ()),
                equation=str(item.get("equation", "")),
                manim_scene=str(item.get("manim_scene", "")),
                zoom_pip=bool(item.get("zoom_pip", False)),
                slide=slide))
        return VideoManifest(
            slug=str(raw.get("slug", self.path.parent.name)),
            title=str(raw.get("title", "")),
            mode=str(raw.get("mode", "solo")),
            voice_mode=str(raw.get("voice_mode", "solo_human")),
            theme=str(raw.get("theme", "slate_3b1b")),
            scenes=tuple(scenes),
            links=links,
            summary=str(raw.get("summary", "")),
            youtube_title=str(raw.get("youtube_title", raw.get("title", ""))),
            fps=int(raw.get("fps", 60)),
            width=int(raw.get("width", 1920)),
            height=int(raw.get("height", 1080)),
            lufs=float(raw.get("lufs", -14.0)),
            transition_s=float(raw.get("transition_s", 0.35)),
            burn_subtitles=bool(raw.get("burn_subtitles", False)),
            path=str(self.path.resolve()))

    def _to_mapping(self, manifest):
        scenes = []
        for scene in manifest.scenes:
            multi_spk = any(spk != scene.speaker for spk in scene.beat_speakers)
            if multi_spk:
                beats_out = [
                    {"speaker": spk, "text": txt}
                    for spk, txt in zip(scene.beat_speakers, scene.beats)]
            else:
                beats_out = list(scene.beats)
            scenes.append({
                "id": scene.id, "kind": scene.kind, "title": scene.title,
                "duration_s": scene.duration_s, "speaker": scene.speaker,
                "voice_kind": scene.voice_kind, "voice_sources": list(scene.voice_sources),
                "beat_kind": scene.beat_kind, "on_screen": scene.on_screen,
                "narration": scene.narration, "beats": beats_out,
                "equation": scene.equation, "manim_scene": scene.manim_scene,
                "zoom_pip": scene.zoom_pip,
                "slide": {
                    "title": scene.slide.title, "body": scene.slide.body,
                    "equation": scene.slide.equation, "gif": scene.slide.gif,
                    "image": scene.slide.image}})
        return {
            "slug": manifest.slug, "title": manifest.title, "mode": manifest.mode,
            "voice_mode": manifest.voice_mode, "theme": manifest.theme,
            "summary": manifest.summary, "youtube_title": manifest.youtube_title,
            "fps": manifest.fps, "width": manifest.width, "height": manifest.height,
            "lufs": manifest.lufs, "transition_s": manifest.transition_s,
            "burn_subtitles": manifest.burn_subtitles,
            "links": {
                "doi": manifest.links.doi, "arxiv": manifest.links.arxiv,
                "github": manifest.links.github, "web": manifest.links.web},
            "scenes": scenes}


@dataclass
class LintIssue:
    scene_id: str
    level: str
    message: str


COMPLEX_WORD_REPLACEMENTS = {
    "utilize": "use",
    "utilizes": "uses",
    "utilizing": "using",
    "employ": "use",
    "employs": "uses",
    "demonstrate": "show",
    "demonstrates": "shows",
    "elucidate": "explain",
    "obtain": "get",
    "obtains": "gets",
    "obey": "follow",
    "obeys": "follows",
    "exist": "be",
    "exists": "is",
    "extend": "go to",
    "extends": "works on",
    "facilitate": "help",
    "commence": "start",
    "initiate": "start",
    "terminate": "stop",
    "retain": "keep",
    "retains": "keeps",
    "diminish": "shrink",
    "diminishes": "shrinks",
    "mitigate": "cut",
    "propagate": "spread",
    "propagates": "spreads",
    "discretize": "cut into points",
    "discretizes": "cuts into points",
    "subtracting": "taking",
    "drains": "takes out",
    "explode": "blow up",
    "explodes": "blows up",
    "sufficient": "enough",
    "subsequent": "next",
    "magnitude": "size",
    "curvature": "bend",
    "secant": "chord",
    "closed-form": "exact",
    "oscillation": "zigzag",
    "oscillations": "zigzags",
    "amplification": "growth",
    "numerous": "many",
    "substantial": "big",
    "negligible": "tiny",
    "identical": "same",
    "adjacent": "next to",
    "interactive": "live",
    "outward": "out",
    "parsimonious": "simple",
    "tractable": "manageable",
    "requisite": "needed",
    "prerequisites": "requirements",
    "coalesce": "merge",
    "necessitate": "need",
    "ablation": "controlled test",
    "ablations": "controlled tests",
    "ablate": "test without",
    "corpus": "dataset",
    "corpora": "datasets",
}


class BeatLinter:
    EQUATION_RE = re.compile(r"(\$[^$]+\$|\\\(|\\\[|\\frac|\\sigma|\\theta)")
    INLINE_MATH_RE = re.compile(r"\$[^$]+\$|\\\([^)]+\\\)|\\\[[^\]]+\\\]")
    URL_RE = re.compile(
        r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)",
        re.IGNORECASE,
    )
    COMPLEX_WORD_RE = re.compile(
        r"(?<![A-Za-z0-9_\\])("
        + "|".join(re.escape(w) for w in sorted(COMPLEX_WORD_REPLACEMENTS, key=len, reverse=True))
        + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )

    def __init__(self, config=None):
        self.config = config or BeatLinterConfig()

    def lint(self, manifest):
        issues = []
        for scene in manifest.scenes:
            issues.extend(self._lint_scene(scene))
        return issues

    def passed(self, issues):
        return not any(item.level == "FAIL" for item in issues)

    def report_lines(self, issues):
        lines = []
        for item in issues:
            lines.append(f"{item.level} {item.scene_id}: {item.message}")
        if not issues:
            lines.append("PASS all beats")
        return lines

    def _lint_scene(self, scene):
        issues = []
        text = scene.on_screen or scene.title
        words = [part for part in re.split(r"\s+", text.strip()) if part]
        n_words = len(words)
        hard = (self.config.worked_example_word_limit
                if scene.beat_kind == "worked_example" else self.config.hard_word_limit)
        if n_words > hard:
            issues.append(LintIssue(scene.id, "FAIL", f"{n_words} words exceeds hard cap {hard}"))
        elif n_words > self.config.soft_word_limit:
            issues.append(LintIssue(scene.id, "WARN", f"{n_words} words exceeds soft cap {self.config.soft_word_limit}"))
        n_eq = self._count_equations(scene)
        if n_eq > self.config.max_equations:
            issues.append(LintIssue(scene.id, "FAIL", f"{n_eq} equations exceeds hard cap {self.config.max_equations}"))
        sources = set(scene.voice_sources) | {scene.voice_kind}
        if "human" in sources and "cloned" in sources:
            issues.append(LintIssue(scene.id, "FAIL", "real and cloned voice mixed in one scene"))
        if scene.kind == "slide_zoom" and not (scene.slide.title or scene.on_screen):
            issues.append(LintIssue(scene.id, "WARN", "slide beat has no title or on-screen line"))
        seen_complex = set()
        prose_fields = (
            scene.title, scene.on_screen, scene.narration,
            *scene.beats, scene.slide.title, scene.slide.body,
        )
        for field_text in prose_fields:
            if not field_text:
                continue
            plain = self.INLINE_MATH_RE.sub(" ", field_text)
            url_hit = self.URL_RE.search(plain)
            if url_hit:
                issues.append(LintIssue(
                    scene.id, "FAIL",
                    f"URL '{url_hit.group(0)}' is forbidden inside video text/narration (keep links in description metadata only)"))
            for match in self.COMPLEX_WORD_RE.finditer(plain):
                raw = match.group(1)
                key = raw.lower()
                if key in seen_complex:
                    continue
                seen_complex.add(key)
                issues.append(LintIssue(
                    scene.id, "FAIL",
                    f"complex word '{raw}' -> use '{COMPLEX_WORD_REPLACEMENTS[key]}'"))
        if not issues:
            issues.append(LintIssue(scene.id, "PASS", "beat is within limits"))
        return issues

    def _count_equations(self, scene):
        blobs = [scene.equation, scene.slide.equation, scene.on_screen, scene.slide.body]
        count = 0
        if scene.equation.strip():
            count += 1
        if scene.slide.equation.strip() and scene.slide.equation.strip() != scene.equation.strip():
            count += 1
        for blob in blobs:
            if blob and self.EQUATION_RE.search(blob) and not scene.equation.strip() and not scene.slide.equation.strip():
                count += 1
                break
        return count
