from pathlib import Path
import argparse, sys

from scivid.assembler import MasterAssembler
from scivid.audio_ingest import ZoomIngestor
from scivid.manifest import BeatLinter, ManifestLoader, SceneSpec, SlideSpec, VideoManifest
from scivid.packager import ReleasePackager
from scivid.themes import load_theme


STARTER_YAML_SCENES = (
    SceneSpec(
        id="s01_hook", kind="manim_2d", title="Open with the puzzle",
        duration_s=20.0, speaker="host", voice_kind="human",
        on_screen="What changes when the sample shrinks", beat_kind="standard"),
    SceneSpec(
        id="s02_idea", kind="slide_zoom", title="State the core idea",
        duration_s=40.0, speaker="human_zoom", voice_kind="human",
        on_screen="One length scale sets the size effect", zoom_pip=True,
        slide=SlideSpec(title="Core idea", body="One length scale sets the size effect")),
)


class SciVidCLI:
    def __init__(self, argv=None):
        self.argv = list(sys.argv[1:] if argv is None else argv)
        self.parser = self._build_parser()

    def run(self):
        args = self.parser.parse_args(self.argv)
        if not getattr(args, "command", None):
            self.parser.print_help()
            return 2
        handler = getattr(self, f"cmd_{args.command}")
        return int(handler(args) or 0)

    def cmd_init(self, args):
        slug = args.slug
        if not slug:
            raise ValueError("slug is required")
        project = Path("projects") / slug
        yaml_path = project / "video.yaml"
        if yaml_path.exists() and not args.force:
            raise ValueError(f"already exists: {yaml_path}")
        (project / "zoom").mkdir(parents=True, exist_ok=True)
        (project / "assets").mkdir(parents=True, exist_ok=True)
        (project / "scenes").mkdir(parents=True, exist_ok=True)
        load_theme(args.theme)
        manifest = VideoManifest(
            slug=slug, title=args.title or slug.replace("_", " "),
            mode=args.mode, voice_mode=args.voice_mode, theme=args.theme,
            scenes=STARTER_YAML_SCENES, summary="", youtube_title=args.title or slug,
            path=str(yaml_path.resolve()))
        ManifestLoader(yaml_path).save(manifest)
        return 0

    def cmd_lint(self, args):
        manifest = ManifestLoader(args.manifest).load()
        issues = BeatLinter().lint(manifest)
        for line in BeatLinter().report_lines(issues):
            print(line)
        return 0 if BeatLinter().passed(issues) else 1

    def cmd_ingest(self, args):
        manifest = ManifestLoader(args.manifest).load()
        source = Path(args.source) if args.source else Path(manifest.project_dir) / "zoom" / "screen.mp4"
        cam = Path(args.cam) if args.cam else None
        transcript = Path(args.transcript) if args.transcript else None
        ZoomIngestor(
            manifest, source, cam=cam, transcript=transcript,
            speedup=args.speedup, fps=args.fps).ingest()
        return 0

    def cmd_decks(self, args):
        manifest = ManifestLoader(args.manifest).load()
        try:
            from scivid.deck_builder import DeckBuilder
        except ImportError as exc:
            raise ValueError("deck builder is not installed yet") from exc
        from scivid.themes import load_theme as _load_theme
        DeckBuilder(manifest, _load_theme(manifest.theme)).build()
        return 0

    def cmd_voice(self, args):
        manifest = ManifestLoader(args.manifest).load()
        issues = BeatLinter().lint(manifest)
        if not BeatLinter().passed(issues):
            for line in BeatLinter().report_lines(issues):
                print(line)
            raise ValueError("lint failed")
        voice_options = {
            "ref_audio": args.voice_ref,
            "ref_text": args.voice_ref_text,
            "speed": args.voice_speed,
            "voice_dir": args.voice_dir}
        MasterAssembler(
            manifest, profile="proxy", voice_backend=args.voice,
            fit_voice=True, voice_options=voice_options).synthesize_voices()
        return 0

    def cmd_build(self, args):
        manifest = ManifestLoader(args.manifest).load()
        issues = BeatLinter().lint(manifest)
        if not BeatLinter().passed(issues):
            for line in BeatLinter().report_lines(issues):
                print(line)
            raise ValueError("lint failed")
        voice_options = {
            "ref_audio": args.voice_ref,
            "ref_text": args.voice_ref_text,
            "speed": args.voice_speed,
            "voice_dir": args.voice_dir}
        MasterAssembler(
            manifest, profile=args.profile, voice_backend=args.voice,
            fit_voice=args.fit_voice, voice_options=voice_options).build(
            dry_fallback=args.dry_fallback)
        return 0

    def cmd_package(self, args):
        manifest = ManifestLoader(args.manifest).load()
        ReleasePackager(manifest).package()
        return 0

    def cmd_studio(self, args):
        try:
            from studio.server import StudioServer
        except ImportError:
            try:
                import importlib.util
                server_path = Path(__file__).resolve().parents[2] / "studio" / "server.py"
                if not server_path.is_file():
                    raise ValueError("studio server is not installed yet")
                spec = importlib.util.spec_from_file_location("studio_server", server_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                StudioServer = module.StudioServer
            except Exception as exc:
                raise ValueError("studio server is not installed yet") from exc
        StudioServer(
            args.manifest, host=args.host, port=args.port, slurm=args.slurm).serve()
        return 0

    def _build_parser(self):
        parser = argparse.ArgumentParser(prog="scivid", description="Build scientific videos from video.yaml")
        sub = parser.add_subparsers(dest="command")

        init = sub.add_parser("init", help="create projects/<slug>/video.yaml")
        init.add_argument("slug")
        init.add_argument("--title", default="")
        init.add_argument("--mode", default="solo", choices=("solo", "duo_conversation", "team_handoff"))
        init.add_argument("--voice-mode", default="solo_human",
                          choices=("solo_human", "cloned", "duo_conversation", "team_handoff"))
        init.add_argument("--theme", default="slate_3b1b", choices=("slate_3b1b", "paper_light"))
        init.add_argument("--force", action="store_true")

        lint = sub.add_parser("lint", help="check beat word and equation caps")
        lint.add_argument("manifest")

        ingest = sub.add_parser("ingest", help="clean Zoom audio and write timeline.json")
        ingest.add_argument("manifest")
        ingest.add_argument("--source", default="")
        ingest.add_argument("--cam", default="")
        ingest.add_argument("--transcript", default="")
        ingest.add_argument("--speedup", type=float, default=None)
        ingest.add_argument("--fps", type=int, default=60, choices=(30, 60))

        decks = sub.add_parser("decks", help="build slide decks for slide_zoom scenes")
        decks.add_argument("manifest")

        voice_choices = ("silent", "edge_tts", "kokoro", "api", "f5_tts", "prebuilt")

        voice = sub.add_parser("voice", help="synthesize scene voice clips and write timeline.json")
        voice.add_argument("manifest")
        voice.add_argument("--voice", default="f5_tts", choices=voice_choices)
        voice.add_argument("--voice-ref", default="")
        voice.add_argument("--voice-ref-text", default="")
        voice.add_argument("--voice-speed", type=float, default=None)
        voice.add_argument("--voice-dir", default="")

        build = sub.add_parser("build", help="assemble proxy or master video")
        build.add_argument("manifest")
        build.add_argument("--profile", default="proxy", choices=("proxy", "master", "uhd", "4k"))
        build.add_argument("--voice", default="silent", choices=voice_choices)
        build.add_argument("--voice-ref", default="")
        build.add_argument("--voice-ref-text", default="")
        build.add_argument("--voice-speed", type=float, default=None)
        build.add_argument("--voice-dir", default="")
        build.add_argument("--fit-voice", action="store_true")
        build.add_argument("--dry-fallback", action="store_true")

        package = sub.add_parser("package", help="write YouTube chapters and description")
        package.add_argument("manifest")

        studio = sub.add_parser("studio", help="launch the 3-view Studio")
        studio.add_argument("manifest")
        studio.add_argument("--host", default="127.0.0.1")
        studio.add_argument("--port", type=int, default=8765)
        studio.add_argument("--slurm", action="store_true")
        return parser


def run_cli(argv=None):
    try:
        return SciVidCLI(argv=argv).run()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(run_cli())
