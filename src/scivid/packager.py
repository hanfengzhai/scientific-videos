from pathlib import Path
import json

from scivid.audio_ingest import Timeline
from scivid.manifest import ManifestLoader


class ReleasePackager:
    def __init__(self, manifest):
        self.manifest = manifest
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.release_dir = self.project_dir / "release"

    def package(self):
        self.release_dir.mkdir(parents=True, exist_ok=True)
        chapters = self.build_chapters()
        chapters_path = self.release_dir / "chapters.json"
        with open(chapters_path, "w", encoding="utf-8") as handle:
            json.dump({"chapters": chapters}, handle, indent=2)
        print(f"---> saved data: {chapters_path}")
        desc_path = self.release_dir / "youtube_description.txt"
        with open(desc_path, "w", encoding="utf-8") as handle:
            handle.write(self.build_description(chapters))
        print(f"---> saved data: {desc_path}")
        return {"chapters": str(chapters_path), "description": str(desc_path)}

    def scene_durations(self):
        timeline_path = self.build_dir / "timeline.json"
        durations = []
        if timeline_path.is_file():
            timeline = Timeline.load(timeline_path)
            for scene in self.manifest.scenes:
                try:
                    durations.append(float(timeline.cue(scene.id).duration_s))
                except ValueError:
                    durations.append(float(scene.duration_s))
            return durations
        return [float(scene.duration_s) for scene in self.manifest.scenes]

    def build_chapters(self):
        chapters = []
        cursor = 0.0
        durations = self.scene_durations()
        for scene, duration in zip(self.manifest.scenes, durations):
            chapters.append({
                "id": scene.id,
                "title": scene.title or scene.on_screen or scene.id,
                "start_s": cursor,
                "stamp": self._stamp(cursor)})
            cursor += float(duration)
        return chapters

    def build_description(self, chapters):
        title = self.manifest.youtube_title or self.manifest.title
        summary = self.manifest.summary.strip() or title
        lines = [title, "", summary, "", "Chapters"]
        for item in chapters:
            lines.append(f"{item['stamp']} {item['title']}")
        links = self.manifest.links
        link_lines = []
        if links.doi:
            link_lines.append(f"DOI: {links.doi}")
        if links.arxiv:
            link_lines.append(f"arXiv: {links.arxiv}")
        if links.github:
            link_lines.append(f"Code: {links.github}")
        if links.web:
            link_lines.append(f"Web: {links.web}")
        if link_lines:
            lines.extend(["", "Links"])
            lines.extend(link_lines)
        if links.github:
            lines.extend(["", f"Code and notes: {links.github}"])
        lines.append("")
        return "\n".join(lines)

    def _stamp(self, seconds):
        total = max(0, int(round(float(seconds))))
        hours, rem = divmod(total, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours:d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"


def package_from_yaml(path):
    manifest = ManifestLoader(path).load()
    return ReleasePackager(manifest).package()
