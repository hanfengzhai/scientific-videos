from pathlib import Path
import shutil
import pytest

from scivid.deck_builder import DeckBuilder
from scivid.manifest import ManifestLoader
from scivid.themes import load_theme


ROOT = Path(__file__).resolve().parents[1]


def _copy_example(tmp_path):
    src = ROOT / "examples" / "yield_surface"
    dest = tmp_path / "yield_surface"
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("build", "*.mp4"))
    return dest / "video.yaml"


def test_deck_builder_writes_html_and_pptx(tmp_path):
    pytest.importorskip("pptx")
    yaml_path = _copy_example(tmp_path)
    manifest = ManifestLoader(yaml_path).load()
    tokens = load_theme(manifest.theme)
    result = DeckBuilder(manifest, tokens).build()
    html_path = Path(result["html"])
    pptx_path = Path(result["pptx"])
    assert html_path.is_file()
    assert pptx_path.is_file()
    page = html_path.read_text(encoding="utf-8")
    assert tokens.bg in page
    assert tokens.ink in page
    assert tokens.font in page
    assert "Latin Modern Roman" in page
    from pptx import Presentation
    from pptx.util import Pt
    deck = Presentation(str(pptx_path))
    assert len(deck.slides) >= 1
    slide = deck.slides[0]
    fill = slide.background.fill
    rgb = fill.fore_color.rgb
    assert str(rgb) == tokens.bg.lstrip("#").upper()
    texts = []
    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        for para in shape.text_frame.paragraphs:
            for run in para.runs:
                texts.append(run.text)
                assert run.font.name == tokens.font
                assert run.font.size == Pt(28)
                assert run.font.bold is False
    assert any(texts)
