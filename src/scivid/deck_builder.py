from pathlib import Path
import html, json, shutil, subprocess

from scivid.manim_runner import FONT_NAME, LMODERN_PREAMBLE
from scivid.themes import load_theme


SLIDE_FONT_PX = 36
PPTX_FONT_PT = 28
EQ_DPI = 600


def _which_optional(name):
    found = shutil.which(name)
    if found:
        return found
    tiny = Path.home() / ".TinyTeX" / "bin" / "x86_64-linux" / name
    if tiny.is_file():
        return str(tiny)
    return ""


def _hex_rgb(color):
    if not isinstance(color, str) or not color.startswith("#") or len(color) != 7:
        raise ValueError("color must be #RRGGBB")
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _strip_math(tex):
    blob = str(tex or "").strip()
    if blob.startswith("$$") and blob.endswith("$$"):
        return blob[2:-2].strip()
    if blob.startswith("$") and blob.endswith("$"):
        return blob[1:-1].strip()
    if blob.startswith("\\(") and blob.endswith("\\)"):
        return blob[2:-2].strip()
    if blob.startswith("\\[") and blob.endswith("\\]"):
        return blob[2:-2].strip()
    return blob


class DeckBuilder:
    def __init__(self, manifest, tokens=None):
        self.manifest = manifest
        self.tokens = tokens or load_theme(manifest.theme)
        self.project_dir = Path(manifest.project_dir)
        self.build_dir = self.project_dir / "build"
        self.decks_dir = self.build_dir / "decks"
        self.eq_dir = self.decks_dir / "equations"
        self.gif_dir = self.decks_dir / "gifs"

    def build(self):
        self.decks_dir.mkdir(parents=True, exist_ok=True)
        self.eq_dir.mkdir(parents=True, exist_ok=True)
        self.gif_dir.mkdir(parents=True, exist_ok=True)
        slides = [scene for scene in self.manifest.scenes if scene.kind == "slide_zoom"]
        records = []
        for scene in slides:
            records.append(self._prepare_slide(scene))
        html_path = self.build_html(records)
        pptx_path = self.build_pptx(records)
        index_path = self.decks_dir / "decks.json"
        with open(index_path, "w", encoding="utf-8") as handle:
            json.dump({"slides": records, "html": str(html_path), "pptx": str(pptx_path)}, handle, indent=2)
        print(f"---> saved data: {index_path}")
        return {"html": html_path, "pptx": pptx_path, "slides": records}

    def render_equation_png(self, scene, equation):
        tex = _strip_math(equation)
        if not tex:
            return ""
        dst = self.eq_dir / f"{scene.id}.png"
        pdflatex = _which_optional("pdflatex")
        pdftoppm = _which_optional("pdftoppm")
        if not pdflatex or not pdftoppm:
            return ""
        work = self.eq_dir / f".tex_{scene.id}"
        work.mkdir(parents=True, exist_ok=True)
        tex_path = work / "equation.tex"
        body = (
            "\\documentclass[preview,border=10pt]{standalone}\n"
            + LMODERN_PREAMBLE
            + "\\usepackage{xcolor}\n"
            + "\\begin{document}\n"
            + "\\color{black}\n"
            + f"$\\displaystyle {tex}$\n"
            + "\\end{document}\n"
        )
        with open(tex_path, "w", encoding="utf-8") as handle:
            handle.write(body)
        compile_cmd = [
            pdflatex, "-interaction=nonstopmode", "-halt-on-error",
            "-output-directory", str(work), str(tex_path)]
        compiled = subprocess.run(compile_cmd, capture_output=True, text=True)
        pdf_path = work / "equation.pdf"
        if compiled.returncode != 0 or not pdf_path.is_file():
            return ""
        ppm_cmd = [
            pdftoppm, "-png", "-r", str(EQ_DPI), "-singlefile",
            str(pdf_path), str(work / "equation")]
        converted = subprocess.run(ppm_cmd, capture_output=True, text=True)
        png_path = work / "equation.png"
        if converted.returncode != 0 or not png_path.is_file():
            return ""
        self._make_transparent(png_path, dst)
        print(f"---> saved figure: {dst}")
        return str(dst)

    def optimize_gif(self, src, dst_gif=None, dst_mp4=None, stem="clip"):
        src = Path(src)
        if not src.is_file():
            raise ValueError(f"missing animation: {src}")
        ffmpeg = _which_optional("ffmpeg")
        if not ffmpeg:
            raise ValueError("ffmpeg is required to optimize GIFs")
        self.gif_dir.mkdir(parents=True, exist_ok=True)
        dst_gif = Path(dst_gif) if dst_gif else self.gif_dir / f"{stem}.gif"
        dst_mp4 = Path(dst_mp4) if dst_mp4 else self.gif_dir / f"{stem}.mp4"
        palette = self.gif_dir / f"{stem}_palette.png"
        bg = self.tokens.bg.lstrip("#")
        scale = "fps=12,scale=960:-2:flags=lanczos"
        pass1 = [
            ffmpeg, "-y", "-i", str(src),
            "-vf", f"{scale},palettegen=stats_mode=diff",
            str(palette)]
        self._run(pass1)
        pass2 = [
            ffmpeg, "-y", "-i", str(src), "-i", str(palette),
            "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5",
            "-loop", "0", str(dst_gif)]
        self._run(pass2)
        print(f"---> saved figure: {dst_gif}")
        mp4_cmd = [
            ffmpeg, "-y", "-i", str(src),
            "-vf", f"scale=960:-2:flags=lanczos,pad=ceil(iw/2)*2:ceil(ih/2)*2:(ow-iw)/2:(oh-ih)/2:color=0x{bg}",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(dst_mp4)]
        self._run(mp4_cmd)
        print(f"---> saved video: {dst_mp4}")
        if palette.is_file():
            palette.unlink()
        return dst_gif, dst_mp4

    def build_html(self, records):
        path = self.decks_dir / "presenter.html"
        slides_html = []
        katex_needed = False
        for index, row in enumerate(records):
            katex_needed = katex_needed or (row.get("equation") and not row.get("equation_png"))
            slides_html.append(self._html_slide(row, index))
        katex_head = ""
        katex_boot = ""
        if katex_needed:
            katex_head = (
                '<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
                '<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>'
            )
            katex_boot = (
                "document.querySelectorAll('[data-tex]').forEach(function(node){"
                "if(window.katex){katex.render(node.getAttribute('data-tex'), node,"
                "{throwOnError:false, displayMode:true});}});"
            )
        bg = self.tokens.bg
        ink = self.tokens.ink
        accent = self.tokens.accent
        page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(self.manifest.title)}</title>
{katex_head}
<style>
html, body {{
  margin: 0; padding: 0; width: 100%; height: 100%;
  background: {bg}; color: {ink};
  font-family: "{FONT_NAME}", "LM Roman 10", serif;
  font-size: {SLIDE_FONT_PX}px; font-weight: 400;
}}
.deck {{ width: 100%; height: 100%; }}
.slide {{
  display: none; box-sizing: border-box; width: 100%; height: 100%;
  padding: 6vh 7vw; }}
.slide.active {{ display: flex; flex-direction: column; justify-content: center; gap: 3vh; }}
.line, .eq, .hint {{
  font-family: "{FONT_NAME}", "LM Roman 10", serif;
  font-size: {SLIDE_FONT_PX}px; font-weight: 400; color: {ink}; margin: 0;
}}
.eq {{ color: {accent}; text-align: center; }}
.eq img {{ max-width: 86vw; max-height: 28vh; height: auto; width: auto; }}
.media {{ display: flex; justify-content: center; align-items: center; }}
.media img, .media video {{ max-width: 72vw; max-height: 48vh; width: auto; height: auto; }}
.hint {{ opacity: 0.7; }}
</style>
</head>
<body>
<div class="deck">
{''.join(slides_html) if slides_html else self._html_empty()}
</div>
<script>
(function(){{
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var index = 0;
  function show(next){{
    if(!slides.length) return;
    index = (next + slides.length) % slides.length;
    slides.forEach(function(node, i){{
      if(i === index) node.classList.add('active');
      else node.classList.remove('active');
    }});
    slides.forEach(function(node){{
      node.querySelectorAll('video').forEach(function(vid){{
        if(node.classList.contains('active')){{ vid.play().catch(function(){{}}); }}
        else {{ vid.pause(); }}
      }});
    }});
  }}
  function fullscreen(){{
    var root = document.documentElement;
    if(!document.fullscreenElement){{
      if(root.requestFullscreen) root.requestFullscreen();
    }} else if(document.exitFullscreen){{
      document.exitFullscreen();
    }}
  }}
  document.addEventListener('keydown', function(event){{
    if(event.key === 'ArrowRight' || event.key === ' ') {{ event.preventDefault(); show(index + 1); }}
    if(event.key === 'ArrowLeft') {{ event.preventDefault(); show(index - 1); }}
    if(event.key === 'f' || event.key === 'F') {{ event.preventDefault(); fullscreen(); }}
  }});
  {katex_boot}
  show(0);
}})();
</script>
</body>
</html>
"""
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(page)
        print(f"---> saved data: {path}")
        return path

    def build_pptx(self, records):
        try:
            from pptx import Presentation
            from pptx.dml.color import RGBColor
            from pptx.enum.text import PP_ALIGN
            from pptx.util import Inches, Pt
        except ImportError as exc:
            raise ValueError("python-pptx is required to write slides.pptx") from exc
        path = self.decks_dir / "slides.pptx"
        deck = Presentation()
        deck.slide_width = Inches(13.333333)
        deck.slide_height = Inches(7.5)
        blank = deck.slide_layouts[6]
        bg = RGBColor(*_hex_rgb(self.tokens.bg))
        ink = RGBColor(*_hex_rgb(self.tokens.ink))
        accent = RGBColor(*_hex_rgb(self.tokens.accent))
        rows = records or [{"title": self.manifest.title, "body": "", "equation": "",
                            "equation_png": "", "gif": "", "mp4": "", "image": ""}]
        for row in rows:
            slide = deck.slides.add_slide(blank)
            fill = slide.background.fill
            fill.solid()
            fill.fore_color.rgb = bg
            title = row.get("title") or row.get("body") or self.manifest.title
            box = slide.shapes.add_textbox(Inches(0.7), Inches(0.35), Inches(12.0), Inches(1.1))
            frame = box.text_frame
            frame.word_wrap = True
            para = frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT
            run = para.add_run()
            run.text = title
            run.font.name = FONT_NAME
            run.font.size = Pt(PPTX_FONT_PT)
            run.font.bold = False
            run.font.color.rgb = ink
            top = 1.6
            eq_png = row.get("equation_png") or ""
            if eq_png and Path(eq_png).is_file():
                slide.shapes.add_picture(eq_png, Inches(1.4), Inches(top), height=Inches(1.3))
                top = 3.1
            elif row.get("equation"):
                eq_box = slide.shapes.add_textbox(Inches(0.7), Inches(top), Inches(12.0), Inches(1.1))
                eq_frame = eq_box.text_frame
                eq_para = eq_frame.paragraphs[0]
                eq_para.alignment = PP_ALIGN.CENTER
                eq_run = eq_para.add_run()
                eq_run.text = _strip_math(row.get("equation"))
                eq_run.font.name = FONT_NAME
                eq_run.font.size = Pt(PPTX_FONT_PT)
                eq_run.font.bold = False
                eq_run.font.color.rgb = accent
                top = 2.9
            media = row.get("gif") or row.get("image") or ""
            if media and Path(media).is_file():
                slide.shapes.add_picture(media, Inches(3.2), Inches(top), height=Inches(3.4))
        deck.save(str(path))
        print(f"---> saved data: {path}")
        return path

    def _prepare_slide(self, scene):
        title = scene.slide.title or scene.on_screen or scene.title
        body = scene.slide.body or scene.on_screen
        equation = scene.slide.equation or scene.equation
        eq_png = self.render_equation_png(scene, equation) if equation else ""
        gif_path = ""
        mp4_path = ""
        image_path = ""
        if scene.slide.gif:
            src = self._resolve_asset(scene.slide.gif)
            if src is not None and src.is_file():
                gif_path, mp4_path = self.optimize_gif(src, stem=scene.id)
                gif_path, mp4_path = str(gif_path), str(mp4_path)
        if scene.slide.image:
            src = self._resolve_asset(scene.slide.image)
            if src is not None and src.is_file():
                image_path = str(src)
        return {
            "id": scene.id, "title": title, "body": body, "equation": equation,
            "equation_png": eq_png, "gif": gif_path, "mp4": mp4_path, "image": image_path}

    def _resolve_asset(self, rel):
        path = Path(rel)
        if path.is_file():
            return path
        candidate = self.project_dir / rel
        if candidate.is_file():
            return candidate
        return None

    def _html_slide(self, row, index):
        active = " active" if index == 0 else ""
        title = html.escape(row.get("title") or "")
        body = html.escape(row.get("body") or "")
        parts = [f'<section class="slide{active}" data-id="{html.escape(row.get("id", ""))}">']
        if title:
            parts.append(f'<p class="line">{title}</p>')
        if body and body != title:
            parts.append(f'<p class="line">{body}</p>')
        eq_png = row.get("equation_png") or ""
        equation = row.get("equation") or ""
        if eq_png and Path(eq_png).is_file():
            rel = Path(eq_png).name
            parts.append(
                f'<div class="eq"><img src="equations/{html.escape(rel)}" alt=""></div>')
        elif equation:
            parts.append(
                f'<div class="eq" data-tex="{html.escape(_strip_math(equation), quote=True)}"></div>')
        gif_path = row.get("gif") or ""
        mp4_path = row.get("mp4") or ""
        image_path = row.get("image") or ""
        if gif_path and Path(gif_path).is_file():
            gif_name = Path(gif_path).name
            mp4_name = Path(mp4_path).name if mp4_path else ""
            if mp4_name:
                parts.append(
                    '<div class="media"><video autoplay loop muted playsinline '
                    f'src="gifs/{html.escape(mp4_name)}"></video></div>')
            else:
                parts.append(
                    f'<div class="media"><img src="gifs/{html.escape(gif_name)}" alt=""></div>')
        elif image_path and Path(image_path).is_file():
            rel = self._html_media_src(image_path)
            parts.append(f'<div class="media"><img src="{html.escape(rel)}" alt=""></div>')
        parts.append("</section>")
        return "\n".join(parts)

    def _html_empty(self):
        title = html.escape(self.manifest.title)
        return f'<section class="slide active"><p class="line">{title}</p></section>'

    def _html_media_src(self, path):
        path = Path(path).resolve()
        try:
            rel = path.relative_to(self.decks_dir.resolve())
            return str(rel).replace("\\", "/")
        except ValueError:
            dest = self.decks_dir / path.name
            if path != dest:
                shutil.copy2(path, dest)
            return path.name

    def _make_transparent(self, src, dst):
        src, dst = Path(src), Path(dst)
        try:
            from PIL import Image
        except ImportError:
            shutil.copy2(src, dst)
            return dst
        image = Image.open(src).convert("RGBA")
        ink = _hex_rgb(self.tokens.ink)
        pixels = image.load()
        width, height = image.size
        for y in range(height):
            for x in range(width):
                r, g, b, a = pixels[x, y]
                if r > 245 and g > 245 and b > 245:
                    pixels[x, y] = (ink[0], ink[1], ink[2], 0)
                else:
                    darkness = 255 - int(round(0.299 * r + 0.587 * g + 0.114 * b))
                    alpha = max(0, min(255, darkness if darkness > 12 else 0))
                    pixels[x, y] = (ink[0], ink[1], ink[2], alpha if a else 0)
        image.save(dst)
        return dst

    def _run(self, cmd):
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise ValueError(result.stderr[-2000:] or "ffmpeg failed")
        return result
