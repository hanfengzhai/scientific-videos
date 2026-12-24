# Studio entry protocol

This repository is a single-branch (`main`) template for designing, previewing, recording, and assembling scientific videos. Each project lives under `projects/<slug>/` and is driven by `projects/<slug>/video.yaml`.

## Read first

1. Read this file and `STUDIO.md`.
2. Open `projects/<slug>/video.yaml` (or copy a starter from `templates/` once those files exist).
3. Run builds and tests on a workstation or remote compute node with FFmpeg and LaTeX installed.

## Start a project

```bash
scivid init <slug>
```

That writes `projects/<slug>/video.yaml`. Fill title, mode, voice mode, theme, links, and scene beats.

Allowed modes: `solo`, `duo_conversation`, `team_handoff`.

Allowed themes: `slate_3b1b`, `paper_light`.

Each scene needs a short on-screen line, at most one equation, and a speaker tag.

## Beat and quality rules (mandatory for all scientific videos)

- **Genuine LaTeX font everywhere:** All on-screen text and math MUST use genuine LaTeX Latin Modern Roman (`manim.Tex` / `manim.MathTex` with `\usepackage{lmodern}`), ONE uniform font size across every frame, zero bullet/middle-dot clutter, and zero overlaps. Never use `manim.Text(...)` sans-serif fallbacks.
- **Smooth sentence-to-sentence flow:** Every single spoken sentence must proceed directly from the previous sentence and introduce the next sentence across the entire video, including across scene boundaries.
- **Exciting opening and 3D simulation visuals:** Open with a vivid, memorable physical hook. Prefer rich 3D rotating or deforming effects and genuine numerical simulation visuals (with exact `1:1:1` 3D boxes) in mathematics and solid mechanics.
- **Exact sentence-to-visual sync and continuous transitions:** Every animation must match the exact sentence currently being spoken (use per-sentence `beats` so visuals never freeze while narrating new ideas), and every visual must transition smoothly from the previous scene into the next.
- **Explain every equation variable physically:** Whenever any equation appears on screen, clearly explain the physical meaning of every variable in spoken narration and highlight each symbol as it is named.
- **Simple everyday words:** Whenever a simpler, easier word conveys the same meaning, always use the simpler word.
- **No URLs inside videos:** Never display or speak raw URLs or domain addresses (`http://`, `https://`, `www.`, `.com`, `.org`, `.edu`, `.io`, `github.com/...`) on any video frame, closing card, slide-in-video overlay, narration, or subtitle. Keep all links strictly in `video.yaml` `links:` for the external description.
- **Multi-agent correctness audit:** Audit every statement, equation, sign convention, boundary assumption, simulation helper, and rendered frame before publishing.
- **Beat limits and voice separation:** At most one equation per beat; soft warning above 12 on-screen words; hard cap 16 words on a standard beat (24 on `worked_example`). Never mix a real human voice and a cloned voice inside the same scene.

Run:

```bash
scivid lint projects/<slug>/video.yaml
```

## Audio-first build

Stage A records or synthesizes speech first. Stage B times picture to that audio.

1. Record Zoom (screen + camera) or drop source clips into `projects/<slug>/zoom/`.
2. Ingest and slice takes:

```bash
scivid ingest projects/<slug>/video.yaml --source projects/<slug>/zoom/screen.mp4
```

This writes `projects/<slug>/build/timeline.json` with `cue_id`, `duration_s`, `start_s`, `end_s`, `speaker`, `clip_path`, and `retake_selected`.

3. Build decks when slide beats exist:

```bash
scivid decks projects/<slug>/video.yaml
```

4. Synthesize cloned voice narration (optional, using a local non-git 8–12 s reference clip plus matching `.txt` transcript) or build directly with a voice backend:

```bash
scivid voice projects/<slug>/video.yaml --voice f5_tts --voice-ref voices/speaker_ref.wav
scivid build projects/<slug>/video.yaml --profile proxy --voice prebuilt --fit-voice
scivid build projects/<slug>/video.yaml --profile master --voice prebuilt --fit-voice
```

For quick neural narration previews without a voice reference clip, pass `--voice edge_tts --fit-voice` directly to `scivid build`. Keep private voice reference files outside git (`voices/` is gitignored).

5. Write YouTube chapters and the description:

```bash
scivid package projects/<slug>/video.yaml
```

## Studio

Local:

```bash
scivid studio projects/<slug>/video.yaml --host 127.0.0.1 --port 8765
```

From a local machine, tunnel to a remote host:

```bash
ssh -fN -L 8765:127.0.0.1:8765 <remote-host>
```

Then open `http://127.0.0.1:8765`.

## Tests

```bash
conda env create -f environment.yml
conda activate scivid
pip install -e ".[core,dev]"
python scripts/run_tests.py
```

Cluster master builds:

```bash
PROJECT_YAML=projects/<slug>/video.yaml sbatch slurm/run_pipeline.sbatch
```

The submit script uses `SLURM_SUBMIT_DIR` and never the spool path from the shell source variables.
