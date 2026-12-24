# Scientific videos

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

This repo is a lean template for designing, previewing, recording, and assembling scientific videos. Each project lives under `projects/<slug>/` and is driven by `video.yaml`.

Picture follows audio. Record or synthesize speech first (including per-sentence `beats` so animations lock to exact sentence timestamps), then time 2D and 3D Manim scenes, slides, and Zoom clips to that timeline.

## Quick start

On a workstation:

```bash
conda env create -f environment.yml
conda activate scivid
pip install -e ".[core,dev]"
scivid init demo_clip
scivid lint projects/demo_clip/video.yaml
scivid studio projects/demo_clip/video.yaml --host 127.0.0.1 --port 8765
```

Copy a starter from `templates/` when you want a full beat list.

On a Slurm cluster:

```bash
conda env create -f environment.yml
conda activate scivid
pip install -e ".[core,manim,dev]"
python scripts/run_tests.py
PROJECT_YAML=projects/<slug>/video.yaml sbatch slurm/run_pipeline.sbatch
```

From a local machine, tunnel to a remote Studio host:

```bash
ssh -fN -L 8765:127.0.0.1:8765 <remote-host>
```

Then open `http://127.0.0.1:8765`.

## Build order

1. Lint the beats in `video.yaml`.
2. Ingest Zoom audio (`scivid ingest`) or synthesize cloned speech (`scivid voice --voice f5_tts --voice-ref <clip.wav>`) to write `build/timeline.json`.
3. Build decks for every `slide_zoom` scene.
4. Build a 480p proxy, then a 1080p or 4K master (pass `--voice prebuilt --fit-voice` to reuse synthesized scene audio on a render host).
5. Package YouTube chapters and the description.

Keep personal voice reference clips outside version control (for example under the ignored `voices/` directory or passed via `SCIVID_VOICE_REF` and an optional matching `.txt` transcript). Keep one voice kind per scene: a real human take and a cloned take never share a scene.

## Video writing and design standards

Every project in this repository follows nine core rules enforced by `scivid lint` and scene checks:

1. Every spoken sentence flows smoothly from the previous sentence and leads into the next across the whole video.
2. Open with a vivid, curiosity-grabbing visual hook.
3. Lock each animation beat to the spoken sentence with continuous visual transitions across scenes.
4. Check every scientific statement, sign, and numerical solver before final render.
5. Prefer real 3D simulation visuals (exact `1:1:1` boxes) and genuine LaTeX Latin Modern Roman fonts.
6. Explain the physical meaning of every variable shown in an equation.
7. Always pick the simplest everyday word choice across titles, on-screen text, narration, and subtitles (checked automatically by `scivid lint`).
8. Keep a calm, unhurried teaching pace (~15–20 minutes for a full multi-part topic; never compress a multi-slide course into 2–4 rushed minutes) with zero audio lags (`0.000 s` stream offset via single-pass audio mastering).
9. Never put URLs or web addresses inside videos (on frames, slides, closing cards, narration, or subtitles); keep all clickable links strictly in `video.yaml` `links:` for the external video description.

## Architecture

- `src/scivid/manifest.py` loads `video.yaml` and checks beat word and equation caps.
- `src/scivid/audio_ingest.py` cleans Zoom audio and writes the cue timeline.
- `src/scivid/voice.py` provides narration backends (`silent`, `edge_tts`, `kokoro`, `api`, zero-shot `f5_tts`, and `prebuilt`).
- `src/scivid/manim_runner.py` renders duration-driven 2D and 3D scenes, with a theme card if Manim is missing.
- `src/scivid/deck_builder.py` writes equation PNGs, looping GIFs, `presenter.html`, and `slides.pptx`.
- `src/scivid/assembler.py` times picture to the timeline and joins the master.
- `src/scivid/packager.py` writes chapters and the YouTube description.

Allowed modes are `solo`, `duo_conversation`, and `team_handoff`. Allowed themes are `slate_3b1b` and `paper_light`.

## Starters and examples

- Studio notes: [STUDIO.md](STUDIO.md)
- Starter templates: [templates/](templates/)
- Yield surface example: [examples/yield_surface/](examples/yield_surface/)
- Finite Difference Method explainer: [projects/finite_difference_method/](projects/finite_difference_method/)

The yield surface example compares the von Mises cylinder with the Tresca hexagonal prism in a 1:1:1 box in principal stress space. Both surfaces are convex. The hydrostatic axis is the space diagonal, with right-handed axes e1 × e2 = e3.

## License

Licensed under [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`LicenseRef-MITNC-1.0`).
