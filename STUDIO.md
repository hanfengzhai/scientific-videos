# Studio

The Studio is a lean three-view editor over `video.yaml`. It is not a drag-and-drop timeline.

## Views

1. **Storyboard and beat check.** Edit metadata, reorder scene cards, see PASS / WARN / FAIL badges, save `video.yaml`, and generate slides plus looping GIFs.
2. **Zoom cue cards and take picker.** Open the untimed fullscreen cards, set the Zoom recording path, ingest and slice on `RETAKE`, and keep the winning take for each beat.
3. **Proxy preview and master export.** Scrub 480p scene proxies, watch `build/status.json`, build a 480p proxy or a 1080p / 4K master, and copy the YouTube title, chapters, and description.

## Launch

On a workstation:

```bash
scivid studio projects/<slug>/video.yaml --host 127.0.0.1 --port 8765
```

On a remote host, start the same command, then forward the port from your local machine:

```bash
ssh -fN -L 8765:127.0.0.1:8765 <remote-host>
```

Open `http://127.0.0.1:8765`. Prompt cards live at `/prompt-cards`.

If the local server is down, the page can still import and export `video.yaml` as a static file.

## Recording

Open the prompt cards, speak one beat at a time, and say `RETAKE <id>` for a do-over. Drop `screen.mp4` and optional `cam.mp4` into `projects/<slug>/zoom/`, then run ingest.

Keep one voice kind per scene. A real human take and a cloned take never share a scene.

## Build order

1. Lint the manifest.
2. Ingest audio and write `build/timeline.json`.
3. Build decks for `slide_zoom` scenes.
4. Build a 480p proxy, then a master.
5. Package chapters and the YouTube description.

Live progress is in `projects/<slug>/build/status.json`.
