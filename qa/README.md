# Studio verification

Build the core and the Studio from the repository root. The browser checks use the same base path as GitHub Pages.

```sh
(cd packages/lut-match-core && npm ci && npm test)
(cd web && npm ci && VITE_BASE=/lut-match/ npm run build)
python -m pip install playwright 'Pillow>=10.1'
python -m playwright install chromium webkit
python qa/verify_studio.py
```

The runner writes [the flow report](frontend-review.json) and captures into this directory. It drives Chromium at 1280×900 and 390×844 with touch at 3× pixel density. It checks control sizes and reachability, grading, playback, uploads, the four scopes and the actual downloads and clipboard text.

## Compare exports to v0.2.0

Use the same machine, browser and graphics backend for both runs. Video and JPEG decoding can differ across renderers. Build a separate checkout of `0b7fbbd` with the first two commands above. Pass its built directory to the baseline collector. Choose a new directory for the files.

```sh
python qa/capture_v020.py ../lut-match-v020/web/dist /tmp/lut-match-v020
LUT_MATCH_BASELINE_DIR=/tmp/lut-match-v020 python qa/verify_studio.py
```

The collector records 40 files and 12 clipboard strings. Each viewport must reproduce them byte for byte. The comparison covers 17³, 33³ and 65³ grids for a single still, a three-still pool, a camera pair and a trimmed match. It also covers frame exports and a refit at 1.600 s.

## Reproduce the showcase

Install FFmpeg with libx264 and AAC support. Run from the current checkout after the Studio build.

```sh
python scripts/render_showcase_video.py --preview --review-dir /tmp/lut-preview
python scripts/render_showcase_video.py --review-dir /tmp/lut-film
python qa/verify_showcase.py /tmp/lut-film
```

The first command saves camera samples. The second replaces the [MP4](../docs/assets/lut-match-showcase.mp4) and [poster](../docs/assets/studio-poster.png), decodes frames from the MP4 and writes timed sheets and the action log to the review directory. The source runs through WebGL2 at explicit 24 fps sample times on a 30 fps timeline. The last command checks the streams, digital silence, faststart, playback and 20 seeks in mobile WebKit emulation. A physical iPhone is a separate check.
