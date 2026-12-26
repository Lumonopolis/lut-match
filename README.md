# lut-match

Match two cameras or transfer the color of up to five film stills to a clip. Preview the grade locally in WebGL2 and export a 3D LUT, a Lightroom profile or a HaldCLUT. Media stays on your device.

[Open the Studio](https://lumonopolis.github.io/lut-match/) · [Watch full-res 24.2 s demo (1280×720)](https://lumonopolis.github.io/lut-match/showcase/)

[![lut-match film timing room: live WebGL2 split wipe, Cinex strength strip, 3-look pool, B-cam match, trackball trim and 3D RGB lattice](docs/assets/lut-match-showcase.webp)](https://lumonopolis.github.io/lut-match/showcase/)

## Try a shot match

1. Select **B-Cam Shift** with a single look active. The Studio selects **A-Cam Match**. If you already have a pool, select **A-Cam Match** and deselect the other looks.
2. Drag the white wipe to compare the original and the match. Hold `\` for the source. Tap a frame in the strength strip to pick one of seven fitted grades, or drag between them.
3. Open **Trim** and drag the midtones toward amber. Double-click a trackball to reset it. Select **3D Cube** and drag the lattice to inspect the transform.
4. **Export** writes a `.cube` (17³, 33³ or 65³), Lightroom/ACR `.xmp`, HaldCLUT PNG or graded frame PNG. **Copy FFmpeg** copies the command for the current cube filename.

For your own footage, use **Load** at the end of the Source strip. Scrub to a representative frame and select **Fit this frame**. Use **Add** on the Look strip to include your own stills. Swipe either strip sideways on a phone.

## Why it differs

- **Works from one still or a five-still pool:** Needs no before/after pairs (`img2lut`) or discrete palettes (`lutgen-rs`). Separates black/white roll-off, neutral split-toning, and color balance so even a single unrelated still beats the no-op identity baseline (`-15.0%` ΔE00 on held-out Kodak photos) and beats IDT-only (`-13.8%` ΔE00 on Kodak photos encoded as S-Log3), scaling cleanly to five pooled stills (`4.16` ΔE00) and paired shots.
- **Smooth `.cube` LUTs + Lightroom `.xmp`:** Unlike pixel-only color transfer (`color-matcher`), enforces `0.00%` lattice inversions in sRGB/Rec.709, protects skin tones, and exports Adobe Lightroom/ACR `.xmp` Creative Profiles alongside `.cube` and Level-8 HaldCLUT PNGs.
- **Live WebGL2 video grading & 3-way trim:** Drop an MP4, MOV, WebM, or still into the Browser Studio, scrub and re-fit from any frame, refine Shadows/Midtones/Highlights wheels and primaries live (`< 2 ms` per trim update) baked straight into the LUT, and check Vectorscope, Waveform, RGB Parade, and a rotatable 3D RGB lattice.
- **Pipeline-ready on CPU:** Use `srgb` after a DaVinci Resolve CST node, or bake `rec709`, `apple-log`, `slog3`, `vlog`, or `clog3` for monitors, OBS, and FFmpeg (`lut3d=file=grade.cube:interp=tetrahedral`). Runs a `33³` solve in `17–44 ms` in Node with no neural weights — your media stays on your device.

## Quickstart

```bash
pip install lut-match

# Fit a 33^3 .cube LUT + Adobe Lightroom .xmp Creative Profile + HaldCLUT PNG
lut-match fit --src slog3_frame.png --ref film_still.jpg -o print.cube --xmp print.xmp --hald print_hald8.png --idt slog3 --contrast 0.12

# Apply to one still or batch-grade a whole folder recursively
lut-match apply --lut print.cube --in shot.png --out graded.png
lut-match batch --lut print.cube --in-dir ./stills --out-dir ./graded --suffix _graded --recursive
```

```ts
// Download lut-match-core-0.3.0.tgz from GitHub Releases: npm install ./lut-match-core-0.3.0.tgz
import { applyColoristTrim, fitLut, serializeCube, serializeXmpProfile } from 'lut-match-core';

const base = fitLut({ source, references: [refStill], size: 33, mode: 'balanced', skinProtect: 0.5 });
const lut = applyColoristTrim(base, { contrast: 0.12, shadowTint: [-0.015, -0.02], highTint: [0.015, 0.02] });
const cube = serializeCube(lut);
const xmp = serializeXmpProfile(lut, { title: 'Cinema Print', group: 'lut-match' });
```

## Accuracy (Kodak-24, held-out real photos)

| Regime | `lut-match` ΔE00 ↓ | No-op / IDT-only ↓ | Best transfer baseline ↓ | Inversions |
| --- | ---: | ---: | ---: | ---: |
| Paired recovery | **1.43** | 5.99 | 1.50 (`mkl_oklab`, 4.0% inv) | **0.00%** |
| 5-still transfer | **4.16** | 6.10 | 7.19 (`reinhard_lab`, 6.0% inv) | **0.00%** |
| Single still (`Balanced` / `Creative`) | **5.09** / **5.29** | 5.99 | 12.59 (`reinhard_lab`, 8.5% inv) | **0.00%** |
| Kodak photos encoded as S-Log3 → Look (`Balanced` / `Creative`) | **5.17** / **5.40** | 6.00 | 12.63 (`reinhard_lab`) | — |

See the [benchmarks and solver parity results](BENCHMARKS.md) or [reproduce the Studio checks and showcase](qa/README.md).

## Limits, attributions, and license

Global 3D LUTs cannot reproduce spatial film effects (grain, halation, vignetting). Wide-gamut Log IDTs (`apple-log`, `slog3`, `vlog`, `clog3`) introduce physically expected negative off-diagonal matrix terms at extreme gamut edges.

The Studio and showcase use graded excerpts from *Tears of Steel* by the Blender Foundation ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)). The B-camera color shift is simulated. See [sample credits and adaptations](web/public/samples/ATTRIBUTION.md). The Studio bundles [B612 and B612 Mono under the SIL Open Font License](web/public/fonts/b612-OFL.txt).

MIT — [LICENSE](LICENSE).
