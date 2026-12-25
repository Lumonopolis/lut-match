# lut-match

Fit smooth, zero-inversion Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`), Adobe Lightroom/ACR `.xmp` Creative Profiles, and HaldCLUT PNGs from film stills — with live 60 fps WebGL2 video grading, 3-way colorist trim wheels, interactive 3D RGB lattice scopes, and a Python batch CLI. Runs 100% locally. MIT.

**Try it:** [lumonopolis.github.io/lut-match](https://lumonopolis.github.io/lut-match/)

<p align="center">
  <img src="docs/assets/hero-compare.png" alt="lut-match v0.2.0 real-use showcase: Sony S-Log3 to Kodak 2383 print, B-Cam to A-Cam shot match, single-still portrait grade with skin guard, 3D RGB lattice, and Rec.709 vectorscope" width="100%" />
</p>

## Why it differs

- **Content-invariant single-still & multi-still solver:** Needs no before/after pairs (`img2lut`) or discrete palettes (`lutgen-rs`). Decomposes film black/white endpoints, narrow-chroma neutral-core split-toning, and shared-hue saturation ratios so **even a single unrelated still beats the no-op identity baseline** on held-out photos and Sony S-Log3 footage (`-15.0%` / `-13.8%` ΔE00), scaling seamlessly to 3–5 pooled stills and paired shots.
- **Zero-inversion `.cube` + Lightroom `.xmp`:** Unlike pixel-only transfer (`color-matcher`), projects onto a `0.00%`-inversion 3D lattice in sRGB/Rec.709, protects skin tones along the OKLab skin-hue locus, and exports spec-exact `32³` DNG `RGBTable` `.xmp` Creative Profiles alongside `.cube` and Level-8 HaldCLUT PNGs.
- **Live WebGL2 video grading & 3-way trim:** Drop any MP4/MOV/WebM clip or still into the browser Studio, scrub and re-fit from any frame, dial final taste with live `< 2 ms` 3-way Shadows/Midtones/Highlights wheels + primaries baked right into the LUT, and inspect live Vectorscope, Waveform, RGB Parade, and a rotatable 3D RGB Lattice.
- **Pipeline-ready & deterministic:** Use default `srgb` after a DaVinci Resolve CST node, or bake `rec709`, `apple-log`, `slog3`, `vlog`, or `clog3` for monitors, OBS, and FFmpeg (`lut3d=file=grade.cube:interp=tetrahedral`). ~27 ms for `33³` in Node V8, zero neural weights, `< 2.2e-7` Python↔TS parity.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-light.png" />
    <img src="docs/assets/studio-dark.png" alt="lut-match Browser Studio grading live cinema video with split-wipe, 3-way trim tabs, and interactive 3D RGB lattice" width="100%" />
  </picture>
</p>

## Quickstart

```bash
pip install lut-match

# Fit a 33^3 .cube LUT + Adobe Lightroom .xmp Creative Profile + HaldCLUT
lut-match fit --src slog3_frame.png --ref film_still.jpg -o print.cube --xmp print.xmp --idt slog3 --contrast 0.12

# Apply to one still or batch-grade a whole folder recursively
lut-match apply --lut print.cube --in shot.png --out graded.png
lut-match batch --lut print.cube --in-dir ./stills --out-dir ./graded --suffix _graded --recursive
```

```ts
// npm install lut-match-core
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
| Real S-Log3 → Look (`Balanced` / `Creative`) | **5.17** / **5.40** | 6.00 | 12.63 (`reinhard_lab`) | — |

Full tables, rival teardown, contact sheets, and 6-IDT + `.xmp` cross-codec parity: [BENCHMARKS.md](BENCHMARKS.md).

## Limits, attributions, and license

Global 3D LUTs cannot reproduce spatial film effects (grain, halation, vignetting). Wide-gamut Log IDTs (`apple-log`, `slog3`, `vlog`, `clog3`) introduce physically expected negative off-diagonal matrix terms at extreme gamut edges.

Built-in Studio demo footage is derived from the Blender Foundation open movie *Tears of Steel* (CC BY 3.0; see [web/public/samples/ATTRIBUTION.md](web/public/samples/ATTRIBUTION.md)).

MIT — [LICENSE](LICENSE).
