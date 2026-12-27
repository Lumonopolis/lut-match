# lut-match

Match two cameras from a 24-patch ColorChecker or transfer the color of up to five film stills to a clip. Preview the grade locally in WebGL2 and export a DaVinci Resolve Studio `.dctl`, a 3D `.cube` LUT, a Lightroom `.xmp` profile, or a HaldCLUT PNG. Media stays on your device.

[Open the Studio](https://lumonopolis.github.io/lut-match/) · [Watch full-res 24.2 s demo (1280×720)](https://lumonopolis.github.io/lut-match/showcase/)

[![lut-match film timing room: live WebGL2 split wipe, Cinex strength strip, 3-look pool, B-cam match, trackball trim and 3D RGB lattice](docs/assets/lut-match-showcase.webp)](https://lumonopolis.github.io/lut-match/showcase/)

## Try a shot match or 24-patch chart calibration

1. **Shot Match (`Match`):** Select **B-Cam Shift** with a single look active, drag the white wipe to compare source and match, tap frames in the strength strip, refine in **Trim**, and inspect the transform in **3D Cube**.
2. **24-Patch ColorChecker (`Chart`):** Open **Chart** (or pick **Portrait CC** / **Chart S-Log3** in the Source strip). The detector locks the 4 outer corners (drag pins `1 / 6 / 19 / 24` or press **Flip 180°**), linearizes the camera OETF across 11 published spaces, solves a neutral-preserving 3×3 CCM + bijective 6-vector tetrahedral residual, and plots all 24 patches on the **CIE xy** scope and split-chip audit wall.
3. **Export:** Download a Resolve Studio **`.dctl`** (with live Strength, Exposure Trim, WB Mix, CCM Mix, and 6-Vec Tetra sliders), **`.cube`** (17³, 33³, or 65³), Lightroom/ACR **`.xmp`**, HaldCLUT PNG, or graded frame PNG.

For your own footage, use **Load** at the end of the Source strip. Scrub a video to a representative frame and select **Fit this frame**, or drop a ColorChecker slate into **Chart**.

## Why it differs

- **Scene-linear 24-patch ColorChecker solver + `.dctl` export:** Automatically rejects highlight-clipped patches (preventing the matrix blowups common in naive 3×3 solvers), auto-orients upside-down charts, solves a white-preserving 3×3 CCM + Steve-Yedlin-style 6-vector tetrahedral shaper certified bijective (`min det >= 0.30`, `0%` foldings), and exports standalone CUDA/Metal/OpenCL-ready DaVinci Resolve Studio `.dctl` shaders alongside `.cube` LUTs.
- **Works from one still or a five-still pool:** Separates black/white roll-off, neutral split-toning, and color balance so even a single unrelated still beats the no-op identity baseline (`-15.0%` ΔE00 on held-out Kodak photos) and scales cleanly to five pooled stills (`4.16` ΔE00) and paired shots with `0.00%` inversions in sRGB/Rec.709.
- **11 published camera color spaces:** Bidirectional scene-linear OETF + wide-gamut primary transforms for `srgb`, `rec709`, `apple-log`, `slog3`, `clog2`, `clog3`, `vlog`, `logc3`, `logc4`, `redlog3g10`, and `davinci-intermediate` — supporting both Display calibration and scene-referred B-Cam → A-Cam log matching (e.g. `S-Log3 → ARRI LogC4`).
- **Live WebGL2 Studio & identical Python / TypeScript cores:** Runs on CPU with zero neural weights (`< 1e-6` Python ↔ TypeScript parity and byte-identical `.dctl` output).

## Quickstart

```bash
pip install lut-match

# Calibrate a Sony S-Log3 ColorChecker chart to ARRI LogC4 (or Rec.709) -> .dctl + .cube
lut-match chart --src bcam_slog3_chart.png --src-idt slog3 --dst-space logc4 \
  --dctl sony_to_arri.dctl -o sony_to_arri.cube --json

# Match a B-Cam chart directly onto an A-Cam chart
lut-match chart --src bcam_chart.png --src-idt clog2 --ref acam_chart.png --ref-idt logc4 \
  --dst-space logc4 --dctl bcam_to_acam.dctl -o bcam_to_acam.cube

# Fit a 33^3 .cube LUT + Adobe Lightroom .xmp Creative Profile from reference stills
lut-match fit --src slog3_frame.png --ref film_still.jpg -o print.cube --xmp print.xmp --idt slog3 --contrast 0.12

# Apply to one still or batch-grade a whole folder recursively
lut-match apply --lut print.cube --in shot.png --out graded.png
lut-match batch --lut print.cube --in-dir ./stills --out-dir ./graded --suffix _graded --recursive
```

```ts
// npm install lut-match-core
import {
  detectChartCorners,
  sampleChartPatches,
  serializeCube,
  serializeDctl,
  solveChartMatch,
} from 'lut-match-core';

const det = detectChartCorners(frame, 'slog3');
const { patches, clipped } = sampleChartPatches(frame, det.corners, 'slog3');
const { model, lut } = solveChartMatch({
  srcPatches: patches,
  srcClipped: clipped,
  srcIdt: 'slog3',
  dstSpace: 'logc4',
  target: 'classic-2014',
});
const dctl = serializeDctl(model, 'Sony S-Log3 to ARRI LogC4');
const cube = serializeCube(lut);
```

## Accuracy Summary

| Workflow | `lut-match` ΔE00 ↓ | No-op / CST-only ↓ | Strongest baseline ↓ | Structural Guarantee |
| --- | ---: | ---: | ---: | ---: |
| 24-Patch ColorChecker — Real PD photograph (*Portrait CC*) | **3.24** | 6.71 | 5.17 (unconstrained 3×3) | `det 0.70`, `0` folds, **0.00%** inv |
| 24-Patch ColorChecker — Simulated S-Log3 encode of PD chart | **2.63** | 9.34 | 3.14 (unconstrained 3×3) | `det 0.82`, `0` folds |
| 24-Patch ColorChecker — Synthetic cinema suite (7 scenes) | **0.29** | 9.13 | 0.82 excl. / 3.88 incl. clip trap | `min det >= 0.88`, `0` folds |
| Paired look recovery (Kodak-24) | **1.43** | 5.99 | 1.50 (`mkl_oklab`) | **0.00%** inversions |
| 5-still look transfer (Kodak-24) | **4.16** | 6.10 | 7.19 (`reinhard_lab`) | **0.00%** inversions |
| Single still (`Balanced` / `Creative`, Kodak-24) | **5.09** / **5.29** | 5.99 | 12.59 (`reinhard_lab`) | **0.00%** inversions |

See the full [benchmarks, rival teardown, and solver parity results](BENCHMARKS.md) or [reproduce the Studio checks and showcase](qa/README.md).

## Limits, attributions, and license

Global 3D LUTs and scene-linear CCM/tetrahedral matrices cannot reproduce spatial optics (grain, halation, vignetting, uneven chart illumination gradients). For ColorChecker Video/Passport Video targets, use **B→A Cam** mode to match two camera charts directly in scene-linear space (X-Rite does not publish public CIE Lab CGATS tables for the Video-side chips). Exported `.dctl` shaders are verified with `clang -Wall -Wextra -Werror` C99 compilation and numerical parity across all 11 spaces (including extreme HDR float bounds), though they have not yet been compiled on a live DaVinci Resolve Studio GPU runtime.

The Studio and showcase use graded excerpts from *Tears of Steel* by the Blender Foundation ([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)) and public-domain ColorChecker photographs from Wikimedia Commons (Richard F. Lyon's *Gretag-Macbeth ColorChecker* as a native sRGB photograph, and *ColorChecker100423* re-encoded through a simulated 3800K Sony S-Log3 sensor curve). The B-camera color shift and `Chart S-Log3` log encode are simulated. See [sample credits and adaptations](web/public/samples/ATTRIBUTION.md). The Studio bundles [B612 and B612 Mono under the SIL Open Font License](web/public/fonts/b612-OFL.txt).

MIT — [LICENSE](LICENSE).
