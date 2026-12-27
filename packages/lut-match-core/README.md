# lut-match-core

Zero-dependency TypeScript/JavaScript solver for scene-linear 24-patch ColorChecker camera matching (`.dctl` + `.cube`) and film-still look transfer (`17³` / `33³` / `65³` Adobe `.cube`, Adobe Lightroom/ACR `.xmp` Creative Profiles, Level-8 HaldCLUT RGBA) — with post-fit 3-way trim.

- **Browser Studio:** https://lumonopolis.github.io/lut-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lut-match

## Install

```bash
npm install lut-match-core
```

## Usage

```ts
import {
  applyColoristTrim,
  detectChartCorners,
  fitLut,
  generateHaldClut,
  sampleChartPatches,
  serializeCube,
  serializeDctl,
  serializeXmpProfile,
  solveChartMatch,
} from 'lut-match-core';

// 1. Scene-linear 24-patch ColorChecker match -> Resolve .dctl + .cube
const det = detectChartCorners(chartImg, 'slog3');
const { patches, clipped } = sampleChartPatches(chartImg, det.corners, 'slog3');
const { model, lut: chartLut } = solveChartMatch({
  srcPatches: patches,
  srcClipped: clipped,
  srcIdt: 'slog3',
  dstSpace: 'rec709',
  target: 'classic-2014', // or 'classic-pre2014' | 'babelcolor-avg' | refPatches for B->A Cam
  size: 33,
});
const dctlText = serializeDctl(model, 'S-Log3 to Rec.709');
const chartCubeText = serializeCube(chartLut);

// 2. Reference-still look transfer + post-fit 3-way trim
const baseLut = fitLut({
  source,            // ImageDataLike | ImageDataLike[]
  references: [refStill],
  size: 33,
  mode: 'balanced',  // or 'creative'
  skinProtect: 0.5,
  idt: 'srgb',       // 11 spaces: srgb, rec709, apple-log, slog3, clog2, clog3, vlog, logc3, logc4, redlog3g10, davinci-intermediate
});

const trimmed = applyColoristTrim(baseLut, {
  contrast: 0.15,
  temp: 0.12,
  shadowTint: [-0.015, -0.02],
  highTint: [0.015, 0.02],
});

const cubeText = serializeCube(trimmed);
const xmpText = serializeXmpProfile(trimmed, { title: 'Cinema Look', group: 'lut-match' });
const haldRgba = generateHaldClut(trimmed); // 512x512 Level-8 HaldCLUT RGBA
```

Matches Python `lut-match` to `< 1e-6` (and byte-identical `.dctl` output), with `0` tetrahedral foldings (`min det >= 0.30`) across all 11 camera spaces and `0.00%` lattice inversions in sRGB/Rec.709 working space.
