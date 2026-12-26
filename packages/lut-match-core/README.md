# lut-match-core

Zero-dependency TypeScript/JavaScript solver for fitting smooth Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`), Adobe Lightroom/ACR `.xmp` Creative Profiles, and Level-8 HaldCLUT RGBA data (`512 × 512`; Studio and Python encode PNG) from film stills — with post-fit 3-way trim.

- **Browser Studio:** https://lumonopolis.github.io/lut-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lut-match

## Install

Download `lut-match-core-0.3.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/lut-match/releases):

```bash
npm install ./lut-match-core-0.3.0.tgz
```

## Usage

```ts
import {
  applyColoristTrim,
  fitLut,
  generateHaldClut,
  serializeCube,
  serializeXmpProfile,
} from 'lut-match-core';

const baseLut = fitLut({
  source,            // ImageDataLike | ImageDataLike[]
  references: [refStill],
  size: 33,
  mode: 'balanced',  // or 'creative'
  skinProtect: 0.5,
  idt: 'srgb',       // 'srgb' | 'rec709' | 'apple-log' | 'slog3' | 'vlog' | 'clog3'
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

Runs a `33³` solve in `17–44 ms` in Node (`< 2 ms` per `applyColoristTrim` update) with `0.00%` lattice inversions in sRGB/Rec.709 working space, matching the Python `lut-match` package.
