# lut-match-core

Zero-dependency TypeScript/JavaScript solver for fitting smooth, zero-inversion Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`), Adobe Lightroom/ACR `.xmp` Creative Profiles (`32³` DNG `RGBTable`), and Level-8 HaldCLUT PNGs from film stills — with post-fit 3-way `ColoristTrim`.

- **Browser Studio:** https://lumonopolis.github.io/lut-match/
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lut-match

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

Fits a `33³` LUT in ~27 ms (`< 2 ms` for live `applyColoristTrim`) with `0.00%` monotonicity inversions in sRGB/Rec.709 working space and `< 6e-8` parity with the Python `lut-match` package.
