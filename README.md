# lut-match

Fit smooth, zero-inversion Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`) and HaldCLUT PNGs from unrelated film stills. Runs locally in WebGL2, Python, or TypeScript. MIT.

**Try it:** [lumonopolis.github.io/lut-match](https://lumonopolis.github.io/lut-match/)

<p align="center">
  <img src="docs/assets/hero-compare.png" alt="Kodak-24 portrait graded from an unrelated film still: Reinhard baseline vs lut-match .cube LUT" width="100%" />
</p>

## Why it differs

- **Unrelated film stills:** Needs no before/after pairs (`img2lut`) or discrete palettes (`lutgen-rs`). Fits from 1 still (`Creative`) or 3–5 pooled stills (`Balanced`).
- **Monotone `.cube` output:** Unlike pixel-only transfer (`color-matcher`), projects onto a `0.00%`-inversion 3D lattice in sRGB/Rec.709 while protecting skin tones along the OKLab skin-hue locus.
- **Pipeline-ready:** Use default `srgb` after a DaVinci Resolve CST node, or bake `rec709`, `apple-log`, `slog3`, `vlog`, or `clog3` for monitors and FFmpeg (`lut3d=file=grade.cube:interp=tetrahedral`).
- **Deterministic:** 8–30 ms for `33³` in Node V8, zero neural weights, `< 6e-8` Python↔TS parity.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-light.png" />
    <img src="docs/assets/studio-dark.png" alt="lut-match Browser Studio showing split-wipe grading preview and minimal look controls" width="100%" />
  </picture>
</p>

## Quickstart

```bash
pip install lut-match
lut-match fit --src shot.png --ref look1.jpg --ref look2.jpg -o grade.cube --hald grade_hald8.png
lut-match apply --lut grade.cube --in shot.png --out graded.png
```

```ts
// npm install lut-match-core
import { fitLut, serializeCube } from 'lut-match-core';
const cube = serializeCube(fitLut({ source, references: [refStill], size: 33, mode: 'creative', skinProtect: 0.5 }));
```

## Accuracy (Kodak-24, held-out real photos)

| Regime | `lut-match` ΔE00 ↓ | Identity ↓ | Best baseline ↓ | Inversions |
| --- | ---: | ---: | ---: | ---: |
| Paired recovery | **1.43** | 5.99 | 1.50 (`mkl_oklab`, 4.0% inv) | **0.00%** |
| 5-still transfer | **4.16** | 6.10 | 7.19 (`reinhard_lab`, 6.0% inv) | **0.00%** |
| Single still (`Balanced` / `Creative`) | 6.01 / 7.59 | **5.99** | 12.59 (`reinhard_lab`, 8.5% inv) | **0.00%** |

Full tables, contact sheets, and 6-IDT parity: [BENCHMARKS.md](BENCHMARKS.md).

## Limits and license

Global 3D LUTs cannot reproduce grain, halation, or vignetting. Single unrelated stills confound scene palette with grade; pool 3–5 stills in `Balanced` mode to beat the no-op identity baseline. Wide-gamut Log IDTs introduce expected negative matrix terms at gamut edges.

MIT — [LICENSE](LICENSE).
