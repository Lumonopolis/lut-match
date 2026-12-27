import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  applyChartTransformPoint,
  applyTetra6Vec,
  decodeSceneLinear,
  detectChartCorners,
  encodeSceneLinear,
  getChartTargetLinear,
  IDT_LIST,
  inspectLut,
  isConvexQuad,
  parseCube,
  sampleChartPatches,
  serializeCube,
  serializeDctl,
  solveChartMatch,
  tetraMinDeterminant,
  type ImageDataLike,
  type QuadCorners,
} from '../dist/index.js';

function renderChartImage(
  encPatches: readonly [number, number, number][],
  width = 320,
  height = 220,
  flip180 = false
): ImageDataLike {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    data[i * 4] = 42;
    data[i * 4 + 1] = 42;
    data[i * 4 + 2] = 42;
    data[i * 4 + 3] = 255;
  }
  const bx0 = Math.floor(width * 0.1);
  const by0 = Math.floor(height * 0.11);
  const bx1 = Math.floor(width * 0.9);
  const by1 = Math.floor(height * 0.89);
  for (let y = by0; y < by1; y++) {
    for (let x = bx0; x < bx1; x++) {
      const p = (y * width + x) * 4;
      data[p] = 10;
      data[p + 1] = 10;
      data[p + 2] = 10;
    }
  }
  const gx0 = width * 0.14;
  const gy0 = height * 0.16;
  const cw = (width * 0.72) / 6;
  const ch = (height * 0.68) / 4;
  const px = Math.floor(cw * 0.1);
  const py = Math.floor(ch * 0.1);

  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 6; c++) {
      const rgb = encPatches[r * 6 + c]!;
      const x0 = Math.round(gx0 + c * cw) + px;
      const x1 = Math.round(gx0 + (c + 1) * cw) - px;
      const y0 = Math.round(gy0 + r * ch) + py;
      const y1 = Math.round(gy0 + (r + 1) * ch) - py;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const p = (y * width + x) * 4;
          data[p] = Math.round(Math.max(0, Math.min(1, rgb[0])) * 255);
          data[p + 1] = Math.round(Math.max(0, Math.min(1, rgb[1])) * 255);
          data[p + 2] = Math.round(Math.max(0, Math.min(1, rgb[2])) * 255);
        }
      }
    }
  }

  if (flip180) {
    const flipped = new Uint8ClampedArray(data.length);
    const total = width * height;
    for (let i = 0; i < total; i++) {
      const j = total - 1 - i;
      flipped[j * 4] = data[i * 4]!;
      flipped[j * 4 + 1] = data[i * 4 + 1]!;
      flipped[j * 4 + 2] = data[i * 4 + 2]!;
      flipped[j * 4 + 3] = 255;
    }
    return { width, height, data: flipped };
  }
  return { width, height, data };
}

describe('v0.4 Scene-Linear 24-Patch ColorChecker & .dctl', () => {
  it('round-trips all 11 camera OETFs at 18% middle gray within 1e-6', () => {
    const enc: [number, number, number] = [0, 0, 0];
    const dec: [number, number, number] = [0, 0, 0];
    for (const space of IDT_LIST) {
      encodeSceneLinear(0.18, 0.18, 0.18, space, false, enc);
      decodeSceneLinear(enc[0], enc[1], enc[2], space, dec);
      assert.ok(Math.abs(dec[0] - 0.18) < 1e-6, `${space} R failed: ${dec[0]}`);
      assert.ok(Math.abs(dec[1] - 0.18) < 1e-6, `${space} G failed: ${dec[1]}`);
      assert.ok(Math.abs(dec[2] - 0.18) < 1e-6, `${space} B failed: ${dec[2]}`);
    }
  });

  it('preserves neutral axis and positive homogeneity in 6-vector tetrahedral shaper', () => {
    const corners: [number, number, number][] = [
      [0.94, 0.07, -0.02],
      [-0.04, 1.03, 0.04],
      [0.03, -0.02, 0.96],
      [0.04, 0.95, 1.02],
      [0.95, 0.05, 0.94],
      [0.97, 0.94, 0.05],
    ];
    assert.ok(tetraMinDeterminant(corners) > 0.7);

    const out: [number, number, number] = [0, 0, 0];
    for (const k of [0, 0.18, 1.0, 6.5]) {
      applyTetra6Vec(k, k, k, corners, out);
      assert.ok(Math.abs(out[0] - k) < 1e-12);
      assert.ok(Math.abs(out[1] - k) < 1e-12);
      assert.ok(Math.abs(out[2] - k) < 1e-12);
    }

    const a: [number, number, number] = [0, 0, 0];
    const b: [number, number, number] = [0, 0, 0];
    applyTetra6Vec(0.4, 0.2, 0.1, corners, a);
    applyTetra6Vec(1.6, 0.8, 0.4, corners, b);
    assert.ok(Math.abs(b[0] - 4 * a[0]) < 1e-12);
    assert.ok(Math.abs(b[1] - 4 * a[1]) < 1e-12);
    assert.ok(Math.abs(b[2] - 4 * a[2]) < 1e-12);
  });

  it('auto-detects upright and 180-deg flipped charts, rejects clipped white, and exports valid .dctl', () => {
    const target = getChartTargetLinear('classic-2014');
    const encPatches: [number, number, number][] = target.map(([r, g, b]) => {
      const dr = (0.88 * r + 0.14 * g - 0.02 * b) * 1.15 * 0.75;
      const dg = (-0.06 * r + 1.11 * g - 0.05 * b) * 1.0 * 0.75;
      const db = (0.03 * r - 0.09 * g + 1.06 * b) * 0.78 * 0.75;
      const out: [number, number, number] = [0, 0, 0];
      encodeSceneLinear(Math.max(0.002, dr), Math.max(0.002, dg), Math.max(0.002, db), 'slog3', false, out);
      return out;
    });

    const img = renderChartImage(encPatches, 320, 220, false);
    const det = detectChartCorners(img, 'slog3');
    assert.equal(det.method, 'auto');
    assert.ok(det.confidence >= 0.75, `Low confidence ${det.confidence}`);
    assert.equal(det.orientationDeg, 0);

    const imgFlip = renderChartImage(encPatches, 320, 220, true);
    const detFlip = detectChartCorners(imgFlip, 'slog3');
    assert.equal(detFlip.method, 'auto');
    assert.equal(detFlip.orientationDeg, 180);

    // Clip White 9.5 and solve S-Log3 -> ARRI LogC4
    const clippedPatches = encPatches.map((p) => [...p] as [number, number, number]);
    clippedPatches[18] = [1, 1, 1];
    const res = solveChartMatch({
      srcPatches: clippedPatches,
      srcIdt: 'slog3',
      dstSpace: 'logc4',
      target: 'classic-2014',
      size: 17,
    });
    assert.ok(res.model.clippedIndices.includes(18));
    assert.ok(res.model.meanDe00After < 0.8, `Expected <0.8 dE00, got ${res.model.meanDe00After}`);
    assert.ok(res.model.tetraMinDet >= 0.3);

    const dctl = serializeDctl(res.model, 'S-Log3 to LogC4');
    assert.ok(dctl.includes('DEFINE_UI_PARAMS(p_tetra_mix'));
    assert.ok(dctl.includes('__DEVICE__ float3 transform('));
    assert.ok(dctl.includes('lm_src_gamut_to_709'));
    assert.ok(dctl.includes('lm_709_to_dst_gamut'));

    // Display sRGB -> sRGB must have exact 0 inversions
    const srgbPatches: [number, number, number][] = target.map(([r, g, b]) => {
      const out: [number, number, number] = [0, 0, 0];
      encodeSceneLinear(Math.max(0.005, r * 0.9), Math.max(0.005, g * 1.05), Math.max(0.005, b * 0.82), 'srgb', false, out);
      return out;
    });
    const resDisp = solveChartMatch({ srcPatches: srgbPatches, srcIdt: 'srgb', dstSpace: 'srgb', size: 17 });
    assert.equal(inspectLut(resDisp.lut).inversionCount, 0);
    const pt: [number, number, number] = [0, 0, 0];
    applyChartTransformPoint(0.5, 0.5, 0.5, resDisp.model, pt);
    assert.ok(Number.isFinite(pt[0]) && Number.isFinite(pt[1]) && Number.isFinite(pt[2]));

    // Validation: NaN patches, wrong-length refPatches, bowtie quads, title sanitization, no-tetra DCTL
    const nanPatches = srgbPatches.map((p) => [...p] as [number, number, number]);
    nanPatches[3] = [Number.NaN, 0.2, 0.2];
    assert.throws(() => solveChartMatch({ srcPatches: nanPatches, srcIdt: 'slog3', size: 17 }));
    assert.throws(() =>
      solveChartMatch({ srcPatches: srgbPatches, refPatches: srgbPatches.slice(0, 23), size: 17 })
    );
    assert.equal(
      isConvexQuad([
        [0.1, 0.1],
        [0.9, 0.9],
        [0.9, 0.1],
        [0.1, 0.9],
      ]),
      false
    );
    assert.throws(() =>
      sampleChartPatches(img, [
        [0.1, 0.1],
        [0.9, 0.9],
        [0.9, 0.1],
        [0.1, 0.9],
      ])
    );
    const resNoTetra = solveChartMatch({ srcPatches: srgbPatches, useTetra: false, size: 17 });
    const dctlNoTetra = serializeDctl(resNoTetra.model, 'evil\u2028\\*/title');
    assert.ok(!dctlNoTetra.includes('p_tetra_mix'));
    assert.ok(dctlNoTetra.split('\n')[0]!.startsWith('// evil'));
    assert.ok(!dctlNoTetra.split('\n')[0]!.includes('*/'));

    const cubeTxt = serializeCube({ ...resDisp.lut, title: 'Reel #3 "Day"' });
    assert.equal(parseCube(cubeTxt).title, 'Reel 3 Day');
  });
});
