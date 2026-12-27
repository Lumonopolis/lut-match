import {
  applyIdtSrgb,
  ciede2000,
  clamp,
  clamp01,
  decodeSceneLinear,
  encodeSceneLinear,
  linearRgbToLab,
  linearRgbToOklab,
  linearRgbToXy,
  linearToSrgb,
  srgbToLinear,
} from './color.js';
import { inspectLut } from './io.js';
import { applyColoristTrim, isIdentityTrim, projectMonotoneLattice } from './solver.js';
import type {
  ChartDetectionResult,
  ChartMatchModel,
  ChartMatchResult,
  ChartPatchAudit,
  ChartSolveOptions,
  ChartTargetName,
  ColoristTrim,
  IdtName,
  ImageDataLike,
  Lut3D,
  LutSize,
  QuadCorners,
} from './types.js';

export const CHART_PATCH_NAMES: readonly string[] = [
  'Dark Skin',
  'Light Skin',
  'Blue Sky',
  'Foliage',
  'Blue Flower',
  'Bluish Green',
  'Orange',
  'Purplish Blue',
  'Moderate Red',
  'Purple',
  'Yellow Green',
  'Orange Yellow',
  'Blue',
  'Green',
  'Red',
  'Yellow',
  'Magenta',
  'Cyan',
  'White 9.5',
  'Neutral 8',
  'Neutral 6.5',
  'Neutral 5',
  'Neutral 3.5',
  'Black 2',
];

const DISPLAY_SPACES = new Set<IdtName>(['srgb', 'rec709']);

const CC24_AFTER_2014_LAB_D50: readonly [number, number, number][] = [
  [37.54, 14.37, 14.92],
  [64.66, 19.27, 17.5],
  [49.32, -3.82, -22.54],
  [43.46, -12.74, 22.72],
  [54.94, 9.61, -24.79],
  [70.48, -32.26, -0.37],
  [62.73, 35.83, 56.5],
  [39.43, 10.75, -45.17],
  [50.57, 48.64, 16.67],
  [30.1, 22.54, -20.87],
  [71.77, -24.13, 58.19],
  [71.51, 18.24, 67.37],
  [28.37, 15.42, -49.8],
  [54.38, -39.72, 32.27],
  [42.43, 51.05, 28.62],
  [81.8, 2.67, 80.41],
  [50.63, 51.28, -14.12],
  [49.57, -29.71, -28.32],
  [95.19, -1.03, 2.93],
  [81.29, -0.57, 0.44],
  [66.89, -0.75, -0.06],
  [50.76, -0.13, 0.14],
  [35.63, -0.46, -0.48],
  [20.64, 0.07, -0.46],
];

const CC24_BEFORE_2014_LAB_D50: readonly [number, number, number][] = [
  [37.986, 13.555, 14.059],
  [65.711, 18.13, 17.81],
  [49.927, -4.88, -21.905],
  [43.139, -13.095, 21.905],
  [55.112, 8.844, -25.399],
  [70.719, -33.397, -0.199],
  [62.661, 36.067, 57.096],
  [40.02, 10.41, -45.964],
  [51.124, 48.239, 16.248],
  [30.325, 22.976, -21.587],
  [72.532, -23.709, 57.255],
  [71.941, 19.363, 67.857],
  [28.778, 14.179, -50.297],
  [55.261, -38.342, 31.37],
  [42.101, 53.378, 28.19],
  [81.733, 4.039, 79.819],
  [51.935, 49.986, -14.574],
  [51.038, -28.631, -28.638],
  [96.539, -0.425, 1.186],
  [81.257, -0.638, -0.335],
  [66.766, -0.734, -0.504],
  [50.867, -0.153, -0.27],
  [35.656, -0.421, -1.231],
  [20.461, -0.079, -0.973],
];

const CC24_BABELCOLOR_XYY_D50: readonly [number, number, number][] = [
  [0.4325, 0.3788, 0.1034],
  [0.4191, 0.3748, 0.3525],
  [0.2761, 0.3004, 0.1847],
  [0.37, 0.4501, 0.1335],
  [0.302, 0.2877, 0.2324],
  [0.2856, 0.391, 0.4174],
  [0.5291, 0.4075, 0.3117],
  [0.2339, 0.2155, 0.114],
  [0.5008, 0.3293, 0.1979],
  [0.3326, 0.2556, 0.0644],
  [0.3989, 0.4998, 0.4435],
  [0.4962, 0.4428, 0.4358],
  [0.204, 0.1696, 0.0579],
  [0.327, 0.5033, 0.2307],
  [0.5709, 0.3298, 0.1268],
  [0.4694, 0.4732, 0.6081],
  [0.4177, 0.2704, 0.2007],
  [0.2151, 0.3037, 0.1903],
  [0.3488, 0.3628, 0.9129],
  [0.3451, 0.3596, 0.5885],
  [0.3446, 0.359, 0.3595],
  [0.3438, 0.3589, 0.1912],
  [0.3423, 0.3576, 0.0893],
  [0.3439, 0.3565, 0.032],
];

// ICC D50 whitepoint (CIE 1931 2-deg) and Bradford D50 -> D65 -> Linear Rec.709 matrix
const W_ICC_D50: readonly [number, number, number] = [
  0.345702914918791 / 0.358538596679933,
  1.0,
  (1.0 - 0.345702914918791 - 0.358538596679933) / 0.358538596679933,
];
const W_D65: readonly [number, number, number] = [0.95047, 1.0, 1.08883];
const M_BRADFORD: readonly number[] = [
  0.8951, 0.2664, -0.1614,
  -0.7502, 1.7135, 0.0367,
  0.0389, -0.0685, 1.0296,
];
const M_SRGB_TO_XYZ_9: readonly number[] = [
  0.4124564, 0.3575761, 0.1804375,
  0.2126729, 0.7151522, 0.072175,
  0.0193339, 0.119192, 0.9503041,
];

function invert3x3(m: readonly number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m as [
    number, number, number, number, number, number, number, number, number
  ];
  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;
  const c10 = -(b * i - c * h);
  const c11 = a * i - c * g;
  const c12 = -(a * h - b * g);
  const c20 = b * f - c * e;
  const c21 = -(a * f - c * d);
  const c22 = a * e - b * d;
  const det = a * c00 + b * c01 + c * c02;
  const inv = 1 / det;
  return [
    c00 * inv, c10 * inv, c20 * inv,
    c01 * inv, c11 * inv, c21 * inv,
    c02 * inv, c12 * inv, c22 * inv,
  ];
}

function mul3x3(A: readonly number[], B: readonly number[]): number[] {
  const out = new Array<number>(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        A[r * 3]! * B[c]! + A[r * 3 + 1]! * B[3 + c]! + A[r * 3 + 2]! * B[6 + c]!;
    }
  }
  return out;
}

const M_BRADFORD_INV = invert3x3(M_BRADFORD);
const CONE_S: [number, number, number] = [
  M_BRADFORD[0]! * W_ICC_D50[0] + M_BRADFORD[1]! * W_ICC_D50[1] + M_BRADFORD[2]! * W_ICC_D50[2],
  M_BRADFORD[3]! * W_ICC_D50[0] + M_BRADFORD[4]! * W_ICC_D50[1] + M_BRADFORD[5]! * W_ICC_D50[2],
  M_BRADFORD[6]! * W_ICC_D50[0] + M_BRADFORD[7]! * W_ICC_D50[1] + M_BRADFORD[8]! * W_ICC_D50[2],
];
const CONE_D: [number, number, number] = [
  M_BRADFORD[0]! * W_D65[0] + M_BRADFORD[1]! * W_D65[1] + M_BRADFORD[2]! * W_D65[2],
  M_BRADFORD[3]! * W_D65[0] + M_BRADFORD[4]! * W_D65[1] + M_BRADFORD[5]! * W_D65[2],
  M_BRADFORD[6]! * W_D65[0] + M_BRADFORD[7]! * W_D65[1] + M_BRADFORD[8]! * W_D65[2],
];
const M_DIAG_CONE = [
  CONE_D[0] / CONE_S[0], 0, 0,
  0, CONE_D[1] / CONE_S[1], 0,
  0, 0, CONE_D[2] / CONE_S[2],
];
const M_D50_TO_D65 = mul3x3(M_BRADFORD_INV, mul3x3(M_DIAG_CONE, M_BRADFORD));
const M_XYZ_D65_TO_LIN709 = invert3x3(M_SRGB_TO_XYZ_9);
const M_XYZ50_TO_LIN709 = mul3x3(M_XYZ_D65_TO_LIN709, M_D50_TO_D65);

function labD50ToLin709(lab: readonly [number, number, number]): [number, number, number] {
  const [L, a, b] = lab;
  const fy = (L + 16) / 116;
  const fx = a / 500 + fy;
  const fz = fy - b / 200;
  const d = 6 / 29;
  const finv = (t: number) => (t > d ? t * t * t : 3 * d * d * (t - 4 / 29));
  const x = W_ICC_D50[0] * finv(fx);
  const y = W_ICC_D50[1] * finv(fy);
  const z = W_ICC_D50[2] * finv(fz);
  return [
    M_XYZ50_TO_LIN709[0]! * x + M_XYZ50_TO_LIN709[1]! * y + M_XYZ50_TO_LIN709[2]! * z,
    M_XYZ50_TO_LIN709[3]! * x + M_XYZ50_TO_LIN709[4]! * y + M_XYZ50_TO_LIN709[5]! * z,
    M_XYZ50_TO_LIN709[6]! * x + M_XYZ50_TO_LIN709[7]! * y + M_XYZ50_TO_LIN709[8]! * z,
  ];
}

function xyyD50ToLin709(xyy: readonly [number, number, number]): [number, number, number] {
  const [x, y, Y] = xyy;
  const X = (x * Y) / y;
  const Z = ((1 - x - y) * Y) / y;
  return [
    M_XYZ50_TO_LIN709[0]! * X + M_XYZ50_TO_LIN709[1]! * Y + M_XYZ50_TO_LIN709[2]! * Z,
    M_XYZ50_TO_LIN709[3]! * X + M_XYZ50_TO_LIN709[4]! * Y + M_XYZ50_TO_LIN709[5]! * Z,
    M_XYZ50_TO_LIN709[6]! * X + M_XYZ50_TO_LIN709[7]! * Y + M_XYZ50_TO_LIN709[8]! * Z,
  ];
}

const TARGET_TABLES: Record<Exclude<ChartTargetName, 'custom'>, [number, number, number][]> = {
  'classic-2014': CC24_AFTER_2014_LAB_D50.map(labD50ToLin709),
  'classic-pre2014': CC24_BEFORE_2014_LAB_D50.map(labD50ToLin709),
  'babelcolor-avg': CC24_BABELCOLOR_XYY_D50.map(xyyD50ToLin709),
};

export function getChartTargetLinear(target: Exclude<ChartTargetName, 'custom'> = 'classic-2014'): [number, number, number][] {
  return TARGET_TABLES[target].map(([r, g, b]) => [r, g, b]);
}

const TETRA_IDENTITY: [
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
] = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
  [0, 1, 1],
  [1, 0, 1],
  [1, 1, 0],
];

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row) => row.slice());
  const rhs = b.slice();
  for (let col = 0; col < n; col++) {
    let piv = col;
    let best = Math.abs(M[col]![col]!);
    for (let row = col + 1; row < n; row++) {
      const v = Math.abs(M[row]![col]!);
      if (v > best) {
        best = v;
        piv = row;
      }
    }
    if (best < 1e-13) return null;
    if (piv !== col) {
      const tmpRow = M[col]!;
      M[col] = M[piv]!;
      M[piv] = tmpRow;
      const tmpRhs = rhs[col]!;
      rhs[col] = rhs[piv]!;
      rhs[piv] = tmpRhs;
    }
    const diag = M[col]![col]!;
    for (let row = col + 1; row < n; row++) {
      const f = M[row]![col]! / diag;
      if (f !== 0) {
        for (let k = col; k < n; k++) M[row]![k]! -= f * M[col]![k]!;
        rhs[row]! -= f * rhs[col]!;
      }
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let col = n - 1; col >= 0; col--) {
    let s = rhs[col]!;
    for (let k = col + 1; k < n; k++) s -= M[col]![k]! * x[k]!;
    x[col] = s / M[col]![col]!;
  }
  return x;
}

export function computeHomography(
  srcPts: readonly [number, number][],
  dstPts: readonly [number, number][]
): number[] {
  const k = srcPts.length;
  if (k < 4 || dstPts.length !== k) {
    throw new Error('Homography requires K >= 4 corresponding 2D point pairs');
  }
  const A: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < k; i++) {
    const [u, v] = srcPts[i]!;
    const [x, y] = dstPts[i]!;
    A.push([u, v, 1, 0, 0, 0, -u * x, -v * x]);
    b.push(x);
    A.push([0, 0, 0, u, v, 1, -u * y, -v * y]);
    b.push(y);
  }
  let h: number[] | null;
  if (k === 4) {
    h = solveLinearSystem(A, b);
  } else {
    const ata: number[][] = Array.from({ length: 8 }, () => new Array<number>(8).fill(0));
    const atb = new Array<number>(8).fill(0);
    for (let r = 0; r < 2 * k; r++) {
      const row = A[r]!;
      const br = b[r]!;
      for (let i = 0; i < 8; i++) {
        const ai = row[i]!;
        atb[i]! += ai * br;
        for (let j = 0; j < 8; j++) ata[i]![j]! += ai * row[j]!;
      }
    }
    for (let i = 0; i < 8; i++) ata[i]![i]! += 1e-12;
    h = solveLinearSystem(ata, atb);
  }
  if (!h) throw new Error('Degenerate chart corners: cannot compute homography');
  return [h[0]!, h[1]!, h[2]!, h[3]!, h[4]!, h[5]!, h[6]!, h[7]!, 1.0];
}

export function applyHomography(H: readonly number[], u: number, v: number): [number, number] {
  const w = H[6]! * u + H[7]! * v + H[8]!;
  if (Math.abs(w) < 1e-12) return [0, 0];
  return [
    (H[0]! * u + H[1]! * v + H[2]!) / w,
    (H[3]! * u + H[4]! * v + H[5]!) / w,
  ];
}

function bilinearSampleImage(
  image: ImageDataLike,
  nx: number,
  ny: number,
  out: [number, number, number]
): void {
  const { width: w, height: h, data } = image;
  const isFloat = data instanceof Float32Array;
  const scale = isFloat ? 1 : 1 / 255;
  const fx = clamp(nx * (w - 1), 0, w - 1);
  const fy = clamp(ny * (h - 1), 0, h - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;
  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;
  const i00 = (y0 * w + x0) * 4;
  const i10 = (y0 * w + x1) * 4;
  const i01 = (y1 * w + x0) * 4;
  const i11 = (y1 * w + x1) * 4;
  out[0] = (w00 * data[i00]! + w10 * data[i10]! + w01 * data[i01]! + w11 * data[i11]!) * scale;
  out[1] = (w00 * data[i00 + 1]! + w10 * data[i10 + 1]! + w01 * data[i01 + 1]! + w11 * data[i11 + 1]!) * scale;
  out[2] = (w00 * data[i00 + 2]! + w10 * data[i10 + 2]! + w01 * data[i01 + 2]! + w11 * data[i11 + 2]!) * scale;
}

const UNIT_QUAD: QuadCorners = [
  [0, 0],
  [1, 0],
  [1, 1],
  [0, 1],
];

export interface SampledChartPatches {
  patches: [number, number, number][];
  clipped: boolean[];
  stds: number[];
}

export function isConvexQuad(
  corners: readonly (readonly [number, number])[],
  minCoord = -0.1,
  maxCoord = 1.1
): boolean {
  if (corners.length !== 4) return false;
  for (let i = 0; i < 4; i++) {
    const p = corners[i]!;
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1])) return false;
    if (p[0] < minCoord || p[0] > maxCoord || p[1] < minCoord || p[1] > maxCoord) return false;
  }
  let pos = true;
  let neg = true;
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = corners[i]!;
    const p1 = corners[(i + 1) % 4]!;
    const p2 = corners[(i + 2) % 4]!;
    const cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]);
    if (cross <= 1e-6) pos = false;
    if (cross >= -1e-6) neg = false;
    area2 += p0[0] * p1[1] - p1[0] * p0[1];
  }
  return Math.abs(area2) * 0.5 >= 1e-4 && (pos || neg);
}

export function sampleChartPatches(
  image: ImageDataLike,
  corners: QuadCorners,
  idt: IdtName = 'srgb',
  innerFrac = 0.44,
  gridSamples = 9
): SampledChartPatches {
  if (!isConvexQuad(corners)) {
    throw new Error('corners must be a finite, in-bounds, strictly convex non-bowtie quadrilateral');
  }
  const rows = 4;
  const cols = 6;
  const H = computeHomography(UNIT_QUAD, corners);
  const patches: [number, number, number][] = [];
  const clipped: boolean[] = [];
  const stds: number[] = [];

  const margin = 0.5 * (1 - innerFrac);
  const gs = Math.max(3, Math.round(gridSamples));
  const nPts = gs * gs;
  const trimK = Math.floor(nPts / 4);
  const rs = new Float64Array(nPts);
  const gsArr = new Float64Array(nPts);
  const bs = new Float64Array(nPts);
  const tmp: [number, number, number] = [0, 0, 0];
  const isDisplay = DISPLAY_SPACES.has(idt);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      let clipHits = 0;
      let k = 0;
      for (let sy = 0; sy < gs; sy++) {
        const fv = (r + margin + ((sy + 0.5) / gs) * innerFrac) / rows;
        for (let sx = 0; sx < gs; sx++) {
          const fu = (c + margin + ((sx + 0.5) / gs) * innerFrac) / cols;
          const [nx, ny] = applyHomography(H, fu, fv);
          bilinearSampleImage(image, nx, ny, tmp);
          rs[k] = tmp[0];
          gsArr[k] = tmp[1];
          bs[k] = tmp[2];
          if (Math.max(tmp[0], tmp[1], tmp[2]) >= 0.992) clipHits++;
          k++;
        }
      }
      rs.sort();
      gsArr.sort();
      bs.sort();
      const lo = trimK;
      const hi = nPts - trimK;
      const cnt = hi - lo;
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let i = lo; i < hi; i++) {
        sr += rs[i]!;
        sg += gsArr[i]!;
        sb += bs[i]!;
      }
      const mr = sr / cnt;
      const mg = sg / cnt;
      const mb = sb / cnt;
      let vr = 0;
      let vg = 0;
      let vb = 0;
      for (let i = lo; i < hi; i++) {
        const dr = rs[i]! - mr;
        const dg = gsArr[i]! - mg;
        const db = bs[i]! - mb;
        vr += dr * dr;
        vg += dg * dg;
        vb += db * db;
      }
      patches.push([mr, mg, mb]);
      stds.push(Math.sqrt((vr + vg + vb) / (3 * cnt)));
      const hiClip = Math.max(mr, mg, mb) >= 0.985 || clipHits >= nPts * 0.25;
      const loClip = isDisplay && Math.max(mr, mg, mb) <= 0.004;
      clipped.push(hiClip || loClip);
    }
  }
  return { patches, clipped, stds };
}

function rotateCorners90(corners: QuadCorners, stepsCw: number): QuadCorners {
  const s = ((stepsCw % 4) + 4) % 4;
  return [
    [...corners[(4 - s) % 4]!],
    [...corners[(5 - s) % 4]!],
    [...corners[(6 - s) % 4]!],
    [...corners[(7 - s) % 4]!],
  ];
}

function downsampleDisplay(image: ImageDataLike, idt: IdtName, maxSide = 240): ImageDataLike {
  const { width: w, height: h, data } = image;
  const isFloat = data instanceof Float32Array;
  const scaleInv = isFloat ? 1 : 1 / 255;
  const scale = Math.min(1, maxSide / Math.max(w, h));
  const nw = scale >= 0.999 ? w : Math.max(24, Math.round(w * scale));
  const nh = scale >= 0.999 ? h : Math.max(24, Math.round(h * scale));
  const out = new Float32Array(nw * nh * 4);
  const rgb: [number, number, number] = [0, 0, 0];
  for (let y = 0; y < nh; y++) {
    const sy = nh > 1 ? Math.floor((y * (h - 1)) / (nh - 1)) : 0;
    for (let x = 0; x < nw; x++) {
      const sx = nw > 1 ? Math.floor((x * (w - 1)) / (nw - 1)) : 0;
      const sp = (sy * w + sx) * 4;
      applyIdtSrgb(
        data[sp]! * scaleInv,
        data[sp + 1]! * scaleInv,
        data[sp + 2]! * scaleInv,
        idt,
        rgb
      );
      const dp = (y * nw + x) * 4;
      out[dp] = rgb[0];
      out[dp + 1] = rgb[1];
      out[dp + 2] = rgb[2];
      out[dp + 3] = 1;
    }
  }
  return { width: nw, height: nh, data: out };
}

function scoreColorcheckerLayout(
  disp: ImageDataLike,
  corners: QuadCorners,
  refOklab: readonly [number, number, number][]
): number {
  for (let i = 0; i < 4; i++) {
    const p = corners[i]!;
    if (p[0] < -0.02 || p[0] > 1.02 || p[1] < -0.02 || p[1] > 1.02) return -1e6;
    const p1 = corners[(i + 1) % 4]!;
    const p2 = corners[(i + 2) % 4]!;
    const cross = (p1[0] - p[0]) * (p2[1] - p1[1]) - (p1[1] - p[1]) * (p2[0] - p1[0]);
    if (cross <= 1e-5) return -1e6;
  }

  let H: number[];
  try {
    H = computeHomography(UNIT_QUAD, corners);
  } catch {
    return -1e6;
  }

  const { patches, stds } = sampleChartPatches(disp, corners, 'srgb', 0.4, 5);
  const tmp: [number, number, number] = [0, 0, 0];
  let mulSum = 0;
  let mulCnt = 0;
  for (let r = 1; r < 4; r++) {
    const v = r / 4;
    for (let c = 0; c < 6; c++) {
      const [nx, ny] = applyHomography(H, (c + 0.5) / 6, v);
      bilinearSampleImage(disp, nx, ny, tmp);
      mulSum += 0.2126 * tmp[0] + 0.7152 * tmp[1] + 0.0722 * tmp[2];
      mulCnt++;
    }
  }
  for (let c = 1; c < 6; c++) {
    const u = c / 6;
    for (let r = 0; r < 4; r++) {
      const [nx, ny] = applyHomography(H, u, (r + 0.5) / 4);
      bilinearSampleImage(disp, nx, ny, tmp);
      mulSum += 0.2126 * tmp[0] + 0.7152 * tmp[1] + 0.0722 * tmp[2];
      mulCnt++;
    }
  }
  const mullionMean = mulSum / mulCnt;

  const lin: [number, number, number][] = patches.map(([r, g, b]) => [
    srgbToLinear(r),
    srgbToLinear(g),
    srgbToLinear(b),
  ]);
  const refNeuY = [0.88, 0.59, 0.36, 0.19];
  const gains: [number, number, number] = [1, 1, 1];
  for (let ch = 0; ch < 3; ch++) {
    let num = 0;
    let den = 0;
    for (let k = 0; k < 4; k++) {
      const v = lin[18 + k]![ch]!;
      num += v * refNeuY[k]!;
      den += v * v;
    }
    gains[ch] = den > 1e-6 ? clamp(num / den, 0.2, 8.0) : 1.0;
  }

  const ok: [number, number, number][] = [];
  let patchErrSum = 0;
  for (let i = 0; i < 24; i++) {
    const outOk: [number, number, number] = [0, 0, 0];
    linearRgbToOklab(
      clamp(lin[i]![0] * gains[0], 0, 1.5),
      clamp(lin[i]![1] * gains[1], 0, 1.5),
      clamp(lin[i]![2] * gains[2], 0, 1.5),
      outOk
    );
    ok.push(outOk);
    const ref = refOklab[i]!;
    patchErrSum += Math.hypot(outOk[0] - ref[0], outOk[1] - ref[1], outOk[2] - ref[2]);
  }
  const patchErr = patchErrSum / 24;

  let monoSteps = 0;
  let neuChromaSum = 0;
  for (let k = 0; k < 6; k++) {
    const o = ok[18 + k]!;
    neuChromaSum += Math.hypot(o[1], o[2]);
    if (k < 5 && o[0] > ok[19 + k]![0] + 0.015) monoSteps++;
  }
  const neuChroma = neuChromaSum / 6;
  const rampSpan = ok[18]![0] - ok[23]![0];

  let chromaSum = 0;
  for (let i = 0; i < 18; i++) chromaSum += Math.hypot(ok[i]![1], ok[i]![2]);
  const chromaMean = chromaSum / 18;

  let flatSum = 0;
  const patchLumas: number[] = [];
  for (let i = 0; i < 24; i++) {
    flatSum += stds[i]!;
    const p = patches[i]!;
    patchLumas.push(0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]);
  }
  patchLumas.sort((a, b) => a - b);
  const patchLumaMed = 0.5 * (patchLumas[11]! + patchLumas[12]!);
  const mullionContrast = Math.max(0, patchLumaMed - mullionMean);

  return (
    -3.6 * patchErr +
    0.14 * monoSteps +
    0.45 * Math.min(rampSpan, 0.65) -
    1.2 * neuChroma +
    0.35 * Math.min(chromaMean, 0.16) +
    0.85 * Math.min(mullionContrast, 0.45) -
    2.4 * (flatSum / 24)
  );
}

interface BlobInfo {
  cx: number;
  cy: number;
  bw: number;
  bh: number;
  area: number;
}

function extractPatchBlobs(disp: ImageDataLike, lumaThresh: number): BlobInfo[] {
  const { width: w, height: h, data } = disp;
  const total = w * h;
  const luma = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    luma[i] = 0.2126 * data[p]! + 0.7152 * data[p + 1]! + 0.0722 * data[p + 2]!;
  }
  const sorted = Float32Array.from(luma).sort();
  const p05 = sorted[Math.floor(total * 0.05)]!;
  const p95 = sorted[Math.min(total - 1, Math.floor(total * 0.95))]!;
  const span = Math.max(p95 - p05, 0.08);

  const mask = new Uint8Array(total);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const ln = clamp01((luma[i]! - p05) / span);
      if (ln <= lumaThresh) continue;
      let g = 0;
      if (x > 0 && x + 1 < w) {
        const pl = (i - 1) * 4;
        const pr = (i + 1) * 4;
        g = Math.max(
          Math.abs(data[pr]! - data[pl]!),
          Math.abs(data[pr + 1]! - data[pl + 1]!),
          Math.abs(data[pr + 2]! - data[pl + 2]!)
        );
      }
      if (y > 0 && y + 1 < h) {
        const pu = (i - w) * 4;
        const pd = (i + w) * 4;
        g = Math.max(
          g,
          Math.abs(data[pd]! - data[pu]!),
          Math.abs(data[pd + 1]! - data[pu + 1]!),
          Math.abs(data[pd + 2]! - data[pu + 2]!)
        );
      }
      if (g < 0.16) mask[i] = 1;
    }
  }

  const visited = new Uint8Array(total);
  const minArea = Math.max(14, Math.floor(total * 0.0014));
  const maxArea = Math.floor(total * 0.065);
  const stackX = new Int32Array(total);
  const stackY = new Int32Array(total);
  const blobs: BlobInfo[] = [];

  for (let y0 = 0; y0 < h; y0++) {
    for (let x0 = 0; x0 < w; x0++) {
      const start = y0 * w + x0;
      if (!mask[start] || visited[start]) continue;
      let top = 0;
      stackX[top] = x0;
      stackY[top] = y0;
      top++;
      visited[start] = 1;
      let area = 0;
      let sx = 0;
      let sy = 0;
      let minx = x0;
      let maxx = x0;
      let miny = y0;
      let maxy = y0;

      while (top > 0) {
        top--;
        const cx = stackX[top]!;
        const cy = stackY[top]!;
        area++;
        sx += cx;
        sy += cy;
        if (cx < minx) minx = cx;
        if (cx > maxx) maxx = cx;
        if (cy < miny) miny = cy;
        if (cy > maxy) maxy = cy;

        const base = cy * w + cx;
        if (cx > 0 && mask[base - 1] && !visited[base - 1]) {
          visited[base - 1] = 1;
          stackX[top] = cx - 1;
          stackY[top] = cy;
          top++;
        }
        if (cx + 1 < w && mask[base + 1] && !visited[base + 1]) {
          visited[base + 1] = 1;
          stackX[top] = cx + 1;
          stackY[top] = cy;
          top++;
        }
        if (cy > 0 && mask[base - w] && !visited[base - w]) {
          visited[base - w] = 1;
          stackX[top] = cx;
          stackY[top] = cy - 1;
          top++;
        }
        if (cy + 1 < h && mask[base + w] && !visited[base + w]) {
          visited[base + w] = 1;
          stackX[top] = cx;
          stackY[top] = cy + 1;
          top++;
        }
      }

      if (area < minArea || area > maxArea) continue;
      const bw = maxx - minx + 1;
      const bh = maxy - miny + 1;
      const aspect = bw / bh;
      const fill = area / (bw * bh);
      if (aspect >= 0.55 && aspect <= 1.85 && fill >= 0.52) {
        blobs.push({ cx: sx / area, cy: sy / area, bw, bh, area });
      }
    }
  }
  return blobs;
}

function proposeQuadsFromBlobs(blobs: BlobInfo[], w: number, h: number): QuadCorners[] {
  const n = blobs.length;
  if (n < 8) return [];
  const sizes = blobs.map((b) => Math.sqrt(b.area));
  const steps: [number, number, number][] = [];
  for (let i = 0; i < n; i++) {
    const si = sizes[i]!;
    const bi = blobs[i]!;
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const sj = sizes[j]!;
      if (sj < 0.65 * si || sj > 1.55 * si) continue;
      let dx = blobs[j]!.cx - bi.cx;
      let dy = blobs[j]!.cy - bi.cy;
      const dist = Math.hypot(dx, dy);
      if (dist >= 1.05 * si && dist <= 1.85 * si) {
        if (dx < 0 || (Math.abs(dx) < 1e-6 && dy < 0)) {
          dx = -dx;
          dy = -dy;
        }
        steps.push([dx, dy, si]);
      }
    }
  }
  if (steps.length < 6) return [];

  const clusters: [number, number, number, number][] = [];
  for (const [dx, dy, si] of steps) {
    let placed = false;
    for (const cl of clusters) {
      const mx = cl[0] / cl[3];
      const my = cl[1] / cl[3];
      if (Math.hypot(dx - mx, dy - my) <= 0.28 * Math.hypot(mx, my)) {
        cl[0] += dx;
        cl[1] += dy;
        cl[2] += si;
        cl[3] += 1;
        placed = true;
        break;
      }
    }
    if (!placed) clusters.push([dx, dy, si, 1]);
  }
  clusters.sort((a, b) => b[3] - a[3]);
  const topVecs = clusters.slice(0, 8).map((c) => [c[0] / c[3], c[1] / c[3], c[2] / c[3]] as const);

  const quads: QuadCorners[] = [];
  const seen = new Set<string>();

  for (let ia = 0; ia < topVecs.length; ia++) {
    const [ux0, uy0, su] = topVecs[ia]!;
    const unorm = Math.hypot(ux0, uy0);
    for (let ib = ia + 1; ib < topVecs.length; ib++) {
      const [vx0, vy0, sv] = topVecs[ib]!;
      const vnorm = Math.hypot(vx0, vy0);
      const ratio = unorm / Math.max(vnorm, 1e-6);
      if (ratio < 0.65 || ratio > 1.55) continue;
      const cosTh = (ux0 * vx0 + uy0 * vy0) / Math.max(unorm * vnorm, 1e-6);
      if (Math.abs(cosTh) > 0.42) continue;

      let ux = ux0;
      let uy = uy0;
      let vx = vx0;
      let vy = vy0;
      if (ux * vy - uy * vx < 0) {
        vx = -vx;
        vy = -vy;
      }
      if (Math.abs(ux) < Math.abs(vx)) {
        const tx = ux;
        const ty = uy;
        ux = vx;
        uy = vy;
        vx = tx;
        vy = ty;
        if (ux < 0) {
          ux = -ux;
          uy = -uy;
        }
        if (ux * vy - uy * vx < 0) {
          vx = -vx;
          vy = -vy;
        }
      }
      const det = ux * vy - uy * vx;
      if (Math.abs(det) < 1e-6) continue;

      const medS = 0.5 * (su + sv);
      const origCands: number[] = [];
      for (let k = 0; k < n && origCands.length < 16; k++) {
        if (sizes[k]! >= 0.65 * medS && sizes[k]! <= 1.55 * medS) origCands.push(k);
      }

      let bestInliers: [number, number, number][] = [];
      for (const orig of origCands) {
        const ox = blobs[orig]!.cx;
        const oy = blobs[orig]!.cy;
        const mapped = new Map<string, [number, number, number, number]>();
        for (let k = 0; k < n; k++) {
          if (sizes[k]! < 0.55 * medS || sizes[k]! > 1.75 * medS) continue;
          const rx = blobs[k]!.cx - ox;
          const ry = blobs[k]!.cy - oy;
          const fc = (rx * vy - ry * vx) / det;
          const fr = (-rx * uy + ry * ux) / det;
          const ic = Math.round(fc);
          const ir = Math.round(fr);
          const err = Math.hypot(fc - ic, fr - ir);
          if (err <= 0.3) {
            const key = `${ic},${ir}`;
            const prev = mapped.get(key);
            if (!prev || err < prev[0]) mapped.set(key, [err, ic, ir, k]);
          }
        }
        if (mapped.size > bestInliers.length) {
          bestInliers = Array.from(mapped.values()).map((v) => [v[1], v[2], v[3]]);
        }
      }

      if (bestInliers.length < 8) continue;
      let minC = Infinity;
      let maxC = -Infinity;
      let minR = Infinity;
      let maxR = -Infinity;
      const inlierMap = new Map<string, number>();
      for (const [ic, ir, k] of bestInliers) {
        if (ic < minC) minC = ic;
        if (ic > maxC) maxC = ic;
        if (ir < minR) minR = ir;
        if (ir > maxR) maxR = ir;
        inlierMap.set(`${ic},${ir}`, k);
      }

      for (const [colsG, rowsG] of [
        [6, 4],
        [4, 6],
      ] as const) {
        let bestCnt = 0;
        let bestC0 = 0;
        let bestR0 = 0;
        for (let c0 = minC - 1; c0 <= maxC - colsG + 2; c0++) {
          for (let r0 = minR - 1; r0 <= maxR - rowsG + 2; r0++) {
            let cnt = 0;
            for (let dc = 0; dc < colsG; dc++) {
              for (let dr = 0; dr < rowsG; dr++) {
                if (inlierMap.has(`${c0 + dc},${r0 + dr}`)) cnt++;
              }
            }
            if (cnt > bestCnt) {
              bestCnt = cnt;
              bestC0 = c0;
              bestR0 = r0;
            }
          }
        }
        if (bestCnt < 8) continue;
        const srcUv: [number, number][] = [];
        const dstXy: [number, number][] = [];
        for (let dc = 0; dc < colsG; dc++) {
          for (let dr = 0; dr < rowsG; dr++) {
            const k = inlierMap.get(`${bestC0 + dc},${bestR0 + dr}`);
            if (k !== undefined) {
              srcUv.push([(dc + 0.5) / colsG, (dr + 0.5) / rowsG]);
              dstXy.push([blobs[k]!.cx / w, blobs[k]!.cy / h]);
            }
          }
        }
        let H: number[];
        try {
          H = computeHomography(srcUv, dstXy);
        } catch {
          continue;
        }
        let quad: QuadCorners = [
          applyHomography(H, 0, 0),
          applyHomography(H, 1, 0),
          applyHomography(H, 1, 1),
          applyHomography(H, 0, 1),
        ];
        if (colsG === 4) quad = rotateCorners90(quad, 1);
        const key = `${Math.round(quad[0][0] * 25)},${Math.round(quad[0][1] * 25)},${Math.round(quad[2][0] * 25)},${Math.round(quad[2][1] * 25)}`;
        if (!seen.has(key)) {
          seen.add(key);
          quads.push(quad);
        }
      }
    }
  }
  return quads;
}

function polishCorners(
  disp: ImageDataLike,
  corners: QuadCorners,
  refOklab: readonly [number, number, number][]
): [QuadCorners, number] {
  let best: QuadCorners = [
    [...corners[0]],
    [...corners[1]],
    [...corners[2]],
    [...corners[3]],
  ];
  let bestScore = scoreColorcheckerLayout(disp, best, refOklab);
  for (const step of [0.018, 0.008, 0.003]) {
    for (let pass = 0; pass < 2; pass++) {
      let improved = false;
      for (let idx = 0; idx < 4; idx++) {
        for (const axis of [0, 1] as const) {
          for (const delta of [-step, step]) {
            const cand: QuadCorners = [
              [...best[0]],
              [...best[1]],
              [...best[2]],
              [...best[3]],
            ];
            cand[idx]![axis] += delta;
            const sc = scoreColorcheckerLayout(disp, cand, refOklab);
            if (sc > bestScore + 1e-5) {
              best = cand;
              bestScore = sc;
              improved = true;
            }
          }
        }
      }
      if (!improved) break;
    }
  }
  return [best, bestScore];
}

export function detectChartCorners(image: ImageDataLike, idt: IdtName = 'srgb'): ChartDetectionResult {
  const disp = downsampleDisplay(image, idt, 240);
  const refOklab: [number, number, number][] = getChartTargetLinear('classic-2014').map(([r, g, b]) => {
    const out: [number, number, number] = [0, 0, 0];
    linearRgbToOklab(r, g, b, out);
    return out;
  });

  const candidates: QuadCorners[] = [];
  for (const thresh of [0.14, 0.22, 0.3]) {
    const blobs = extractPatchBlobs(disp, thresh);
    candidates.push(...proposeQuadsFromBlobs(blobs, disp.width, disp.height));
  }
  for (const [mx, my] of [
    [0.055, 0.085],
    [0.08, 0.11],
    [0.14, 0.16],
    [0.2, 0.22],
  ] as const) {
    candidates.push([
      [mx, my],
      [1 - mx, my],
      [1 - mx, 1 - my],
      [mx, 1 - my],
    ]);
  }

  let bestQuad: QuadCorners = [
    [0.12, 0.14],
    [0.88, 0.14],
    [0.88, 0.86],
    [0.12, 0.86],
  ];
  let bestScore = -1e9;
  let bestRot: 0 | 90 | 180 | 270 = 0;

  for (const quad of candidates) {
    for (const rot of [0, 2, 1, 3] as const) {
      const qRot = rotateCorners90(quad, rot);
      const sc = scoreColorcheckerLayout(disp, qRot, refOklab);
      if (sc > bestScore) {
        bestScore = sc;
        bestQuad = qRot;
        bestRot = ((rot * 90) % 360) as 0 | 90 | 180 | 270;
      }
    }
  }

  const [polished, finalScore] = polishCorners(disp, bestQuad, refOklab);
  const conf = clamp01((finalScore + 0.15) / 1.15);
  const method: 'auto' | 'fallback' = conf >= 0.42 ? 'auto' : 'fallback';
  const corners: QuadCorners =
    method === 'auto'
      ? polished
      : [
          [0.12, 0.15],
          [0.88, 0.15],
          [0.88, 0.85],
          [0.12, 0.85],
        ];
  return {
    corners,
    confidence: Math.round(conf * 10000) / 10000,
    orientationDeg: method === 'auto' ? bestRot : 0,
    method,
  };
}

function ccmFromParams(p: readonly number[]): [
  number, number, number,
  number, number, number,
  number, number, number,
] {
  const [m01, m02, m10, m12, m20, m21] = p as [number, number, number, number, number, number];
  return [
    1 - m01 - m02, m01, m02,
    m10, 1 - m10 - m12, m12,
    m20, m21, 1 - m20 - m21,
  ];
}

function det3Vec(
  a: readonly [number, number, number],
  b: readonly [number, number, number],
  c: readonly [number, number, number]
): number {
  return (
    a[0] * (b[1] * c[2] - b[2] * c[1]) -
    a[1] * (b[0] * c[2] - b[2] * c[0]) +
    a[2] * (b[0] * c[1] - b[1] * c[0])
  );
}

function det3Mat(m: readonly number[]): number {
  return (
    m[0]! * (m[4]! * m[8]! - m[5]! * m[7]!) -
    m[1]! * (m[3]! * m[8]! - m[5]! * m[6]!) +
    m[2]! * (m[3]! * m[7]! - m[4]! * m[6]!)
  );
}

export function tetraMinDeterminant(corners: readonly [number, number, number][]): number {
  const [red, grn, blu, cyn, mag, yel] = corners as [
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
  const wht: [number, number, number] = [1, 1, 1];
  return Math.min(
    det3Vec(red, yel, wht),
    det3Vec(red, wht, mag),
    det3Vec(mag, wht, blu),
    det3Vec(wht, cyn, blu),
    det3Vec(wht, grn, cyn),
    det3Vec(yel, grn, wht)
  );
}

export function applyTetra6Vec(
  r: number,
  g: number,
  b: number,
  corners: readonly [number, number, number][],
  out: [number, number, number]
): void {
  const red = corners[0]!;
  const grn = corners[1]!;
  const blu = corners[2]!;
  const cyn = corners[3]!;
  const mag = corners[4]!;
  const yel = corners[5]!;

  let cr0: number, cr1: number, cr2: number;
  let cg0: number, cg1: number, cg2: number;
  let cb0: number, cb1: number, cb2: number;

  if (r > g) {
    if (g > b) {
      cr0 = red[0]; cr1 = red[1]; cr2 = red[2];
      cg0 = yel[0] - red[0]; cg1 = yel[1] - red[1]; cg2 = yel[2] - red[2];
      cb0 = 1 - yel[0]; cb1 = 1 - yel[1]; cb2 = 1 - yel[2];
    } else if (r > b) {
      cr0 = red[0]; cr1 = red[1]; cr2 = red[2];
      cg0 = 1 - mag[0]; cg1 = 1 - mag[1]; cg2 = 1 - mag[2];
      cb0 = mag[0] - red[0]; cb1 = mag[1] - red[1]; cb2 = mag[2] - red[2];
    } else {
      cr0 = mag[0] - blu[0]; cr1 = mag[1] - blu[1]; cr2 = mag[2] - blu[2];
      cg0 = 1 - mag[0]; cg1 = 1 - mag[1]; cg2 = 1 - mag[2];
      cb0 = blu[0]; cb1 = blu[1]; cb2 = blu[2];
    }
  } else {
    if (b > g) {
      cr0 = 1 - cyn[0]; cr1 = 1 - cyn[1]; cr2 = 1 - cyn[2];
      cg0 = cyn[0] - blu[0]; cg1 = cyn[1] - blu[1]; cg2 = cyn[2] - blu[2];
      cb0 = blu[0]; cb1 = blu[1]; cb2 = blu[2];
    } else if (b > r) {
      cr0 = 1 - cyn[0]; cr1 = 1 - cyn[1]; cr2 = 1 - cyn[2];
      cg0 = grn[0]; cg1 = grn[1]; cg2 = grn[2];
      cb0 = cyn[0] - grn[0]; cb1 = cyn[1] - grn[1]; cb2 = cyn[2] - grn[2];
    } else {
      cr0 = yel[0] - grn[0]; cr1 = yel[1] - grn[1]; cr2 = yel[2] - grn[2];
      cg0 = grn[0]; cg1 = grn[1]; cg2 = grn[2];
      cb0 = 1 - yel[0]; cb1 = 1 - yel[1]; cb2 = 1 - yel[2];
    }
  }
  out[0] = r * cr0 + g * cg0 + b * cb0;
  out[1] = r * cr1 + g * cg1 + b * cb1;
  out[2] = r * cr2 + g * cg2 + b * cb2;
}

function applyToneFlareScalar(x: number, blackOffset: number, gamma: number): number {
  if (Math.abs(blackOffset) < 1e-9 && Math.abs(gamma - 1.0) < 1e-9) return x;
  const u = x - blackOffset;
  const knee = 0.003;
  const pivot = 0.18;
  if (u >= knee) return pivot * Math.pow(u / pivot, gamma);
  const kVal = pivot * Math.pow(knee / pivot, gamma);
  const kSlope = gamma * Math.pow(knee / pivot, gamma - 1);
  return kVal + kSlope * (u - knee);
}

function fitNeutralToneAndGains(
  S: readonly [number, number, number][],
  T: readonly [number, number, number][],
  wbIndices: readonly number[],
  tgtLuma: readonly number[],
  toneLock: boolean
): { blackOffset: number; toneGamma: number; rawGains: [number, number, number] } {
  const wWb = wbIndices.map((i) => {
    const d = Math.max(tgtLuma[i]!, 0.02) + 0.06;
    return 1 / (d * d);
  });

  const fitGains = (srcLin: readonly [number, number, number][]): [number, number, number] => {
    const gains: [number, number, number] = [1, 1, 1];
    for (let ch = 0; ch < 3; ch++) {
      let num = 0;
      let den = 0;
      for (let k = 0; k < wbIndices.length; k++) {
        const i = wbIndices[k]!;
        const sc = srcLin[i]![ch]!;
        const tc = T[i]![ch]!;
        num += wWb[k]! * sc * tc;
        den += wWb[k]! * sc * sc;
      }
      if (den > 1e-12) gains[ch] = clamp(num / den, 0.05, 20.0);
    }
    return gains;
  };

  if (!toneLock || wbIndices.length < 4) {
    return { blackOffset: 0, toneGamma: 1, rawGains: fitGains(S) };
  }

  const tOkNeu = wbIndices.map((i) => {
    const out: [number, number, number] = [0, 0, 0];
    linearRgbToOklab(T[i]![0], T[i]![1], T[i]![2], out);
    return out;
  });

  const evalCandidate = (b0: number, gm: number): { err: number; gains: [number, number, number] } | null => {
    const st: [number, number, number][] = S.map(([r, g, b]) => [
      applyToneFlareScalar(r, b0, gm),
      applyToneFlareScalar(g, b0, gm),
      applyToneFlareScalar(b, b0, gm),
    ]);
    for (const i of wbIndices) {
      if (st[i]![0] <= 1e-4 || st[i]![1] <= 1e-4 || st[i]![2] <= 1e-4) return null;
    }
    const gains = fitGains(st);
    let err = 0;
    const outOk: [number, number, number] = [0, 0, 0];
    for (let k = 0; k < wbIndices.length; k++) {
      const i = wbIndices[k]!;
      linearRgbToOklab(st[i]![0] * gains[0], st[i]![1] * gains[1], st[i]![2] * gains[2], outOk);
      const ref = tOkNeu[k]!;
      const d0 = outOk[0] - ref[0];
      const d1 = outOk[1] - ref[1];
      const d2 = outOk[2] - ref[2];
      err += d0 * d0 + d1 * d1 + d2 * d2;
    }
    err += 0.002 * (gm - 1) * (gm - 1) + 0.4 * b0 * b0;
    return { err, gains };
  };

  let bestB0 = 0;
  let bestGm = 1;
  let bestGains = fitGains(S);
  let bestErr = evalCandidate(0, 1)?.err ?? 1e9;

  for (let ib = 0; ib < 11; ib++) {
    const b0 = -0.025 + (0.05 * ib) / 10;
    for (let ig = 0; ig < 13; ig++) {
      const gm = 0.75 + (0.6 * ig) / 12;
      const res = evalCandidate(b0, gm);
      if (res && res.err < bestErr) {
        bestErr = res.err;
        bestB0 = b0;
        bestGm = gm;
        bestGains = res.gains;
      }
    }
  }
  for (const [sb, sg] of [
    [0.0025, 0.025],
    [0.0008, 0.008],
  ] as const) {
    for (const db of [-sb, 0, sb]) {
      const nb = clamp(bestB0 + db, -0.028, 0.028);
      for (const dg of [-sg, 0, sg]) {
        const ng = clamp(bestGm + dg, 0.72, 1.38);
        const res = evalCandidate(nb, ng);
        if (res && res.err < bestErr - 1e-10) {
          bestErr = res.err;
          bestB0 = nb;
          bestGm = ng;
          bestGains = res.gains;
        }
      }
    }
  }

  return { blackOffset: bestB0, toneGamma: bestGm, rawGains: bestGains };
}

function solveCcmLm(
  s1: readonly [number, number, number][],
  tOklab: readonly [number, number, number][],
  validIndices: readonly number[],
  weights: readonly number[],
  regLambda: number
): [
  number, number, number,
  number, number, number,
  number, number, number,
] {
  let p = [0, 0, 0, 0, 0, 0];
  const regSqrt = Math.sqrt(Math.max(regLambda, 1e-6));
  const nRes = validIndices.length * 3 + 6;
  const okTmp: [number, number, number] = [0, 0, 0];

  const residuals = (params: readonly number[]): Float64Array => {
    const M = ccmFromParams(params);
    const out = new Float64Array(nRes);
    let k = 0;
    for (const idx of validIndices) {
      const s = s1[idx]!;
      const t = tOklab[idx]!;
      const ws = Math.sqrt(weights[idx]!);
      linearRgbToOklab(
        M[0] * s[0] + M[1] * s[1] + M[2] * s[2],
        M[3] * s[0] + M[4] * s[1] + M[5] * s[2],
        M[6] * s[0] + M[7] * s[1] + M[8] * s[2],
        okTmp
      );
      out[k++] = (okTmp[0] - t[0]) * ws;
      out[k++] = (okTmp[1] - t[1]) * ws;
      out[k++] = (okTmp[2] - t[2]) * ws;
    }
    for (let j = 0; j < 6; j++) out[k++] = regSqrt * params[j]!;
    return out;
  };

  const isSafe = (params: readonly number[]): boolean => {
    for (let j = 0; j < 6; j++) if (Math.abs(params[j]!) > 1.25) return false;
    const M = ccmFromParams(params);
    if (Math.min(M[0], M[4], M[8]) < 0.35) return false;
    const det = det3Mat(M);
    return det >= 0.35 && det <= 3.5;
  };

  const dot = (a: Float64Array, b: Float64Array): number => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
    return s;
  };

  let r0 = residuals(p);
  let cost = dot(r0, r0);
  let mu = 1e-2;
  const eps = 1e-5;

  for (let iter = 0; iter < 22; iter++) {
    const J: Float64Array[] = [];
    for (let j = 0; j < 6; j++) {
      const pp = p.slice();
      const pm = p.slice();
      pp[j]! += eps;
      pm[j]! -= eps;
      const rp = residuals(pp);
      const rm = residuals(pm);
      const col = new Float64Array(nRes);
      for (let i = 0; i < nRes; i++) col[i] = (rp[i]! - rm[i]!) / (2 * eps);
      J.push(col);
    }
    const jtj: number[][] = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
    const jtr = new Array<number>(6).fill(0);
    for (let a = 0; a < 6; a++) {
      jtr[a] = dot(J[a]!, r0);
      for (let b = a; b < 6; b++) {
        const v = dot(J[a]!, J[b]!);
        jtj[a]![b] = v;
        jtj[b]![a] = v;
      }
    }
    let accepted = false;
    for (let t = 0; t < 8; t++) {
      const A = jtj.map((row, idx) => {
        const copy = row.slice();
        copy[idx]! += mu * Math.max(copy[idx]!, 1e-4);
        return copy;
      });
      const step = solveLinearSystem(A, jtr.map((v) => -v));
      if (!step) {
        mu *= 5;
        continue;
      }
      const cand = p.map((v, idx) => v + step[idx]!);
      if (isSafe(cand)) {
        const rc = residuals(cand);
        const cc = dot(rc, rc);
        if (cc < cost) {
          const imp = cost - cc;
          p = cand;
          r0 = rc;
          cost = cc;
          mu = Math.max(1e-5, mu * 0.4);
          accepted = true;
          if (imp < 1e-9) return ccmFromParams(p);
          break;
        }
      }
      mu *= 4;
    }
    if (!accepted) break;
  }
  return ccmFromParams(p);
}

function solveTetraLm(
  s2: readonly [number, number, number][],
  tOklab: readonly [number, number, number][],
  validIndices: readonly number[],
  weights: readonly number[],
  regLambda: number
): [
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
  [number, number, number],
] {
  let d = new Array<number>(18).fill(0);
  const regSqrt = Math.sqrt(Math.max(regLambda, 1e-6));
  const nRes = validIndices.length * 3 + 18;
  const tetTmp: [number, number, number] = [0, 0, 0];
  const okTmp: [number, number, number] = [0, 0, 0];

  const cornersFromD = (vec: readonly number[]): [
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ] => [
    [TETRA_IDENTITY[0][0] + vec[0]!, TETRA_IDENTITY[0][1] + vec[1]!, TETRA_IDENTITY[0][2] + vec[2]!],
    [TETRA_IDENTITY[1][0] + vec[3]!, TETRA_IDENTITY[1][1] + vec[4]!, TETRA_IDENTITY[1][2] + vec[5]!],
    [TETRA_IDENTITY[2][0] + vec[6]!, TETRA_IDENTITY[2][1] + vec[7]!, TETRA_IDENTITY[2][2] + vec[8]!],
    [TETRA_IDENTITY[3][0] + vec[9]!, TETRA_IDENTITY[3][1] + vec[10]!, TETRA_IDENTITY[3][2] + vec[11]!],
    [TETRA_IDENTITY[4][0] + vec[12]!, TETRA_IDENTITY[4][1] + vec[13]!, TETRA_IDENTITY[4][2] + vec[14]!],
    [TETRA_IDENTITY[5][0] + vec[15]!, TETRA_IDENTITY[5][1] + vec[16]!, TETRA_IDENTITY[5][2] + vec[17]!],
  ];

  const residuals = (vec: readonly number[]): Float64Array => {
    const corners = cornersFromD(vec);
    const out = new Float64Array(nRes);
    let k = 0;
    for (const idx of validIndices) {
      const s = s2[idx]!;
      const t = tOklab[idx]!;
      const ws = Math.sqrt(weights[idx]!);
      applyTetra6Vec(s[0], s[1], s[2], corners, tetTmp);
      linearRgbToOklab(tetTmp[0], tetTmp[1], tetTmp[2], okTmp);
      out[k++] = (okTmp[0] - t[0]) * ws;
      out[k++] = (okTmp[1] - t[1]) * ws;
      out[k++] = (okTmp[2] - t[2]) * ws;
    }
    for (let j = 0; j < 18; j++) out[k++] = regSqrt * vec[j]!;
    return out;
  };

  const isSafe = (vec: readonly number[]): boolean => {
    for (let j = 0; j < 18; j++) if (Math.abs(vec[j]!) > 0.34) return false;
    const corners = cornersFromD(vec);
    if (tetraMinDeterminant(corners) < 0.3) return false;
    for (const c of corners) {
      if (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 0.03) return false;
    }
    return true;
  };

  const dot = (a: Float64Array, b: Float64Array): number => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i]! * b[i]!;
    return s;
  };

  let r0 = residuals(d);
  let cost = dot(r0, r0);
  let mu = 2e-2;
  const eps = 1e-5;

  for (let iter = 0; iter < 24; iter++) {
    const J: Float64Array[] = [];
    for (let j = 0; j < 18; j++) {
      const dp = d.slice();
      const dm = d.slice();
      dp[j]! += eps;
      dm[j]! -= eps;
      const rp = residuals(dp);
      const rm = residuals(dm);
      const col = new Float64Array(nRes);
      for (let i = 0; i < nRes; i++) col[i] = (rp[i]! - rm[i]!) / (2 * eps);
      J.push(col);
    }
    const jtj: number[][] = Array.from({ length: 18 }, () => new Array<number>(18).fill(0));
    const jtr = new Array<number>(18).fill(0);
    for (let a = 0; a < 18; a++) {
      jtr[a] = dot(J[a]!, r0);
      for (let b = a; b < 18; b++) {
        const v = dot(J[a]!, J[b]!);
        jtj[a]![b] = v;
        jtj[b]![a] = v;
      }
    }
    let accepted = false;
    for (let t = 0; t < 8; t++) {
      const A = jtj.map((row, idx) => {
        const copy = row.slice();
        copy[idx]! += mu * Math.max(copy[idx]!, 1e-4);
        return copy;
      });
      const step = solveLinearSystem(A, jtr.map((v) => -v));
      if (!step) {
        mu *= 5;
        continue;
      }
      const cand = d.map((v, idx) => v + step[idx]!);
      if (isSafe(cand)) {
        const rc = residuals(cand);
        const cc = dot(rc, rc);
        if (cc < cost) {
          const imp = cost - cc;
          d = cand;
          r0 = rc;
          cost = cc;
          mu = Math.max(1e-5, mu * 0.45);
          accepted = true;
          if (imp < 1e-9) return cornersFromD(d);
          break;
        }
      }
      mu *= 4;
    }
    if (!accepted) break;
  }
  return cornersFromD(d);
}

export function applyChartTransformPoint(
  r: number,
  g: number,
  b: number,
  model: ChartMatchModel,
  out: [number, number, number]
): void {
  const lin: [number, number, number] = [0, 0, 0];
  decodeSceneLinear(r, g, b, model.srcIdt, lin);
  const tr = applyToneFlareScalar(lin[0], model.blackOffset, model.toneGamma) * model.exposureGain * model.wbGains[0];
  const tg = applyToneFlareScalar(lin[1], model.blackOffset, model.toneGamma) * model.exposureGain * model.wbGains[1];
  const tb = applyToneFlareScalar(lin[2], model.blackOffset, model.toneGamma) * model.exposureGain * model.wbGains[2];
  const m = model.ccm;
  const cr = m[0] * tr + m[1] * tg + m[2] * tb;
  const cg = m[3] * tr + m[4] * tg + m[5] * tb;
  const cb = m[6] * tr + m[7] * tg + m[8] * tb;
  if (model.useTetra) {
    applyTetra6Vec(cr, cg, cb, model.tetraCorners, lin);
  } else {
    lin[0] = cr;
    lin[1] = cg;
    lin[2] = cb;
  }
  encodeSceneLinear(lin[0], lin[1], lin[2], model.dstSpace, model.highlightRolloff, out);
  if (model.strength < 1) {
    const s = model.strength;
    const oms = 1 - s;
    out[0] = clamp01(oms * clamp01(r) + s * out[0]);
    out[1] = clamp01(oms * clamp01(g) + s * out[1]);
    out[2] = clamp01(oms * clamp01(b) + s * out[2]);
  }
}

export function bakeChartLut(
  model: ChartMatchModel,
  size: LutSize = 33,
  title = 'lut-match Chart',
  trim?: ColoristTrim
): Lut3D {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const work = new Float64Array(size * size * size * 3);
  const scale = 1 / (size - 1);
  const out: [number, number, number] = [0, 0, 0];

  for (let b = 0; b < size; b++) {
    const fb = b * scale;
    for (let g = 0; g < size; g++) {
      const fg = g * scale;
      for (let r = 0; r < size; r++) {
        applyChartTransformPoint(r * scale, fg, fb, model, out);
        const idx = ((b * size + g) * size + r) * 3;
        work[idx] = out[0];
        work[idx + 1] = out[1];
        work[idx + 2] = out[2];
      }
    }
  }

  const isDisplayIn = DISPLAY_SPACES.has(model.srcIdt);
  const isDisplayOut = DISPLAY_SPACES.has(model.dstSpace);
  if (isDisplayIn && isDisplayOut) {
    projectMonotoneLattice(work, size, 48);
  }
  const data = new Float32Array(work.length);
  for (let i = 0; i < work.length; i++) data[i] = clamp01(work[i]!);

  let lut: Lut3D = {
    size,
    domainMin: [0, 0, 0],
    domainMax: [1, 1, 1],
    data,
    title,
  };
  if (trim && !isIdentityTrim(trim)) {
    lut = applyColoristTrim(lut, trim, isDisplayIn && isDisplayOut);
  }
  const insp = inspectLut(lut);
  const solveMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return {
    ...lut,
    diagnostics: {
      solveMs,
      sourceSamples: 24,
      referenceSamples: 24,
      inversionCount: insp.inversionCount,
      inversionRate: insp.inversionRate,
    },
  };
}

export function solveChartMatch(options: ChartSolveOptions): ChartMatchResult {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const srcIdt: IdtName = options.srcIdt ?? 'srgb';
  const dstSpace: IdtName = options.dstSpace ?? 'srgb';
  const useTetra = options.useTetra ?? true;
  const reg = clamp(options.regularization ?? 0.01, 1e-4, 1.0);
  const strength = clamp01(options.strength ?? 1.0);
  const size: LutSize = options.size ?? 33;
  const highlightRolloff =
    options.highlightRolloff ?? (!DISPLAY_SPACES.has(srcIdt) && DISPLAY_SPACES.has(dstSpace));
  const useToneLock = options.toneLock ?? DISPLAY_SPACES.has(srcIdt);

  if (options.srcPatches.length !== 24) {
    throw new Error(`Expected 24 source patches, got ${options.srcPatches.length}`);
  }
  for (let i = 0; i < 24; i++) {
    const p = options.srcPatches[i]!;
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) {
      throw new Error(`srcPatches[${i}] contains non-finite values`);
    }
  }
  const srcClip = options.srcClipped
    ? Array.from(options.srcClipped)
    : options.srcPatches.map(([r, g, b]) => Math.max(r, g, b) >= 0.985);

  let targetName: ChartTargetName;
  let T: [number, number, number][];
  let refClip: boolean[];

  if (options.refPatches !== undefined) {
    if (options.refPatches.length !== 24) {
      throw new Error(`Expected 24 reference patches, got ${options.refPatches.length}`);
    }
    for (let i = 0; i < 24; i++) {
      const p = options.refPatches[i]!;
      if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) {
        throw new Error(`refPatches[${i}] contains non-finite values`);
      }
    }
    const refIdt: IdtName = options.refIdt ?? dstSpace;
    targetName = 'custom';
    refClip = options.refClipped
      ? Array.from(options.refClipped)
      : options.refPatches.map(([r, g, b]) => Math.max(r, g, b) >= 0.985);
    T = options.refPatches.map(([r, g, b]) => {
      const out: [number, number, number] = [0, 0, 0];
      decodeSceneLinear(r, g, b, refIdt, out);
      return out;
    });
  } else {
    const tKey = (options.target && options.target !== 'custom' ? options.target : 'classic-2014') as Exclude<
      ChartTargetName,
      'custom'
    >;
    targetName = tKey;
    refClip = new Array<boolean>(24).fill(false);
    T = getChartTargetLinear(tKey);
  }

  const S: [number, number, number][] = options.srcPatches.map(([r, g, b]) => {
    const out: [number, number, number] = [0, 0, 0];
    decodeSceneLinear(r, g, b, srcIdt, out);
    return out;
  });

  const clipped = Array.from({ length: 24 }, (_, i) => Boolean(srcClip[i] || refClip[i]));
  const srcLuma = S.map(([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b);
  const tgtLuma = T.map(([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b);
  let valid = Array.from({ length: 24 }, (_, i) => !clipped[i] && srcLuma[i]! > 0.002 && tgtLuma[i]! > 0.002);
  let validIndices = valid.reduce<number[]>((acc, v, i) => (v ? [...acc, i] : acc), []);
  if (validIndices.length < 6) {
    valid = new Array<boolean>(24).fill(true);
    validIndices = Array.from({ length: 24 }, (_, i) => i);
  }

  let wbIndices = validIndices.filter((i) => i >= 18);
  if (wbIndices.length < 2) wbIndices = validIndices;

  const { blackOffset, toneGamma, rawGains } = fitNeutralToneAndGains(
    S,
    T,
    wbIndices,
    tgtLuma,
    useToneLock
  );
  const exposureGain = Math.cbrt(rawGains[0] * rawGains[1] * rawGains[2]);
  const exposureEv = Math.log2(Math.max(exposureGain, 1e-6));
  const wbGains: [number, number, number] = [
    rawGains[0] / exposureGain,
    rawGains[1] / exposureGain,
    rawGains[2] / exposureGain,
  ];

  const S1: [number, number, number][] = S.map(([r, g, b]) => [
    applyToneFlareScalar(r, blackOffset, toneGamma) * rawGains[0],
    applyToneFlareScalar(g, blackOffset, toneGamma) * rawGains[1],
    applyToneFlareScalar(b, blackOffset, toneGamma) * rawGains[2],
  ]);

  const weights = Array.from({ length: 24 }, (_, i) => (i < 2 || i >= 18 ? 1.5 : 1.0));
  const tOklab: [number, number, number][] = T.map(([r, g, b]) => {
    const out: [number, number, number] = [0, 0, 0];
    linearRgbToOklab(r, g, b, out);
    return out;
  });

  const ccm = solveCcmLm(S1, tOklab, validIndices, weights, reg * 0.25);
  const S2: [number, number, number][] = S1.map(([r, g, b]) => [
    ccm[0] * r + ccm[1] * g + ccm[2] * b,
    ccm[3] * r + ccm[4] * g + ccm[5] * b,
    ccm[6] * r + ccm[7] * g + ccm[8] * b,
  ]);

  const tetraCorners = useTetra
    ? solveTetraLm(S2, tOklab, validIndices, weights, Math.max(reg, 0.004) * 0.55)
    : ([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
      ] as ChartMatchModel['tetraCorners']);

  const S3: [number, number, number][] = useTetra
    ? S2.map(([r, g, b]) => {
        const out: [number, number, number] = [0, 0, 0];
        applyTetra6Vec(r, g, b, tetraCorners, out);
        return out;
      })
    : S2;

  const patches: ChartPatchAudit[] = [];
  const deBefore: number[] = [];
  const deAfter: number[] = [];
  const labSrc: [number, number, number] = [0, 0, 0];
  const labCal: [number, number, number] = [0, 0, 0];
  const labTgt: [number, number, number] = [0, 0, 0];

  for (let i = 0; i < 24; i++) {
    const s = S[i]!;
    const c = S3[i]!;
    const t = T[i]!;
    linearRgbToLab(s[0], s[1], s[2], labSrc);
    linearRgbToLab(c[0], c[1], c[2], labCal);
    linearRgbToLab(t[0], t[1], t[2], labTgt);
    const db = ciede2000(labSrc, labTgt);
    const da = ciede2000(labCal, labTgt);
    deBefore.push(db);
    deAfter.push(da);
    patches.push({
      index: i,
      name: CHART_PATCH_NAMES[i]!,
      srcDisplayRgb: [linearToSrgb(clamp01(s[0])), linearToSrgb(clamp01(s[1])), linearToSrgb(clamp01(s[2]))],
      correctedDisplayRgb: [linearToSrgb(clamp01(c[0])), linearToSrgb(clamp01(c[1])), linearToSrgb(clamp01(c[2]))],
      targetDisplayRgb: [linearToSrgb(clamp01(t[0])), linearToSrgb(clamp01(t[1])), linearToSrgb(clamp01(t[2]))],
      srcXy: linearRgbToXy(s[0], s[1], s[2]),
      correctedXy: linearRgbToXy(c[0], c[1], c[2]),
      targetXy: linearRgbToXy(t[0], t[1], t[2]),
      de00Before: db,
      de00After: da,
      clipped: clipped[i]!,
      valid: valid[i]!,
    });
  }

  const meanAt = (arr: number[], idxs: number[]) =>
    idxs.reduce((acc, i) => acc + arr[i]!, 0) / Math.max(1, idxs.length);
  const maxAt = (arr: number[], idxs: number[]) =>
    idxs.reduce((acc, i) => Math.max(acc, arr[i]!), 0);

  const skinIdx = [0, 1].filter((i) => valid[i]);
  const neuIdx = [18, 19, 20, 21, 22, 23].filter((i) => valid[i]);

  const model: ChartMatchModel = {
    srcIdt,
    dstSpace,
    target: targetName,
    highlightRolloff,
    strength,
    blackOffset,
    toneGamma,
    exposureEv,
    exposureGain,
    wbGains,
    ccm,
    useTetra,
    tetraCorners,
    tetraMinDet: tetraMinDeterminant(tetraCorners),
    ccmDet: det3Mat(ccm),
    meanDe00Before: meanAt(deBefore, validIndices),
    meanDe00After: meanAt(deAfter, validIndices),
    maxDe00Before: maxAt(deBefore, validIndices),
    maxDe00After: maxAt(deAfter, validIndices),
    skinDe00Before: meanAt(deBefore, skinIdx.length ? skinIdx : [0, 1]),
    skinDe00After: meanAt(deAfter, skinIdx.length ? skinIdx : [0, 1]),
    neutralDe00Before: meanAt(deBefore, neuIdx.length ? neuIdx : [18, 19, 20, 21, 22, 23]),
    neutralDe00After: meanAt(deAfter, neuIdx.length ? neuIdx : [18, 19, 20, 21, 22, 23]),
    clippedIndices: clipped.reduce<number[]>((acc, v, i) => (v ? [...acc, i] : acc), []),
    patches,
  };

  const lut = bakeChartLut(model, size, options.title ?? `lut-match chart ${srcIdt}->${dstSpace}`, options.trim);
  const totalMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  if (lut.diagnostics) lut.diagnostics.solveMs = totalMs;
  return { model, lut };
}
