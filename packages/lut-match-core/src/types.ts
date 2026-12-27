export type IdtName =
  | 'srgb'
  | 'rec709'
  | 'apple-log'
  | 'slog3'
  | 'clog2'
  | 'clog3'
  | 'vlog'
  | 'logc3'
  | 'logc4'
  | 'redlog3g10'
  | 'davinci-intermediate';

export type ChartTargetName = 'classic-2014' | 'classic-pre2014' | 'babelcolor-avg' | 'custom';

export type QuadCorners = [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
];

export interface ChartPatchAudit {
  index: number;
  name: string;
  srcDisplayRgb: [number, number, number];
  correctedDisplayRgb: [number, number, number];
  targetDisplayRgb: [number, number, number];
  srcXy: [number, number];
  correctedXy: [number, number];
  targetXy: [number, number];
  de00Before: number;
  de00After: number;
  clipped: boolean;
  valid: boolean;
}

export interface ChartDetectionResult {
  corners: QuadCorners;
  confidence: number;
  orientationDeg: 0 | 90 | 180 | 270;
  method: 'auto' | 'fallback';
}

export interface ChartSolveOptions {
  srcPatches: readonly [number, number, number][];
  srcClipped?: readonly boolean[];
  srcIdt?: IdtName;
  dstSpace?: IdtName;
  target?: ChartTargetName;
  refPatches?: readonly [number, number, number][];
  refClipped?: readonly boolean[];
  refIdt?: IdtName;
  useTetra?: boolean;
  toneLock?: boolean;
  highlightRolloff?: boolean;
  regularization?: number;
  strength?: number;
  size?: LutSize;
  title?: string;
  trim?: ColoristTrim;
}

export interface ChartMatchModel {
  srcIdt: IdtName;
  dstSpace: IdtName;
  target: ChartTargetName;
  highlightRolloff: boolean;
  strength: number;
  blackOffset: number;
  toneGamma: number;
  exposureEv: number;
  exposureGain: number;
  wbGains: [number, number, number];
  ccm: [
    number, number, number,
    number, number, number,
    number, number, number,
  ];
  useTetra: boolean;
  /** 6 cube vertices: [red, grn, blu, cyn, mag, yel], each [r, g, b]. */
  tetraCorners: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
  tetraMinDet: number;
  ccmDet: number;
  meanDe00Before: number;
  meanDe00After: number;
  maxDe00Before: number;
  maxDe00After: number;
  skinDe00Before: number;
  skinDe00After: number;
  neutralDe00Before: number;
  neutralDe00After: number;
  clippedIndices: number[];
  patches: ChartPatchAudit[];
}

export interface ChartMatchResult {
  model: ChartMatchModel;
  lut: Lut3D;
}

export type TransferMode = 'balanced' | 'creative';

export type LutSize = 17 | 33 | 65;

export type PixelBuffer = Uint8ClampedArray | Uint8Array | Float32Array;

export interface ImageDataLike {
  width: number;
  height: number;
  data: PixelBuffer;
}

export interface LutSolveDiagnostics {
  solveMs: number;
  sourceSamples: number;
  referenceSamples: number;
  inversionCount: number;
  inversionRate: number;
}

export interface Lut3D {
  size: LutSize;
  domainMin: [number, number, number];
  domainMax: [number, number, number];
  data: Float32Array;
  title?: string;
  diagnostics?: LutSolveDiagnostics;
}

export interface ColoristTrim {
  exposure?: number;
  contrast?: number;
  temp?: number;
  tint?: number;
  saturation?: number;
  hueShiftDeg?: number;
  shadowTint?: [number, number];
  midTint?: [number, number];
  highTint?: [number, number];
  toeLift?: number;
  shoulderRolloff?: number;
}

export interface FitLutOptions {
  references: ImageDataLike[];
  source: ImageDataLike | ImageDataLike[];
  size?: LutSize;
  strength?: number;
  skinProtect?: number;
  highlightRolloff?: number;
  shadowLift?: number;
  smoothness?: number;
  mode?: TransferMode;
  idt?: IdtName;
  title?: string;
  trim?: ColoristTrim;
}

export interface XmpProfileOptions {
  title?: string;
  shortName?: string;
  group?: string;
  description?: string;
}

export interface ParsedXmpProfile {
  title: string;
  group: string;
  tableId: string;
  divisions: number;
  /** (divisions^3 * 3) Float32Array in R-fastest / B-slowest lattice order. */
  data: Float32Array;
}

export interface LutInspection {
  inversionCount: number;
  inversionRate: number;
  laplacianRoughness: number;
  maxStep: number;
  clippingFraction: number;
}

export interface HaldClutImage {
  width: 512;
  height: 512;
  data: Uint8ClampedArray;
}
