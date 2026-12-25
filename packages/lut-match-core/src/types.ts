export type IdtName = 'srgb' | 'rec709' | 'apple-log' | 'slog3' | 'vlog' | 'clog3';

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
