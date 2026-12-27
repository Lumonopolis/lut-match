import type { IdtName } from './types.js';

export const IDT_LIST: readonly IdtName[] = [
  'srgb',
  'rec709',
  'apple-log',
  'slog3',
  'clog2',
  'clog3',
  'vlog',
  'logc3',
  'logc4',
  'redlog3g10',
  'davinci-intermediate',
];

type Mat3 = readonly [
  number, number, number,
  number, number, number,
  number, number, number,
];

const M_REC2020_TO_REC709: Mat3 = [
  1.6604910021084343, -0.5876411387885495, -0.07284986331988486,
  -0.1245504745215906, 1.13289989712596, -0.00834942260436947,
  -0.01815076335490522, -0.10057889800800743, 1.118729661362913,
];
const M_REC709_TO_REC2020: Mat3 = [
  0.627403895934699, 0.329283038377884, 0.043313065687417,
  0.069097289358232, 0.919540395075459, 0.011362315566309,
  0.01639143887515, 0.088013307877226, 0.895595253247624,
];

const M_SGAMUT3CINE_TO_REC709: Mat3 = [
  1.6269474097290801, -0.5401385388696353, -0.0868088708594452,
  -0.17851552711487662, 1.4179409274640795, -0.23942540034920257,
  -0.04443611500929753, -0.1959199661720156, 1.240356081181313,
];
const M_REC709_TO_SGAMUT3CINE: Mat3 = [
  0.645679477609992, 0.259114546999715, 0.095205975390293,
  0.08752999151186, 0.759699562554071, 0.152770445934069,
  0.036957419887524, 0.129280904766338, 0.833761675346138,
];

const M_VGAMUT_TO_REC709: Mat3 = [
  1.806576, -0.695697, -0.110879,
  -0.170090, 1.305955, -0.135865,
  -0.025206, -0.154468, 1.179674,
];
const M_REC709_TO_VGAMUT: Mat3 = [
  0.585196050438426, 0.322641503990788, 0.092162445570785,
  0.078588423324875, 0.819627144853031, 0.101784431822093,
  0.022794304376885, 0.114216866321331, 0.862988829301784,
];

const M_CGAMUT_TO_REC709: Mat3 = [
  1.9238612958985506, -0.7987606632484301, -0.12510063265012045,
  -0.2043108482009208, 1.4958985097509383, -0.29158766155001764,
  -0.02368502097034144, -0.4201270110302702, 1.4438120320006116,
];
const M_REC709_TO_CGAMUT: Mat3 = [
  0.556157482611243, 0.329174608082814, 0.114667909305943,
  0.082413253211111, 0.757469786463508, 0.160116960325381,
  0.033104472271986, 0.225811960007172, 0.741083567720842,
];

const M_AWG3_TO_REC709: Mat3 = [
  1.617523436306806, -0.537286622188294, -0.080236814118513,
  -0.070572740897816, 1.334613062330328, -0.264040321432512,
  -0.021101728042794, -0.226953875218267, 1.24805560326106,
];
const M_REC709_TO_AWG3: Mat3 = [
  0.631321022531138, 0.270800727264451, 0.097878250204412,
  0.036819933744601, 0.793036966026277, 0.170143100229122,
  0.017369731859, 0.148789184909963, 0.833841083231037,
];

const M_AWG4_TO_REC709: Mat3 = [
  1.893123442652711, -0.780881503616921, -0.112241939035791,
  -0.205700358252366, 1.340257489383753, -0.134557131131387,
  -0.012705742927271, -0.152184875796208, 1.16489061872348,
];
const M_REC709_TO_AWG4: Mat3 = [
  0.565836540478155, 0.340330998732615, 0.09383246078923,
  0.088625636863756, 0.809346841802674, 0.10202752133357,
  0.017750040070973, 0.109447620855238, 0.872802339073788,
];

const M_RWG_TO_REC709: Mat3 = [
  1.981976017956458, -0.90043183664046, -0.081544181315998,
  -0.178143182055047, 1.500468357916207, -0.32232517586116,
  -0.101795965969339, -0.535263459211822, 1.637059425181162,
];
const M_REC709_TO_RWG: Mat3 = [
  0.541946184162896, 0.360148159874302, 0.097905655962802,
  0.076989329875109, 0.767968312293324, 0.155042357831567,
  0.058872334668575, 0.273494656542555, 0.66763300878887,
];

const M_DWG_TO_REC709: Mat3 = [
  1.898614899305906, -0.792176183404043, -0.106438715901862,
  -0.16894878647616, 1.488975754118116, -0.320026967641956,
  -0.121539160604319, -0.315675853052243, 1.437215013656562,
];
const M_REC709_TO_DWG: Mat3 = [
  0.562767456007108, 0.323516588703959, 0.113715955288933,
  0.077754635285046, 0.749577346163222, 0.172668018551732,
  0.064669199916328, 0.191998692046299, 0.743332108037373,
];

const M_SRGB_TO_XYZ: Mat3 = [
  0.4124564, 0.3575761, 0.1804375,
  0.2126729, 0.7151522, 0.0721750,
  0.0193339, 0.1191920, 0.9503041,
];
const D65_XYZ: readonly [number, number, number] = [0.95047, 1.0, 1.08883];

export const M_IDENTITY_3: Mat3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

export function gamutToRec709Matrix(idt: IdtName): Mat3 {
  switch (idt) {
    case 'apple-log':
      return M_REC2020_TO_REC709;
    case 'slog3':
      return M_SGAMUT3CINE_TO_REC709;
    case 'clog2':
    case 'clog3':
      return M_CGAMUT_TO_REC709;
    case 'vlog':
      return M_VGAMUT_TO_REC709;
    case 'logc3':
      return M_AWG3_TO_REC709;
    case 'logc4':
      return M_AWG4_TO_REC709;
    case 'redlog3g10':
      return M_RWG_TO_REC709;
    case 'davinci-intermediate':
      return M_DWG_TO_REC709;
    default:
      return M_IDENTITY_3;
  }
}

const LOGC4_A = (262144.0 - 16.0) / 117.45;
const LOGC4_B = (1023.0 - 95.0) / 1023.0;
const LOGC4_C = 95.0 / 1023.0;
const LOGC4_S = (7.0 * Math.LN2 * Math.pow(2.0, 7.0 - (14.0 * LOGC4_C) / LOGC4_B)) / (LOGC4_A * LOGC4_B);
const LOGC4_T = (Math.pow(2.0, (14.0 * (-LOGC4_C / LOGC4_B)) + 6.0) - 64.0) / LOGC4_A;

function mulMat3(
  m: Mat3,
  r: number,
  g: number,
  b: number,
  out: [number, number, number]
): void {
  out[0] = m[0] * r + m[1] * g + m[2] * b;
  out[1] = m[3] * r + m[4] * g + m[5] * b;
  out[2] = m[6] * r + m[7] * g + m[8] * b;
}

export function clamp01(v: number): number {
  return !(v > 0) ? 0 : v >= 1 ? 1 : v;
}

export function clamp(v: number, lo: number, hi: number): number {
  return !(v > lo) ? lo : v >= hi ? hi : v;
}

export function srgbToLinear(c: number): number {
  if (c <= 0.04045) return c <= 0 ? 0 : c / 12.92;
  return Math.pow((c + 0.055) / 1.055, 2.4);
}

export function linearToSrgb(c: number): number {
  if (c <= 0) return 0;
  if (c >= 1) return 1;
  if (c <= 0.0031308) return 12.92 * c;
  return 1.055 * Math.pow(c, 1 / 2.4) - 0.055;
}

function rec709ToLinearRaw(c: number): number {
  const alpha = 1.09929682680944;
  const cut = 0.0812428582986315;
  if (c < cut) return c / 4.5;
  return Math.pow((Math.max(c, cut) + (alpha - 1.0)) / alpha, 1.0 / 0.45);
}

export function linearToRec709(c: number): number {
  if (c <= 0) return 0;
  if (c >= 1) return 1;
  const alpha = 1.09929682680944;
  const beta = 0.018053968510807;
  if (c < beta) return c * 4.5;
  return alpha * Math.pow(c, 0.45) - (alpha - 1.0);
}

export function rec709ToLinear(c: number): number {
  return c <= 0 ? 0 : rec709ToLinearRaw(c);
}

function appleLogToLinearRaw(p: number): number {
  const r0 = -0.05641088;
  const rt = 0.01;
  const coeff = 47.28711236;
  const beta = 0.00964052;
  const gamma = 0.08550479;
  const delta = 0.69336945;
  const pt = coeff * (rt - r0) * (rt - r0);
  if (p >= pt) {
    return Math.pow(2.0, (p - delta) / gamma) - beta;
  }
  if (p > 0.0) {
    return Math.sqrt(Math.max(p, 0.0) / coeff) + r0;
  }
  return r0;
}

function linearToAppleLogRaw(r: number): number {
  const r0 = -0.05641088;
  const rt = 0.01;
  const coeff = 47.28711236;
  const beta = 0.00964052;
  const gamma = 0.08550479;
  const delta = 0.69336945;
  if (r >= rt) return gamma * Math.log2(Math.max(r + beta, 1e-12)) + delta;
  if (r >= r0) return coeff * (r - r0) * (r - r0);
  return 0.0;
}

export function appleLogToLinear(c: number): number {
  return Math.max(0, appleLogToLinearRaw(c));
}

function slog3ToLinearRaw(c: number): number {
  const t = c * 1023.0;
  const cut = 171.2102946929;
  if (t >= cut) {
    return Math.pow(10.0, (t - 420.0) / 261.5) * 0.19 - 0.01;
  }
  return ((t - 95.0) * 0.01125) / (cut - 95.0);
}

function linearToSlog3Raw(x: number): number {
  const cutCv = 171.2102946929;
  if (x >= 0.01125) {
    return (420.0 + Math.log10(Math.max((x + 0.01) / 0.19, 1e-12)) * 261.5) / 1023.0;
  }
  return ((x * (cutCv - 95.0)) / 0.01125 + 95.0) / 1023.0;
}

export function slog3ToLinear(c: number): number {
  return Math.max(0, slog3ToLinearRaw(c));
}

function vlogToLinearRaw(c: number): number {
  if (c >= 0.181) {
    return Math.pow(10.0, (c - 0.598206) / 0.241514) - 0.00873;
  }
  return (c - 0.125) / 5.6;
}

function linearToVlogRaw(x: number): number {
  if (x < 0.01) return 5.6 * x + 0.125;
  return 0.241514 * Math.log10(Math.max(x + 0.00873, 1e-12)) + 0.598206;
}

export function vlogToLinear(c: number): number {
  return Math.max(0, vlogToLinearRaw(c));
}

function clog2ToLinearRaw(y: number, reflection = true): number {
  const lin =
    y < 0.092864125
      ? -(Math.pow(10.0, (0.092864125 - y) / 0.24136077) - 1.0) / 87.09937546
      : (Math.pow(10.0, (y - 0.092864125) / 0.24136077) - 1.0) / 87.09937546;
  return reflection ? lin * 0.9 : lin;
}

function linearToClog2Raw(x: number, reflection = true): number {
  const v = reflection ? x / 0.9 : x;
  if (v < 0.0) {
    return -(0.24136077 * Math.log10(Math.max(-v * 87.09937546 + 1.0, 1e-12)) - 0.092864125);
  }
  return 0.24136077 * Math.log10(Math.max(v * 87.09937546 + 1.0, 1e-12)) + 0.092864125;
}

export function clog2ToLinear(c: number): number {
  return Math.max(0, clog2ToLinearRaw(c, true));
}

function clog3ToLinearRaw(y: number, reflection = true): number {
  let lin: number;
  if (y >= 0.15277891) {
    lin = (Math.pow(10.0, (y - 0.12240537) / 0.36726845) - 1.0) / 14.98325;
  } else if (y <= 0.097465473) {
    lin = -(Math.pow(10.0, (0.12783901 - y) / 0.36726845) - 1.0) / 14.98325;
  } else {
    lin = (y - 0.12512219) / 1.9754798;
  }
  return reflection ? lin * 0.9 : lin;
}

function linearToClog3Raw(x: number, reflection = true): number {
  const v = reflection ? x / 0.9 : x;
  if (v > 0.014) {
    return 0.36726845 * Math.log10(Math.max(v * 14.98325 + 1.0, 1e-12)) + 0.12240537;
  }
  if (v < -0.014) {
    return -0.36726845 * Math.log10(Math.max(-v * 14.98325 + 1.0, 1e-12)) + 0.12783901;
  }
  return 1.9754798 * v + 0.12512219;
}

export function clog3ToLinear(c: number): number {
  return Math.max(0, clog3ToLinearRaw(c, true));
}

function logc3ToLinearRaw(t: number): number {
  const cut = 0.010591;
  const a = 5.555556;
  const b = 0.052272;
  const c = 0.24719;
  const d = 0.385537;
  const e = 5.367655;
  const f = 0.092809;
  const tCut = e * cut + f;
  if (t > tCut) return (Math.pow(10.0, (t - d) / c) - b) / a;
  return (t - f) / e;
}

function linearToLogc3Raw(x: number): number {
  const cut = 0.010591;
  const a = 5.555556;
  const b = 0.052272;
  const c = 0.24719;
  const d = 0.385537;
  const e = 5.367655;
  const f = 0.092809;
  if (x > cut) return c * Math.log10(Math.max(a * x + b, 1e-12)) + d;
  return e * x + f;
}

export function logc3ToLinear(c: number): number {
  return Math.max(0, logc3ToLinearRaw(c));
}

function logc4ToLinearRaw(ep: number): number {
  if (ep >= 0.0) {
    return (Math.pow(2.0, 14.0 * ((ep - LOGC4_C) / LOGC4_B) + 6.0) - 64.0) / LOGC4_A;
  }
  return ep * LOGC4_S + LOGC4_T;
}

function linearToLogc4Raw(eScene: number): number {
  if (eScene >= LOGC4_T) {
    return ((Math.log2(Math.max(LOGC4_A * eScene + 64.0, 1e-12)) - 6.0) / 14.0) * LOGC4_B + LOGC4_C;
  }
  return (eScene - LOGC4_T) / LOGC4_S;
}

export function logc4ToLinear(c: number): number {
  return Math.max(0, logc4ToLinearRaw(c));
}

function redlog3g10ToLinearRaw(y: number): number {
  const a = 0.224282;
  const b = 155.975327;
  const c = 0.01;
  const g = 15.1927;
  if (y < 0.0) return y / g - c;
  return (Math.pow(10.0, y / a) - 1.0) / b - c;
}

function linearToRedlog3g10Raw(x: number): number {
  const a = 0.224282;
  const b = 155.975327;
  const g = 15.1927;
  const v = x + 0.01;
  if (v < 0.0) return v * g;
  return a * Math.log10(Math.max(v * b + 1.0, 1e-12));
}

export function redlog3g10ToLinear(c: number): number {
  return Math.max(0, redlog3g10ToLinearRaw(c));
}

function davinciIntermediateToLinearRaw(v: number): number {
  const diA = 0.0075;
  const diB = 7.0;
  const diC = 0.07329248;
  const diM = 10.44426855;
  const diLogCut = 0.02740668;
  if (v <= diLogCut) return v / diM;
  return Math.pow(2.0, v / diC - diB) - diA;
}

function linearToDavinciIntermediateRaw(lin: number): number {
  const diA = 0.0075;
  const diB = 7.0;
  const diC = 0.07329248;
  const diM = 10.44426855;
  const diLinCut = 0.00262409;
  if (lin <= diLinCut) return lin * diM;
  return diC * (Math.log2(Math.max(lin + diA, 1e-12)) + diB);
}

export function davinciIntermediateToLinear(c: number): number {
  return Math.max(0, davinciIntermediateToLinearRaw(c));
}

export function highlightShoulder(x: number, knee = 0.92): number {
  if (x <= 0) return 0;
  if (x <= knee) return x;
  const head = 1.0 - knee;
  const over = x - knee;
  return knee + (head * over) / (head + over);
}

export function rec709ToWorkingSrgb(v: number): number {
  return clamp01(linearToSrgb(clamp01(rec709ToLinearRaw(clamp01(v)))));
}

export function idtChannelRaw(c: number, idt: IdtName | 'srgb-ref'): number {
  const v = clamp01(c);
  switch (idt) {
    case 'srgb':
    case 'srgb-ref':
      return srgbToLinear(v);
    case 'rec709':
      return srgbToLinear(rec709ToWorkingSrgb(v));
    case 'apple-log':
      return appleLogToLinearRaw(v);
    case 'slog3':
      return slog3ToLinearRaw(v);
    case 'clog2':
      return clog2ToLinearRaw(v, true);
    case 'clog3':
      return clog3ToLinearRaw(v, true);
    case 'vlog':
      return vlogToLinearRaw(v);
    case 'logc3':
      return logc3ToLinearRaw(v);
    case 'logc4':
      return logc4ToLinearRaw(v);
    case 'redlog3g10':
      return redlog3g10ToLinearRaw(v);
    case 'davinci-intermediate':
      return davinciIntermediateToLinearRaw(v);
  }
}

export function idtChannelToLinear(c: number, idt: IdtName): number {
  switch (idt) {
    case 'srgb':
      return srgbToLinear(c);
    case 'rec709':
      return rec709ToLinear(c);
    case 'apple-log':
      return appleLogToLinear(c);
    case 'slog3':
      return slog3ToLinear(c);
    case 'clog2':
      return clog2ToLinear(c);
    case 'clog3':
      return clog3ToLinear(c);
    case 'vlog':
      return vlogToLinear(c);
    case 'logc3':
      return logc3ToLinear(c);
    case 'logc4':
      return logc4ToLinear(c);
    case 'redlog3g10':
      return redlog3g10ToLinear(c);
    case 'davinci-intermediate':
      return davinciIntermediateToLinear(c);
  }
}

export function idtRgbToLinear(
  r: number,
  g: number,
  b: number,
  idt: IdtName,
  out: [number, number, number]
): void {
  out[0] = idtChannelToLinear(r, idt);
  out[1] = idtChannelToLinear(g, idt);
  out[2] = idtChannelToLinear(b, idt);
}

/** Decode encoded camera/display RGB into unclipped Rec.709 scene-linear light (18% gray = 0.18). */
export function decodeSceneLinear(
  r: number,
  g: number,
  b: number,
  space: IdtName,
  out: [number, number, number]
): void {
  switch (space) {
    case 'srgb':
      out[0] = srgbToLinear(clamp01(r));
      out[1] = srgbToLinear(clamp01(g));
      out[2] = srgbToLinear(clamp01(b));
      return;
    case 'rec709':
      out[0] = rec709ToLinearRaw(clamp01(r));
      out[1] = rec709ToLinearRaw(clamp01(g));
      out[2] = rec709ToLinearRaw(clamp01(b));
      return;
    case 'apple-log':
      mulMat3(M_REC2020_TO_REC709, appleLogToLinearRaw(r), appleLogToLinearRaw(g), appleLogToLinearRaw(b), out);
      return;
    case 'slog3':
      mulMat3(M_SGAMUT3CINE_TO_REC709, slog3ToLinearRaw(r), slog3ToLinearRaw(g), slog3ToLinearRaw(b), out);
      return;
    case 'clog2':
      mulMat3(M_CGAMUT_TO_REC709, clog2ToLinearRaw(r, true), clog2ToLinearRaw(g, true), clog2ToLinearRaw(b, true), out);
      return;
    case 'clog3':
      mulMat3(M_CGAMUT_TO_REC709, clog3ToLinearRaw(r, true), clog3ToLinearRaw(g, true), clog3ToLinearRaw(b, true), out);
      return;
    case 'vlog':
      mulMat3(M_VGAMUT_TO_REC709, vlogToLinearRaw(r), vlogToLinearRaw(g), vlogToLinearRaw(b), out);
      return;
    case 'logc3':
      mulMat3(M_AWG3_TO_REC709, logc3ToLinearRaw(r), logc3ToLinearRaw(g), logc3ToLinearRaw(b), out);
      return;
    case 'logc4':
      mulMat3(M_AWG4_TO_REC709, logc4ToLinearRaw(r), logc4ToLinearRaw(g), logc4ToLinearRaw(b), out);
      return;
    case 'redlog3g10':
      mulMat3(M_RWG_TO_REC709, redlog3g10ToLinearRaw(r), redlog3g10ToLinearRaw(g), redlog3g10ToLinearRaw(b), out);
      return;
    case 'davinci-intermediate':
      mulMat3(
        M_DWG_TO_REC709,
        davinciIntermediateToLinearRaw(r),
        davinciIntermediateToLinearRaw(g),
        davinciIntermediateToLinearRaw(b),
        out
      );
      return;
  }
}

/** Encode Rec.709 scene-linear RGB into target display or camera log space. */
export function encodeSceneLinear(
  r: number,
  g: number,
  b: number,
  space: IdtName,
  highlightRolloff: boolean,
  out: [number, number, number]
): void {
  if (space === 'srgb') {
    const dr = highlightRolloff ? highlightShoulder(r) : clamp01(r);
    const dg = highlightRolloff ? highlightShoulder(g) : clamp01(g);
    const db = highlightRolloff ? highlightShoulder(b) : clamp01(b);
    out[0] = clamp01(linearToSrgb(dr));
    out[1] = clamp01(linearToSrgb(dg));
    out[2] = clamp01(linearToSrgb(db));
    return;
  }
  if (space === 'rec709') {
    const dr = highlightRolloff ? highlightShoulder(r) : clamp01(r);
    const dg = highlightRolloff ? highlightShoulder(g) : clamp01(g);
    const db = highlightRolloff ? highlightShoulder(b) : clamp01(b);
    out[0] = clamp01(linearToRec709(dr));
    out[1] = clamp01(linearToRec709(dg));
    out[2] = clamp01(linearToRec709(db));
    return;
  }

  let m: Mat3;
  let enc: (v: number) => number;
  switch (space) {
    case 'apple-log':
      m = M_REC709_TO_REC2020;
      enc = linearToAppleLogRaw;
      break;
    case 'slog3':
      m = M_REC709_TO_SGAMUT3CINE;
      enc = linearToSlog3Raw;
      break;
    case 'clog2':
      m = M_REC709_TO_CGAMUT;
      enc = (v) => linearToClog2Raw(v, true);
      break;
    case 'clog3':
      m = M_REC709_TO_CGAMUT;
      enc = (v) => linearToClog3Raw(v, true);
      break;
    case 'vlog':
      m = M_REC709_TO_VGAMUT;
      enc = linearToVlogRaw;
      break;
    case 'logc3':
      m = M_REC709_TO_AWG3;
      enc = linearToLogc3Raw;
      break;
    case 'logc4':
      m = M_REC709_TO_AWG4;
      enc = linearToLogc4Raw;
      break;
    case 'redlog3g10':
      m = M_REC709_TO_RWG;
      enc = linearToRedlog3g10Raw;
      break;
    case 'davinci-intermediate':
      m = M_REC709_TO_DWG;
      enc = linearToDavinciIntermediateRaw;
      break;
  }
  const cr = m[0] * r + m[1] * g + m[2] * b;
  const cg = m[3] * r + m[4] * g + m[5] * b;
  const cb = m[6] * r + m[7] * g + m[8] * b;
  out[0] = clamp01(enc(cr));
  out[1] = clamp01(enc(cg));
  out[2] = clamp01(enc(cb));
}

function toneMapSceneToDisplay(v: number): number {
  const x = v > 0 ? v : 0;
  const mapped = (x * (1.0 + 0.12 * x)) / (x * (0.85 + 0.12 * x) + 0.95);
  return clamp01(mapped);
}

/** Convert encoded image RGB from the specified IDT into working sRGB [0, 1]. */
export function applyIdtSrgb(
  r: number,
  g: number,
  b: number,
  idt: IdtName,
  out: [number, number, number]
): void {
  if (idt === 'srgb') {
    out[0] = clamp01(r);
    out[1] = clamp01(g);
    out[2] = clamp01(b);
    return;
  }
  if (idt === 'rec709') {
    out[0] = clamp01(linearToSrgb(clamp01(rec709ToLinearRaw(r))));
    out[1] = clamp01(linearToSrgb(clamp01(rec709ToLinearRaw(g))));
    out[2] = clamp01(linearToSrgb(clamp01(rec709ToLinearRaw(b))));
    return;
  }

  let lr: number;
  let lg: number;
  let lb: number;
  let m: Mat3;
  switch (idt) {
    case 'apple-log':
      lr = appleLogToLinearRaw(r);
      lg = appleLogToLinearRaw(g);
      lb = appleLogToLinearRaw(b);
      m = M_REC2020_TO_REC709;
      break;
    case 'slog3':
      lr = slog3ToLinearRaw(r);
      lg = slog3ToLinearRaw(g);
      lb = slog3ToLinearRaw(b);
      m = M_SGAMUT3CINE_TO_REC709;
      break;
    case 'clog2':
      lr = clog2ToLinearRaw(r, true);
      lg = clog2ToLinearRaw(g, true);
      lb = clog2ToLinearRaw(b, true);
      m = M_CGAMUT_TO_REC709;
      break;
    case 'clog3':
      lr = clog3ToLinearRaw(r, true);
      lg = clog3ToLinearRaw(g, true);
      lb = clog3ToLinearRaw(b, true);
      m = M_CGAMUT_TO_REC709;
      break;
    case 'vlog':
      lr = vlogToLinearRaw(r);
      lg = vlogToLinearRaw(g);
      lb = vlogToLinearRaw(b);
      m = M_VGAMUT_TO_REC709;
      break;
    case 'logc3':
      lr = logc3ToLinearRaw(r);
      lg = logc3ToLinearRaw(g);
      lb = logc3ToLinearRaw(b);
      m = M_AWG3_TO_REC709;
      break;
    case 'logc4':
      lr = logc4ToLinearRaw(r);
      lg = logc4ToLinearRaw(g);
      lb = logc4ToLinearRaw(b);
      m = M_AWG4_TO_REC709;
      break;
    case 'redlog3g10':
      lr = redlog3g10ToLinearRaw(r);
      lg = redlog3g10ToLinearRaw(g);
      lb = redlog3g10ToLinearRaw(b);
      m = M_RWG_TO_REC709;
      break;
    case 'davinci-intermediate':
      lr = davinciIntermediateToLinearRaw(r);
      lg = davinciIntermediateToLinearRaw(g);
      lb = davinciIntermediateToLinearRaw(b);
      m = M_DWG_TO_REC709;
      break;
  }

  const r709 = m[0] * lr + m[1] * lg + m[2] * lb;
  const g709 = m[3] * lr + m[4] * lg + m[5] * lb;
  const b709 = m[6] * lr + m[7] * lg + m[8] * lb;

  out[0] = clamp01(linearToSrgb(toneMapSceneToDisplay(r709)));
  out[1] = clamp01(linearToSrgb(toneMapSceneToDisplay(g709)));
  out[2] = clamp01(linearToSrgb(toneMapSceneToDisplay(b709)));
}

export function linearRgbToOklab(
  r: number,
  g: number,
  b: number,
  out: [number, number, number]
): void {
  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);

  out[0] = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_;
  out[1] = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_;
  out[2] = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_;
}

export function oklabToLinearRgb(
  L: number,
  a: number,
  b: number,
  out: [number, number, number]
): void {
  const l_ = 0.9999999984505196 * L + 0.3963377921737678 * a + 0.21580375806075877 * b;
  const m_ = 1.0000000088817607 * L - 0.10556134232365633 * a - 0.0638541747717059 * b;
  const s_ = 1.0000000546724108 * L - 0.08948418209496574 * a - 1.2914855378640917 * b;

  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;

  out[0] = 4.076741661347994 * l - 3.3077115904081933 * m + 0.23096992872942793 * s;
  out[1] = -1.2684380040921763 * l + 2.6097574006633715 * m - 0.3413193963102196 * s;
  out[2] = -0.004196086541837074 * l - 0.7034186144594495 * m + 1.7076147009309446 * s;
}

export function linearRgbToXyz(
  r: number,
  g: number,
  b: number,
  out: [number, number, number]
): void {
  mulMat3(M_SRGB_TO_XYZ, r, g, b, out);
}

export function linearRgbToXy(
  r: number,
  g: number,
  b: number
): [number, number] {
  const x = M_SRGB_TO_XYZ[0] * r + M_SRGB_TO_XYZ[1] * g + M_SRGB_TO_XYZ[2] * b;
  const y = M_SRGB_TO_XYZ[3] * r + M_SRGB_TO_XYZ[4] * g + M_SRGB_TO_XYZ[5] * b;
  const z = M_SRGB_TO_XYZ[6] * r + M_SRGB_TO_XYZ[7] * g + M_SRGB_TO_XYZ[8] * b;
  const s = x + y + z;
  if (!(s > 1e-12)) return [0.3127, 0.329];
  return [x / s, y / s];
}

export function linearRgbToLab(
  r: number,
  g: number,
  b: number,
  out: [number, number, number]
): void {
  const x = Math.max(0, M_SRGB_TO_XYZ[0] * r + M_SRGB_TO_XYZ[1] * g + M_SRGB_TO_XYZ[2] * b) / D65_XYZ[0];
  const y = Math.max(0, M_SRGB_TO_XYZ[3] * r + M_SRGB_TO_XYZ[4] * g + M_SRGB_TO_XYZ[5] * b) / D65_XYZ[1];
  const z = Math.max(0, M_SRGB_TO_XYZ[6] * r + M_SRGB_TO_XYZ[7] * g + M_SRGB_TO_XYZ[8] * b) / D65_XYZ[2];
  const eps = (6 / 29) ** 3;
  const kappaDiv = 1 / (3 * (6 / 29) ** 2);
  const fx = x > eps ? Math.cbrt(x) : kappaDiv * x + 4 / 29;
  const fy = y > eps ? Math.cbrt(y) : kappaDiv * y + 4 / 29;
  const fz = z > eps ? Math.cbrt(z) : kappaDiv * z + 4 / 29;
  out[0] = 116 * fy - 16;
  out[1] = 500 * (fx - fy);
  out[2] = 200 * (fy - fz);
}

/** Exact Sharma, Wu & Dalal (2005) CIEDE2000 color difference. */
export function ciede2000(
  lab1: readonly [number, number, number],
  lab2: readonly [number, number, number]
): number {
  const [l1, a1, b1] = lab1;
  const [l2, a2, b2] = lab2;
  const c1 = Math.hypot(a1, b1);
  const c2 = Math.hypot(a2, b2);
  const cBar = 0.5 * (c1 + c2);
  const cBar7 = Math.pow(cBar, 7);
  const pow25_7 = Math.pow(25, 7);
  const g = 0.5 * (1 - Math.sqrt(cBar7 / (cBar7 + pow25_7)));

  const a1p = (1 + g) * a1;
  const a2p = (1 + g) * a2;
  const c1p = Math.hypot(a1p, b1);
  const c2p = Math.hypot(a2p, b2);

  const deg = 180 / Math.PI;
  const rad = Math.PI / 180;
  const h1p = b1 === 0 && a1p === 0 ? 0 : ((Math.atan2(b1, a1p) * deg) % 360 + 360) % 360;
  const h2p = b2 === 0 && a2p === 0 ? 0 : ((Math.atan2(b2, a2p) * deg) % 360 + 360) % 360;

  const dlp = l2 - l1;
  const dcp = c2p - c1p;
  const prodCp = c1p * c2p;
  const hDiff = h2p - h1p;
  let dhp = 0;
  if (prodCp !== 0) {
    if (Math.abs(hDiff) <= 180) dhp = hDiff;
    else if (hDiff > 180) dhp = hDiff - 360;
    else dhp = hDiff + 360;
  }
  const dHp = 2 * Math.sqrt(prodCp) * Math.sin(0.5 * dhp * rad);

  const lBarP = 0.5 * (l1 + l2);
  const cBarP = 0.5 * (c1p + c2p);
  const hSum = h1p + h2p;
  let hBarP: number;
  if (prodCp === 0) hBarP = hSum;
  else if (Math.abs(h1p - h2p) <= 180) hBarP = 0.5 * hSum;
  else if (hSum < 360) hBarP = 0.5 * (hSum + 360);
  else hBarP = 0.5 * (hSum - 360);

  const t =
    1 -
    0.17 * Math.cos((hBarP - 30) * rad) +
    0.24 * Math.cos(2 * hBarP * rad) +
    0.32 * Math.cos((3 * hBarP + 6) * rad) -
    0.2 * Math.cos((4 * hBarP - 63) * rad);
  const dTheta = 30 * Math.exp(-Math.pow((hBarP - 275) / 25, 2));
  const cBarP7 = Math.pow(cBarP, 7);
  const rC = 2 * Math.sqrt(cBarP7 / (cBarP7 + pow25_7));

  const lDeltaSq = (lBarP - 50) * (lBarP - 50);
  const sL = 1 + (0.015 * lDeltaSq) / Math.sqrt(20 + lDeltaSq);
  const sC = 1 + 0.045 * cBarP;
  const sH = 1 + 0.015 * cBarP * t;
  const rT = -Math.sin(2 * dTheta * rad) * rC;

  const termL = dlp / sL;
  const termC = dcp / sC;
  const termH = dHp / sH;
  return Math.sqrt(termL * termL + termC * termC + termH * termH + rT * termC * termH);
}
