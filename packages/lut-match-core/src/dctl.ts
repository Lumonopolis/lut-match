import type { ChartMatchModel, IdtName } from './types.js';

const LOGC4_A = (262144.0 - 16.0) / 117.45;
const LOGC4_B = (1023.0 - 95.0) / 1023.0;
const LOGC4_C = 95.0 / 1023.0;
const LOGC4_S = (7.0 * Math.LN2 * Math.pow(2.0, 7.0 - (14.0 * LOGC4_C) / LOGC4_B)) / (LOGC4_A * LOGC4_B);
const LOGC4_T = (Math.pow(2.0, (14.0 * (-LOGC4_C / LOGC4_B)) + 6.0) - 64.0) / LOGC4_A;

const DISPLAY_SPACES = new Set<IdtName>(['srgb', 'rec709']);

const TO_709: Partial<Record<IdtName, readonly number[]>> = {
  'apple-log': [
    1.6604910021084343, -0.5876411387885495, -0.07284986331988486,
    -0.1245504745215906, 1.13289989712596, -0.00834942260436947,
    -0.01815076335490522, -0.10057889800800743, 1.118729661362913,
  ],
  slog3: [
    1.6269474097290801, -0.5401385388696353, -0.0868088708594452,
    -0.17851552711487662, 1.4179409274640795, -0.23942540034920257,
    -0.04443611500929753, -0.1959199661720156, 1.240356081181313,
  ],
  clog2: [
    1.9238612958985506, -0.7987606632484301, -0.12510063265012045,
    -0.2043108482009208, 1.4958985097509383, -0.29158766155001764,
    -0.02368502097034144, -0.4201270110302702, 1.4438120320006116,
  ],
  clog3: [
    1.9238612958985506, -0.7987606632484301, -0.12510063265012045,
    -0.2043108482009208, 1.4958985097509383, -0.29158766155001764,
    -0.02368502097034144, -0.4201270110302702, 1.4438120320006116,
  ],
  vlog: [
    1.806576, -0.695697, -0.110879,
    -0.17009, 1.305955, -0.135865,
    -0.025206, -0.154468, 1.179674,
  ],
  logc3: [
    1.617523436306806, -0.537286622188294, -0.080236814118513,
    -0.070572740897816, 1.334613062330328, -0.264040321432512,
    -0.021101728042794, -0.226953875218267, 1.24805560326106,
  ],
  logc4: [
    1.893123442652711, -0.780881503616921, -0.112241939035791,
    -0.205700358252366, 1.340257489383753, -0.134557131131387,
    -0.012705742927271, -0.152184875796208, 1.16489061872348,
  ],
  redlog3g10: [
    1.981976017956458, -0.90043183664046, -0.081544181315998,
    -0.178143182055047, 1.500468357916207, -0.32232517586116,
    -0.101795965969339, -0.535263459211822, 1.637059425181162,
  ],
  'davinci-intermediate': [
    1.898614899305906, -0.792176183404043, -0.106438715901862,
    -0.16894878647616, 1.488975754118116, -0.320026967641956,
    -0.121539160604319, -0.315675853052243, 1.437215013656562,
  ],
};

const FROM_709: Partial<Record<IdtName, readonly number[]>> = {
  'apple-log': [
    0.627403895934699, 0.329283038377884, 0.043313065687417,
    0.069097289358232, 0.919540395075459, 0.011362315566309,
    0.01639143887515, 0.088013307877226, 0.895595253247624,
  ],
  slog3: [
    0.645679477609992, 0.259114546999715, 0.095205975390293,
    0.08752999151186, 0.759699562554071, 0.152770445934069,
    0.036957419887524, 0.129280904766338, 0.833761675346138,
  ],
  clog2: [
    0.556157482611243, 0.329174608082814, 0.114667909305943,
    0.082413253211111, 0.757469786463508, 0.160116960325381,
    0.033104472271986, 0.225811960007172, 0.741083567720842,
  ],
  clog3: [
    0.556157482611243, 0.329174608082814, 0.114667909305943,
    0.082413253211111, 0.757469786463508, 0.160116960325381,
    0.033104472271986, 0.225811960007172, 0.741083567720842,
  ],
  vlog: [
    0.585196050438426, 0.322641503990788, 0.092162445570785,
    0.078588423324875, 0.819627144853031, 0.101784431822093,
    0.022794304376885, 0.114216866321331, 0.862988829301784,
  ],
  logc3: [
    0.631321022531138, 0.270800727264451, 0.097878250204412,
    0.036819933744601, 0.793036966026277, 0.170143100229122,
    0.017369731859, 0.148789184909963, 0.833841083231037,
  ],
  logc4: [
    0.565836540478155, 0.340330998732615, 0.09383246078923,
    0.088625636863756, 0.809346841802674, 0.10202752133357,
    0.017750040070973, 0.109447620855238, 0.872802339073788,
  ],
  redlog3g10: [
    0.541946184162896, 0.360148159874302, 0.097905655962802,
    0.076989329875109, 0.767968312293324, 0.155042357831567,
    0.058872334668575, 0.273494656542555, 0.66763300878887,
  ],
  'davinci-intermediate': [
    0.562767456007108, 0.323516588703959, 0.113715955288933,
    0.077754635285046, 0.749577346163222, 0.172668018551732,
    0.064669199916328, 0.191998692046299, 0.743332108037373,
  ],
};

function f(v: number): string {
  if (!Number.isFinite(v)) {
    throw new Error(`Refusing to emit non-finite float in DCTL: ${String(v)}`);
  }
  return `${v.toFixed(8)}f`;
}

function emitDecodeCh(space: IdtName): string {
  switch (space) {
    case 'srgb':
      return (
        '__DEVICE__ inline float lm_decode_ch(float x) {\n' +
        '  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n' +
        '  if (c <= 0.04045f) return c / 12.92f;\n' +
        '  return _powf((c + 0.055f) / 1.055f, 2.4f);\n' +
        '}'
      );
    case 'rec709':
      return (
        '__DEVICE__ inline float lm_decode_ch(float x) {\n' +
        '  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n' +
        '  if (c < 0.08124286f) return c / 4.5f;\n' +
        '  return _powf((c + 0.09929683f) / 1.09929683f, 2.22222222f);\n' +
        '}'
      );
    case 'apple-log':
      return (
        '__DEVICE__ inline float lm_decode_ch(float p) {\n' +
        '  float pc = _fmaxf(-2.0f, _fminf(2.0f, p));\n' +
        '  const float r0 = -0.05641088f;\n' +
        '  const float c = 47.28711236f;\n' +
        '  const float pt = 0.20855532f;\n' +
        '  if (pc >= pt) return _exp2f((pc - 0.69336945f) / 0.08550479f) - 0.00964052f;\n' +
        '  if (pc > 0.0f) return _sqrtf(pc / c) + r0;\n' +
        '  return r0;\n' +
        '}'
      );
    case 'slog3':
      return (
        '__DEVICE__ inline float lm_decode_ch(float x) {\n' +
        '  float t = _fmaxf(-2.0f, _fminf(2.0f, x)) * 1023.0f;\n' +
        '  if (t >= 171.21029469f) return _powf(10.0f, (t - 420.0f) / 261.5f) * 0.19f - 0.01f;\n' +
        '  return (t - 95.0f) * 0.01125f / (171.21029469f - 95.0f);\n' +
        '}'
      );
    case 'clog2':
      return (
        '__DEVICE__ inline float lm_decode_ch(float y) {\n' +
        '  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n' +
        '  float lin;\n' +
        '  if (yc < 0.09286413f) lin = -(_powf(10.0f, (0.09286413f - yc) / 0.24136077f) - 1.0f) / 87.09937546f;\n' +
        '  else lin = (_powf(10.0f, (yc - 0.09286413f) / 0.24136077f) - 1.0f) / 87.09937546f;\n' +
        '  return lin * 0.9f;\n' +
        '}'
      );
    case 'clog3':
      return (
        '__DEVICE__ inline float lm_decode_ch(float y) {\n' +
        '  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n' +
        '  float lin;\n' +
        '  if (yc >= 0.15277891f) lin = (_powf(10.0f, (yc - 0.12240537f) / 0.36726845f) - 1.0f) / 14.98325f;\n' +
        '  else if (yc <= 0.09746547f) lin = -(_powf(10.0f, (0.12783901f - yc) / 0.36726845f) - 1.0f) / 14.98325f;\n' +
        '  else lin = (yc - 0.12512219f) / 1.9754798f;\n' +
        '  return lin * 0.9f;\n' +
        '}'
      );
    case 'vlog':
      return (
        '__DEVICE__ inline float lm_decode_ch(float x) {\n' +
        '  float xc = _fmaxf(-2.0f, _fminf(2.0f, x));\n' +
        '  if (xc >= 0.181f) return _powf(10.0f, (xc - 0.598206f) / 0.241514f) - 0.00873f;\n' +
        '  return (xc - 0.125f) / 5.6f;\n' +
        '}'
      );
    case 'logc3':
      return (
        '__DEVICE__ inline float lm_decode_ch(float t) {\n' +
        '  float tc = _fmaxf(-2.0f, _fminf(2.0f, t));\n' +
        '  if (tc > 0.14965828f) return (_powf(10.0f, (tc - 0.385537f) / 0.247190f) - 0.052272f) / 5.555556f;\n' +
        '  return (tc - 0.092809f) / 5.367655f;\n' +
        '}'
      );
    case 'logc4':
      return (
        '__DEVICE__ inline float lm_decode_ch(float ep) {\n' +
        '  float ec = _fmaxf(-2.0f, _fminf(2.0f, ep));\n' +
        `  const float a = ${f(LOGC4_A)};\n` +
        `  const float b = ${f(LOGC4_B)};\n` +
        `  const float c = ${f(LOGC4_C)};\n` +
        `  const float s = ${f(LOGC4_S)};\n` +
        `  const float t = ${f(LOGC4_T)};\n` +
        '  if (ec >= 0.0f) return (_exp2f(14.0f * ((ec - c) / b) + 6.0f) - 64.0f) / a;\n' +
        '  return ec * s + t;\n' +
        '}'
      );
    case 'redlog3g10':
      return (
        '__DEVICE__ inline float lm_decode_ch(float y) {\n' +
        '  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n' +
        '  if (yc < 0.0f) return (yc / 15.1927f) - 0.01f;\n' +
        '  return (_powf(10.0f, yc / 0.224282f) - 1.0f) / 155.975327f - 0.01f;\n' +
        '}'
      );
    case 'davinci-intermediate':
      return (
        '__DEVICE__ inline float lm_decode_ch(float v) {\n' +
        '  float vc = _fmaxf(-2.0f, _fminf(2.0f, v));\n' +
        '  if (vc <= 0.02740668f) return vc / 10.44426855f;\n' +
        '  return _exp2f((vc / 0.07329248f) - 7.0f) - 0.0075f;\n' +
        '}'
      );
  }
}

function emitEncodeCh(space: IdtName): string {
  switch (space) {
    case 'srgb':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n' +
        '  if (c <= 0.0031308f) return c * 12.92f;\n' +
        '  return 1.055f * _powf(c, 1.0f / 2.4f) - 0.055f;\n' +
        '}'
      );
    case 'rec709':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n' +
        '  if (c < 0.01805397f) return c * 4.5f;\n' +
        '  return 1.09929683f * _powf(c, 0.45f) - 0.09929683f;\n' +
        '}'
      );
    case 'apple-log':
      return (
        '__DEVICE__ inline float lm_encode_ch(float r) {\n' +
        '  if (r >= 0.01f) return 0.08550479f * _log2f(_fmaxf(r + 0.00964052f, 1e-12f)) + 0.69336945f;\n' +
        '  if (r >= -0.05641088f) { float d = r + 0.05641088f; return 47.28711236f * d * d; }\n' +
        '  return 0.0f;\n' +
        '}'
      );
    case 'slog3':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  if (x >= 0.01125f) return (420.0f + _log10f(_fmaxf((x + 0.01f) / 0.19f, 1e-12f)) * 261.5f) / 1023.0f;\n' +
        '  return (x * (171.21029469f - 95.0f) / 0.01125f + 95.0f) / 1023.0f;\n' +
        '}'
      );
    case 'clog2':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  float v = x / 0.9f;\n' +
        '  if (v < 0.0f) return -(0.24136077f * _log10f(_fmaxf(-v * 87.09937546f + 1.0f, 1e-12f)) - 0.09286413f);\n' +
        '  return 0.24136077f * _log10f(_fmaxf(v * 87.09937546f + 1.0f, 1e-12f)) + 0.09286413f;\n' +
        '}'
      );
    case 'clog3':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  float v = x / 0.9f;\n' +
        '  if (v > 0.014f) return 0.36726845f * _log10f(_fmaxf(v * 14.98325f + 1.0f, 1e-12f)) + 0.12240537f;\n' +
        '  if (v < -0.014f) return -0.36726845f * _log10f(_fmaxf(-v * 14.98325f + 1.0f, 1e-12f)) + 0.12783901f;\n' +
        '  return 1.9754798f * v + 0.12512219f;\n' +
        '}'
      );
    case 'vlog':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  if (x < 0.01f) return 5.6f * x + 0.125f;\n' +
        '  return 0.241514f * _log10f(_fmaxf(x + 0.00873f, 1e-12f)) + 0.598206f;\n' +
        '}'
      );
    case 'logc3':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  if (x > 0.010591f) return 0.247190f * _log10f(_fmaxf(5.555556f * x + 0.052272f, 1e-12f)) + 0.385537f;\n' +
        '  return 5.367655f * x + 0.092809f;\n' +
        '}'
      );
    case 'logc4':
      return (
        '__DEVICE__ inline float lm_encode_ch(float e) {\n' +
        `  const float a = ${f(LOGC4_A)};\n` +
        `  const float b = ${f(LOGC4_B)};\n` +
        `  const float c = ${f(LOGC4_C)};\n` +
        `  const float s = ${f(LOGC4_S)};\n` +
        `  const float t = ${f(LOGC4_T)};\n` +
        '  if (e >= t) return (_log2f(_fmaxf(a * e + 64.0f, 1e-12f)) - 6.0f) / 14.0f * b + c;\n' +
        '  return (e - t) / s;\n' +
        '}'
      );
    case 'redlog3g10':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  float v = x + 0.01f;\n' +
        '  if (v < 0.0f) return v * 15.1927f;\n' +
        '  return 0.224282f * _log10f(_fmaxf(v * 155.975327f + 1.0f, 1e-12f));\n' +
        '}'
      );
    case 'davinci-intermediate':
      return (
        '__DEVICE__ inline float lm_encode_ch(float x) {\n' +
        '  if (x <= 0.00262409f) return x * 10.44426855f;\n' +
        '  return 0.07329248f * (_log2f(_fmaxf(x + 0.0075f, 1e-12f)) + 7.0f);\n' +
        '}'
      );
  }
}

function emitMat3(fnName: string, m: readonly number[]): string {
  return (
    `__DEVICE__ inline float3 ${fnName}(float3 v) {\n` +
    '  return make_float3(\n' +
    `    ${f(m[0]!)} * v.x + ${f(m[1]!)} * v.y + ${f(m[2]!)} * v.z,\n` +
    `    ${f(m[3]!)} * v.x + ${f(m[4]!)} * v.y + ${f(m[5]!)} * v.z,\n` +
    `    ${f(m[6]!)} * v.x + ${f(m[7]!)} * v.y + ${f(m[8]!)} * v.z\n` +
    '  );\n' +
    '}'
  );
}

export function serializeDctl(model: ChartMatchModel, title = 'lut-match Chart Calibration'): string {
  const safeTitle =
    (title || 'lut-match Chart Calibration')
      .replace(/[\x00-\x1f\x7f\u0085\u2028\u2029\\/*]+/g, ' ')
      .replace(/\s+/g, ' ')
      .trim() || 'lut-match Chart Calibration';
  const scalars = [
    model.strength,
    model.exposureEv,
    model.exposureGain,
    model.blackOffset,
    model.toneGamma,
    model.ccmDet,
    model.tetraMinDet,
    model.meanDe00Before,
    model.meanDe00After,
    model.maxDe00After,
    model.wbGains[0],
    model.wbGains[1],
    model.wbGains[2],
  ];
  for (const scalar of scalars) {
    if (!Number.isFinite(scalar)) {
      throw new Error(`Refusing to serialize DCTL with non-finite model parameter: ${String(scalar)}`);
    }
  }
  const srcMat = TO_709[model.srcIdt];
  const dstMat = FROM_709[model.dstSpace];
  const isDisplayOut = DISPLAY_SPACES.has(model.dstSpace);
  const hasTone = Math.abs(model.blackOffset) >= 1e-7 || Math.abs(model.toneGamma - 1) >= 1e-7;
  const stageDesc = model.useTetra ? 'Tone/WB -> 3x3 CCM -> 6-Vec Tetra' : 'Tone/WB -> 3x3 CCM';

  const evSign = model.exposureEv >= 0 ? '+' : '';
  const b0Sign = model.blackOffset >= 0 ? '+' : '';
  const lines: string[] = [
    `// ${safeTitle}`,
    '// Generated by lut-match v0.4 — Scene-Linear 24-Patch ColorChecker Calibration',
    `// Pipeline: ${model.srcIdt} -> Rec.709 scene-linear -> ${stageDesc} -> ${model.dstSpace}`,
    `// Target: ${model.target} | Mean dE00: ${model.meanDe00Before.toFixed(2)} -> ${model.meanDe00After.toFixed(2)} | Max dE00: ${model.maxDe00After.toFixed(2)}`,
    `// Exposure: ${evSign}${model.exposureEv.toFixed(3)} EV | WB Gains: (${model.wbGains[0].toFixed(4)}, ${model.wbGains[1].toFixed(4)}, ${model.wbGains[2].toFixed(4)}) | Tone: b0=${b0Sign}${model.blackOffset.toFixed(4)}, gamma=${model.toneGamma.toFixed(4)}`,
    `// CCM det: ${model.ccmDet.toFixed(4)} | Tetra min det: ${model.tetraMinDet.toFixed(4)} (bijective tetra; 0 folds)`,
    '',
    `DEFINE_UI_PARAMS(p_strength, Strength, DCTLUI_SLIDER_FLOAT, ${model.strength.toFixed(4)}, 0.0, 1.0, 0.01)`,
    'DEFINE_UI_PARAMS(p_exp_trim, Exposure Trim EV, DCTLUI_SLIDER_FLOAT, 0.0, -2.0, 2.0, 0.01)',
    'DEFINE_UI_PARAMS(p_wb_mix, WB Mix, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 1.0, 0.01)',
    'DEFINE_UI_PARAMS(p_ccm_mix, 3x3 CCM Mix, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 1.0, 0.01)',
  ];
  if (model.useTetra) {
    lines.push('DEFINE_UI_PARAMS(p_tetra_mix, 6-Vec Tetra Mix, DCTLUI_SLIDER_FLOAT, 1.0000, 0.0, 1.0, 0.01)');
  }
  if (isDisplayOut) {
    lines.push(
      `DEFINE_UI_PARAMS(p_rolloff, Highlight Shoulder, DCTLUI_CHECK_BOX, ${model.highlightRolloff ? 1 : 0})`
    );
  }

  lines.push(
    '',
    '__DEVICE__ inline float3 lm_lerp3(float3 a, float3 b, float t) {',
    '  return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);',
    '}',
    '',
    emitDecodeCh(model.srcIdt),
    '',
    emitEncodeCh(model.dstSpace),
    ''
  );

  if (hasTone) {
    lines.push(
      '__DEVICE__ inline float lm_tone_flare(float x) {',
      `  const float b0 = ${f(model.blackOffset)};`,
      `  const float gm = ${f(model.toneGamma)};`,
      '  const float knee = 0.003f;',
      '  const float pivot = 0.18f;',
      '  float u = x - b0;',
      '  if (u >= knee) return pivot * _powf(u / pivot, gm);',
      '  float kval = pivot * _powf(knee / pivot, gm);',
      '  float kslope = gm * _powf(knee / pivot, gm - 1.0f);',
      '  return kval + kslope * (u - knee);',
      '}',
      ''
    );
  }

  if (srcMat) {
    lines.push(emitMat3('lm_src_gamut_to_709', srcMat), '');
  }
  if (dstMat) {
    lines.push(emitMat3('lm_709_to_dst_gamut', dstMat), '');
  }
  if (isDisplayOut) {
    lines.push(
      '__DEVICE__ inline float lm_shoulder(float x) {',
      '  if (x <= 0.0f) return 0.0f;',
      '  if (x <= 0.92f) return x;',
      '  float over = x - 0.92f;',
      '  return 0.92f + (0.08f * over) / (0.08f + over);',
      '}',
      ''
    );
  }

  lines.push(emitMat3('lm_ccm_3x3', model.ccm), '');
  if (model.useTetra) {
    const tc = model.tetraCorners;
    lines.push(
      '__DEVICE__ inline float3 lm_tetra_6vec(float3 v, float mix_t) {',
      `  float3 red = lm_lerp3(make_float3(1.0f, 0.0f, 0.0f), make_float3(${f(tc[0][0])}, ${f(tc[0][1])}, ${f(tc[0][2])}), mix_t);`,
      `  float3 grn = lm_lerp3(make_float3(0.0f, 1.0f, 0.0f), make_float3(${f(tc[1][0])}, ${f(tc[1][1])}, ${f(tc[1][2])}), mix_t);`,
      `  float3 blu = lm_lerp3(make_float3(0.0f, 0.0f, 1.0f), make_float3(${f(tc[2][0])}, ${f(tc[2][1])}, ${f(tc[2][2])}), mix_t);`,
      `  float3 cyn = lm_lerp3(make_float3(0.0f, 1.0f, 1.0f), make_float3(${f(tc[3][0])}, ${f(tc[3][1])}, ${f(tc[3][2])}), mix_t);`,
      `  float3 mag = lm_lerp3(make_float3(1.0f, 0.0f, 1.0f), make_float3(${f(tc[4][0])}, ${f(tc[4][1])}, ${f(tc[4][2])}), mix_t);`,
      `  float3 yel = lm_lerp3(make_float3(1.0f, 1.0f, 0.0f), make_float3(${f(tc[5][0])}, ${f(tc[5][1])}, ${f(tc[5][2])}), mix_t);`,
      '  float3 wht = make_float3(1.0f, 1.0f, 1.0f);',
      '  float r = v.x;',
      '  float g = v.y;',
      '  float b = v.z;',
      '  float3 cr, cg, cb;',
      '  if (r > g) {',
      '    if (g > b) {',
      '      cr = red; cg = make_float3(yel.x - red.x, yel.y - red.y, yel.z - red.z); cb = make_float3(wht.x - yel.x, wht.y - yel.y, wht.z - yel.z);',
      '    } else if (r > b) {',
      '      cr = red; cg = make_float3(wht.x - mag.x, wht.y - mag.y, wht.z - mag.z); cb = make_float3(mag.x - red.x, mag.y - red.y, mag.z - red.z);',
      '    } else {',
      '      cr = make_float3(mag.x - blu.x, mag.y - blu.y, mag.z - blu.z); cg = make_float3(wht.x - mag.x, wht.y - mag.y, wht.z - mag.z); cb = blu;',
      '    }',
      '  } else {',
      '    if (b > g) {',
      '      cr = make_float3(wht.x - cyn.x, wht.y - cyn.y, wht.z - cyn.z); cg = make_float3(cyn.x - blu.x, cyn.y - blu.y, cyn.z - blu.z); cb = blu;',
      '    } else if (b > r) {',
      '      cr = make_float3(wht.x - cyn.x, wht.y - cyn.y, wht.z - cyn.z); cg = grn; cb = make_float3(cyn.x - grn.x, cyn.y - grn.y, cyn.z - grn.z);',
      '    } else {',
      '      cr = make_float3(yel.x - grn.x, yel.y - grn.y, yel.z - grn.z); cg = grn; cb = make_float3(wht.x - yel.x, wht.y - yel.y, wht.z - yel.z);',
      '    }',
      '  }',
      '  return make_float3(',
      '    r * cr.x + g * cg.x + b * cb.x,',
      '    r * cr.y + g * cg.y + b * cb.y,',
      '    r * cr.z + g * cg.z + b * cb.z',
      '  );',
      '}',
      ''
    );
  }

  lines.push(
    '__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {',
    '  (void)p_Width; (void)p_Height; (void)p_X; (void)p_Y;',
    '  float3 orig = make_float3(p_R, p_G, p_B);',
    '  float3 lin = make_float3(lm_decode_ch(p_R), lm_decode_ch(p_G), lm_decode_ch(p_B));'
  );

  if (srcMat) lines.push('  lin = lm_src_gamut_to_709(lin);');
  if (hasTone) lines.push('  lin = make_float3(lm_tone_flare(lin.x), lm_tone_flare(lin.y), lm_tone_flare(lin.z));');

  lines.push(
    `  float exp_scale = ${f(model.exposureGain)} * _exp2f(p_exp_trim);`,
    `  float wb_r = 1.0f + (${f(model.wbGains[0])} - 1.0f) * p_wb_mix;`,
    `  float wb_g = 1.0f + (${f(model.wbGains[1])} - 1.0f) * p_wb_mix;`,
    `  float wb_b = 1.0f + (${f(model.wbGains[2])} - 1.0f) * p_wb_mix;`,
    '  lin = make_float3(lin.x * exp_scale * wb_r, lin.y * exp_scale * wb_g, lin.z * exp_scale * wb_b);',
    '  float3 lin_ccm = lm_ccm_3x3(lin);',
    '  lin = lm_lerp3(lin, lin_ccm, p_ccm_mix);'
  );
  if (model.useTetra) {
    lines.push(
      '  if (p_tetra_mix > 0.0f) {',
      '    lin = lm_tetra_6vec(lin, p_tetra_mix);',
      '  }'
    );
  }

  if (dstMat) lines.push('  lin = lm_709_to_dst_gamut(lin);');
  if (isDisplayOut) {
    lines.push(
      '  if (p_rolloff != 0) {',
      '    lin = make_float3(lm_shoulder(lin.x), lm_shoulder(lin.y), lm_shoulder(lin.z));',
      '  }'
    );
  }
  lines.push(
    '  float3 encoded = make_float3(',
    '    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.x))),',
    '    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.y))),',
    '    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.z)))',
    '  );',
    '  return lm_lerp3(orig, encoded, p_strength);',
    '}',
    ''
  );
  return lines.join('\n');
}
