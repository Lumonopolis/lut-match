from __future__ import annotations

import math
import os
from pathlib import Path
import re
import tempfile

from lut_match.chart import ChartMatchModel
from lut_match.color import (
    DISPLAY_SPACES,
    _LOGC4_A,
    _LOGC4_B,
    _LOGC4_C,
    _LOGC4_S,
    _LOGC4_T,
    _M_AWG3_TO_REC709,
    _M_AWG4_TO_REC709,
    _M_CGAMUT_TO_REC709,
    _M_DWG_TO_REC709,
    _M_REC2020_TO_REC709,
    _M_REC709_TO_AWG3,
    _M_REC709_TO_AWG4,
    _M_REC709_TO_CGAMUT,
    _M_REC709_TO_DWG,
    _M_REC709_TO_REC2020,
    _M_REC709_TO_RWG,
    _M_REC709_TO_SGAMUT3CINE,
    _M_REC709_TO_VGAMUT,
    _M_RWG_TO_REC709,
    _M_SGAMUT3CINE_TO_REC709,
    _M_VGAMUT_TO_REC709,
)

_TO_709_MAP = {
    "apple-log": _M_REC2020_TO_REC709,
    "slog3": _M_SGAMUT3CINE_TO_REC709,
    "clog2": _M_CGAMUT_TO_REC709,
    "clog3": _M_CGAMUT_TO_REC709,
    "vlog": _M_VGAMUT_TO_REC709,
    "logc3": _M_AWG3_TO_REC709,
    "logc4": _M_AWG4_TO_REC709,
    "redlog3g10": _M_RWG_TO_REC709,
    "davinci-intermediate": _M_DWG_TO_REC709,
}

_FROM_709_MAP = {
    "apple-log": _M_REC709_TO_REC2020,
    "slog3": _M_REC709_TO_SGAMUT3CINE,
    "clog2": _M_REC709_TO_CGAMUT,
    "clog3": _M_REC709_TO_CGAMUT,
    "vlog": _M_REC709_TO_VGAMUT,
    "logc3": _M_REC709_TO_AWG3,
    "logc4": _M_REC709_TO_AWG4,
    "redlog3g10": _M_REC709_TO_RWG,
    "davinci-intermediate": _M_REC709_TO_DWG,
}


def _f(v: float) -> str:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Refusing to emit non-finite float in DCTL: {v!r}")
    return f"{fv:.8f}f"


def _emit_decode_ch(space: str) -> str:
    if space == "srgb":
        return (
            "__DEVICE__ inline float lm_decode_ch(float x) {\n"
            "  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n"
            "  if (c <= 0.04045f) return c / 12.92f;\n"
            "  return _powf((c + 0.055f) / 1.055f, 2.4f);\n"
            "}"
        )
    if space == "rec709":
        return (
            "__DEVICE__ inline float lm_decode_ch(float x) {\n"
            "  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n"
            "  if (c < 0.08124286f) return c / 4.5f;\n"
            "  return _powf((c + 0.09929683f) / 1.09929683f, 2.22222222f);\n"
            "}"
        )
    if space == "apple-log":
        return (
            "__DEVICE__ inline float lm_decode_ch(float p) {\n"
            "  float pc = _fmaxf(-2.0f, _fminf(2.0f, p));\n"
            "  const float r0 = -0.05641088f;\n"
            "  const float c = 47.28711236f;\n"
            "  const float pt = 0.20855532f;\n"
            "  if (pc >= pt) return _exp2f((pc - 0.69336945f) / 0.08550479f) - 0.00964052f;\n"
            "  if (pc > 0.0f) return _sqrtf(pc / c) + r0;\n"
            "  return r0;\n"
            "}"
        )
    if space == "slog3":
        return (
            "__DEVICE__ inline float lm_decode_ch(float x) {\n"
            "  float t = _fmaxf(-2.0f, _fminf(2.0f, x)) * 1023.0f;\n"
            "  if (t >= 171.21029469f) return _powf(10.0f, (t - 420.0f) / 261.5f) * 0.19f - 0.01f;\n"
            "  return (t - 95.0f) * 0.01125f / (171.21029469f - 95.0f);\n"
            "}"
        )
    if space == "clog2":
        return (
            "__DEVICE__ inline float lm_decode_ch(float y) {\n"
            "  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n"
            "  float lin;\n"
            "  if (yc < 0.09286413f) lin = -(_powf(10.0f, (0.09286413f - yc) / 0.24136077f) - 1.0f) / 87.09937546f;\n"
            "  else lin = (_powf(10.0f, (yc - 0.09286413f) / 0.24136077f) - 1.0f) / 87.09937546f;\n"
            "  return lin * 0.9f;\n"
            "}"
        )
    if space == "clog3":
        return (
            "__DEVICE__ inline float lm_decode_ch(float y) {\n"
            "  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n"
            "  float lin;\n"
            "  if (yc >= 0.15277891f) lin = (_powf(10.0f, (yc - 0.12240537f) / 0.36726845f) - 1.0f) / 14.98325f;\n"
            "  else if (yc <= 0.09746547f) lin = -(_powf(10.0f, (0.12783901f - yc) / 0.36726845f) - 1.0f) / 14.98325f;\n"
            "  else lin = (yc - 0.12512219f) / 1.9754798f;\n"
            "  return lin * 0.9f;\n"
            "}"
        )
    if space == "vlog":
        return (
            "__DEVICE__ inline float lm_decode_ch(float x) {\n"
            "  float xc = _fmaxf(-2.0f, _fminf(2.0f, x));\n"
            "  if (xc >= 0.181f) return _powf(10.0f, (xc - 0.598206f) / 0.241514f) - 0.00873f;\n"
            "  return (xc - 0.125f) / 5.6f;\n"
            "}"
        )
    if space == "logc3":
        return (
            "__DEVICE__ inline float lm_decode_ch(float t) {\n"
            "  float tc = _fmaxf(-2.0f, _fminf(2.0f, t));\n"
            "  if (tc > 0.14965828f) return (_powf(10.0f, (tc - 0.385537f) / 0.247190f) - 0.052272f) / 5.555556f;\n"
            "  return (tc - 0.092809f) / 5.367655f;\n"
            "}"
        )
    if space == "logc4":
        return (
            "__DEVICE__ inline float lm_decode_ch(float ep) {\n"
            "  float ec = _fmaxf(-2.0f, _fminf(2.0f, ep));\n"
            f"  const float a = {_f(_LOGC4_A)};\n"
            f"  const float b = {_f(_LOGC4_B)};\n"
            f"  const float c = {_f(_LOGC4_C)};\n"
            f"  const float s = {_f(_LOGC4_S)};\n"
            f"  const float t = {_f(_LOGC4_T)};\n"
            "  if (ec >= 0.0f) return (_exp2f(14.0f * ((ec - c) / b) + 6.0f) - 64.0f) / a;\n"
            "  return ec * s + t;\n"
            "}"
        )
    if space == "redlog3g10":
        return (
            "__DEVICE__ inline float lm_decode_ch(float y) {\n"
            "  float yc = _fmaxf(-2.0f, _fminf(2.0f, y));\n"
            "  if (yc < 0.0f) return (yc / 15.1927f) - 0.01f;\n"
            "  return (_powf(10.0f, yc / 0.224282f) - 1.0f) / 155.975327f - 0.01f;\n"
            "}"
        )
    return (
        "__DEVICE__ inline float lm_decode_ch(float v) {\n"
        "  float vc = _fmaxf(-2.0f, _fminf(2.0f, v));\n"
        "  if (vc <= 0.02740668f) return vc / 10.44426855f;\n"
        "  return _exp2f((vc / 0.07329248f) - 7.0f) - 0.0075f;\n"
        "}"
    )


def _emit_encode_ch(space: str) -> str:
    if space == "srgb":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n"
            "  if (c <= 0.0031308f) return c * 12.92f;\n"
            "  return 1.055f * _powf(c, 1.0f / 2.4f) - 0.055f;\n"
            "}"
        )
    if space == "rec709":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  float c = _fmaxf(0.0f, _fminf(1.0f, x));\n"
            "  if (c < 0.01805397f) return c * 4.5f;\n"
            "  return 1.09929683f * _powf(c, 0.45f) - 0.09929683f;\n"
            "}"
        )
    if space == "apple-log":
        return (
            "__DEVICE__ inline float lm_encode_ch(float r) {\n"
            "  if (r >= 0.01f) return 0.08550479f * _log2f(_fmaxf(r + 0.00964052f, 1e-12f)) + 0.69336945f;\n"
            "  if (r >= -0.05641088f) { float d = r + 0.05641088f; return 47.28711236f * d * d; }\n"
            "  return 0.0f;\n"
            "}"
        )
    if space == "slog3":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  if (x >= 0.01125f) return (420.0f + _log10f(_fmaxf((x + 0.01f) / 0.19f, 1e-12f)) * 261.5f) / 1023.0f;\n"
            "  return (x * (171.21029469f - 95.0f) / 0.01125f + 95.0f) / 1023.0f;\n"
            "}"
        )
    if space == "clog2":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  float v = x / 0.9f;\n"
            "  if (v < 0.0f) return -(0.24136077f * _log10f(_fmaxf(-v * 87.09937546f + 1.0f, 1e-12f)) - 0.09286413f);\n"
            "  return 0.24136077f * _log10f(_fmaxf(v * 87.09937546f + 1.0f, 1e-12f)) + 0.09286413f;\n"
            "}"
        )
    if space == "clog3":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  float v = x / 0.9f;\n"
            "  if (v > 0.014f) return 0.36726845f * _log10f(_fmaxf(v * 14.98325f + 1.0f, 1e-12f)) + 0.12240537f;\n"
            "  if (v < -0.014f) return -0.36726845f * _log10f(_fmaxf(-v * 14.98325f + 1.0f, 1e-12f)) + 0.12783901f;\n"
            "  return 1.9754798f * v + 0.12512219f;\n"
            "}"
        )
    if space == "vlog":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  if (x < 0.01f) return 5.6f * x + 0.125f;\n"
            "  return 0.241514f * _log10f(_fmaxf(x + 0.00873f, 1e-12f)) + 0.598206f;\n"
            "}"
        )
    if space == "logc3":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  if (x > 0.010591f) return 0.247190f * _log10f(_fmaxf(5.555556f * x + 0.052272f, 1e-12f)) + 0.385537f;\n"
            "  return 5.367655f * x + 0.092809f;\n"
            "}"
        )
    if space == "logc4":
        return (
            "__DEVICE__ inline float lm_encode_ch(float e) {\n"
            f"  const float a = {_f(_LOGC4_A)};\n"
            f"  const float b = {_f(_LOGC4_B)};\n"
            f"  const float c = {_f(_LOGC4_C)};\n"
            f"  const float s = {_f(_LOGC4_S)};\n"
            f"  const float t = {_f(_LOGC4_T)};\n"
            "  if (e >= t) return (_log2f(_fmaxf(a * e + 64.0f, 1e-12f)) - 6.0f) / 14.0f * b + c;\n"
            "  return (e - t) / s;\n"
            "}"
        )
    if space == "redlog3g10":
        return (
            "__DEVICE__ inline float lm_encode_ch(float x) {\n"
            "  float v = x + 0.01f;\n"
            "  if (v < 0.0f) return v * 15.1927f;\n"
            "  return 0.224282f * _log10f(_fmaxf(v * 155.975327f + 1.0f, 1e-12f));\n"
            "}"
        )
    return (
        "__DEVICE__ inline float lm_encode_ch(float x) {\n"
        "  if (x <= 0.00262409f) return x * 10.44426855f;\n"
        "  return 0.07329248f * (_log2f(_fmaxf(x + 0.0075f, 1e-12f)) + 7.0f);\n"
        "}"
    )


def _emit_mat3(fn_name: str, m: list[list[float]] | object) -> str:
    rows = [[float(m[r][c]) for c in range(3)] for r in range(3)]  # type: ignore[index]
    return (
        f"__DEVICE__ inline float3 {fn_name}(float3 v) {{\n"
        f"  return make_float3(\n"
        f"    {_f(rows[0][0])} * v.x + {_f(rows[0][1])} * v.y + {_f(rows[0][2])} * v.z,\n"
        f"    {_f(rows[1][0])} * v.x + {_f(rows[1][1])} * v.y + {_f(rows[1][2])} * v.z,\n"
        f"    {_f(rows[2][0])} * v.x + {_f(rows[2][1])} * v.y + {_f(rows[2][2])} * v.z\n"
        f"  );\n"
        "}"
    )


def serialize_dctl(model: ChartMatchModel, title: str = "lut-match Chart Calibration") -> str:
    """Serialize a ChartMatchModel as a standalone DaVinci Resolve Studio .dctl GPU shader."""
    safe_title = re.sub(
        r"\s+", " ", re.sub(r"[\x00-\x1f\x7f\u0085\u2028\u2029\\/*]+", " ", title or "lut-match Chart Calibration")
    ).strip()
    if not safe_title:
        safe_title = "lut-match Chart Calibration"
    for scalar in (
        model.strength,
        model.exposure_ev,
        model.exposure_gain,
        model.black_offset,
        model.tone_gamma,
        model.ccm_det,
        model.tetra_min_det,
        model.mean_de00_before,
        model.mean_de00_after,
        model.max_de00_after,
        *model.wb_gains,
    ):
        if not math.isfinite(float(scalar)):
            raise ValueError(f"Refusing to serialize DCTL with non-finite model parameter: {scalar!r}")

    src_mat = _TO_709_MAP.get(model.src_idt)
    dst_mat = _FROM_709_MAP.get(model.dst_space)
    is_display_out = model.dst_space in DISPLAY_SPACES
    has_tone = abs(model.black_offset) >= 1e-7 or abs(model.tone_gamma - 1.0) >= 1e-7
    stage_desc = "Tone/WB -> 3x3 CCM -> 6-Vec Tetra" if model.use_tetra else "Tone/WB -> 3x3 CCM"

    lines = [
        f"// {safe_title}",
        "// Generated by lut-match v0.4 — Scene-Linear 24-Patch ColorChecker Calibration",
        f"// Pipeline: {model.src_idt} -> Rec.709 scene-linear -> {stage_desc} -> {model.dst_space}",
        f"// Target: {model.target} | Mean dE00: {model.mean_de00_before:.2f} -> {model.mean_de00_after:.2f} | Max dE00: {model.max_de00_after:.2f}",
        f"// Exposure: {model.exposure_ev:+.3f} EV | WB Gains: ({model.wb_gains[0]:.4f}, {model.wb_gains[1]:.4f}, {model.wb_gains[2]:.4f}) | Tone: b0={model.black_offset:+.4f}, gamma={model.tone_gamma:.4f}",
        f"// CCM det: {model.ccm_det:.4f} | Tetra min det: {model.tetra_min_det:.4f} (bijective tetra; 0 folds)",
        "",
        f"DEFINE_UI_PARAMS(p_strength, Strength, DCTLUI_SLIDER_FLOAT, {model.strength:.4f}, 0.0, 1.0, 0.01)",
        "DEFINE_UI_PARAMS(p_exp_trim, Exposure Trim EV, DCTLUI_SLIDER_FLOAT, 0.0, -2.0, 2.0, 0.01)",
        "DEFINE_UI_PARAMS(p_wb_mix, WB Mix, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 1.0, 0.01)",
        "DEFINE_UI_PARAMS(p_ccm_mix, 3x3 CCM Mix, DCTLUI_SLIDER_FLOAT, 1.0, 0.0, 1.0, 0.01)",
    ]
    if model.use_tetra:
        lines.append("DEFINE_UI_PARAMS(p_tetra_mix, 6-Vec Tetra Mix, DCTLUI_SLIDER_FLOAT, 1.0000, 0.0, 1.0, 0.01)")
    if is_display_out:
        lines.append(
            f"DEFINE_UI_PARAMS(p_rolloff, Highlight Shoulder, DCTLUI_CHECK_BOX, {1 if model.highlight_rolloff else 0})"
        )

    lines.extend(
        [
            "",
            "__DEVICE__ inline float3 lm_lerp3(float3 a, float3 b, float t) {",
            "  return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);",
            "}",
            "",
            _emit_decode_ch(model.src_idt),
            "",
            _emit_encode_ch(model.dst_space),
            "",
        ]
    )

    if has_tone:
        lines.extend(
            [
                "__DEVICE__ inline float lm_tone_flare(float x) {",
                f"  const float b0 = {_f(model.black_offset)};",
                f"  const float gm = {_f(model.tone_gamma)};",
                "  const float knee = 0.003f;",
                "  const float pivot = 0.18f;",
                "  float u = x - b0;",
                "  if (u >= knee) return pivot * _powf(u / pivot, gm);",
                "  float kval = pivot * _powf(knee / pivot, gm);",
                "  float kslope = gm * _powf(knee / pivot, gm - 1.0f);",
                "  return kval + kslope * (u - knee);",
                "}",
                "",
            ]
        )

    if src_mat is not None:
        lines.append(_emit_mat3("lm_src_gamut_to_709", src_mat))
        lines.append("")
    if dst_mat is not None:
        lines.append(_emit_mat3("lm_709_to_dst_gamut", dst_mat))
        lines.append("")

    if is_display_out:
        lines.extend(
            [
                "__DEVICE__ inline float lm_shoulder(float x) {",
                "  if (x <= 0.0f) return 0.0f;",
                "  if (x <= 0.92f) return x;",
                "  float over = x - 0.92f;",
                "  return 0.92f + (0.08f * over) / (0.08f + over);",
                "}",
                "",
            ]
        )

    lines.append(_emit_mat3("lm_ccm_3x3", model.ccm))
    lines.append("")

    if model.use_tetra:
        tc = model.tetra_corners
        lines.extend(
            [
                "__DEVICE__ inline float3 lm_tetra_6vec(float3 v, float mix_t) {",
                f"  float3 red = lm_lerp3(make_float3(1.0f, 0.0f, 0.0f), make_float3({_f(tc[0][0])}, {_f(tc[0][1])}, {_f(tc[0][2])}), mix_t);",
                f"  float3 grn = lm_lerp3(make_float3(0.0f, 1.0f, 0.0f), make_float3({_f(tc[1][0])}, {_f(tc[1][1])}, {_f(tc[1][2])}), mix_t);",
                f"  float3 blu = lm_lerp3(make_float3(0.0f, 0.0f, 1.0f), make_float3({_f(tc[2][0])}, {_f(tc[2][1])}, {_f(tc[2][2])}), mix_t);",
                f"  float3 cyn = lm_lerp3(make_float3(0.0f, 1.0f, 1.0f), make_float3({_f(tc[3][0])}, {_f(tc[3][1])}, {_f(tc[3][2])}), mix_t);",
                f"  float3 mag = lm_lerp3(make_float3(1.0f, 0.0f, 1.0f), make_float3({_f(tc[4][0])}, {_f(tc[4][1])}, {_f(tc[4][2])}), mix_t);",
                f"  float3 yel = lm_lerp3(make_float3(1.0f, 1.0f, 0.0f), make_float3({_f(tc[5][0])}, {_f(tc[5][1])}, {_f(tc[5][2])}), mix_t);",
                "  float3 wht = make_float3(1.0f, 1.0f, 1.0f);",
                "  float r = v.x;",
                "  float g = v.y;",
                "  float b = v.z;",
                "  float3 cr, cg, cb;",
                "  if (r > g) {",
                "    if (g > b) {",
                "      cr = red; cg = make_float3(yel.x - red.x, yel.y - red.y, yel.z - red.z); cb = make_float3(wht.x - yel.x, wht.y - yel.y, wht.z - yel.z);",
                "    } else if (r > b) {",
                "      cr = red; cg = make_float3(wht.x - mag.x, wht.y - mag.y, wht.z - mag.z); cb = make_float3(mag.x - red.x, mag.y - red.y, mag.z - red.z);",
                "    } else {",
                "      cr = make_float3(mag.x - blu.x, mag.y - blu.y, mag.z - blu.z); cg = make_float3(wht.x - mag.x, wht.y - mag.y, wht.z - mag.z); cb = blu;",
                "    }",
                "  } else {",
                "    if (b > g) {",
                "      cr = make_float3(wht.x - cyn.x, wht.y - cyn.y, wht.z - cyn.z); cg = make_float3(cyn.x - blu.x, cyn.y - blu.y, cyn.z - blu.z); cb = blu;",
                "    } else if (b > r) {",
                "      cr = make_float3(wht.x - cyn.x, wht.y - cyn.y, wht.z - cyn.z); cg = grn; cb = make_float3(cyn.x - grn.x, cyn.y - grn.y, cyn.z - grn.z);",
                "    } else {",
                "      cr = make_float3(yel.x - grn.x, yel.y - grn.y, yel.z - grn.z); cg = grn; cb = make_float3(wht.x - yel.x, wht.y - yel.y, wht.z - yel.z);",
                "    }",
                "  }",
                "  return make_float3(",
                "    r * cr.x + g * cg.x + b * cb.x,",
                "    r * cr.y + g * cg.y + b * cb.y,",
                "    r * cr.z + g * cg.z + b * cb.z",
                "  );",
                "}",
                "",
            ]
        )

    lines.extend(
        [
            "__DEVICE__ float3 transform(int p_Width, int p_Height, int p_X, int p_Y, float p_R, float p_G, float p_B) {",
            "  (void)p_Width; (void)p_Height; (void)p_X; (void)p_Y;",
            "  float3 orig = make_float3(p_R, p_G, p_B);",
            "  float3 lin = make_float3(lm_decode_ch(p_R), lm_decode_ch(p_G), lm_decode_ch(p_B));",
        ]
    )

    if src_mat is not None:
        lines.append("  lin = lm_src_gamut_to_709(lin);")
    if has_tone:
        lines.append("  lin = make_float3(lm_tone_flare(lin.x), lm_tone_flare(lin.y), lm_tone_flare(lin.z));")

    lines.extend(
        [
            f"  float exp_scale = {_f(model.exposure_gain)} * _exp2f(p_exp_trim);",
            f"  float wb_r = 1.0f + ({_f(model.wb_gains[0])} - 1.0f) * p_wb_mix;",
            f"  float wb_g = 1.0f + ({_f(model.wb_gains[1])} - 1.0f) * p_wb_mix;",
            f"  float wb_b = 1.0f + ({_f(model.wb_gains[2])} - 1.0f) * p_wb_mix;",
            "  lin = make_float3(lin.x * exp_scale * wb_r, lin.y * exp_scale * wb_g, lin.z * exp_scale * wb_b);",
            "  float3 lin_ccm = lm_ccm_3x3(lin);",
            "  lin = lm_lerp3(lin, lin_ccm, p_ccm_mix);",
        ]
    )
    if model.use_tetra:
        lines.extend(
            [
                "  if (p_tetra_mix > 0.0f) {",
                "    lin = lm_tetra_6vec(lin, p_tetra_mix);",
                "  }",
            ]
        )

    if dst_mat is not None:
        lines.append("  lin = lm_709_to_dst_gamut(lin);")

    if is_display_out:
        lines.extend(
            [
                "  if (p_rolloff != 0) {",
                "    lin = make_float3(lm_shoulder(lin.x), lm_shoulder(lin.y), lm_shoulder(lin.z));",
                "  }",
            ]
        )

    lines.extend(
        [
            "  float3 encoded = make_float3(",
            "    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.x))),",
            "    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.y))),",
            "    _fmaxf(0.0f, _fminf(1.0f, lm_encode_ch(lin.z)))",
            "  );",
            "  return lm_lerp3(orig, encoded, p_strength);",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def save_dctl(model: ChartMatchModel, path: str | Path, title: str = "lut-match Chart Calibration") -> None:
    p = Path(path)
    if p.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    text = serialize_dctl(model, title=title)
    fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp-dctl-", suffix=".dctl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
