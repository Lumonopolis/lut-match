from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lut_match.chart import (
    CHART_PATCH_NAMES,
    apply_tetra_6vec,
    detect_chart_corners,
    get_chart_target_linear,
    sample_chart_patches,
    solve_chart_from_image,
    solve_chart_match,
)
from lut_match.color import (
    ciede2000,
    decode_scene_linear,
    encode_scene_linear,
    linear_rgb_to_lab,
    linear_to_srgb,
)
from lut_match.io import apply_lut, inspect_lut, load_image

ROOT = Path(__file__).resolve().parent.parent


def _eval_unconstrained_3x3(S: np.ndarray, T: np.ndarray) -> tuple[float, float, float]:
    """Naive unconstrained 3x3 least squares (Resolve Color Match / dctl-matrix-maker baseline)."""
    # Solves S @ M.T = T using ALL 24 patches (including clipped patches, no neutral lock)
    M_t, *_ = np.linalg.lstsq(S, T, rcond=None)
    pred = S @ M_t
    de = ciede2000(linear_rgb_to_lab(pred), linear_rgb_to_lab(T))
    return float(np.mean(de)), float(np.max(de)), float(np.mean(de[18:24]))


def _simulate_camera_patches(
    target_lin: np.ndarray,
    M_sensor: np.ndarray,
    wb: np.ndarray,
    ev_shift: float,
    tetra_warp: np.ndarray | None = None,
    clip_white: bool = False,
    src_idt: str = "slog3",
) -> np.ndarray:
    """Forward physical sensor simulation: reflectance -> nonlinear hue warp -> matrix -> WB/EV -> camera OETF."""
    x = target_lin.copy()
    if tetra_warp is not None:
        x = apply_tetra_6vec(x, tetra_warp)
    x = x @ M_sensor.T
    x = x * (wb[None, :] * (2.0 ** ev_shift))
    enc = encode_scene_linear(np.maximum(x, 0.001), src_idt)
    if clip_white:
        enc[18] = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    return enc


def _render_synthetic_chart_image(
    enc_patches: np.ndarray,
    w: int = 640,
    h: int = 440,
    flip_180: bool = False,
) -> np.ndarray:
    """Render a realistic perspective-margin 24-patch chart image for end-to-end auto-detect testing."""
    bg = np.full((h, w, 3), 0.16, dtype=np.float64)
    # Matte black plastic chart border
    bx0, by0, bx1, by1 = int(w * 0.10), int(h * 0.11), int(w * 0.90), int(h * 0.89)
    bg[by0:by1, bx0:bx1] = 0.035
    gx0, gy0, gx1, gy1 = int(w * 0.14), int(h * 0.16), int(w * 0.86), int(h * 0.84)
    cw = (gx1 - gx0) / 6.0
    ch = (gy1 - gy0) / 4.0
    pad_x = int(cw * 0.09)
    pad_y = int(ch * 0.09)
    idx = 0
    for r in range(4):
        for c in range(6):
            x0 = int(round(gx0 + c * cw)) + pad_x
            x1 = int(round(gx0 + (c + 1) * cw)) - pad_x
            y0 = int(round(gy0 + r * ch)) + pad_y
            y1 = int(round(gy0 + (r + 1) * ch)) - pad_y
            bg[y0:y1, x0:x1] = enc_patches[idx]
            idx += 1
    if flip_180:
        bg = bg[::-1, ::-1].copy()
    return bg


def run_benchmarks() -> dict[str, object]:
    T14 = get_chart_target_linear("classic-2014")
    T05 = get_chart_target_linear("classic-pre2014")

    # Realistic nonlinear sensor spectral-locus warps (6-vector cube corner shifts)
    warp_sony = np.array(
        [
            [0.94, 0.08, -0.02],  # Red leans slightly orange
            [-0.06, 1.03, 0.05],  # Green leans slightly cyan
            [0.04, -0.03, 0.96],  # Blue slightly purple
            [0.06, 0.94, 0.96],   # Cyan desaturated
            [0.95, 0.06, 0.92],   # Magenta slightly warm
            [0.97, 0.92, 0.06],   # Yellow slightly muted
        ],
        dtype=np.float64,
    )
    warp_red = np.array(
        [
            [1.06, -0.05, 0.02],
            [0.08, 0.95, -0.04],
            [-0.03, 0.07, 1.02],
            [-0.02, 1.04, 0.92],
            [1.04, -0.04, 1.05],
            [1.05, 0.96, -0.03],
        ],
        dtype=np.float64,
    )
    warp_arri = np.array(
        [
            [0.97, 0.04, -0.01],
            [-0.04, 1.02, 0.03],
            [0.02, -0.02, 0.98],
            [0.03, 0.98, 1.02],
            [0.98, 0.02, 0.96],
            [0.98, 0.97, 0.03],
        ],
        dtype=np.float64,
    )

    rows = []

    # 1. Real PD Handheld Portrait (Richard F. Lyon, GretagMacbeth Pre-2014)
    img_lyon = load_image(ROOT / "web/public/samples/src-chart-portrait.jpg")
    t0 = time.perf_counter()
    m_lyon, lut_lyon, det_lyon = solve_chart_from_image(img_lyon, src_idt="srgb", dst_space="srgb", target="classic-pre2014")
    ms_lyon = (time.perf_counter() - t0) * 1000.0
    p_lyon, clip_lyon, _ = sample_chart_patches(img_lyon, det_lyon["corners"])
    m_lyon_ccm, _ = solve_chart_match(p_lyon, src_clipped=clip_lyon, target="classic-pre2014", use_tetra=False)
    u_mean, u_max, u_neu = _eval_unconstrained_3x3(decode_scene_linear(p_lyon, "srgb"), T05)
    insp_lyon = inspect_lut(lut_lyon)
    rows.append(
        {
            "scenario": "Real PD Portrait (Handheld, Mixed Light)",
            "kind": "real_native",
            "pipeline": "srgb -> srgb",
            "detect_conf": det_lyon["confidence"],
            "before_de00": round(m_lyon.mean_de00_before, 2),
            "naive_3x3_de00": round(u_mean, 2),
            "ccm_only_de00": round(m_lyon_ccm.mean_de00_after, 2),
            "lut_match_de00": round(m_lyon.mean_de00_after, 2),
            "max_de00": round(m_lyon.max_de00_after, 2),
            "skin_de00": round(m_lyon.skin_de00_after, 2),
            "tetra_min_det": round(m_lyon.tetra_min_det, 3),
            "lut_inversions": int(insp_lyon["inversion_count"]),
            "lut_inversion_rate": round(float(insp_lyon["inversion_rate"]), 5),
            "lut_clipping_fraction": round(float(insp_lyon["clipping_fraction"]), 4),
            "solve_ms": round(ms_lyon, 1),
        }
    )

    # 2. Real PD S-Log3 Studio Chart (derived from ColorChecker100423.jpg)
    img_slog = load_image(ROOT / "web/public/samples/src-chart-slog3.jpg")
    t0 = time.perf_counter()
    m_slog, lut_slog, det_slog = solve_chart_from_image(img_slog, src_idt="slog3", dst_space="srgb", target="classic-2014")
    ms_slog = (time.perf_counter() - t0) * 1000.0
    p_slog, clip_slog, _ = sample_chart_patches(img_slog, det_slog["corners"], idt="slog3")
    m_slog_ccm, _ = solve_chart_match(p_slog, src_idt="slog3", dst_space="srgb", src_clipped=clip_slog, target="classic-2014", use_tetra=False)
    u_mean, u_max, u_neu = _eval_unconstrained_3x3(decode_scene_linear(p_slog, "slog3"), T14)
    insp_slog = inspect_lut(lut_slog)
    rows.append(
        {
            "scenario": "PD Chart w/ Simulated Sony S-Log3 3800K Encode",
            "kind": "real_pd_sim_log",
            "pipeline": "slog3 -> srgb",
            "detect_conf": det_slog["confidence"],
            "before_de00": round(m_slog.mean_de00_before, 2),
            "naive_3x3_de00": round(u_mean, 2),
            "ccm_only_de00": round(m_slog_ccm.mean_de00_after, 2),
            "lut_match_de00": round(m_slog.mean_de00_after, 2),
            "max_de00": round(m_slog.max_de00_after, 2),
            "skin_de00": round(m_slog.skin_de00_after, 2),
            "tetra_min_det": round(m_slog.tetra_min_det, 3),
            "lut_inversions": int(insp_slog["inversion_count"]),
            "lut_inversion_rate": round(float(insp_slog["inversion_rate"]), 5),
            "lut_clipping_fraction": round(float(insp_slog["clipping_fraction"]), 4),
            "solve_ms": round(ms_slog, 1),
        }
    )

    # 3..9 Physical multi-camera cinema scenarios (including clipped-white trap & 180-deg flip!)
    synth_specs = [
        (
            "Sony S-Log3 3400K Tungsten + Hue Bend",
            "slog3",
            "rec709",
            np.array([[0.86, 0.16, -0.02], [-0.07, 1.13, -0.06], [0.03, -0.11, 1.08]]),
            np.array([1.28, 1.00, 0.68]),
            -0.75,
            warp_sony,
            False,
            False,
        ),
        (
            "ARRI LogC4 7500K Shade + Green LED Spike",
            "logc4",
            "srgb",
            np.array([[1.08, -0.10, 0.02], [0.05, 0.90, 0.05], [-0.04, 0.11, 0.93]]),
            np.array([0.82, 1.14, 1.25]),
            +0.35,
            warp_arri,
            False,
            False,
        ),
        (
            "B-Cam S-Log3 -> A-Cam ARRI LogC4 Match",
            "slog3",
            "logc4",
            np.array([[0.88, 0.14, -0.02], [-0.08, 1.14, -0.06], [0.04, -0.12, 1.08]]),
            np.array([1.18, 0.96, 0.80]),
            -0.55,
            warp_sony,
            False,
            True,
        ),
        (
            "Canon C-Log2 -> DWG (Clipped White Trap!)",
            "clog2",
            "davinci-intermediate",
            np.array([[0.90, 0.12, -0.02], [-0.05, 1.10, -0.05], [0.02, -0.08, 1.06]]),
            np.array([1.15, 1.02, 0.84]),
            +0.40,
            warp_sony,
            True,
            False,
        ),
        (
            "Panasonic V-Log Mixed Fluorescent Spike",
            "vlog",
            "srgb",
            np.array([[1.12, -0.14, 0.02], [-0.04, 0.92, 0.12], [0.03, -0.09, 1.06]]),
            np.array([0.92, 1.18, 0.86]),
            -0.40,
            warp_red,
            False,
            False,
        ),
        (
            "RED Log3G10 -> DaVinci Wide Gamut",
            "redlog3g10",
            "davinci-intermediate",
            np.array([[0.85, 0.18, -0.03], [-0.09, 1.15, -0.06], [0.05, -0.14, 1.09]]),
            np.array([1.22, 0.98, 0.76]),
            -0.60,
            warp_red,
            False,
            False,
        ),
        (
            "Apple Log Rec.2020 -> Rec.709 (180° Flip)",
            "apple-log",
            "rec709",
            np.array([[0.92, 0.10, -0.02], [-0.05, 1.09, -0.04], [0.02, -0.07, 1.05]]),
            np.array([1.12, 1.00, 0.86]),
            -0.30,
            warp_arri,
            False,
            False,
        ),
    ]

    for name, sp_in, sp_out, M_s, wb, ev, warp, clip_w, is_b2a in synth_specs:
        enc_b = _simulate_camera_patches(T14, M_s, wb, ev, warp, clip_white=clip_w, src_idt=sp_in)
        if is_b2a:
            # Simulate realistic A-Cam ARRI LogC4 chart with mild camera look
            enc_a = _simulate_camera_patches(
                T14,
                np.array([[1.02, -0.03, 0.01], [0.01, 0.98, 0.01], [-0.01, 0.02, 0.99]]),
                np.array([1.02, 1.00, 0.98]),
                0.0,
                warp_arri,
                clip_white=False,
                src_idt=sp_out,
            )
            T_eval = decode_scene_linear(enc_a, sp_out)
        else:
            enc_a = None
            T_eval = T14

        t0 = time.perf_counter()
        if "180° Flip" in name:
            img_180 = _render_synthetic_chart_image(enc_b, flip_180=True)
            m, lut, det = solve_chart_from_image(img_180, src_idt=sp_in, dst_space=sp_out, target="classic-2014")
            p_used, c_used, _ = sample_chart_patches(img_180, det["corners"], idt=sp_in)
            det_conf = det["confidence"]
            assert det["orientation_deg"] == 180, f"Expected 180 deg flip detection, got {det['orientation_deg']}"
        else:
            p_used = enc_b
            c_used = np.zeros(24, dtype=bool)
            if clip_w:
                c_used[18] = True
            m, lut = solve_chart_match(
                p_used,
                src_idt=sp_in,
                dst_space=sp_out,
                target="classic-2014",
                ref_patches=enc_a,
                ref_idt=sp_out if is_b2a else None,
                src_clipped=c_used,
                use_tetra=True,
            )
            det_conf = 1.0
        ms = (time.perf_counter() - t0) * 1000.0

        m_ccm, _ = solve_chart_match(
            p_used,
            src_idt=sp_in,
            dst_space=sp_out,
            target="classic-2014",
            ref_patches=enc_a,
            ref_idt=sp_out if is_b2a else None,
            src_clipped=c_used,
            use_tetra=False,
        )
        u_mean, _, _ = _eval_unconstrained_3x3(decode_scene_linear(p_used, sp_in), T_eval)
        insp = inspect_lut(lut)
        rows.append(
            {
                "scenario": name,
                "kind": "synthetic",
                "pipeline": f"{sp_in} -> {sp_out}",
                "detect_conf": det_conf,
                "before_de00": round(m.mean_de00_before, 2),
                "naive_3x3_de00": round(u_mean, 2),
                "ccm_only_de00": round(m_ccm.mean_de00_after, 2),
                "lut_match_de00": round(m.mean_de00_after, 2),
                "max_de00": round(m.max_de00_after, 2),
                "skin_de00": round(m.skin_de00_after, 2),
                "tetra_min_det": round(m.tetra_min_det, 3),
                "lut_inversions": int(insp["inversion_count"]),
                "lut_inversion_rate": round(float(insp["inversion_rate"]), 5),
                "lut_clipping_fraction": round(float(insp["clipping_fraction"]), 4),
                "solve_ms": round(ms, 1),
            }
        )

    real_rows = [r for r in rows if r["kind"] in ("real_native", "real_pd_sim_log")]
    synth_rows = [r for r in rows if r["kind"] == "synthetic"]
    synth_no_trap = [r for r in synth_rows if "Clipped White" not in r["scenario"]]
    all_no_trap = [r for r in rows if "Clipped White" not in r["scenario"]]

    summary = {
        "real_summary": {
            "count": len(real_rows),
            "mean_before_de00": round(float(np.mean([r["before_de00"] for r in real_rows])), 2),
            "mean_naive_3x3_de00": round(float(np.mean([r["naive_3x3_de00"] for r in real_rows])), 2),
            "mean_ccm_only_de00": round(float(np.mean([r["ccm_only_de00"] for r in real_rows])), 2),
            "mean_lut_match_de00": round(float(np.mean([r["lut_match_de00"] for r in real_rows])), 2),
            "min_tetra_det": round(float(min(r["tetra_min_det"] for r in real_rows)), 3),
        },
        "synthetic_summary": {
            "count": len(synth_rows),
            "mean_before_de00": round(float(np.mean([r["before_de00"] for r in synth_rows])), 2),
            "mean_naive_3x3_de00": round(float(np.mean([r["naive_3x3_de00"] for r in synth_rows])), 2),
            "mean_naive_3x3_no_clip_trap_de00": round(float(np.mean([r["naive_3x3_de00"] for r in synth_no_trap])), 2),
            "mean_ccm_only_de00": round(float(np.mean([r["ccm_only_de00"] for r in synth_rows])), 2),
            "mean_lut_match_de00": round(float(np.mean([r["lut_match_de00"] for r in synth_rows])), 2),
            "min_tetra_det": round(float(min(r["tetra_min_det"] for r in synth_rows)), 3),
        },
        "mean_before_de00": round(float(np.mean([r["before_de00"] for r in rows])), 2),
        "mean_naive_3x3_de00": round(float(np.mean([r["naive_3x3_de00"] for r in rows])), 2),
        "mean_naive_3x3_no_clip_trap_de00": round(float(np.mean([r["naive_3x3_de00"] for r in all_no_trap])), 2),
        "mean_ccm_only_de00": round(float(np.mean([r["ccm_only_de00"] for r in rows])), 2),
        "mean_lut_match_de00": round(float(np.mean([r["lut_match_de00"] for r in rows])), 2),
        "min_tetra_det": round(float(min(r["tetra_min_det"] for r in rows)), 3),
        "scenarios": rows,
    }
    out_json = ROOT / "bench/results_chart.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_benchmarks()
    print(f"{'Scenario':42s} {'Pipeline':26s} {'Before':>6s} {'LS3x3':>6s} {'CCM':>6s} {'+Tetra':>6s} {'Max':>5s} {'Det':>5s}")
    print("-" * 112)
    for r in res["scenarios"]:
        print(
            f"{r['scenario']:42s} {r['pipeline']:26s} {r['before_de00']:6.2f} {r['naive_3x3_de00']:6.2f} "
            f"{r['ccm_only_de00']:6.2f} {r['lut_match_de00']:6.2f} {r['max_de00']:5.2f} {r['tetra_min_det']:5.3f}"
        )
    print("-" * 112)
    print(
        f"MACRO MEAN ({len(res['scenarios'])} scenarios): Before={res['mean_before_de00']:.2f} | "
        f"Naive 3x3={res['mean_naive_3x3_de00']:.2f} | CCM-only={res['mean_ccm_only_de00']:.2f} | "
        f"lut-match CCM+Tetra={res['mean_lut_match_de00']:.2f} | min Tetra det={res['min_tetra_det']:.3f}"
    )
