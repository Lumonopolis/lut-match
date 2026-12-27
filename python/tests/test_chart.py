from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from lut_match.chart import (
    CHART_PATCH_NAMES,
    apply_chart_transform,
    apply_tetra_6vec,
    detect_chart_corners,
    get_chart_target_linear,
    is_convex_quad,
    sample_chart_patches,
    solve_chart_from_image,
    solve_chart_match,
    tetra_min_determinant,
)
from lut_match.cli import main as cli_main
from lut_match.color import DISPLAY_SPACES, SUPPORTED_IDTS, apply_idt, decode_scene_linear, encode_scene_linear
from lut_match.dctl import save_dctl, serialize_dctl
from lut_match.io import apply_lut, inspect_lut, load_cube, load_image, save_cube
from lut_match.solver import solve_lut

ROOT = Path(__file__).resolve().parents[2]
PORTRAIT_CHART = ROOT / "web/public/samples/src-chart-portrait.jpg"
SLOG3_CHART = ROOT / "web/public/samples/src-chart-slog3.jpg"

_DCTL_SHIM = r"""
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
typedef struct { float x, y, z; } float3;
static inline float3 make_float3(float x, float y, float z) { float3 v = {x, y, z}; return v; }
#define __DEVICE__ static
#define _powf powf
#define _exp2f exp2f
#define _log2f log2f
#define _log10f log10f
#define _sqrtf sqrtf
#define _fmaxf fmaxf
#define _fminf fminf
#define DCTLUI_SLIDER_FLOAT 0
#define DCTLUI_CHECK_BOX 1
#define DEFINE_UI_PARAMS(name, label, type, def, ...) static const float name = (float)(def);
"""


@pytest.mark.parametrize("space", SUPPORTED_IDTS)
def test_all_11_spaces_scene_linear_roundtrip_and_midgray(space: str):
    gray18 = np.array([[0.18, 0.18, 0.18]], dtype=np.float64)
    enc = encode_scene_linear(gray18, space)
    dec = decode_scene_linear(enc, space)
    assert np.allclose(dec, gray18, atol=1e-6), f"18% gray roundtrip failed for {space}: {dec}"

    # Verify strict channel monotonicity across [0.05, 0.90]
    ramp = np.repeat(np.linspace(0.05, 0.90, 41)[:, None], 3, axis=1)
    dec_ramp = decode_scene_linear(ramp, space)
    assert np.all(np.diff(np.mean(dec_ramp, axis=1)) > 0.0)


def test_tetra_homogeneity_and_neutral_axis_invariance():
    corners = np.array(
        [
            [0.95, 0.06, -0.02],
            [-0.04, 1.04, 0.03],
            [0.03, -0.02, 0.96],
            [0.04, 0.96, 1.02],
            [0.96, 0.04, 0.94],
            [0.98, 0.95, 0.04],
        ],
        dtype=np.float64,
    )
    assert tetra_min_determinant(corners) > 0.7

    # Exact neutral axis preservation for HDR values up to 12.0
    grays = np.repeat(np.array([0.0, 0.05, 0.18, 0.5, 1.0, 4.5, 12.0])[:, None], 3, axis=1)
    assert np.allclose(apply_tetra_6vec(grays, corners), grays, atol=1e-12)

    # Positive homogeneity of degree 1: tetra(k * rgb) == k * tetra(rgb)
    rng = np.random.default_rng(11)
    pts = rng.uniform(0.02, 0.9, size=(50, 3))
    for k in (0.25, 2.5, 8.0):
        assert np.allclose(apply_tetra_6vec(k * pts, corners), k * apply_tetra_6vec(pts, corners), atol=1e-12)


def test_real_pd_charts_auto_detect_flip_and_calibrate():
    img_lyon = load_image(PORTRAIT_CHART)
    model, lut, det = solve_chart_from_image(img_lyon, src_idt="srgb", dst_space="srgb", target="classic-pre2014")
    assert det["method"] == "auto"
    assert det["confidence"] >= 0.85
    assert det["orientation_deg"] == 0
    assert model.mean_de00_after < model.mean_de00_before * 0.55
    assert model.tetra_min_det >= 0.30
    assert inspect_lut(lut)["inversion_count"] == 0

    # 180-degree upside-down chart must auto-orient cleanly!
    det_180 = detect_chart_corners(img_lyon[::-1, ::-1].copy())
    assert det_180["method"] == "auto"
    assert det_180["orientation_deg"] == 180

    # Real S-Log3 wide-gamut chart auto-detection + solve
    img_slog = load_image(SLOG3_CHART)
    m_s, _, det_s = solve_chart_from_image(img_slog, src_idt="slog3", dst_space="srgb", target="classic-2014")
    assert det_s["method"] == "auto"
    assert det_s["confidence"] >= 0.85
    assert m_s.mean_de00_after < 3.0
    assert m_s.tetra_min_det >= 0.30


def test_clipped_white_rejection_and_bcam_to_acam():
    T = get_chart_target_linear("classic-2014")
    M_s = np.array([[0.87, 0.15, -0.02], [-0.07, 1.13, -0.06], [0.03, -0.10, 1.07]])
    S = np.clip((T @ M_s.T) * np.array([1.22, 1.0, 0.78]) * 0.8, 0.005, 1.5)
    enc_b = encode_scene_linear(S, "clog2")
    # Artificially clip White 9.5 to 1.0
    enc_b[18] = np.array([1.0, 1.0, 1.0])
    enc_a = encode_scene_linear(T, "logc4")

    model, _ = solve_chart_match(
        enc_b,
        src_idt="clog2",
        dst_space="logc4",
        ref_patches=enc_a,
        ref_idt="logc4",
        use_tetra=True,
    )
    assert 18 in model.clipped_indices
    assert not model.patches[18]["valid"]
    assert model.mean_de00_after < 0.8
    assert model.tetra_min_det >= 0.30


def test_dctl_compiles_with_clang_and_matches_python_all_11_spaces():
    T = get_chart_target_linear("classic-2014")
    M_dist = np.array([[1.15, -0.12, -0.03], [-0.08, 1.14, -0.06], [0.02, -0.13, 1.11]])
    S_sim = np.clip((T @ np.linalg.inv(M_dist).T) / (np.array([0.85, 1.0, 1.20]) * 0.78), 0.005, 1.5)
    rng = np.random.default_rng(7)
    test_pts = rng.uniform(0.06, 0.88, size=(64, 3))

    for sp_in in SUPPORTED_IDTS:
        sp_out = "logc4" if sp_in == "slog3" else ("davinci-intermediate" if sp_in == "redlog3g10" else "srgb")
        enc_p = encode_scene_linear(S_sim, sp_in)
        model, _ = solve_chart_match(enc_p, src_idt=sp_in, dst_space=sp_out, target="classic-2014", size=17)
        dctl_src = serialize_dctl(model, title=f"Verify {sp_in} to {sp_out}")
        driver = (
            _DCTL_SHIM
            + "\n"
            + dctl_src
            + r"""
int main(void) {
  float r, g, b;
  while (scanf("%f %f %f", &r, &g, &b) == 3) {
    float3 o = transform(1920, 1080, 0, 0, r, g, b);
    printf("%.8f %.8f %.8f\n", o.x, o.y, o.z);
  }
  return 0;
}
"""
        )
        with tempfile.TemporaryDirectory() as td:
            c_path = os.path.join(td, "dctl_test.c")
            exe_path = os.path.join(td, "dctl_test")
            Path(c_path).write_text(driver, encoding="utf-8")
            comp = subprocess.run(
                ["clang", "-x", "c", "-Wall", "-Wextra", "-Werror", "-O2", c_path, "-lm", "-o", exe_path],
                capture_output=True,
                text=True,
            )
            assert comp.returncode == 0, f"Clang error for {sp_in}->{sp_out}:\n{comp.stderr}"
            stdin_txt = "\n".join(f"{p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for p in test_pts) + "\n"
            run = subprocess.run([exe_path], input=stdin_txt, capture_output=True, text=True, check=True)
            c_out = np.array([[float(v) for v in line.split()] for line in run.stdout.strip().splitlines()])
            py_out = apply_chart_transform(test_pts, model)
            max_diff = float(np.max(np.abs(c_out - py_out)))
            assert max_diff < 1e-5, f"DCTL numeric mismatch {sp_in}->{sp_out}: {max_diff}"

            # Extreme out-of-range EXR float inputs must never produce NaN/Inf in Resolve GPU shaders
            extreme_stdin = "-10.0 -10.0 -10.0\n10.0 10.0 10.0\n-100.0 0.5 100.0\n"
            ext_run = subprocess.run([exe_path], input=extreme_stdin, capture_output=True, text=True, check=True)
            ext_out = np.array([[float(v) for v in line.split()] for line in ext_run.stdout.strip().splitlines()])
            assert np.all(np.isfinite(ext_out)), f"DCTL overflowed on extreme HDR input for {sp_in}->{sp_out}: {ext_out}"


def test_all_log_spaces_agree_at_18pct_midgray_under_apply_idt():
    gray18 = np.array([[0.18, 0.18, 0.18]], dtype=np.float64)
    log_spaces = [sp for sp in SUPPORTED_IDTS if sp not in DISPLAY_SPACES]
    vals = {}
    for sp in log_spaces:
        enc = encode_scene_linear(gray18, sp)
        disp = apply_idt(enc, sp)
        vals[sp] = float(disp[0, 0])
    ref = vals["slog3"]
    for sp, v in vals.items():
        assert abs(v - ref) < 1e-4, f"{sp} apply_idt(enc(0.18))={v:.6f} disagrees with slog3={ref:.6f}"


def test_python_ts_chart_and_dctl_exact_parity():
    dist_entry = ROOT / "packages/lut-match-core/dist/index.js"
    if not dist_entry.exists() or shutil.which("node") is None:
        pytest.skip("packages/lut-match-core/dist/index.js or node unavailable")

    img = load_image(PORTRAIT_CHART)
    det = detect_chart_corners(img)
    patches, clipped, _ = sample_chart_patches(img, det["corners"])
    model, lut = solve_chart_match(patches, src_clipped=clipped, target="classic-pre2014", size=17)
    py_dctl = serialize_dctl(model, title="Parity Check")
    model_no_tetra, _ = solve_chart_match(patches, src_clipped=clipped, target="classic-pre2014", use_tetra=False, size=17)
    py_dctl_no_tetra = serialize_dctl(model_no_tetra, title="No Tetra Check")
    assert "p_tetra_mix" not in py_dctl_no_tetra

    js_script = r"""
import { solveChartMatch, serializeDctl } from './packages/lut-match-core/dist/index.js';
const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const inp = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const res = solveChartMatch({ srcPatches: inp.patches, srcClipped: inp.clipped, target: 'classic-pre2014', size: 17 });
const resNoTetra = solveChartMatch({ srcPatches: inp.patches, srcClipped: inp.clipped, target: 'classic-pre2014', useTetra: false, size: 17 });
console.log(JSON.stringify({
  ccm: res.model.ccm,
  tetra: res.model.tetraCorners,
  deAfter: res.model.meanDe00After,
  lut: Array.from(res.lut.data),
  dctl: serializeDctl(res.model, 'Parity Check'),
  dctlNoTetra: serializeDctl(resNoTetra.model, 'No Tetra Check'),
}));
"""
    run = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        cwd=str(ROOT),
        input=json.dumps({"patches": patches.tolist(), "clipped": clipped.tolist()}),
        capture_output=True,
        text=True,
        check=True,
    )
    ts = json.loads(run.stdout)
    py_flat = np.transpose(lut, (2, 1, 0, 3)).ravel()
    assert float(np.max(np.abs(py_flat - np.array(ts["lut"])))) < 1e-6
    assert float(np.max(np.abs(model.ccm.ravel() - np.array(ts["ccm"])))) < 1e-8
    assert float(np.max(np.abs(model.tetra_corners - np.array(ts["tetra"])))) < 1e-8
    assert abs(model.mean_de00_after - ts["deAfter"]) < 1e-8
    assert py_dctl == ts["dctl"]
    assert py_dctl_no_tetra == ts["dctlNoTetra"]


def test_python_ts_solve_lut_parity_all_11_idts():
    dist_entry = ROOT / "packages/lut-match-core/dist/index.js"
    if not dist_entry.exists() or shutil.which("node") is None:
        pytest.skip("packages/lut-match-core/dist/index.js or node unavailable")

    rng = np.random.default_rng(1234)
    src_u8 = rng.integers(24, 230, size=(32, 32, 3), dtype=np.uint8)
    ref_u8 = rng.integers(24, 230, size=(32, 32, 3), dtype=np.uint8)
    src_f = src_u8.astype(np.float64) / 255.0
    ref_f = ref_u8.astype(np.float64) / 255.0

    src_rgba = np.concatenate([src_u8, np.full((32, 32, 1), 255, dtype=np.uint8)], axis=-1).ravel().tolist()
    ref_rgba = np.concatenate([ref_u8, np.full((32, 32, 1), 255, dtype=np.uint8)], axis=-1).ravel().tolist()

    js_script = r"""
import { fitLut } from './packages/lut-match-core/dist/index.js';
const chunks = [];
for await (const c of process.stdin) chunks.push(c);
const inp = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const src = { width: 32, height: 32, data: new Uint8ClampedArray(inp.src) };
const ref = { width: 32, height: 32, data: new Uint8ClampedArray(inp.ref) };
const out = {};
for (const idt of inp.idts) {
  const lut = fitLut({ source: src, references: [ref], size: 17, idt, mode: 'balanced' });
  out[idt] = Array.from(lut.data);
}
console.log(JSON.stringify(out));
"""
    run = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        cwd=str(ROOT),
        input=json.dumps({"src": src_rgba, "ref": ref_rgba, "idts": list(SUPPORTED_IDTS)}),
        capture_output=True,
        text=True,
        check=True,
    )
    ts_luts = json.loads(run.stdout)
    for idt in SUPPORTED_IDTS:
        py_lut = solve_lut(src_f, [ref_f], size=17, idt=idt, mode="balanced")
        py_flat = np.transpose(py_lut, (2, 1, 0, 3)).ravel()
        diff = float(np.max(np.abs(py_flat - np.array(ts_luts[idt]))))
        assert diff < 1e-6, f"solve_lut Python<->TS mismatch on {idt}: {diff}"


def test_title_sanitization_and_quad_validation(tmp_path: Path):
    T14 = get_chart_target_linear("classic-2014")
    enc = encode_scene_linear(T14, "srgb")
    model, lut = solve_chart_match(enc, src_idt="srgb", dst_space="srgb", size=17)

    # Unicode line terminators, backslashes, and C comment delimiters must not break .dctl line 1
    dctl = serialize_dctl(model, title="evil\u2028inject\\*/\r\nline2")
    first_line = dctl.splitlines()[0]
    assert first_line.startswith("// evil")
    assert "*/" not in first_line and "\\" not in first_line
    assert len(dctl.splitlines()[1]) > 0 and dctl.splitlines()[1].startswith("// Generated by lut-match")

    # .cube title with '#' must sanitize cleanly and load_cube must preserve quoted '#'
    cube_p = tmp_path / "hash.cube"
    save_cube(lut, cube_p, title='Scene #1 "Hero"')
    _, meta = load_cube(cube_p)
    assert meta["title"] == "Scene 1 Hero"
    # Third-party .cube with '#' inside quotes must still parse cleanly
    raw = cube_p.read_text(encoding="utf-8").replace('TITLE "Scene 1 Hero"', 'TITLE "Reel #4 / Take 2"')
    cube_p.write_text(raw, encoding="utf-8")
    _, meta2 = load_cube(cube_p)
    assert meta2["title"] == "Reel #4 / Take 2"

    # Reject bowtie and out-of-bounds quads
    img = np.full((32, 32, 3), 0.5, dtype=np.float64)
    bowtie = [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)]
    assert not is_convex_quad(bowtie)
    with pytest.raises(ValueError):
        sample_chart_patches(img, bowtie)
    with pytest.raises(ValueError):
        sample_chart_patches(img, [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)])
    rc = cli_main(["chart", "--src", str(PORTRAIT_CHART), "--corners", "0.1,0.1,0.9,0.9,0.9,0.1,0.1,0.9"])
    assert rc == 2

    # Atomic save_dctl refuses symlink destinations
    target_f = tmp_path / "real.dctl"
    target_f.write_text("orig", encoding="utf-8")
    link_f = tmp_path / "link.dctl"
    os.symlink(target_f, link_f)
    with pytest.raises(ValueError):
        save_dctl(model, link_f)


def test_cli_chart_subcommand_exports_cube_dctl_xmp(tmp_path: Path, capsys):
    cube_out = tmp_path / "cal.cube"
    dctl_out = tmp_path / "cal.dctl"
    xmp_out = tmp_path / "cal.xmp"
    rc = cli_main(
        [
            "chart",
            "--src",
            str(SLOG3_CHART),
            "--src-idt",
            "slog3",
            "--dst-space",
            "srgb",
            "--target",
            "classic-2014",
            "--size",
            "17",
            "-o",
            str(cube_out),
            "--dctl",
            str(dctl_out),
            "--xmp",
            str(xmp_out),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["detection"]["method"] == "auto"
    assert payload["mean_de00_after"] < 3.0
    assert len(payload["patches"]) == 24
    assert cube_out.exists()
    assert dctl_out.exists()
    assert xmp_out.exists()
    lut_loaded, _ = load_cube(cube_out)
    assert lut_loaded.shape == (17, 17, 17, 3)
    dctl_txt = dctl_out.read_text(encoding="utf-8")
    assert "__DEVICE__ float3 transform" in dctl_txt
    assert "DEFINE_UI_PARAMS(p_tetra_mix" in dctl_txt
