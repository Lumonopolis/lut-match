import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


def _write_png(path: Path, rgb: np.ndarray) -> None:
    u8 = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(u8, mode="RGB").save(path)


def test_cli_fit_apply_inspect_and_error_path(tmp_path: Path):
    rng = np.random.default_rng(77)
    src = rng.uniform(0.1, 0.9, size=(48, 48, 3))
    ref = np.clip(src * np.array([1.05, 0.96, 0.88]), 0.0, 1.0)

    src_p = tmp_path / "src.png"
    ref_p = tmp_path / "ref.png"
    cube_p = tmp_path / "look.cube"
    hald_p = tmp_path / "hald.png"
    out_p = tmp_path / "graded.png"
    _write_png(src_p, src)
    _write_png(ref_p, ref)

    fit_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "fit",
            "--ref",
            str(ref_p),
            "--src",
            str(src_p),
            "-o",
            str(cube_p),
            "--size",
            "17",
            "--strength",
            "0.9",
            "--skin-protect",
            "0.6",
            "--idt",
            "srgb",
            "--hald",
            str(hald_p),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert fit_res.returncode == 0
    assert cube_p.exists()
    assert hald_p.exists()
    with Image.open(hald_p) as im:
        assert im.size == (512, 512)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "apply",
            "--lut",
            str(cube_p),
            "--in",
            str(src_p),
            "--out",
            str(out_p),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_p.exists()

    insp_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "inspect",
            "--lut",
            str(cube_p),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(insp_res.stdout)
    assert payload["size"] == 17
    assert payload["inversion_rate"] == 0.0

    # Creative mode CLI flag
    cube_cre = tmp_path / "look_creative.cube"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "fit",
            "--ref",
            str(ref_p),
            "--src",
            str(src_p),
            "-o",
            str(cube_cre),
            "--size",
            "17",
            "--mode",
            "creative",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cube_cre.exists()

    # Error path: missing file must fail with non-zero code
    err_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "inspect",
            "--lut",
            str(tmp_path / "does_not_exist.cube"),
        ],
        capture_output=True,
        text=True,
    )
    assert err_res.returncode != 0
    assert "not found" in err_res.stderr.lower()


def test_cli_xmp_trim_and_batch_folder_grading(tmp_path: Path):
    rng = np.random.default_rng(123)
    src = rng.uniform(0.1, 0.9, size=(32, 32, 3))
    ref = np.clip(src * np.array([1.08, 0.98, 0.88]), 0.0, 1.0)

    src_p = tmp_path / "src.png"
    ref_p = tmp_path / "ref.png"
    cube_p = tmp_path / "look.cube"
    xmp_p = tmp_path / "look.xmp"
    _write_png(src_p, src)
    _write_png(ref_p, ref)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "fit",
            "--ref",
            str(ref_p),
            "--src",
            str(src_p),
            "-o",
            str(cube_p),
            "--xmp",
            str(xmp_p),
            "--xmp-group",
            "Cinema Lab",
            "--contrast",
            "0.2",
            "--temp",
            "0.15",
            "--saturation",
            "1.1",
            "--size",
            "17",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert xmp_p.exists()
    assert "crs:RGBTable=" in xmp_p.read_text(encoding="utf-8")

    # Inspect both .cube (0 inversions) and exported 16-bit .xmp profile (size 32)
    insp_cube = subprocess.run(
        [sys.executable, "-m", "lut_match.cli", "inspect", "--lut", str(cube_p), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    cube_meta = json.loads(insp_cube.stdout)
    assert cube_meta["size"] == 17
    assert cube_meta["inversion_count"] == 0

    insp = subprocess.run(
        [sys.executable, "-m", "lut_match.cli", "inspect", "--lut", str(xmp_p), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(insp.stdout)
    assert meta["size"] == 32
    assert meta["laplacian_roughness"] < 0.05

    # Batch-grade a nested folder recursively
    in_dir = tmp_path / "shots"
    sub_dir = in_dir / "reel_a"
    sub_dir.mkdir(parents=True)
    _write_png(in_dir / "shot_01.png", src)
    _write_png(sub_dir / "shot_02.png", ref)
    out_dir = tmp_path / "graded_shots"

    batch_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "batch",
            "--lut",
            str(cube_p),
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(out_dir),
            "--suffix",
            "_graded",
            "--recursive",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(batch_res.stdout)
    assert summary["processed"] == 2
    assert (out_dir / "shot_01_graded.png").exists()
    assert (out_dir / "reel_a" / "shot_02_graded.png").exists()

    # Refuses accidental in-place overwrite without --suffix or --overwrite
    unsafe = subprocess.run(
        [
            sys.executable,
            "-m",
            "lut_match.cli",
            "batch",
            "--lut",
            str(cube_p),
            "--in-dir",
            str(in_dir),
            "--out-dir",
            str(in_dir),
        ],
        capture_output=True,
        text=True,
    )
    assert unsafe.returncode != 0
    assert "overwrite" in unsafe.stderr.lower()


def test_cli_batch_security_corrupt_files_exif_and_full_trim(tmp_path: Path):
    from PIL import Image as PilImage
    from lut_match.io import load_image

    rng = np.random.default_rng(77)
    src = rng.uniform(0.15, 0.85, size=(24, 36, 3))
    ref = np.clip(src * np.array([1.05, 1.0, 0.92]), 0.0, 1.0)
    src_p = tmp_path / "s.png"
    ref_p = tmp_path / "r.png"
    cube_p = tmp_path / "full_trim.cube"
    _write_png(src_p, src)
    _write_png(ref_p, ref)

    # Full 11-param CLI trim flags
    subprocess.run(
        [
            sys.executable, "-m", "lut_match.cli", "fit",
            "--src", str(src_p), "--ref", str(ref_p), "-o", str(cube_p),
            "--size", "17", "--shadow-tint", "-0.02", "-0.03",
            "--mid-tint", "0.01", "0.01", "--high-tint", "0.02", "0.03",
            "--toe-lift", "0.04", "--shoulder-rolloff", "0.05",
        ],
        check=True, capture_output=True, text=True,
    )
    assert cube_p.exists()

    # Path traversal in --suffix must be rejected
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _write_png(in_dir / "a.png", src)
    trav = subprocess.run(
        [
            sys.executable, "-m", "lut_match.cli", "batch",
            "--lut", str(cube_p), "--in-dir", str(in_dir), "--out-dir", str(out_dir),
            "--suffix", "/../../evil",
        ],
        capture_output=True, text=True,
    )
    assert trav.returncode == 2
    assert "Traceback" not in trav.stderr

    # Symlink destination in out_dir must NOT be overwritten
    out_dir.mkdir()
    victim = tmp_path / "victim.png"
    victim.write_bytes(b"PROTECTED")
    (out_dir / "a.png").symlink_to(victim)
    sym_res = subprocess.run(
        [
            sys.executable, "-m", "lut_match.cli", "batch",
            "--lut", str(cube_p), "--in-dir", str(in_dir), "--out-dir", str(out_dir),
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert sym_res.returncode == 2
    assert victim.read_bytes() == b"PROTECTED"
    assert json.loads(sym_res.stdout)["failed"][0]["error"].lower().find("symlink") >= 0

    # Corrupt image in batch reports failure cleanly without traceback while grading valid images
    (out_dir / "a.png").unlink()
    (in_dir / "corrupt.png").write_bytes(b"not a valid png")
    corrupt_res = subprocess.run(
        [
            sys.executable, "-m", "lut_match.cli", "batch",
            "--lut", str(cube_p), "--in-dir", str(in_dir), "--out-dir", str(out_dir),
            "--json",
        ],
        capture_output=True, text=True,
    )
    assert corrupt_res.returncode == 2
    assert "Traceback" not in corrupt_res.stderr
    summary = json.loads(corrupt_res.stdout)
    assert summary["processed"] == 1
    assert len(summary["failed"]) == 1

    # EXIF orientation tag (6 = 90 deg CW) is transposed by load_image (24x36 -> 36x24)
    exif_path = tmp_path / "rotated.jpg"
    im = PilImage.fromarray(np.rint(src * 255).astype(np.uint8), mode="RGB")
    exif = im.getexif()
    exif[0x0112] = 6
    im.save(exif_path, exif=exif)
    loaded_exif = load_image(exif_path)
    assert loaded_exif.shape == (36, 24, 3)

    # Recursive batch with --out-dir inside --in-dir skips prior outputs cleanly
    nested_in = tmp_path / "nested_in"
    nested_out = nested_in / "graded"
    nested_in.mkdir()
    _write_png(nested_in / "clip.png", src)
    for _ in range(2):
        res = subprocess.run(
            [
                sys.executable, "-m", "lut_match.cli", "batch",
                "--lut", str(cube_p), "--in-dir", str(nested_in), "--out-dir", str(nested_out),
                "--recursive", "--json",
            ],
            check=True, capture_output=True, text=True,
        )
        assert json.loads(res.stdout)["processed"] == 1
