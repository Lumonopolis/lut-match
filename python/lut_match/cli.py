from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import zlib

from PIL import Image, UnidentifiedImageError
import numpy as np

from lut_match.chart import CHART_TARGETS, is_convex_quad, solve_chart_from_image
from lut_match.color import SUPPORTED_IDTS
from lut_match.dctl import save_dctl
from lut_match.io import (
    apply_lut,
    inspect_lut,
    load_cube,
    load_image,
    load_xmp_profile,
    save_cube,
    save_hald_clut,
    save_image,
    save_xmp_profile,
)
from lut_match.solver import ColoristTrim, solve_lut

DEFAULT_BATCH_EXTS = ("png", "jpg", "jpeg", "webp", "tif", "tiff")


def _load_any_lut(path: str | Path) -> tuple[np.ndarray, dict[str, object]]:
    p = Path(path)
    if p.suffix.lower() == ".xmp":
        return load_xmp_profile(p)
    return load_cube(p)


def _validate_ab_pair(pair: Sequence[float] | None, flag_name: str) -> tuple[float, float]:
    if pair is None:
        return (0.0, 0.0)
    a, b = float(pair[0]), float(pair[1])
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"{flag_name} values must be finite, got {pair!r}")
    return (a, b)


def _assert_safe_destination(dst_path: Path, out_dir_resolved: Path) -> None:
    cur = dst_path
    while True:
        if cur.is_symlink():
            raise ValueError(f"Refusing to write through symlink destination: {cur}")
        if cur == out_dir_resolved or cur.parent == cur:
            break
        cur = cur.parent
    resolved = dst_path.resolve(strict=False)
    if not resolved.is_relative_to(out_dir_resolved):
        raise ValueError(f"Output path escapes --out-dir: {dst_path}")


def _save_graded_image(image_rgb: np.ndarray, out_path: Path, quality: int = 95) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u8 = np.rint(np.clip(image_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    ext = out_path.suffix.lower()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            prefix=f".{out_path.stem}.",
            suffix=out_path.suffix,
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        if ext in (".jpg", ".jpeg", ".webp"):
            im.save(tmp_path, quality=quality)
        else:
            im.save(tmp_path)
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lut-match",
        description="Fit, apply, batch-grade, and inspect smooth monotone .cube 3D LUTs and Lightroom .xmp profiles.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit a .cube 3D LUT (and optional .xmp / HaldCLUT) from source and reference still(s).")
    p_fit.add_argument("--ref", action="append", required=True, help="Reference graded still path (repeatable).")
    p_fit.add_argument("--src", action="append", required=True, help="Source still path (repeatable).")
    p_fit.add_argument("-o", "--out", required=True, help="Output .cube file path.")
    p_fit.add_argument("--size", type=int, default=33, choices=(17, 33, 65), help="3D LUT grid size.")
    p_fit.add_argument("--strength", type=float, default=1.0, help="LUT strength in [0, 1].")
    p_fit.add_argument("--skin-protect", type=float, default=0.5, help="Skin-tone protection in [0, 1].")
    p_fit.add_argument("--shadow-lift", type=float, default=0.0, help="Shadow lift adjustment.")
    p_fit.add_argument("--highlight-rolloff", type=float, default=0.0, help="Highlight rolloff adjustment.")
    p_fit.add_argument("--smoothness", type=float, default=0.35, help="3D lattice smoothing factor.")
    p_fit.add_argument(
        "--mode",
        default="balanced",
        choices=("balanced", "creative"),
        help="Transfer mode: 'balanced' (content-invariant) or 'creative' (expressive single-still).",
    )
    p_fit.add_argument("--idt", default="srgb", choices=SUPPORTED_IDTS, help="Source input device transform.")
    p_fit.add_argument("--hald", default=None, help="Optional Level-8 HaldCLUT PNG output path.")
    p_fit.add_argument("--xmp", default=None, help="Optional Adobe Lightroom/ACR .xmp Creative Profile output path.")
    p_fit.add_argument("--xmp-group", default="lut-match", help="Lightroom profile group name for --xmp.")
    p_fit.add_argument("--exposure", type=float, default=0.0, help="Post-fit trim exposure in [-1, 1] stops.")
    p_fit.add_argument("--contrast", type=float, default=0.0, help="Post-fit trim contrast in [-0.5, 0.5].")
    p_fit.add_argument("--temp", type=float, default=0.0, help="Post-fit trim color temperature in [-1, 1].")
    p_fit.add_argument("--tint", type=float, default=0.0, help="Post-fit trim green/magenta tint in [-1, 1].")
    p_fit.add_argument("--saturation", type=float, default=1.0, help="Post-fit trim saturation multiplier in [0, 2].")
    p_fit.add_argument("--hue-shift", type=float, default=0.0, help="Post-fit trim hue shift in [-30, 30] deg.")
    p_fit.add_argument("--shadow-tint", nargs=2, type=float, metavar=("A", "B"), default=None, help="Post-fit shadow OKLab tint (a b) in [-0.12, 0.12].")
    p_fit.add_argument("--mid-tint", nargs=2, type=float, metavar=("A", "B"), default=None, help="Post-fit midtone OKLab tint (a b) in [-0.12, 0.12].")
    p_fit.add_argument("--high-tint", nargs=2, type=float, metavar=("A", "B"), default=None, help="Post-fit highlight OKLab tint (a b) in [-0.12, 0.12].")
    p_fit.add_argument("--toe-lift", type=float, default=0.0, help="Post-fit film toe lift in [-0.15, 0.15].")
    p_fit.add_argument("--shoulder-rolloff", type=float, default=0.0, help="Post-fit film shoulder rolloff in [-0.15, 0.15].")
    p_fit.add_argument("--title", default="lut-match", help="TITLE metadata written to .cube and .xmp.")

    p_apply = sub.add_parser("apply", help="Apply a .cube or .xmp LUT to an image via tetrahedral interpolation.")
    p_apply.add_argument("--lut", required=True, help="Input .cube or .xmp LUT path.")
    p_apply.add_argument("--in", dest="inp", required=True, help="Input image path.")
    p_apply.add_argument("--out", required=True, help="Output graded image path.")

    p_batch = sub.add_parser("batch", help="Batch-grade a directory of images with a .cube or .xmp 3D LUT.")
    p_batch.add_argument("--lut", required=True, help="Input .cube or .xmp LUT path.")
    p_batch.add_argument("--in-dir", required=True, help="Input directory containing images.")
    p_batch.add_argument("--out-dir", required=True, help="Output directory for graded images.")
    p_batch.add_argument("--suffix", default="", help="Optional filename stem suffix (e.g. _graded).")
    p_batch.add_argument("--recursive", action="store_true", help="Traverse subdirectories recursively.")
    p_batch.add_argument(
        "--ext",
        default=",".join(DEFAULT_BATCH_EXTS),
        help="Comma-separated image extensions to process.",
    )
    p_batch.add_argument("--quality", type=int, default=95, help="JPEG/WebP output quality (1-100).")
    p_batch.add_argument("--overwrite", action="store_true", help="Allow overwriting input files when in-dir == out-dir.")
    p_batch.add_argument("--json", action="store_true", help="Emit JSON summary.")

    p_inspect = sub.add_parser("inspect", help="Inspect structural quality metrics of a .cube or .xmp LUT.")
    p_inspect.add_argument("--lut", required=True, help="Input .cube or .xmp LUT path.")
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON output.")

    p_chart = sub.add_parser(
        "chart",
        help="Solve scene-linear 24-patch ColorChecker calibration (CCM + 6-vec tetra) and export .cube/.dctl/.xmp.",
    )
    p_chart.add_argument("--src", required=True, help="Source ColorChecker frame path.")
    p_chart.add_argument("--ref", default=None, help="Optional A-Cam ColorChecker frame path for B-Cam -> A-Cam matching.")
    p_chart.add_argument("--src-idt", default="srgb", choices=SUPPORTED_IDTS, help="Source camera color space.")
    p_chart.add_argument("--dst-space", default="srgb", choices=SUPPORTED_IDTS, help="Target output color space.")
    p_chart.add_argument("--ref-idt", default=None, choices=SUPPORTED_IDTS, help="Reference A-Cam color space (defaults to --dst-space).")
    p_chart.add_argument(
        "--target",
        default="classic-2014",
        choices=("classic-2014", "classic-pre2014", "babelcolor-avg"),
        help="Standard 24-patch reference dataset (ignored when --ref is given).",
    )
    p_chart.add_argument(
        "--corners",
        default=None,
        help="Optional 8 comma-separated normalized quad coordinates x0,y0,x1,y1,x2,y2,x3,y3 (TL,TR,BR,BL).",
    )
    p_chart.add_argument(
        "--ref-corners",
        default=None,
        help="Optional 8 comma-separated normalized quad coordinates for --ref.",
    )
    p_chart.add_argument("--no-tetra", action="store_true", help="Disable 6-vector tetrahedral residual (3x3 CCM only).")
    p_chart.add_argument("--tone-lock", dest="tone_lock", action="store_true", default=None, help="Force neutral flare/gamma tone lock on.")
    p_chart.add_argument("--no-tone-lock", dest="tone_lock", action="store_false", help="Disable neutral flare/gamma tone lock (pure linear).")
    p_chart.add_argument("--rolloff", dest="rolloff", action="store_true", default=None, help="Enable C1 highlight rolloff shoulder (>0.92).")
    p_chart.add_argument("--no-rolloff", dest="rolloff", action="store_false", help="Disable highlight rolloff shoulder.")
    p_chart.add_argument("--regularization", type=float, default=0.01, help="Tikhonov regularization strength.")
    p_chart.add_argument("--strength", type=float, default=1.0, help="Master calibration blend in [0, 1].")
    p_chart.add_argument("--size", type=int, default=33, choices=(17, 33, 65), help="3D LUT grid size.")
    p_chart.add_argument("-o", "--out", default=None, help="Output .cube 3D LUT path.")
    p_chart.add_argument("--dctl", default=None, help="Output DaVinci Resolve Studio .dctl path.")
    p_chart.add_argument("--xmp", default=None, help="Output Adobe Lightroom .xmp Creative Profile path.")
    p_chart.add_argument("--hald", default=None, help="Output Level-8 HaldCLUT PNG path.")
    p_chart.add_argument("--title", default="lut-match Chart", help="Title metadata written to .cube/.dctl/.xmp.")
    p_chart.add_argument("--xmp-group", default="lut-match", help="Lightroom profile group name when --xmp is set.")
    p_chart.add_argument("--json", action="store_true", help="Emit full JSON patch audit report.")

    return parser


def _parse_corners_arg(raw: str | None, flag: str) -> list[tuple[float, float]] | None:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 8:
        raise ValueError(f"{flag} requires exactly 8 comma-separated normalized numbers (x0,y0..x3,y3)")
    vals = [float(p) for p in parts]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{flag} contains non-finite coordinates")
    quad = [(vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5]), (vals[6], vals[7])]
    if not is_convex_quad(quad, min_coord=0.0, max_coord=1.0):
        raise ValueError(f"{flag} must form a strictly convex non-bowtie quad within [0, 1]")
    return quad


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "fit":
            src_imgs = [load_image(p) for p in args.src]
            src_arg = src_imgs[0] if len(src_imgs) == 1 else src_imgs
            ref_imgs = [load_image(p) for p in args.ref]
            trim = ColoristTrim(
                exposure=args.exposure,
                contrast=args.contrast,
                temp=args.temp,
                tint=args.tint,
                saturation=args.saturation,
                hue_shift_deg=args.hue_shift,
                shadow_tint=_validate_ab_pair(args.shadow_tint, "--shadow-tint"),
                mid_tint=_validate_ab_pair(args.mid_tint, "--mid-tint"),
                high_tint=_validate_ab_pair(args.high_tint, "--high-tint"),
                toe_lift=args.toe_lift,
                shoulder_rolloff=args.shoulder_rolloff,
            )
            lut = solve_lut(
                src_rgb=src_arg,
                ref_rgbs=ref_imgs,
                size=args.size,
                strength=args.strength,
                skin_protect=args.skin_protect,
                shadow_lift=args.shadow_lift,
                highlight_rolloff=args.highlight_rolloff,
                smoothness=args.smoothness,
                idt=args.idt,
                mode=args.mode,
                trim=trim,
            )
            save_cube(lut, args.out, title=args.title)
            if args.hald:
                save_hald_clut(lut, args.hald)
            if args.xmp:
                save_xmp_profile(lut, args.xmp, title=args.title, group=args.xmp_group)
            return 0

        if args.command == "apply":
            lut, _ = _load_any_lut(args.lut)
            img = load_image(args.inp)
            graded = apply_lut(img, lut)
            save_image(graded, args.out)
            return 0

        if args.command == "batch":
            in_dir = Path(args.in_dir)
            out_dir = Path(args.out_dir)
            if not in_dir.is_dir():
                raise FileNotFoundError(f"Input directory not found: {in_dir}")
            if not (1 <= args.quality <= 100):
                raise ValueError(f"--quality must be in [1, 100], got {args.quality}")
            if any(ch in args.suffix for ch in ("/", "\\", "\x00")) or ".." in args.suffix:
                raise ValueError(f"--suffix must not contain path separators or '..': {args.suffix!r}")
            in_dir_res = in_dir.resolve()
            out_dir_res = out_dir.resolve()
            if in_dir_res == out_dir_res and not args.suffix and not args.overwrite:
                raise ValueError(
                    "Refusing in-place overwrite when --in-dir == --out-dir without --suffix or --overwrite"
                )
            exts = {
                f".{e.strip().lower().lstrip('.')}"
                for e in args.ext.split(",")
                if e.strip()
            }
            if not exts:
                raise ValueError("No valid extensions specified in --ext")

            lut, _ = _load_any_lut(args.lut)
            skip_out_subtree = (
                args.recursive and out_dir_res != in_dir_res and out_dir_res.is_relative_to(in_dir_res)
            )
            iterator = in_dir.rglob("*") if args.recursive else in_dir.glob("*")
            files: list[Path] = []
            for p in sorted(iterator):
                if not p.is_file() or p.suffix.lower() not in exts:
                    continue
                if skip_out_subtree and p.resolve().is_relative_to(out_dir_res):
                    continue
                files.append(p)
            if not files:
                raise ValueError(f"No matching images ({', '.join(sorted(exts))}) found in {in_dir}")

            t0 = time.perf_counter()
            out_paths: list[str] = []
            failed: list[dict[str, str]] = []
            for src_path in files:
                rel = src_path.relative_to(in_dir)
                dst_name = f"{src_path.stem}{args.suffix}{src_path.suffix}"
                dst_path = out_dir / rel.parent / dst_name
                try:
                    _assert_safe_destination(dst_path, out_dir_res)
                    if not args.overwrite and dst_path.exists() and dst_path.resolve() == src_path.resolve():
                        raise ValueError(f"Refusing to overwrite input file without --overwrite: {dst_path}")
                    img = load_image(src_path)
                    graded = apply_lut(img, lut)
                    _save_graded_image(graded, dst_path, quality=args.quality)
                    out_paths.append(str(dst_path))
                except (OSError, ValueError, UnidentifiedImageError) as exc:
                    failed.append({"path": str(src_path), "error": str(exc)})
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            summary = {
                "processed": len(out_paths),
                "failed": failed,
                "in_dir": str(in_dir),
                "out_dir": str(out_dir),
                "elapsed_ms": round(elapsed_ms, 2),
                "outputs": out_paths,
            }
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"Graded {len(out_paths)} images -> {out_dir} in {elapsed_ms:.1f} ms")
                for item in failed:
                    print(f"error: {item['path']}: {item['error']}", file=sys.stderr)
            return 2 if failed else 0

        if args.command == "inspect":
            lut, meta = _load_any_lut(args.lut)
            metrics = inspect_lut(lut)
            size = int(meta.get("size", meta.get("divisions", lut.shape[0])))
            payload = {"size": size, "title": meta.get("title", ""), **metrics}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Title: {payload['title']} (size {payload['size']}^3)")
                print(f"Inversions:          {payload['inversion_count']} ({payload['inversion_rate'] * 100.0:.4f}%)")
                print(f"Laplacian roughness: {payload['laplacian_roughness']:.6f}")
                print(f"Max step:            {payload['max_step']:.6f}")
                print(f"Clipping fraction:   {payload['clipping_fraction'] * 100.0:.2f}%")
                print(f"Skin hue shift:      {payload['skin_hue_shift_deg']:.3f} deg")
            return 0

        if args.command == "chart":
            if not any((args.out, args.dctl, args.xmp, args.hald, args.json)):
                raise ValueError("Specify at least one output (--out, --dctl, --xmp, --hald, or --json)")
            src_img = load_image(args.src)
            ref_img = load_image(args.ref) if args.ref else None
            src_corners = _parse_corners_arg(args.corners, "--corners")
            ref_corners = _parse_corners_arg(args.ref_corners, "--ref-corners")

            model, lut, det = solve_chart_from_image(
                image_rgb=src_img,
                corners=src_corners,
                src_idt=args.src_idt,
                dst_space=args.dst_space,
                target=args.target,
                ref_image_rgb=ref_img,
                ref_corners=ref_corners,
                ref_idt=args.ref_idt,
                use_tetra=not args.no_tetra,
                tone_lock=args.tone_lock,
                highlight_rolloff=args.rolloff,
                regularization=args.regularization,
                strength=args.strength,
                size=args.size,
            )
            if args.out:
                save_cube(lut, args.out, title=args.title)
            if args.dctl:
                save_dctl(model, args.dctl, title=args.title)
            if args.xmp:
                save_xmp_profile(lut, args.xmp, title=args.title, group=args.xmp_group)
            if args.hald:
                save_hald_clut(lut, args.hald)

            insp = inspect_lut(lut)
            report = {
                "detection": det,
                "src_idt": model.src_idt,
                "dst_space": model.dst_space,
                "target": model.target,
                "exposure_ev": round(model.exposure_ev, 4),
                "black_offset": round(model.black_offset, 5),
                "tone_gamma": round(model.tone_gamma, 4),
                "wb_gains": [round(v, 5) for v in model.wb_gains],
                "ccm": [[round(float(v), 6) for v in row] for row in model.ccm],
                "use_tetra": model.use_tetra,
                "tetra_corners": [[round(float(v), 6) for v in row] for row in model.tetra_corners],
                "ccm_det": round(model.ccm_det, 5),
                "tetra_min_det": round(model.tetra_min_det, 5),
                "mean_de00_before": round(model.mean_de00_before, 3),
                "mean_de00_after": round(model.mean_de00_after, 3),
                "max_de00_before": round(model.max_de00_before, 3),
                "max_de00_after": round(model.max_de00_after, 3),
                "skin_de00_before": round(model.skin_de00_before, 3),
                "skin_de00_after": round(model.skin_de00_after, 3),
                "neutral_de00_before": round(model.neutral_de00_before, 3),
                "neutral_de00_after": round(model.neutral_de00_after, 3),
                "clipped_indices": list(model.clipped_indices),
                "lut_inversions": insp["inversion_count"],
                "patches": list(model.patches),
            }
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print(
                    f"Chart ({det['method']}, conf={det['confidence']:.2f}, rot={det['orientation_deg']} deg): "
                    f"{model.src_idt} -> {model.dst_space} ({model.target})"
                )
                print(
                    f"Mean dE00: {model.mean_de00_before:.2f} -> {model.mean_de00_after:.2f} | "
                    f"Max: {model.max_de00_before:.2f} -> {model.max_de00_after:.2f} | "
                    f"Skin: {model.skin_de00_before:.2f} -> {model.skin_de00_after:.2f}"
                )
                print(
                    f"EV: {model.exposure_ev:+.3f} | WB: ({model.wb_gains[0]:.4f}, {model.wb_gains[1]:.4f}, {model.wb_gains[2]:.4f}) | "
                    f"CCM det: {model.ccm_det:.4f} | Tetra min det: {model.tetra_min_det:.4f} | "
                    f"LUT inversions: {insp['inversion_count']}"
                )
            return 0
    except (FileNotFoundError, ValueError, OSError, zlib.error, UnidentifiedImageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
