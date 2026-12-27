from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from lut_match.color import (
    DISPLAY_SPACES,
    SUPPORTED_IDTS,
    apply_idt,
    ciede2000,
    decode_scene_linear,
    encode_scene_linear,
    linear_rgb_to_lab,
    linear_rgb_to_xy,
    linear_to_oklab,
    linear_to_srgb,
)
from lut_match.io import identity_lut, inspect_lut
from lut_match.solver import ColoristTrim, _is_identity_trim, _project_monotone_lattice, apply_colorist_trim

CHART_TARGETS = ("classic-2014", "classic-pre2014", "babelcolor-avg", "custom")

CHART_PATCH_NAMES: tuple[str, ...] = (
    "Dark Skin",
    "Light Skin",
    "Blue Sky",
    "Foliage",
    "Blue Flower",
    "Bluish Green",
    "Orange",
    "Purplish Blue",
    "Moderate Red",
    "Purple",
    "Yellow Green",
    "Orange Yellow",
    "Blue",
    "Green",
    "Red",
    "Yellow",
    "Magenta",
    "Cyan",
    "White 9.5",
    "Neutral 8",
    "Neutral 6.5",
    "Neutral 5",
    "Neutral 3.5",
    "Black 2",
)

# Official X-Rite (2016) ColorChecker24 After Nov 2014 CIE L*a*b* (ICC D50, 2-deg observer)
_CC24_AFTER_2014_LAB_D50 = np.array(
    [
        [37.54, 14.37, 14.92],
        [64.66, 19.27, 17.50],
        [49.32, -3.82, -22.54],
        [43.46, -12.74, 22.72],
        [54.94, 9.61, -24.79],
        [70.48, -32.26, -0.37],
        [62.73, 35.83, 56.50],
        [39.43, 10.75, -45.17],
        [50.57, 48.64, 16.67],
        [30.10, 22.54, -20.87],
        [71.77, -24.13, 58.19],
        [71.51, 18.24, 67.37],
        [28.37, 15.42, -49.80],
        [54.38, -39.72, 32.27],
        [42.43, 51.05, 28.62],
        [81.80, 2.67, 80.41],
        [50.63, 51.28, -14.12],
        [49.57, -29.71, -28.32],
        [95.19, -1.03, 2.93],
        [81.29, -0.57, 0.44],
        [66.89, -0.75, -0.06],
        [50.76, -0.13, 0.14],
        [35.63, -0.46, -0.48],
        [20.64, 0.07, -0.46],
    ],
    dtype=np.float64,
)

# Official X-Rite (2016) / GretagMacbeth (2005) ColorChecker24 Before Nov 2014 CIE L*a*b* (ICC D50)
_CC24_BEFORE_2014_LAB_D50 = np.array(
    [
        [37.986, 13.555, 14.059],
        [65.711, 18.130, 17.810],
        [49.927, -4.880, -21.905],
        [43.139, -13.095, 21.905],
        [55.112, 8.844, -25.399],
        [70.719, -33.397, -0.199],
        [62.661, 36.067, 57.096],
        [40.020, 10.410, -45.964],
        [51.124, 48.239, 16.248],
        [30.325, 22.976, -21.587],
        [72.532, -23.709, 57.255],
        [71.941, 19.363, 67.857],
        [28.778, 14.179, -50.297],
        [55.261, -38.342, 31.370],
        [42.101, 53.378, 28.190],
        [81.733, 4.039, 79.819],
        [51.935, 49.986, -14.574],
        [51.038, -28.631, -28.638],
        [96.539, -0.425, 1.186],
        [81.257, -0.638, -0.335],
        [66.766, -0.734, -0.504],
        [50.867, -0.153, -0.270],
        [35.656, -0.421, -1.231],
        [20.461, -0.079, -0.973],
    ],
    dtype=np.float64,
)

# BabelColor 30-chart average CIE xyY (ICC D50)
_CC24_BABELCOLOR_XYY_D50 = np.array(
    [
        [0.4325, 0.3788, 0.1034],
        [0.4191, 0.3748, 0.3525],
        [0.2761, 0.3004, 0.1847],
        [0.3700, 0.4501, 0.1335],
        [0.3020, 0.2877, 0.2324],
        [0.2856, 0.3910, 0.4174],
        [0.5291, 0.4075, 0.3117],
        [0.2339, 0.2155, 0.1140],
        [0.5008, 0.3293, 0.1979],
        [0.3326, 0.2556, 0.0644],
        [0.3989, 0.4998, 0.4435],
        [0.4962, 0.4428, 0.4358],
        [0.2040, 0.1696, 0.0579],
        [0.3270, 0.5033, 0.2307],
        [0.5709, 0.3298, 0.1268],
        [0.4694, 0.4732, 0.6081],
        [0.4177, 0.2704, 0.2007],
        [0.2151, 0.3037, 0.1903],
        [0.3488, 0.3628, 0.9129],
        [0.3451, 0.3596, 0.5885],
        [0.3446, 0.3590, 0.3595],
        [0.3438, 0.3589, 0.1912],
        [0.3423, 0.3576, 0.0893],
        [0.3439, 0.3565, 0.0320],
    ],
    dtype=np.float64,
)

# Bradford chromatic adaptation ICC D50 -> D65 (CIE 1931 2-deg)
_M_BRADFORD = np.array(
    [
        [0.8951000, 0.2664000, -0.1614000],
        [-0.7502000, 1.7135000, 0.0367000],
        [0.0389000, -0.0685000, 1.0296000],
    ],
    dtype=np.float64,
)
_W_ICC_D50 = np.array(
    [0.345702914918791 / 0.358538596679933, 1.0, (1.0 - 0.345702914918791 - 0.358538596679933) / 0.358538596679933],
    dtype=np.float64,
)
_W_D65 = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
_M_D50_TO_D65 = np.linalg.inv(_M_BRADFORD) @ np.diag((_M_BRADFORD @ _W_D65) / (_M_BRADFORD @ _W_ICC_D50)) @ _M_BRADFORD

_M_XYZ_D65_TO_LIN709 = np.linalg.inv(
    np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
)

_TETRA_IDENTITY = np.array(
    [
        [1.0, 0.0, 0.0],  # Red
        [0.0, 1.0, 0.0],  # Green
        [0.0, 0.0, 1.0],  # Blue
        [0.0, 1.0, 1.0],  # Cyan
        [1.0, 0.0, 1.0],  # Magenta
        [1.0, 1.0, 0.0],  # Yellow
    ],
    dtype=np.float64,
)


def _lab_d50_to_lin709(lab_d50: np.ndarray) -> np.ndarray:
    L = lab_d50[:, 0]
    a = lab_d50[:, 1]
    b = lab_d50[:, 2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0
    d = 6.0 / 29.0

    def finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > d, t ** 3, 3.0 * d * d * (t - 4.0 / 29.0))

    xyz50 = np.stack([_W_ICC_D50[0] * finv(fx), _W_ICC_D50[1] * finv(fy), _W_ICC_D50[2] * finv(fz)], axis=-1)
    xyz65 = xyz50 @ _M_D50_TO_D65.T
    return xyz65 @ _M_XYZ_D65_TO_LIN709.T


def _xyy_d50_to_lin709(xyy_d50: np.ndarray) -> np.ndarray:
    x = xyy_d50[:, 0]
    y = xyy_d50[:, 1]
    Y = xyy_d50[:, 2]
    xyz50 = np.stack([x * Y / y, Y, (1.0 - x - y) * Y / y], axis=-1)
    xyz65 = xyz50 @ _M_D50_TO_D65.T
    return xyz65 @ _M_XYZ_D65_TO_LIN709.T


_TARGET_TABLES_LIN709: dict[str, np.ndarray] = {
    "classic-2014": _lab_d50_to_lin709(_CC24_AFTER_2014_LAB_D50),
    "classic-pre2014": _lab_d50_to_lin709(_CC24_BEFORE_2014_LAB_D50),
    "babelcolor-avg": _xyy_d50_to_lin709(_CC24_BABELCOLOR_XYY_D50),
}


def get_chart_target_linear(target: str = "classic-2014") -> np.ndarray:
    """Return the (24, 3) Bradford-D65 Rec.709 scene-linear reference table."""
    key = target.lower().strip()
    if key not in _TARGET_TABLES_LIN709:
        raise ValueError(
            f"Unsupported chart target '{target}'. Expected one of: {', '.join(_TARGET_TABLES_LIN709)}"
        )
    return _TARGET_TABLES_LIN709[key].copy()


def _solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Gaussian elimination with partial pivoting (matches TS implementation exactly)."""
    n = len(b)
    M = np.array(A, dtype=np.float64, copy=True)
    rhs = np.array(b, dtype=np.float64, copy=True)
    for col in range(n):
        piv = col
        best = abs(M[col, col])
        for row in range(col + 1, n):
            v = abs(M[row, col])
            if v > best:
                best = v
                piv = row
        if best < 1e-13:
            return None
        if piv != col:
            M[[col, piv]] = M[[piv, col]]
            rhs[col], rhs[piv] = rhs[piv], rhs[col]
        diag = M[col, col]
        for row in range(col + 1, n):
            f = M[row, col] / diag
            if f != 0.0:
                M[row, col:] -= f * M[col, col:]
                rhs[row] -= f * rhs[col]
    x = np.zeros(n, dtype=np.float64)
    for col in range(n - 1, -1, -1):
        s = rhs[col] - float(np.dot(M[col, col + 1 :], x[col + 1 :]))
        x[col] = s / M[col, col]
    return x


def compute_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> np.ndarray:
    """Compute 3x3 projective homography H mapping src_pts (K, 2) -> dst_pts (K, 2) (K >= 4)."""
    src = np.asarray(src_pts, dtype=np.float64)
    dst = np.asarray(dst_pts, dtype=np.float64)
    k = src.shape[0]
    if k < 4 or src.shape[1] != 2 or dst.shape != src.shape:
        raise ValueError("Homography requires K >= 4 corresponding 2D point pairs")
    A = np.zeros((2 * k, 8), dtype=np.float64)
    b = np.zeros(2 * k, dtype=np.float64)
    for i in range(k):
        u, v = src[i, 0], src[i, 1]
        x, y = dst[i, 0], dst[i, 1]
        A[2 * i] = [u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x]
        b[2 * i] = x
        A[2 * i + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y]
        b[2 * i + 1] = y
    if k == 4:
        h = _solve_linear_system(A, b)
    else:
        ata = A.T @ A + 1e-12 * np.eye(8)
        atb = A.T @ b
        h = _solve_linear_system(ata, atb)
    if h is None:
        raise ValueError("Degenerate chart corners: cannot compute homography")
    return np.array(
        [
            [h[0], h[1], h[2]],
            [h[3], h[4], h[5]],
            [h[6], h[7], 1.0],
        ],
        dtype=np.float64,
    )


def _apply_homography(H: np.ndarray, u: float, v: float) -> tuple[float, float]:
    w = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    if abs(w) < 1e-12:
        return (0.0, 0.0)
    x = (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / w
    y = (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / w
    return (float(x), float(y))


def _bilinear_sample(img: np.ndarray, nx: float, ny: float) -> tuple[float, float, float]:
    h, w, _ = img.shape
    fx = max(0.0, min(w - 1.0, nx * (w - 1.0)))
    fy = max(0.0, min(h - 1.0, ny * (h - 1.0)))
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    tx = fx - x0
    ty = fy - y0
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    p00 = img[y0, x0]
    p10 = img[y0, x1]
    p01 = img[y1, x0]
    p11 = img[y1, x1]
    r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0]
    g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1]
    b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2]
    return (float(r), float(g), float(b))


def is_convex_quad(corners: np.ndarray | list[tuple[float, float]], min_coord: float = -0.1, max_coord: float = 1.1) -> bool:
    """Return True if corners form a finite, in-bounds, strictly convex non-bowtie quadrilateral."""
    quad = np.asarray(corners, dtype=np.float64)
    if quad.shape != (4, 2) or not np.all(np.isfinite(quad)):
        return False
    if float(np.min(quad)) < min_coord or float(np.max(quad)) > max_coord:
        return False
    crosses: list[float] = []
    area2 = 0.0
    for i in range(4):
        x0, y0 = float(quad[i, 0]), float(quad[i, 1])
        x1, y1 = float(quad[(i + 1) % 4, 0]), float(quad[(i + 1) % 4, 1])
        x2, y2 = float(quad[(i + 2) % 4, 0]), float(quad[(i + 2) % 4, 1])
        crosses.append((x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1))
        area2 += x0 * y1 - x1 * y0
    if abs(area2) * 0.5 < 1e-4:
        return False
    return all(c > 1e-6 for c in crosses) or all(c < -1e-6 for c in crosses)


def sample_chart_patches(
    image_rgb: np.ndarray,
    corners: np.ndarray | list[tuple[float, float]],
    rows: int = 4,
    cols: int = 6,
    inner_frac: float = 0.44,
    grid_samples: int = 9,
    idt: str = "srgb",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sample 24 chart patches via perspective homography using 25%-trimmed mean.

    corners: 4 normalized image coordinates [(x, y), ...] in TL, TR, BR, BL order
             corresponding to the outer bounds of the 4x6 patch grid.
    Returns:
        patches: (24, 3) trimmed-mean encoded RGB in [0, 1]
        clipped: (24,) bool mask flagging highlight-clipped or crushed patches
        stds:    (24,) float per-patch RGB standard deviation (uniformity diagnostic)
    """
    img = np.asarray(image_rgb, dtype=np.float64)
    if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 4 or img.shape[1] < 4:
        raise ValueError(f"Expected image (H, W, 3) with H, W >= 4, got {img.shape}")
    quad = np.asarray(corners, dtype=np.float64)
    if quad.shape != (4, 2):
        raise ValueError(f"Expected corners shape (4, 2), got {quad.shape}")
    if not is_convex_quad(quad):
        raise ValueError("corners must be a finite, in-bounds, strictly convex non-bowtie quadrilateral")

    unit_quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    H = compute_homography(unit_quad, quad)

    n_patches = rows * cols
    patches = np.zeros((n_patches, 3), dtype=np.float64)
    clipped = np.zeros(n_patches, dtype=bool)
    stds = np.zeros(n_patches, dtype=np.float64)

    margin = 0.5 * (1.0 - inner_frac)
    gs = max(3, int(grid_samples))
    n_pts = gs * gs
    trim_k = n_pts // 4
    is_display = idt.lower().strip() in DISPLAY_SPACES

    idx = 0
    for r in range(rows):
        for c in range(cols):
            rs = np.empty(n_pts, dtype=np.float64)
            gs_arr = np.empty(n_pts, dtype=np.float64)
            bs = np.empty(n_pts, dtype=np.float64)
            clip_hits = 0
            k = 0
            for sy in range(gs):
                fv = (r + margin + (sy + 0.5) / gs * inner_frac) / rows
                for sx in range(gs):
                    fu = (c + margin + (sx + 0.5) / gs * inner_frac) / cols
                    nx, ny = _apply_homography(H, fu, fv)
                    rv, gv, bv = _bilinear_sample(img, nx, ny)
                    rs[k] = rv
                    gs_arr[k] = gv
                    bs[k] = bv
                    if max(rv, gv, bv) >= 0.992:
                        clip_hits += 1
                    k += 1
            rs.sort()
            gs_arr.sort()
            bs.sort()
            sl = slice(trim_k, n_pts - trim_k)
            mr = float(np.mean(rs[sl]))
            mg = float(np.mean(gs_arr[sl]))
            mb = float(np.mean(bs[sl]))
            patches[idx] = [mr, mg, mb]
            stds[idx] = float(
                math.sqrt(
                    (float(np.var(rs[sl])) + float(np.var(gs_arr[sl])) + float(np.var(bs[sl]))) / 3.0
                )
            )
            hi_clip = max(mr, mg, mb) >= 0.985 or (clip_hits >= n_pts * 0.25)
            lo_clip = is_display and max(mr, mg, mb) <= 0.004
            clipped[idx] = bool(hi_clip or lo_clip)
            idx += 1

    return patches, clipped, stds


def _rotate_corners_90(corners: np.ndarray, steps_cw: int) -> np.ndarray:
    """Rotate 4 quad corners [TL, TR, BR, BL] by steps_cw * 90 deg clockwise."""
    s = steps_cw % 4
    order = [(0 - s) % 4, (1 - s) % 4, (2 - s) % 4, (3 - s) % 4]
    return corners[order].copy()


def _bilinear_sample_batch(img: np.ndarray, nx: np.ndarray, ny: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    fx = np.clip(nx * (w - 1.0), 0.0, w - 1.0)
    fy = np.clip(ny * (h - 1.0), 0.0, h - 1.0)
    x0 = np.floor(fx).astype(np.intp)
    y0 = np.floor(fy).astype(np.intp)
    x1 = np.minimum(w - 1, x0 + 1)
    y1 = np.minimum(h - 1, y0 + 1)
    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]
    return (
        (1.0 - tx) * (1.0 - ty) * img[y0, x0]
        + tx * (1.0 - ty) * img[y0, x1]
        + (1.0 - tx) * ty * img[y1, x0]
        + tx * ty * img[y1, x1]
    )


def _apply_homography_batch(H: np.ndarray, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = H[2, 0] * u + H[2, 1] * v + H[2, 2]
    safe = np.where(np.abs(w) > 1e-12, w, 1.0)
    x = np.where(np.abs(w) > 1e-12, (H[0, 0] * u + H[0, 1] * v + H[0, 2]) / safe, 0.0)
    y = np.where(np.abs(w) > 1e-12, (H[1, 0] * u + H[1, 1] * v + H[1, 2]) / safe, 0.0)
    return x, y


# Precomputed canonical 4x6 patch interior & mullion sample UV coordinates for fast scoring
def _build_score_uv_grids() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inner = 0.40
    margin = 0.5 * (1.0 - inner)
    gs = 5
    p_u = np.empty((24, gs * gs), dtype=np.float64)
    p_v = np.empty((24, gs * gs), dtype=np.float64)
    idx = 0
    for r in range(4):
        for c in range(6):
            k = 0
            for sy in range(gs):
                fv = (r + margin + (sy + 0.5) / gs * inner) / 4.0
                for sx in range(gs):
                    fu = (c + margin + (sx + 0.5) / gs * inner) / 6.0
                    p_u[idx, k] = fu
                    p_v[idx, k] = fv
                    k += 1
            idx += 1
    mu_list = []
    mv_list = []
    for r in range(1, 4):
        for c in range(6):
            mu_list.append((c + 0.5) / 6.0)
            mv_list.append(r / 4.0)
    for c in range(1, 6):
        for r in range(4):
            mu_list.append(c / 6.0)
            mv_list.append((r + 0.5) / 4.0)
    return p_u, p_v, np.array(mu_list, dtype=np.float64), np.array(mv_list, dtype=np.float64)


_SCORE_PU, _SCORE_PV, _SCORE_MU, _SCORE_MV = _build_score_uv_grids()
_UNIT_QUAD = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)


def _score_colorchecker_layout(
    disp_img: np.ndarray,
    corners: np.ndarray,
    ref_oklab: np.ndarray,
) -> float:
    """Vectorized ColorChecker 24 structural + colorimetric layout score."""
    if np.any(corners < -0.02) or np.any(corners > 1.02):
        return -1e6
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        p2 = corners[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if cross <= 1e-5:
            return -1e6

    H = compute_homography(_UNIT_QUAD, corners)
    px, py = _apply_homography_batch(H, _SCORE_PU, _SCORE_PV)
    samples = _bilinear_sample_batch(disp_img, px, py)  # (24, 25, 3)
    samples_sorted = np.sort(samples, axis=1)
    mid = samples_sorted[:, 6:19, :]  # 25% trimmed mean on 25 points
    patches = np.mean(mid, axis=1)
    stds = np.sqrt(np.mean(np.var(mid, axis=1), axis=-1))

    mx, my = _apply_homography_batch(H, _SCORE_MU, _SCORE_MV)
    m_rgb = _bilinear_sample_batch(disp_img, mx, my)
    mullion_mean = float(np.mean(0.2126 * m_rgb[:, 0] + 0.7152 * m_rgb[:, 1] + 0.0722 * m_rgb[:, 2]))

    lin = np.where(patches <= 0.04045, patches / 12.92, np.power((np.maximum(patches, 0.04045) + 0.055) / 1.055, 2.4))
    neu = lin[18:22]
    ref_neu_y = np.array([0.88, 0.59, 0.36, 0.19], dtype=np.float64)
    gains = np.zeros(3, dtype=np.float64)
    for ch in range(3):
        denom = float(np.sum(neu[:, ch] ** 2))
        gains[ch] = float(np.sum(neu[:, ch] * ref_neu_y) / max(denom, 1e-6)) if denom > 1e-6 else 1.0
        gains[ch] = max(0.2, min(8.0, gains[ch]))
    lin_wb = np.clip(lin * gains[None, :], 0.0, 1.5)
    ok = linear_to_oklab(lin_wb)

    patch_err = float(np.mean(np.sqrt(np.sum((ok - ref_oklab) ** 2, axis=-1))))
    neu_L = ok[18:24, 0]
    mono_steps = sum(1 for k in range(5) if neu_L[k] > neu_L[k + 1] + 0.015)
    neu_chroma = float(np.mean(np.hypot(ok[18:24, 1], ok[18:24, 2])))
    ramp_span = float(neu_L[0] - neu_L[5])
    chroma_mean = float(np.mean(np.hypot(ok[:18, 1], ok[:18, 2])))
    flat_penalty = float(np.mean(stds))
    patch_luma_med = float(np.median(0.2126 * patches[:, 0] + 0.7152 * patches[:, 1] + 0.0722 * patches[:, 2]))
    mullion_contrast = max(0.0, patch_luma_med - mullion_mean)

    score = (
        -3.6 * patch_err
        + 0.14 * mono_steps
        + 0.45 * min(ramp_span, 0.65)
        - 1.2 * neu_chroma
        + 0.35 * min(chroma_mean, 0.16)
        + 0.85 * min(mullion_contrast, 0.45)
        - 2.4 * flat_penalty
    )
    return float(score)


def _downsample_display(image_rgb: np.ndarray, idt: str, max_side: int = 240) -> np.ndarray:
    disp = apply_idt(image_rgb, idt=idt)
    h, w, _ = disp.shape
    scale = min(1.0, max_side / float(max(h, w)))
    if scale >= 0.999:
        return disp
    nw = max(24, int(round(w * scale)))
    nh = max(24, int(round(h * scale)))
    ys = np.linspace(0, h - 1, nh).astype(np.intp)
    xs = np.linspace(0, w - 1, nw).astype(np.intp)
    return disp[np.ix_(ys, xs)]


def _extract_patch_blobs(disp: np.ndarray, luma_thresh: float) -> list[tuple[float, float, float, float, float]]:
    """Find compact, low-gradient square-ish bright blobs above luma_thresh."""
    h, w, _ = disp.shape
    luma = 0.2126 * disp[:, :, 0] + 0.7152 * disp[:, :, 1] + 0.0722 * disp[:, :, 2]
    # Percentile-normalize luma so flat/dark shots separate patches from black mullions
    p05 = float(np.percentile(luma, 5))
    p95 = float(np.percentile(luma, 95))
    span = max(p95 - p05, 0.08)
    ln = np.clip((luma - p05) / span, 0.0, 1.0)

    # Local color gradient (max neighbor RGB difference)
    gx = np.zeros((h, w), dtype=np.float64)
    gy = np.zeros((h, w), dtype=np.float64)
    gx[:, 1:-1] = np.max(np.abs(disp[:, 2:] - disp[:, :-2]), axis=-1)
    gy[1:-1, :] = np.max(np.abs(disp[2:, :] - disp[:-2, :]), axis=-1)
    grad = np.maximum(gx, gy)

    mask = (ln > luma_thresh) & (grad < 0.16)
    visited = np.zeros((h, w), dtype=np.uint8)
    total_px = float(h * w)
    min_area = max(14, int(total_px * 0.0014))
    max_area = int(total_px * 0.065)

    blobs: list[tuple[float, float, float, float, float]] = []
    for y0 in range(h):
        for x0 in range(w):
            if not mask[y0, x0] or visited[y0, x0]:
                continue
            stack = [(x0, y0)]
            visited[y0, x0] = 1
            area = 0
            sx = 0.0
            sy = 0.0
            minx = maxx = x0
            miny = maxy = y0
            while stack:
                cx, cy = stack.pop()
                area += 1
                sx += cx
                sy += cy
                if cx < minx:
                    minx = cx
                if cx > maxx:
                    maxx = cx
                if cy < miny:
                    miny = cy
                if cy > maxy:
                    maxy = cy
                if cx > 0 and mask[cy, cx - 1] and not visited[cy, cx - 1]:
                    visited[cy, cx - 1] = 1
                    stack.append((cx - 1, cy))
                if cx + 1 < w and mask[cy, cx + 1] and not visited[cy, cx + 1]:
                    visited[cy, cx + 1] = 1
                    stack.append((cx + 1, cy))
                if cy > 0 and mask[cy - 1, cx] and not visited[cy - 1, cx]:
                    visited[cy - 1, cx] = 1
                    stack.append((cx, cy - 1))
                if cy + 1 < h and mask[cy + 1, cx] and not visited[cy + 1, cx]:
                    visited[cy + 1, cx] = 1
                    stack.append((cx, cy + 1))

            if area < min_area or area > max_area:
                continue
            bw = maxx - minx + 1
            bh = maxy - miny + 1
            aspect = bw / float(bh)
            fill = area / float(bw * bh)
            if 0.55 <= aspect <= 1.85 and fill >= 0.52:
                blobs.append((sx / area, sy / area, float(bw), float(bh), float(area)))
    return blobs


def _propose_quads_from_blobs(
    blobs: list[tuple[float, float, float, float, float]],
    w: int,
    h: int,
) -> list[np.ndarray]:
    """Recover 4x6 chart quad hypotheses via 2D lattice voting over candidate patch blobs."""
    n = len(blobs)
    if n < 8:
        return []
    pts = np.array([[b[0], b[1]] for b in blobs], dtype=np.float64)
    sizes = np.array([math.sqrt(b[4]) for b in blobs], dtype=np.float64)

    # Collect nearest-neighbor step vectors between similar-sized blobs
    steps: list[tuple[float, float, float, int]] = []
    for i in range(n):
        si = sizes[i]
        for j in range(n):
            if i == j:
                continue
            sj = sizes[j]
            if sj < 0.65 * si or sj > 1.55 * si:
                continue
            dx = pts[j, 0] - pts[i, 0]
            dy = pts[j, 1] - pts[i, 1]
            dist = math.hypot(dx, dy)
            if 1.05 * si <= dist <= 1.85 * si:
                # Canonicalize half-plane
                if dx < 0 or (abs(dx) < 1e-6 and dy < 0):
                    dx, dy = -dx, -dy
                steps.append((dx, dy, si, i))

    if len(steps) < 6:
        return []

    # Cluster step vectors into dominant basis directions
    clusters: list[list[float]] = []  # [sum_dx, sum_dy, sum_s, count]
    for dx, dy, si, _ in steps:
        placed = False
        for cl in clusters:
            cnt = cl[3]
            mx = cl[0] / cnt
            my = cl[1] / cnt
            if math.hypot(dx - mx, dy - my) <= 0.28 * math.hypot(mx, my):
                cl[0] += dx
                cl[1] += dy
                cl[2] += si
                cl[3] += 1.0
                placed = True
                break
        if not placed:
            clusters.append([dx, dy, si, 1.0])

    clusters.sort(key=lambda c: c[3], reverse=True)
    top_vecs = [(c[0] / c[3], c[1] / c[3], c[2] / c[3], int(c[3])) for c in clusters[:8]]

    quads: list[np.ndarray] = []
    seen_keys: set[tuple[int, int, int, int]] = set()

    for idx_a in range(len(top_vecs)):
        ux, uy, su, _ = top_vecs[idx_a]
        unorm = math.hypot(ux, uy)
        for idx_b in range(idx_a + 1, len(top_vecs)):
            vx, vy, sv, _ = top_vecs[idx_b]
            vnorm = math.hypot(vx, vy)
            ratio = unorm / max(vnorm, 1e-6)
            if ratio < 0.65 or ratio > 1.55:
                continue
            cos_th = (ux * vx + uy * vy) / max(unorm * vnorm, 1e-6)
            if abs(cos_th) > 0.42:  # require ~65..115 deg between grid axes
                continue

            # Ensure right-handed (u = right, v = down)
            if ux * vy - uy * vx < 0:
                vx, vy = -vx, -vy
            # Prefer u more horizontal than v
            if abs(ux) < abs(vx):
                ux, uy, vx, vy = vx, vy, ux, uy
                if ux < 0:
                    ux, uy = -ux, -uy
                if ux * vy - uy * vx < 0:
                    vx, vy = -vx, -vy

            det = ux * vy - uy * vx
            if abs(det) < 1e-6:
                continue

            # Try anchoring lattice on up to 6 well-connected blobs
            med_s = 0.5 * (su + sv)
            # Pick candidate origins whose blob size matches med_s
            orig_candidates = [k for k in range(n) if 0.65 * med_s <= sizes[k] <= 1.55 * med_s]
            best_inliers: list[tuple[int, int, int]] = []
            for orig in orig_candidates[:16]:
                ox, oy = pts[orig]
                mapped: dict[tuple[int, int], tuple[float, int]] = {}
                for k in range(n):
                    if sizes[k] < 0.55 * med_s or sizes[k] > 1.75 * med_s:
                        continue
                    rx = pts[k, 0] - ox
                    ry = pts[k, 1] - oy
                    fc = (rx * vy - ry * vx) / det
                    fr = (-rx * uy + ry * ux) / det
                    ic = int(round(fc))
                    ir = int(round(fr))
                    err = math.hypot(fc - ic, fr - ir)
                    if err <= 0.30:
                        prev = mapped.get((ic, ir))
                        if prev is None or err < prev[0]:
                            mapped[(ic, ir)] = (err, k)
                if len(mapped) > len(best_inliers):
                    best_inliers = [(ic, ir, v[1]) for (ic, ir), v in mapped.items()]

            if len(best_inliers) < 8:
                continue

            # Slide 6x4 and 4x6 windows over integer lattice coordinates
            ics = [t[0] for t in best_inliers]
            irs = [t[1] for t in best_inliers]
            inlier_map = {(t[0], t[1]): t[2] for t in best_inliers}
            for cols_g, rows_g in ((6, 4), (4, 6)):
                best_win: tuple[int, int, int] = (0, 0, 0)
                for c0 in range(min(ics) - 1, max(ics) - cols_g + 3):
                    for r0 in range(min(irs) - 1, max(irs) - rows_g + 3):
                        cnt = sum(
                            1
                            for dc in range(cols_g)
                            for dr in range(rows_g)
                            if (c0 + dc, r0 + dr) in inlier_map
                        )
                        if cnt > best_win[0]:
                            best_win = (cnt, c0, r0)
                cnt, c0, r0 = best_win
                if cnt < 8:
                    continue
                src_uv = []
                dst_xy = []
                for dc in range(cols_g):
                    for dr in range(rows_g):
                        k = inlier_map.get((c0 + dc, r0 + dr))
                        if k is not None:
                            src_uv.append([(dc + 0.5) / cols_g, (dr + 0.5) / rows_g])
                            dst_xy.append([pts[k, 0] / w, pts[k, 1] / h])
                try:
                    H = compute_homography(np.array(src_uv), np.array(dst_xy))
                except ValueError:
                    continue
                quad = np.array(
                    [
                        _apply_homography(H, 0.0, 0.0),
                        _apply_homography(H, 1.0, 0.0),
                        _apply_homography(H, 1.0, 1.0),
                        _apply_homography(H, 0.0, 1.0),
                    ],
                    dtype=np.float64,
                )
                # If 4x6 portrait lattice, rotate so [TL, TR] is the 6-patch long edge
                if cols_g == 4:
                    quad = _rotate_corners_90(quad, 1)
                key = (
                    int(round(quad[0, 0] * 25)),
                    int(round(quad[0, 1] * 25)),
                    int(round(quad[2, 0] * 25)),
                    int(round(quad[2, 1] * 25)),
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    quads.append(quad)
    return quads


def _polish_corners(
    disp_img: np.ndarray,
    corners: np.ndarray,
    ref_oklab: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Coordinate-descent polish snapping the 4 outer patch corners cleanly onto the 4x6 grid."""
    best = corners.copy()
    best_score = _score_colorchecker_layout(disp_img, best, ref_oklab)
    for step in (0.018, 0.008, 0.003):
        for _ in range(2):
            improved = False
            for idx in range(4):
                for axis in (0, 1):
                    for delta in (-step, step):
                        cand = best.copy()
                        cand[idx, axis] += delta
                        sc = _score_colorchecker_layout(disp_img, cand, ref_oklab)
                        if sc > best_score + 1e-5:
                            best = cand
                            best_score = sc
                            improved = True
            if not improved:
                break
    return best, best_score


def detect_chart_corners(
    image_rgb: np.ndarray,
    idt: str = "srgb",
) -> dict[str, Any]:
    """
    Deterministic zero-ML 24-patch ColorChecker detector.

    Returns dict with:
        corners: list of 4 [x, y] normalized corners [TL, TR, BR, BL] (Dark Skin TL -> Black BR)
        confidence: float in [0, 1]
        orientation_deg: 0 | 90 | 180 | 270
        method: "auto" | "fallback"
    """
    disp = _downsample_display(image_rgb, idt=idt, max_side=240)
    h, w, _ = disp.shape
    ref_oklab = linear_to_oklab(get_chart_target_linear("classic-2014"))

    candidates: list[np.ndarray] = []
    for thresh in (0.14, 0.22, 0.30):
        blobs = _extract_patch_blobs(disp, thresh)
        candidates.extend(_propose_quads_from_blobs(blobs, w, h))

    # Also add centered studio-crop hypotheses (handles full-frame studio chart scans)
    for mx, my in ((0.055, 0.085), (0.08, 0.11), (0.14, 0.16), (0.20, 0.22)):
        candidates.append(
            np.array(
                [[mx, my], [1.0 - mx, my], [1.0 - mx, 1.0 - my], [mx, 1.0 - my]],
                dtype=np.float64,
            )
        )

    best_quad = np.array([[0.12, 0.14], [0.88, 0.14], [0.88, 0.86], [0.12, 0.86]], dtype=np.float64)
    best_score = -1e9
    best_rot = 0

    for quad in candidates:
        for rot in (0, 2, 1, 3):
            q_rot = _rotate_corners_90(quad, rot)
            sc = _score_colorchecker_layout(disp, q_rot, ref_oklab)
            if sc > best_score:
                best_score = sc
                best_quad = q_rot
                best_rot = (rot * 90) % 360

    polished, final_score = _polish_corners(disp, best_quad, ref_oklab)
    # Map empirical layout score (~[-0.5 .. +1.2]) to calibrated [0, 1] confidence
    conf = float(np.clip((final_score + 0.15) / 1.15, 0.0, 1.0))
    method = "auto" if conf >= 0.42 else "fallback"
    if method == "fallback":
        polished = np.array([[0.12, 0.15], [0.88, 0.15], [0.88, 0.85], [0.12, 0.85]], dtype=np.float64)
        best_rot = 0

    return {
        "corners": [[float(p[0]), float(p[1])] for p in polished],
        "confidence": round(conf, 4),
        "orientation_deg": int(best_rot),
        "method": method,
    }


def _ccm_from_params(p: np.ndarray) -> np.ndarray:
    """Build row-sum-1 (white-preserving) 3x3 CCM from 6 off-diagonal params."""
    m01, m02, m10, m12, m20, m21 = [float(v) for v in p]
    return np.array(
        [
            [1.0 - m01 - m02, m01, m02],
            [m10, 1.0 - m10 - m12, m12],
            [m20, m21, 1.0 - m20 - m21],
        ],
        dtype=np.float64,
    )


def _det3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float(
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def tetra_min_determinant(corners_6x3: np.ndarray) -> float:
    """Minimum Jacobian determinant across all 6 tetrahedra (positive => bijective)."""
    red, grn, blu, cyn, mag, yel = corners_6x3
    wht = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    dets = (
        _det3(red, yel, wht),
        _det3(red, wht, mag),
        _det3(mag, wht, blu),
        _det3(wht, cyn, blu),
        _det3(wht, grn, cyn),
        _det3(yel, grn, wht),
    )
    return float(min(dets))


def apply_tetra_6vec(rgb: np.ndarray, corners_6x3: np.ndarray) -> np.ndarray:
    """
    Steve Yedlin 6-vector tetrahedral color shaper in scene-linear space.

    Positively homogeneous of degree 1 (exposure-invariant in HDR) and leaves
    the entire neutral axis (k, k, k) strictly invariant for all k.
    corners_6x3 order: [red, grn, blu, cyn, mag, yel].
    """
    arr = np.asarray(rgb, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape((-1, 3))
    r = flat[:, 0:1]
    g = flat[:, 1:2]
    b = flat[:, 2:3]

    wht = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    red, grn, blu, cyn, mag, yel = corners_6x3

    c_rg = flat[:, 0] > flat[:, 1]
    c_gb = flat[:, 1] > flat[:, 2]
    c_rb = flat[:, 0] > flat[:, 2]

    out = np.empty_like(flat)

    m1 = c_rg & c_gb  # r > g > b
    if np.any(m1):
        out[m1] = r[m1] * red + g[m1] * (yel - red) + b[m1] * (wht - yel)

    m2 = c_rg & (~c_gb) & c_rb  # r > b >= g
    if np.any(m2):
        out[m2] = r[m2] * red + g[m2] * (wht - mag) + b[m2] * (mag - red)

    m3 = c_rg & (~c_gb) & (~c_rb)  # b >= r > g
    if np.any(m3):
        out[m3] = r[m3] * (mag - blu) + g[m3] * (wht - mag) + b[m3] * blu

    m4_strict = (~c_rg) & (flat[:, 2] > flat[:, 1])  # b > g >= r
    if np.any(m4_strict):
        out[m4_strict] = r[m4_strict] * (wht - cyn) + g[m4_strict] * (cyn - blu) + b[m4_strict] * blu

    m5 = (~c_rg) & (flat[:, 2] <= flat[:, 1]) & (flat[:, 2] > flat[:, 0])  # g >= b > r
    if np.any(m5):
        out[m5] = r[m5] * (wht - cyn) + g[m5] * grn + b[m5] * (cyn - grn)

    m6 = (~c_rg) & (flat[:, 2] <= flat[:, 1]) & (flat[:, 2] <= flat[:, 0])  # g >= r >= b
    if np.any(m6):
        out[m6] = r[m6] * (yel - grn) + g[m6] * grn + b[m6] * (wht - yel)

    return out.reshape(orig_shape)


def _solve_ccm_lm(
    s1: np.ndarray,
    t_oklab: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    reg_lambda: float,
) -> np.ndarray:
    """Solve neutral-preserving 3x3 CCM via Levenberg-Marquardt directly in OKLab."""
    p = np.zeros(6, dtype=np.float64)
    w_sqrt = np.sqrt(weights[valid])
    s_v = s1[valid]
    t_v = t_oklab[valid]
    reg_sqrt = math.sqrt(max(reg_lambda, 1e-6))

    def residuals(params: np.ndarray) -> np.ndarray:
        M = _ccm_from_params(params)
        pred_ok = linear_to_oklab(s_v @ M.T)
        diff = (pred_ok - t_v) * w_sqrt[:, None]
        return np.concatenate([diff.ravel(), reg_sqrt * params])

    def is_safe(params: np.ndarray) -> bool:
        if np.max(np.abs(params)) > 1.25:
            return False
        M = _ccm_from_params(params)
        if min(M[0, 0], M[1, 1], M[2, 2]) < 0.35:
            return False
        det = float(np.linalg.det(M))
        if det < 0.35 or det > 3.5:
            return False
        return True

    r0 = residuals(p)
    cost = float(np.dot(r0, r0))
    mu = 1e-2
    eps = 1e-5
    n_res = len(r0)

    for _ in range(22):
        J = np.empty((n_res, 6), dtype=np.float64)
        for j in range(6):
            dp = np.zeros(6, dtype=np.float64)
            dp[j] = eps
            J[:, j] = (residuals(p + dp) - residuals(p - dp)) / (2.0 * eps)
        jtj = J.T @ J
        jtr = J.T @ r0
        accepted = False
        for _ in range(8):
            A = jtj + mu * (np.diag(np.maximum(np.diag(jtj), 1e-4)))
            step = _solve_linear_system(A, -jtr)
            if step is None:
                mu *= 5.0
                continue
            cand = p + step
            if is_safe(cand):
                rc = residuals(cand)
                cc = float(np.dot(rc, rc))
                if cc < cost:
                    p = cand
                    r0 = rc
                    improvement = cost - cc
                    cost = cc
                    mu = max(1e-5, mu * 0.4)
                    accepted = True
                    if improvement < 1e-9:
                        return _ccm_from_params(p)
                    break
            mu *= 4.0
        if not accepted:
            break
    return _ccm_from_params(p)


def _solve_tetra_lm(
    s2: np.ndarray,
    t_oklab: np.ndarray,
    valid: np.ndarray,
    weights: np.ndarray,
    reg_lambda: float,
) -> np.ndarray:
    """Solve invertibility-certified 6-vector tetrahedral residual in OKLab via LM."""
    d = np.zeros(18, dtype=np.float64)
    w_sqrt = np.sqrt(weights[valid])
    s_v = s2[valid]
    t_v = t_oklab[valid]
    reg_sqrt = math.sqrt(max(reg_lambda, 1e-6))

    def corners_from_d(vec: np.ndarray) -> np.ndarray:
        return _TETRA_IDENTITY + vec.reshape((6, 3))

    def residuals(vec: np.ndarray) -> np.ndarray:
        corners = corners_from_d(vec)
        pred_ok = linear_to_oklab(apply_tetra_6vec(s_v, corners))
        diff = (pred_ok - t_v) * w_sqrt[:, None]
        return np.concatenate([diff.ravel(), reg_sqrt * vec])

    def is_safe(vec: np.ndarray) -> bool:
        if np.max(np.abs(vec)) > 0.34:
            return False
        corners = corners_from_d(vec)
        if tetra_min_determinant(corners) < 0.30:
            return False
        # Keep primary/secondary luma positive so no channel folds luminance negative
        lumas = 0.2126 * corners[:, 0] + 0.7152 * corners[:, 1] + 0.0722 * corners[:, 2]
        if np.min(lumas) < 0.03:
            return False
        return True

    r0 = residuals(d)
    cost = float(np.dot(r0, r0))
    mu = 2e-2
    eps = 1e-5
    n_res = len(r0)

    for _ in range(24):
        J = np.empty((n_res, 18), dtype=np.float64)
        for j in range(18):
            dd = np.zeros(18, dtype=np.float64)
            dd[j] = eps
            J[:, j] = (residuals(d + dd) - residuals(d - dd)) / (2.0 * eps)
        jtj = J.T @ J
        jtr = J.T @ r0
        accepted = False
        for _ in range(8):
            A = jtj + mu * np.diag(np.maximum(np.diag(jtj), 1e-4))
            step = _solve_linear_system(A, -jtr)
            if step is None:
                mu *= 5.0
                continue
            cand = d + step
            if is_safe(cand):
                rc = residuals(cand)
                cc = float(np.dot(rc, rc))
                if cc < cost:
                    d = cand
                    r0 = rc
                    improvement = cost - cc
                    cost = cc
                    mu = max(1e-5, mu * 0.45)
                    accepted = True
                    if improvement < 1e-9:
                        return corners_from_d(d)
                    break
            mu *= 4.0
        if not accepted:
            break
    return corners_from_d(d)


def _apply_tone_flare(x: np.ndarray, black_offset: float, gamma: float) -> np.ndarray:
    """C1-smooth neutral flare & contrast-gamma correction pivoted at 18% gray."""
    arr = np.asarray(x, dtype=np.float64)
    if abs(black_offset) < 1e-9 and abs(gamma - 1.0) < 1e-9:
        return arr
    u = arr - black_offset
    knee = 0.003
    pivot = 0.18
    k_val = pivot * ((knee / pivot) ** gamma)
    k_slope = gamma * ((knee / pivot) ** (gamma - 1.0))
    return np.where(
        u >= knee,
        pivot * np.power(np.maximum(u, knee) / pivot, gamma),
        k_val + k_slope * (u - knee),
    )


def _fit_neutral_tone_and_gains(
    S: np.ndarray,
    T: np.ndarray,
    wb_mask: np.ndarray,
    tgt_luma: np.ndarray,
    tone_lock: bool,
) -> tuple[float, float, np.ndarray]:
    """Fit optional neutral black_offset & gamma (pivoted at 18%) + exposure/WB gains."""
    w_wb = 1.0 / np.square(np.maximum(tgt_luma[wb_mask], 0.02) + 0.06)

    def fit_gains(src_lin: np.ndarray) -> np.ndarray:
        gains = np.ones(3, dtype=np.float64)
        for ch in range(3):
            sc = src_lin[wb_mask, ch]
            tc = T[wb_mask, ch]
            denom = float(np.sum(w_wb * sc * sc))
            if denom > 1e-12:
                gains[ch] = float(np.clip(np.sum(w_wb * sc * tc) / denom, 0.05, 20.0))
        return gains

    if not tone_lock or int(np.sum(wb_mask)) < 4:
        return 0.0, 1.0, fit_gains(S)

    t_ok_neu = linear_to_oklab(T[wb_mask])
    best_b0 = 0.0
    best_gamma = 1.0
    best_gains = fit_gains(S)
    best_err = float(np.sum((linear_to_oklab(S[wb_mask] * best_gains[None, :]) - t_ok_neu) ** 2))

    # Coarse grid + local refinement (identical deterministic steps in Python & TS)
    for b0 in np.linspace(-0.025, 0.025, 11):
        for gm in np.linspace(0.75, 1.35, 13):
            st = _apply_tone_flare(S, float(b0), float(gm))
            if np.any(st[wb_mask] <= 1e-4):
                continue
            gains = fit_gains(st)
            pred_ok = linear_to_oklab(st[wb_mask] * gains[None, :])
            err = float(np.sum((pred_ok - t_ok_neu) ** 2)) + 0.002 * ((float(gm) - 1.0) ** 2) + 0.4 * (float(b0) ** 2)
            if err < best_err:
                best_err = err
                best_b0 = float(b0)
                best_gamma = float(gm)
                best_gains = gains

    for step_b, step_g in ((0.0025, 0.025), (0.0008, 0.008)):
        for db in (-step_b, 0.0, step_b):
            nb = float(np.clip(best_b0 + db, -0.028, 0.028))
            for dg in (-step_g, 0.0, step_g):
                ng = float(np.clip(best_gamma + dg, 0.72, 1.38))
                st = _apply_tone_flare(S, nb, ng)
                if np.any(st[wb_mask] <= 1e-4):
                    continue
                gains = fit_gains(st)
                pred_ok = linear_to_oklab(st[wb_mask] * gains[None, :])
                err = float(np.sum((pred_ok - t_ok_neu) ** 2)) + 0.002 * ((ng - 1.0) ** 2) + 0.4 * (nb ** 2)
                if err < best_err - 1e-10:
                    best_err = err
                    best_b0 = nb
                    best_gamma = ng
                    best_gains = gains

    return best_b0, best_gamma, best_gains


@dataclass(frozen=True)
class ChartMatchModel:
    src_idt: str
    dst_space: str
    target: str
    highlight_rolloff: bool
    strength: float
    black_offset: float
    tone_gamma: float
    exposure_ev: float
    exposure_gain: float
    wb_gains: tuple[float, float, float]
    ccm: np.ndarray  # (3, 3)
    use_tetra: bool
    tetra_corners: np.ndarray  # (6, 3) [red, grn, blu, cyn, mag, yel]
    tetra_min_det: float
    ccm_det: float
    mean_de00_before: float
    mean_de00_after: float
    max_de00_before: float
    max_de00_after: float
    skin_de00_before: float
    skin_de00_after: float
    neutral_de00_before: float
    neutral_de00_after: float
    clipped_indices: tuple[int, ...]
    patches: tuple[dict[str, Any], ...]


def apply_chart_linear(lin_709: np.ndarray, model: ChartMatchModel) -> np.ndarray:
    """Apply scene-linear Tone/Flare + Exposure + WB + 3x3 CCM + 6-Vector Tetrahedral Residual."""
    x = _apply_tone_flare(lin_709, model.black_offset, model.tone_gamma)
    gains = np.array(model.wb_gains, dtype=np.float64) * float(model.exposure_gain)
    x = x * gains
    x = x @ model.ccm.T
    if model.use_tetra:
        x = apply_tetra_6vec(x, model.tetra_corners)
    return x


def apply_chart_transform(rgb: np.ndarray, model: ChartMatchModel) -> np.ndarray:
    """Apply full end-to-end camera OETF -> scene-linear calibration -> target OETF."""
    src = np.asarray(rgb, dtype=np.float64)
    lin_in = decode_scene_linear(src, space=model.src_idt)
    lin_out = apply_chart_linear(lin_in, model)
    cal = encode_scene_linear(
        lin_out,
        space=model.dst_space,
        highlight_rolloff=model.highlight_rolloff,
    )
    if model.strength < 1.0:
        cal = (1.0 - model.strength) * np.clip(src, 0.0, 1.0) + model.strength * cal
    return np.clip(cal, 0.0, 1.0)


def bake_chart_lut(
    model: ChartMatchModel,
    size: int = 33,
    trim: ColoristTrim | None = None,
) -> np.ndarray:
    """Bake ChartMatchModel into a (N, N, N, 3) 3D LUT with 0% display-space inversions."""
    ident = identity_lut(size)
    lut = apply_chart_transform(ident, model)
    is_display_in = model.src_idt in DISPLAY_SPACES
    is_display_out = model.dst_space in DISPLAY_SPACES
    if is_display_in and is_display_out:
        lut = _project_monotone_lattice(lut, max_iters=48)
    if not _is_identity_trim(trim):
        lut = apply_colorist_trim(lut, trim, enforce_monotone=(is_display_in and is_display_out))
    return np.clip(lut, 0.0, 1.0)


def solve_chart_match(
    src_patches: np.ndarray,
    src_idt: str = "srgb",
    dst_space: str = "srgb",
    target: str = "classic-2014",
    ref_patches: np.ndarray | None = None,
    ref_idt: str | None = None,
    src_clipped: np.ndarray | None = None,
    ref_clipped: np.ndarray | None = None,
    use_tetra: bool = True,
    tone_lock: bool | None = None,
    highlight_rolloff: bool | None = None,
    regularization: float = 0.01,
    strength: float = 1.0,
    size: int = 33,
    trim: ColoristTrim | None = None,
) -> tuple[ChartMatchModel, np.ndarray]:
    """
    Solve scene-linear Tone/Flare + Exposure/WB + Neutral-Preserving 3x3 CCM +
    6-Vector Tetrahedral Residual from 24 ColorChecker patches.
    """
    src_key = src_idt.lower().strip()
    dst_key = dst_space.lower().strip()
    if src_key not in SUPPORTED_IDTS:
        raise ValueError(f"Unsupported src_idt '{src_idt}'")
    if dst_key not in SUPPORTED_IDTS:
        raise ValueError(f"Unsupported dst_space '{dst_space}'")

    src_arr = np.asarray(src_patches, dtype=np.float64)
    if src_arr.shape != (24, 3):
        raise ValueError(f"Expected src_patches shape (24, 3), got {src_arr.shape}")
    if not np.all(np.isfinite(src_arr)):
        raise ValueError("src_patches contains non-finite values")

    reg = float(np.clip(regularization, 1e-4, 1.0))
    str_v = float(np.clip(strength, 0.0, 1.0))
    if highlight_rolloff is None:
        rolloff = (src_key not in DISPLAY_SPACES) and (dst_key in DISPLAY_SPACES)
    else:
        rolloff = bool(highlight_rolloff)
    use_tone_lock = (src_key in DISPLAY_SPACES) if tone_lock is None else bool(tone_lock)

    src_clip = (
        np.asarray(src_clipped, dtype=bool)
        if src_clipped is not None
        else (np.max(src_arr, axis=-1) >= 0.985)
    )

    if ref_patches is not None:
        ref_key = (ref_idt or dst_key).lower().strip()
        if ref_key not in SUPPORTED_IDTS:
            raise ValueError(f"Unsupported ref_idt '{ref_idt}'")
        ref_arr = np.asarray(ref_patches, dtype=np.float64)
        if ref_arr.shape != (24, 3):
            raise ValueError(f"Expected ref_patches shape (24, 3), got {ref_arr.shape}")
        if not np.all(np.isfinite(ref_arr)):
            raise ValueError("ref_patches contains non-finite values")
        ref_clip = (
            np.asarray(ref_clipped, dtype=bool)
            if ref_clipped is not None
            else (np.max(ref_arr, axis=-1) >= 0.985)
        )
        T = decode_scene_linear(ref_arr, space=ref_key)
        target_name = "custom"
    else:
        ref_clip = np.zeros(24, dtype=bool)
        T = get_chart_target_linear(target)
        target_name = target.lower().strip()

    S = decode_scene_linear(src_arr, space=src_key)
    clipped = src_clip | ref_clip
    src_luma = 0.2126 * S[:, 0] + 0.7152 * S[:, 1] + 0.0722 * S[:, 2]
    tgt_luma = 0.2126 * T[:, 0] + 0.7152 * T[:, 1] + 0.0722 * T[:, 2]
    valid = (~clipped) & (src_luma > 0.002) & (tgt_luma > 0.002)
    if int(np.sum(valid)) < 6:
        valid = np.ones(24, dtype=bool)

    # Stage 1: Neutral Tone/Flare + Exposure + WB lock on valid neutral ramp (18..23)
    neu_mask = np.zeros(24, dtype=bool)
    neu_mask[18:24] = True
    wb_mask = valid & neu_mask
    if int(np.sum(wb_mask)) < 2:
        wb_mask = valid

    black_offset, tone_gamma, raw_gains = _fit_neutral_tone_and_gains(
        S, T, wb_mask, tgt_luma, tone_lock=use_tone_lock
    )
    exp_gain = float((raw_gains[0] * raw_gains[1] * raw_gains[2]) ** (1.0 / 3.0))
    exposure_ev = float(math.log2(max(exp_gain, 1e-6)))
    wb_gains = (
        float(raw_gains[0] / exp_gain),
        float(raw_gains[1] / exp_gain),
        float(raw_gains[2] / exp_gain),
    )
    S1 = _apply_tone_flare(S, black_offset, tone_gamma) * raw_gains[None, :]

    weights = np.ones(24, dtype=np.float64)
    weights[0:2] = 1.5
    weights[18:24] = 1.5
    t_oklab = linear_to_oklab(T)

    # Stage 2: Neutral-preserving 3x3 CCM in OKLab
    ccm = _solve_ccm_lm(S1, t_oklab, valid, weights, reg_lambda=reg * 0.25)
    S2 = S1 @ ccm.T

    # Stage 3: Invertibility-certified 6-vector Tetrahedral Residual Shaper
    if use_tetra:
        tetra_corners = _solve_tetra_lm(S2, t_oklab, valid, weights, reg_lambda=max(reg, 0.004) * 0.55)
        S3 = apply_tetra_6vec(S2, tetra_corners)
    else:
        tetra_corners = _TETRA_IDENTITY.copy()
        S3 = S2

    lab_src = linear_rgb_to_lab(S)
    lab_cal = linear_rgb_to_lab(S3)
    lab_tgt = linear_rgb_to_lab(T)
    de_before = ciede2000(lab_src, lab_tgt)
    de_after = ciede2000(lab_cal, lab_tgt)

    xy_src = linear_rgb_to_xy(S)
    xy_cal = linear_rgb_to_xy(S3)
    xy_tgt = linear_rgb_to_xy(T)

    disp_src = np.clip(linear_to_srgb(np.clip(S, 0.0, 1.0)), 0.0, 1.0)
    disp_cal = np.clip(linear_to_srgb(np.clip(S3, 0.0, 1.0)), 0.0, 1.0)
    disp_tgt = np.clip(linear_to_srgb(np.clip(T, 0.0, 1.0)), 0.0, 1.0)

    patch_audits: list[dict[str, Any]] = []
    for i in range(24):
        patch_audits.append(
            {
                "index": i,
                "name": CHART_PATCH_NAMES[i],
                "src_display_rgb": [float(v) for v in disp_src[i]],
                "corrected_display_rgb": [float(v) for v in disp_cal[i]],
                "target_display_rgb": [float(v) for v in disp_tgt[i]],
                "src_xy": [float(xy_src[i, 0]), float(xy_src[i, 1])],
                "corrected_xy": [float(xy_cal[i, 0]), float(xy_cal[i, 1])],
                "target_xy": [float(xy_tgt[i, 0]), float(xy_tgt[i, 1])],
                "de00_before": float(de_before[i]),
                "de00_after": float(de_after[i]),
                "clipped": bool(clipped[i]),
                "valid": bool(valid[i]),
            }
        )

    valid_idx = np.where(valid)[0]
    skin_idx = [i for i in (0, 1) if valid[i]] or [0, 1]
    neu_idx = [i for i in range(18, 24) if valid[i]] or list(range(18, 24))

    model = ChartMatchModel(
        src_idt=src_key,
        dst_space=dst_key,
        target=target_name,
        highlight_rolloff=rolloff,
        strength=str_v,
        black_offset=black_offset,
        tone_gamma=tone_gamma,
        exposure_ev=exposure_ev,
        exposure_gain=exp_gain,
        wb_gains=wb_gains,
        ccm=ccm,
        use_tetra=bool(use_tetra),
        tetra_corners=tetra_corners,
        tetra_min_det=tetra_min_determinant(tetra_corners),
        ccm_det=float(np.linalg.det(ccm)),
        mean_de00_before=float(np.mean(de_before[valid_idx])),
        mean_de00_after=float(np.mean(de_after[valid_idx])),
        max_de00_before=float(np.max(de_before[valid_idx])),
        max_de00_after=float(np.max(de_after[valid_idx])),
        skin_de00_before=float(np.mean(de_before[skin_idx])),
        skin_de00_after=float(np.mean(de_after[skin_idx])),
        neutral_de00_before=float(np.mean(de_before[neu_idx])),
        neutral_de00_after=float(np.mean(de_after[neu_idx])),
        clipped_indices=tuple(int(i) for i in np.where(clipped)[0]),
        patches=tuple(patch_audits),
    )

    lut = bake_chart_lut(model, size=size, trim=trim)
    return model, lut


def solve_chart_from_image(
    image_rgb: np.ndarray,
    corners: np.ndarray | list[tuple[float, float]] | None = None,
    src_idt: str = "srgb",
    dst_space: str = "srgb",
    target: str = "classic-2014",
    ref_image_rgb: np.ndarray | None = None,
    ref_corners: np.ndarray | list[tuple[float, float]] | None = None,
    ref_idt: str | None = None,
    use_tetra: bool = True,
    tone_lock: bool | None = None,
    highlight_rolloff: bool | None = None,
    regularization: float = 0.01,
    strength: float = 1.0,
    size: int = 33,
    trim: ColoristTrim | None = None,
) -> tuple[ChartMatchModel, np.ndarray, dict[str, Any]]:
    """Detect (if corners omitted), sample 24 patches, and solve scene-linear calibration."""
    det = (
        detect_chart_corners(image_rgb, idt=src_idt)
        if corners is None
        else {
            "corners": [[float(p[0]), float(p[1])] for p in corners],
            "confidence": 1.0,
            "orientation_deg": 0,
            "method": "manual",
        }
    )
    src_patches, src_clipped, _ = sample_chart_patches(image_rgb, det["corners"], idt=src_idt)

    ref_patches = None
    ref_clipped = None
    if ref_image_rgb is not None:
        r_idt = ref_idt or dst_space
        r_det = (
            detect_chart_corners(ref_image_rgb, idt=r_idt)
            if ref_corners is None
            else {"corners": [[float(p[0]), float(p[1])] for p in ref_corners]}
        )
        ref_patches, ref_clipped, _ = sample_chart_patches(ref_image_rgb, r_det["corners"], idt=r_idt)

    model, lut = solve_chart_match(
        src_patches=src_patches,
        src_idt=src_idt,
        dst_space=dst_space,
        target=target,
        ref_patches=ref_patches,
        ref_idt=ref_idt,
        src_clipped=src_clipped,
        ref_clipped=ref_clipped,
        use_tetra=use_tetra,
        tone_lock=tone_lock,
        highlight_rolloff=highlight_rolloff,
        regularization=regularization,
        strength=strength,
        size=size,
        trim=trim,
    )
    return model, lut, det
