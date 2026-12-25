# lut-match

Fit smooth, zero-inversion Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`), Adobe Lightroom/ACR `.xmp` Creative Profiles, and Level-8 HaldCLUT PNGs from one or more reference stills in Python, with batch folder grading.

![lut-match showcase](https://raw.githubusercontent.com/Lumonopolis/lut-match/main/docs/assets/hero-compare.png)

- **Browser Studio (zero install):** https://lumonopolis.github.io/lut-match/
- **Source & Benchmarks:** https://github.com/Lumonopolis/lut-match

## Quickstart

```bash
pip install lut-match

# Fit a 33^3 .cube LUT + Adobe Lightroom .xmp Creative Profile + HaldCLUT
lut-match fit --src shot.png --ref look1.jpg --ref look2.jpg -o grade.cube --xmp grade.xmp --hald grade_hald8.png

# Single-still look transfer with Sony S-Log3 IDT and post-fit colorist trim
lut-match fit --src slog3_clip.png --ref film_still.jpg -o print.cube --idt slog3 --contrast 0.12 --temp 0.10

# Apply to one image, batch-grade a whole folder, or inspect a .cube / .xmp LUT
lut-match apply --lut grade.cube --in shot.png --out graded.png
lut-match batch --lut grade.cube --in-dir ./stills --out-dir ./graded --suffix _graded --recursive
lut-match inspect --lut grade.cube
```

```python
from lut_match import ColoristTrim, apply_lut, load_image, save_cube, save_xmp_profile, solve_lut

src = load_image("shot.png")
ref = load_image("film_still.jpg")
lut = solve_lut(
    src,
    ref,
    size=33,
    mode="balanced",
    skin_protect=0.5,
    idt="srgb",
    trim=ColoristTrim(contrast=0.12, shadow_tint=(-0.015, -0.02), high_tint=(0.015, 0.02)),
)
save_cube(lut, "grade.cube", title="my-grade")
save_xmp_profile(lut, "grade.xmp", title="My Grade", group="lut-match")
graded = apply_lut(src, lut)
```

Supports 6 Input Device Transforms (`srgb`, `rec709`, `apple-log`, `slog3`, `vlog`, `clog3`), content-invariant single-still & multi-still pooling, post-fit 3-way `ColoristTrim`, and `0.00%` monotonicity inversions in sRGB/Rec.709 working space.
