# lut-match

Fit smooth Adobe `.cube` 3D LUTs (`17³` / `33³` / `65³`), DaVinci Resolve `.dctl` transforms, Adobe Lightroom/ACR `.xmp` Creative Profiles, and Level-8 HaldCLUT PNGs from reference stills or a 24-patch ColorChecker chart in Python, with batch folder grading.

![lut-match showcase](https://raw.githubusercontent.com/Lumonopolis/lut-match/main/docs/assets/hero-compare.png)

- **Browser Studio (zero install):** https://lumonopolis.github.io/lut-match/
- **Source & Benchmarks:** https://github.com/Lumonopolis/lut-match

## Quickstart

```bash
pip install lut-match

# Match a 24-patch ColorChecker in scene-linear space -> Resolve-Free .cube + Resolve-Studio .dctl
lut-match chart --src slog3_chart.png --src-idt slog3 --dst-space rec709 \
  -o match.cube --dctl match.dctl --json

# Match B-Cam chart directly to A-Cam chart (ColorChecker Classic / Passport / Video)
lut-match chart --src bcam.png --src-idt clog3 --ref acam.png --ref-idt slog3 \
  --dst-space slog3 -o b2a.cube --dctl b2a.dctl

# Fit a 33^3 .cube LUT + Adobe Lightroom .xmp Creative Profile + HaldCLUT from stills
lut-match fit --src shot.png --ref look1.jpg --ref look2.jpg -o grade.cube --xmp grade.xmp --hald grade_hald8.png

# Apply to one image, batch-grade a whole folder, or inspect a .cube / .xmp LUT
lut-match apply --lut grade.cube --in shot.png --out graded.png
lut-match batch --lut grade.cube --in-dir ./stills --out-dir ./graded --suffix _graded --recursive
lut-match inspect --lut grade.cube
```

```python
from lut_match import (
    ColoristTrim,
    apply_lut,
    load_image,
    save_cube,
    save_dctl,
    save_xmp_profile,
    solve_chart_from_image,
    solve_lut,
)

# Scene-linear 24-patch ColorChecker calibration (auto-detects corners)
chart_img = load_image("slog3_chart.png")
model, chart_lut, det = solve_chart_from_image(
    chart_img,
    src_idt="slog3",
    dst_space="rec709",
    target="classic-2014",
    size=33,
)
save_dctl(model, "match.dctl", title="S-Log3 to Rec.709")
save_cube(chart_lut, "match.cube", title="S-Log3 to Rec.709")

# Reference-still look transfer with post-fit 3-way trim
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

Supports 11 published camera spaces (`srgb`, `rec709`, `apple-log`, `slog3`, `clog2`, `clog3`, `vlog`, `logc3`, `logc4`, `redlog3g10`, `davinci-intermediate`), automatic 24-patch ColorChecker detection, neutral-preserving 3×3 CCM + invertibility-certified 6-vector tetrahedral solver (`0` foldings, `min det >= 0.30`), single/multi-still pooling, post-fit 3-way trim, and `0.00%` lattice inversions in sRGB/Rec.709 working space.
