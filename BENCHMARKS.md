# lut-match Benchmarks & Verification

Full quantitative evaluation, hands-on OSS rival comparison, visual contact sheets, and Python ↔ TypeScript parity verification for `lut-match` `v0.4.0`.

## 1. Real-Photo Kodak-24 Benchmark (24 Photographs × 15 Cinematic LUTs)

Evaluated on held-out real photographs from the public-domain Kodak-24 suite using content-invariant OKLab decomposition (film endpoint curve + origin-anchored narrow-chroma neutral split-toning + shared-hue saturation ratio + `k=1..3` Fourier hue-harmonic residual + cyclic PAVA monotone lattice projection; [bench/run_kodak_bench.py](bench/run_kodak_bench.py), [bench/results_kodak.json](bench/results_kodak.json)). Every table includes the no-op `identity` (or `idt_only`) baseline explicitly.

### Paired Look Recovery (`src = A, ref = LUT_k(A) → held-out photo C`, 90 trials)

| Method | ΔE00 ↓ | Skin ΔE00 ↓ | Roughness ↓ | Inversion % |
| --- | ---: | ---: | ---: | ---: |
| **lut-match** | **1.430** | 2.480 | 0.01732 | **0.0000%** |
| mkl_oklab | 1.502 | 1.410 | 0.01955 | 4.0357% |
| hm_mvgd_hm | 1.528 | **1.271** | 0.01098 | 2.5637% |
| mkl_rgb | 1.827 | 1.586 | **0.00819** | 6.8060% |
| hist_match | 2.419 | 2.226 | 0.01014 | 0.0000% |
| reinhard_lab | 2.777 | 2.477 | 0.02160 | 4.4853% |
| identity | 5.987 | 5.588 | 0.00000 | 0.0000% |

### Unbiased Multi-Still Look Transfer (`src = [A1..A5], refs = [LUT_k(B1..B5)] → held-out photo C`, 180 trials)

Evaluated across 12 seeded random disjoint splits of Kodak-24 (5 ungraded source photos, 5 graded reference photos, 1 held-out test photo), with every baseline pooling the exact same 5 source and 5 reference photos symmetrically:

| Method | ΔE00 ↓ | Skin ΔE00 ↓ | Roughness ↓ | Inversion % |
| --- | ---: | ---: | ---: | ---: |
| **lut-match** | **4.164** | **4.207** | **0.00479** | **0.0000%** |
| identity | 6.099 | 5.511 | 0.00000 | 0.0000% |
| reinhard_lab | 7.189 | 8.100 | 0.03267 | 5.9579% |
| mkl_oklab | 7.302 | 8.417 | 0.02972 | 5.9420% |
| mkl_rgb | 7.983 | 9.129 | 0.01022 | 7.8260% |
| hist_match | 9.132 | 8.174 | 0.04025 | 0.0000% |
| hm_mvgd_hm | 9.584 | 9.708 | 0.03549 | 5.1348% |

### Single-Still Cross-Scene Transfer (`src = A, ref = LUT_k(B) → held-out photo C`, 90 trials)

Both `Balanced` (`-15.0%` vs Identity) and `Creative` (`-11.7%` vs Identity) now decisively outperform doing nothing while cutting error by `59.6%` (`66.2%` on skin) versus the strongest statistical transfer baseline:

| Method | Cross ΔE00 ↓ | Skin ΔE00 ↓ | Skin Hue Err ↓ | Roughness ↓ | Inversion % |
| --- | ---: | ---: | ---: | ---: | ---: |
| **lut-match (`balanced`)** | **5.089** | **4.855** | 8.61° | **0.00481** | **0.0000%** |
| **lut-match (`creative`)** | **5.288** | **5.062** | 10.99° | 0.00583 | **0.0000%** |
| identity | 5.987 | 5.588 | **7.82°** | 0.00000 | 0.0000% |
| reinhard_lab | 12.590 | 15.600 | 32.10° | 0.05564 | 8.4572% |
| mkl_oklab | 12.886 | 15.638 | 34.52° | 0.05576 | 10.5218% |
| hist_match | 13.652 | 14.779 | 32.94° | 0.05681 | 0.0000% |
| hm_mvgd_hm | 13.673 | 14.360 | 34.81° | 0.05297 | 5.4336% |
| mkl_rgb | 13.834 | 16.169 | 35.85° | 0.02004 | 11.8536% |

### Kodak photos encoded as S-Log3 → Graded Display Look (`src = S-Log3(A), ref = LUT_k(B) → held-out S-Log3(C)`, 90 trials)

We evaluated a single baked `33³` `.cube` LUT (`idt="slog3"`) on held-out Kodak photos converted to Sony S-Log3 / S-Gamut3.Cine:

| Method | ΔE00 ↓ | Skin ΔE00 ↓ |
| --- | ---: | ---: |
| **lut-match (`balanced`)** | **5.169** | **4.871** |
| **lut-match (`creative`)** | **5.398** | **5.119** |
| idt_only (Rec.709 CST, no look) | 6.000 | 5.587 |
| reinhard_lab (post-IDT) | 12.631 | 15.622 |
| mkl_oklab (post-IDT) | 12.909 | 15.660 |

### Visual Contact Sheets

- [Paired look recovery contact sheet](qa/kodak-paired-check.png)
- [Unbiased 5-still transfer vs Reinhard contact sheet](qa/kodak-multi-check.png)
- [Single-still Balanced vs Creative transfer contact sheet](qa/kodak-creative-check.png)

## 2. Synthetic 16-Scene Reproducible Suite (`bench/run_bench.py`)

Self-contained benchmark requiring no external image downloads ([bench/results.json](bench/results.json)):

- **Paired look recovery (90 trials):** `1.289` ΔE00 (`-77.7%` vs `identity` `5.770`, beats `mkl_oklab` `1.292` with `0.0000%` inversions vs `3.78%`).
- **Unbiased 5-still transfer (180 trials):** `4.562` ΔE00 (`-22.8%` vs `identity` `5.911`, `-51.7%` vs best pooled baseline `reinhard_lab` `9.451`, `0.0000%` inversions).
- **Single-still cross-scene & adversarial robustness (90 cross + 45 adversarial trials):** `4.988` cross ΔE00 (`-13.6%` vs `identity` `5.770`, `-75.5%` vs `hist_match` `20.328`), `4.208` adversarial skin ΔE00 (`-22.7%` vs `identity` `5.447`, `-76.7%` vs `reinhard_lab` `18.050`), `0.00449` roughness (`-81.8%` vs `mkl_rgb`), `0.0000%` inversions.

## 3. Hands-On Comparison vs Existing Open-Source Tools

Inspected directly against source code and workflows of comparable open-source repositories:

| Tool | License | Unrelated Still → LUT | Zero-Inversion 3D Cube | Live Video & 3D Lattice Studio | Lightroom `.xmp` | Camera Log IDTs |
| --- | --- | --- | --- | --- | --- | --- |
| **lut-match `v0.4.0`** | **MIT** | **Yes** (`5.09` ΔE00, beats Identity) | **Yes** (`0.00%` PAVA) | **Yes** (60 fps WebGL2 + 3-way wheels) | **Yes** (`32³` DNG RGBTable) | **11** (`srgb`, `rec709`, Apple/S/C2/C3/V/LogC3/4/RED/DWG) |
| `hahnec/color-matcher` | GPL-3.0 | Pixel transfer only (`12.6–13.8` ΔE00) | No (`5–12%` inversions) | No | No | No |
| `ozwaldorf/lutgen-rs` | MIT | Discrete palette themes only | No | No | No | No |
| `cameramanben/LUTCalc` | GPL-2.0 | No (technical camera math only) | N/A | Static preview | No | Yes (extensive) |
| `illuminascent/img2lut` | GPL-3.0 | No (requires synthetic grid pass) | No | No | No | No |

## 4. Python ↔ TypeScript Parity (All 11 IDTs, Trim & `.xmp` Cross-Codec)

Verified by `python bench/verify_py_ts_parity.py` across all 11 camera spaces (`srgb`, `rec709`, `apple-log`, `slog3`, `clog2`, `clog3`, `vlog`, `logc3`, `logc4`, `redlog3g10`, `davinci-intermediate`), `balanced`/`creative`, multi-still, adversarial neon-red, and full 11-parameter `ColoristTrim`:

- **Max entry abs diff:** `< 1e-6` across all 11 IDTs (`2.98e-08` to `5.87e-08` on base cases; `2.18e-07` with full `ColoristTrim`)
- **Steady-state Node V8 `33³` solve latency:** `17–44 ms` (`< 2 ms` for post-fit `applyColoristTrim`)
- **sRGB & Rec.709 monotonicity inversions:** `0` across all cases
- **Adobe Lightroom `.xmp` cross-codec parity:** Python-serialized `.xmp` decoded cleanly by zero-dep TS `parseXmpProfile` and TS-serialized `.xmp` decoded cleanly by Python `zlib.decompress` + `parse_xmp_profile` with `<= 1/65535` (`1.53e-05`) 16-bit precision

## 5. Scene-Linear 24-Patch ColorChecker Benchmark (`bench/run_chart_bench.py`)

Evaluated across 1 native real-camera Public Domain ColorChecker photograph (*Portrait CC*), 1 PD ColorChecker photograph re-encoded through a simulated 3800K Sony S-Log3 sensor model (*Chart S-Log3*), and 7 synthetic multi-camera cinema patch scenarios (`bench/results_chart.json`). Each category is labeled explicitly: the 7 synthetic scenarios test forward-model recovery and edge traps (clipped white patch, 180° flipped chart, mixed LED/tungsten spikes, and B→A log transfer), *Chart S-Log3* tests full auto-detection + scene-linear Log decoding on real chart geometry under a simulated S-Log3 encode, and *Portrait CC* measures unconstrained real-camera accuracy.

We compare pure technical CST (`Before`), naive unconstrained 3×3 least squares (equivalent to `dctl-matrix-maker` / Resolve Color Match without clipped-patch exclusion), our neutral-preserving 3×3 CCM ablation (`CCM-only`), and full `lut-match v0.4` (`Tone/WB + Neutral-Preserving 3×3 CCM + Invertibility-Certified 6-Vector Tetrahedral Residual`). We report both algebraic bijectivity (`Min Tetra det >= 0.30`, `0` foldings) and raw `inspect_lut` axis-aligned crossings on the baked `33³` `.cube` (exact `0` on display-to-display; wide-gamut cinema matrices have imaginary blue primaries that cross Rec.709 cube faces outside the visible gamut):

### Public Domain Photograph & Simulated S-Log3 Encode of PD Chart (2 Image Scenes)

| Scenario | Pipeline | Before ΔE00 ↓ | Naive 3×3 ↓ | CCM-only ↓ | **lut-match +Tetra ↓** | Max ΔE00 ↓ | Min Tetra det | Baked `33³` LUT inv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real PD Portrait (Native Handheld, Mixed Light) | `srgb -> srgb` | 6.71 | 5.17 | 4.46 | **3.24** | 6.94 | 0.699 | **0** (`0.00%`) |
| PD Chart w/ Simulated Sony S-Log3 3800K Encode | `slog3 -> srgb` | 9.34 | 3.14 | 2.81 | **2.63** | 6.25 | 0.818 | 23,598 (`11.29%`, wide-gamut floor) |
| **PD Image Mean (2 Scenes)** | — | **8.03** | **4.16** | **3.63** | **2.94** | — | **min 0.699** | — |

### Synthetic Multi-Camera Cinema & Trap Suite (7 Scenes)

| Scenario | Pipeline | Before ΔE00 ↓ | Naive 3×3 ↓ | CCM-only ↓ | **lut-match +Tetra ↓** | Max ΔE00 ↓ | Min Tetra det | Baked `33³` LUT inv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sony S-Log3 3400K Tungsten + Hue Bend | `slog3 -> rec709` | 11.75 | 1.12 | 0.82 | **0.14** | 0.50 | 0.893 | 27,471 (`13.14%`) |
| ARRI LogC4 7500K Shade + Green LED Spike | `logc4 -> srgb` | 10.02 | 0.66 | 0.63 | **0.32** | 2.00 | 0.890 | 19,309 (`9.24%`) |
| B-Cam S-Log3 → A-Cam ARRI LogC4 Match | `slog3 -> logc4` | 9.08 | 0.81 | 0.68 | **0.25** | 1.26 | 0.924 | 6,992 (`3.34%`) |
| Canon C-Log2 → DWG (Clipped White Trap) | `clog2 -> davinci-intermediate` | 7.73 | 22.22 | 0.84 | **0.14** | 0.47 | 0.888 | 17,703 (`8.47%`) |
| Panasonic V-Log Mixed Fluorescent Spike | `vlog -> srgb` | 9.36 | 0.94 | 0.82 | **0.56** | 2.70 | 0.893 | 26,952 (`12.89%`) |
| RED Log3G10 → DaVinci Wide Gamut | `redlog3g10 -> davinci-intermediate` | 10.83 | 0.87 | 0.80 | **0.50** | 2.08 | 0.881 | 3,180 (`1.52%`) |
| Apple Log Rec.2020 → Rec.709 (180° Flip) | `apple-log -> rec709` | 5.17 | 0.52 | 0.41 | **0.13** | 0.60 | 0.927 | 28,028 (`13.41%`) |
| **Synthetic Mean (7 Scenes)** | — | **9.13** | **3.88** (`0.82` excl. clip trap) | **0.71** | **0.29** | — | **min 0.881** | — |
| **Combined Mean (All 9 Scenes)** | — | **8.89** | **3.94** (`1.65` excl. clip trap) | **1.36** | **0.88** | — | **min 0.699** | — |

### Hands-On ColorChecker Rival Comparison

Inspected directly against source code and workflows of comparable open-source and built-in tools:

| Tool | License | Auto-Detect + 4-Corner UI | 11 Cinema Log OETFs | Clipped-Patch & 180° Guard | Bijective 6-Vec Tetra | Self-Contained `.dctl` + `.cube` |
| --- | --- | --- | --- | --- | --- | --- |
| **lut-match `v0.4.0`** | **MIT** | **Yes** (Browser WebGL2 + CIE xy) | **Yes** (11 spaces, fwd+inv) | **Yes** (`0.14` vs `22.23` ΔE00) | **Yes** (`min det >= 0.30`) | **Yes** (`.dctl` + `.cube` + `.xmp`) |
| `ethan-ou/camera-match` | MIT | No (manual patch arrays / Colab) | Via `colour-science` scripts | No | Unconstrained (`scipy.optimize`, no det guard) | Static empty templates only |
| `kmatzen/chromacal` | MIT | C++/OpenCV CLI | Display-referred log-poly | Mahalanobis downweight | No (3×3 CCM only) | OCIO 3D LUT only (no `.dctl`) |
| `ctcwired/dctl-matrix-maker` | CC0 | OpenEXR CLI (`colour-checker-detection`) | No | No | No (unconstrained 3×3) | Bare 3×3 `.dctl` (no UI params) |
| Resolve built-in Color Match | Proprietary | Yes (Resolve only) | Yes | Fragile on clipped/flipped charts | No (3×3 matrix) | No standalone `.dctl`/`.cube` export |

### 3-Way `.dctl` Compilation & Parity Verification (`python/tests/test_chart.py`)

- **Clang `-x c -Wall -Wextra -Werror -O2` verification:** Every generated `.dctl` across all 11 camera spaces compiles cleanly with `0` warnings, matches Python `apply_chart_transform` to `< 1e-5` (float32 IEEE-754 precision) across 64 test points per space, and remains finite under extreme `[-100, +100]` EXR float inputs. *(Note: verified via a CPU C99 DCTL compatibility shim; not yet compiled on a live DaVinci Resolve Studio CUDA/Metal/OpenCL runtime.)*
- **Python ↔ TypeScript Chart & `.dctl` Parity:** Max 3D LUT difference `2.98e-08`, CCM/Tetra parameter difference `< 5e-11`, and **byte-for-byte identical `.dctl` output** (both with and without 6-vector tetra) between Python (`serialize_dctl`) and TypeScript (`serializeDctl`).

## Reproducing All Checks

```bash
pytest python/tests -q
cd packages/lut-match-core && npm run build && npm test && cd ../..
python bench/verify_py_ts_parity.py
python bench/run_bench.py
python bench/run_chart_bench.py
python bench/run_kodak_bench.py --kodak-dir path/to/kodak24
```
