# Dual-fisheye 360° stitching + perspective view export

An unofficial Python implementation of **"Efficient and Accurate Stitching for 360° Dual-Fisheye Images and Videos"**
(Lo et al., *IEEE Transactions on Image Processing*, vol. 31, 2022, DOI [10.1109/TIP.2021.3130531](https://doi.org/10.1109/TIP.2021.3130531)),
plus an exporter that turns the result into ordinary pinhole images (cube faces and fisheye "ring" views), e.g. as input for Gaussian-splat trainers.

One command takes the two raw fisheye photos of a shot and writes

* an **upright 360° equirectangular panorama** (left half = lens 1, right half = lens 2, ceiling up),
* the **6 cube faces** of that panorama,
* **14 perspective views cut straight from the raw fisheyes** (per camera: one view along its axis + a ring of 6 tilted 45°),
* the camera intrinsics/rotation of every view (`views.json`).

> **Status.** Still images: complete (calibration → photometric compensation → mesh-warp stitching → seam → multiband blend → views), each stage with a
> check script. **Video temporal consistency (paper Eq. 22–25) is not implemented.** Everything has been tested on **one stand-in dataset**
> (see [Limitations](#limitations-read-this-before-trusting-the-numbers)). The paper's own calibration procedure (concentric/swivel, Eq. 4–8) is not implemented:
> the calibration is an input file.

## Install

```bash
git clone <your fork url> && cd <repo>
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # numpy, scipy, opencv-python
```

Developed with Python 3.10, numpy 1.21, scipy 1.8, OpenCV 4.5; also run end to end in a fresh `pip install` (numpy 2.2, scipy 1.15, OpenCV 5.1) — see the note under Limitations. OpenCV ≥ 4.4 is needed for SIFT. No GPU, no PyTorch.

## Quick start

```bash
python3 main.py LENS1.png LENS2.png out/ --calib calib.json
```

About 25 s per shot on the CPU-only dev machine (10 s panorama, 12 s fisheye views, 2 s faces). `out/` contains:

| Path | What it is |
|---|---|
| `panorama.png` | stitched upright equirectangular panorama, 3600×1800 |
| `panorama_faces/{front,right,back,left,up,down}.png` | 6 cube faces, 90° field of view, 1600 px |
| `fisheye_views/l1_axis.png, l1_ring0..5.png, l2_axis.png, l2_ring0..5.png` | 14 pinhole views cut from the **raw** fisheyes (no stitching involved) |
| `*/views.json` | per view: intrinsics `K` and rotation `R_c2w` (see below) |
| `calib.json` | the calibration used (written when you pass `--colmap`) |
| `summary.json` | features found, warp/seam status, valid fractions, timings |

Useful options: `--fov 90 --size 1600` (view field of view / pixels), `--tilt 45 --ring 6` (fisheye ring), `--width 3600` (panorama width),
`--up X Y Z`, `--lens1-lon -90`, `--no-faces`, `--no-fisheye`. `python3 main.py -h` lists them all.

### Whole recordings (Lixel K1): `make_cubes.py`

For a handheld scanner recording with a SLAM trajectory (`trajectory.tum`) there is a batch converter that writes, per image pair, the 6 cube faces and 6 camera poses.
Short form: `venv/bin/python make_cubes.py "<dataset folder>" <output folder> --workers 10`. Details, decisions and the check results: [`LIXEL_K1_DATASETS.md`](LIXEL_K1_DATASETS.md) (section 11).

### Layout of the panorama

```
|<--------- column 1: lens 1 --------->|<--------- column 2: lens 2 --------->|
x=0            lens-1 axis (x=W/4)    x=W/2            lens-2 axis (x=3W/4)    x=W
top row = up, bottom row = down.  The two lens overlaps (where the stitching happens)
are the vertical bands at the middle line (x=W/2) and at the left/right edge (x=0 = W).
```

### Which way is "up"? (`--up`)

The two lenses see the world from one point, so "up" is a property of how the camera was mounted. `--up X Y Z` is the world-up direction in the lens-1 frame
(x right, y image-down, z along the optical axis). Default `0 1 0`: the shots are upside-down in both lenses (ceiling at the bottom of the image).
For an upright mounting use `--up 0 -1 0`. Look at `panorama.png` once; if it is upside down or mirrored, this is the knob. (Not part of the paper.)

### `views.json` convention (OpenCV / COLMAP style)

World: X right, Y down, Z = lens-1 optical axis. Camera: x right, y down, z viewing direction. `R_c2w` maps camera → world. Intrinsics are pinhole
(`fx, fy, cx, cy, w, h`). **The poses are rotations only:** all views of one shot share one camera centre. To place views in a scene, combine them with the
shot's own pose (e.g. from COLMAP). A single shot has no baseline, so it cannot give a 3D reconstruction by itself — a Gaussian splat needs many shots.

## Using your own camera

The stitcher needs a calibration file in the schema of [`calib.json`](calib.json) (the shipped one belongs to the stand-in dataset, **not** to your camera):

```jsonc
{
  "schema": 3, "R_NORM": 1000.0, "image_size": [3264, 3264],
  "lens1": { "center": [cx, cy], "coeffs": [a1, ..., a6], "image_circle_radius": R, "theta_max_rad": T },
  "lens2": { ... same ... },
  "R_rel_lens1_to_lens2": [[...3x3...]]          // x_lens2 = R_rel · x_lens1 (about diag(-1, 1, -1) for a back-to-back rig)
}
```

The lens model is the paper's Eq. 2: `theta = sum_i a_i (r / R_NORM)^(i-1)` (`r` in pixels from `center`, `theta` = angle from the optical axis). Two ways to get the file:

1. **Supply it** from your own calibration (any method that yields these numbers), then `--calib your.json`.
2. **Fit it from a COLMAP reconstruction** of your camera (two camera ids, 1 and 2; images named `..._<shot>_fisheye1.png` / `..._<shot>_fisheye2.png` so that the two lenses of
   a shot pair up; fisheye PNGs in `IMAGE_DIR/cam1/` and `IMAGE_DIR/cam2/`):

   ```bash
   python3 main.py LENS1.png LENS2.png out/ --colmap path/to/sparse/0 --images path/to/fisheyeimages
   ```
   This runs `calibration/calibrate.py` (per-lens Eq. 2 fit + lens-to-lens rotation from same-shot COLMAP poses) and uses the result. The camera ids, folder names and the 3264×3264
   image size are currently fixed in that function — edit `calibrate_from_colmap(...)` defaults for other setups.

### Worked example: Lixel K1 (KB4 calibration)

The Lixel K1 ships `camera_lixel.json` with a KB4 (Kannala-Brandt, 4 coefficients) model per lens: `r = fx * (t + k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9)`, `t` = angle from the axis.
`KB4_Lixel_to_Polynomial_Json.py` converts it to the Eq. 2 file (`theta = poly(r)`, degree 5) by sampling the KB4 curve and fitting the inverse. Frames are 4000x3000,
`camera_left_main` = lens 1, `camera_right_main` = lens 2, paired by timestamp (a few ms apart; see `images/index.csv`).

```bash
D=~/Downloads/areo_outside/01_ingest
python3 KB4_Lixel_to_Polynomial_Json.py $D/calibration/camera_lixel.json calib_lixel.json
python3 main.py $D/images/camera_left_main/1796796632.388421.jpg \
                $D/images/camera_right_main/1796796632.388403.jpg \
                out_aero --calib calib_lixel.json --up 0 -1 0
```

**Problem: the stitcher crashed** with `ValueError: zero-size array to reduction operation maximum which has no identity` (in `fisheye_model.r_of_theta`, reached from `rig.overlap_strip`).

**Cause.** The first version of the converter fitted the polynomial only for theta in [0, 90 deg] and wrote `theta_max_rad = pi/2`, `fov_deg = 180`. The stitching works in the ring where both lenses see the
same scene, i.e. theta > 90 deg. With `theta_max = 90 deg` that ring contains no valid points, so the overlap strip was empty and the projection received an empty array.
The real lenses see further: the image circle in the JPGs has a radius of about 1560 px, which is roughly 105 deg off-axis (about 210 deg field of view), like the stand-in dataset.

**Fix.** The converter now fits up to `--theta-max-deg` (default **100**) and writes the matching `theta_max_rad`, `fov_deg` and `image_circle_radius` (the radius where the fit ends: 1477 px / 1446 px).
It also refuses to run if the KB4 curve stops increasing before that angle (`d r / d theta <= 0`). That limit is real: camera_1's curve peaks at about 107 deg, beyond which KB4 is not invertible,
so do not raise `--theta-max-deg` past about 105. Fit error over [0, 100 deg]: 0.01 deg (lens 1), 0.14 deg (lens 2).

**Second thing to set: `--up 0 -1 0`.** With the default `--up 0 1 0` the panorama came out upside down (floor at the top, people's feet up): the default is for the stand-in rig, and the Lixel is mounted upright.

**Result.** The first frame pair gives an upright 3600x1800 panorama with a clean seam at the middle and at the left/right edge. Checked on one frame pair only.
The lens-2 pose in `camera_lixel.json` contains a 7.5 cm baseline translation that the stitcher ignores, so nearby objects can show some parallax error at the seam.

## How it works

| Stage | Code | Paper |
|---|---|---|
| Lens model, shared sphere, calibration input | `calibration/` | Eq. 2–3 |
| Photometric compensation: intensity (spherical harmonics) and colour transfer | `photometric/` | colour transfer Eq. 13–15 |
| Both lenses on one equirectangular grid; baseline blend | `stitching/projection.py`, `panorama.py` | Sec. III-C, Fig. 5 |
| Features per mesh patch (SIFT) | `stitching/mesh.py`, `features.py` | Sec. III-C |
| Mesh deformation: feature term + structure term, sparse solve | `stitching/mesh_deformation.py` | Eq. 16–21 |
| Render the warped target (inverse map + texture mapping) | `stitching/mesh_deformation.py` | Sec. III-C |
| Seam by dynamic programming (static form) | `stitching/seam_carving.py` | Eq. 26 |
| Multiband (Laplacian-pyramid) blending | `stitching/blending.py` | [25], [33] |
| Whole pipeline | `stitching/pipeline.py` | |
| Upright layout (lens 1 left, lens 2 right) | `stitching/upright.py` | not in the paper |
| Perspective views, cube faces, `views.json` | `stitching/views.py` | not in the paper |

## Verifying it works

Every stage has a check script that prints `PASS`/`FAIL` per check and exits 1 on failure. Expected results and the numbers they produced are in [`PROGRESS.md`](PROGRESS.md).

```bash
python3 test_scripts/phase3/check_3k_main.py        # the real command line end to end (~1.5 min)
python3 test_scripts/phase3/check_3h_eval.py 12     # whole pipeline vs baseline on 12 shots
python3 test_scripts/phase3/check_3j_views.py 3     # perspective views
python3 test_scripts/phase3/check_3i_upright.py 4   # panorama layout
# 3a ... 3g: one script per stage in test_scripts/phase3/
```

These scripts read the stand-in dataset from the hard-coded path `IMG` in `test_scripts/phase3/common.py` (and `test_scripts/run_calibration.py`); change it to your data location. The
dataset is **not** included in this repository. Run all scripts from the repo root.

Results on the stand-in data (12 shots): overlap alignment error (mean |gray difference|) 7.9 → 3.8; independently re-detected feature offsets 12.7 px → 1.4 px;
sharpness retained 0.55 (plain feather blend) → 1.03; no holes, no left/right edge seam, bit-identical on re-run.

## Limitations (read this before trusting the numbers)

* **One stand-in dataset.** Developed and tested on a single Insta360 multi-view dataset. The shipped `calib.json` is fitted to it. The overlap ring (θ ≈ 90–105°) is
  **polynomial extrapolation** there (COLMAP only observed θ ≤ 90°) and is unverified. Re-run the check scripts after you supply your own calibration.
* **Library versions.** Output is not bit-identical across OpenCV/numpy versions: SIFT finds slightly different features (166 vs 177 on one shot), so the mesh and seam differ a little
  (mean difference about 1 grey level on the panorama). Views cut straight from the raw fisheyes agree within 4 grey levels.
* **Parallax.** The smooth mesh leaves about 1.4 px of residual offset; close objects can still ghost.
* **Colour transfer** (Eq. 13–15) is implemented but was gated off on every test shot (no real colour cast in that data), so it is only unit-tested.
* **Video** (Eq. 22–25 temporal consistency) is not implemented; `video/` is empty. `calibration/concentric_calibration.py` and `checkerboard.py` are unused leftovers.
* **Not compared with the paper's tables.** The paper's "index of dispersion" is not defined in the text this was built from; the dispersion number in `check_3h_eval.py` is my own definition and
  not comparable with the paper's.
* **Deliberate deviations from the paper**, each labelled `ADAPTATION` in the code and `PROGRESS.md`: SIFT instead of LightGlue (`utils/feature_matching.py` holds a LightGlue matcher that needs PyTorch;
  matchers are swappable via `stitching/features.MATCHERS`), γ₁ = γ₂ = 1, a small identity prior and Huber reweighting in the mesh solve, seam smoothness λ₁ = 2 and a 30 px margin from the lens edges
  (Eq. 26 as printed lets the seam ride in the dark vignetted rim), and the upright output layout.
  One **correction**: the printed Eq. 17 divides by `|V2−V1|`; for Eq. 18 to reproduce the centroid it must be `|V2−V1|²`.
* The equirectangular panorama stretches everything away from the horizon sideways (the format, not an error). Use the cube faces / perspective views for undistorted images.

## Documentation index

| File | What it is |
|---|---|
| [`README.md`](README.md) | this file: install, quick start, calibration, how it works, limitations |
| [`PROGRESS.md`](PROGRESS.md) | stage-by-stage build log with the check scripts and their expected results |
| [`NOTES_MISTAKES.md`](NOTES_MISTAKES.md) | log of mistakes (symptom, cause, fix, commit, how it is checked now) |
| [`LIXEL_K1_DATASETS.md`](LIXEL_K1_DATASETS.md) | the Lixel K1 recordings: what was captured, the KB4 calibration fix, `--up`, pose design, cube faces + 6 cameras, trial run, plan |

## Troubleshooting

### `AxisError: axis 1 is out of bounds for array of dimension 1`, or photometric correction "skipped" on every frame (new lens / new calibration)

**What you see.** Some frames stop with `numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1`, with a traceback through `stitching/panorama.py` `overlap_profile_rms` (called from
`photometric_correct`). In a batch run (`make_cubes.py`) these frames end up in `failed.txt`. Worse, frames that do not crash may have had **no exposure compensation at all**: in `photometric_correct`'s info the
`intensity` entry reads `{'skipped': True, 'n_omega': 0}`. Both have one cause (details: `NOTES_MISTAKES.md` M20).

**Cause.** The photometric fits and the colour gate ignore the vignetted rim of each lens: cells closer than `rim_margin_px` to the usable image edge are dropped. The default is 100 px, tuned for the dev lens. If the overlap
ring of your lenses is narrow (here 20 degrees, about 10 px per degree at the rim) the margin removes the whole overlap, so there is nothing to fit (skipped) or to measure (`np.array([])` then `.sum(1)` = AxisError).

**How to confirm (1 min).** Run the helper; it needs the calibration and a folder of lens-1 and a folder of lens-2 images:
```bash
venv/bin/python test_scripts/phase4/measure_rim_margin.py CALIB.json LEFT_DIR RIGHT_DIR 20
```
First line: `core overlap with it = 0 cells  <-- EMPTY` confirms this problem (a healthy calibration shows several hundred thousand cells).

**Fix.**
1. The same script prints the brightness of each lens by radius, the radius where the rim goes dark, and `Suggested rim_margin_px = N`.
2. Put `"rim_margin_px": N` at the top level of your `calib.json` (or re-run `KB4_Lixel_to_Polynomial_Json.py ... --rim-margin-px N`). The Lixel K1 value is 45
   (`calibration_data/lixel_k1/calib.json`). A calibration without the field keeps 100, so existing calibrations behave as before.
3. Re-run the helper: the core overlap must now be well above 100000 cells. Then re-run the stitching. **Delete output made before the fix** (for `make_cubes.py`: remove `OUT/<dataset>`), because those frames lack the exposure
   compensation, and failed frames are only redone if you re-run.
4. Check on a frame that failed before: `photometric_correct(...)` must run without an exception and its `info["intensity"]` must not say `skipped` (n_omega above 500).
   `test_scripts/phase4/check_4a_cubes.py` has these checks for the Lixel data.

Since the fix, an empty overlap no longer raises: the colour gate returns `nan` and colour transfer is simply not applied. The **intensity step is still skipped silently** when the overlap is empty, so look at the first line of the helper's output
whenever you start with a new lens.

## Repository guide

```
main.py                    one-command entry point (one image pair)
make_cubes.py              batch converter for whole Lixel K1 recordings: 6 cube faces + 6 camera poses per image pair (see LIXEL_K1_DATASETS.md)
lixel_data.py              helpers for make_cubes.py: frame pairing, trajectory.tum interpolation, IMU-aligned rig
KB4_Lixel_to_Polynomial_Json.py   converts the Lixel KB4 calibration to this repo's Eq. 2 calib.json (--theta-max-deg, --rim-margin-px)
calibration_data/lixel_k1/ the converted Lixel K1 calibration + the vendor files it was made from (provenance, camera.yaml guard)
calibration/               lens model, rig, COLMAP reader, calibrate_from_colmap
photometric/               intensity (spherical harmonics) and colour-transfer compensation
stitching/                 projection, features, mesh, deformation, seam, blending, pipeline, upright, views
utils/                     colour-space conversion (+ an optional LightGlue matcher, needs PyTorch)
test_scripts/phase3/       one check script per stage (3a–3k)
test_scripts/phase4/       check_4a_cubes.py (make_cubes.py, ALL PASS) and measure_rim_margin.py (diagnoses/measures the rim margin of a calibration: see Troubleshooting)
test_scripts/              earlier checks (calibration, intensity, colour transfer, ...)
PROGRESS.md                what was built, per stage, with the expected check results
NOTES_MISTAKES.md          every mistake found while building this, with the causing and the fixing code
LIXEL_K1_DATASETS.md       the Lixel K1 recordings: what was captured, decisions, pose/cube design, how to run the conversion
calib.json                 calibration of the stand-in dataset (replace with your camera's)
```

## Citation and licence

If you use this, please cite the paper:

> Lo et al., "Efficient and Accurate Stitching for 360° Dual-Fisheye Images and Videos," *IEEE Transactions on Image Processing*, vol. 31, 2022, doi:10.1109/TIP.2021.3130531.

This repository is an independent reimplementation and is not affiliated with the authors. Code: [MIT](LICENSE).
