# Progress: Phase 1 (calibration), Phase 2a (intensity), Phase 2b (colour transfer)

Paper: Lo et al., "Efficient and Accurate Stitching for 360° Dual-Fisheye Images and Videos", IEEE TIP 2022, vol. 31.
Dev data: Insta360 MeetingRoom dataset (COLMAP model in `model/`). It is a **stand-in**: the real camera's
calibration will be supplied later in the same `calib.json` schema.

Legend: **PAPER** = follows the printed equation. **ADAPTATION** = my choice where the data or paper text
required one. Adaptations are marked in the code.

---

## 1. Corrections found in the original repo (against the paper text)

| Item | Original repo | Paper |
|---|---|---|
| Lens model | `r = poly(theta)` | Eq. 2: `a1 + a2 r + ... + a6 r^5 = f*theta` (theta = poly(r)) |
| Eq. 5 (curvature radius) | `abs(1 - Cd.Cdd) / abs(Cdd)^1.5` | `abs(1 - Cd.Cd)^(3/2) / abs(Cdd)` |
| Concentric constraint (Eq. 7-8) | residuals identically 0 / pull L to 0, helpers never called | E over L, tau1, tau2, phi; LM over c1,c2,a1,a2,L |
| Checkerboard / reprojection | board coords projected directly (no pose) | needs per-picture pose |
| Sphere geometry (Eq. 9) | same theta, phi+pi | lens-1 centre = north pole, lens-2 = south pole, so theta2 = pi - theta1 |
| theta range | clipped to pi/2 | lens FOV is about 211 deg, overlap is at theta >= 90 deg |
| Eq. 10 gains | (retracted earlier) | per-m closed form is what the repo already had; matches the paper |
| Eq. 12 application | overlap only, ratio clipped to 0.5..1.5 | whole image, no clamp (fixed, with a taper adaptation) |
| Colour output | `uint8` truncation in `linear_to_srgb`; RGB mean/std 'histogram' transfer not in the paper | rounded; histogram transfer removed |
| Eq. 14 feature vector | 9th term `zeta^2 h^2` (invented) | `[l, z, h, zh, z^2, h^2, sqrt(zh), cbrt(z^2 h), cbrt(z h^2)]` (**fixed**, Section 4) |
| Eq. 13 weights | one global M, weight from distance between the pair members | per pixel R: `1/||q(R_k) - q(R)||^2` (**fixed**, Section 4) |

---

## 2. Phase 1: calibration (done for dev data)

Per-lens model and fit (Eq. 2-3), shared-sphere rig. The concentric swivel calibration (Eq. 4-8) is **not built**: the
real camera's calibration will be supplied.

Files: `calibration/fisheye_model.py`, `calibration/colmap_io.py`, `calibration/single_lens.py`,
`calibration/rig.py`, `test_scripts/run_calibration.py` -> `calib.json` (schema 3), `test_scripts/check_ring.py`.

### Results

| | lens 1 | lens 2 |
|---|---|---|
| fitted centre (px) | (1612.05, 1616.24) | (1612.11, 1615.65) |
| RMS reprojection | 3.02 px | 3.32 px |
| RMS, overlap band (theta/(pi/2) 0.85-1.0) | 4.74 px | 4.71 px |
| COLMAP's own model, same points | 0.77 px | 0.83 px |
| image-circle radius (measured) | 1721.5 px | 1716.5 px |
| theta_max / FOV | 105.5 deg / 210.9 deg | 106.0 deg / 212.0 deg |

- The gap to COLMAP (3 px vs 0.8 px) is the **isotropic model's limit**: COLMAP's lens has fx != fy (998.7 vs 1006.5).
  COLMAP's own model forced to fx = fy gives 3.4-3.7 px (lens 1).
- Lens-to-lens rotation `R_rel` is about diag(-1, +1, -1) (180 deg about Y), from 97 COLMAP pairs
  (spread: median 0.84 deg, max 1.7 deg). **ADAPTATION**. It gives theta2 = pi - theta1, phi2 = pi - phi1.
- Round trip pixel -> ray -> pixel: max error 1.5e-12 px; theta(r) is monotone out to the circle edge.
- `baseline_L` is omitted: COLMAP centres cannot measure it (L about 1.5% of the swivel radius, noisy).

### Trajectory check (why the concentric step is not built on COLMAP data)
Both lens trajectories are planar (swivel-like), but not clean circles (circle-fit residual about 24% of radius),
L(t) varies by about 37%, some poses repeat, and Eq. 6's arccos is near its singularity (L about 0.015 tau).

### Known limitation: the ring is extrapolated
COLMAP triangulates only theta <= 90 deg (observed max is exactly 90.0). The overlap ring (theta 74-106 deg) is
**polynomial extrapolation**, unverified on this data.

### Ring check (`check_ring.py`, 12 shots, 3453 matches, 65% within a 2 deg gate)

| theta1 band | median displacement | mean dtheta | mean dphi | extrapolating lens |
|---|---|---|---|---|
| 78-82 | 1.75 deg (about 30 px) | +1.65 | +0.15 | lens 2 |
| 82-86 | 1.51 | +1.40 | +0.12 | lens 2 |
| 86-90 | 1.23 | +1.14 | +0.04 | lens 2 (slightly) |
| 90-94 | 1.35 | +1.27 | +0.01 | lens 1 (slightly) |
| 94-98 | 1.64 | +1.57 | +0.10 | lens 1 |
| 98-102 | 1.74 (n = 13) | +1.53 | +0.14 | lens 1 |

- Azimuth is aligned (dphi about 0); the error is nearly all in theta, always positive, 0.7-1.7 deg
  (about 20-30 fisheye px), growing away from the equator.
- Cannot separate **parallax** (baseline along the optical axis, depth dependent) from **extrapolation error**:
  dtheta varies by direction (0.73-1.60) and shot (0.84-1.71) but is never near zero.
- No gross failure (nothing diverges, everything within about 2 deg). Phase 3 (mesh deformation) is meant to absorb this.

---

## 3. Phase 2a: intensity compensation (Eq. 9-12), done

File: `photometric/intensity_model.py`; test: `test_scripts/test_intensity.py`.
Target = lens 1, reference = lens 2.

Implemented per the paper: low-passed L* on the shared sphere, SH order 3 (9 functions), per-m gains (Eq. 10
closed form), delta_l = sum g_m b_m Y_m (Eq. 11), I_c = |(l + dl)/l| * I on the whole image (Eq. 12).
SH basis check: orthonormal on the full sphere (max |G - I| = 0.003).

### Deviations
1. **Fit region (ADAPTATION).** b and b' are fitted on the overlap, not each lens's whole image.
   Whole-image fits compare different scene content and made the ring worse in all 6 shots (profile RMS 5.50 -> 6.38).
2. **Taper (ADAPTATION).** The gains are only constrained on the overlap, so delta_l is faded to 0 over 10 deg of theta
   beyond it (`taper_deg=10`; `None` = paper). Without it the correction reached -240 L* and 16% of pixels hit the guard;
   with it about -43 L* and about 2%.
3. **Guard.** Ratio clipped to [0.25, 4], l floored at 1 (fraction hit is reported).
4. **Smoothing.** The Gaussian low-pass is restricted to the image circle (normalised convolution) so the black border does not leak in.
5. **Eq. 10 reading.** Per-m (as printed) and coupled (sum inside the norm) give identical numbers here.

### Results (6 shots). Metric: RMS of the azimuth profile of `l2 - l1` over the overlap (theta-averaged, so exposure rather than scene content)

| shot | profile RMS before -> after | signed mean before -> after | guard hit |
|---|---|---|---|
| 729 | 3.53 -> 2.12 | -0.83 -> +0.27 | 2.96% |
| 754 | 6.25 -> 4.02 | -3.80 -> -0.11 | 2.33% |
| 781 | 9.69 -> 5.05 | -7.03 -> -0.47 | 3.42% |
| 813 | 5.48 -> 3.81 | -2.32 -> +0.31 | 1.40% |
| 845 | 3.12 -> 2.63 | +0.54 -> +0.86 | 2.48% |
| 876 | 4.90 -> 3.39 | -0.84 -> +0.69 | 1.08% |

Mean profile RMS 5.50 -> 3.50. Order sweep (6 shots, overlap fit): order 1 gives 5.50 -> 4.59 with no guard hits
(dl -7..+0.5); order 2 gives 4.10; order 3 gives 3.50.

### Caveats
- One scene, 6 shots, modest exposure mismatch. A strong-mismatch pair would test harder.
- The metric is agreement of smoothed lightness, not blended-output quality.
- The ratio field has blotches that follow dark objects (division by `l` in Eq. 12; inherent to the formula).
- Residual 2-5 L* probably comes from the 1-2 deg misalignment (parallax).

---

### Correction to Section 3 (found by the stage-3b panorama; supersedes the numbers above)
The first panorama showed a soft dark band along the equator over the orange floor. Profiling lens 1's lightness by polar
angle showed the intensity correction itself was the cause: it **darkened lens 1 by 10-26 L\* at theta 68-84 deg** (where lens 1
is the main source) and brightened it by +5 to +12 at its own rim.
- Cause: the overlap used for the SH fit included the **vignetted rim of both lenses** (mean L\* about 52 -> 19 in the last
  few degrees). Lens 2's dark rim sits at theta1 74-78 deg, so the fit dragged lens 1 down to imitate it. My metric
  (azimuth profile, averaged over theta) could not see a theta-dependent artifact, so Section 3's "5.50 -> 3.50" was real
  for that metric but hid the defect.
- Fix (ADAPTATION, `rim_margin_px=100`): the fit region Omega excludes pixels closer than 100 px (about 5.5 deg) to the usable
  image edge (image circle or sensor frame) in either lens; if fewer than 500 samples remain the image is returned unchanged.
  The margin sweep (lens-1 L\* change, 3 shots, theta 64-72 / 72-80 / 80-88 / 88-96 / 96-104): margin 0: -11.5 / -20.0 / -8.5 / +1.8 / +8.4;
  margin 70: -0.1 / -0.9 / -1.5 / -0.8 / +0.7; margin 140: +0.0 / -0.5 / -1.9 / -0.9 / -4.0; margin 200: no samples left.
- Re-measured (6 shots, azimuth-profile RMS on the core overlap, before -> after): 729: 1.57 -> 1.64; 754: 2.42 -> 2.20;
  781: 3.71 -> 2.40; 813: 4.08 -> 2.63; 845: 2.24 -> 1.79; 876: 1.05 -> 0.76 (mean 2.51 -> 1.90). Correction range now
  -14.5..+7.8 L\* (was -43..+37); guard hits <= 0.35% (was 2-3%).
- Lesson recorded: profile metrics averaged over one axis cannot detect artifacts along the other; the stage-3b check now includes a theta-band test.

## 4. Phase 2b: colour transfer (Eq. 13-15), implemented; no measurable benefit on this dataset

File: `photometric/color_transfer.py` (rewritten; the old global-M and RGB-histogram code is gone).
Test: `test_scripts/test_color_transfer.py`. Also: `calibration/rig.py::overlap_strip`, `utils/color_space.py` (rounding fix).

Pipeline: `I_c` (step 2 output) and `I'` -> shared-sphere strip -> SIFT matches -> pair colours (9x9 patch means at original
resolution) -> per-colour weighted regression (Eq. 13) -> `f_T(q(R)) = M q(R)` (Eq. 15) -> L*C*h* -> sRGB.

### Per the paper
- Eq. 14 feature vector with `h^2` (the 9th term; the old repo had an invented `zeta^2 h^2`).
- Eq. 13 weights `1/||q(R_k) - q(R)||^2`, with `R` the pixel being transformed; `M` depends on the colour of `R`.
- Eq. 15 `f_T = M q`, `M` is 3x9.

### Adaptations (each is a parameter)
| Tag | Choice | Why |
|---|---|---|
| N | `l, z, h` normalised by 100, 150, 2*pi before building `q` | Eq. 13 distances would be dominated by the large-range channels |
| T | regress onto `R'_k` (3-D) | Eq. 13 as printed compares `f_T(q)` (3-D) with `q(R')` (9-D) |
| E | weight `1/(d^2 + eps)` | avoid division by zero |
| R | ridge toward the identity colour map (`lam * ||M - M0||^2`) | a colour far from every match stays (nearly) unchanged instead of extrapolating |
| G | `M` solved on a 17x17x25 (l, z, h) grid, trilinear interpolation | `M` depends only on colour, so millions of per-pixel solves are unnecessary |
| - | pairs with dE76 > 50 dropped; matches gated to 0.8 deg around the median displacement | removes mismatches; the ring has a near-constant offset (Section 2) |

### Checks and results (6 shots, 103-264 matched pairs per shot)
1. **Synthetic recovery** (pairs generated by a known transform in the model class): dE76 vs truth 8.45 -> 0.95 (exact fit), 0.97 (LUT).
   Identity pairs give 0.00. The maths is right.
2. **Held-out pair error, random folds: misleading.** dE76 fell 8.73 -> 6.69, but the best parameters sat at the edge of the
   sweep (nearest-neighbour behaviour). Neighbouring keypoints on the same object leak across random folds, so this is not a
   colour-cast measurement.
3. **Held-out pair error, azimuth-sector folds (60 deg; test pairs come from a different part of the ring), 24 parameter pairs:**

   | method | mean / median dE76 |
   |---|---|
   | identity (no transfer) | 8.73 / 7.92 |
   | Lab mean-shift | 9.01 / 7.59 |
   | Eq. 13, best (eps = 1, ridge = 0.1: nearly the identity map) | 8.59 / 7.39 |
   | Eq. 13, weakest regularisation (eps = 1e-5, ridge = 1e-4) | 9.77 / 7.91 |

   The less regularised, the worse. The optimum is close to doing nothing.
4. **Ring azimuth-profile RMS (parallax-robust), before -> after (exact fit -> LUT):**
   729: 2.64 -> 2.93; 754: 5.31 -> 5.09; 781: 6.74 -> 7.65; 813: 3.73 -> 4.11; 845: 3.39 -> 3.36; 876: 3.92 -> 6.19.
   Worse in 4 of 6 shots, slightly better in 2. The LUT matches the exact fit (0.00 dE) at the chosen parameters.
5. **Visual** (shot 729): no rainbow or chroma inversion; the result looks the same as `I_c`.

### Conclusion and caveats
- Implemented as the paper states it, and verified on synthetic data. On this dataset it **does not improve** colour agreement
  in held-out regions, and the settings that look best are close to identity.
- Most likely reason: both lenses are one camera with similar white balance, so after intensity compensation there is little
  colour cast to fix. The remaining pair dE (about 8.7) looks like keypoint-patch noise (1-2 deg misalignment, edges), not cast.
- So this data cannot show that the method helps. A pair with a real colour mismatch (different light on each side, or lenses
  with different white balance) is needed for that test.
- Code defaults are `eps = 1, ridge = 0.1` (the best held-out setting here, nearly identity). With a real colour cast, re-run the sweep in `test_color_transfer.py`.
- Hue is used as a linear 0-2*pi variable (as in Eq. 14), so it breaks at the red wrap-around, and hue is unstable for near-grey pixels.

---

### Re-run after the intensity fix (supersedes the absolute numbers above; the conclusion is unchanged)
The colour numbers above were measured on `I_c` from the distorted intensity step, which inflated pair differences.
Held-out dE76, azimuth-sector folds, 6 shots (mean / median): identity **4.99** / 3.98 (was 8.73); Lab mean-shift 5.15 / 4.14;
Eq. 13 with eps = 1, ridge = 0.1 (code default) 5.02 / 3.95; best found (eps = 1e-3, ridge = 0.1) 4.95 / 3.89; weakly
regularised (eps = 1e-3, ridge = 1e-3) 5.33; (1e-5, 1e-4) 5.74. So Eq. 13 is about equal to doing nothing (0.8% better at best,
worse when less regularised). Ring azimuth-profile RMS before -> after (LUT): 729: 2.69 -> 2.60; 754: 5.16 -> 4.44;
781: 6.87 -> 5.71; 813: 3.92 -> 4.11; 845: 4.32 -> 4.72; 876: 3.53 -> 3.38: mixed, 4 of 6 slightly better, 2 worse.
LUT vs exact fit: 0.12-0.31 dE.

## 5. Step 3: stitching (done: 3a-3k, one commit per stage, each with a check script in test_scripts/phase3/)

| Stage | Status | Check script |
|---|---|---|
| 3a equirectangular warp | done | `test_scripts/phase3/check_3a_equirect.py` |
| 3b baseline panorama | done | `test_scripts/phase3/check_3b_baseline.py` |
| 3c features per patch | done | `test_scripts/phase3/check_3c_features.py` |
| 3d mesh deformation (Eq. 16-21) | done | `test_scripts/phase3/check_3d_mesh.py` |
| 3e render warped target | done | `test_scripts/phase3/check_3e_render.py` |
| 3f seam search (Eq. 26) | done | `test_scripts/phase3/check_3f_seam.py` |
| 3g multiband blending | done | `test_scripts/phase3/check_3g_blend.py` |
| 3h pipeline + evaluation | done | `test_scripts/phase3/check_3h_eval.py` |

### 3a. Equirectangular warp (`stitching/projection.py`)
`EquirectMaps(rig, width)` precomputes, once per calibration, the source pixel of every panorama cell in each lens, plus
validity masks; `warp1` / `warp2` are then one `cv2.remap`. Grid: width = 2*height; column <-> longitude phi, row <-> polar
angle theta; top = north pole = lens-1 axis, bottom = south pole, overlap across the equator (paper Fig. 5). Default 3600x1800
(0.1 deg/cell), maps built in about 2 s. Only rows each lens can see are projected.
Also changed: `fisheye_model.unproject_pixels` clamps theta at 0 (Eq. 2's `a1` makes theta(r=0) = a1, about -1e-3 rad).

`python test_scripts/phase3/check_3a_equirect.py` (all PASS):
- full sphere coverage: 0 uncovered cells of 6.48 M;
- overlap band 74.6-104.6 deg (FOV allows up to 74.0-105.5); overlap exists at every longitude (thickness min 13.2, median 29.6, max 30.2 deg);
- north pole maps to the lens-1 centre (0.02 px); lens-2 axis is 0.280 deg from -Z and projects 2.39 px from its centre;
- ray round trip through each lens: 1.5e-6 deg;
- real photos (6 shots, 645 inlier SIFT matches on the panorama overlap): median dphi +0.021 deg (mirror/rotation correct),
  median dtheta +1.41 deg (the known 1-2 deg ring offset that 3c-3e must remove).
Visual check: lens-1 and lens-2 panoramas show the same lights and surfaces at the same longitudes across the equator.

Findings (properties of the data, not bugs; my first version of the check assumed otherwise and was corrected):
1. **The sensor frame clips the image circle.** The circle is about 1720 px (theta 105.5 deg) but the frame edge is only 1612 px
   from the centre along the 4 axis directions (theta about 96 deg). So the overlap is 30 deg wide on the diagonals but only
   13 deg at the narrowest longitude (about 269 deg); the panorama shows scallops at longitudes 0/90/180/270. Later stages
   (matching, mesh, seam) must expect a thinner overlap there.
2. **Lens 2's axis is tilted 0.28 deg from the south pole** (`R_rel` is measured, not exactly diag(-1,1,-1)); within the
   0.84 deg pair-to-pair spread of `R_rel`. The paper's "south pole" convention holds only approximately.
3. **`a1` offset.** Eq. 2 has a free `a1`, so the optical axis ray lands 2.4 px (lens 2) from the fitted centre; harmless.

### 3b. Baseline panorama (`stitching/panorama.py`)
Photometric compensation (step 2) + a plain feathered blend, **no mesh warp**. Not in the paper (it blends with seam carving +
multiband blending, stages 3f-3g); it is the "before" picture that 3c-3e must improve and the fallback output.
- `feather_weights(E)`: lens-1 weight = d1/(d1+d2) in the overlap (d_i = distance to the nearest cell lens i cannot see; masks are
  tiled horizontally so longitude wraps), 1 / 0 in lens-1-only / lens-2-only cells.
- `photometric_correct(img1, img2, rig, E, color="auto")`: intensity compensation at original resolution, colour transfer applied on
  the panorama cells lens 1 sees (a per-pixel colour map commutes with resampling). `color="auto"` is an ADAPTATION safety gate:
  the Eq. 13 transfer is applied only if (1) held-out azimuth-sector CV lowers the pair dE76 by >= 0.5 (`color_transfer.heldout_gain`)
  AND (2) the smoothed overlap colour disagreement does not get worse (`overlap_profile_rms`).
  Reason: on the first version of this data the unconditional transfer made the overlap worse in 3 of 6 shots, and gate (1) alone
  let shot 876 through (pair dE 9.5 -> 8.2 while ring-level agreement worsened 3.9 -> 6.2).
- `EquirectMaps.core_overlap(rim_margin_px)`: overlap cells 100 px away from both lens edges (the vignetted rims are not scene colour).

`python test_scripts/phase3/check_3b_baseline.py` (all PASS; about 8 s per shot):
- weights in [0, 1], lens-only cells keep their lens, weight ramps monotonically 1.00 -> 0.00 across 302 rows, continuous across the longitude wrap;
- panorama has no holes (100% of covered cells non-black); outside the overlap the blend equals each lens;
- **no theta band imprinted on lens 1**: mean L\* change 64-72: +0.0, 72-80: -0.5, 80-88: -0.9, 88-96: -0.9 (limit |3|);
- intensity step lowers the overlap colour disagreement: profile RMS dE 3.61 -> 3.38 (mean of 6 shots; worst single shot +0.17);
- colour transfer was applied in 0 of 6 shots (pair-level gate rejects all: identity 3.7-5.9 vs model 3.9-6.4).

**Baseline for stages 3c-3e** (mean absolute gray difference between the two lenses over the core overlap, lightly smoothed):
**8.03** with photometric correction, 8.63 raw. The mesh warp (3e) must lower this.

How this stage was found to need the step-2 fix: the first panorama had a dark band along the equator; the check script's
first design (profile averaged over theta) could not see it. See "Correction to Section 3". After the fix the band is gone.

Visual check (shot 729, `check_out/3b_pano_photometric.png`): smooth across the equator; fine structures in the overlap (light tubes,
the cabinet join line) look doubled, as expected from the 1.4 deg ring offset (stages 3c-3e). Open points: the colour gate's
ring-level condition (2) is not exercised by any shot after the intensity fix (condition (1) already rejects all six), so it is
retained as a safeguard but currently untested on real data.


### 3c. Features per mesh patch (`stitching/mesh.py`, `stitching/features.py`)
- `Mesh(W, H, rows, cols)`: m x n uniform mesh on I_T in pixel-index coordinates; `cols` UNIQUE vertex columns, the last patch
  column reuses column 0 with an x offset of +W (paper: left and right edges are the same edge). Patch vertices V1..V4 = TL, BL, BR, TR
  (centre is on the R90 side of every edge, so alpha/beta of Eq. 17 are well defined). `locate` gives the patch and the bilinear
  weights (Eq. 16), `interpolate` gives F_hat from deformed vertices, `centroids` gives the intensity-weighted O_k and its bilinear (s,t).
- `find_features`: matcher registry (`MATCHERS`); default SIFT (mutual NN + ratio 0.8) on the I_T / I'_T strips; then a gate against the
  local (azimuth-sector) median displacement, 1.0 deg. **ADAPTATION**: the paper only cites [28] for features; LightGlue (your
  `utils/feature_matching.py`) needs torch, not installed, so register it in `MATCHERS` later.
- **ADAPTATION, tuned on dev data**: SIFT contrastThreshold 0.01 and a 30 px rim margin. First run with 0.04 and the 100 px photometric margin
  gave 8-62 matches per shot (check failed: need >= 100). Sweep (4 shots, gated matches): contrast 0.04: 89/56/152/51; 0.02: 142/97/178/70;
  0.01: 254/182/288/166; 0.005: 416/275/417/333, all with median dtheta 1.1-1.3 deg, so the extra matches are real.
- `python test_scripts/phase3/check_3c_features.py 8` (all PASS):
  - mesh: weights sum to 1 (err 2e-16), sum w_i V_i reproduces points incl. the wrap column (9e-13 px), centre on the R90 side of all four edges,
    intensity centroid moves to the bright side ((s,t) = (0.82, 0.50)), black patch falls back to the centre;
  - matcher on a synthetic known smooth displacement field: 1371 matches, median error 0.11 cells, 99% within 2 cells;
  - real pairs, 8 shots: 166-291 gated matches per shot (mean 238), 67-83% of mutual matches kept; median dphi within 0.17 deg of 0, median dtheta
    +1.08..+1.46 deg, the same as the 3a ring check; matches fall in 58-98 distinct patches per shot (of 1800).
- Check design finding (assumption was wrong, not the code): the first coverage criterion, >= 20 matches in every 30-deg sector, failed in sectors
  60-120 deg (13-16 matches vs 100-350 elsewhere). Overlap area per sector is uniform (18-26 deg thick), so it is not geometry; the scene there is a
  saturated light fixture and a blank wall. Replaced by (a) no empty sector and (b) match density tracks texture: Spearman rho = 0.52 (weak but
  positive). Consequence for 3d: sparse sectors must be carried by the structure term (E_s) and an identity prior.


### 3d. Mesh deformation (`stitching/mesh_deformation.py`)
Unknowns are the vertex displacements u (periodic columns). E_f = |sum_i w_i u_i - (F' - F)|^2 (Eq. 16); E_s per patch over the four
triangles (TL-BL, BL-BR, BR-TR, TR-TL) = |O_hat - (V_a + alpha dV + beta R90 dV)|^2 (Eq. 17-20), O_hat the bilinear combination of the
deformed vertices with the intensity-weighted centroid's coordinates; E_I = gamma1 E_f + gamma2 E_s (Eq. 21) solved with scipy sparse
`spsolve`; boundary: top-edge y fixed, left/right edge periodic.
- **Correction of the printed text**: Eq. 17 prints alpha = (O - V1).(V2 - V1) / |V2 - V1|; Eq. 18 then does not reproduce O at zero
  deformation. The division must be by |V2 - V1|^2 (checked: reproduction error 3.6e-15 px).
- **ADAPTATION** gamma1 = 1, gamma2 = 1 (not in the text) from the sweep below; identity prior gamma0 = 1e-3 (frees nothing, removes the free
  similarity motion of featureless regions); Huber IRLS (4 passes, 5 px) on E_f.
- `python test_scripts/phase3/check_3d_mesh.py 8` (all PASS):
  - operators (synthetic): E_s = 0 for a global translation (9e-16) and for a similarity transform of one patch (1.5e-13; the neighbouring patch
    reads 7.4 px, so the term is not trivially zero); shear gives 7.5 px; no features gives u = 0; top row u_y = 0 exactly; periodic seam:
    displacement 9.0/13.0 at x = W-40, W-3, 3, 40; known smooth field recovered on held-out features (median 0.11 px, p90 0.57 px);
    with 10% gross outliers held-out error L2 3.54 px vs IRLS 0.38 px (this justifies the adaptation); E_I 8.75e4 -> 699.
  - real pairs, 8 shots (1 px = 0.1 deg): median feature offset 12.5 px unwarped -> **4.40 px** with a whole 60-deg sector held out
    (worst shot ratio 0.45), **1.54 px** with 25% interleaved features held out (worst 1.74); fit on all features 1.2-1.5 px.
  - no folded patch (smallest corner-area ratio 0.91), |u| max <= 1.02 x the largest feature shift.
  - sweep (leave-sector-out / interleaved, px): 15x30: g2 0.1 3.97/1.72, 1 4.18/1.90, 10 6.47/2.63; 30x60: 5.07/1.04, 4.40/1.54, 6.68/2.63;
    45x90: 6.43/0.99, 4.76/1.41, 6.69/2.61. Flat between g2 0.1 and 1; chosen 30x60 and g2 = 1 as the middle (not the minimum of either column).
- Reading: the ~1.4 px interleaved floor is what a smooth mesh cannot remove (parallax scatter); 4.4 px is the cost of extrapolating into a
  sector without matches (blank wall / saturated lamp in this scene).


### 3e. Render the warped target (`stitching/mesh_deformation.py`: `inverse_map`, `render`, `WarpMaps`)
The vertex field gives the forward map x -> x + D(x) (per-patch bilinear, exactly the interpolation of Eq. 16). cv2.remap needs the inverse,
found by the fixed-point iteration x <- y - D(x) on a 4x coarser grid (padded by one sample per side) and upsampled. Output pixels whose source row
would lie outside the image (the free bottom boundary pushes content up by about 8 px there) are returned as invalid (`inside`), as is anything whose
source was invalid. Longitude wraps (BORDER_WRAP). About 0.5 s per image.
- `python test_scripts/phase3/check_3e_render.py 6` (all PASS), the same six shots as the 3b baseline:
  - renderer: identity mesh returns the image exactly (max diff 0); a constant 12.5 px shift equals the direct wrapped shift incl. the seam (0); bright
    dots land where the vertex field says (max centroid error 0.01 px); inverse converged to 2e-11 px;
  - **overlap MAD 8.03 -> 4.21** (every shot lower, worst-shot ratio 0.70);
  - **held-out**: mesh fitted without one 60-deg sector, MAD measured in that sector: improved in 32 of 32 sector-shots;
  - **independent features re-detected on the warped image** are aligned: median offset 12.7 -> 1.4 px (0.14 deg), 151-416 matches per shot;
  - no jump across the left/right edge (edge/neighbour column difference 0.73-1.49); mean |u| 1.4 px at theta <= 20 deg vs 11.3 px in the overlap.
- Visual (check_out/3e_ba.png, anaglyph red = lens 1, cyan = lens 2): before, the lamp edges, wall lines and radiator grille show red/cyan fringes;
  after they are grey.
- Mistakes found by this check (see NOTES_MISTAKES.md M10, M11): upsampling clamped at the border and a y-clip inside the iteration broke the
  identity render (max diff 13 -> 0); the fixed-point residual was 6 px in one shot because of the missing-source pixels at the bottom (now masked,
  not hidden); the first dot test had overlapping measuring windows (check assumption, not code).
- Remaining after 3e: the doubling is gone but a visible blend seam/ghost can remain from residual parallax (~1.4 px floor) and the lens-rim
  vignetting; 3f seam + 3g multiband address that.


### 3f. Seam search (`stitching/seam_carving.py`)
Eq. 26 for one image (temporal term dropped): e(I) = |dI/dx + dI/dy| (Sobel on blurred gray, columns wrap), cost sum_i (e(I_hat_T(s_i)) - e(I'_T(s_i)))^2 +
lambda_1 (s_i - s_{i-1})^2 over a closed 8-connected path, one pixel per column (eta = W), solved exactly by dynamic programming over columns for all start rows
at once with closure enforced (end row within one row of the start). Mask: rows above the seam = target (1), below = reference (0).
- **ADAPTATION lambda_1 = 2** (not in the text; row changes 804 / 432 / 248 / 113 for lambda_1 0.5 / 2 / 8 / 32 at margin 30; gray difference along the seam is flat
  5.4-5.6 for lambda_1 2-32, so I took the smallest that is not rough).
- **ADAPTATION: seam restricted to cells >= 30 px from the usable edge of both lenses.** Finding: the printed Eq. 26 compares gradient energies only, and in the dark flat
  vignetted rims both images have e ~ 0, so the seam can ride there at no cost although the images differ in brightness. With the rims allowed, the mean gray difference along the
  seam was 8.05 against 5.69 for a plain mid-overlap line (the check FAILED); with a 30 px margin 5.43, at 60 px 5.20, and at 100 px no closed seam exists (overlap too thin at the
  sensor-clipped longitudes). Margin 30 chosen for robustness (matches the feature margin), not as the minimum.
- `python test_scripts/phase3/check_3f_seam.py 6` (all PASS):
  - DP equals exhaustive search on a 5x6 closed problem (6.5784 both), reported cost equals the recomputed Eq. 26 value; random problems are closed and 8-connected;
    seam avoids a high-cost block, never uses forbidden cells, row changes fall with lambda_1 (431, 341, 126, 15, 0), mask is binary with one transition per column;
  - real pairs, 6 shots, 0.3 s each: closed, inside both lenses' validity, mask consistent with validity; Eq. 26 cost 3186 vs 54417 for the mid-line;
    gray difference along the seam 5.43 vs 5.70 for the mid-line (better in 3 shots, slightly worse in 3: 754, 813, 845).
- Honest reading: the seam does what Eq. 26 asks (it follows structure: gradient mismatch 17x lower than a straight line) but it is not a large brightness gain over the
  mid-line; hiding the remaining difference is the job of 3g (multiband blending).


### 3g. Multiband blending (`stitching/blending.py`)
Burt-Adelson Laplacian-pyramid blend (the paper's refs [25], [33]): each band of the two images is mixed with the same band of the Gaussian-blurred seam mask, then collapsed;
levels = 5 (transition about 2^5 px). Columns are padded with the opposite edge (longitude wrap), rows by replication; only rows within 96 px of the seam are blended,
the rest is copied. (Laplacian pyramids are used here only for blending, not for modelling intensity.)
- **ADAPTATION** `fill_invalid`: each image is extended into its invalid area by the nearest valid pixel before the pyramids, so the black outside a lens does not enter the
  low bands. Honest size of the effect: with a seam 20 px from a black area the output is off by 7 levels without the fill and 0 with it; on the real pairs (seam >= 30 px
  from the lens edge) there is no measurable difference (4 vs 4 dark pixels), so it is a cheap safeguard rather than a measured gain.
- `python test_scripts/phase3/check_3g_blend.py 6` (all PASS):
  - synthetic: pyramid reconstructs the image exactly; mask of all ones / zeros returns A / B; identical inputs return the same image; more than 96 px from the seam the output is
    exactly the chosen source; a circular shift of the panorama (seam crossing the longitude edge) gives the shifted output (max diff 1); a flat 60 -> 200 step transitions over
    74 px with 0 overshoot (levels 1 / 3 / 5: 4 / 18 / 74 px); fill_invalid equals brute-force nearest valid pixel;
  - real pairs, 6 shots: the step across the seam (gray levels, rows s+2 vs s-2) falls from 7.76 with a hard mask to 4.56, the natural gradient of the images there is 4.32
    (so what is left is image content); 0.04-0.13% of band pixels leave the inputs' range by more than 12 levels. Level sweep (mean jump, shot 729): 1: 7.14, 3: 5.14, 5: 4.78, 7: 4.79.
- Visual (check_out/3g_full.png): a clean 360 x 180 panorama, the equator seam is not visible at full-image scale.


### 3h. Whole pipeline and evaluation (`stitching/pipeline.py`, `main.py`)
`stitch_pair(img1, img2, rig, E)` = step 2 photometric correction -> 3a warps -> 3c features -> 3d mesh -> 3e render -> 3f seam -> 3g multiband blend, with timings. Fallbacks, both
flagged in `info`: fewer than 30 matches -> identity warp; no closed seam inside the allowed region -> the 3b feathered blend. (main.py was empty before; its command line changed in 3k: it now writes into an output folder.)
- `python test_scripts/phase3/check_3h_eval.py 12` (all PASS; 12 shots, the 3b shots are not all included, so numbers differ slightly from 3e):
  - **alignment MAD of the sources** (core overlap, gray, sigma 1.5): 7.86 -> 3.81 (52% lower, every shot lower, worst-shot ratio 0.70);
  - **dispersion index** (variance / mean of that difference; MY DEFINITION, the text I have does not define the paper's "index of dispersion" of Table IV): 27.9 -> 8.95, lower in every
    shot; shot 865 only 30.2 -> 28.6 (heavy-tailed difference, probably something that moved or a very bright specular object; not investigated);
  - **independently re-detected features**: median offset 12.7 -> 1.4 px (0.14 deg), worst shot 1.7;
  - **sharpness retention** in the overlap (Laplacian variance of the output over the mean of the two sources): feathered baseline 0.55 -> final 1.03 (doubled structures and blending of
    misaligned images lower it);
  - structure: far (> 100 px) from the seam the panorama is exactly the selected source (max diff 0 over 5.76 M px); no holes (100.00% of covered cells non-black); no jump at the left/right
    edge (5.38 vs 3.68 neighbouring-column jump); bit-identical on re-run;
  - fallback: featureless input does not crash (0 features, warp skipped, flagged);
  - command line: `main.py` on a real pair with the photometric step uncached produces the same panorama (max diff 0), 10 s.
- Timing per pair on this machine (s): features 0.14, mesh 0.64, render 0.53, seam 0.43, blend 0.43 = 2.2 s for stages 3c-3g; the step-2 photometric correction and the equirectangular warp add about 5 s
  (CPU, numpy/OpenCV, unoptimised; the paper's Table VI reports milliseconds, I have not compared).
- Visual (check_out/3h_ba.png, equator crop; baseline top, final bottom): in the baseline the table legs and the grille's horizontal lines are doubled; in the final panorama they are single and sharp.
- What this does NOT show: (1) everything is on one stand-in dataset with a calibration whose rim (theta 90-105 deg) is an unverified extrapolation; (2) the ~1.4 px feature floor is
  parallax the smooth mesh cannot remove, objects close to the rig will still ghost; (3) the colour transfer (Eq. 13-15) was gated off in all shots (no real colour cast in this data);
  (4) no comparison with the paper's numbers (Tables III-VI are not in the text I have) and no video (Eq. 22-25).

### 3i. Upright 360 view (`stitching/upright.py`, `main.py`)  (added after the user saw the 3h output; see NOTES_MISTAKES M13)

3a-3h work in a layout whose poles are the two lens axes (one overlap ring along the equator).  That is internal.  3i resamples the same sphere into the
layout of a dual-fisheye 360 picture: LEFT half (column 1) = the lens-1 hemisphere with its axis at x = W/4, RIGHT half (column 2) = the lens-2
hemisphere with its axis at x = 3W/4, world up = top row, overlaps = vertical bands at the middle line and at the left/right edge.  (First attempt put lens 1 at
the picture centre and split lens 2 over both edges; the user corrected that: "lens 1 in column 1, lens 2 in column 2".  `--lens1-lon 0` gives that variant.)
"Up" is a mounting property, given in the lens-1 frame: `--up 0 1 0` (default; the MeetingRoom shots are upside down in both lenses, ceiling at the image
bottom).  An upright-mounted camera would use `--up 0 -1 0`.  ADAPTATION (the paper does not model it).  `python3 main.py a.png b.png out_dir` (3k) writes `out_dir/panorama.png`, the
upright view; `--working-layout` writes the internal one.

Check: `python3 test_scripts/phase3/check_3i_upright.py 12`.  Expected (all PASS): basis orthonormal and not mirrored (right = image -x); middle of the left half = lens-1
axis, middle of the right half = lens-2 axis, top row = world up (all within 1e-3); left half seen by lens 1 and right half by lens 2 (100%); an analytic direction field survives the resampling (max error 0.011 levels); lens-1
image-bottom pixel in the upper half, image-top in the lower half, image-right left of centre; overlap bands at the middle line and the edge (100%) and none at the middle of either half; 100%
coverage; per shot: solid-angle-weighted mean level unchanged (0.00), no wrap seam (median jump 1 vs 1), ceiling lights in the top third (156-178 vs 101-125).
Limits: bicubic resampling a second time costs a little sharpness (not measured separately); the strongest check of "upright" for a new camera is still to look
at the picture.

### 3j. Perspective views (`stitching/views.py`; exported by `main.py` since 3k)  (for Gaussian-splat trainers, which expect ordinary pinhole images)

A view is a pinhole image of a limited field of view (default 90 deg, 1600 px): straight lines stay straight, no stretch, no black corners.  Two sources:
`fisheye` = cut straight from ONE raw fisheye through the calibrated lens model (no stitching; per lens one view along the axis + a ring of 6 views tilted 45 deg =
14 views per shot) and `panorama` = the 6 cube faces of the stitched upright panorama (may cross the lens boundary).  `python3 main.py lens1.png lens2.png out_dir` (3k) writes PNGs and `views.json` (K and R_c2w per view, OpenCV convention: world X right, Y down, Z = lens-1 axis).  The poses are ROTATIONS ONLY: all views of a shot share one
camera centre; place them with the shot's own COLMAP pose.  A single shot has no baseline, so it cannot give a splat by itself; a splat needs many shots.

Check: `python3 test_scripts/phase3/check_3j_views.py 3`.  Expected (all PASS): intrinsics from the field of view; centre ray = view direction; 90 deg view has a 54.7 deg corner
and a 45 deg edge; rotations orthonormal with det +1 incl. straight up/down; cube-face directions as documented; the 6 faces cover 20000 random directions exactly once;
a great circle is straight in the view - exact test 2e-4 px, rendered from the panorama median 0.18 px / 99% 0.68 px (grid-quantisation limit 0.7 px/cell, bar 1 px);
views.json reproduces the rendered pixels (0.02 grey levels); a view from the raw fisheye equals the same view from its 3a warp (1.0 level); views the lens cannot see are
flagged invalid; per shot the panorama faces have no dark corners, the fisheye views are 100% valid and cover 98.7% of the sphere.
Limits: the pose file is only as good as the up direction and the calibration; the fisheye views stop at ~95 deg from each axis (the sensor frame clips the image circle), so
the thin band at the equator is covered only by the panorama views; the nadir shows the camera's own stand.

### 3k. One command: `main.py`, calibration as a function (`calibration/calibrate.py`)

```
python3 main.py LENS1.png LENS2.png OUT_DIR --calib calib.json
python3 main.py LENS1.png LENS2.png OUT_DIR --colmap MODEL_DIR --images IMAGE_DIR     # calibrate first
```
OUT_DIR gets `calib.json` (when calibrated), `panorama.png` (upright, left half lens 1 / right half lens 2), `panorama_faces/` (6 cube faces + views.json),
`fisheye_views/` (per camera an axis view + a ring of 6 views tilted 45 deg = 14 views + views.json), `summary.json`.  Options: `--fov --size --tilt --ring --width --up
--lens1-lon --no-faces --no-fisheye`.  About 25 s per shot (10 s panorama, 12 s fisheye views, 2 s faces; +8 s when calibrating).
The calibration code that sat at the top level of `test_scripts/run_calibration.py` (hard-coded paths) moved UNCHANGED into `calibration.calibrate.calibrate_from_colmap`;
`run_calibration.py` is now a 3-line wrapper.  Verified by reproduction: the function's output equals the committed calib.json in every number (max diff 0) and main.py --colmap
writes a byte-identical file.  `export_views.py` (3j) was removed: main.py replaces it.
"Calibrate from my input" means: from a COLMAP model of your camera (+ its images).  The paper's own concentric/swivel calibration (Eq. 4-8) is NOT implemented (decision: the
real camera's calibration will be supplied as calib.json).  The calibration it produces is the dev stand-in: the 90-105 deg ring is extrapolated (see calib.json provenance).

Check: `python3 test_scripts/phase3/check_3k_main.py`  (~1.5 min; runs the real command line in fresh folders).  Expected (all PASS): run A (--calib): the four steps print; panorama.png =
to_upright(stitch_pair) bit for bit; 6 faces; 14 fisheye views = 7 per camera; lens-1 views along +Z and lens-2 views along -Z, each ring 45 deg from ITS axis and 60 deg apart;
every view 1600x1600 and fully valid; exported views equal the library render (max diff 0); summary.json agrees.  Run B (--colmap): calib.json byte-identical to the committed one
and the same panorama.  Run C (--fov 80 --size 800 --ring 4 --tilt 30 --no-faces): 10 views, tilt 30, fx = 400/tan 40.  Run D: unreadable image, --colmap without --images,
missing calibration file -> exit 1 with a one-line message and no traceback (the last one was a FAIL on the first run: a traceback; fixed in main.py).

## 5b. Lixel K1 data (`areo_outside`, `atrim_morning`): analysis, calibration fix and a trial run (the batch pipeline is NOT done)

Full write-up: [`LIXEL_K1_DATASETS.md`](LIXEL_K1_DATASETS.md).  Mistake entries: NOTES_MISTAKES M17, M18.  Commits: 1cd610a (converter fix + README), db28da0 (docs).

Done:
* Dataset analysis: 5465 / 805 left-right pairs, 4000x3000; trajectory.tum (10 Hz, IMU frame, metric) covers 5411 / 748 of them; calibration files identical in both datasets; left/right capture offset about 16 us.
* `KB4_Lixel_to_Polynomial_Json.py` fixed: fit range `--theta-max-deg` (default 100) so the overlap ring exists, monotonicity guard (M17). Fit error 0.01 / 0.14 deg.
* `main.py` run on real pairs with `--calib calib_lixel.json --up 0 -1 0`: upright panorama, clean seam (looked at on 3 frames).
* Trial (`trial_cubes/trial.py`, uncommitted): panorama oriented to the IMU frame, 6 faces, rig pose from the trajectory, `cameras.json`.  About 7 s per frame.  Front face looks along the walking
  direction, operator in the back face, no mirroring; IMU z axis in world 0.89-0.96 agrees with the horizon in the front face.

Check status (honest): there is **no check script** for this part yet. Visual checks on 3 frames only. The front-face-to-motion angle was 18.7 and 28.6 deg on two moving frames: plausible for a handheld
scanner, not a tight test.  Unverified: IMU axes x forward / y left, TUM quaternion order, direction of `extrinsic_camera_lidar.yaml`.

Decisions: one converted calibration for both datasets; trajectory used as it is; faces = fixed rotations relative to the IMU-aligned rig with one shared translation; only frames with a pose;
`--every-m` option (default all); the 10 cm IMU-to-camera offset left out by default.

Plan (each step: code, check script, this file, detailed commit): 1 calibration in the repo + camera.yaml guard; 2 pairing/selection; 3 batch driver `make_cubes.py` (resumable);
4 `rig.json` + rig pose per timestamp; 5 pose check script (walking-direction angle over many frames, consistency of the 6 orientations).

---

### 5c. Step 4a: batch converter `make_cubes.py` for the Lixel recordings (implemented, check script ALL PASS)

Files: `make_cubes.py`, `lixel_data.py`, `calibration_data/lixel_k1/`, `test_scripts/phase4/check_4a_cubes.py`, `test_scripts/phase4/measure_rim_margin.py` (helper, not a PASS/FAIL check: diagnoses an empty photometric overlap and suggests `rim_margin_px`; README Troubleshooting).  Full description: LIXEL_K1_DATASETS.md section 11.  NOTES_MISTAKES M19.
Check (`venv/bin/python test_scripts/phase4/check_4a_cubes.py`, ~1 min, 29 checks, all PASS): pair counts 5465 / 805 and 5411 / 748 covered, every uncovered pair before the first pose; `--every-m` thins;
interpolation exact at a pose and SLERP/linear in between; IMU +x = direction of motion on both whole recordings (median +1.3 / -0.9 deg) and the w,x,y,z order fails (p90 > 150 deg);
IMU axes orthonormal and within 1 deg of lens-1 +x / -y; 6 face rotations orthonormal looking along IMU +x +y -x -y +z -z; real 4-frame run with 2 workers (6 faces 1600 px, cameras.json,
one shared translation, q_world = rig quaternion x fixed rotation, same relative rotations in every frame, 24-line cameras_tum.txt); resume (0 processed, no file touched; stale half-written folder redone);
calibration guard and bad-folder messages without a traceback.
Measured on real frames: 28.5 frames/min with 8 workers (24 frames of areo_outside), 1.4 GB per process, 4.4 MB per frame (jpg q95).
First real run (user, tmux): 5 of the first 100 `atrim_morning` frames failed, and the photometric step was off for ALL frames: fixed in NOTES_MISTAKES M20 (per-lens `rim_margin_px`, 45 for the Lixel lens; check_4a gained 4 checks).
NOT verified: the clock offset between camera and trajectory (`--time-offset`, default 0), the ~10 cm IMU-to-camera lever arm (`--cam-offset`, off), the exact camera-IMU rotation (about 1 deg).
The full conversion (6159 frames) has not been run yet.

---

## 6. Not done

- Phase 4: temporal consistency for video (Eq. 22-25).
- `concentric_calibration.py` and `checkerboard.py` are unused (old model).
- Real-camera `calib.json` (same schema) to replace the dev stand-in.
- A test pair with a real colour cast, for Eq. 13-15.
- Run the full Lixel K1 conversion (`make_cubes.py`, 6159 frames); measure the camera-to-trajectory clock offset; check script for the KB4 converter.
