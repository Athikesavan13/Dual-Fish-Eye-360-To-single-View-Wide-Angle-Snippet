# NOTES_MISTAKES.md — primary log of mistakes and their fixes

Rule for this file: for every mistake record (1) the symptom, (2) the exact code that caused it,
(3) the exact lines that fixed it, (4) the commit and files touched, (5) how it is checked now.
Only the causing and fixing lines are quoted. Whole files are shown only as a small diagram.
Append new entries at the bottom; never delete old ones. Entries marked OPEN are not fixed yet.

Index
| # | Mistake | Where | Status | Commit |
|---|---|---|---|---|
| M1 | Dark band at the equator (SH fit used vignetted rims) | photometric/intensity_model.py | fixed | 19680f2 |
| M2 | Doubled structures in the overlap (about 1.4 deg theta offset) | calibration + stitching | OPEN, 3c-3e | - |
| M3 | Lens model inverted: r = poly(theta), paper Eq. 2 is theta = poly(r) | calibration/fisheye_model.py | fixed | 8de1c8f |
| M4 | Lens 2 mapped with (theta, phi + pi) | photometric/*.py | fixed | 8de1c8f |
| M5 | Eq. 14 feature vector had an invented 9th term | photometric/color_transfer.py | fixed | c044cf4 |
| M6 | Eq. 13 used one global M instead of one per query colour | photometric/color_transfer.py | fixed | c044cf4 |
| M7 | Eq. 5 torsion formula wrong (dead code) | calibration/concentric_calibration.py | not used, left | - |
| M8 | My own review claims that were wrong | conversation | retracted | - |
| M17 | KB4 converter fitted theta only to 90 deg: empty overlap ring, stitcher crashed on the Lixel data | KB4_Lixel_to_Polynomial_Json.py | fixed | 1cd610a |
| M18 | My wrong statements about the Lixel data (left/right offset "17 ms", nearest-time pairing) | conversation | retracted | - |
| M19 | Trial combined camera-lidar and IMU-lidar extrinsics in inconsistent directions (IMU up/forward off by up to 1.2 deg) | trial_cubes/trial.py | fixed in lixel_data.py | this commit |
| M20 | Hard-coded 100 px rim margin: intensity compensation silently skipped on EVERY Lixel frame, colour gate crashed on ~5% (found in the user's first real run) | photometric/intensity_model.py, stitching/panorama.py, projection.py, rig.py | fixed | this commit |

---------------------------------------------------------------------------------------------------

## M1. Dark band at the equator caused by my step-2 intensity correction (FIXED)

Symptom. The stage-3b baseline panorama had a soft dark band along the equator. A profile of lens-1
lightness by polar angle showed the correction darkened lens 1 by 10-26 L* at theta 68-84 deg (where
lens 1 is the main source) and brightened it by +5..+12 L* near its own rim.

Cause. The overlap region Omega used to fit the spherical-harmonic model (Eq. 9-10) included the
vignetted rim of BOTH lenses (L* about 52 falling to about 19 in the last few degrees). Lens 2's dark rim
sits at theta1 74-78 deg, so lens 1 was pulled down to imitate it.

Why I missed it. My metric was the azimuth-profile RMS, which averages over theta, so it could not see a
theta-dependent artifact. The earlier "5.50 -> 3.50" was true for that metric and hid the defect.

Code that caused it (photometric/intensity_model.py, Omega was only the geometric overlap):

```python
    px_in2 = rig.sphere_to_px2(d1)
    r2 = np.hypot(px_in2[:, 0] - rig.c2[0], px_in2[:, 1] - rig.c2[1])
    in_omega = (r2 < rig.circle2 - 6)          # <- includes the dark rim of both lenses
    d_om = d1[in_omega]
```

Lines that fixed it (same file, commit 19680f2):

```python
    in_omega = (r2 < rig.circle2 - 6)
    if rim_margin_px:                                    # ADAPTATION: drop the last ~5.5 deg of each lens
        e1 = rig.edge_distance(np.stack([U1[v1], V1[v1]], 1), 1)
        e2 = rig.edge_distance(px_in2, 2)
        in_omega &= (e1 >= rim_margin_px) & (e2 >= rim_margin_px)
    if in_omega.sum() < min_omega:                       # nothing to fit on: leave image unchanged
        return img1_bgr.copy(), dict(skipped=True, n_omega=int(in_omega.sum()), guard_hit_frac=0.0)
    d_om = d1[in_omega]
```

and the new parameters on the signature:

```python
-  ... taper_deg=10.0):
+  ... taper_deg=10.0, rim_margin_px=100, min_omega=500):
```

Supporting helper added in calibration/rig.py: `DualFisheye.edge_distance(px, lens)`, the distance from a
pixel to the usable edge (image circle or sensor frame, whichever is closer).

Files changed: photometric/intensity_model.py, calibration/rig.py, PROGRESS.md.

Evidence (margin sweep, lens-1 L* change at theta 72-80 deg): margin 0 gives -20.0, 70 gives -0.9,
140 gives -0.5, 200 leaves no samples at the sensor-clipped longitudes. Correction range went from
-43..+37 to -14.5..+7.8 L*; guard hits from 2-3% to 0.35% or less.

Check now: test_scripts/phase3/check_3b_baseline.py, item "no theta band imprinted on lens 1"
(mean L* change per theta band stays under 1).

---------------------------------------------------------------------------------------------------

## M2. Doubled structures in the overlap (OPEN, to be fixed by stages 3c-3e)

Symptom. In the 3b baseline panorama, fine structures in the overlap (light tubes, cabinet joint) appear
twice. Baseline overlap mean gray difference (core overlap) is 8.03; 3e must lower it.

Cause (not a bug in the stitching code). Matched features from the two lenses land 1.1-1.7 deg apart in
theta (20-30 fisheye px), azimuth aligned (median dphi about 0). It mixes two things I cannot separate here:
- parallax from the baseline between the lenses along the optical axis;
- polynomial extrapolation error: COLMAP only observed theta <= 90 deg, the overlap ring is 90-105 deg.

Code where it shows (no wrong line; it is the shared-sphere mapping, correct by construction):

```python
# calibration/rig.py   lens 2 reached by one fixed rotation, no translation model
x2 = R_rel @ x1          # R_rel about diag(-1, 1, -1)
```

Planned fix. Mesh deformation of the target panorama on matched features (paper Eq. 16-21). Real
camera calibration will tell parallax from extrapolation error.

---------------------------------------------------------------------------------------------------

## M3. Lens model inverted (FIXED)

Paper Eq. 2: theta = sum a_i (r / R_NORM)^(i-1). The original repo computed r as a polynomial in theta.

Cause (calibration/fisheye_model.py at 03df8c8):

```python
def poly_eval(coeffs, theta):
    # r_tilde = a1 + a2*theta + a3*theta^2 + ... + a6*theta^5
    return a[0] + a[1]*t + a[2]*t**2 + a[3]*t**3 + a[4]*t**4 + a[5]*t**5
...
    u = u0 + r_tilde * np.cos(phi)          # projection used r = poly(theta)
```

Fix (commit 8de1c8f, same file rewritten around the paper's form):

```python
R_NORM = 1000
def theta_of_r(coeffs, r):
    x = np.asarray(r, dtype=np.float64) / R_NORM
    return np.polynomial.polynomial.polyval(x, coeffs)     # theta = poly(r), Eq. 2
```

Unprojection is now direct; projection inverts the polynomial with a vectorised Newton step
(`r_of_theta`). Check: pixel -> ray -> pixel round trip max error 1.5e-12 px (run_calibration.py).

---------------------------------------------------------------------------------------------------

## M4. Lens 2 mapped with (theta, phi + pi) (FIXED)

Cause (03df8c8, photometric/color_transfer.py:289 and photometric/intensity_model.py:264):

```python
phi2_corr = phi1 + np.pi         # wrong: lens 2 looks the other way, so theta2 = pi - theta1, phi2 = pi - phi1
```

Fix: no angle shortcut. Lens 2 is reached through the measured rotation (calib.json
`R_rel_lens1_to_lens2`, about diag(-1, 1, -1)) in calibration/rig.py (`sphere_to_px2`, `px2_to_sphere`).
Check: test_scripts/phase3/check_3a_equirect.py (ray round trip 1.5e-6 deg; 645 matches median dphi +0.021 deg).

---------------------------------------------------------------------------------------------------

## M5. Eq. 14 feature vector had an invented 9th term (FIXED)

Cause (03df8c8, photometric/color_transfer.py:76):

```python
        z2 * h**2               # 9: zeta^2 h^2  (fills 9th dimension)
```

Fix (commit c044cf4): the paper's list is [l, z, h, zh, z^2, h^2, sqrt(zh), cbrt(z^2 h), cbrt(z h^2)]:

```python
return np.stack([l, z, h, z * h, z ** 2, h ** 2,
                 np.sqrt(z * h), np.cbrt(z ** 2 * h), np.cbrt(z * h ** 2)], axis=1)
```

---------------------------------------------------------------------------------------------------

## M6. Eq. 13 used one global colour matrix (FIXED)

Paper weights are 1/||q(R_k) - q(R)||^2 with R the pixel being transformed, so M depends on the colour.
The old code solved one M for the whole image. Fixed in `solve_M` (commit c044cf4):

```python
d2 = ((Q_src[None, :, :] - q_query[:, None, :]) ** 2).sum(-1)      # (G,N), distance to each query colour
w = 1.0 / (d2 + eps)
```

with a 17x17x25 colour LUT (trilinear) for speed. Eq. 13 as printed mixes 3-D and 9-D, so the regression
targets the 3-D R' (ADAPTATION).

---------------------------------------------------------------------------------------------------

## M7. Eq. 5 torsion formula wrong (dead code, left in place)

calibration/concentric_calibration.py at 03df8c8 computes the wrong quantity. Paper:
tau = |1 - C_dot . C_dot|^(3/2) / |C_ddot|.

```python
num = abs(1 - np.dot(cd, cdd))                    # wrong dot product (C_dot . C_ddot)
den = (np.linalg.norm(cdd) + 1e-12) ** 1.5        # wrong exponent placement
```

Not fixed, because concentric swivel calibration is not used (calibration comes from calib.json).
The file and checkerboard.py are unused dead code and could be removed.

---------------------------------------------------------------------------------------------------

## M8. My own review claims that were wrong (retracted after the paper text arrived)

- I said Eq. 2 had r = poly(theta); the paper is theta = poly(r) (M3 stands).
- I said `fit_gains` was wrong; it already matched Eq. 10.
- I said R_rel as a parameter is not in the paper; it is only the Eq. 9 text's shared-sphere convention.
- The Eq. 14 9th term should be h^2 (M5), not as I first described.
- First calibration dropped OpenCV k3 and k4, giving tens of px error at the rim; fixed by a dense quintic fit.
- Random-fold CV for colour transfer leaked; replaced by azimuth-sector folds (no gain on this data).
- The unconditional colour transfer made the ring worse; added the held-out ring-level gate.

---------------------------------------------------------------------------------------------------

## Diagram: where each mistake sits in the pipeline

```
 calib.json --> fisheye_model.py (M3) --> rig.py (M4, M2) --> projection.py (3a)
                                              |
        intensity_model.py (M1) --> color_transfer.py (M5, M6) --> panorama.py (3b)
                                                                       |
                                              [3c-3e mesh warp: fixes M2]
```

---------------------------------------------------------------------------------------------------

## M9. Stage 3c: too few matches because I reused the photometric rim margin for the matcher (FIXED)

Symptom. First run of check_3c: 8-62 gated matches per shot (need >= 100), and a coverage check failed.
Cause. Two inherited parameters, both wrong for matching: the 100 px rim margin (made for the intensity fit; leaves a 2-degree strip
for the matcher) and SIFT's default contrastThreshold 0.04 (too high for a low-contrast, vignetted indoor scene).

```python
# stitching/features.py, first version
def sift_matcher(g1, g2, mask, nfeatures=8000, ratio=0.8):      sift = cv2.SIFT_create(nfeatures=nfeatures)
def find_features(..., erode_px=12, margin_px=100, **kw):
```
```python
# fixed
def sift_matcher(g1, g2, mask, nfeatures=8000, ratio=0.8, contrast=0.01):   sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast)
def find_features(..., erode_px=12, margin_px=30, **kw):
```
Also: the check's "every 30-deg sector has >= 20 matches" assumed uniform scene texture; replaced by "no empty sector" plus "density tracks
texture" (see PROGRESS.md 3c). Files: stitching/features.py, test_scripts/phase3/check_3c_features.py.

---------------------------------------------------------------------------------------------------

## M10. Stage 3e: the inverse map was wrong at the borders (FIXED)

Symptom. check_3e: identity mesh did not return the image (max diff 13), a pure shift was off by 19, and the seam-jump ratio was 2e7 (columns 0 and 1
identical).  Cause: the coarse inverse map was upsampled with cv2.resize, which clamps at the border, and y was clipped inside the iteration, which flattens
the padding samples.

```python
# first version (stitching/mesh_deformation.py, inverse_map)
Y, X = np.meshgrid(yc, xc, indexing="ij")                          # coarse grid, no padding
x, y = X - D[..., 0], np.clip(Y - D[..., 1], 0, H - 1)             # clip inside the iteration
mx = cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
```
```python
# fixed: one padding sample per side, no clip until after the upsampling, crop
xc = (np.arange(-1, nx + 1) * scale) + (scale - 1) / 2.0           # same for yc
x, y = X - D[..., 0], Y - D[..., 1]
up = lambda a, i: cv2.resize(a, ((nx + 2) * scale, (ny + 2) * scale), interpolation=i)[scale:scale + H, scale:scale + W]
my = np.clip(up(y.astype(np.float32), cv2.INTER_LINEAR), 0, H - 1)
```

## M11. Stage 3e: pixels with no source were treated as if they had one (FIXED), and a test with overlapping windows (check assumption)

Shot 876 had a forward residual of 6 px: at the bottom rows the free bottom boundary pushes content up, so the output pixel needs a source row beyond the
image; the clip hid that.  Fix: `inside` mask (source row in [0, H-1]) returned by `inverse_map`, used by `render` to invalidate those pixels, and the
residual is reported only where a source exists.  The dot test's failures (2.39 px) were two dots 13 px apart inside each other's measuring window (checked
per dot); the check now enforces a 40 px separation.  Files: stitching/mesh_deformation.py, test_scripts/phase3/check_3e_render.py.

---------------------------------------------------------------------------------------------------

## M12. Stage 3f: Eq. 26 as printed lets the seam ride in the vignetted rims (ADAPTED)

Symptom. check_3f failed its usefulness check: gray difference along the seam 8.05 vs 5.69 for a plain mid-overlap line.  The DP is exact (verified against
exhaustive search); the cost is the paper's.  Cause: the cost compares gradient energies, which are ~0 in the dark flat rim of BOTH lenses, so the rim is free.

```python
# first version: any cell seen by both lenses is allowed
allowed = cv2.erode((vh & E.valid2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
```
```python
# fixed (stitching/seam_carving.py): stay >= 30 px away from the usable edge of both lenses (same margin as the matcher)
def seam_allowed(E, valid_hat, margin_px=30, erode_px=5):
    ok = E.core_overlap(margin_px) & valid_hat & E.valid2
    return cv2.erode(ok.astype(np.uint8), np.ones((erode_px, erode_px), np.uint8)).astype(bool)
```
Also: cv2.Sobel does not support BORDER_WRAP (crashed the first run); columns are padded by hand in `edge_energy`.  Files: stitching/seam_carving.py,
test_scripts/phase3/check_3f_seam.py.

---------------------------------------------------------------------------------------------------

## M13. Output layout: lens axes at the poles, picture not upright (found by the user on viewing the result; fixed in 3i)

Symptom. The panorama written by stages 3a-3h showed one fisheye filling the whole top half and the other the whole bottom half, rotated and with the
ceiling at the bottom (the raw shots are upside down in both lenses).  It was an internal layout, not the 360 view a viewer expects.  I reported "no holes,
no seam, sharper" and never looked at the picture as a viewer would; every check was written against the same layout, so none could notice it.

Cause (stitching/projection.py, design of 3a): the sphere's polar axis was chosen as the lens-1 optical axis.
```python
# stitching/projection.py (3a): theta measured from the lens-1 axis; row 0 = lens-1 axis, last row = lens-2 axis
self.theta = (np.arange(H) + 0.5) / H * np.pi
D = theta_phi_to_ray(TH, PH)            # (sin t cos p, sin t sin p, cos t) in the LENS-1 frame
```
That layout is kept on purpose for stages 3c-3g (the overlap is one clean horizontal ring, which the mesh, the periodic left/right edges and the seam DP rely
on).  Wrong was only that it was also the final output.

Fix (new file stitching/upright.py; main.py): a last step that resamples the same sphere with world UP as the pole, lens 1 at the centre column, lens 2 at the
left/right edges, overlaps as vertical bands at lon +-90 deg.
```python
f, r, u = upright_basis(up, forward)            # up = (0,1,0) in the lens-1 frame: image-DOWN is world up for these upside-down shots; r = f x u (not mirrored)
d = cos(lat)cos(lon) f + cos(lat)sin(lon) r + sin(lat) u
theta = arccos(d_z);  phi = atan2(d_y, d_x) % 2pi          # back into the working layout
out = cv2.remap(padded_pano, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
```
The "up" vector is a property of how the camera is mounted (ADAPTATION, `--up X Y Z` in main.py), not something the paper models.
Lesson: view the final image in the orientation the user will see, not only numbers.  Check: test_scripts/phase3/check_3i_upright.py.
Two of its first-run failures were the check's fault, not the code's: mean level compared per cell (the two layouts weight cells differently; now solid-angle
weighted) and a mean wrap-jump fooled by a genuine pillar edge on the wrap column (now a median).  Files: stitching/upright.py, main.py,
test_scripts/phase3/check_3i_upright.py.

Second correction to the same item (user, after seeing the first fix): the first upright view still was not the wanted arrangement.  I had put lens 1 at the
centre of the picture and split lens 2 across the left and right edges.  Wanted: column 1 = the lens-1 hemisphere, column 2 = the lens-2 hemisphere, i.e. each
3a strip turned so that its lens axis sits in the middle of its own half.  Causing line was a single constant, the longitude of the lens-1 axis:
```python
lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi                                  # lens-1 axis at the centre column
```
```python
lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi - np.radians(lens1_lon_deg)      # lens1_lon_deg = -90 -> lens-1 axis at x = W/4 (left half)
```
The check asserted the wrong layout too (it encoded my reading), so it passed; it now also tests that the left half is seen by lens 1 and the right half by lens 2
(100% each), and that the overlaps are at the middle line and the edge.  Lesson: when the user describes the picture they want, restate it as a concrete
pixel-position test (which lens at which x) before writing code.

---------------------------------------------------------------------------------------------------

## M14. Stage 3j: my straight-line check measured the wrong thing (check bug, code was right)

Symptom. check_3j failed "a great circle is a straight line in the view": residual median 1.38 px, 99% 3.14 px.  Cause: the check painted a band of constant angular width and
fitted a line to EVERY band pixel; in a perspective view a constant-width band looks up to ~2x wider toward the edge of a 90 deg view, so the residual was the band thickness.
```python
ys, xs = np.nonzero(im[..., 0] > 127); A = np.c_[xs, np.ones_like(xs)]; k = lstsq(A, ys)        # fits all band pixels -> measures thickness
```
```python
cen = [ys[xs == c].mean() for c in cols]            # centre line per column ...
good = (cnt >= 2) & ~touch                          # ... without columns cut by the view border (biased centroid)
```
Second finding: after that the centre-line residual was 0.18 px median, 99% 0.68, max 0.85, above my 0.6 px bar.  The bar had been chosen before computing the test's own limit: the
painted line lives on the panorama's 0.1 deg grid, 0.7 px per cell at this view scale.  Not loosened silently: an EXACT test was added (zero set of d.n over the pinhole rays,
2e-4 px) and the rendered-panorama test uses a 1 px bar with that reason written in the check.  The code (stitching/views.py) was not changed.
Also: a NameError (missing import) and a broadcast bug in the check's analytic panorama.  Files: test_scripts/phase3/check_3j_views.py.

---------------------------------------------------------------------------------------------------

## M15. Stage 3k: check_3h passed on a STALE file after main.py's behaviour changed in 3i (false pass, found when main.py changed again)

Symptom. When 3k changed main.py to write into an output folder, check_3h failed at "main.py runs end to end" - and its next check, "CLI output equals the pipeline output", still
PASSED.  It had been passing since 3i, when main.py started writing the UPRIGHT view: the check read `check_out/3h_main_out.png`, a file from an earlier run (working layout), and compared
that to the working-layout pipeline output.  I did not re-run check_3h after changing main.py in 3i, so the breakage was not seen.
```python
r = subprocess.run([sys.executable, "main.py", F1[ids[0]], F2[ids[0]], out], capture_output=True, text=True)
cli = cv2.imread(out)                     # reads whatever is on disk, even if the run failed or wrote nothing
```
```python
shutil.rmtree(outd, ignore_errors=True)   # fresh folder: a failed run cannot pass on an old result
r = subprocess.run([sys.executable, "main.py", F1[ids[0]], F2[ids[0]], outd, "--no-faces", "--no-fisheye"], capture_output=True, text=True)
cli = cv2.imread(outd + "/panorama.png"); d = np.abs(cli.astype(int) - to_upright(pano).astype(int))
```
Rule from now on: any check that runs a command deletes its output first, and after changing a shared entry point (main.py) every earlier check that uses it is re-run (3h, 3i, 3j were re-run for 3k).
Also in 3k: a missing calibration file raised a bare FileNotFoundError traceback (check D3 caught it); main.py now validates its inputs and exits with a one-line message.
Files: test_scripts/phase3/check_3h_eval.py, main.py.

---------------------------------------------------------------------------------------------------

## M16. Stage 3k check assumed byte-identical results across library versions (found by running the README in a fresh clone + fresh `pip install`)

Symptom. In a clean venv (numpy 2.2, scipy 1.15, OpenCV 5.1) check_3k failed run B: the --colmap calibration differs from the committed calib.json (max 1.6e-6) and the panorama
differs by at most 1 grey level in 0.0025% of pixels.  The code was right; the check assumed bit-identity, which only holds with the versions the committed file was made with.
```python
same = open(f"{B}/calib.json").read() == open("calib.json").read()            # byte equality
chk("B: ... identical to the committed calib.json", r.returncode == 0 and same, ...)
```
```python
chk("B: ... (same keys, all numbers within 1e-3)", ... and worst < 1e-3, ...)          # 1e-3 = 3 orders above the measured 1.6e-6, far below anything visible
chk("B: panorama equals run A's (max 1 grey level, < 0.1% of pixels differ)", ...)
```
Other effect of the version change, documented in the README, not a defect: SIFT in OpenCV 5.1 finds different features than in 4.5 (177 vs 166 on shot 806), so the stitched panorama
differs slightly (mean ~1 grey level); views cut straight from the raw fisheyes agree within 4 levels.  Files: test_scripts/phase3/check_3k_main.py, README.md.

---------------------------------------------------------------------------------------------------

## M17. Lixel K1 data: the KB4 -> polynomial converter stopped at 90 degrees, so the overlap ring was empty (FIXED)

Symptom. `python3 main.py LEFT.jpg RIGHT.jpg out/ --calib KB4toPoly.json` died inside the photometric step:
`ValueError: zero-size array to reduction operation maximum which has no identity` (calibration/fisheye_model.py `r_of_theta`, called from `rig.overlap_strip`).

Cause. The converter fitted `theta = poly(r)` only for theta in [0, 90 deg] and declared the lens to end there. The stitcher works in the ring where both lenses see the same scene
(theta > 90 deg); with theta_max = 90 deg that ring has no points, and the projection got an empty array.  The real lenses see further (image circle about 1560 px radius, about 105 deg off-axis).
Code that caused it (KB4_Lixel_to_Polynomial_Json.py, before the fix):
```python
thetas = np.linspace(1e-6, np.pi/2, n)
...
"theta_max_rad": float(np.pi / 2),
"fov_deg": 180.0
```
Lines that fixed it (commit 1cd610a, same file):
```python
thetas = np.linspace(1e-6, theta_max, n)                       # theta_max from --theta-max-deg, default 100 deg
dd = 1 + 3*k1*thetas**2 + 5*k2*thetas**4 + 7*k3*thetas**6 + 9*k4*thetas**8
if dd.min() <= 0:                                              # KB4 curve must still be increasing (camera_1 stops at about 107 deg)
    raise SystemExit("KB4 curve is not monotonic before theta=... deg; use a smaller --theta-max-deg")
"theta_max_rad": float(TM), "fov_deg": 2 * args.theta_max_deg
```
Result: fit error 0.01 deg (lens 1) and 0.14 deg (lens 2) over [0, 100 deg]; the stitcher runs and the panorama is correct (looked at on 3 frames).
How it is checked now: only by running main.py on real frame pairs and looking at the panorama; the converter has no check script yet (planned with step 1 in LIXEL_K1_DATASETS.md).
Related setting, not a code mistake: the default `--up 0 1 0` gives an upside-down panorama for this rig; use `--up 0 -1 0` (see LIXEL_K1_DATASETS.md section 3).
Files: KB4_Lixel_to_Polynomial_Json.py, README.md (worked example).

---------------------------------------------------------------------------------------------------

## M18. Lixel K1 data: my wrong statements in the conversation (retracted)

* I said the left and right frames were "a few ms" / "about 17 ms" apart. Measured over every pair: the right frame is taken about **16 microseconds** earlier (range 2-47 us). I had misread
  `...632.388421` vs `...632.388403` (a difference of 0.000018 s). No effect on stitching.
* I described nearest-timestamp matching of the two cameras. Not needed: both folders have the same number of files in the same order (pair by index, assert the times differ by under 1 ms).
* I proposed a "panorama at each of 6 cameras". It cannot exist (one physical camera per timestamp); the actual request is one panorama split into 6 faces with 6 camera parameter sets.
* I first told the user the up direction "is the given value"; it was found by trying both signs and looking at the picture, not derived. It was later cross-checked against IMU gravity and the
  extrinsics, which agree only under the lidar -> camera reading of the file (the file does not state its direction).
Details: LIXEL_K1_DATASETS.md sections 1, 3 and 8.

---------------------------------------------------------------------------------------------------

## M19. Lixel K1 trial: the two extrinsic files were combined in inconsistent directions (FIXED in lixel_data.py)

Symptom. Writing the real converter I recomputed the IMU axes in the lens-1 frame from `extrinsic_camera_lidar.yaml` and `extrinsic_imu_lidar.yaml`: up came out (-0.004, -1.000, -0.008), the trial had (-0.011, -0.9998, -0.017)
and IMU +x differed by about 1 deg. Both are small, so the trial pictures still looked right, but the trial was inconsistent.
Cause (trial_cubes/trial.py): one file read as lidar -> camera, the other as imu -> lidar:
```python
A = Tcl[:3, :3] @ Til[:3, :3]                       # columns = IMU x,y,z in the lens-1 frame
```
Fix (lixel_data.py, commit of step 4a): both files are named "X_lidar" and are read in the same direction (X_target = T X_lidar), so X_cam = Rcl Ril^T X_imu:
```python
U, _, Vt = np.linalg.svd(Rcl @ Ril.T)
```
Result: IMU +x within 0.96 deg of lens-1 +x, up within 1.03 deg of lens-1 -y (both orthonormal). Note that the files do not state their direction; the check script's whole-recording test
(IMU +x vs direction of motion: median +1.3 / -0.9 deg) is independent of this and passes.
How it is checked now: test_scripts/phase4/check_4a_cubes.py, "IMU axes ... orthonormal" and "IMU +x ~ lens-1 +x, up ~ lens-1 -y within 3 deg".
A check bug of mine in the same script: the midpoint-interpolation test used 1e-9 on a weight of 0.5, but a Unix time of 1.8e9 s resolves only 2.4e-7 s in float64 (weight 0.5000012); the test now compares with the weight the function used.

---------------------------------------------------------------------------------------------------

## M20. Lixel K1: a rim margin of 100 px tuned for the dev lens emptied the overlap; photometric step silently off for all frames, colour gate crashed (FIXED; found in the user's first real run)

Symptom. The user ran `make_cubes.py` on `atrim_morning` in tmux. About 5% of frames failed (5 of the first 100) with
`numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1` in `stitching/panorama.py overlap_profile_rms` (called from `photometric_correct`).
Reproducing it showed something worse: `E.core_overlap(100)` has **0 cells** for the Lixel lenses, so `intensity_compensation` returned `dict(skipped=True, n_omega=0)` on **every** frame:
the exposure compensation (Eq. 9-12) was silently off for the whole run (the 4-frame trial and the 24-frame speed test had no error and looked fine, so nothing flagged it).
Cause. The margin `rim_margin_px=100` (excludes the vignetted lens rim from the photometric fits) was a default in three places, tuned for the dev lens. The Lixel overlap ring is only 20 deg wide
and a degree at its rim is about 10 px, so 100 px from both lens edges leaves nothing.  Only frames whose colour transfer passed the first gate reached the ring gate, which then did
`np.array([])` -> `.sum(1)`: that is why only some frames crashed (the README already said this branch never ran on the dev data).
```python
def overlap_profile_rms(pa, pb, E, nb=36, sigma_cells=10, rim_margin_px=100):        # panorama.py
    ...
    prof = np.array([(la - lb)[b == k].mean(0) for k in range(nb) if (b == k).sum() > 20])   # empty list when the overlap is empty
    return float(np.sqrt((prof ** 2).sum(1).mean()))                                  # AxisError
```
```python
def intensity_compensation(..., taper_deg=10.0, rim_margin_px=100, min_omega=500):     # intensity_model.py, same default;  def core_overlap(self, rim_margin_px=100)  # projection.py
```
Measurement that fixes the value (20 frames per lens, mean luminance by radius): steady out to r ~ 1420 px (theta ~ 95 deg), falling to half or less beyond ~ 1440 px; the calibrated edge is 1477 / 1446 px,
so about 45 px of margin keeps the fit region in the bright zone.
Fix (this commit). The margin is a property of the lens: `calib.json` gets an optional `rim_margin_px` (the Lixel converter writes 45 via `--rim-margin-px`); `DualFisheye.rim_margin_px` reads it and
defaults to 100 when absent, so the dev stand-in is unchanged; the three defaults became `None` = use the rig value; and an empty overlap returns `nan` in the colour gate (so colour transfer is not applied) instead of raising:
```python
self.rim_margin_px = float(c.get("rim_margin_px", 100))                      # rig.py
rim_margin_px = self.rig.rim_margin_px if rim_margin_px is None else rim_margin_px    # projection.py core_overlap
if prof.size == 0: return float("nan")                                       # panorama.py
```
Result: core overlap 348419 cells (was 0), intensity compensation active (n_omega 58094, was 0), the frames that crashed now run. Effect on the pictures is small (1-3 grey levels on the lens-1 side, lens 2 untouched);
looked at one panorama: no dark band, no brightness step at the lens boundary. Frames written before the fix lack the compensation and must be regenerated (delete the output folder and re-run).
Step-by-step fix for a new lens: README "Troubleshooting"; measuring tool: test_scripts/phase4/measure_rim_margin.py (prints the suggested margin and says whether the core overlap is empty).
How it is checked now: check_4a_cubes.py "photometric margin" checks (calibration field, non-empty core overlap, nan on an empty overlap, 3 frames that crashed run with intensity active).
Lesson: my 4-frame and 24-frame runs only checked "no exception"; the summary of a run must also report whether the photometric step was skipped.  Files: calibration/rig.py, stitching/projection.py,
stitching/panorama.py, photometric/intensity_model.py, KB4_Lixel_to_Polynomial_Json.py, calibration_data/lixel_k1/calib.json, test_scripts/phase4/check_4a_cubes.py.

