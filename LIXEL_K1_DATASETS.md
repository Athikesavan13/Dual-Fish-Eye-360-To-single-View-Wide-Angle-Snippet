# LIXEL_K1_DATASETS.md — using the Lixel K1 recordings (`areo_outside`, `atrim_morning`) with this stitcher

Working log of the analysis and decisions for turning the two Lixel K1 recordings in `~/Downloads/` into per-timestamp cube faces with camera poses
(for Gaussian-splat training). **Status: the batch converter `make_cubes.py` is implemented and checked (step 4a, section 11); the full conversion has not been run yet.**
Mistakes made along the way are recorded honestly in section 8.

## 1. What was captured

Both recordings come from one handheld **Lixel K1** scanner (serial `B258A434FC`, software V3.0.2_20250624), walked through a place.

| | `areo_outside` | `atrim_morning` |
|---|---|---|
| Fisheye frame pairs (left + right, ~3 Hz, 4000x3000 JPG) | 5465 | 805 |
| Lidar (Livox MID360) | 18085 frames, 353 M points | 2520 frames, 50 M points |
| IMU samples | 365200 | 53800 |
| GNSS | none | none |
| Duration / path | ~30 min / 897 m | ~4.5 min / 100 m |
| SLAM trajectory `03_slam/trajectory.tum` (10 Hz) | 18034 poses | 2496 poses |
| Pairs that have a pose | 5411 | 748 |

* `camera_left_main` = lens 1, `camera_right_main` = lens 2.
* The trajectory was computed on the scanner (`engine: onboard`): `t x y z qx qy qz qw`, the pose of the **body/IMU frame** in a local world frame, real metres.
  No GNSS, so the world frame is local to each recording. `areo_outside` ends 2.5 m from where it started (drift); `atrim_morning` closes within 7 mm.
* The trajectory starts ~18 s after the first image (SLAM initialisation): the first 54 (`areo_outside`) / 57 (`atrim_morning`) frames have no pose.
* Left/right pairing: both folders have the same number of files, in the same order, so pair by index. The right frame is taken about **16 microseconds**
  before the left (range 2-47 µs, measured over every pair): negligible. Frame spacing is uneven (median 300 ms, min 100 ms, max 600 ms).
* The calibration files (`camera.yaml`, `extrinsic_camera_lidar.yaml`, `extrinsic_imu_lidar.yaml`, `imu.yaml`) are **byte-identical** in both datasets, same device and software version.
  `atrim_morning` lacks only `camera_lixel.json` / `KB4toPoly.json`, which just hold the same camera numbers in another format.

## 2. Issue 1 — the KB4 → polynomial calibration crashed the stitcher (FIXED)

The Lixel file gives a KB4 (Kannala-Brandt) model per lens, `r = fx (t + k1 t^3 + k2 t^5 + k3 t^7 + k4 t^9)`. `KB4_Lixel_to_Polynomial_Json.py` samples that curve and fits the
inverse `theta = poly(r)` (paper Eq. 2, degree 5).

* **Symptom:** `ValueError: zero-size array to reduction operation maximum which has no identity` in `fisheye_model.r_of_theta`, reached from `rig.overlap_strip`.
* **Cause:** the first version fitted theta only in [0, 90°] and wrote `theta_max_rad = pi/2`, `fov_deg = 180`. The stitching works in the ring where both lenses see the
  same scene (theta > 90°); with `theta_max = 90°` it contains no points, so the projection received an empty array. The real lenses see further: the image circle in the JPGs has a
  radius of about 1560 px, about 105° off-axis.
* **Fix (commit `1cd610a`):** new option `--theta-max-deg` (default **100**); the written `theta_max_rad`, `fov_deg`, `image_circle_radius` follow it; the script aborts if the KB4 curve is not
  monotonic in range. Camera_1's curve stops increasing at about 107°, so do not go beyond ~105°. Fit error over [0, 100°]: 0.01° (lens 1), 0.14° (lens 2).
* **Decision:** the converted `areo_outside` calibration is used for **both** datasets (identical calibration, section 1). It should live in the repo, with a guard that compares the dataset's
  `camera.yaml` with the one the calibration was made from and warns on a mismatch.

```bash
D="/media/user/f943523f-3c2b-4f8e-9036-d0c2c6bbfc26/Athikesavan Work/datasets/areo_outside/01_ingest"   # moved from ~/Downloads on 2026-12-20
python3 KB4_Lixel_to_Polynomial_Json.py "$D/calibration/camera_lixel.json" calib_lixel.json
python3 main.py "$D/images/camera_left_main/1796796632.388421.jpg" "$D/images/camera_right_main/1796796632.388403.jpg" out_aero --calib calib_lixel.json --up 0 -1 0
```

## 3. Which way is up (`--up`)?

Found by trial: the default `--up 0 1 0` gave an upside-down panorama (floor at the top); `--up 0 -1 0` gave an upright one. That was a visual judgement on one frame.
It can also be derived from the calibration files:

* `imu.csv` at rest: the accelerometer reads about (−0.17, −0.15, 9.85) → up in the IMU frame is +z.
* `extrinsic_imu_lidar.yaml` is almost the identity, so IMU ≈ lidar frame.
* `extrinsic_camera_lidar.yaml` links lidar and camera 0 (lens 1), but the **file does not say which direction** it maps. Reading it as lidar → camera gives up = (0, −1, 0) in the lens-1 frame
  (matches the upright result); the opposite reading gives (0, +1, 0). The picture settles the ambiguity, the file alone does not. With the first reading, IMU +y (left) comes out as
  lens 1's optical axis, consistent with `camera_left_main` looking left.
* Up is within about 2° of exactly (0, −1, 0): the rig was held level enough that no tilt needs to be added.

## 4. Why lidar files appear, and what is not used

Lidar scans, `04_mapbuild`, `13_mesh` etc. are **not** used. Only two small calibration files that carry "lidar" in their name are: they are the common reference frame linking IMU and camera.
Chosen pose source: **`trajectory.tum` as it is** (grounded, metric scale), interpolated to the image times, no re-estimation or smoothing. The alternative, estimating poses with COLMAP from the cube faces,
would have arbitrary scale and be slow/fragile on repetitive floors; it stays a fallback (seeded with the SLAM poses) if the SLAM poses turn out to be poor.

## 5. Output design: 6 cameras per timestamp

For each kept timestamp: stitch left + right into the panorama, cut it into 6 cube faces, write 6 camera parameter sets.

* **Rig pose per timestamp:** quaternion + translation from `trajectory.tum` (position interpolated linearly, rotation by SLERP) at the pair's mean time. The faces share **one translation**.
* **Orientation of the faces:** not equal quaternions (they would show the same view), but **fixed rotations relative to the rig**, the same at every timestamp.
  The panorama is oriented to the **IMU frame** (x forward, y left, z up): front looks along IMU +x, the other five are fixed axis turns:

| Face | Looks along (IMU) | Relative to front |
|---|---|---|
| front | +x | identity |
| left | +y | 90° about z |
| back | −x | 180° about z |
| right | −y | −90° about z |
| up | +z | pitch up 90° |
| down | −z | pitch down 90° |

* Camera (OpenCV: x right, y down, z forward) vs IMU: camera x = −y_imu, camera y = −z_imu, camera z = +x_imu. World orientation of a face = `R_world_from_imu(t) · P · R_face`.
* The extrinsics are used **once**, to orient the panorama (`up` = IMU z in the lens-1 frame, `forward` = IMU x); after that the rig pose is the trajectory unchanged.
* **Left out on purpose:** the ~10 cm offset between IMU and camera (the rig is placed at the IMU position). It can be added as an option.
* Intrinsics (same for all 6): 90° FOV, 1600 px → fx = fy = 800, cx = cy = 800 (face size not finally decided; see the disk table below).

Disk use (measured on one trial frame; 6159 frames = 5411 + 748; 155 GB free of 457 GB on 2026-12-20). An earlier estimate of "~25 GB for `areo_outside` at 1600 px PNG" was WRONG
(it was for a ~1800-frame subset, and understated the per-frame size):

| Face format (6 faces per frame) | MB per frame | `areo_outside` | both datasets | fits in 155 GB? |
|---|---|---|---|---|
| PNG 1600 px | 22.0 | 119 GB | 136 GB | barely (leaves ~19 GB); not if the 9.3 MB panorama is kept too (+57 GB) |
| PNG 1024 px | 10.2 | 55 GB | 63 GB | yes |
| JPEG q95, 1600 px | 4.4 | 24 GB | 27 GB | yes |
| JPEG q90, 1600 px | 3.1 | 17 GB | 19 GB | yes |

Proposed layout per timestamp: `cubes/<dataset>/<left timestamp>/{panorama.png, front.png … down.png, cameras.json}`, plus one `rig.json` per dataset (6 fixed rotations, intrinsics).

## 6. Frame selection

Pair by index (assert |t_left − t_right| < 1 ms); keep only pairs the trajectory covers (**5411 / 748**); the pair time is the mean of both timestamps. Decision: **every frame that has a pose**,
with an `--every-m` option (default 0 = all; e.g. 0.5 = one frame per 0.5 m of travel) for later. Cost: about 7 s per frame (trial), about 10 h for all of `areo_outside` on one process; the work can resume
(skip existing folders) and be parallelised.

## 7. Trial run (done, not part of the pipeline)

`trial_cubes/trial.py` (uncommitted; output in `trial_cubes/`) ran 2 frames of `areo_outside` and 1 of `atrim_morning` through the whole chain.

* Front face looks down the road in the walking direction; the operator is visible in the **back** face; text reads correctly (not mirrored); left/right faces correct; up = sky, down = legs.
* The IMU z axis in the world frame was 0.95 / 0.96 / 0.89 (rig pitched ~18° from vertical), which agrees with the front face's horizon sitting ~14° above its centre.
* Angle between the front face and the actual direction of travel: 18.7° and 28.6° on the two frames that moved over 1 m (the third frame hardly moved, so its value is meaningless).
  Plausible for a handheld scanner but **not a tight test**; it needs many frames.
* **Verified afterwards, from the trajectory alone (no stitching, whole recordings; 2026-12-21):** in the horizontal plane the angle from IMU **+x** to the direction of motion has median **+1.3°**
  (`areo_outside`, 5287 samples above 0.6 m/s, p10..p90 −5.9..+7.8°) and **−0.9°** (`atrim_morning`, 1887 samples above 0.3 m/s, −8.6..+6.7°); 100% within 30°. So IMU +x is forward, +y is not.
  The 3-D angle of 15.7° seen first is the pitch: the IMU z axis is tilted 14.9° from the world z (9.3° in `atrim_morning`), which the front-face horizon also showed.
  The world frame of `trajectory.tum` is gravity-aligned (z range 4.8 m over a 897 m path). Reading the quaternion as w,x,y,z instead of the file's x,y,z,w gives 118° for `areo_outside`:
  the order `qx qy qz qw` is right. Face check by eye on `atrim_morning` too: operator in the back face, hall ahead in the front face, ceiling in the up face, legs in the down face.
* **Still unverified:** only the direction of `extrinsic_camera_lidar.yaml` as such (its effect, the panorama orientation, is confirmed by the images), and the ~10 cm IMU-to-camera offset (left out).

## 8. Mistakes made in this session (kept for honesty)

1. I first said the left and right frames were "a few ms" / "about 17 ms" apart. Wrong: the difference is **~16 microseconds** (section 1). It has no effect on stitching.
2. I first described a nearest-timestamp matching between left and right. Not needed: the files pair by index.
3. I called the output of the first run correct before looking at the orientation; it was upside down until `--up 0 -1 0` was used.
4. I proposed per-camera "panorama at each of 6 cameras", which cannot exist (one physical camera per timestamp); the real request is one panorama split into 6 faces with 6 camera parameter sets.

## 9. Plan (not implemented)

| # | Step | Notes |
|---|---|---|
| 1 | Calibration for both datasets | one `calib_lixel.json` in the repo + `camera.yaml` guard |
| 2 | Pairing and selection | by index, only frames with a pose, `--every-m` option |
| 3 | Batch driver `make_cubes.py` | build `DualFisheye` / `EquirectMaps` once, loop, resume, optional workers; stitching steps of `main.py` factored into a function |
| 4 | `rig.json` + rig pose per timestamp | interpolate `trajectory.tum`, SLERP, fixed face rotations, IMU-aligned panorama |
| 5 | Pose check script | walking-direction angle over many frames, consistency of the 6 orientations, PASS/FAIL like the other stages |

Per the repo convention each step gets its code, a check script, a `PROGRESS.md` entry and a detailed commit.

## 10. Open questions

* Face size / format (1600 px PNG vs smaller or JPEG).
* Whether to include the ~10 cm IMU-to-camera offset (default: no).
* Possibly an IMU-gravity-derived `up` instead of the fixed `0 -1 0`.

## 11. Step 4a: the batch converter `make_cubes.py` (implemented, checked)

Files: `make_cubes.py` (driver), `lixel_data.py` (pairs, trajectory, IMU-aligned rig), `calibration_data/lixel_k1/` (calib.json + the vendor files it came from),
`test_scripts/phase4/check_4a_cubes.py` (check, ~1 min, ALL PASS). Decisions as in sections 5-6: pair by index, only frames inside the trajectory, rig = IMU frame, front = IMU +x,
6 fixed face rotations, one shared translation, JPEG q95 1600 px / 90 deg, no IMU-to-camera lever arm (`--cam-offset` adds it), `--time-offset` shifts the pose lookup.

Output per dataset (`OUT/<dataset>/`): `rig.json` (6 fixed face rotations, intrinsics, panorama orientation, calibration hash), `frames/<left timestamp>/` (6 faces + `cameras.json`, plus the panorama
for every 300th frame), `cameras_tum.txt` (`timestamp x y z qx qy qz qw image`, one line per camera), `convert.log`, `failed.txt`.  Resumable (a frame folder is renamed into place only when complete).

Measured: 24 `areo_outside` frames with 8 workers = 28.5 frames/min (so about 3.5 h for all 6159 frames), largest process 1.4 GB, 4.4 MB per frame (about 27 GB in total).
One correction made while writing it (NOTES_MISTAKES M19): the trial combined the two extrinsic files in inconsistent directions; `lixel_data.imu_axes_in_lens1` reads both the same way
(up tilted 0.5 deg from lens-1 -y instead of 1.2 deg; IMU +x within 1 deg of lens-1 +x).  The remaining uncertainty of the camera-IMU rotation is about 1 deg (about 14 px in a 1600 px face).

```bash
# in tmux, from the repo root
D="/media/user/f943523f-3c2b-4f8e-9036-d0c2c6bbfc26/Athikesavan Work/datasets"
venv/bin/python make_cubes.py "$D/atrim_morning" /home/user/cubes --workers 10      # 748 frames
venv/bin/python make_cubes.py "$D/areo_outside"  /home/user/cubes --workers 10      # 5411 frames
# interrupted? run the same line again: finished frames are skipped
```

**Update after the first real run (NOTES_MISTAKES M20).** The user's tmux run found frames that crashed in the colour gate; the cause also meant the intensity compensation had been silently skipped on every frame.
Fixed with a per-lens `rim_margin_px` (45 for this lens, measured from the brightness profile: steady to r ~ 1420 px, dark beyond ~ 1440 px; `calibration_data/lixel_k1/calib.json`). Output written before the fix must be deleted
and regenerated: `rm -rf /home/user/cubes/atrim_morning` and run the command again.
Step-by-step fix and diagnosis for any new lens: README section "Troubleshooting"; helper `test_scripts/phase4/measure_rim_margin.py`.
