"""
Check for stage 3a (equirectangular warp).  Usage: python test_scripts/phase3/check_3a_equirect.py [width]
Prints PASS/FAIL per check; exit code 1 if any fails.  Saves check_out/3a_*.png.
"""
import glob, re, sys, os, time
import numpy as np, cv2
sys.path.insert(0, '.')
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps

W = int(sys.argv[1]) if len(sys.argv) > 1 else 3600
IMG = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages"
rig = DualFisheye("calib.json")
t0 = time.time(); E = EquirectMaps(rig, W); print(f"maps built in {time.time()-t0:.1f}s  ({E.W}x{E.H}, {E.deg_per_cell():.3f} deg/cell)")
fails = []
def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok: fails.append(name)

# 1. no holes: every cell is seen by at least one lens
check("full sphere coverage", E.covered.all(), f"uncovered cells {int((~E.covered).sum())} of {E.covered.size}")

# 2. overlap band = theta in [pi - theta_max2, theta_max1] on the diagonals; the SENSOR FRAME clips the image circle
#    along the 4 axis directions (circle radius ~1720 px but frame edge only ~1612 px from the centre), so the
#    overlap is thinner there.  What must hold: an overlap exists at EVERY longitude.
rows = np.nonzero(E.overlap.any(1))[0]
lo, hi = np.degrees(E.theta[rows[0]]), np.degrees(E.theta[rows[-1]])
exp_lo, exp_hi = np.degrees(np.pi - rig.theta_max2), np.degrees(rig.theta_max1)
check("overlap band within FOV", lo >= exp_lo - 1.5 and hi <= exp_hi + 1.5 and hi - lo > 25,
      f"measured {lo:.1f}-{hi:.1f} deg, expected up to {exp_lo:.1f}-{exp_hi:.1f} deg")
thick = E.overlap.sum(0) * E.deg_per_cell()
check("overlap exists at every longitude", thick.min() >= 10.0,
      f"thickness min {thick.min():.1f} (at lon {np.degrees(E.phi[thick.argmin()]):.0f}), median {np.median(thick):.1f}, max {thick.max():.1f} deg (limit: min >= 10)")

# 3. poles.  North pole = lens-1 axis.  The south pole is global -Z; lens 2's axis is R_rel^T e_z, which is tilted a little
#    from -Z because R_rel is measured (COLMAP).  Check the tilt is small and that the axis projects to lens-2's centre
#    (within the offset the model's a1 term causes: theta(r=0) = a1).
top = E.px1[0].mean(0)
check("north pole = lens-1 centre", np.linalg.norm(top - rig.c1) < 2.0, f"top row maps to {np.round(top,2)}, centre {np.round(rig.c1,2)}")
ax = rig.R_rel.T @ np.array([0, 0, 1.0])
tilt = np.degrees(np.arccos(np.clip(-ax[2], -1, 1)))
check("lens-2 axis ~ south pole", tilt < 0.5, f"lens-2 axis is {tilt:.3f} deg from -Z (limit 0.5)")
off = np.linalg.norm(rig.sphere_to_px2(ax[None])[0] - rig.c2); tol = abs(rig.a2[0]) / rig.a2[1] * 1000 + 1.0
check("lens-2 axis projects to its centre", off < tol, f"{off:.2f} px from centre (a1-induced tolerance {tol:.2f} px)")

# 4. mirroring / orientation: the SAME sphere direction must give consistent angles through both lenses
rng = np.random.default_rng(0)
th = rng.uniform(np.radians(78), np.radians(100), 2000); ph = rng.uniform(0, 2 * np.pi, 2000)
from calibration.fisheye_model import theta_phi_to_ray
d = theta_phi_to_ray(th, ph)
back1 = rig.px1_to_sphere(rig.sphere_to_px1(d)); back2 = rig.px2_to_sphere(rig.sphere_to_px2(d))
e1 = np.degrees(np.arccos(np.clip((back1 * d).sum(1), -1, 1))).max(); e2 = np.degrees(np.arccos(np.clip((back2 * d).sum(1), -1, 1))).max()
check("ray round trip through each lens", max(e1, e2) < 1e-4, f"max angular error lens1 {e1:.2e}, lens2 {e2:.2e} deg")

# 5. real photos: overlap content from the two lenses must coincide (SIFT displacement on the equirect panorama)
f1 = {int(re.search(r"_(\d+)_fisheye1", f).group(1)): f for f in glob.glob(f"{IMG}/cam1/*.png")}
f2 = {int(re.search(r"_(\d+)_fisheye2", f).group(1)): f for f in glob.glob(f"{IMG}/cam2/*.png")}
ids = sorted(set(f1) & set(f2)); ids = ids[::max(1, len(ids) // 6)][:6]
sift = cv2.SIFT_create(nfeatures=4000); bf = cv2.BFMatcher(cv2.NORM_L2)
ov = (E.overlap.astype(np.uint8) * 255); ov = cv2.erode(ov, np.ones((15, 15), np.uint8))
dth, dph = [], []
for k, sid in enumerate(ids):
    a, b = cv2.imread(f1[sid]), cv2.imread(f2[sid])
    p1, p2 = E.warp1(a), E.warp2(b)
    g1, g2 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)
    k1, d1 = sift.detectAndCompute(g1, ov); k2, d2 = sift.detectAndCompute(g2, ov)
    if d1 is None or d2 is None: continue
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(d2, d1, k=1)}
    for pr in bf.knnMatch(d1, d2, k=2):
        if len(pr) < 2 or pr[0].distance > 0.75 * pr[1].distance or back.get(pr[0].trainIdx) != pr[0].queryIdx: continue
        (x1, y1), (x2, y2) = k1[pr[0].queryIdx].pt, k2[pr[0].trainIdx].pt
        dp = ((x2 - x1) * E.deg_per_cell() + 180) % 360 - 180
        dth.append((y2 - y1) * E.deg_per_cell()); dph.append(dp)
    if k == 0:
        cv2.imwrite("check_out/3a_lens1.png", p1); cv2.imwrite("check_out/3a_lens2.png", p2)
        cv2.imwrite("check_out/3a_anaglyph.png", np.dstack([g2, g2, g1]))
dth, dph = np.array(dth), np.array(dph)
inl = np.hypot(dth, dph) < 3.0
print(f"       matches {len(dth)}, within 3 deg: {inl.sum()}")
check("enough matches to judge", inl.sum() > 100, f"{inl.sum()} inlier matches over {len(ids)} shots")
check("azimuth aligned (mirror/rotation correct)", abs(np.median(dph[inl])) < 0.3, f"median dphi {np.median(dph[inl]):+.3f} deg (limit 0.3)")
check("theta offset within known ring error", abs(np.median(dth[inl])) < 2.0, f"median dtheta {np.median(dth[inl]):+.3f} deg (limit 2.0; 1-2 deg expected from parallax/extrapolation, removed in 3c-3e)")
print("saved check_out/3a_lens1.png, 3a_lens2.png, 3a_anaglyph.png (red=lens1, cyan=lens2)")
print("\nALL PASS" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
