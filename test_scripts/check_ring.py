"""
Check the overlap-ring calibration (theta ~ 74..106 deg) by feature matching in an equirectangular strip.

Both lens images are resampled onto the SAME (theta1, phi) grid of the shared sphere using calib.json.
If the model + R_rel are right, matching features land on (almost) the same grid cell.  We report the
displacement per theta1 band.  Natural attribution: for theta1 < 90 lens 1 is inside COLMAP-observed range
and lens 2 is extrapolated (theta2 = 180 - theta1 > 90); for theta1 > 90 it is the other way round.

Usage:  python test_scripts/check_ring.py [n_shots] [step_deg]
"""
import glob, re, sys, os
import numpy as np, cv2
sys.path.insert(0, '.')
from calibration.rig import DualFisheye
from calibration.fisheye_model import theta_phi_to_ray

IMG = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages"
n_shots = int(sys.argv[1]) if len(sys.argv) > 1 else 12
STEP = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05          # deg per grid cell
GATE_DEG = 2.0                                                     # reject matches farther apart than this
rig = DualFisheye("calib.json")
lo, hi = rig.overlap_theta_range()
th = np.radians(np.arange(np.degrees(lo), np.degrees(hi), STEP))
ph = np.radians(np.arange(0, 360, STEP))
TH, PH = np.meshgrid(th, ph, indexing="ij")
D = theta_phi_to_ray(TH, PH).reshape(-1, 3)
px1 = rig.sphere_to_px1(D).reshape(TH.shape + (2,)).astype(np.float32)
px2 = rig.sphere_to_px2(D).reshape(TH.shape + (2,)).astype(np.float32)
# validity: inside each lens's image circle and inside the frame
def valid(px, c, R):
    r = np.hypot(px[..., 0] - c[0], px[..., 1] - c[1])
    return (r < R - 8) & (px[..., 0] >= 0) & (px[..., 0] < 3263) & (px[..., 1] >= 0) & (px[..., 1] < 3263)
V = valid(px1, rig.c1, rig.circle1) & valid(px2, rig.c2, rig.circle2)
print(f"strip {TH.shape[1]}x{TH.shape[0]} cells ({STEP} deg), theta1 {np.degrees(lo):.1f}-{np.degrees(hi):.1f}, valid {V.mean()*100:.0f}%")

def shots():
    f1 = {int(re.search(r"_(\d+)_fisheye1", f).group(1)): f for f in glob.glob(f"{IMG}/cam1/*.png")}
    f2 = {int(re.search(r"_(\d+)_fisheye2", f).group(1)): f for f in glob.glob(f"{IMG}/cam2/*.png")}
    ids = sorted(set(f1) & set(f2))
    pick = ids[::max(1, len(ids) // n_shots)][:n_shots]
    return [(i, f1[i], f2[i]) for i in pick]

def warp(path, px):
    g = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)
    return cv2.remap(g, px[..., 0], px[..., 1], cv2.INTER_LINEAR)

sift = cv2.SIFT_create(nfeatures=4000)
mask = (cv2.erode(V.astype(np.uint8), np.ones((15, 15))) * 255)
bf = cv2.BFMatcher(cv2.NORM_L2)
rows = []                                    # (theta1_deg, dtheta_deg, dphi_deg)
first = None
for sid, p1, p2 in shots():
    w1, w2 = warp(p1, px1), warp(p2, px2)
    if first is None: first = (w1, w2, sid)
    k1, d1 = sift.detectAndCompute(w1, mask); k2, d2 = sift.detectAndCompute(w2, mask)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10: continue
    m12 = bf.knnMatch(d1, d2, k=2); m21 = bf.knnMatch(d2, d1, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in m21}
    n = 0
    for pair in m12:
        if len(pair) < 2 or pair[0].distance > 0.75 * pair[1].distance: continue
        a, b = pair[0].queryIdx, pair[0].trainIdx
        if back.get(b) != a: continue
        (x1, y1), (x2, y2) = k1[a].pt, k2[b].pt
        dth, dph = (y2 - y1) * STEP, (x2 - x1) * STEP
        dph = (dph + 180) % 360 - 180
        rows.append((np.degrees(lo) + y1 * STEP, dth, dph, x1 * STEP, sid)); n += 1
    print(f"shot {sid}: {len(k1)}/{len(k2)} kp, {n} mutual ratio matches")

R = np.array(rows)
if len(R) == 0: sys.exit("no matches")
mag = np.hypot(R[:, 1], R[:, 2])
inl = mag < GATE_DEG
print(f"\nmatches {len(R)}, within {GATE_DEG} deg gate: {inl.sum()} ({inl.mean()*100:.0f}%)")
PX_PER_DEG = 1.0 / 0.0573                    # ~fisheye pixels per degree near the rim (1/(dtheta/dr) ~ 1000px/rad)
print("\n theta1 band | n   | median |d| deg (~px) | p90 deg | mean dtheta | mean dphi  | who extrapolates")
edges = np.arange(74, 107, 4.0)
for a, b in zip(edges[:-1], edges[1:]):
    m = inl & (R[:, 0] >= a) & (R[:, 0] < b)
    if m.sum() < 5: print(f" {a:5.0f}-{b:3.0f}    | {m.sum():3d} | (too few)"); continue
    d = mag[m]
    who = "lens2 (th2=%d-%d)" % (180 - b, 180 - a) if b <= 90 else ("lens1" if a >= 90 else "both")
    print(f" {a:5.0f}-{b:3.0f}    | {m.sum():3d} | {np.median(d):6.3f} ({np.median(d)*PX_PER_DEG:5.1f}px)   | {np.percentile(d,90):6.3f} | {R[m,1].mean():+7.3f}    | {R[m,2].mean():+7.3f}   | {who}")

# ── attribution: calibration error vs parallax ──
# Extrapolation error is rotationally symmetric -> same dtheta in every direction (phi) and every shot.
# Parallax from a lens baseline depends on scene depth -> varies with direction and shot.
core = inl & (R[:, 0] >= 86) & (R[:, 0] < 94)              # both lenses inside COLMAP-observed range
print("\nBoth-lenses-calibrated band theta1 86-94: dtheta by direction (phi, 45-deg sectors) and by shot")
for k in range(8):
    m = core & (R[:, 3] >= 45 * k) & (R[:, 3] < 45 * (k + 1))
    print(f"  phi {45*k:3d}-{45*(k+1):3d}: n={m.sum():4d}  median dtheta={np.median(R[m,1]) if m.sum()>4 else float('nan'):+6.2f}")
for sid in sorted(set(R[:, 4])):
    m = core & (R[:, 4] == sid)
    if m.sum() > 4: print(f"  shot {int(sid):4d}: n={m.sum():4d}  median dtheta={np.median(R[m,1]):+6.2f}  spread(p10..p90)={np.percentile(R[m,1],10):+5.2f}..{np.percentile(R[m,1],90):+5.2f}")

# anaglyph for a quick visual check: lens1 in red, lens2 in cyan
w1, w2, sid = first
ana = np.dstack([w2, w2, w1])
os.makedirs("check_out", exist_ok=True)
cv2.imwrite("check_out/ring_anaglyph.png", ana)
cv2.imwrite("check_out/ring_lens1.png", w1); cv2.imwrite("check_out/ring_lens2.png", w2)
print(f"\nsaved check_out/ring_anaglyph.png (red=lens1, cyan=lens2; well aligned = grey/neutral edges), shot {sid}")
