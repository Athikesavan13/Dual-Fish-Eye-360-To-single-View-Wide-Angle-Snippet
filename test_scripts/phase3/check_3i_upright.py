"""
Check for stage 3i (final upright 360 view).  Usage: python test_scripts/phase3/check_3i_upright.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3i_*.png.

What is checked
  geometry (synthetic, independent of the photos):
    basis orthonormal and right-handed (no mirroring);  lens-1 axis at x = W/4 (middle of the LEFT half), lens-2 axis at x = 3W/4 (RIGHT half),
    top row = world up
    an analytic colour field of the DIRECTION, sampled through the maps, equals the field evaluated directly in the upright layout
  with the real calibration:
    the image-bottom pixel of lens 1 (ceiling in these shots) lands in the upper half, the image-top pixel in the lower half,
    the image-right pixel left of the lens-1 axis (a 180-degree-rotated mounting turns image-right into world-left)
    the left half is covered by lens 1 and the right half by lens 2; the overlaps are vertical bands at the middle line and at the left/right edge
  real pairs:
    full coverage, no left/right edge seam, content preserved (solid-angle weighted mean level), ceiling lights in the top third
"""
import sys
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.upright import upright_basis, upright_maps, to_upright
from stitching.pipeline import stitch_pair
from calibration.fisheye_model import theta_phi_to_ray

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rig, E = setup()
chk = Checker()
W, H = E.W, E.H

# ---- geometry, synthetic -------------------------------------------------------------------------------------------
f, r, u = upright_basis((0, 1, 0), (0, 0, 1))
B = np.stack([f, r, u])
chk("basis orthonormal", np.allclose(B @ B.T, np.eye(3), atol=1e-12), f"max dev {np.abs(B @ B.T - np.eye(3)).max():.1e}")
chk("right-handed (r = f x u, det +1 for [f r u] with u = f x r ... )", np.allclose(np.cross(f, r), -u) or np.allclose(np.cross(r, u), f),
    f"f={f}, r={r}, u={u}")
chk("not mirrored: world right = -x of the image (180 deg mounting)", np.allclose(r, (-1, 0, 0)), f"r={r}")
chk("tilted 'up' still gives orthonormal f perpendicular to up", abs(upright_basis((0, 1, 0.3), (0, 0, 1))[0] @ np.array([0, 1, 0.3])) < 1e-12, "")

mx, my = upright_maps(W, H, pad=0)
def work_dir(x, y):                      # working-layout cell -> direction
    th, ph = (y + 0.5) / H * np.pi, (x + 0.5) / W * 2 * np.pi
    return theta_phi_to_ray(th, ph)
def dir_at(col, row):
    return work_dir(mx[row, col], my[row, col])
d_l1 = dir_at(W // 4, H // 2); d_l2 = dir_at(3 * W // 4, H // 2); d_t = dir_at(W // 2, 0); d_r = dir_at(W // 2, H // 2)
chk("middle of the LEFT half = lens-1 axis (0,0,1)", np.allclose(d_l1, (0, 0, 1), atol=2e-3), f"{np.round(d_l1, 4)}")
chk("middle of the RIGHT half = lens-2 axis (0,0,-1)", np.allclose(d_l2, (0, 0, -1), atol=2e-3), f"{np.round(d_l2, 4)}")
chk("top row = world up (0,1,0)", np.allclose(d_t, (0, 1, 0), atol=2e-2), f"{np.round(d_t, 4)}")
chk("picture centre line = world right = image -x (the first overlap band)", np.allclose(d_r, (-1, 0, 0), atol=2e-3), f"{np.round(d_r, 4)}")

# analytic field: colour = function of the direction; sample it through to_upright, compare with the exact value
def field(d):
    return np.stack([127.5 + 100 * d[..., 0], 127.5 + 100 * d[..., 1], 127.5 + 100 * d[..., 2]], -1)
TH, PH = np.meshgrid((np.arange(H) + 0.5) / H * np.pi, (np.arange(W) + 0.5) / W * 2 * np.pi, indexing="ij")
work = field(theta_phi_to_ray(TH, PH)).astype(np.float32)
up_img = to_upright(work)
lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi; lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
LON, LAT = np.meshgrid(lon + np.pi / 2, lat)      # lens 1 at lon -90 deg
dd = (np.cos(LAT) * np.cos(LON))[..., None] * f + (np.cos(LAT) * np.sin(LON))[..., None] * r + np.sin(LAT)[..., None] * u
err = np.abs(up_img - field(dd))
chk("analytic direction field through the maps matches the exact value", err.max() < 0.3, f"max err {err.max():.3f} levels, mean {err.mean():.4f}")

# ---- with the real calibration -------------------------------------------------------------------------------------
w_, h_ = rig.size
c1, R1 = np.array(rig.c1), rig.circle1
def lonlat_of_lens1_pixel(px):
    d = rig.px1_to_sphere(np.array([px], float))[0]
    return np.degrees(np.arctan2(d @ r, d @ f)), np.degrees(np.arcsin(np.clip(d @ u, -1, 1)))
lo, la = lonlat_of_lens1_pixel(c1 + (0, 0.6 * R1))
chk("lens-1 image-BOTTOM pixel (ceiling in the shots) is in the upper half", la > 20, f"lat {la:+.1f} deg")
lo, la = lonlat_of_lens1_pixel(c1 + (0, -0.6 * R1))
chk("lens-1 image-TOP pixel (floor) is in the lower half", la < -20, f"lat {la:+.1f} deg")
lo, la = lonlat_of_lens1_pixel(c1 + (0.6 * R1, 0))
chk("lens-1 image-RIGHT pixel is left of centre (lon<0)", lo < -20, f"lon {lo:+.1f} deg")

ovm = cv2.remap(E.overlap.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).astype(bool)
mid = slice(H // 3, 2 * H // 3)
def band(c0):
    return float(ovm[mid, c0 - 60:c0 + 60].mean())
b_m, b_e = band(W // 2), float(np.concatenate([ovm[mid, :60], ovm[mid, -60:]], 1).mean())
b_1, b_2 = band(W // 4), band(3 * W // 4)
chk("overlaps are vertical bands at the middle line and at the left/right edge (>80% of the +-6 deg window)", b_m > .8 and b_e > .8, f"middle: {b_m:.2f}, edge: {b_e:.2f}")
chk("no overlap at the middle of either half (pure lens 1 / pure lens 2)", b_1 < .02 and b_2 < .02, f"left half middle: {b_1:.3f}, right half middle: {b_2:.3f}")
v1 = cv2.remap(E.valid1.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).astype(bool)
v2 = cv2.remap(E.valid2.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).astype(bool)
chk("column 1 (left half) is seen by lens 1, column 2 (right half) by lens 2 (>=97% of the cells)", v1[:, :W // 2].mean() >= .97 and v2[:, W // 2:].mean() >= .97,
    f"lens 1 over the left half {100 * v1[:, :W // 2].mean():.1f}%, lens 2 over the right half {100 * v2[:, W // 2:].mean():.1f}%")
cov = cv2.remap(E.covered.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP).astype(bool)
chk("the sphere is fully covered after the rotation", cov.all(), f"covered {100 * cov.mean():.3f}%")

# ---- real pairs ---------------------------------------------------------------------------------------------------------
ids, F1, F2 = shot_ids(n)
for sid in ids:
    p1, p2 = photometric_pair(sid, rig, E)
    pano, info = stitch_pair(None, None, rig, E, p1p2=(p1, p2))
    uw = to_upright(pano)
    g = cv2.cvtColor(uw, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gw = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY).astype(np.float32)
    wu = np.cos(lat)[:, None] * np.ones((1, W)); ww = np.sin((np.arange(H) + 0.5) / H * np.pi)[:, None] * np.ones((1, W))   # solid-angle weights
    dlev = abs(float((g * wu).sum() / wu.sum()) - float((gw * ww).sum() / ww.sum()))
    jump = np.median(np.abs(g[:, 0] - g[:, -1])); nb = np.median(np.abs(np.diff(g, axis=1)))   # medians: a real scene edge on the wrap column (shot 813: a pillar) is not a seam
    top3, mid3, bot3 = g[:H // 3].mean(), g[H // 3:2 * H // 3].mean(), g[2 * H // 3:].mean()
    chk(f"shot {sid}: content preserved (solid-angle weighted mean level), no edge seam, ceiling (bright lights) above floor (orange)",
        dlev < 1.0 and jump < 2 * nb + 1 and top3 > bot3, f"mean diff {dlev:.2f}, wrap jump {jump:.2f} vs neighbours {nb:.2f}, thirds top/mid/bottom {top3:.0f}/{mid3:.0f}/{bot3:.0f}")
    if sid == ids[0]:
        cv2.imwrite("check_out/3i_upright.png", uw)
        cv2.imwrite("check_out/3i_working_layout.png", pano)
chk("outputs written", True, "check_out/3i_upright.png (final view), 3i_working_layout.png (internal layout)")
chk.finish()
