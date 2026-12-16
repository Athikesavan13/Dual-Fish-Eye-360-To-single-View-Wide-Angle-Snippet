"""
Check for stage 3c (features per mesh patch).  Usage: python test_scripts/phase3/check_3c_features.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3c_*.png.
"""
import sys, time
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.mesh import Mesh
from stitching.features import find_features

n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
rig, E = setup()
chk = Checker()
deg = E.deg_per_cell()
mesh = Mesh(E.W, E.H, 30, 60)

# ---- 1. mesh geometry and bilinear assignment (no photos) ----
rng = np.random.default_rng(0)
pts = np.stack([rng.uniform(-0.5, E.W - 0.5, 20000), rng.uniform(-0.5, E.H - 0.5, 20000)], 1)
p, st, w = mesh.locate(pts)
chk("bilinear weights sum to 1 and lie in [0,1]", np.allclose(w.sum(1), 1) and w.min() >= -1e-9 and w.max() <= 1 + 1e-9,
    f"sum err {np.abs(w.sum(1)-1).max():.1e}, range {w.min():.3f}..{w.max():.3f}")
rec = mesh.interpolate(mesh.V0, pts)
dx = (rec[:, 0] - pts[:, 0] + E.W / 2) % E.W - E.W / 2
chk("sum_i w_i V_i reproduces the point (identity mesh, incl. wrap column)", max(np.abs(dx).max(), np.abs(rec[:, 1] - pts[:, 1]).max()) < 1e-6,
    f"max error {max(np.abs(dx).max(), np.abs(rec[:,1]-pts[:,1]).max()):.1e} px")
last = np.array([[E.W - 3.0, 900.0]])
pl, _, wl = mesh.locate(last)
chk("a point in the last column uses vertex column 0 shifted by +W", pl[0] % mesh.cols == mesh.cols - 1 and np.allclose(mesh.patch_vertex_xy(mesh.V0)[pl[0], 2:, 0] - mesh.V0.reshape(-1, 2)[mesh.ids[pl[0], 2:], 0], E.W),
    f"patch col {pl[0] % mesh.cols} of {mesh.cols}")
Q = mesh.patch_vertex_xy(mesh.V0)
Oc = Q.mean(1)
R90 = np.array([[0, 1], [-1, 0]])
side = []
for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
    d = Q[:, b] - Q[:, a]
    side.append((((Oc - Q[:, a]) * (d @ R90.T)).sum(1) > 0).all())
chk("patch centre lies on the R90 side of all four edges (sign of beta in Eq. 17 consistent)", all(side), f"edges ok: {side}")

# intensity-weighted centroid: a synthetic one-sided brightness must pull O_k toward the bright side
g = np.zeros((E.H, E.W), np.uint8)
g[:, :] = 10
i0, j0 = 12, 20
x0, y0 = int(j0 * mesh.cw), int(i0 * mesh.ch)
g[y0:y0 + int(mesh.ch), x0 + int(mesh.cw * 0.75):x0 + int(mesh.cw)] = 250        # bright right quarter of one patch
O, ost = mesh.centroids(g)
pid = i0 * mesh.cols + j0
chk("intensity-weighted centroid moves toward the bright part", ost[pid, 0] > 0.7 and O[pid, 0] > x0 + 0.6 * mesh.cw, f"patch (s,t)=({ost[pid,0]:.2f},{ost[pid,1]:.2f}), plain centre is (0.5,0.5)")
chk("a black patch falls back to its geometric centre", np.allclose(mesh.centroids(np.zeros((E.H, E.W), np.uint8))[1][5], 0.5, atol=1e-6), "ok")

# ---- 2. matcher on a synthetic known warp (does it recover ground truth?) ----
rig_ids, f1, f2 = shot_ids(n)
ids, F1, F2 = rig_ids, f1, f2
p1, p2 = photometric_pair(ids[0], rig, E)
Yg, Xg = np.mgrid[0:E.H, 0:E.W].astype(np.float32)
dxs, dys = 9.0 + 4.0 * np.sin(Xg / E.W * 2 * np.pi), -14.0 + 6.0 * np.cos(Xg / E.W * 2 * np.pi)       # known smooth field (cells)
synth = cv2.remap(p1, Xg - dxs, Yg - dys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)                  # synth(x) = p1(x - d(x))
vs = E.core_overlap(100)
m = find_features(p1, synth, E, tol_deg=1.0 / 1.0)
if len(m["src"]):
    d_true = np.stack([9.0 + 4.0 * np.sin(m["src"][:, 0] / E.W * 2 * np.pi), -14.0 + 6.0 * np.cos(m["src"][:, 0] / E.W * 2 * np.pi)], 1)
    d_meas = m["dst"] - m["src"]; d_meas[:, 0] = (d_meas[:, 0] + E.W / 2) % E.W - E.W / 2
    err = np.hypot(*(d_meas - d_true).T)
    chk("matcher recovers a known smooth displacement field (synthetic pair)", len(err) >= 100 and np.median(err) < 0.5 and (err < 2).mean() > 0.9,
        f"{len(err)} matches, median error {np.median(err):.2f} cells, {(err<2).mean()*100:.0f}% within 2 cells")
else:
    chk("matcher recovers a known smooth displacement field (synthetic pair)", False, "no matches")

# ---- 3. real pairs ----
print("\n shot | raw mutual | gated | per-patch capped | median dphi / dtheta (deg) | spread p10..p90 of |d| (deg) | patches with a match | time")
pool_az = np.zeros(12, int)
rows_ok = []
first = None
for sid in ids:
    p1, p2 = photometric_pair(sid, rig, E)
    t0 = time.time()
    m = find_features(p1, p2, E)
    d = m["dst"] - m["src"]; d[:, 0] = (d[:, 0] + E.W / 2) % E.W - E.W / 2
    patch, _, _ = mesh.locate(m["src"])
    az = np.minimum((m["src"][:, 0] / E.W * 12).astype(int), 11)
    pool_az += np.bincount(az, minlength=12)
    mag = np.hypot(*d.T) * deg
    print(f" {sid:4d} | {m['n_raw']:5d}      | {m['n_gated']:5d} | {len(np.unique(patch)):4d} patches      | {np.median(d[:,0])*deg:+.3f} / {np.median(d[:,1])*deg:+.3f}         | {np.percentile(mag,10):.2f}..{np.percentile(mag,90):.2f}                    | {len(np.unique(patch)):3d}/{int((mesh.centroids(np.zeros((E.H,E.W),np.uint8))[0].shape[0]))}"
          f" | {time.time()-t0:.1f}s")
    rows_ok.append((m["n_gated"], np.median(d[:, 0]) * deg, np.median(d[:, 1]) * deg, m["n_raw"]))
    if first is None:
        first = (p1, p2, m)
R = np.array(rows_ok)
chk("enough gated matches in every shot (>= 100)", (R[:, 0] >= 100).all(), f"min {int(R[:,0].min())}, mean {R[:,0].mean():.0f}")
chk("gating keeps most mutual matches (not discarding the field)", (R[:, 0] / R[:, 3]).min() > 0.4, f"min kept fraction {(R[:,0]/R[:,3]).min():.2f}")
chk("azimuth offset ~ 0 (consistent with 3a ring check, |median dphi| < 0.3 deg)", (np.abs(R[:, 1]) < 0.3).all(), f"median dphi per shot {np.round(R[:,1],3)}")
chk("polar offset has the same sign/size as the 3a ring check (+1.4 deg, accept 0.5..2.5)", ((R[:, 2] > 0.5) & (R[:, 2] < 2.5)).all(), f"median dtheta per shot {np.round(R[:,2],2)}")
# Coverage: match counts per 30-deg sector depend on the scene (saturated lamps and blank walls cannot be matched), so the
# criterion is (a) the matcher is not blind anywhere and (b) low counts are EXPLAINED by low texture, not by a geometric hole.
core = E.core_overlap(30)
tex = np.zeros(12)
for sid in ids:
    gq = cv2.cvtColor(photometric_pair(sid, rig, E)[1], cv2.COLOR_BGR2GRAY)
    gm = np.abs(cv2.Laplacian(cv2.GaussianBlur(gq, (0, 0), 1.5), cv2.CV_32F))
    for k in range(12):
        sl = slice(int(k * E.W / 12), int((k + 1) * E.W / 12))
        tex[k] += gm[:, sl][core[:, sl] & (gq[:, sl] < 245)].mean() / len(ids)
area = np.array([core[:, int(k * E.W / 12):int((k + 1) * E.W / 12)].sum() for k in range(12)])
dens = pool_az / area * 1e4
from scipy.stats import spearmanr
rho = spearmanr(dens, tex)[0]
print("   sector texture (mean |Laplacian|, unsaturated):", np.round(tex, 2).tolist())
print("   matches per 1e4 overlap cells               :", np.round(dens, 1).tolist())
chk("no azimuth sector is empty (>= 10 matches pooled over shots)", (pool_az >= 10).all(), f"per-sector counts {pool_az.tolist()}")
chk("match density tracks image texture (Spearman rho > 0.5), i.e. sparse sectors are the scene, not a geometric hole", rho > 0.5, f"rho = {rho:.2f}")

# per-patch cap
from stitching.features import cap_per_patch
keep = cap_per_patch(mesh, first[2]["src"], first[2]["score"], per_patch=3)
cnt = np.bincount(mesh.locate(first[2]["src"][keep])[0], minlength=mesh.n_patches)
chk("per-patch cap respected", cnt.max() <= 3, f"max {cnt.max()} per patch, {keep.sum()} of {len(keep)} kept")

# picture: matches over the overlap strip
p1, p2, m = first
rows = np.nonzero(E.overlap.any(1))[0]
y0, y1 = rows[0] - 10, rows[-1] + 10
vis = np.concatenate([p1[y0:y1], p2[y0:y1]], 0)
for a, b in zip(m["src"][::2], m["dst"][::2]):
    cv2.line(vis, (int(a[0]), int(a[1] - y0)), (int(b[0]), int(b[1] - y0 + (y1 - y0))), (0, 255, 0), 1)
cv2.imwrite("check_out/3c_matches.png", cv2.resize(vis, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
print("saved check_out/3c_matches.png (top: I_T strip, bottom: I'_T strip, lines = matches)")
chk.finish()
