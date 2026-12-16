"""
Check for stage 3e (render the warped target I_hat_T).  Usage: python test_scripts/phase3/check_3e_render.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3e_*.png.
The stage-3b BASELINE this must beat: overlap MAD (gray, core overlap, sigma 1.5) 8.03 mean over its 6 shots (different shots here).
"""
import sys, time
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.mesh import Mesh
from stitching.features import find_features
from stitching.mesh_deformation import Structure, solve_mesh, inverse_map, render, _disp_at, feature_displacement

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rig, E = setup()
chk = Checker()
mesh = Mesh(E.W, E.H, 30, 60)
rng = np.random.default_rng(0)
deg = E.deg_per_cell()

print("== A. renderer on synthetic input ==")
tex = rng.integers(0, 255, (E.H, E.W, 3)).astype(np.uint8)
tex = cv2.GaussianBlur(tex, (0, 0), 2)
valid_all = np.ones((E.H, E.W), bool)
u0 = np.zeros((mesh.rows + 1, mesh.cols, 2))
maps0 = inverse_map(mesh, u0)
im, vm = render(tex, valid_all, maps0)
chk("identity mesh renders the image unchanged", np.abs(im.astype(int) - tex).max() <= 1 and vm.all(), f"max |diff| {np.abs(im.astype(int)-tex).max()}")

ut = u0.copy(); ut[..., 0] = 12.5
mt = inverse_map(mesh, ut); rest = mt.resid
imt, _ = render(tex, valid_all, mt)
Y, X = np.mgrid[0:E.H, 0:E.W].astype(np.float32)
ref = cv2.remap(tex, X - 12.5, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
chk("constant 12.5 px shift equals the direct wrapped shift, including across the left/right edge", np.abs(imt.astype(int) - ref).max() <= 1 and rest < 1e-6,
    f"max |diff| {np.abs(imt.astype(int)-ref).max()}, inverse residual {rest:.1e}")

# a smooth known field: bright dots must appear at s + D(s)
rows = np.nonzero(E.overlap.any(1))[0]
N = 500
src = np.stack([rng.uniform(0, E.W, N), rng.uniform(rows[0], rows[-1], N)], 1)
field = lambda p: np.stack([6 + 4 * np.sin(p[:, 0] / E.W * 2 * np.pi), 12 + 3 * np.cos(p[:, 0] / E.W * 2 * np.pi)], 1)
S0 = Structure(mesh, np.full((E.H, E.W), 100, np.uint8))
uk = solve_mesh(mesh, S0, src, src + field(src))
mk = inverse_map(mesh, uk)
cand = np.stack([rng.uniform(300, E.W - 300, 200), rng.uniform(rows[0] + 20, rows[-1] - 20, 200)], 1)
spots = []
for c_ in cand:                                           # dots >= 40 px apart: the 19 px measuring windows must not see a neighbour
    if all(np.hypot(*(c_ - q)) > 40 for q in spots):
        spots.append(c_)
spots = np.array(spots[:25])
dots = np.zeros((E.H, E.W), np.float32)
for s in spots:
    cv2.circle(dots, (int(round(s[0])), int(round(s[1]))), 3, 1.0, -1)
dk, _ = render(dots, valid_all, mk, thr=0.0)
err = []
for s in spots:
    s = np.round(s)
    pred = s + _disp_at(mesh, uk, np.array([s[0]]), np.array([s[1]]))[0]
    x0, y0 = int(round(pred[0])), int(round(pred[1]))
    win = dk[y0 - 9:y0 + 10, x0 - 9:x0 + 10]
    yy, xx = np.mgrid[y0 - 9:y0 + 10, x0 - 9:x0 + 10]
    c = np.array([(win * xx).sum() / win.sum(), (win * yy).sum() / win.sum()])
    err.append(np.hypot(*(c - pred)))
chk("rendered content lands where the vertex field says (bright dots >= 40 px apart, forward-mapped)", np.max(err) < 0.5, f"max centroid error {np.max(err):.2f} px, median {np.median(err):.2f}")

print("\n== B. real pairs ==")
ids, _, _ = shot_ids(n)
core = E.core_overlap(100)

def mad(a, b, ov):
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    return float(np.abs(ga - gb)[ov].mean())

def median_offset(a, b):
    m = find_features(a, b, E)
    d = feature_displacement(mesh, m["src"], m["dst"])
    return float(np.median(np.hypot(*d.T))), m["n_gated"]

print(" shot | MAD no warp -> warped | held-out sectors improved | new-feature offset px before -> after (n) | inverse resid | wrap jump ratio | time")
R = []; ho_all = []; prof_rows = []
for k, sid in enumerate(ids):
    p1, p2 = photometric_pair(sid, rig, E)
    m = find_features(p1, p2, E)
    g = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY)
    S = Structure(mesh, g, E.valid1)
    t0 = time.time()
    u = solve_mesh(mesh, S, m["src"], m["dst"])
    mp = inverse_map(mesh, u); res = mp.resid
    ph, vh = render(p1, E.valid1, mp)
    tt = time.time() - t0
    ov = core & vh
    b0, b1 = mad(p1, p2, ov), mad(ph, p2, ov)
    # held-out: mesh fitted WITHOUT the features of one 60-deg sector, MAD measured only inside that sector
    sec_of = np.minimum((m["src"][:, 0] / E.W * 6).astype(int), 5)
    colsec = np.minimum((np.arange(E.W) / E.W * 6).astype(int), 5)
    better = []
    for s_ in range(6):
        tr = sec_of != s_
        if (~tr).sum() < 5 or tr.sum() < 20: continue
        uh = solve_mesh(mesh, S, m["src"][tr], m["dst"][tr])
        phh, vhh = render(p1, E.valid1, inverse_map(mesh, uh))
        rg = np.zeros_like(core); rg[:, colsec == s_] = True
        ovs = core & vhh & rg
        better.append(mad(phh, p2, ovs) < mad(p1, p2, ovs))
    ho_all += better
    off0, n0 = median_offset(p1, p2); off1, n1 = median_offset(ph, p2)
    # continuity across the left/right edge: jump between the last and the first column relative to the typical neighbour jump
    gg = cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ok = vh[:, 0] & vh[:, -1] & vh[:, 1] & vh[:, -2]
    jump = np.abs(gg[ok, 0] - gg[ok, -1]).mean() / max(np.abs(gg[ok, 1] - gg[ok, 0]).mean(), 1e-6)
    R.append((b0, b1, np.mean(better), off0, off1, n1, res, jump))
    print(f" {sid:4d} | {b0:5.2f} -> {b1:5.2f}        | {sum(better)}/{len(better)}                        | {off0:5.1f} -> {off1:5.1f} ({n1:3d})                  | {res:.0e}       | {jump:5.2f}           | {tt:.1f}s")
    mag = np.hypot(u[..., 0], u[..., 1]).mean(1)
    prof_rows.append(mag)
    if k == 0:
        ana0 = np.dstack([cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)] * 2 + [cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY)])
        ana1 = np.dstack([cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)] * 2 + [cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY)])
        y0_, y1_ = rows[0] - 20, rows[-1] + 20
        x0_, x1_ = 600, 1800
        cv2.imwrite("check_out/3e_anaglyph_before.png", ana0[y0_:y1_, x0_:x1_]); cv2.imwrite("check_out/3e_anaglyph_after.png", ana1[y0_:y1_, x0_:x1_])
        cv2.imwrite("check_out/3e_warped.png", cv2.resize(ph, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
R = np.array(R)
chk("overlap MAD is lower after the warp in every shot", (R[:, 1] < R[:, 0]).all(), f"mean {R[:,0].mean():.2f} -> {R[:,1].mean():.2f} (worst-shot ratio {(R[:,1]/R[:,0]).max():.2f})")
chk("MAD falls on held-out sectors too (mesh fitted without that sector), in >= 80% of cases", np.mean(ho_all) >= 0.8, f"{sum(ho_all)}/{len(ho_all)} sector-shots improved")
chk("INDEPENDENT features re-detected on the warped image are nearly aligned (median offset < 3 px = 0.3 deg)", (R[:, 4] < 3).all() and (R[:, 5] >= 100).all(),
    f"median offset {R[:,3].mean():.1f} -> {R[:,4].mean():.1f} px, worst {R[:,4].max():.1f}; matches found {int(R[:,5].min())}+")
chk("inverse mapping converged (forward residual < 0.01 px)", (R[:, 6] < 0.01).all(), f"worst {R[:,6].max():.1e} px")
chk("no visible jump across the left/right edge (edge difference <= 2 x neighbouring-column difference)", (R[:, 7] < 2.0).all(), f"ratio per shot {np.round(R[:,7],2)}")
th = np.degrees((np.arange(31) * mesh.ch) / E.H * np.pi)
prof = np.mean(prof_rows, 0)
near_pole, ovl = prof[th <= 20].mean(), prof[(th >= 74) & (th <= 106)].mean()
chk("deformation decays towards the north pole (mean |u| for theta <= 20 deg < half of that in the overlap)", near_pole < 0.5 * ovl, f"{near_pole:.1f} px vs {ovl:.1f} px")
print("saved check_out/3e_anaglyph_before.png / _after.png (red = lens 1, cyan = lens 2; aligned = grey), 3e_warped.png")
chk.finish()
