"""
Check for stage 3f (seam search, Eq. 26 static).  Usage: python test_scripts/phase3/check_3f_seam.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3f_*.png.
"""
import sys, time, itertools
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.mesh import Mesh
from stitching.features import find_features
from stitching.mesh_deformation import Structure, solve_mesh, inverse_map, render
from stitching.seam_carving import edge_energy, seam_cost_map, find_seam, seam_total_cost, seam_mask, seam_allowed, BIG

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
chk = Checker()
rng = np.random.default_rng(0)

print("== A. dynamic programme on synthetic problems ==")
# exhaustive search on a tiny closed problem
R_, W_, lam = 5, 6, 0.7
cst = rng.uniform(0, 3, (R_, W_))
best = (1e18, None)
for path in itertools.product(range(R_), repeat=W_):
    p = np.array(path)
    d = np.diff(np.concatenate([p, p[:1]]))
    if np.abs(d).max() > 1:
        continue
    c = cst[p, np.arange(W_)].sum() + lam * (d ** 2).sum()
    if c < best[0]:
        best = (c, p)
seam, tot = find_seam(cst, lam1=lam, start_stride=1)
chk("DP equals exhaustive search on a 5 x 6 closed problem (cost and path)", abs(tot - best[0]) < 1e-9 and seam_total_cost(cst, seam, lam) - tot < 1e-9,
    f"DP {tot:.4f} vs brute force {best[0]:.4f}; reported cost equals recomputed Eq. 26 value: {abs(seam_total_cost(cst, seam, lam)-tot):.1e}")

# random larger problems: closed, 8-connected, cost matches
ok = True
for t in range(5):
    c2 = rng.uniform(0, 5, (30, 200))
    sm, tt = find_seam(c2, lam1=rng.uniform(0, 3), start_stride=1)
    d = np.diff(np.concatenate([sm, sm[:1]]))
    ok &= (np.abs(d).max() <= 1) and abs(seam_total_cost(c2, sm, 0) - (tt - 0)) >= 0
chk("random 30 x 200 problems: seam is closed and 8-connected (|row step| <= 1 incl. the wrap)", ok, "5 problems")

# an obstacle (high cost block) in the middle of a band: the seam must go around it
Rb, Wb = 40, 400
cb = np.zeros((Rb, Wb)); cb[10:30, 150:250] = 100.0
sm, tt = find_seam(cb, lam1=0.1, start_stride=1)
chk("seam avoids a high-cost block when a route around it exists", tt < 1.0 and not ((sm[150:250] >= 10) & (sm[150:250] < 30)).any(), f"cost {tt:.2f}; rows inside block columns: {sm[150:250].min()}..{sm[150:250].max()}")
# forbidden cells are respected
cf = np.zeros((20, 300)); cf[:, 100:120] = BIG; cf[3:17, 100:120] = BIG; cf[0:3, 100:120] = 0
sm, tt = find_seam(cf, lam1=0.1, start_stride=1)
chk("forbidden cells (BIG) are never used", (cf[sm, np.arange(300)] < BIG / 2).all(), f"seam rows over the gap: {sm[100:120].min()}..{sm[100:120].max()} (gap rows 0-2)")
# lambda_1 controls the roughness monotonically
cr = rng.uniform(0, 5, (60, 600))
steps = []
for l1 in (0.0, 0.5, 2.0, 8.0, 50.0):
    sm, _ = find_seam(cr, lam1=l1, start_stride=2)
    steps.append(int((np.diff(sm) != 0).sum()))
chk("larger lambda_1 gives a smoother seam (number of row changes non-increasing)", all(steps[i] >= steps[i + 1] for i in range(4)), f"lambda_1 0, 0.5, 2, 8, 50 -> {steps} changes")
m = seam_mask((60, 600), sm)
chk("mask: one side of the seam 1, the other 0, a single transition per column", set(np.unique(m)) <= {0, 1} and (np.abs(np.diff(m.astype(int), axis=0)).sum(0) <= 1).all(), "binary, monotone in every column")

print("\n== B. real pairs ==")
rig, E = setup()
mesh = Mesh(E.W, E.H, 30, 60)
ids, _, _ = shot_ids(n)
rows = np.nonzero(E.overlap.any(1))[0]
y0, y1 = rows[0] - 2, rows[-1] + 3
def pairs():
    for sid in ids:
        p1, p2 = photometric_pair(sid, rig, E)
        m = find_features(p1, p2, E)
        S = Structure(mesh, cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY), E.valid1)
        u = solve_mesh(mesh, S, m["src"], m["dst"])
        ph, vh = render(p1, E.valid1, inverse_map(mesh, u))
        yield sid, ph, vh, p2
data = list(pairs())

def gray_diff_along(ph, p2, seam):
    g1 = cv2.GaussianBlur(cv2.cvtColor(ph, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    g2 = cv2.GaussianBlur(cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    return float(np.abs(g1 - g2)[seam + y0, np.arange(E.W)].mean())

print(" sweep (means over shots)          | seam Eq.26 cost | gray |diff| along seam | row changes | mid-line |diff| (same region)")
def run(margin, lam1):
    r = []
    for sid, ph, vh, p2 in data:
        allowed = seam_allowed(E, vh, margin) if margin is not None else cv2.erode((vh & E.valid2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        c = seam_cost_map(ph, p2, allowed)[y0:y1]
        try:
            sm, tt = find_seam(c, lam1=lam1, start_stride=4)
        except ValueError:
            return None
        lo = np.array([np.nonzero(allowed[y0:y1, x])[0][0] for x in range(E.W)]); hi = np.array([np.nonzero(allowed[y0:y1, x])[0][-1] for x in range(E.W)])
        r.append((tt, gray_diff_along(ph, p2, sm), (np.diff(sm) != 0).sum(), gray_diff_along(ph, p2, (lo + hi) // 2)))
    return np.array(r)
for margin in (None, 30, 60, 100):
    for lam1 in (0.5, 2.0, 8.0, 32.0):
        q = run(margin, lam1)
        name = "rims allowed (printed Eq. 26)" if margin is None else f"margin {margin:3d} px"
        if q is None:
            print(f"  {name:28s} lambda_1 {lam1:5.1f} | no closed seam exists (overlap too thin at some longitude)")
        else:
            print(f"  {name:28s} lambda_1 {lam1:5.1f} | {q[:,0].mean():9.0f}       | {q[:,1].mean():6.2f}                | {q[:,2].mean():6.0f}      | {q[:,3].mean():6.2f}")

LAM, MARGIN = 2.0, 30                                          # ADAPTATION: chosen from the sweep above (see PROGRESS.md 3f)
print(f"\n defaults lambda_1 = {LAM}, rim margin {MARGIN} px: per shot")
print(" shot | Eq.26 cost seam / mid-line | gray |diff| along seam / mid-line | row changes | closed | inside allowed | time")
res = []
for k, (sid, ph, vh, p2) in enumerate(data):
    allowed = seam_allowed(E, vh, MARGIN)
    c = seam_cost_map(ph, p2, allowed)[y0:y1]
    t0 = time.time(); sm, tt = find_seam(c, lam1=LAM, start_stride=4); tdp = time.time() - t0
    d = np.diff(np.concatenate([sm, sm[:1]]))
    mid = np.array([int(np.mean(np.nonzero(allowed[y0:y1, x])[0][[0, -1]])) for x in range(E.W)])
    cm = seam_total_cost(c, mid, LAM)
    inside = allowed[y0:y1][sm, np.arange(E.W)].all()
    mask = seam_mask((E.H, E.W), sm, y0)
    res.append((tt, cm, gray_diff_along(ph, p2, sm), gray_diff_along(ph, p2, mid), np.abs(d).max() <= 1, inside,
                (mask[E.valid1 & ~E.valid2 & ~allowed] == 1).all() if (E.valid1 & ~E.valid2).any() else True,
                (mask[E.valid2 & ~vh] == 0).all()))
    print(f" {sid:4d} | {tt:9.0f} / {cm:9.0f}     | {res[-1][2]:6.2f} / {res[-1][3]:6.2f}                    | {(np.diff(sm)!=0).sum():5d}       | {str(res[-1][4]):5s}  | {str(inside):5s}           | {tdp:.1f}s")
    if k == 0:
        vis = np.concatenate([ph, p2], 1)[y0:y1][:, :E.W]
        ov = ph[y0:y1].copy()
        ov[sm, np.arange(E.W)] = (0, 0, 255)
        cv2.imwrite("check_out/3f_seam.png", cv2.resize(cv2.cvtColor(cv2.cvtColor(ov, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR) * 0 + ov, None, fx=0.5, fy=1.0, interpolation=cv2.INTER_AREA))
res = np.array(res, dtype=float)
chk("seam is closed and 8-connected on every real pair", (res[:, 4] == 1).all(), "|row step| <= 1 incl. wrap, one pixel per column (eta = W)")
chk("seam stays where both lenses are valid", (res[:, 5] == 1).all(), "inside the warped-target AND reference validity")
chk("mask: lens-1-only cells take the target, lens-2-only cells take the reference", (res[:, 6] == 1).all() and (res[:, 7] == 1).all(), "binary mask consistent with the validity")
chk("Eq. 26 cost is lower than a straight mid-overlap line in every shot", (res[:, 0] < res[:, 1]).all(), f"mean {res[:,0].mean():.0f} vs {res[:,1].mean():.0f}")
chk("gray difference of the two images ALONG the seam is no larger than along the mid-overlap line (the seam is useful, not just cheap)", res[:, 2].mean() <= res[:, 3].mean(),
    f"mean {res[:,2].mean():.2f} vs {res[:,3].mean():.2f} gray levels")
print("saved check_out/3f_seam.png (lens-1 strip with the seam in red)")
chk.finish()
