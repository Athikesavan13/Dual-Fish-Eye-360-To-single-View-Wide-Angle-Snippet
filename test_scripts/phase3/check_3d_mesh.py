"""
Check for stage 3d (mesh deformation, Eq. 16-21).  Usage: python test_scripts/phase3/check_3d_mesh.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Part A = operators on synthetic input (no photos), part B = real pairs
(held-out feature residuals), part C = the parameter sweep that fixed the defaults.
"""
import sys, time
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.mesh import Mesh
from stitching.features import find_features
from stitching.mesh_deformation import (Structure, solve_mesh, feature_residuals, feature_displacement, min_corner_area, TRI)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
rig, E = setup()
chk = Checker()
mesh = Mesh(E.W, E.H, 30, 60)
rng = np.random.default_rng(0)
print("== A. operators on synthetic input ==")
gray = (rng.uniform(40, 200, (E.H, E.W))).astype(np.uint8)
S = Structure(mesh, gray)
Q = mesh.patch_vertex_xy(mesh.V0)

# alpha, beta reproduce O_k from each edge (Eq. 18 at zero deformation)
err = 0
for k, (a, b) in enumerate(TRI):
    d = Q[:, b] - Q[:, a]
    Os = Q[:, a] + S.alpha[:, k:k + 1] * d + S.beta[:, k:k + 1] * np.stack([d[:, 1], -d[:, 0]], 1)
    err = max(err, np.abs(Os - S.O).max())
chk("Eq. 17/18: alpha, beta reproduce the centroid O_k from every edge (all 4 triangles, all patches)", err < 1e-8 and (S.beta > 0).all(),
    f"max error {err:.1e} px, min beta {S.beta.min():.3f} (> 0: O on the R90 side)")
u_t = np.zeros((mesh.rows + 1, mesh.cols, 2)); u_t[..., 0], u_t[..., 1] = 3.7, -2.1
chk("E_s is zero for a pure translation of the whole mesh", np.abs(S.matrix @ u_t.reshape(-1)).max() < 1e-9, f"max residual {np.abs(S.matrix @ u_t.reshape(-1)).max():.1e}")
# a similarity transform of ONE patch (rotation + scale + translation about its centre) leaves that patch's E_s at zero
pk = 15 * mesh.cols + 30
ang, sc = np.radians(7), 1.12
Rm = sc * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
c = Q[pk].mean(0)
u1 = np.zeros((mesh.rows + 1, mesh.cols, 2)).reshape(-1, 2)
for v, q in zip(mesh.ids[pk], Q[pk]):
    u1[v] = Rm @ (q - c) + c + np.array([4.0, -3.0]) - q
res = (S.matrix @ u1.reshape(-1)).reshape(mesh.n_patches, 4, 2)
chk("E_s is zero for a similarity transform (rotation 7 deg, scale 1.12, shift) of one patch", np.abs(res[pk]).max() < 1e-8,
    f"residual of that patch {np.abs(res[pk]).max():.1e} (neighbouring patches: {np.abs(res[pk+1]).max():.1f} px, so the term is not trivially zero)")
shear = np.zeros_like(u1)
for v, q in zip(mesh.ids[pk], Q[pk]):
    shear[v] = [0.25 * (q[1] - c[1]), 0]
chk("E_s is nonzero for a shear of one patch (it does penalise non-similar deformation)", np.abs((S.matrix @ shear.reshape(-1)).reshape(mesh.n_patches, 4, 2)[pk]).max() > 1.0,
    f"residual {np.abs((S.matrix @ shear.reshape(-1)).reshape(mesh.n_patches,4,2)[pk]).max():.2f} px")

u0 = solve_mesh(mesh, S, np.zeros((0, 2)), np.zeros((0, 2)))
chk("no features -> identity warp", np.abs(u0).max() == 0, "u = 0")

# known smooth displacement field sampled at random feature positions in the overlap rows; hold out 25 %
rows = np.nonzero(E.overlap.any(1))[0]
N = 600
src = np.stack([rng.uniform(0, E.W, N), rng.uniform(rows[0], rows[-1], N)], 1)
field = lambda p: np.stack([6 + 4 * np.sin(p[:, 0] / E.W * 2 * np.pi), 12 + 3 * np.cos(p[:, 0] / E.W * 2 * np.pi)], 1)
dst = src + field(src)
te = rng.random(N) < 0.25
u = solve_mesh(mesh, S, src[~te], dst[~te])
r = feature_residuals(mesh, u, src[te], dst[te])
chk("recovers a known smooth field on held-out features (synthetic)", np.median(r) < 1.0 and np.percentile(r, 90) < 3,
    f"held-out residual median {np.median(r):.2f} px, p90 {np.percentile(r,90):.2f} px (field is 6-16 px)")
chk("top-edge vertices stay on the top edge (y fixed)", np.abs(u[0, :, 1]).max() == 0, "u_y(top row) = 0 exactly")

# wrap: features on both sides of the left/right edge with one displacement field -> continuous across the seam
sw = np.stack([np.concatenate([rng.uniform(E.W - 120, E.W, 80), rng.uniform(0, 120, 80)]), rng.uniform(rows[0], rows[-1], 160)], 1)
dw = sw + np.array([9.0, 13.0])
uw = solve_mesh(mesh, S, sw, dw)
mid = rows[len(rows) // 2]
pt = np.array([[E.W - 3.0, mid], [3.0, mid], [E.W - 40.0, mid], [40.0, mid]])
fh = mesh.interpolate(mesh.V0 + uw, pt) - pt
fh[:, 0] = (fh[:, 0] + E.W / 2) % E.W - E.W / 2
chk("features across the left/right edge are treated as one neighbourhood (periodic mesh)", np.abs(fh - np.array([9.0, 13.0])).max() < 1.0,
    f"displacement at x = W-40, W-3, 3, 40: {np.round(fh,2).tolist()} (target 9, 13)")

# outliers: 10 % gross errors; plain L2 vs Huber IRLS, held-out clean features
bad = rng.random(N) < 0.10
dst_o = dst.copy(); dst_o[bad] += rng.uniform(-120, 120, (bad.sum(), 2))
tr = ~te
u_l2 = solve_mesh(mesh, S, src[tr], dst_o[tr], irls=1)
u_hb = solve_mesh(mesh, S, src[tr], dst_o[tr], irls=4)
ev = te & ~bad
e_l2 = np.median(feature_residuals(mesh, u_l2, src[ev], dst[ev])); e_hb = np.median(feature_residuals(mesh, u_hb, src[ev], dst[ev]))
chk("Huber IRLS beats plain least squares with 10% gross outliers (ADAPTATION justified)", e_hb < 0.7 * e_l2, f"held-out clean residual: L2 {e_l2:.2f} px, IRLS {e_hb:.2f} px")

# objective decreases
def energy(uu, S, src, dst, g1=1.0, g2=1.0):
    ef = (feature_residuals(mesh, uu, src, dst) ** 2).sum()
    es = ((S.matrix @ uu.reshape(-1)) ** 2).sum()
    return g1 * ef + g2 * es
chk("solution lowers the paper objective E_I (Eq. 21) below the identity warp", energy(u, S, src[~te], dst[~te]) < 0.05 * energy(np.zeros_like(u), S, src[~te], dst[~te]),
    f"E_I {energy(np.zeros_like(u), S, src[~te], dst[~te]):.3g} -> {energy(u, S, src[~te], dst[~te]):.3g}")

print("\n== B. real pairs: held-out feature residuals (px; 1 px = 0.1 deg) ==")
ids, _, _ = shot_ids(n)
data = []
for sid in ids:
    p1, p2 = photometric_pair(sid, rig, E)
    data.append((sid, find_features(p1, p2, E), cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY)))

def evaluate(mesh, g2, g0=1e-3):
    out = []
    for sid, m, g in data:
        S = Structure(mesh, g, E.valid1)
        src, dst = m["src"], m["dst"]
        ident = np.median(np.hypot(*feature_displacement(mesh, src, dst).T))
        sec = np.minimum((src[:, 0] / E.W * 6).astype(int), 5)
        rs = []
        for k in range(6):                                   # leave-one-60-degree-sector-out: hardest test (no feature nearby)
            t = sec == k
            if t.sum() < 5 or (~t).sum() < 20: continue
            rs.append(np.median(feature_residuals(mesh, solve_mesh(mesh, S, src[~t], dst[~t], 1.0, g2, g0), src[t], dst[t])))
        t = np.random.default_rng(1).random(len(src)) < 0.25      # interleaved 25 %: accuracy between neighbouring features
        ui = solve_mesh(mesh, S, src[~t], dst[~t], 1.0, g2, g0)
        ri = np.median(feature_residuals(mesh, ui, src[t], dst[t]))
        uf = solve_mesh(mesh, S, src, dst, 1.0, g2, g0)
        out.append((ident, np.mean(rs), ri, min_corner_area(mesh, uf), np.abs(uf).max(), np.abs(feature_displacement(mesh, src, dst)).max(), np.median(feature_residuals(mesh, uf, src, dst))))
    return np.array(out)

# C. sweep (documents how the defaults were chosen)
print(" mesh   gamma2 | identity | leave-sector-out | interleaved   (means over shots)")
best = None
for (r_, c_) in ((15, 30), (30, 60), (45, 90)):
    mm = Mesh(E.W, E.H, r_, c_)
    for g2 in (0.1, 1.0, 10.0):
        R = evaluate(mm, g2)
        print(f" {r_:2d}x{c_:2d}  {g2:5.1f}  |  {R[:,0].mean():5.1f}   |   {R[:,1].mean():5.2f}          |  {R[:,2].mean():5.2f}")
R = evaluate(mesh, 1.0)
print("\nDefaults (30x60 mesh, gamma1 = 1, gamma2 = 1, gamma0 = 1e-3): per shot")
print(" shot | identity | leave-sector-out | interleaved | fit on all | min corner area | max |u| vs max feature shift (px)")
for (sid, _, _), r in zip(data, R):
    print(f" {sid:4d} | {r[0]:5.1f}    | {r[1]:5.2f}            | {r[2]:5.2f}       | {r[6]:5.2f}      | {r[3]:6.2f}          | {r[4]:5.1f} vs {r[5]:5.1f}")
chk("leave-sector-out residual is less than half the unwarped offset in every shot", (R[:, 1] < 0.5 * R[:, 0]).all(),
    f"identity {R[:,0].mean():.1f} px -> {R[:,1].mean():.2f} px (worst shot ratio {(R[:,1]/R[:,0]).max():.2f})")
chk("interleaved held-out residual below 3 px (0.3 deg) in every shot", (R[:, 2] < 3).all(), f"mean {R[:,2].mean():.2f}, worst {R[:,2].max():.2f} px")
chk("no folded or inverted patch (all corner areas keep their sign)", (R[:, 3] > 0).all(), f"smallest corner-area ratio {R[:,3].min():.2f} (1 = unchanged)")
chk("deformation stays bounded: max |u| <= 1.5 x the largest feature displacement", (R[:, 4] <= 1.5 * R[:, 5]).all(), f"worst {(R[:,4]/R[:,5]).max():.2f}")
chk.finish()
