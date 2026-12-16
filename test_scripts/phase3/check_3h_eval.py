"""
Check for stage 3h (whole pipeline + evaluation).  Usage: python test_scripts/phase3/check_3h_eval.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3h_*.png.

Metrics (all on the dev data; "base" = the stage-3b photometric panorama, plain feathered blend, no warp):
  alignment MAD       mean |gray difference| of the two SOURCES (lens 1 after / without the warp, lens 2) over the core overlap, sigma 1.5
  dispersion index    variance / mean of the same |difference| (MY DEFINITION; the paper's Table IV uses "index of dispersion" but the text I have does not define it)
  feature offset      median offset (px, 1 px = 0.1 deg) of independently re-detected SIFT matches between the two sources
  sharpness retention variance of the Laplacian of the OUTPUT panorama over the core overlap, divided by the mean of the two sources' (doubled structures and
                      blending of misaligned images lower it)
"""
import sys, time, subprocess
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.mesh import Mesh
from stitching.features import find_features
from stitching.mesh_deformation import feature_displacement
from stitching.pipeline import stitch_pair
from stitching.panorama import feather_weights, blend
from stitching.blending import fill_invalid

n = int(sys.argv[1]) if len(sys.argv) > 1 else 12
rig, E = setup()
chk = Checker()
mesh = Mesh(E.W, E.H, 30, 60)
ids, F1, F2 = shot_ids(n)
core = E.core_overlap(100)
gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
blur = lambda g: cv2.GaussianBlur(g, (0, 0), 1.5)

def align_stats(pa, pb, ov):
    d = np.abs(blur(gray(pa)) - blur(gray(pb)))[ov]
    return float(d.mean()), float(d.var() / max(d.mean(), 1e-6))

def lap_var(im, ov):
    return float(cv2.Laplacian(cv2.GaussianBlur(gray(im), (0, 0), 0.8), cv2.CV_32F)[ov].var())

def offset(pa, pb):
    m = find_features(pa, pb, E)
    return float(np.median(np.hypot(*feature_displacement(mesh, m["src"], m["dst"]).T))), m["n_gated"]

rows_ = []
T = []
print(f"{len(ids)} shots; per shot:  alignment MAD base -> warped | dispersion index | feature offset px | sharpness retention base feather -> final | seam | time of stages 3c-3g")
for k, sid in enumerate(ids):
    p1, p2 = photometric_pair(sid, rig, E)
    t0 = time.time()
    pano, info = stitch_pair(None, None, rig, E, mesh=mesh, p1p2=(p1, p2))
    tt = time.time() - t0
    P = info["parts"]
    ov = core & P["vh"]
    base = blend(p1, p2, feather_weights(E))
    mad0, di0 = align_stats(p1, p2, ov); mad1, di1 = align_stats(P["ph"], p2, ov)
    off0, _ = offset(p1, p2); off1, n1 = offset(P["ph"], p2)
    sh_src = 0.5 * (lap_var(p1, ov) + lap_var(p2, ov)); sh_src_w = 0.5 * (lap_var(P["ph"], ov) + lap_var(p2, ov))
    sr0, sr1 = lap_var(base, ov) / sh_src, lap_var(pano, ov) / sh_src_w
    rows_.append((mad0, mad1, di0, di1, off0, off1, sr0, sr1, tt, info["n_features"], n1))
    T.append(info["time"])
    print(f" {sid:4d} | {mad0:5.2f} -> {mad1:5.2f} | {di0:5.2f} -> {di1:5.2f} | {off0:5.1f} -> {off1:4.1f} | {sr0:5.2f} -> {sr1:5.2f} | {info['seam']} | {tt:.1f}s")
    if k == 0:
        np.save(f"{CACHE}/pano_{sid}.npy", pano)
        seam = info["parts"]["mask"]
        for name, x0 in (("a", 300), ("b", 1500), ("c", 2700)):
            ys = slice(int(E.H * 0.38), int(E.H * 0.62))
            cv2.imwrite(f"check_out/3h_crop_{name}_base.png", base[ys, x0:x0 + 800]); cv2.imwrite(f"check_out/3h_crop_{name}_final.png", pano[ys, x0:x0 + 800])
        cv2.imwrite("check_out/3h_panorama.png", pano)
        first = (sid, pano, info)
R = np.array(rows_)
print()
chk("alignment MAD of the sources is lower with the warp in every shot, and on average by >= 30%", (R[:, 1] < R[:, 0]).all() and R[:, 1].mean() <= 0.7 * R[:, 0].mean(),
    f"{R[:,0].mean():.2f} -> {R[:,1].mean():.2f} ({(1-R[:,1].mean()/R[:,0].mean())*100:.0f}% lower; worst-shot ratio {(R[:,1]/R[:,0]).max():.2f})")
chk("dispersion index (var/mean of the difference, my definition) is lower in every shot", (R[:, 3] < R[:, 2]).all(), f"{R[:,2].mean():.2f} -> {R[:,3].mean():.2f}")
chk("independently re-detected features: offset below 3 px (0.3 deg) in every shot", (R[:, 5] < 3).all(), f"median offset {R[:,4].mean():.1f} -> {R[:,5].mean():.1f} px (worst {R[:,5].max():.1f})")
chk("sharpness retention in the overlap is higher than the feathered baseline in every shot", (R[:, 7] > R[:, 6]).all(), f"{R[:,6].mean():.2f} -> {R[:,7].mean():.2f}")
print(f"   timing per pair (s, mean over shots; photometric step excluded, it is cached): " + ", ".join(f"{k} {np.mean([t[k] for t in T]):.2f}" for k in ("features", "mesh", "render", "seam", "blend")) + f"; stages 3c-3g total {np.mean(R[:,8]):.1f}")

# structural consistency of the output of the first shot
sid, pano, info = first
P = info["parts"]
mask = P["mask"]
seam_rows = info["seam_rows"]
far = np.ones((E.H, E.W), bool)
for x in range(E.W):
    far[max(0, seam_rows[x] - 100):seam_rows[x] + 101, x] = False
src = np.where(mask[..., None] > 0, P["ph"], P["p2"])
sel = far & P["keep"]
chk("far from the seam (> 100 px) the panorama is exactly the selected source (lens-1-only -> warped target, lens-2-only -> reference)", np.abs(pano.astype(int) - src)[sel].max() <= 1,
    f"max diff {np.abs(pano.astype(int) - src)[sel].max()} over {sel.sum()} px")
cov = E.covered
chk("panorama has no holes: >= 99.5% of cells seen by a lens are non-black", (pano.max(2)[cov] > 0).mean() >= 0.995, f"{(pano.max(2)[cov] > 0).mean()*100:.2f}%")
chk("no NaN / wrong dtype / wrong size", pano.dtype == np.uint8 and pano.shape == (E.H, E.W, 3), f"{pano.dtype} {pano.shape}")
# seam wraps: the output has no jump between column 0 and column W-1 beyond the neighbouring-column jump
g = gray(pano)
ok = P["keep"][:, 0] & P["keep"][:, -1] & P["keep"][:, 1] & P["keep"][:, -2]
j_edge, j_nb = np.abs(g[ok, 0] - g[ok, -1]).mean(), np.abs(g[ok, 1] - g[ok, 0]).mean()
chk("no seam at the left/right edge of the panorama (edge jump <= 2 x neighbouring-column jump)", j_edge <= 2 * j_nb, f"{j_edge:.2f} vs {j_nb:.2f}")

# determinism, and the fallbacks
pano2, _ = stitch_pair(None, None, rig, E, mesh=mesh, p1p2=photometric_pair(ids[0], rig, E))
chk("deterministic: running the pipeline twice gives the same panorama", np.array_equal(pano, pano2), "bit-identical")
blank1 = np.full((E.H, E.W, 3), 120, np.uint8); blank2 = blank1.copy()
pb, ib = stitch_pair(None, None, rig, E, mesh=mesh, p1p2=(E.warp1(np.full((3264, 3264, 3), 120, np.uint8)), E.warp2(np.full((3264, 3264, 3), 120, np.uint8))))
chk("featureless input: no crash, warp skipped and flagged, output is the unwarped blend", ib["warp"].startswith("skipped") and ib["n_features"] < 30 and (pb.max(2)[E.covered] > 0).mean() > 0.99,
    f"features {ib['n_features']}, warp = '{ib['warp']}', seam = {ib['seam']}")

# the command line, end to end on a real pair with the photometric step uncached.  main.py writes the UPRIGHT panorama (stage 3i) into an output folder, so the
# expected image is to_upright(pano).  The folder is deleted first: an earlier version of this check read a stale file and passed after main.py had changed (NOTES M15).
import shutil
from stitching.upright import to_upright
outd = "check_out/3h_main"
shutil.rmtree(outd, ignore_errors=True)
t0 = time.time()
r = subprocess.run([sys.executable, "main.py", F1[ids[0]], F2[ids[0]], outd, "--no-faces", "--no-fisheye"], capture_output=True, text=True)
cli = cv2.imread(outd + "/panorama.png")
chk("main.py runs end to end on a real pair (full path incl. step 2) and writes a panorama", r.returncode == 0 and cli is not None and cli.shape == pano.shape,
    (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1][:160] + f"  [{time.time()-t0:.0f}s]")
if cli is not None and cli.shape == pano.shape:
    d = np.abs(cli.astype(int) - to_upright(pano).astype(int))
    chk("CLI output equals to_upright(pipeline output) used above (same code path)", d.max() <= 2 or (d > 2).mean() < 1e-4, f"max diff {d.max()}, fraction > 2 levels {(d>2).mean():.2e}")
print("saved check_out/3h_panorama.png, 3h_crop_{a,b,c}_{base,final}.png (equator crops: baseline vs final)")
chk.finish()
