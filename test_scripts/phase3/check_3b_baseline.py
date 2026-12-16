"""
Check for stage 3b (baseline panorama).  Usage: python test_scripts/phase3/check_3b_baseline.py [n_shots]
PASS/FAIL per check, exit code 1 on failure; saves check_out/3b_*.png; prints the overlap-misalignment
BASELINE that stages 3c-3e must beat.
"""
import glob, re, sys, os, time
import numpy as np, cv2
sys.path.insert(0, '.')
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
from stitching.panorama import baseline_panorama, feather_weights, photometric_correct
from utils.color_space import srgb_to_lch, lch_to_lab

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
IMG = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages"
rig = DualFisheye("calib.json"); E = EquirectMaps(rig, 3600)
fails = []
def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok: fails.append(name)

# ── weights: structural checks (independent of photos) ──
w1 = feather_weights(E)
check("weights in [0,1], no NaN", np.isfinite(w1).all() and w1.min() >= 0 and w1.max() <= 1, f"range {w1.min():.3f}..{w1.max():.3f}")
check("lens-only cells keep their lens", (w1[E.valid1 & ~E.valid2] == 1).all() and (w1[E.valid2 & ~E.valid1] == 0).all(), "lens-1-only = 1, lens-2-only = 0")
col = int(np.argmax(E.overlap.sum(0)))                                   # widest overlap longitude
rows = np.nonzero(E.overlap[:, col])[0]
ramp = w1[rows, col]
check("weight ramps monotonically down across the overlap", (np.diff(ramp) <= 1e-4).all() and ramp[0] > 0.9 and ramp[-1] < 0.1,
      f"lon {np.degrees(E.phi[col]):.0f}: {ramp[0]:.2f} -> {ramp[-1]:.2f} over {len(rows)} rows")
wrap = np.abs(w1[:, 0] - w1[:, -1]).max()
check("continuous across the longitude wrap", wrap < 0.05, f"max |w(x=0) - w(x=W-1)| = {wrap:.3f}")

# ── photos ──
f1 = {int(re.search(r"_(\d+)_fisheye1", f).group(1)): f for f in glob.glob(f"{IMG}/cam1/*.png")}
f2 = {int(re.search(r"_(\d+)_fisheye2", f).group(1)): f for f in glob.glob(f"{IMG}/cam2/*.png")}
ids = sorted(set(f1) & set(f2)); ids = ids[::max(1, len(ids) // n)][:n]
ov = E.overlap
ov = E.core_overlap(100)                                   # exclude the vignetted rims (see PROGRESS.md 3b findings)
yy, xx = np.nonzero(ov); sm = lambda x: cv2.GaussianBlur(x, (0, 0), 10)

def prof_rms(pa, pb, nb=36):
    """RMS over azimuth bins of the mean Lab difference vector (parallax/scene content average out over theta)."""
    la = lch_to_lab(srgb_to_lch(sm(pa)[ov][None])[0]); lb = lch_to_lab(srgb_to_lch(sm(pb)[ov][None])[0])
    b = np.minimum((xx / E.W * nb).astype(int), nb - 1)
    prof = np.array([(la - lb)[b == k].mean(0) for k in range(nb) if (b == k).sum() > 20])
    return float(np.sqrt((prof ** 2).sum(1).mean()))

def mad(pa, pb):
    """mean |gray difference| inside the overlap, lightly smoothed: sensitive to misalignment (the stage 3e target)."""
    ga = cv2.GaussianBlur(cv2.cvtColor(pa, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    gb = cv2.GaussianBlur(cv2.cvtColor(pb, cv2.COLOR_BGR2GRAY), (0, 0), 1.5).astype(np.float32)
    return float(np.abs(ga - gb)[ov].mean())

print(f"\n shot | profile RMS dE: raw | intensity only | photometric (colour gated) | colour applied? (gate: identity -> model dE) | overlap MAD raw -> photometric | time")
R = []
for k, sid in enumerate(ids):
    a, b = cv2.imread(f1[sid]), cv2.imread(f2[sid])
    t0 = time.time()
    pano_raw, dr = baseline_panorama(a, b, rig, E, photometric=False)
    pano_ph, dp = baseline_panorama(a, b, rig, E, photometric=True)
    p_int, _ = photometric_correct(a, b, rig, E, color=False)
    g, rg = dp["info"]["gate"], dp["info"].get("ring_gate")
    gtxt = (f"{'YES' if dp['info']['color_applied'] else 'no '} pair {g[0]:.1f}->{g[1]:.1f}" + (f", ring {rg[0]:.2f}->{rg[1]:.2f}" if rg else "")) if g else "no  (too few pairs)"
    r = (prof_rms(dr["p1"], dr["p2"]), prof_rms(p_int, dr["p2"]), prof_rms(dp["p1"], dp["p2"]), mad(dr["p1"], dr["p2"]), mad(dp["p1"], dp["p2"]))
    R.append(r)
    print(f" {sid:4d} | {r[0]:5.2f} | {r[1]:5.2f} | {r[2]:5.2f} | {gtxt:38s} | {r[3]:6.2f} -> {r[4]:6.2f} | {time.time()-t0:.0f}s")
    if k == 0:
        cv2.imwrite("check_out/3b_pano_raw.png", pano_raw); cv2.imwrite("check_out/3b_pano_photometric.png", pano_ph)
        covered = E.covered
        check("panorama has no holes", (pano_ph.max(2)[covered] > 0).mean() > 0.995, f"{(pano_ph.max(2)[covered] > 0).mean()*100:.2f}% of covered cells are non-black")
        check("blend equals each lens outside the overlap", np.abs(pano_ph[E.valid1 & ~E.valid2].astype(int) - dp["p1"][E.valid1 & ~E.valid2]).max() <= 1
              and np.abs(pano_ph[E.valid2 & ~E.valid1].astype(int) - dp["p2"][E.valid2 & ~E.valid1]).max() <= 1, "lens-only cells unchanged")
R = np.array(R)

# ── theta-profile check: the correction must not imprint a band on lens 1 (found in the first panorama: -20 L* at theta 72-80) ──
th = np.degrees(E.theta); bands = [(64, 72), (72, 80), (80, 88), (88, 96)]
chg = {b: [] for b in bands}
for sid in ids[:3]:
    a, b = cv2.imread(f1[sid]), cv2.imread(f2[sid])
    cor, _ = photometric_correct(a, b, rig, E, color=False); raw = E.warp1(a)
    for lo, hi in bands:
        m = np.zeros_like(E.valid1); r = (th >= lo) & (th < hi); m[r] = E.valid1[r]
        chg[(lo, hi)].append(srgb_to_lch(cor[m][None])[0][:, 0].mean() - srgb_to_lch(raw[m][None])[0][:, 0].mean())
worst = max(abs(np.mean(v)) for v in chg.values())
check("intensity correction leaves no theta band on lens 1", worst < 3.0,
      "mean L* change " + ", ".join(f"{lo}-{hi}: {np.mean(chg[(lo,hi)]):+.1f}" for lo, hi in bands) + " (limit |3|)")
check("intensity step reduces overlap colour disagreement (mean over shots)", R[:, 1].mean() < R[:, 0].mean(),
      f"profile RMS dE {R[:,0].mean():.2f} -> {R[:,1].mean():.2f}")
check("full photometric step (gated) reduces disagreement (mean over shots)", R[:, 2].mean() < R[:, 0].mean(),
      f"profile RMS dE {R[:,0].mean():.2f} -> {R[:,2].mean():.2f}")
check("no shot worsens by more than 1 dE", (R[:, 2] - R[:, 0]).max() < 1.0, f"worst change {(R[:,2]-R[:,0]).max():+.2f}")
print(f"\nBASELINE for stages 3c-3e (no mesh warp): overlap MAD gray = {R[:,4].mean():.2f} (photometric), {R[:,3].mean():.2f} (raw)  <- mesh warp must lower this")
print("saved check_out/3b_pano_raw.png, 3b_pano_photometric.png")
print("\nALL PASS" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)
