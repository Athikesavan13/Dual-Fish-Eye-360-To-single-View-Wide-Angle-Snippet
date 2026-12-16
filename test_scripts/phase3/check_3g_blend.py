"""
Check for stage 3g (multiband blending).  Usage: python test_scripts/phase3/check_3g_blend.py [n_shots]
PASS/FAIL per check, exit code 1 on failure.  Saves check_out/3g_*.png.
"""
import sys
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.blending import multiband_blend, fill_invalid, _lap_pyr, _gauss_pyr

n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
chk = Checker()
rng = np.random.default_rng(0)

print("== A. synthetic ==")
H, W = 240, 512
A = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 3)
B = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3)).astype(np.uint8), (0, 0), 3)
seam = (120 + 25 * np.sin(np.arange(W) / W * 2 * np.pi * 2)).astype(int)
mask = (np.arange(H)[:, None] <= seam[None, :]).astype(np.uint8)
a32 = A.astype(np.float32)
lap = _lap_pyr(a32, 4)
rec = lap[-1]
for i in range(3, -1, -1):
    rec = cv2.pyrUp(rec, dstsize=(lap[i].shape[1], lap[i].shape[0])) + lap[i]
chk("Laplacian pyramid collapses back to the image (perfect reconstruction)", np.abs(rec - a32).max() < 1e-3, f"max error {np.abs(rec-a32).max():.1e}")
chk("mask = all ones returns A, all zeros returns B", np.abs(multiband_blend(A, B, np.ones((H, W), np.uint8)).astype(int) - A).max() <= 1 and
    np.abs(multiband_blend(A, B, np.zeros((H, W), np.uint8)).astype(int) - B).max() <= 1, "within 1 level")
chk("identical inputs give the same image (partition of unity, any seam)", np.abs(multiband_blend(A, A, mask).astype(int) - A).max() <= 1, f"max diff {np.abs(multiband_blend(A,A,mask).astype(int)-A).max()}")
out = multiband_blend(A, B, mask, levels=5)
d = 3 * 32
far = np.ones((H, W), bool)
for x in range(W):
    far[max(0, seam[x] - d):seam[x] + d + 1, x] = False
src = np.where(mask[..., None] > 0, A, B)
chk("far from the seam (> 96 px) the output is exactly the selected source image", np.abs(out.astype(int) - src)[far].max() <= 1, f"max diff {np.abs(out.astype(int)-src)[far].max()} over {far.sum()} px")
# the seam crosses the longitude wrap: rolling inputs and mask by half a turn must roll the output (shift equivariance)
sh = W // 2 + 37
o2 = multiband_blend(np.roll(A, sh, 1), np.roll(B, sh, 1), np.roll(mask, sh, 1), levels=5)
chk("longitude wrap: blending is equivariant to a circular shift of the panorama (seam across the edge)", np.abs(np.roll(out, sh, 1).astype(int) - o2).max() <= 1,
    f"max diff {np.abs(np.roll(out, sh, 1).astype(int) - o2).max()}")
# smooth transition between two flat levels: no ringing, width ~ 2^levels
Af, Bf = np.full((H, W, 3), 60, np.uint8), np.full((H, W, 3), 200, np.uint8)
mf = (np.arange(H)[:, None] <= 120).astype(np.uint8) * np.ones((1, W), np.uint8)
for L in (1, 3, 5):
    prof = multiband_blend(Af, Bf, mf, levels=L)[:, W // 2, 0].astype(int)
    width = int(((prof > 70) & (prof < 190)).sum())
    ring = max(prof.max() - 200, 60 - prof.min())
    print(f"   levels {L}: transition width {width:3d} px (10-90%), overshoot {ring} levels")
    if L == 5:
        chk("flat 60 -> 200 step: smooth transition of about 2^levels px and no ringing (> 2 levels)", 16 <= width <= 96 and ring <= 2, f"width {width} px, overshoot {ring}")
# fill_invalid = nearest valid pixel (brute force on a small image)
sm = rng.integers(0, 255, (40, 60, 3)).astype(np.uint8); vm = rng.random((40, 60)) > 0.7
fi = fill_invalid(sm, vm)
vy, vx = np.nonzero(vm); ok = True
for (y, x) in zip(*np.nonzero(~vm)):
    dd = (vy - y) ** 2 + (vx - x) ** 2
    ok &= (dd[(fi[y, x] == sm[vy, vx]).all(1)].min() if (fi[y, x] == sm[vy, vx]).all(1).any() else 1e9) <= dd.min() + 1e-9
chk("fill_invalid copies the nearest valid pixel", ok and (fi[vm] == sm[vm]).all(), "brute-force comparison on 40x60")

# black bleed: seam 20 px from an invalid (black) area of A; without the fill the black leaks into the low bands
Hh, Wh = 240, 512
Ag = np.full((Hh, Wh, 3), 150, np.uint8); Bg = np.full((Hh, Wh, 3), 150, np.uint8)
va = np.ones((Hh, Wh), bool); va[140:, :] = False; Ag[~va] = 0
mg = (np.arange(Hh)[:, None] <= 120).astype(np.uint8) * np.ones((1, Wh), np.uint8)
leak = lambda o: int(np.abs(o.astype(int) - 150).max())
l_no, l_fill = leak(multiband_blend(Ag, Bg, mg, levels=5)), leak(multiband_blend(fill_invalid(Ag, va), Bg, mg, levels=5))
chk("synthetic: black outside the lens image leaks into the blend without the fill, not with it (ADAPTATION justified; small effect)", l_no >= 5 and l_fill <= 1,
    f"max deviation from the true 150: without fill {l_no} levels, with fill {l_fill} (seam 20 px from the black area)")

print("\n== B. real pairs ==")
rig, E = setup()
ids, _, _ = shot_ids(n)
print(" shot | seam jump hard mask / multiband (gray) | natural jump A / B | outside [min-12, max+12] of the inputs | dark bleed px: no fill / fill | levels sweep jump (1,3,5,7)")
R = []
for k, sid in enumerate(ids):
    w = warped_pair(sid, rig, E)
    ph, vh, p2, mask, seam = w["ph"], w["vh"], w["p2"], w["mask"], w["seam"]
    Af, Bf = fill_invalid(ph, vh), fill_invalid(p2, E.valid2)
    hard = np.where(mask[..., None] > 0, Af, Bf)
    mb = multiband_blend(Af, Bf, mask, levels=5)
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cols = np.arange(E.W)
    jump = lambda im: float(np.abs(gray(im)[np.clip(seam + 2, 0, E.H - 1), cols] - gray(im)[np.clip(seam - 2, 0, E.H - 1), cols]).mean())
    j_hard, j_mb, nA, nB = jump(hard), jump(mb), jump(Af), jump(Bf)
    # sanity band: blended value must stay within the range of the inputs (a convex-ish combination), black bleed would break it
    lo_, hi_ = np.minimum(Af, Bf).astype(int) - 12, np.maximum(Af, Bf).astype(int) + 12
    band = np.zeros((E.H, E.W), bool)
    for x in range(E.W):
        band[max(0, seam[x] - 100):seam[x] + 101, x] = True
    outside = ((mb.astype(int) < lo_) | (mb.astype(int) > hi_)).any(2)[band].mean()
    mb_nofill = multiband_blend(ph, p2, mask, levels=5)
    dark = lambda im: int(((gray(im) < 0.5 * np.minimum(gray(Af), gray(Bf)) - 3) & band).sum())
    jl = [float(np.mean([jump(multiband_blend(Af, Bf, mask, levels=L))])) for L in (1, 3, 5, 7)]
    R.append((j_hard, j_mb, nA, nB, outside, dark(mb_nofill), dark(mb)))
    print(f" {sid:4d} | {j_hard:6.2f} / {j_mb:6.2f}                    | {nA:5.2f} / {nB:5.2f}        | {outside*100:6.3f}%                          | {dark(mb_nofill):6d} / {dark(mb):6d}          | {np.round(jl,2).tolist()}")
    if k == 0:
        x0, x1 = 600, 1800; y0_, y1_ = int(seam.min()) - 150, int(seam.max()) + 150
        cv2.imwrite("check_out/3g_hard.png", hard[y0_:y1_, x0:x1]); cv2.imwrite("check_out/3g_multiband.png", mb[y0_:y1_, x0:x1])
        cv2.imwrite("check_out/3g_full.png", cv2.resize(mb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
R = np.array(R)
chk("multiband lowers the visible seam step versus a hard mask in every shot", (R[:, 1] < R[:, 0]).all(), f"mean jump {R[:,0].mean():.2f} -> {R[:,1].mean():.2f} gray levels")
chk("the remaining step is no larger than the natural gradient of the images at the seam (x1.3)", (R[:, 1] <= 1.3 * np.maximum(R[:, 2], R[:, 3])).all(),
    f"blended {R[:,1].mean():.2f} vs natural {np.maximum(R[:,2],R[:,3]).mean():.2f}")
chk("blended values stay within the inputs' range (no ringing / dark bleed): < 0.5% of band pixels outside [min - 12, max + 12]", (R[:, 4] < 0.005).all(), f"worst {R[:,4].max()*100:.3f}%")
chk("on real pairs the fill never increases dark bleed (no benefit measurable here: the seam is 30 px from the lens edge)", (R[:, 6] <= R[:, 5]).all(), f"dark-bleed pixels without / with fill: {R[:,5].sum():.0f} / {R[:,6].sum():.0f}")
print("saved check_out/3g_hard.png, 3g_multiband.png (seam region crop), 3g_full.png")
chk.finish()
