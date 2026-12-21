"""
Diagnose / measure the vignetted-rim margin of a dual-fisheye calibration (NOTES_MISTAKES M20, README "Troubleshooting").
Usage (from the repo root):
    venv/bin/python test_scripts/phase4/measure_rim_margin.py CALIB.json LEFT_DIR RIGHT_DIR [n_frames=20]
LEFT_DIR / RIGHT_DIR hold the lens-1 / lens-2 images (jpg/png; frames are taken evenly from the sorted file lists).

It prints (1) whether the photometric overlap is EMPTY with the calibration's current rim_margin_px (empty => intensity compensation is silently skipped and the colour gate used to crash),
(2) the mean brightness of each lens by radius, with the radius where the rim starts to go dark, and (3) a suggested rim_margin_px to put in calib.json (key "rim_margin_px").
"""
import glob, os, sys
import numpy as np, cv2
sys.path.insert(0, ".")
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps

if len(sys.argv) < 4:
    sys.exit(__doc__)
calib, ld, rd = sys.argv[1:4]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
rig = DualFisheye(calib); E = EquirectMaps(rig, 3600)
cells = int(E.core_overlap().sum())
print(f"calibration rim_margin_px = {rig.rim_margin_px:g}; core overlap with it = {cells} cells", "  <-- EMPTY: photometric steps would be skipped (M20)" if cells < 100000 else "")
sug = []
for lens, folder, c, R in ((1, ld, rig.c1, rig.circle1), (2, rd, rig.c2, rig.circle2)):
    fs = sorted(glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png")))
    fs = fs[::max(len(fs) // n, 1)][:n]
    h, w = cv2.imread(fs[0], 0).shape; yy, xx = np.mgrid[0:h, 0:w]; r = np.hypot(xx - c[0], yy - c[1])
    edges = np.arange(0.6 * R, 1.2 * R, 20); prof = np.zeros(len(edges) - 1)
    masks = [(r >= edges[i]) & (r < edges[i + 1]) for i in range(len(edges) - 1)]
    for f in fs:
        g = cv2.imread(f, 0).astype(np.float32)
        prof += [g[m].mean() if m.any() else np.nan for m in masks]
    prof /= len(fs)
    ref = np.nanmedian(prof[(edges[:-1] >= 0.7 * R) & (edges[:-1] <= 0.9 * R)])
    drop = np.nonzero((prof < 0.8 * ref) & (edges[:-1] > 0.8 * R))[0]
    onset = edges[drop[0]] if len(drop) else R
    print(f"lens {lens}: {len(fs)} frames, calibrated edge R = {R:.0f} px; reference brightness {ref:.1f}; rim goes dark (< 80%) from r = {onset:.0f} px")
    print("   r:    " + " ".join(f"{e:5.0f}" for e in edges[:-1][edges[:-1] > 0.8 * R]))
    print("   mean: " + " ".join(f"{p:5.1f}" for p, e in zip(prof, edges[:-1]) if e > 0.8 * R))
    sug.append(max(R - onset, 0))
m = int(np.ceil((max(sug) + 30) / 5) * 5)
print(f"\nSuggested rim_margin_px = {m}  (largest distance from the calibrated edge to the dark rim, +30 px safety because the vignette roll-off starts 20-30 px before the brightness halves, rounded up to 5).")
print("Put it in calib.json as  \"rim_margin_px\": %d  (or re-run the converter with --rim-margin-px %d), then re-run this script: the core overlap must be well above 100000 cells." % (m, m))
