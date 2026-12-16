"""
Check for stage 3k (the one-command main.py).  Usage: python3 test_scripts/phase3/check_3k_main.py
PASS/FAIL per check, exit code 1 on failure.  Runs the real command line (fresh output folders, deleted first so a stale result cannot pass).

  run A  --calib calib.json : exit 0; panorama.png 3600x1800 equal to to_upright(stitch_pair); 6 cube faces + views.json; 14 fisheye views = 7 per camera
         (axis + 6 ring); both rings tilted 45 deg from THEIR lens axis (lens 1 = +Z, lens 2 = -Z) and 60 deg apart; every view is the same image as the library
         call would give (max diff 0); every view 1600x1600 and valid; summary.json agrees with the files
  run B  --colmap ... --images ... : calibrates, writes a calib.json equal to the committed one to within 1e-3 (byte-identical only with the original library versions), same panorama (<= 1 grey level)
  run C  options: --fov 80 --size 800 --ring 4 --tilt 30 --no-faces: 2 x 5 views, tilt 30, no faces folder
  run D  errors: unreadable image, --colmap without --images, missing calibration file -> non-zero exit and a readable message (no traceback)
"""
import sys, os, json, shutil, subprocess, time
import numpy as np, cv2
sys.path.insert(0, 'test_scripts/phase3')
from common import *
from stitching.upright import to_upright
from stitching.pipeline import stitch_pair
from stitching.views import make_views, render_view

chk = Checker()
rig, E = setup()
ids, F1, F2 = shot_ids(12)
sid = ids[5]
f1, f2 = F1[sid], F2[sid]
MODEL = os.path.join(os.path.dirname(IMG), "model")
OUT = "check_out/3k"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)

def run(args):
    t = time.time()
    r = subprocess.run([sys.executable, "main.py"] + args, capture_output=True, text=True)
    return r, time.time() - t

# ---- run A ---------------------------------------------------------------------------------------------------------------------------------------
A = f"{OUT}/A"
r, dt = run([f1, f2, A, "--calib", "calib.json"])
chk("A: exit 0 and prints the four steps", r.returncode == 0 and all(f"[{i}/4]" in r.stdout for i in range(1, 5)), f"{dt:.0f}s; last line: {(r.stdout.strip().splitlines() or [r.stderr[-150:]])[-1]}")
pan = cv2.imread(f"{A}/panorama.png")
raw1, raw2 = cv2.imread(f1), cv2.imread(f2)
ref, info = stitch_pair(raw1, raw2, rig, E)
refu = to_upright(ref)
chk("A: panorama.png is 3600x1800 and equals to_upright(stitch_pair(...))", pan is not None and pan.shape == (1800, 3600, 3) and np.array_equal(pan, refu),
    f"shape {None if pan is None else pan.shape}, max diff {None if pan is None else int(np.abs(pan.astype(int) - refu).max())}")
faces = sorted(os.listdir(f"{A}/panorama_faces"))
chk("A: the 6 cube faces + views.json", faces == sorted(["back.png", "down.png", "front.png", "left.png", "right.png", "up.png", "views.json"]), str(faces))
fv = sorted(os.listdir(f"{A}/fisheye_views"))
want = sorted([f"l{l}_axis.png" for l in (1, 2)] + [f"l{l}_ring{k}.png" for l in (1, 2) for k in range(6)] + ["views.json"])
chk("A: fisheye views = 7 per camera (axis + 6 ring), both cameras, + views.json", fv == want, f"{len(fv) - 1} images")

J = json.load(open(f"{A}/fisheye_views/views.json"))["views"]
byname = {v["file"][:-4]: v for v in J}
ok = True; det = []
for lens, axis in ((1, np.array([0, 0, 1.0])), (2, np.array([0, 0, -1.0]))):
    za = np.array(byname[f"l{lens}_axis"]["R_c2w"])[:, 2]
    ok &= np.allclose(za, axis, atol=1e-9)
    zs = [np.array(byname[f"l{lens}_ring{k}"]["R_c2w"])[:, 2] for k in range(6)]
    tilts = [np.degrees(np.arccos(np.clip(z @ axis, -1, 1))) for z in zs]
    perp = [z - (z @ axis) * axis for z in zs]
    az = [np.degrees(np.arccos(np.clip(perp[k] @ perp[(k + 1) % 6] / np.linalg.norm(perp[k]) / np.linalg.norm(perp[(k + 1) % 6]), -1, 1))) for k in range(6)]
    ok &= np.allclose(tilts, 45, atol=1e-6) and np.allclose(az, 60, atol=1e-6)
    det.append(f"lens {lens}: axis view {np.round(za, 3)}, ring tilt {np.round(tilts[0], 2)} deg, step {np.round(az[0], 1)} deg")
chk("A: lens-1 views look along +Z, lens-2 views along -Z; each ring is tilted 45 deg from ITS axis, views 60 deg apart", ok, "; ".join(det))

vf = [v["valid_fraction"] for v in J]; sizes = {(v["K"]["w"], v["K"]["h"]) for v in J}
imgs_ok = all(cv2.imread(f"{A}/fisheye_views/{v['file']}").shape[:2] == (1600, 1600) for v in J)
chk("A: every fisheye view is 1600x1600 and fully valid", imgs_ok and min(vf) > 0.999, f"min valid fraction {min(vf):.4f}")
mx = 0
for v in make_views("fisheye", 90.0, 1600, 45.0, 6):
    im, _ = render_view(v, raw1 if v["lens"] == 1 else raw2, rig)
    mx = max(mx, int(np.abs(im.astype(int) - cv2.imread(f"{A}/fisheye_views/{v['name']}.png")).max()))
chk("A: the 14 exported fisheye views equal the library render (max diff)", mx == 0, f"max diff {mx}")
mx = 0
for v in make_views("panorama", 90.0, 1600):
    im, _ = render_view(v, refu, rig)
    mx = max(mx, int(np.abs(im.astype(int) - cv2.imread(f"{A}/panorama_faces/{v['name']}.png")).max()))
chk("A: the 6 exported faces equal the library render of that panorama (max diff)", mx == 0, f"max diff {mx}")
S = json.load(open(f"{A}/summary.json"))
chk("A: summary.json agrees with the files", S["fisheye_views"]["n"] == 14 and S["fisheye_views"]["per_lens"] == 7 and len(S["panorama_faces"]) == 6 and S["panorama"]["n_features"] == info["n_features"],
    f"features {S['panorama']['n_features']} (library {info['n_features']}), total {S['total_s']}s")

# ---- run B: calibrate from COLMAP --------------------------------------------------------------------------------------------------------------
B = f"{OUT}/B"
r, dt = run([f1, f2, B, "--colmap", MODEL, "--images", IMG, "--no-faces", "--no-fisheye"])
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, p + k + ".")
        else:
            yield p + k, v
ok_cal, worst = False, None
if os.path.exists(f"{B}/calib.json"):
    ca, cb = dict(flat(json.load(open(f"{B}/calib.json")))), dict(flat(json.load(open("calib.json"))))
    ok_cal = set(ca) == set(cb) and all(ca[k] == cb[k] for k in cb if isinstance(cb[k], str))
    worst = max(float(np.max(np.abs(np.array(ca[k], float) - np.array(cb[k], float)))) for k in cb if not isinstance(cb[k], str)) if ok_cal else None
same = os.path.exists(f"{B}/calib.json") and open(f"{B}/calib.json").read() == open("calib.json").read()
# Numerical agreement, not byte identity: byte-identical holds with the library versions the file was made with (numpy 1.21 / scipy 1.8 / OpenCV 4.5), a fresh
# `pip install` (numpy 2 / scipy 1.15) gives float-level differences (~2e-6, measured).  1e-3 is 3 orders above that and far below anything that changes an image.
chk("B: --colmap calibrates and writes the committed calibration (same keys, all numbers within 1e-3)", r.returncode == 0 and ok_cal and worst is not None and worst < 1e-3,
    f"{dt:.0f}s, max abs diff {worst}, byte-identical: {same}")
pb = cv2.imread(f"{B}/panorama.png")
dB = np.abs(pb.astype(int) - pan.astype(int)) if pb is not None and pb.shape == pan.shape else None
chk("B: the panorama from the freshly calibrated run equals run A's (max 1 grey level, < 0.1% of pixels differ)", dB is not None and dB.max() <= 1 and (dB > 0).mean() < 1e-3,
    "" if dB is None else f"max diff {dB.max()}, fraction differing {(dB > 0).mean():.2e}")

# ---- run C: options ---------------------------------------------------------------------------------------------------------------------------------
C = f"{OUT}/C"
r, dt = run([f1, f2, C, "--calib", "calib.json", "--fov", "80", "--size", "800", "--ring", "4", "--tilt", "30", "--no-faces"])
JC = json.load(open(f"{C}/fisheye_views/views.json"))["views"] if os.path.exists(f"{C}/fisheye_views/views.json") else []
tl = [np.degrees(np.arccos(np.clip(np.array(v["R_c2w"])[:, 2] @ np.array([0, 0, 1.0 if v["lens"] == 1 else -1.0]), -1, 1))) for v in JC if "ring" in v["file"]]
chk("C: --fov 80 --size 800 --ring 4 --tilt 30 --no-faces gives 2 x 5 views of 800 px, tilt 30 deg, no faces folder",
    r.returncode == 0 and len(JC) == 10 and not os.path.exists(f"{C}/panorama_faces") and all(v["K"]["w"] == 800 for v in JC) and np.allclose(tl, 30, atol=1e-6),
    f"{len(JC)} views, tilts {np.round(sorted(set(np.round(tl, 3))), 3)}")
fx = JC[0]["K"]["fx"] if JC else 0
chk("C: the focal length follows the field of view (400 / tan 40 deg)", abs(fx - 400 / np.tan(np.radians(40))) < 1e-6, f"fx {fx:.3f}")

# ---- run D: errors -----------------------------------------------------------------------------------------------------------------------------------
def bad(args, what):
    r, _ = run(args)
    msg = (r.stderr.strip().splitlines() or [""])[-1]
    chk(f"D: {what} -> non-zero exit and a readable message, no traceback", r.returncode != 0 and "Traceback" not in r.stderr and len(msg) > 5, f"exit {r.returncode}: {msg[:110]}")
bad(["nonexistent.png", f2, f"{OUT}/D1"], "unreadable image")
bad([f1, f2, f"{OUT}/D2", "--colmap", MODEL], "--colmap without --images")
bad([f1, f2, f"{OUT}/D3", "--calib", "no_such_calib.json"], "missing calibration file")
chk.finish()
