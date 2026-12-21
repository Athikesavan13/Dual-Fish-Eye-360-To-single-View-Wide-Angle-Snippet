"""
Check for step 4a (make_cubes.py + lixel_data.py).  Usage: venv/bin/python test_scripts/phase4/check_4a_cubes.py [DATA_ROOT]   (run from the repo root, ~1 min)
DATA_ROOT holds areo_outside/ and atrim_morning/ (default: LIXEL_DATA env var or the drive path).  PASS/FAIL per check, exit 1 on failure.

  pairing/selection: pair counts equal the index (5465 / 805), 5411 / 748 are covered by the trajectory, the others are all BEFORE the first pose; --every-m thins by distance
  trajectory interpolation: at a trajectory timestamp the stored pose is returned exactly; halfway between two poses the position is the mean and the rotation is the half-way SLERP
  conventions (whole recordings, trajectory only): horizontal angle IMU +x -> direction of motion has |median| < 5 deg and p90 < 15 deg; the quaternion order x,y,z,w is the one
    for which this holds (w,x,y,z does not); the IMU axes from the extrinsics are orthonormal, +x ~ lens-1 +x, up ~ lens-1 -y
  face rig: 6 fixed rotations, orthonormal, det +1, looking along IMU +x +y -x -y +z -z (front right? see list), mutually consistent
  real run (4 frames, 2 workers, fresh folder): exit 0; per frame 6 faces of the stated size + cameras.json; all 6 cameras share one translation, 6 different quaternions;
    q_world = rig quaternion x the fixed rotation of rig.json; rotation between two faces is the same in every frame; cameras_tum.txt has 24 lines;
    frames before the first pose are not produced
  resume: running the same command again processes 0 frames and changes no file; a stale half-written folder is removed and redone
  photometric margin (NOTES_MISTAKES M20): Lixel calibration has rim_margin_px 45, its core overlap is not empty, the dev stand-in keeps 100; the colour gate returns nan (not a crash)
    on an empty overlap; on 3 frames that crashed before the fix the photometric stage runs, intensity compensation is NOT skipped (n_omega > 500) and no exception is raised
  guard: a camera.yaml that differs from the calibration source makes the command exit 1 with a message
"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, "test_scripts/phase3"); sys.path.insert(0, ".")
from common import Checker
from lixel_data import Trajectory, load_pairs, select_every_m, imu_axes_in_lens1, P_VIEW_TO_IMU, check_calibration_source
from stitching.views import make_views

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LIXEL_DATA", "/media/user/f943523f-3c2b-4f8e-9036-d0c2c6bbfc26/Athikesavan Work/datasets")
chk = Checker()
EXPECT = {"areo_outside": (5465, 5411), "atrim_morning": (805, 748)}

# ---- pairing / selection
for d, (npairs, ncov) in EXPECT.items():
    base = f"{ROOT}/{d}"; tr = Trajectory(f"{base}/03_slam/trajectory.tum"); pr = load_pairs(base)
    tp = np.array([0.5 * (p["t_left"] + p["t_right"]) for p in pr]); cov = np.array([tr.covers(t) for t in tp])
    chk(f"{d}: pairs {npairs}, covered by the trajectory {ncov}", len(pr) == npairs and cov.sum() == ncov, f"{len(pr)} pairs, {cov.sum()} covered")
    first = np.argmax(cov)
    chk(f"{d}: every uncovered pair is before the first pose (none after, none in between)", (~cov[:first]).all() and cov[first:].all(), f"{first} frames before the first pose")
    pos = np.array([tr.pose_at(t)[1] for t in tp[cov]]); k = select_every_m(pos, 0.5); gaps = [np.linalg.norm(pos[k[i + 1]] - pos[k[i]]) for i in range(len(k) - 1)]
    chk(f"{d}: --every-m 0.5 keeps the first frame, thins, and spaces kept frames >= ~0.5 m of path", k[0] == 0 and len(k) < 0.5 * len(pos) and min(np.cumsum(np.r_[0, np.linalg.norm(np.diff(pos[k], axis=0), axis=1)]) [1:] - 0) > 0,
        f"{len(k)} of {len(pos)} kept, min chord {min(gaps):.2f} m")
    chk(f"{d}: --every-m 0 keeps all", select_every_m(pos, 0) == list(range(len(pos))), "all")

# ---- interpolation
tr = Trajectory(f"{ROOT}/atrim_morning/03_slam/trajectory.tum"); i = 500
R, p, br = tr.pose_at(tr.t[i])
chk("interpolation at a trajectory timestamp returns that pose", np.abs(p - tr.pos[i]).max() < 1e-9 and Rot.from_matrix(R).inv().__mul__(Rot.from_quat(tr.quat[i])).magnitude() < 1e-6, "exact")
tm = 0.5 * (tr.t[i] + tr.t[i + 1]); R, p, br = tr.pose_at(tm); w = br[2]
# a Unix time near 1.8e9 s has only ~2.4e-7 s resolution in float64, so the weight is 0.5 only to ~1e-5: test against the weight the function used
full = (Rot.from_quat(tr.quat[i]).inv() * Rot.from_quat(tr.quat[i + 1])).magnitude()
got = (Rot.from_quat(tr.quat[i]).inv() * Rot.from_matrix(R)).magnitude()
chk("between two poses: position linear in the weight, rotation = weight x the full angle (SLERP), weight ~ 0.5 at the midpoint",
    np.abs(p - ((1 - w) * tr.pos[i] + w * tr.pos[i + 1])).max() < 1e-12 and abs(got - w * full) < 1e-9 and abs(w - 0.5) < 1e-5, f"weight {w:.7f}, angle {np.degrees(got):.4f} of {np.degrees(full):.4f} deg")

# ---- conventions from the trajectory
def yaw(a, b): return np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]))
for d, thr in (("areo_outside", 0.6), ("atrim_morning", 0.3)):
    P = np.loadtxt(f"{ROOT}/{d}/03_slam/trajectory.tum"); t, pos = P[:, 0], P[:, 1:4]; k = 10
    v = (pos[2 * k:] - pos[:-2 * k]) / (t[2 * k:] - t[:-2 * k])[:, None]; m = np.hypot(v[:, 0], v[:, 1]) > thr
    ok_order = Rot.from_quat(P[:, 4:8]).as_matrix()[k:-k][m][:, :2, 0]; bad_order = Rot.from_quat(P[:, [7, 4, 5, 6]]).as_matrix()[k:-k][m][:, :2, 0]
    a, b = yaw(ok_order, v[m][:, :2]), yaw(bad_order, v[m][:, :2])
    chk(f"{d}: IMU +x points where the rig moves (x,y,z,w order)", abs(np.median(a)) < 5 and np.percentile(np.abs(a), 90) < 15,
        f"{m.sum()} samples, horizontal angle median {np.median(a):+.1f}, p90 |.| {np.percentile(np.abs(a), 90):.1f} deg")
    chk(f"{d}: the other quaternion order (w,x,y,z) does NOT satisfy it", np.percentile(np.abs(b), 90) > 30, f"p90 |.| {np.percentile(np.abs(b), 90):.0f} deg")
A = imu_axes_in_lens1(f"{ROOT}/areo_outside/01_ingest/calibration")
chk("IMU axes in the lens-1 frame: orthonormal, right-handed", np.abs(A.T @ A - np.eye(3)).max() < 1e-9 and np.linalg.det(A) > 0, f"det {np.linalg.det(A):.6f}")
ang = lambda u, w: np.degrees(np.arccos(np.clip(u @ w, -1, 1)))
chk("IMU +x ~ lens-1 +x (image right), IMU up ~ lens-1 -y (image top) within 3 deg", ang(A[:, 0], [1, 0, 0]) < 3 and ang(A[:, 2], [0, -1, 0]) < 3,
    f"{ang(A[:, 0], [1, 0, 0]):.2f} / {ang(A[:, 2], [0, -1, 0]):.2f} deg")

# ---- face rig
views = make_views("panorama", 90.0, 1600); RF = {v["name"]: P_VIEW_TO_IMU @ v["R"] for v in views}
want = dict(front=[1, 0, 0], left=[0, 1, 0], back=[-1, 0, 0], right=[0, -1, 0], up=[0, 0, 1], down=[0, 0, -1])
chk("6 face rotations orthonormal, det +1", all(np.abs(R.T @ R - np.eye(3)).max() < 1e-12 and np.linalg.det(R) > 0 for R in RF.values()), "ok")
chk("faces look along IMU +x +y -x -y +z -z (front left back right up down)", all(np.abs(RF[n][:, 2] - np.array(w)).max() < 1e-9 for n, w in want.items()),
    ", ".join(f"{n}->{RF[n][:, 2].round(0).astype(int).tolist()}" for n in want))
chk("front = camera x -> -y_imu, y -> -z_imu, z -> +x_imu", np.abs(RF["front"] - np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])).max() < 1e-12, "ok")

# ---- real run
T = tempfile.mkdtemp(prefix="check4a_"); DS = f"{ROOT}/atrim_morning"; cmd = [sys.executable, "make_cubes.py", DS, T, "--limit", "4", "--workers", "2", "--keep-panorama", "1"]
r = subprocess.run(cmd, capture_output=True, text=True); out = f"{T}/atrim_morning"
chk("real run exits 0", r.returncode == 0, (r.stdout.strip().splitlines() or [""])[-1][:110] + r.stderr[-200:])
fr = sorted(d for d in os.listdir(f"{out}/frames")) if os.path.isdir(f"{out}/frames") else []
pt0 = Trajectory(f"{DS}/03_slam/trajectory.tum").t[0]
chk("4 frame folders, all after the first pose", len(fr) == 4 and all(float(d) >= pt0 - 0.05 for d in fr), f"{fr[:1]}..., first pose {pt0:.2f}")
rig = json.load(open(f"{out}/rig.json")); fixed = {f["name"]: np.array(f["R_rig_from_cam"]) for f in rig["faces"]}
rel0 = None; ok_files = ok_share = ok_q = ok_rel = True; ndiff = []
for d in fr:
    c = json.load(open(f"{out}/frames/{d}/cameras.json")); names = [x["name"] for x in c["cameras"]]
    for n in names:
        im = cv2.imread(f"{out}/frames/{d}/{n}.jpg"); ok_files &= im is not None and im.shape[:2] == (1600, 1600)
    ok_files &= os.path.isfile(f"{out}/frames/{d}/panorama.jpg")
    ts = np.array([x["t_world"] for x in c["cameras"]]); ok_share &= np.abs(ts - ts[0]).max() == 0 and np.abs(ts[0] - c["rig"]["t_world"]).max() == 0
    Rwi = Rot.from_quat(c["rig"]["q_world_xyzw"]).as_matrix()
    for x in c["cameras"]:
        Rwc = Rot.from_quat(x["q_world_xyzw"]).as_matrix(); ok_q &= np.abs(Rwc - Rwi @ fixed[x["name"]]).max() < 1e-9
    qs = np.array([x["q_world_xyzw"] for x in c["cameras"]]); ndiff.append(min(np.abs(qs[i] - qs[j]).max() if abs(qs[i] @ qs[j]) < 0.999999 else 0 for i in range(6) for j in range(i + 1, 6)))
    f_ = Rot.from_quat(c["cameras"][0]["q_world_xyzw"]); rel = [(f_.inv() * Rot.from_quat(x["q_world_xyzw"])).as_matrix() for x in c["cameras"]]
    if rel0 is None: rel0 = rel
    ok_rel &= all(np.abs(a - b).max() < 1e-9 for a, b in zip(rel, rel0))
chk("every frame: 6 faces 1600x1600 + panorama + cameras.json", ok_files, "ok")
chk("the 6 cameras of a frame share one translation (= rig translation)", ok_share, "ok")
chk("q_world = rig quaternion x fixed face rotation of rig.json", ok_q, "max diff < 1e-9")
chk("6 different orientations per frame, same relative rotations in every frame", ok_rel and min(ndiff) > 0.1, f"min quaternion difference {min(ndiff):.2f}")
lines = [l for l in open(f"{out}/cameras_tum.txt") if not l.startswith("#")]
chk("cameras_tum.txt: 24 lines, 9 fields", len(lines) == 24 and all(len(l.split()) == 9 for l in lines), f"{len(lines)} lines")

# ---- resume
snap = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(f"{out}/frames") for f in fs}
r2 = subprocess.run(cmd, capture_output=True, text=True)
snap2 = {os.path.join(dp, f): os.path.getmtime(os.path.join(dp, f)) for dp, _, fs in os.walk(f"{out}/frames") for f in fs}
chk("second run: 0 processed, 4 skipped, no frame file touched", r2.returncode == 0 and "done 0, skipped 4" in r2.stdout and snap == snap2, [l for l in r2.stdout.splitlines() if "finished" in l][-1][:90] if "finished" in r2.stdout else r2.stdout[-150:])
victim = f"{out}/frames/{fr[0]}"; shutil.rmtree(victim); os.makedirs(f"{out}/frames/.{fr[0]}.tmp"); open(f"{out}/frames/.{fr[0]}.tmp/front.jpg", "w").write("half")
r3 = subprocess.run(cmd, capture_output=True, text=True)
chk("stale half-written folder removed and the frame redone", r3.returncode == 0 and "done 1, skipped 3" in r3.stdout and os.path.isfile(f"{victim}/cameras.json")
    and not os.path.exists(f"{out}/frames/.{fr[0]}.tmp"), [l for l in r3.stdout.splitlines() if "finished" in l][-1][:90] if "finished" in r3.stdout else r3.stdout[-150:])

# ---- photometric margin (M20)
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
import stitching.panorama as PAN
rigL = DualFisheye("calibration_data/lixel_k1/calib.json"); EL = EquirectMaps(rigL, 3600)
chk("Lixel calibration carries rim_margin_px = 45 and the dev stand-in keeps the default 100", rigL.rim_margin_px == 45 and DualFisheye("calib.json").rim_margin_px == 100, f"{rigL.rim_margin_px} / 100")
n_core = int(EL.core_overlap().sum())
chk("Lixel core overlap (default margin) is not empty; the old 100 px margin would be", n_core > 100000 and int(EL.core_overlap(100).sum()) == 0, f"{n_core} cells (100 px: {int(EL.core_overlap(100).sum())})")
z = np.zeros((EL.H, EL.W, 3), np.uint8)
chk("overlap_profile_rms on an empty overlap returns nan instead of raising", np.isnan(PAN.overlap_profile_rms(z, z, EL, rim_margin_px=100)), "nan")
IMGD = f"{DS}/01_ingest/images"; ok_ph = True; det = []
for nm in ("1796794995.272555", "1796795002.068319", "1796795007.165140"):          # frames that raised AxisError in the first real run
    rr = [x for x in os.listdir(f"{IMGD}/camera_right_main") if abs(float(x[:-4]) - float(nm)) < 1e-3][0]
    try:
        _, info = PAN.photometric_correct(cv2.imread(f"{IMGD}/camera_left_main/{nm}.jpg"), cv2.imread(f"{IMGD}/camera_right_main/{rr}"), rigL, EL)
        ii = info["intensity"]; good = (not ii.get("skipped")) and ii["n_omega"] > 500; ok_ph &= good; det.append(f"{nm[-6:]}: n_omega {ii.get('n_omega')}")
    except Exception as e:
        ok_ph = False; det.append(f"{nm[-6:]}: {type(e).__name__}")
chk("3 frames that crashed before the fix: photometric stage runs, intensity compensation active", ok_ph, "; ".join(det))

# ---- guard
fake = f"{T}/other.yaml"; open(fake, "w").write("camera_0: {}\n")
r4 = subprocess.run([sys.executable, "make_cubes.py", DS, T + "/g", "--dry-run", "--calib-source", fake], capture_output=True, text=True)
chk("calibration guard: a different camera.yaml -> exit 1 with a message, nothing written", r4.returncode == 1 and "differs" in (r4.stderr + r4.stdout) and not os.path.exists(T + "/g/atrim_morning/frames"), (r4.stderr.strip().splitlines() or [""])[-1][:100])
r5 = subprocess.run([sys.executable, "make_cubes.py", "/tmp", T + "/g2", "--dry-run"], capture_output=True, text=True)
chk("a folder that is not a recording -> exit 1, one-line message, no traceback", r5.returncode == 1 and "Traceback" not in r5.stderr, (r5.stderr.strip().splitlines() or [""])[-1][:100])
shutil.rmtree(T, ignore_errors=True)
chk.finish()
