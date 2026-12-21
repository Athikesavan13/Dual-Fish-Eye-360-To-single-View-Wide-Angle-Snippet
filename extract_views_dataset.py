"""Extract the 6 IMU-aligned cube-face views of every frame of one or more recordings and save each recording as a monocular
(RGB + pose, NO depth) dataset in COLMAP text format.

    venv/bin/python extract_views_dataset.py ~/Downloads/areo_outside ~/Downloads/atrim_morning --out ~/Athi-26532/datasets
Options: --stride N (use every Nth stereo pair, default 1 = all), --max-frames N, --fov 90, --size 1600, --calib calib_lixel.json, --png.

Per recording  OUT/<name>/:   images/<t>_<face>.jpg   sparse/0/{cameras,images,points3D}.txt   frames.json
Recording layout expected: 01_ingest/images/index.csv (+ camera_left_main/, camera_right_main/), 01_ingest/calibration/extrinsic_*.yaml,
03_slam/trajectory.tum (t x y z qx qy qz qw; IMU/body -> world).
Front face looks along IMU +x, up face along IMU +z.  All 6 faces of a frame share one position (the IMU position; no lever arm).
COLMAP convention: images.txt holds world->camera (qw qx qy qz, t), camera axes X right, Y down, Z forward.  Resumable: finished frames are skipped."""
import os, sys, re, csv, json, time, argparse
import numpy as np, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
from stitching.pipeline import stitch_pair
from stitching.upright import to_upright
from stitching.views import make_views, render_view

# view-world (X right, Y down, Z fwd) -> IMU (x fwd, y left, z up)
P = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def read_ext(path):
    txt = open(path).read().split('calibrated')[0].split('transform:')[1]
    v = [float(x) for x in re.findall(r'-?\d+\.?\d*(?:e-?\d+)?', txt)]
    assert len(v) == 16, path
    return np.array(v).reshape(4, 4)


def imu_axes(rec):
    cal = f"{rec}/01_ingest/calibration"
    A = read_ext(f"{cal}/extrinsic_camera_lidar.yaml")[:3, :3] @ read_ext(f"{cal}/extrinsic_imu_lidar.yaml")[:3, :3]
    U, _, Vt = np.linalg.svd(A); A = U @ Vt
    return A[:, 0], A[:, 2]          # forward (IMU +x), up (IMU +z), in the lens-1 frame


def read_pairs(rec):
    L, R = [], []
    for r in csv.DictReader(open(f"{rec}/01_ingest/images/index.csv")):
        (L if r["camera"] == "camera_left_main" else R).append((float(r["t"]), r["file"]))
    assert len(L) == len(R), "left/right image counts differ"
    return [(l, r) for l, r in zip(L, R) if abs(l[0] - r[0]) < 1e-3]


def process(rec, out_root, rig, E, a):
    rec = os.path.abspath(os.path.expanduser(rec)); name = os.path.basename(rec.rstrip("/"))
    out = f"{out_root}/{name}"; os.makedirs(f"{out}/images", exist_ok=True); os.makedirs(f"{out}/sparse/0", exist_ok=True)
    fwd, up = imu_axes(rec)
    T = np.loadtxt(f"{rec}/03_slam/trajectory.tum"); pt = T[:, 0]; sl = Slerp(pt, Rot.from_quat(T[:, 4:8]))
    pairs = [p for p in read_pairs(rec) if pt[0] <= 0.5 * (p[0][0] + p[1][0]) <= pt[-1]][::a.stride]
    if a.max_frames: pairs = pairs[:a.max_frames]
    print(f"{name}: {len(pairs)} frames", flush=True)
    ext = "png" if a.png else "jpg"; params = [cv2.IMWRITE_JPEG_QUALITY, 95] if not a.png else []
    views = make_views("panorama", a.fov, a.size); frames = []; K = None
    fpath = f"{out}/frames.json"; done = {f["left"]: f for f in json.load(open(fpath))} if os.path.exists(fpath) else {}
    t0 = time.time()
    for i, (l, r) in enumerate(pairs):
        t = 0.5 * (l[0] + r[0]); tag = f"{l[0]:.6f}"
        if l[1] in done and all(os.path.exists(f"{out}/images/{tag}_{v['name']}.{ext}") for v in views):
            frames.append(done[l[1]]); continue
        i1, i2 = cv2.imread(f"{rec}/01_ingest/{l[1]}"), cv2.imread(f"{rec}/01_ingest/{r[1]}")
        if i1 is None or i2 is None: print("  unreadable pair, skipped:", l[1]); continue
        pano, _ = stitch_pair(i1, i2, rig, E)
        pan = to_upright(pano, up=up, forward=fwd, lens1_lon_deg=0.0)
        Rwi = sl([t])[0].as_matrix(); pos = [float(np.interp(t, pt, T[:, k])) for k in (1, 2, 3)]
        fr = dict(t=t, left=l[1], right=r[1], faces={})
        for v in views:
            im, _ = render_view(v, pan, rig, up=up, forward=fwd, lens1_lon_deg=0.0)
            fn = f"{tag}_{v['name']}.{ext}"; cv2.imwrite(f"{out}/images/{fn}", im, params)
            Rc2w = Rwi @ P @ v["R"]; Rw2c = Rc2w.T; tc = -Rw2c @ np.array(pos)
            qx, qy, qz, qw = Rot.from_matrix(Rw2c).as_quat()
            fr["faces"][fn] = dict(q_w2c_wxyz=[qw, qx, qy, qz], t_w2c=tc.tolist())
            K = {k: v["K"][k] for k in ("fx", "fy", "cx", "cy", "w", "h")}
        frames.append(fr)
        print(f"  [{i+1}/{len(pairs)}] {tag}  {(time.time()-t0)/(i+1):.1f}s/frame", flush=True)
        json.dump(frames, open(fpath, "w"))                    # resumable
    json.dump(frames, open(fpath, "w"), indent=1)
    if K is None:
        K = {k: views[0]["K"][k] for k in ("fx", "fy", "cx", "cy", "w", "h")}
    sp = f"{out}/sparse/0"
    open(f"{sp}/cameras.txt", "w").write(f"# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n1 PINHOLE {int(K['w'])} {int(K['h'])} {K['fx']} {K['fy']} {K['cx']} {K['cy']}\n")
    with open(f"{sp}/images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# (second line of each image: POINTS2D, empty: monocular, no depth, no features)\n")
        n = 0
        for fr in frames:
            for fn, p in fr["faces"].items():
                n += 1; f.write(f"{n} " + " ".join(f"{x:.9g}" for x in p["q_w2c_wxyz"] + p["t_w2c"]) + f" 1 {fn}\n\n")
    open(f"{sp}/points3D.txt", "w").write("# empty: no sparse points (run COLMAP point_triangulator on this model if the trainer needs them)\n")
    print(f"{name}: wrote {n} images to {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+"); ap.add_argument("--out", default=os.path.expanduser("~/Athi-26532/datasets"))
    ap.add_argument("--calib", default="calib_lixel.json"); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--size", type=int, default=1600); ap.add_argument("--png", action="store_true")
    a = ap.parse_args()
    rig = DualFisheye(a.calib); E = EquirectMaps(rig, 3600)
    for rec in a.recordings: process(rec, os.path.expanduser(a.out), rig, E, a)
