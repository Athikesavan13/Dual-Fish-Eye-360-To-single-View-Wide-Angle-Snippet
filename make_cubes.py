"""
Batch conversion of a Lixel K1 recording into cube faces + camera poses, one folder per image pair (see LIXEL_K1_DATASETS.md).

    venv/bin/python make_cubes.py DATASET_DIR OUT_DIR [--workers 6] [--format jpg --quality 95] [--size 1600] [--every-m 0] [--limit N] [--dry-run]

For every left/right pair that the SLAM trajectory covers (frames before the first pose are skipped) it writes

    OUT_DIR/<dataset>/rig.json                      6 fixed face rotations (translation zero), intrinsics, panorama orientation (once per dataset)
    OUT_DIR/<dataset>/frames/<left timestamp>/      front right back left up down .jpg|.png   +  cameras.json (+ panorama.* for every --keep-panorama-th frame)
    OUT_DIR/<dataset>/cameras_tum.txt               one line per camera:  timestamp x y z qx qy qz qw image   (all 6 faces share x y z)
    OUT_DIR/<dataset>/convert.log, failed.txt       progress, and frames that raised an error (the run continues)

Poses: the rig pose is trajectory.tum (pose of the IMU frame in the local world) interpolated at the pair time (position linear, rotation SLERP).  The panorama is
oriented to the IMU frame (front face looks along IMU +x, ceiling = IMU +z), so each face's world orientation is  R_world_imu(t) @ R_rig_from_cam(face)  with a FIXED
R_rig_from_cam, and all 6 cameras of a pair share one translation.  --time-offset shifts the pose time (camera clock vs trajectory clock); --cam-offset adds the
IMU-to-camera lever arm (off by default: the rig sits at the IMU position).

Resumable: a frame folder is written under a temporary name and renamed when complete; existing folders are skipped, so run the same command again after an interruption.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")       # one thread per worker; parallelism comes from the worker processes
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
import traceback

import cv2
import numpy as np

from calibration.rig import DualFisheye
from lixel_data import (P_VIEW_TO_IMU, Trajectory, check_calibration_source, file_digest, imu_axes_in_lens1, load_pairs, quat_xyzw,
                        select_every_m)
from stitching.pipeline import stitch_pair
from stitching.projection import EquirectMaps
from stitching.upright import to_upright
from stitching.views import make_views, render_view

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CALIB = os.path.join(HERE, "calibration_data", "lixel_k1", "calib.json")
DEFAULT_SOURCE = os.path.join(HERE, "calibration_data", "lixel_k1", "camera.source.yaml")
FACE_ORDER = ["front", "right", "back", "left", "up", "down"]
LENS1_LON = 0.0        # panorama centre = front face (IMU +x)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="recording folder (contains 01_ingest/ and 03_slam/)")
    ap.add_argument("out", help="output root; a folder named like the dataset is created inside")
    ap.add_argument("--calib", default=DEFAULT_CALIB, help="Eq. 2 calibration json (default: calibration_data/lixel_k1/calib.json)")
    ap.add_argument("--calib-source", default=DEFAULT_SOURCE, help="camera.yaml the calibration was made from; the dataset's camera.yaml must be identical")
    ap.add_argument("--ignore-calib-mismatch", action="store_true", help="run even if the dataset's camera.yaml differs from --calib-source")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--width", type=int, default=3600, help="stitched panorama width")
    ap.add_argument("--size", type=int, default=1600, help="face size in pixels"); ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg"); ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--keep-panorama", type=int, default=300, help="also save the panorama for every N-th selected frame (0 = never, 1 = always)")
    ap.add_argument("--every-m", type=float, default=0.0, help="keep one frame per this many metres of travel (0 = every frame that has a pose)")
    ap.add_argument("--time-offset", type=float, default=0.0, help="seconds added to the pair time before looking up the pose (camera clock vs trajectory clock)")
    ap.add_argument("--cam-offset", type=float, nargs=3, metavar=("X", "Y", "Z"), default=None,
                    help="optional IMU->camera lever arm in the IMU frame, metres (default: none, rig at the IMU position)")
    ap.add_argument("--start", type=int, default=0, help="skip this many selected frames"); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="process at most this many frames (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="only count what would be done")
    ap.add_argument("--collect-only", action="store_true", help="only rebuild cameras_tum.txt from the existing frame folders")
    return ap.parse_args(argv)


# ------------------------------------------------------------------------------------------------------------------------ worker side
G = {}


def init_worker(a, up, fwd, traj_path):
    cv2.setNumThreads(1)
    rig = DualFisheye(a.calib)
    G.update(a=a, rig=rig, E=EquirectMaps(rig, a.width), up=up, fwd=fwd, traj=Trajectory(traj_path), views=make_views("panorama", a.fov, a.size))
    assert [v["name"] for v in G["views"]] == FACE_ORDER


def imwrite(path, img, a):
    ok = cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, a.quality] if a.format == "jpg" else [])
    if not ok:
        raise IOError(f"cannot write {path}")


def process(item):
    """item = (rank, pair dict, pose time).  -> (rank, name, status, seconds)"""
    rank, p, t_pose = item
    a, rig, E, up, fwd, traj = (G[k] for k in ("a", "rig", "E", "up", "fwd", "traj"))
    t0 = time.time()
    final = os.path.join(a.frames_dir, p["name"])
    if os.path.isfile(os.path.join(final, "cameras.json")):
        return rank, p["name"], "skipped", 0.0
    tmp = os.path.join(a.frames_dir, f".{p['name']}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        i1, i2 = cv2.imread(p["left"]), cv2.imread(p["right"])
        if i1 is None or i2 is None:
            raise IOError(f"cannot read {p['left']} or {p['right']}")
        pano, info = stitch_pair(i1, i2, rig, E)
        pan = to_upright(pano, up=up, forward=fwd, lens1_lon_deg=LENS1_LON)
        R_wi, pos, bracket = traj.pose_at(t_pose)
        if a.cam_offset is not None:
            pos = pos + R_wi @ np.asarray(a.cam_offset, float)
        cams = []
        for v in G["views"]:
            img, _ = render_view(v, pan, rig, up=up, forward=fwd, lens1_lon_deg=LENS1_LON)
            fn = f"{v['name']}.{a.format}"
            imwrite(os.path.join(tmp, fn), img, a)
            R_rig_cam = P_VIEW_TO_IMU @ v["R"]
            R_wc = R_wi @ R_rig_cam
            cams.append(dict(name=v["name"], file=fn, q_world_xyzw=quat_xyzw(R_wc), t_world=pos.tolist(), R_world_from_cam=R_wc.tolist()))
        if a.keep_panorama and rank % a.keep_panorama == 0:
            imwrite(os.path.join(tmp, f"panorama.{a.format}"), pan, a)
        rec = dict(frame=p["name"], timestamp=t_pose, pair_time_mean=0.5 * (p["t_left"] + p["t_right"]), time_offset=a.time_offset,
                   left=os.path.relpath(p["left"], a.dataset), right=os.path.relpath(p["right"], a.dataset),
                   pose_bracket=dict(t_before=bracket[0], t_after=bracket[1], weight=bracket[2]),
                   rig=dict(q_world_xyzw=quat_xyzw(R_wi), t_world=pos.tolist()), cameras=cams,
                   stitch=dict(n_features=info["n_features"], warp=info["warp"], seam=info["seam"]),
                   note="all 6 cameras share t_world; q_world = rig quaternion x the fixed face rotation (rig.json); K and conventions in rig.json")
        json.dump(rec, open(os.path.join(tmp, "cameras.json"), "w"), indent=1)
        os.rename(tmp, final)                       # complete folder appears at once
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        return rank, p["name"], "FAILED\n" + traceback.format_exc(), time.time() - t0
    return rank, p["name"], "done", time.time() - t0


# ------------------------------------------------------------------------------------------------------------------------ parent side
def write_rig(a, up, fwd, A):
    views = make_views("panorama", a.fov, a.size)
    K = views[0]["K"]
    rig = dict(
        convention="rig frame = IMU frame (x forward, y left, z up).  Camera: OpenCV (x right, y down, z viewing direction).  R_world_from_cam(face, t) = R_world_from_imu(t) @ R_rig_from_cam(face);"
                   " translation of every face = the rig translation (all faces share one centre).  Quaternions are x y z w.",
        K={k: K[k] for k in ("fx", "fy", "cx", "cy", "w", "h")}, fov_deg=a.fov,
        faces=[dict(name=v["name"], R_rig_from_cam=(P_VIEW_TO_IMU @ v["R"]).tolist(), t_rig_from_cam=[0.0, 0.0, 0.0],
                    looks_along_imu=(P_VIEW_TO_IMU @ v["R"][:, 2]).round(6).tolist()) for v in views],
        panorama_orientation=dict(up_in_lens1_frame=up.tolist(), forward_in_lens1_frame=fwd.tolist(), lens1_lon_deg=LENS1_LON, imu_axes_in_lens1=A.tolist()),
        calib=dict(file=os.path.relpath(a.calib, HERE) if a.calib.startswith(HERE) else a.calib, sha256=file_digest(a.calib)),
        options=dict(time_offset_s=a.time_offset, cam_offset_imu_m=a.cam_offset, size=a.size, format=a.format, quality=a.quality, width=a.width),
    )
    json.dump(rig, open(os.path.join(a.root, "rig.json"), "w"), indent=1)


def collect(a):
    """cameras_tum.txt from every complete frame folder (so it is right after resumed runs too)."""
    names = sorted(d for d in os.listdir(a.frames_dir) if os.path.isfile(os.path.join(a.frames_dir, d, "cameras.json")))
    n = 0
    with open(os.path.join(a.root, "cameras_tum.txt"), "w") as f:
        f.write("# timestamp x y z qx qy qz qw image   (pose of the camera in the trajectory's local world; the 6 faces of a frame share x y z)\n")
        for d in names:
            r = json.load(open(os.path.join(a.frames_dir, d, "cameras.json")))
            for c in r["cameras"]:
                t, q = c["t_world"], c["q_world_xyzw"]
                f.write(f"{r['timestamp']:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f} frames/{d}/{c['file']}\n")
                n += 1
    return len(names), n


def main(argv=None):
    a = parse(argv)
    a.dataset = os.path.abspath(a.dataset)
    for need in ("01_ingest/images/index.csv", "03_slam/trajectory.tum", "01_ingest/calibration/extrinsic_camera_lidar.yaml"):
        if not os.path.isfile(os.path.join(a.dataset, need)):
            raise SystemExit(f"not a recording folder (missing {need}): {a.dataset}")
    if not os.path.isfile(a.calib):
        raise SystemExit(f"calibration not found: {a.calib}")
    if not (a.ignore_calib_mismatch or check_calibration_source(a.dataset, a.calib_source)):
        raise SystemExit(f"{a.dataset}: camera.yaml differs from {a.calib_source}.  This calibration belongs to another camera; make a calib.json for this one "
                         f"(KB4_Lixel_to_Polynomial_Json.py) or pass --ignore-calib-mismatch.")
    name = os.path.basename(a.dataset.rstrip("/"))
    a.root = os.path.join(os.path.abspath(a.out), name); a.frames_dir = os.path.join(a.root, "frames")
    os.makedirs(a.frames_dir, exist_ok=True)

    traj_path = os.path.join(a.dataset, "03_slam", "trajectory.tum")
    traj = Trajectory(traj_path)
    pairs = load_pairs(a.dataset)
    t_pose = [0.5 * (p["t_left"] + p["t_right"]) + a.time_offset for p in pairs]
    has = [i for i, t in enumerate(t_pose) if traj.covers(t)]
    pos = np.array([traj.pose_at(t_pose[i])[1] for i in has])
    keep = [has[k] for k in select_every_m(pos, a.every_m)]
    sel = keep[a.start::max(a.stride, 1)]
    if a.limit:
        sel = sel[:a.limit]
    print(f"{name}: {len(pairs)} pairs, {len(has)} covered by the trajectory ({len(pairs) - len(has)} without a pose are skipped), "
          f"{len(keep)} after --every-m {a.every_m}, {len(sel)} selected", flush=True)
    if a.dry_run:
        return 0
    stale = [d for d in os.listdir(a.frames_dir) if d.startswith(".") and d.endswith(".tmp")]
    for d in stale:
        shutil.rmtree(os.path.join(a.frames_dir, d), ignore_errors=True)
    A = imu_axes_in_lens1(os.path.join(a.dataset, "01_ingest", "calibration"))
    fwd, up = A[:, 0], A[:, 2]
    write_rig(a, up, fwd, A)
    if a.collect_only:
        print("cameras_tum.txt: %d frames, %d cameras" % collect(a)); return 0

    todo = [(r, pairs[i], t_pose[i]) for r, i in enumerate(sel)]
    log = open(os.path.join(a.root, "convert.log"), "a")
    failed = open(os.path.join(a.root, "failed.txt"), "a")
    t0, n_done, n_skip, n_fail = time.time(), 0, 0, 0

    def report(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    report(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} start: {len(todo)} frames, {a.workers} workers, {a.format} q{a.quality} {a.size}px, time-offset {a.time_offset}s")
    initargs = (a, up, fwd, traj_path)
    if a.workers <= 1:
        init_worker(*initargs); it = map(process, todo); pool = None
    else:
        pool = mp.get_context("fork").Pool(a.workers, init_worker, initargs); it = pool.imap_unordered(process, todo, chunksize=1)
    try:
        for k, (rank, nm, status, sec) in enumerate(it, 1):
            if status == "done": n_done += 1
            elif status == "skipped": n_skip += 1
            else:
                n_fail += 1; failed.write(f"{nm}\n{status}\n"); failed.flush(); report(f"FAILED {nm}: {status.splitlines()[-1]}")
            if k % 20 == 0 or k == len(todo):
                el = time.time() - t0; rate = n_done / el if el > 0 and n_done else 0
                eta = (len(todo) - k) / rate / 60 if rate else float("nan")
                report(f"[{k}/{len(todo)}] done {n_done}, skipped {n_skip}, failed {n_fail}  |  {rate * 60:.1f} frames/min, ETA {eta:.0f} min")
    finally:
        if pool:
            pool.close(); pool.join()
    nf, nc = collect(a)
    report(f"finished in {(time.time() - t0) / 60:.1f} min: done {n_done}, skipped {n_skip}, failed {n_fail}; cameras_tum.txt has {nf} frames / {nc} cameras -> {a.root}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
