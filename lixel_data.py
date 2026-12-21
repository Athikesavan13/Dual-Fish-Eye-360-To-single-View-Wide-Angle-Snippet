"""
Lixel K1 recordings: left/right frame pairs, trajectory.tum poses, and the IMU-aligned cube rig.  (Used by make_cubes.py; see LIXEL_K1_DATASETS.md.)

Dataset folder layout used:  DATASET/01_ingest/images/{camera_left_main,camera_right_main}/*.jpg + index.csv,
                             DATASET/01_ingest/calibration/{camera.yaml, extrinsic_camera_lidar.yaml, extrinsic_imu_lidar.yaml},
                             DATASET/03_slam/trajectory.tum   (t x y z qx qy qz qw: pose of the body/IMU frame in a gravity-aligned local world)
"""
import csv
import hashlib
import os
import re

import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

# view-world (X right, Y down, Z forward = the "front" face; stitching/views.py) -> IMU frame (x forward, y left, z up)
P_VIEW_TO_IMU = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


# ---------------------------------------------------------------------------------------------------------------- calibration
def read_extrinsic(path):
    """4x4 matrix from a vendor yaml holding 'transform:' + 16 numbers (list or '- n' lines).  No yaml package needed."""
    txt = open(path).read().split("calibrated")[0].split("transform:")[1]
    v = [float(x) for x in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", txt)]
    if len(v) != 16:
        raise ValueError(f"{path}: expected 16 numbers after 'transform:', found {len(v)}")
    return np.array(v).reshape(4, 4)


def imu_axes_in_lens1(calib_dir):
    """Columns = IMU x (forward), y (left), z (up) expressed in the lens-1 (camera_0) frame, orthonormalised.
    Both vendor files are read in the SAME direction (X_target = T X_lidar):  X_cam = Rcl X_lidar,  X_imu = Ril X_lidar  =>  X_cam = Rcl Ril^T X_imu.
    (Which direction the files mean is not written in them; this reading gives an upright panorama and IMU +x = direction of motion, see LIXEL_K1_DATASETS.md.)"""
    Rcl = read_extrinsic(os.path.join(calib_dir, "extrinsic_camera_lidar.yaml"))[:3, :3]
    Ril = read_extrinsic(os.path.join(calib_dir, "extrinsic_imu_lidar.yaml"))[:3, :3]
    U, _, Vt = np.linalg.svd(Rcl @ Ril.T)
    return U @ Vt


def file_digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_calibration_source(dataset_dir, source_yaml):
    """True when the dataset's camera.yaml is byte-identical to the one the repo calibration was made from."""
    return file_digest(os.path.join(dataset_dir, "01_ingest", "calibration", "camera.yaml")) == file_digest(source_yaml)


# ---------------------------------------------------------------------------------------------------------------- frames
def load_pairs(dataset_dir, tol=1e-3):
    """Left/right pairs by position in index.csv (both cameras have the same number of frames in the same order).
    Returns [dict(name, t_left, t_right, left, right)] (file paths absolute).  Raises if the counts differ or a pair is more than `tol` seconds apart."""
    base = os.path.join(dataset_dir, "01_ingest")
    L, R = [], []
    for r in csv.DictReader(open(os.path.join(base, "images", "index.csv"))):
        {"camera_left_main": L, "camera_right_main": R}.get(r["camera"], []).append((float(r["t"]), r["file"]))
    if len(L) != len(R):
        raise ValueError(f"left has {len(L)} frames, right has {len(R)}")
    out = []
    for (tl, fl), (tr, fr) in zip(L, R):
        if abs(tl - tr) > tol:
            raise ValueError(f"pair {fl} / {fr} is {abs(tl - tr) * 1e3:.1f} ms apart (> {tol * 1e3:.0f} ms)")
        out.append(dict(name=fl.split("/")[-1].rsplit(".", 1)[0], t_left=tl, t_right=tr, left=os.path.join(base, fl), right=os.path.join(base, fr)))
    return out


# ---------------------------------------------------------------------------------------------------------------- trajectory
class Trajectory:
    """trajectory.tum: t x y z qx qy qz qw (TUM order; scalar part LAST).  Poses are those of the body/IMU frame in the local world."""

    def __init__(self, path):
        a = np.loadtxt(path)
        if a.ndim != 2 or a.shape[1] != 8:
            raise ValueError(f"{path}: expected 8 columns")
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError(f"{path}: timestamps not strictly increasing")
        self.t, self.pos, self.quat = a[:, 0], a[:, 1:4], a[:, 4:8]
        self._rot = Rot.from_quat(self.quat)
        self._slerp = Slerp(self.t, self._rot)

    def covers(self, t):
        return self.t[0] <= t <= self.t[-1]

    def pose_at(self, t):
        """-> (R_world_from_imu 3x3, position (3,), (t_before, t_after, weight)).  Position linear, rotation SLERP between the two bracketing poses."""
        if not self.covers(t):
            raise ValueError(f"time {t} outside the trajectory {self.t[0]}..{self.t[-1]}")
        i = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        t0, t1 = self.t[i - 1], self.t[i]
        w = (t - t0) / (t1 - t0)
        pos = (1 - w) * self.pos[i - 1] + w * self.pos[i]
        return self._slerp([t])[0].as_matrix(), pos, (float(t0), float(t1), float(w))


def select_every_m(positions, every_m):
    """Indices of the frames to keep: the first one, then each frame at least `every_m` metres (path length) after the last kept one.  every_m <= 0 keeps all."""
    n = len(positions)
    if every_m <= 0:
        return list(range(n))
    keep, last, run = [0], positions[0], 0.0
    for i in range(1, n):
        run += float(np.linalg.norm(positions[i] - positions[i - 1]))
        if run >= every_m:
            keep.append(i)
            run = 0.0
    return keep


def quat_xyzw(R):
    return Rot.from_matrix(R).as_quat().tolist()
