"""
COLMAP binary readers + per-lens observation builder.

ADAPTATION (not in the paper): the paper calibrates from a rotating-swivel
checkerboard sequence.  Here COLMAP's sparse 3D points and per-image poses
play the role of the board and its per-picture pose.  Caveat: COLMAP's poses
were estimated with its own OPENCV_FISHEYE model, so fitting against them is
partly circular; we filter to well-tracked, low-error points to limit that.
"""
import re
import struct
import numpy as np

_MODEL_NPARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [2*x*y + 2*w*z,     1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y,     2*y*z + 2*w*x,     1 - 2*x*x - 2*y*y]])


def read_cameras(path):
    cams = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid = struct.unpack("<Ii", f.read(8))
            w, h = struct.unpack("<QQ", f.read(16))
            k = _MODEL_NPARAMS[mid]
            params = struct.unpack(f"<{k}d", f.read(8 * k))
            cams[cid] = dict(model_id=mid, width=w, height=h, params=np.array(params))
    return cams


def read_images(path):
    """Returns {name: dict(camera_id, R, t, C, xy (N,2), p3d_id (N,))}."""
    ims = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                   # image_id
            q = struct.unpack("<4d", f.read(32))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cid = struct.unpack("<I", f.read(4))[0]
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            npt = struct.unpack("<Q", f.read(8))[0]
            raw = np.frombuffer(f.read(npt * 24),
                                dtype=np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")]))
            R = qvec2rotmat(q)
            ims[name.decode()] = dict(camera_id=cid, R=R, t=t, C=-R.T @ t,
                                      xy=np.stack([raw["x"], raw["y"]], 1),
                                      p3d_id=raw["id"].copy())
    return ims


def read_points3d(path):
    pts = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            f.read(3)
            err = struct.unpack("<d", f.read(8))[0]
            tl = struct.unpack("<Q", f.read(8))[0]
            f.seek(tl * 8, 1)
            pts[pid] = (np.array(xyz), err, tl)
    return pts


def shot_id(name):
    m = re.search(r"_(\d+)_fisheye(\d)", name)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def build_lens_observations(model_dir, camera_id, min_track=3, max_err=1.0):
    """
    Observations for one lens (COLMAP camera_id).
    Returns dict: Xc (N,3) points in CAMERA frame, uv (N,2) pixels, img (N,) image index,
                  names (list), plus per-image R, t, C.
    """
    ims = read_images(f"{model_dir}/images.bin")
    p3d = read_points3d(f"{model_dir}/points3D.bin")
    names = sorted(n for n, d in ims.items() if d["camera_id"] == camera_id)
    Xc, uv, idx = [], [], []
    for i, nm in enumerate(names):
        d = ims[nm]
        ok = d["p3d_id"] >= 0
        ids = d["p3d_id"][ok]
        xy = d["xy"][ok]
        keep = np.array([p3d[j][2] >= min_track and p3d[j][1] <= max_err for j in ids], bool)
        if not keep.any():
            continue
        X = np.stack([p3d[j][0] for j in ids[keep]])
        Xc.append(X @ d["R"].T + d["t"])
        uv.append(xy[keep])
        idx.append(np.full(keep.sum(), i))
    return dict(Xc=np.concatenate(Xc), uv=np.concatenate(uv), img=np.concatenate(idx),
                names=names,
                R=np.stack([ims[n]["R"] for n in names]),
                t=np.stack([ims[n]["t"] for n in names]),
                C=np.stack([ims[n]["C"] for n in names]))


def relative_rotation(model_dir, cam_a=1, cam_b=2):
    """
    ADAPTATION: lens-to-lens rotation from COLMAP poses of same-shot image pairs.
    Returns R_rel (3x3, maps camera-a rays to camera-b rays: x_b = R_rel x_a,
    translation/baseline ignored), per-pair angular deviations (deg), shot ids.
    """
    ims = read_images(f"{model_dir}/images.bin")
    pairs = {}
    for nm, d in ims.items():
        s, _ = shot_id(nm)
        if s is not None:
            pairs.setdefault(s, {})[d["camera_id"]] = d
    shots = sorted(s for s, v in pairs.items() if cam_a in v and cam_b in v)
    Rs = [pairs[s][cam_b]["R"] @ pairs[s][cam_a]["R"].T for s in shots]
    U, _, Vt = np.linalg.svd(sum(Rs))
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        U[:, -1] *= -1
        Rm = U @ Vt
    dev = [np.degrees(np.arccos(np.clip((np.trace(Rm.T @ r) - 1) / 2, -1, 1))) for r in Rs]
    return Rm, np.array(dev), shots, pairs
