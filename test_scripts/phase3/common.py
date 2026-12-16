"""Shared helpers for the stage-3 check scripts (run them from the repo root)."""
import glob, os, re, sys
import numpy as np, cv2
sys.path.insert(0, '.')
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps

IMG = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages"
CACHE = "check_out/cache"
os.makedirs(CACHE, exist_ok=True)


class Checker:
    def __init__(self):
        self.fails = []

    def __call__(self, name, ok, detail):
        ok = bool(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            self.fails.append(name)

    def finish(self):
        print("\nALL PASS" if not self.fails else f"\nFAILED: {self.fails}")
        sys.exit(1 if self.fails else 0)


def shot_ids(n):
    f1 = {int(re.search(r"_(\d+)_fisheye1", f).group(1)): f for f in glob.glob(f"{IMG}/cam1/*.png")}
    f2 = {int(re.search(r"_(\d+)_fisheye2", f).group(1)): f for f in glob.glob(f"{IMG}/cam2/*.png")}
    ids = sorted(set(f1) & set(f2))
    ids = ids[::max(1, len(ids) // n)][:n]
    return ids, f1, f2


def setup():
    rig = DualFisheye("calib.json")
    return rig, EquirectMaps(rig, 3600)


def photometric_pair(sid, rig, E):
    """(p1, p2): lens-1 panorama after the step-2 photometric correction and the lens-2 panorama, cached on disk (the step-2
    correction takes ~8 s per shot and is not what the stage-3 checks test)."""
    c1, c2 = f"{CACHE}/p1_{sid}.npy", f"{CACHE}/p2_{sid}.npy"
    if os.path.exists(c1) and os.path.exists(c2):
        return np.load(c1), np.load(c2)
    from stitching.panorama import photometric_correct
    _, f1, f2 = shot_ids(10 ** 6)
    a, b = cv2.imread(f1[sid]), cv2.imread(f2[sid])
    p1, _ = photometric_correct(a, b, rig, E)
    p2 = E.warp2(b)
    np.save(c1, p1); np.save(c2, p2)
    return p1, p2
