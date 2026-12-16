"""
Dual-fisheye stitching and view export (Lo et al., IEEE TIP 2022, Sec. III) - one command for the whole shot.

    python3 main.py LENS1.png LENS2.png OUT_DIR --calib calib.json
    python3 main.py LENS1.png LENS2.png OUT_DIR --colmap MODEL_DIR --images IMAGE_DIR      # calibrate first, from a COLMAP model

OUT_DIR gets
    calib.json                 the calibration used (written when --colmap is given)
    panorama.png               stitched upright 360 view: left half = lens 1, right half = lens 2, ceiling up      (stages 3a-3i)
    panorama_faces/            the 6 cube faces (front, right, back, left, up, down) of that panorama, + views.json  (stage 3j)
    fisheye_views/             perspective views cut straight from each raw fisheye: per lens one axis view + a ring of
                               --ring views tilted --tilt degrees (default 2 x 7 = 14), + views.json
    summary.json               what was run: features, warp, seam, valid fractions, timings
views.json holds K and R_c2w per view (OpenCV convention; rotations only - see stitching/views.py).

--calib is a calibration file (schema in calib.json).  --colmap calibrates the dev stand-in dataset (COLMAP model + the fisheye images, one folder per lens);
for your own camera give --calib with its calibration instead.  --up is world-up in the lens-1 frame (x right, y image-down, z axis): 0 1 0 for shots that are
upside down in the image (default), 0 -1 0 for an upright mounting.
"""
import argparse
import json
import os
import time

import cv2

from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
from stitching.pipeline import stitch_pair
from stitching.upright import to_upright
from stitching.views import make_views, render_view, export_views


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lens1"); ap.add_argument("lens2"); ap.add_argument("out_dir")
    g = ap.add_argument_group("calibration (one of)")
    g.add_argument("--calib", default="calib.json", help="existing calibration file (default calib.json)")
    g.add_argument("--colmap", metavar="MODEL_DIR", help="calibrate from this COLMAP model folder (cameras.bin, images.bin, points3D.bin)")
    g.add_argument("--images", metavar="IMAGE_DIR", help="with --colmap: folder with cam1/ and cam2/ fisheye PNGs (image-circle measurement)")
    g = ap.add_argument_group("panorama")
    g.add_argument("--width", type=int, default=3600, help="panorama width (height = width/2)")
    g.add_argument("--up", type=float, nargs=3, default=[0, 1, 0], metavar=("X", "Y", "Z"))
    g.add_argument("--lens1-lon", type=float, default=-90.0, help="longitude of the lens-1 axis in the picture: -90 = middle of the left half")
    g = ap.add_argument_group("views")
    g.add_argument("--fov", type=float, default=90.0); g.add_argument("--size", type=int, default=1600)
    g.add_argument("--tilt", type=float, default=45.0, help="tilt of the fisheye ring views away from each lens axis")
    g.add_argument("--ring", type=int, default=6, help="ring views per lens")
    g.add_argument("--no-faces", action="store_true"); g.add_argument("--no-fisheye", action="store_true")
    return ap.parse_args()


def main():
    a = parse()
    if a.colmap:
        if not a.images:
            raise SystemExit("--colmap needs --images (folder with cam1/ and cam2/ PNGs)")
        for d in (a.colmap, a.images):
            if not os.path.isdir(d):
                raise SystemExit(f"folder not found: {d}")
    elif not os.path.isfile(a.calib):
        raise SystemExit(f"calibration file not found: {a.calib}  (give --calib FILE, or --colmap MODEL_DIR --images IMAGE_DIR to calibrate)")
    os.makedirs(a.out_dir, exist_ok=True)
    img1, img2 = cv2.imread(a.lens1), cv2.imread(a.lens2)
    if img1 is None or img2 is None:
        raise SystemExit("cannot read an input image")
    T, summary = {}, {"inputs": [a.lens1, a.lens2]}
    t0 = time.time()

    # 1. calibration
    if a.colmap:
        from calibration.calibrate import calibrate_from_colmap
        calib = os.path.join(a.out_dir, "calib.json")
        calibrate_from_colmap(a.colmap, a.images, calib, verbose=False)
        T["calibration"] = time.time() - t0
        print(f"[1/4] calibrated from {a.colmap} -> {calib}  ({T['calibration']:.1f}s)")
    else:
        calib = a.calib
        print(f"[1/4] calibration: {calib}")
    rig = DualFisheye(calib)
    summary["calib"] = calib

    # 2. stitched panorama
    t = time.time()
    E = EquirectMaps(rig, a.width)
    pano, info = stitch_pair(img1, img2, rig, E)
    up = to_upright(pano, up=a.up, lens1_lon_deg=a.lens1_lon)
    path = os.path.join(a.out_dir, "panorama.png")
    cv2.imwrite(path, up)
    T["panorama"] = time.time() - t
    summary["panorama"] = dict(file="panorama.png", size=[up.shape[1], up.shape[0]], n_features=info["n_features"], warp=info["warp"], seam=info["seam"])
    print(f"[2/4] panorama {up.shape[1]}x{up.shape[0]} -> {path}  (features {info['n_features']}, warp {info['warp']}, seam {info['seam']}, {T['panorama']:.1f}s)")

    # 3. cube faces of the panorama
    if not a.no_faces:
        t = time.time()
        views = make_views("panorama", a.fov, a.size)
        res = [render_view(v, up, rig, up=a.up, lens1_lon_deg=a.lens1_lon) for v in views]
        export_views(os.path.join(a.out_dir, "panorama_faces"), views, [r[0] for r in res], [r[1] for r in res])
        T["faces"] = time.time() - t
        summary["panorama_faces"] = [v["name"] for v in views]
        print(f"[3/4] {len(views)} cube faces ({a.fov:.0f} deg, {a.size}px) -> {a.out_dir}/panorama_faces  ({T['faces']:.1f}s)")

    # 4. perspective views from the raw fisheyes, both cameras
    if not a.no_fisheye:
        t = time.time()
        views = make_views("fisheye", a.fov, a.size, a.tilt, a.ring)
        res = [render_view(v, img1 if v["lens"] == 1 else img2, rig, up=a.up) for v in views]
        meta = export_views(os.path.join(a.out_dir, "fisheye_views"), views, [r[0] for r in res], [r[1] for r in res])
        T["fisheye"] = time.time() - t
        vf = [r["valid_fraction"] for r in meta["views"]]
        summary["fisheye_views"] = dict(n=len(views), per_lens=len(views) // 2, min_valid_fraction=min(vf))
        print(f"[4/4] {len(views)} fisheye views ({len(views) // 2} per camera: axis + {a.ring} ring at {a.tilt:.0f} deg) -> {a.out_dir}/fisheye_views  "
              f"(valid {100 * min(vf):.1f}-100%, {T['fisheye']:.1f}s)")

    summary["timings_s"] = {k: round(v, 2) for k, v in T.items()}
    summary["total_s"] = round(time.time() - t0, 2)
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    print(f"done in {summary['total_s']:.0f}s -> {a.out_dir}")


if __name__ == "__main__":
    main()
