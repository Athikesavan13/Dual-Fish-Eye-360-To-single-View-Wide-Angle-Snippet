"""
Export perspective (pinhole) views of one dual-fisheye shot, e.g. as input for Gaussian-splat trainers (stage 3j).
    python3 export_views.py lens1.png lens2.png out_dir [--source fisheye|panorama|both] [--fov 90] [--size 1600]
                            [--tilt 45] [--ring 6] [--calib calib.json] [--up X Y Z]
  fisheye  : views cut straight from each raw fisheye (no stitching): per lens one view along its axis + a ring of --ring views tilted --tilt degrees.
  panorama : the six cube faces of the stitched upright panorama (these can cross the lens boundary).
Writes <out_dir>/<source>/*.png and <source>/views.json (K and R_c2w per view; rotations only - see stitching/views.py for the conventions).
"""
import argparse, os
import cv2
from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
from stitching.pipeline import stitch_pair
from stitching.upright import to_upright
from stitching.views import make_views, render_view, export_views


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lens1"); ap.add_argument("lens2"); ap.add_argument("out")
    ap.add_argument("--source", choices=["fisheye", "panorama", "both"], default="both")
    ap.add_argument("--fov", type=float, default=90.0); ap.add_argument("--size", type=int, default=1600)
    ap.add_argument("--tilt", type=float, default=45.0); ap.add_argument("--ring", type=int, default=6)
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--up", type=float, nargs=3, default=[0, 1, 0])
    a = ap.parse_args()
    rig = DualFisheye(a.calib)
    img1, img2 = cv2.imread(a.lens1), cv2.imread(a.lens2)
    if img1 is None or img2 is None:
        raise SystemExit("cannot read an input image")
    if a.source in ("fisheye", "both"):
        views = make_views("fisheye", a.fov, a.size, a.tilt, a.ring)
        res = [render_view(v, img1 if v["lens"] == 1 else img2, rig, up=a.up) for v in views]
        meta = export_views(os.path.join(a.out, "fisheye"), views, [r[0] for r in res], [r[1] for r in res])
        print(f"fisheye: {len(views)} views -> {a.out}/fisheye, valid fraction {min(r['valid_fraction'] for r in meta['views']):.3f}..1")
    if a.source in ("panorama", "both"):
        E = EquirectMaps(rig, 3600)
        pano, info = stitch_pair(img1, img2, rig, E)
        up = to_upright(pano, up=a.up)
        views = make_views("panorama", a.fov, a.size)
        res = [render_view(v, up, rig, up=a.up) for v in views]
        export_views(os.path.join(a.out, "panorama"), views, [r[0] for r in res], [r[1] for r in res])
        print(f"panorama: {len(views)} cube faces -> {a.out}/panorama")


if __name__ == "__main__":
    main()
