"""
Dual-fisheye image stitching (Lo et al., IEEE TIP 2022).  Usage:
    python main.py lens1.png lens2.png out.png [--calib calib.json] [--width 3600]
lens1 = the target lens (left half of the output), lens2 = the reference lens (right half); output is the upright 360 view.  calib.json is the schema written by
test_scripts/run_calibration.py (replace it by your camera's calibration).
"""
import argparse
import cv2

from calibration.rig import DualFisheye
from stitching.projection import EquirectMaps
from stitching.pipeline import stitch_pair
from stitching.upright import to_upright


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lens1"); ap.add_argument("lens2"); ap.add_argument("out")
    ap.add_argument("--calib", default="calib.json"); ap.add_argument("--width", type=int, default=3600)
    ap.add_argument("--up", type=float, nargs=3, default=[0, 1, 0], metavar=("X", "Y", "Z"),
                    help="world-up direction in the lens-1 frame (x right, y image-down, z axis). Default 0 1 0 = shots upside down in the image")
    ap.add_argument("--lens1-lon", type=float, default=-90.0, help="longitude (deg) where the lens-1 axis appears: -90 = middle of the LEFT half (default), 0 = centre of the picture")
    ap.add_argument("--working-layout", action="store_true", help="write the internal lens-axis-pole layout instead of the upright 360 view")
    a = ap.parse_args()
    rig = DualFisheye(a.calib)
    E = EquirectMaps(rig, a.width)
    img1, img2 = cv2.imread(a.lens1), cv2.imread(a.lens2)
    if img1 is None or img2 is None:
        raise SystemExit("cannot read an input image")
    pano, info = stitch_pair(img1, img2, rig, E)
    if not a.working_layout:
        pano = to_upright(pano, up=a.up, lens1_lon_deg=a.lens1_lon)
    cv2.imwrite(a.out, pano)
    print(f"wrote {a.out} ({pano.shape[1]}x{pano.shape[0]}); features {info['n_features']}, warp {info['warp']}, seam {info['seam']}; "
          + ", ".join(f"{k} {v:.1f}s" for k, v in info["time"].items()))


if __name__ == "__main__":
    main()
