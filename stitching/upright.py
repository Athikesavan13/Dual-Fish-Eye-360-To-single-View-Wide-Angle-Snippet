"""
Stage 3i - final view: resample the stitched sphere into the STANDARD upright equirectangular layout.

Why (NOTES_MISTAKES M13): stages 3a-3h work in a layout whose poles are the two lens axes (that makes the overlap one clean
horizontal ring, which the mesh/seam code relies on).  That is an internal layout; it is not what a 360 viewer expects
(it shows each fisheye as a whole half of the picture, rotated).  Here the SAME sphere is re-sampled so that
    LEFT half  (column 1) = lens-1 hemisphere, its optical axis at x = W/4  (lon -90),
    RIGHT half (column 2) = lens-2 hemisphere, its optical axis at x = 3W/4 (lon +90),
    top row = world UP, bottom row = world DOWN,
    the two lens overlaps = vertical bands at the middle line (x = W/2) and at the left/right edges (they wrap).
(Rotating the 3a strip of a lens, whose axis is its top edge, by 90 degrees puts the axis at the middle of a half: this is that rotation, for the
whole sphere.)  lens1_lon_deg=0 gives the other variant: lens 1 at the centre of the picture, lens 2 split over both edges.
"up" is expressed in the lens-1 frame (x right, y DOWN in the image, z along the optical axis).  The MeetingRoom shots are
upside down in both lenses (ceiling at the image bottom), so up = +y = (0, 1, 0).  A camera mounted upright would use (0, -1, 0).
This is a property of how the camera is mounted, not something the paper models: ADAPTATION.
"""
import numpy as np
import cv2


def upright_basis(up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0)):
    """Orthonormal (f, r, u) in the lens-1 frame, right-handed with r = f x u (so the picture is not mirrored)."""
    u = np.asarray(up, float)
    f = np.asarray(forward, float)
    f = f - u * (f @ u / (u @ u))                      # make forward perpendicular to up
    u = u / np.linalg.norm(u)
    f = f / np.linalg.norm(f)
    return f, np.cross(f, u), u


def upright_maps(W, H, up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0), pad=2, lens1_lon_deg=-90.0):
    """cv2.remap maps (float32) from an upright W x H panorama into the working panorama (padded by `pad` rows top/bottom)."""
    f, r, u = upright_basis(up, forward)
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 2 * np.pi - np.radians(lens1_lon_deg)   # lon measured from the lens-1 axis; lens 1 sits at lens1_lon_deg
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi               # top row = +90 deg
    LON, LAT = np.meshgrid(lon, lat)
    d = (np.cos(LAT) * np.cos(LON))[..., None] * f + (np.cos(LAT) * np.sin(LON))[..., None] * r + np.sin(LAT)[..., None] * u
    theta = np.arccos(np.clip(d[..., 2], -1, 1))                 # working layout: theta from the lens-1 axis
    phi = np.mod(np.arctan2(d[..., 1], d[..., 0]), 2 * np.pi)
    mx = (phi / (2 * np.pi) * W - 0.5).astype(np.float32)
    my = (theta / np.pi * H - 0.5 + pad).astype(np.float32)
    return mx, my


def to_upright(pano, up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0), interp=cv2.INTER_CUBIC, lens1_lon_deg=-90.0):
    """Working-layout panorama (H x W x 3, W = 2H) -> upright standard equirectangular panorama of the same size."""
    H, W = pano.shape[:2]
    pad = 2
    p = np.concatenate([np.repeat(pano[:1], pad, 0), pano, np.repeat(pano[-1:], pad, 0)], 0)
    mx, my = upright_maps(W, H, up, forward, pad, lens1_lon_deg)
    out = cv2.remap(p, mx, my, interp, borderMode=cv2.BORDER_WRAP)
    return np.clip(out, 0, 255).astype(pano.dtype) if pano.dtype == np.uint8 else out
