"""
Stage 3a - equirectangular projection of both lenses onto ONE panorama grid (paper Sec. III-C, Fig. 5).

Grid: width W = 2H.  Column x <-> longitude phi = (x + 0.5)/W * 2*pi, row y <-> polar angle theta = (y + 0.5)/H * pi.
Top edge = north pole = lens-1 optical axis, bottom edge = south pole = lens-2 optical axis, the overlap lies
across the equator (paper: "the overlap region ... is located across the equator").
Global frame = lens-1 frame (calibration/rig.py); lens 2 is reached through R_rel.

EquirectMaps precomputes, once per calibration, the source pixel of every panorama cell in each lens and the
validity masks.  Resampling a photo is then a single cv2.remap.
"""
import numpy as np
import cv2

from calibration.fisheye_model import theta_phi_to_ray


class EquirectMaps:
    def __init__(self, rig, width=3600, margin_px=8, row_margin_deg=3.0):
        assert width % 2 == 0
        self.rig, self.W, self.H = rig, width, width // 2
        W, H = self.W, self.H
        self.theta = (np.arange(H) + 0.5) / H * np.pi              # (H,)
        self.phi = (np.arange(W) + 0.5) / W * 2 * np.pi            # (W,)
        self.px1 = np.full((H, W, 2), -1, np.float32)
        self.px2 = np.full((H, W, 2), -1, np.float32)
        m = np.radians(row_margin_deg)
        rows1 = np.nonzero(self.theta <= rig.theta_max1 + m)[0]                    # lens-1 can see these rows
        rows2 = np.nonzero(self.theta >= np.pi - rig.theta_max2 - m)[0]            # lens-2 can see these rows
        self._fill(self.px1, rows1, rig.sphere_to_px1)
        self._fill(self.px2, rows2, rig.sphere_to_px2)
        self.valid1 = self._valid(self.px1, rig.c1, rig.circle1, margin_px)
        self.valid2 = self._valid(self.px2, rig.c2, rig.circle2, margin_px)
        self.overlap = self.valid1 & self.valid2
        self.covered = self.valid1 | self.valid2

    def _fill(self, out, rows, project):
        if len(rows) == 0:
            return
        TH, PH = np.meshgrid(self.theta[rows], self.phi, indexing="ij")
        D = theta_phi_to_ray(TH, PH).reshape(-1, 3)
        out[rows] = project(D).reshape(len(rows), self.W, 2).astype(np.float32)

    def _valid(self, px, c, R, margin):
        r = np.hypot(px[..., 0] - c[0], px[..., 1] - c[1])
        w, h = self.rig.size
        return (px[..., 0] >= 0) & (px[..., 0] < w - 1) & (px[..., 1] >= 0) & (px[..., 1] < h - 1) & (r < R - margin)

    def _warp(self, img, px, valid, interp):
        out = cv2.remap(img, px[..., 0], px[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[~valid] = 0
        return out

    def warp1(self, img, interp=cv2.INTER_LINEAR):
        return self._warp(img, self.px1, self.valid1, interp)

    def warp2(self, img, interp=cv2.INTER_LINEAR):
        return self._warp(img, self.px2, self.valid2, interp)

    def deg_per_cell(self):
        return 360.0 / self.W

    def core_overlap(self, rim_margin_px=None):
        """Overlap cells at least rim_margin_px (default: rig.rim_margin_px) from the usable edge of BOTH lenses (excludes the vignetted rims)."""
        rim_margin_px = self.rig.rim_margin_px if rim_margin_px is None else rim_margin_px
        key = ("core", rim_margin_px)
        if getattr(self, "_core_key", None) != key:
            ys, xs = np.nonzero(self.overlap)
            m = np.zeros_like(self.overlap)
            ok = (self.rig.edge_distance(self.px1[ys, xs], 1) >= rim_margin_px) & \
                 (self.rig.edge_distance(self.px2[ys, xs], 2) >= rim_margin_px)
            m[ys[ok], xs[ok]] = True
            self._core, self._core_key = m, key
        return self._core
