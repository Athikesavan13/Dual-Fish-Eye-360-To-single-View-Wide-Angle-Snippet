"""
Shared-sphere geometry of the dual-fisheye rig (paper Sec. III-B, Eq. 9 text):
lens-1 centre = north pole, lens-2 centre = south pole of ONE unit sphere.

Global frame = lens-1 camera frame (+Z = lens-1 optical axis).
Lens-2 camera frame:  x2 = R_rel @ x1   (R_rel = calib["R_rel_lens1_to_lens2"],
~ diag(-1,1,-1) for a back-to-back rig, i.e. theta2 = pi - theta1, phi2 = pi - phi1).
"""
import json
import numpy as np
from .fisheye_model import project_points, unproject_pixels, theta_phi_to_ray


class DualFisheye:
    def __init__(self, path="calib.json"):
        c = json.load(open(path))
        self.c1 = np.array(c["lens1"]["center"]); self.a1 = np.array(c["lens1"]["coeffs"])
        self.c2 = np.array(c["lens2"]["center"]); self.a2 = np.array(c["lens2"]["coeffs"])
        self.R_rel = np.array(c["R_rel_lens1_to_lens2"])
        self.theta_max1 = c["lens1"]["theta_max_rad"]; self.theta_max2 = c["lens2"]["theta_max_rad"]
        self.circle1 = c["lens1"]["image_circle_radius"]; self.circle2 = c["lens2"]["image_circle_radius"]
        self.size = tuple(c["image_size"])
        # Width (px, from each lens's usable edge) of the vignetted rim that photometric fits and the colour gate must ignore.  A property of the LENS: measured from the
        # brightness profile (see LIXEL_K1_DATASETS.md); the dev stand-in calibration has no field and keeps 100.  Must be well below the overlap ring width (else the core overlap is empty).
        self.rim_margin_px = float(c.get("rim_margin_px", 100))
        self.raw = c

    # sphere direction d (N,3, global/lens-1 frame) -> pixels in each lens
    def sphere_to_px1(self, d):
        return project_points(d, self.c1, self.a1)

    def sphere_to_px2(self, d):
        return project_points(np.asarray(d) @ self.R_rel.T, self.c2, self.a2)

    # pixels -> global-frame unit rays
    def px1_to_sphere(self, px):
        th, ph = unproject_pixels(px, self.c1, self.a1)
        return theta_phi_to_ray(th, ph)

    def px2_to_sphere(self, px):
        th, ph = unproject_pixels(px, self.c2, self.a2)
        return theta_phi_to_ray(th, ph) @ self.R_rel        # d = R^T d2 (row vectors)

    def edge_distance(self, px, lens):
        """Distance (px) from lens pixels (N,2) to the usable image edge: image circle OR sensor frame, whichever is nearer."""
        c, R = (self.c1, self.circle1) if lens == 1 else (self.c2, self.circle2)
        r = np.hypot(px[:, 0] - c[0], px[:, 1] - c[1])
        w, h = self.size
        return np.minimum.reduce([R - r, px[:, 0], w - 1 - px[:, 0], px[:, 1], h - 1 - px[:, 1]])

    def overlap_theta_range(self):
        """theta1 range (rad) seen by BOTH lenses: [pi - theta_max2, theta_max1]."""
        return np.pi - self.theta_max2, self.theta_max1

    def overlap_strip(self, step_deg=0.05):
        """
        Sampling grid of the overlap on the shared sphere: rows = theta1 in [pi-theta_max2, theta_max1],
        cols = phi in [0, 2pi).  Returns dict(theta, phi, px1, px2 (H,W,2 float32), valid (H,W) bool, step_deg).
        Resampling either lens with cv2.remap(img, px[...,0], px[...,1], ...) gives two images on the SAME grid.
        """
        lo, hi = self.overlap_theta_range()
        th = np.radians(np.arange(np.degrees(lo), np.degrees(hi), step_deg))
        ph = np.radians(np.arange(0, 360, step_deg))
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        D = theta_phi_to_ray(TH, PH).reshape(-1, 3)
        px1 = self.sphere_to_px1(D).reshape(TH.shape + (2,)).astype(np.float32)
        px2 = self.sphere_to_px2(D).reshape(TH.shape + (2,)).astype(np.float32)

        def ok(px, c, R):
            r = np.hypot(px[..., 0] - c[0], px[..., 1] - c[1])
            return (r < R - 8) & (px[..., 0] >= 0) & (px[..., 0] < self.size[0] - 1) & \
                   (px[..., 1] >= 0) & (px[..., 1] < self.size[1] - 1)
        valid = ok(px1, self.c1, self.circle1) & ok(px2, self.c2, self.circle2)
        return dict(theta=th, phi=ph, px1=px1, px2=px2, valid=valid, step_deg=step_deg)
