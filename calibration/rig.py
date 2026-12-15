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

    def overlap_theta_range(self):
        """theta1 range (rad) seen by BOTH lenses: [pi - theta_max2, theta_max1]."""
        return np.pi - self.theta_max2, self.theta_max1
