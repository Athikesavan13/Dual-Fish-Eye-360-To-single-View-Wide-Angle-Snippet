"""
Paper Eq. (2):   a1 + a2 r + a3 r^2 + a4 r^3 + a5 r^4 + a6 r^5 = f*theta

r is the pixel distance from the image centre (u0, v0); theta is the incident
angle from the optical axis (Z).  The focal length f is absorbed into the a_i
(the paper's 8 unknowns per lens = 2 centre + 6 coefficients).

CONVENTION (implementation choice): r is divided by R_NORM before the
polynomial is evaluated, so the stored a_i are O(1).  theta = sum a_i (r/R_NORM)^(i-1).
Azimuth phi is measured from the +u axis (the paper measures from the v axis;
a constant offset that does not affect the model).

Unprojection (pixel -> ray) is a direct polynomial evaluation.
Projection (ray -> pixel) needs the monotone inverse r(theta): vectorised Newton.
"""
import numpy as np

R_NORM = 1000.0


def theta_of_r(coeffs, r):
    x = np.asarray(r, dtype=np.float64) / R_NORM
    return np.polynomial.polynomial.polyval(x, coeffs)


def dtheta_dr(coeffs, r):
    x = np.asarray(r, dtype=np.float64) / R_NORM
    d = np.polynomial.polynomial.polyder(coeffs)
    return np.polynomial.polynomial.polyval(x, d) / R_NORM


def r_of_theta(coeffs, theta, iters=40):
    """Invert theta(r) for r >= 0 (Newton from a linear start; theta(r) is monotone on the lens FOV)."""
    theta = np.asarray(theta, dtype=np.float64)
    slope = max(coeffs[1], 1e-6)
    r = theta * R_NORM / slope
    for _ in range(iters):
        f = theta_of_r(coeffs, r) - theta
        df = dtheta_dr(coeffs, r)
        df = np.where(np.abs(df) < 1e-9, 1e-9, df)
        step = f / df
        r = np.clip(r - step, 0.0, 3 * R_NORM * 3)
        if np.max(np.abs(step)) < 1e-9:
            break
    return r


def project_points(points, center, coeffs):
    """points (N,3) in camera frame -> pixels (N,2)."""
    P = np.atleast_2d(np.asarray(points, dtype=np.float64))
    rho = np.hypot(P[:, 0], P[:, 1])
    theta = np.arctan2(rho, P[:, 2])
    phi = np.arctan2(P[:, 1], P[:, 0])
    r = r_of_theta(coeffs, theta)
    return np.stack([center[0] + r * np.cos(phi), center[1] + r * np.sin(phi)], 1)


def unproject_pixels(pixels, center, coeffs):
    """pixels (N,2) -> (theta (N,), phi (N,) in [0,2pi)). theta is NOT clipped to pi/2."""
    p = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    du, dv = p[:, 0] - center[0], p[:, 1] - center[1]
    r = np.hypot(du, dv)
    phi = np.mod(np.arctan2(dv, du), 2 * np.pi)
    # a1 != 0 makes theta(r=0) = a1 (|a1| ~ 1e-3 rad); a ray cannot have a negative polar angle
    return np.maximum(theta_of_r(coeffs, r), 0.0), phi


def theta_phi_to_ray(theta, phi):
    return np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)


# ---- backward-compatible single-point wrappers (used by older scripts) ----
def project_point(point_3d, center, coeffs):
    return project_points(np.asarray(point_3d)[None], center, coeffs)[0]


def unproject_point(pixel, center, coeffs):
    t, p = unproject_pixels(np.asarray(pixel)[None], center, coeffs)
    return float(t[0]), float(p[0])


def reprojection_error(point_3d, observed_pixel, center, coeffs):
    return float(np.linalg.norm(project_point(point_3d, center, coeffs) - np.asarray(observed_pixel)))
