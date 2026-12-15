"""
Paper Sec. III-A, step 1: calibrate each fisheye lens independently (Eq. 3):
    min_{c,a} sum_k || p_k - p_hat_k(c, a) ||^2
Unknowns: image centre c=(u0,v0) and quintic coefficients a (8 total).
(The paper uses gradient descent; we use trust-region least squares, same objective.)
"""
import numpy as np
from scipy.optimize import least_squares
from .fisheye_model import R_NORM, project_points, theta_of_r


def opencv_fisheye_init(params, theta_max=1.75, n=400):
    """
    INITIALISATION ONLY (ADAPTATION): fit theta = poly(r) to COLMAP's OPENCV_FISHEYE curve
    r = f*theta*(1+k1 th^2+k2 th^4+k3 th^6+k4 th^8), keeping k3,k4.
    Returns (center, coeffs[6]).
    """
    fx, fy, cx, cy, k1, k2, k3, k4 = params
    f = 0.5 * (fx + fy)
    th = np.linspace(0, theta_max, n)
    r = f * th * (1 + k1*th**2 + k2*th**4 + k3*th**6 + k4*th**8)
    coeffs = np.polynomial.polynomial.polyfit(r / R_NORM, th, 5)
    return np.array([cx, cy]), coeffs


def _residuals(x, Xc, uv):
    proj = project_points(Xc, x[:2], x[2:])
    return (proj - uv).ravel()


def calibrate_single_lens(Xc, uv, center0, coeffs0, theta_max=1.75, loss="soft_l1", f_scale=2.0):
    """
    Xc (N,3) points in camera frame, uv (N,2) observed pixels.
    Only points with incident angle <= theta_max are used.
    """
    th = np.arctan2(np.hypot(Xc[:, 0], Xc[:, 1]), Xc[:, 2])
    keep = th <= theta_max
    Xc, uv = Xc[keep], uv[keep]
    x0 = np.concatenate([center0, coeffs0])
    res = least_squares(_residuals, x0, args=(Xc, uv), loss=loss, f_scale=f_scale,
                        x_scale=np.concatenate([[10, 10], np.ones(6)]), max_nfev=200)
    return res.x[:2], res.x[2:], res


def reprojection_stats(Xc, uv, center, coeffs, edges=(0, 0.5, 0.75, 0.85, 1.0, 1.7)):
    """RMS reprojection error overall and per incident-angle band (radians)."""
    th = np.arctan2(np.hypot(Xc[:, 0], Xc[:, 1]), Xc[:, 2])
    e = np.linalg.norm(project_points(Xc, center, coeffs) - uv, axis=1)
    out = {"all": (len(e), float(np.sqrt(np.mean(e**2))), float(np.median(e)))}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (th >= lo * np.pi / 2) & (th < hi * np.pi / 2)
        if m.sum():
            out[f"theta/(pi/2) {lo:.2f}-{hi:.2f}"] = (int(m.sum()), float(np.sqrt(np.mean(e[m]**2))), float(np.median(e[m])))
    return out
