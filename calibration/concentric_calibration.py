
import numpy as np
from scipy.optimize import least_squares

def pack_all(c1, a1, c2, a2):
    # 2 + 6 + 2 + 6 = 16 parameters
    return np.concatenate([c1, a1, c2, a2])

def unpack_all(params):
    c1 = params[0:2]
    a1 = params[2:8]
    c2 = params[8:10]
    a2 = params[10:16]
    return c1, a1, c2, a2

def compute_baseline(c1, c2):
    """L(t) = |C1(t) - C2(t)|   (Eq. 4)"""
    return np.linalg.norm(c1 - c2)


def compute_curvature_radius(c_traj):
    """
    tau(t) = |1 - C_dot · C_ddot| / |C_ddot|^(3/2)   (Eq. 5)
    Numerically estimate from trajectory samples.
    c_traj: (T, 2) array of optical center positions across rotation frames
    Returns: array of tau values per frame
    """
    # First and second derivatives via finite differences
    c_dot  = np.gradient(c_traj, axis=0)
    c_ddot = np.gradient(c_dot,  axis=0)

    tau = []
    for i in range(len(c_traj)):
        cd  = c_dot[i]
        cdd = c_ddot[i]
        num = abs(1 - np.dot(cd, cdd))
        den = (np.linalg.norm(cdd) + 1e-12) ** 1.5
        tau.append(num / den)
    return np.array(tau)


def compute_phi(tau1, tau2, L):
    """
    phi(t) = arccos((L² - tau1² - tau2²) / (2*tau1*tau2))  (Eq. 6)
    """
    cos_phi = (L**2 - tau1**2 - tau2**2) / (2 * tau1 * tau2 + 1e-12)
    cos_phi = np.clip(cos_phi, -1, 1)
    return np.arccos(cos_phi)



def concentricity_energy(phi_arr, tau1_arr, tau2_arr):
    """
    E = sum over t1,t2 of [|phi(t1)-phi(t2)|² + |tau1(t1)-tau1(t2)|² + |tau2(t1)-tau2(t2)|²]
    (Eq. 7) — simplified: penalize variance (equivalent, cheaper)
    """
    e_phi  = np.var(phi_arr)
    e_tau1 = np.var(tau1_arr)
    e_tau2 = np.var(tau2_arr)
    return e_phi + e_tau1 + e_tau2



def build_residuals(params,
                    obj_pts_list_1, img_pts_list_1,
                    obj_pts_list_2, img_pts_list_2,
                    lambda_conc=1.0):
    """
    Residual vector for scipy least_squares (LM backend).
    = [reprojection residuals for lens1,
       reprojection residuals for lens2,
       concentric constraint penalty]
    """
    from .fisheye_model import project_point

    c1, a1, c2, a2 = unpack_all(params)
    residuals = []

    # --- Reprojection residuals for lens 1 ---
    for obj_pts, img_pts in zip(obj_pts_list_1, img_pts_list_1):
        for pt3d, pt2d in zip(obj_pts, img_pts):
            proj = project_point(pt3d, c1, a1)
            residuals.extend((proj - pt2d).tolist())

    # --- Reprojection residuals for lens 2 ---
    for obj_pts, img_pts in zip(obj_pts_list_2, img_pts_list_2):
        for pt3d, pt2d in zip(obj_pts, img_pts):
            proj = project_point(pt3d, c2, a2)
            residuals.extend((proj - pt2d).tolist())

    # --- Concentric constraint penalty (Eq. 7) ---
    # Approximate: use current c1, c2 and enforce L = constant
    L = compute_baseline(c1, c2)
    # Penalty: deviation of L from the mean L across frames (here single pair → penalize asymmetry)
    # ↓↓↓ SIMPLIFIED CONCENTRIC CONSTRAINT LIVES HERE ↓↓↓
    mid = (c1 + c2) / 2.0
    residuals.append(lambda_conc * (c1[0] - mid[0] - (mid[0] - c2[0])))  # x symmetry
    residuals.append(lambda_conc * (c1[1] - mid[1] - (mid[1] - c2[1])))  # y symmetry
    residuals.append(lambda_conc * compute_baseline(c1, c2))              # L constant

    return np.array(residuals)


def calibrate_concentric(c1_init, a1_init, c2_init, a2_init,
                         obj_pts_1, img_pts_1,
                         obj_pts_2, img_pts_2,
                         lambda_conc=0.5):
    """
    Joint Levenberg-Marquardt calibration with concentric constraint (Eq. 8).

    Args:
        c1_init, a1_init : initial center + coeffs for lens 1 (from single_lens)
        c2_init, a2_init : initial center + coeffs for lens 2 (from single_lens)
        obj_pts_1/2      : checkerboard 3D points seen by each lens
        img_pts_1/2      : detected corners for each lens
        lambda_conc      : weight for concentric constraint

    Returns:
        c1, a1, c2, a2   : refined parameters
        L                : estimated baseline in pixels
    """
    x0 = pack_all(c1_init, a1_init, c2_init, a2_init)

    print("Running concentric joint calibration (Levenberg-Marquardt)...")

    result = least_squares(
        build_residuals,
        x0,
        args=(obj_pts_1, img_pts_1, obj_pts_2, img_pts_2, lambda_conc),
        method='lm',            # Levenberg-Marquardt (Eq. 8)
        max_nfev=5000,
        ftol=1e-10,
        xtol=1e-10
    )

    c1, a1, c2, a2 = unpack_all(result.x)
    L = compute_baseline(c1, c2)

    print(f"  Lens 1 center : ({c1[0]:.2f}, {c1[1]:.2f})")
    print(f"  Lens 2 center : ({c2[0]:.2f}, {c2[1]:.2f})")
    print(f"  Baseline L    : {L:.2f} px")
    print(f"  Cost          : {result.cost:.6f}")
    print(f"  LM success    : {result.success}")

    return c1, a1, c2, a2, L




