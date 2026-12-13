import numpy as np
from scipy.optimize import minimize
from .fisheye_model import project_point

def pack_params(center, coeffs):
    # center: [u0, v0], coeffs: [a1..a6] → flat vector of 8
    return np.concatenate([center, coeffs])

def unpack_params(params):
    center = params[:2]
    coeffs = params[2:8]
    return center, coeffs

def reprojection_cost(params, obj_points_list, img_points_list):
    """
    Total reprojection error across all frames and all corners.
    obj_points_list : list of (N,3) arrays
    img_points_list : list of (N,2) arrays
    """
    center, coeffs = unpack_params(params)
    total_error = 0.0
    count = 0

    for obj_pts, img_pts in zip(obj_points_list, img_points_list):
        for pt3d, pt2d in zip(obj_pts, img_pts):
            projected = project_point(pt3d, center, coeffs)
            diff = projected - pt2d
            total_error += np.dot(diff, diff)   # squared Euclidean
            count += 1

    return total_error / max(count, 1)





def calibrate_single_lens(obj_points_list, img_points_list, image_size):
    """
    Independent calibration for one fisheye lens (Eq. 3).

    Args:
        obj_points_list : list of (N,3) — 3D checkerboard points per frame
        img_points_list : list of (N,2) — detected corners per frame
        image_size      : (width, height) in pixels

    Returns:
        center : (u0, v0) estimated optical center
        coeffs : [a1..a6] estimated quintic coefficients
        error  : final mean reprojection error in pixels
    """
    W, H = image_size

    # Initial guess: optical center at image center, linear model (a2=f, rest=0)
    # Rough focal length estimate: f ≈ image_radius / (pi/2) for 180° FOV
    radius = min(W, H) / 2.0
    f_init = radius / (np.pi / 2)
    center_init = np.array([W / 2.0, H / 2.0])
    coeffs_init = np.array([0.0, f_init, 0.0, 0.0, 0.0, 0.0])

    x0 = pack_params(center_init, coeffs_init)

    print("Running per-lens calibration (L-BFGS-B)...")
    result = minimize(
        reprojection_cost,
        x0,
        args=(obj_points_list, img_points_list),
        method='L-BFGS-B',
        options={'maxiter': 2000, 'ftol': 1e-10, 'gtol': 1e-8}
    )

    center, coeffs = unpack_params(result.x)
    final_error = np.sqrt(result.fun)   # RMSE in pixels

    print(f"  Optical center: ({center[0]:.2f}, {center[1]:.2f})")
    print(f"  Coefficients  : {coeffs}")
    print(f"  RMSE          : {final_error:.4f} px")

    return center, coeffs, final_error