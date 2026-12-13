# A 3d point projected to hemispherical lens and 
# screen via icident angle theta with respect to theta

# then azimuth nagke pi with respect to the y axis 
# which is iwth the line from Ps i.e the incident of 
# 3d pixel on the surface of license

# r_hat + optical centre + azimuth  gives actual u,v in image




import numpy as np

def poly_eval(coeffs, theta):
    """
    Evaluate quintic polynomial at theta.
    coeffs = [a1, a2, a3, a4, a5, a6]
    r_tilde = a1 + a2*theta + a3*theta^2 + a4*theta^3 + a5*theta^4 + a6*theta^5
    """
    a = coeffs
    t = theta
    return a[0] + a[1]*t + a[2]*t**2 + a[3]*t**3 + a[4]*t**4 + a[5]*t**5


def poly_deriv_eval(coeffs, theta):
    """
    Derivative of quintic polynomial w.r.t. theta.
    dr_tilde/dtheta = a2 + 2*a3*theta + 3*a4*theta^2 + 4*a5*theta^3 + 5*a6*theta^4
    """
    a = coeffs
    t = theta
    return a[1] + 2*a[2]*t + 3*a[3]*t**2 + 4*a[4]*t**3 + 5*a[5]*t**4


def project_point(point_3d, center, coeffs):
    """
    Project a 3D point onto fisheye image plane.

    Args:
        point_3d : (X, Y, Z) in camera coordinates
        center   : (u0, v0) optical center in pixels
        coeffs   : [a1..a6] quintic polynomial coefficients

    Returns:
        (u, v)   : pixel coordinates
    """
    X, Y, Z = point_3d
    u0, v0 = center

    # Incident angle theta from optical axis (Z-axis)
    r_3d = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(r_3d, Z)        # angle from Z-axis

    # Azimuth angle phi in image plane
    phi = np.arctan2(Y, X)

    # Quintic polynomial: r_tilde = a1 + a2*theta + ... + a6*theta^5
    r_tilde = poly_eval(coeffs, theta)

    # Back to pixel
    u = u0 + r_tilde * np.cos(phi)
    v = v0 + r_tilde * np.sin(phi)

    return np.array([u, v])


def unproject_point(pixel, center, coeffs, max_iter=50, tol=1e-6):
    """
    Unproject a pixel (u,v) to a unit-sphere direction (theta, phi).
    Inverts the quintic polynomial numerically via Newton's method.

    Args:
        pixel   : (u, v) pixel coordinates
        center  : (u0, v0) optical center
        coeffs  : [a1..a6] quintic polynomial coefficients

    Returns:
        (theta, phi) : spherical angles in radians
    """
    u, v = pixel
    u0, v0 = center

    # Radial distance from optical center
    du, dv = u - u0, v - v0
    r_tilde = np.sqrt(du**2 + dv**2)
    phi = np.arctan2(dv, du)

    # Newton's method to invert r_tilde = poly(theta)
    theta = r_tilde / (coeffs[1] + 1e-8)   # linear init guess
    for _ in range(max_iter):
        f  = poly_eval(coeffs, theta) - r_tilde
        df = poly_deriv_eval(coeffs, theta)
        if abs(df) < 1e-12:
            break
        theta -= f / df
        if abs(f) < tol:
            break

    return theta, phi

def reprojection_error(point_3d, observed_pixel, center, coeffs):
    """
    Euclidean distance between projected point and observed pixel.
    Used as the per-point cost in calibration.
    """
    projected = project_point(point_3d, center, coeffs)
    return np.linalg.norm(projected - np.array(observed_pixel))