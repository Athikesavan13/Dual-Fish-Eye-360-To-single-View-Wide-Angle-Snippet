import math
import numpy as np
import sys
sys.path.insert(0, '.')


def associated_legendre(l, m, x):
    """
    P_l^m(x) with Condon-Shortley phase. m >= 0 always.

    Args:
        l : int, degree  (l >= 0)
        m : int, order   (0 <= m <= l)
        x : ndarray (N,) = cos(theta),  values in [-1, 1]

    Returns:
        ndarray (N,)
    """
    assert m >= 0 and m <= l, f"Need 0 <= m <= l, got m={m}, l={l}"

    x = np.asarray(x, dtype=np.float64)

    # sin(θ) = √(1 - cos²θ) — clamp to avoid NaN at x = ±1
    sinx = np.sqrt(np.clip(1.0 - x*x, 0.0, None))   # shape (N,)

    # ── Starting value: P_m^m(x) ──────────────────────────────────────
    # P_m^m(x) = (-1)^m · (2m-1)!! · sin^m(θ)
    # Build iteratively:
    #   P_0^0 = 1
    #   P_1^1 = -1 · 1 · sinx        = -sinx
    #   P_2^2 = (-1)² · 1·3 · sinx²  = 3 sinx²
    #   P_3^3 = (-1)³ · 1·3·5 · sinx³= -15 sinx³
    # Pattern: each step multiplies by -(2i-1) · sinx
    #           where i goes 1,2,...,m
    pmm  = np.ones_like(x)                 # P_0^0 = 1
    fact = 1.0                             # (2i-1) starts at 1
    for i in range(m):
        pmm  = -fact * sinx * pmm         # multiply by -(2i-1)·sinx
        fact += 2.0                        # next odd number: 1→3→5→...

    # At this point pmm = P_m^m(x)
    if l == m:
        return pmm

    # ── One step up: P_{m+1}^m(x) = (2m+1)·x·P_m^m(x) ───────────────
    pmm1 = (2*m + 1) * x * pmm
    if l == m + 1:
        return pmm1

    # ── Recurrence for l >= m+2 ───────────────────────────────────────
    # P_l^m = [(2l-1)·x·P_{l-1}^m - (l+m-1)·P_{l-2}^m] / (l-m)
    pll = np.zeros_like(x)
    for ll in range(m + 2, l + 1):
        pll  = ((2*ll - 1) * x * pmm1 - (ll + m - 1) * pmm) / (ll - m)
        pmm  = pmm1
        pmm1 = pll

    return pll



# ───────────────────────────────────────────────────────────────────────────
# SECTION 2 — Normalization constant K_l^m
#
#   K_l^m = √( (2l+1)/4π · (l-|m|)! / (l+|m|)! )
#
# This ensures orthonormality:
#   ∫∫ Y_l^m · Y_l'^m' sinθ dθ dφ = δ_{ll'} δ_{mm'}
# ───────────────────────────────────────────────────────────────────────────

def normalization_K(l, m):
    """
    K_l^|m| normalization scalar.
    Uses Python math.factorial — NOT numpy (removed in numpy 2.0).
    """
    abs_m = abs(m)
    num   = (2*l + 1) * math.factorial(l - abs_m)
    den   = 4.0 * math.pi * math.factorial(l + abs_m)
    return math.sqrt(num / den)

# ───────────────────────────────────────────────────────────────────────────
# SECTION 3 — Real Spherical Harmonic Y_l^m(θ,φ)
#
# Definition (real form):
#
#          ⎧  √2 · K_l^|m| · P_l^|m|(cosθ) · sin(|m|·φ)   m < 0
# Y_l^m =  ⎨  K_l^0        · P_l^0(cosθ)                   m = 0
#          ⎩  √2 · K_l^m   · P_l^m(cosθ)  · cos(m·φ)      m > 0
#
# Key properties:
#   • Real valued (no complex numbers)
#   • Orthonormal on unit sphere
#   • Condon-Shortley phase via P_l^m
#   • n² total functions for order n (l = 0..n-1, m = -l..+l)
# ───────────────────────────────────────────────────────────────────────────

def sh_basis_function(l, m, theta, phi):
    """
    Real spherical harmonic Y_l^m(theta, phi).

    Args:
        l     : int, degree  l >= 0
        m     : int, order   -l <= m <= l
        theta : ndarray (N,) polar angle from Z-axis  [0, π]
        phi   : ndarray (N,) azimuth angle            [0, 2π]

    Returns:
        ndarray (N,) — real values, orthonormal on sphere
    """
    theta = np.asarray(theta, dtype=np.float64)
    phi   = np.asarray(phi,   dtype=np.float64)

    K     = normalization_K(l, m)        # normalization scalar
    abs_m = abs(m)
    cos_t = np.cos(theta)                # x = cosθ for Legendre
    P     = associated_legendre(l, abs_m, cos_t)   # P_l^|m|(cosθ)

    if m == 0:
        # Y_l^0 = K_l^0 · P_l^0(cosθ)
        return K * P

    elif m > 0:
        # Y_l^m = √2 · K_l^m · P_l^m(cosθ) · cos(mφ)
        return math.sqrt(2.0) * K * P * np.cos(m * phi)

    else:   # m < 0
        # Y_l^m = √2 · K_l^|m| · P_l^|m|(cosθ) · sin(|m|φ)
        return math.sqrt(2.0) * K * P * np.sin(abs_m * phi)



# ───────────────────────────────────────────────────────────────────────────
# SECTION 4 — Full basis matrix B of shape (N, n²)
#
# Paper Eq. 9:
#   l̃ = Σ_{m=1}^{n²} b_m · Y_m(θ,Φ)
#
# In matrix form:
#   l̃ = B @ b
#   where B[i, m] = Y_m(θ_i, Φ_i)
#         b[m]    = coefficient for m-th basis function
#
# Index mapping (l, order_m) → single index m (0-based here):
#   l=0: m=0         →  idx=0           (1 function)
#   l=1: m=-1,0,+1   →  idx=1,2,3      (3 functions)
#   l=2: m=-2..+2    →  idx=4,5,6,7,8  (5 functions)
#   total = n² for order n
# ───────────────────────────────────────────────────────────────────────────

def compute_sh_basis(theta, phi, order=3):
    """
    Compute full SH basis matrix B.

    Args:
        theta : (N,) polar angles    [0, π]
        phi   : (N,) azimuth angles  [0, 2π]
        order : number of SH degrees to include
                order=3 → degrees l=0,1,2 → 9 functions = 3²

    Returns:
        B : (N, order²) float64
            B[:, idx] = Y_l^m evaluated at all N sphere points
    """
    N       = len(theta)
    n_basis = order * order            # total SH functions
    B       = np.zeros((N, n_basis), dtype=np.float64)

    idx = 0
    for l in range(order):             # l = 0, 1, ..., order-1
        for m in range(-l, l+1):       # m = -l, ..., 0, ..., +l
            B[:, idx] = sh_basis_function(l, m, theta, phi)
            idx += 1

    return B   # (N, n²)


# ───────────────────────────────────────────────────────────────────────────
# SECTION 5 — Fit SH coefficients to lightness data  (Paper Eq. 9)
#
# Given: lightness values l̃[i] at sphere points (θ_i, Φ_i)
# Find:  b_m such that  B @ b ≈ l̃
#
# Solution: least squares
#   b = (BᵀB)⁻¹ Bᵀ l̃   = lstsq(B, l̃)
# ───────────────────────────────────────────────────────────────────────────

def expand_intensity(lightness, theta, phi, order=3):
    """
    Fit SH coefficients b_m to lightness values.  (Eq. 9)

    Args:
        lightness : (N,) L* values at sampled pixels  (range 0-100)
        theta     : (N,) polar angles
        phi       : (N,) azimuth angles
        order     : SH order

    Returns:
        b : (order²,) SH coefficients
        B : (N, order²) basis matrix  — reused in intensity_model.py
    """
    B = compute_sh_basis(theta, phi, order)
    b, residuals, rank, sv = np.linalg.lstsq(B, lightness, rcond=None)
    return b, B



# ───────────────────────────────────────────────────────────────────────────
# SECTION 6 — Pixel → sphere angles (vectorized Newton inversion)
#
# Forward model (Eq. 2):
#   r̃ = a₁ + a₂θ + a₃θ² + a₄θ³ + a₅θ⁴ + a₆θ⁵
#
# Inverse: given r̃, find θ via Newton's method:
#   θ_{k+1} = θ_k - f(θ_k)/f'(θ_k)
#   where f(θ) = poly(θ) - r̃
#
# Azimuth (direct):
#   φ = arctan2(v - v₀, u - u₀)   then shift to [0, 2π]
# ───────────────────────────────────────────────────────────────────────────

def pixels_to_sphere(pixels, center, coeffs_quintic):
    """
    Convert pixel coords to sphere angles. Fully vectorized.

    Args:
        pixels         : (N,2) float — pixel coords (u,v)
        center         : (2,)  float — optical center (u0,v0)
        coeffs_quintic : (6,)  float — [a1..a6]

    Returns:
        theta : (N,) polar angles    [0, π/2]
        phi   : (N,) azimuth angles  [0, 2π]
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    a      = np.asarray(coeffs_quintic, dtype=np.float64)
    u0, v0 = float(center[0]), float(center[1])

    du = pixels[:, 0] - u0          # (N,) horizontal offset
    dv = pixels[:, 1] - v0          # (N,) vertical offset

    # Radial distance from optical center (r̃ in paper)
    r_tilde = np.sqrt(du**2 + dv**2)   # (N,)

    # Azimuth φ = arctan2(dv, du), shifted to [0, 2π]
    phi = np.arctan2(dv, du)                           # (N,)  -π to π
    phi = np.where(phi < 0, phi + 2*np.pi, phi)       # (N,)   0 to 2π

    # Newton inversion: find θ such that poly(θ) = r̃
    # Initial guess: linear approximation  θ ≈ r̃/a₂
    theta = r_tilde / (a[1] + 1e-8)    # (N,)

    for _ in range(50):   # max 50 Newton iterations
        t  = theta
        # f(θ) = polynomial - r̃
        f  = (a[0]
              + a[1]*t
              + a[2]*t**2
              + a[3]*t**3
              + a[4]*t**4
              + a[5]*t**5) - r_tilde

        # f'(θ) = derivative of polynomial
        df = (a[1]
              + 2*a[2]*t
              + 3*a[3]*t**2
              + 4*a[4]*t**3
              + 5*a[5]*t**4)

        # Guard: avoid division by near-zero derivative
        df    = np.where(np.abs(df) < 1e-12, 1e-12, df)
        step  = f / df
        theta = theta - step

        if np.max(np.abs(step)) < 1e-7:
            break

    # Clip to valid upper hemisphere
    theta = np.clip(theta, 0.0, np.pi / 2.0)

    return theta, phi