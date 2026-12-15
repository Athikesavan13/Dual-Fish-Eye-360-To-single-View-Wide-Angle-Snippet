# ═══════════════════════════════════════════════════════════════════════════
# photometric/intensity_model.py
#
# Intensity compensation using Spherical Harmonics (Paper Eq. 9–12)
#
# PIPELINE:
#   img1, img2 (cam1, cam2 BGR uint8)
#       ↓
#   Convert to L*C*h* (utils/color_space.py)
#       ↓
#   Low-pass filter lightness channel → l̃, l̃'  (Eq. 9)
#       ↓
#   Sample overlap pixels → get (θ,Φ) for each
#       ↓
#   Fit SH coefficients b_m, b'_m for both images  (Eq. 9)
#       ↓
#   Solve for gains g_m in overlap  (Eq. 10)
#       ↓
#   Compute Δl̃ correction field    (Eq. 11)
#       ↓
#   Apply correction to all channels (Eq. 12)
#       ↓
#   Return corrected img1 (I_c)
# ═══════════════════════════════════════════════════════════════════════════


import numpy as np
import cv2
import sys
sys.path.insert(0, '.')

from utils.color_space import srgb_to_lch, lch_to_srgb
from photometric.spherical_harmonics import (
    compute_sh_basis, expand_intensity, pixels_to_sphere
)



# ───────────────────────────────────────────────────────────────────────────
# STEP 1 — Low-pass filter lightness channel
#
# Paper: "apply a low-pass filter to the lightness channel for
# noise reduction and denote the resulting lightness of I and I'
# by l̃ and l̃', respectively"
#
# We use a Gaussian blur as the low-pass filter.
# Kernel size chosen to smooth out texture while preserving
# global illumination gradient.
# ───────────────────────────────────────────────────────────────────────────


def lowpass_lightness(lch_image, kernel_size=101):
    """
    Extract and low-pass filter the L* (lightness) channel.

    Args:
        lch_image   : (H,W,3) float64  L*C*h* image
        kernel_size : Gaussian blur kernel size (must be odd)

    Returns:
        l_smooth : (H,W) float64 — smoothed lightness l̃
        l_raw    : (H,W) float64 — original lightness l
    """
    l_raw    = lch_image[:, :, 0].copy()          # L* channel (0-100)
    l_smooth = cv2.GaussianBlur(
        l_raw.astype(np.float32),
        (kernel_size, kernel_size), 0
    ).astype(np.float64)
    return l_smooth, l_raw


# ───────────────────────────────────────────────────────────────────────────
# STEP 2 — Sample overlap pixels and convert to sphere angles
#
# We sample pixels inside the overlap mask, convert each pixel
# to sphere angles (θ,Φ) using the calibrated fisheye model.
# ───────────────────────────────────────────────────────────────────────────


def sample_overlap_pixels(lightness, mask, center, coeffs,
                           sample_step=10):
    """
    Sample pixels in overlap region and get their sphere angles.

    Args:
        lightness   : (H,W) float64 — smoothed L* channel
        mask        : (H,W) uint8   — overlap mask (255=overlap)
        center      : (2,) optical center (u0,v0)
        coeffs      : (6,) quintic coefficients
        sample_step : sample every N-th overlap pixel (for speed)

    Returns:
        l_vals : (N,) float64 — lightness values at sampled pixels
        theta  : (N,) float64 — polar angles
        phi    : (N,) float64 — azimuth angles
        pixels : (N,2) float64 — pixel coordinates
    """
    # Get all overlap pixel coordinates
    ys, xs = np.where(mask > 0)

    # Subsample for speed
    idx = np.arange(0, len(xs), sample_step)
    xs, ys = xs[idx], ys[idx]

    pixels = np.stack([xs, ys], axis=1).astype(np.float64)  # (N,2) as (u,v)

    # Lightness values at sampled pixels
    l_vals = lightness[ys, xs]   # (N,)

    # Convert pixels → sphere angles using calibrated model
    theta, phi = pixels_to_sphere(pixels, center, coeffs)

    return l_vals, theta, phi, pixels



# ───────────────────────────────────────────────────────────────────────────
# STEP 3 — Fit SH coefficients and solve for gains g_m  (Eq. 10)
#
# Given b_m (cam1) and b'_m (cam2) and basis B at overlap points:
#
# Loss (Eq. 10):
#   L = Σ_m Σ_{Ω} |(1+g_m)b_m - b'_m|² Y_m² + |g_m|²
#
# Each g_m is independent → solve per basis function:
#   ∂L/∂g_m = 0
#   2 Σ_Ω Y_m² b_m [(1+g_m)b_m - b'_m] + 2g_m = 0
#   g_m [Σ_Ω Y_m² b_m² + 1] = Σ_Ω Y_m² b_m (b'_m - b_m)
#
#   → g_m = Σ_Ω Y_m²(θ,Φ) · b_m · (b'_m - b_m)
#            ─────────────────────────────────────
#            Σ_Ω Y_m²(θ,Φ) · b_m² + 1
# ───────────────────────────────────────────────────────────────────────────

def fit_gains(b, b_prime, B_overlap):
    """
    Solve for gains g_m per SH basis function.  (Eq. 10)

    Args:
        b         : (n²,) SH coefficients of cam1 lightness
        b_prime   : (n²,) SH coefficients of cam2 lightness
        B_overlap : (N, n²) SH basis evaluated at overlap points

    Returns:
        g : (n²,) gain values, one per basis function
    """
    n_basis = len(b)
    g       = np.zeros(n_basis, dtype=np.float64)

    for m in range(n_basis):
        # Y_m values at all overlap pixels: B_overlap[:, m]  shape (N,)
        Ym_sq = B_overlap[:, m] ** 2    # Y_m(θ,Φ)² at overlap points

        # Numerator:   Σ_Ω Y_m² · b_m · (b'_m - b_m)
        numerator   = np.sum(Ym_sq) * b[m] * (b_prime[m] - b[m])

        # Denominator: Σ_Ω Y_m² · b_m² + 1  (the +1 is regularization)
        denominator = np.sum(Ym_sq) * b[m]**2 + 1.0

        g[m] = numerator / denominator

    return g



# ───────────────────────────────────────────────────────────────────────────
# STEP 4 — Compute intensity adjustment field Δl̃  (Eq. 11)
#
#   Δl̃(θ,Φ) = Σ_m g_m · b_m · Y_m(θ,Φ)
#
# Applied at EVERY pixel of the full image (not just overlap).
# This smoothly propagates the overlap correction across the image.
# ───────────────────────────────────────────────────────────────────────────

def compute_delta_lightness(g, b, B_full):
    """
    Compute intensity adjustment Δl̃ at all image pixels.  (Eq. 11)

    Args:
        g      : (n²,) gain values from fit_gains()
        b      : (n²,) SH coefficients of cam1 (target image)
        B_full : (M, n²) SH basis at ALL image pixels

    Returns:
        delta_l : (M,) intensity adjustment at each pixel
    """
    # Δl̃ = Σ_m g_m · b_m · Y_m(θ,Φ)
    # = B_full @ (g * b)   vectorized
    gain_coeffs = g * b                  # (n²,) elementwise product
    delta_l     = B_full @ gain_coeffs   # (M,)
    return delta_l



# ───────────────────────────────────────────────────────────────────────────
# STEP 5 — Apply correction to full image  (Eq. 12)
#
#   I_c = |(l̃ + Δl̃) / l̃| · I
#
# Multiply each channel by the ratio (l̃ + Δl̃) / l̃
# This scales all channels equally to preserve color while
# correcting intensity.
# ───────────────────────────────────────────────────────────────────────────

def apply_intensity_correction(img_bgr, l_smooth, delta_l_map):
    """
    Apply intensity correction to full image.  (Eq. 12)

    Args:
        img_bgr     : (H,W,3) uint8  BGR — original cam1 image
        l_smooth    : (H,W) float64  — smoothed lightness l̃
        delta_l_map : (H,W) float64  — Δl̃ correction field

    Returns:
        I_c : (H,W,3) uint8 BGR — corrected image
    """
    H, W = img_bgr.shape[:2]

    # Ratio: (l̃ + Δl̃) / l̃  — clamp l̃ to avoid division by zero
    l_safe  = np.clip(l_smooth, 1e-6, None)
    ratio   = np.abs((l_smooth + delta_l_map) / l_safe)   # (H,W)
    # In apply_intensity_correction()
    ratio = np.clip(ratio, 0.5, 1.5)   # max ±50% correction, not 3x

    # Apply ratio to each BGR channel
    img_f   = img_bgr.astype(np.float64)
    for c in range(3):
        img_f[:, :, c] *= ratio

    I_c = np.clip(img_f, 0, 255).astype(np.uint8)
    return I_c



# ───────────────────────────────────────────────────────────────────────────
# MAIN FUNCTION — full intensity compensation pipeline
# ───────────────────────────────────────────────────────────────────────────
def intensity_compensation(img1_bgr, img2_bgr,
                           center1, coeffs1,
                           center2, coeffs2,
                           mask1, mask2,
                           sh_order=3,
                           sample_step=10,
                           lp_kernel=101):
    H, W = img1_bgr.shape[:2]

    print("  [1/5] Converting to L*C*h*...")
    lch1 = srgb_to_lch(img1_bgr)
    lch2 = srgb_to_lch(img2_bgr)

    print("  [2/5] Low-pass filtering lightness...")
    l1_smooth, l1_raw = lowpass_lightness(lch1, lp_kernel)
    l2_smooth, _      = lowpass_lightness(lch2, lp_kernel)

    print("  [3/5] Sampling CORRESPONDING overlap pixels...")
    # Sample cam1 overlap pixels
    l1_vals, theta1, phi1, px1 = sample_overlap_pixels(
        l1_smooth, mask1, center1, coeffs1, sample_step
    )
    print(f"    cam1 samples: {len(l1_vals)}")

    # For cam2: corresponding directions = same theta, phi+π
    from calibration.fisheye_model import project_point
    phi2_corr   = phi1 + np.pi
    l2_vals_list = []
    valid_idx    = []

    for i, (t, p) in enumerate(zip(theta1, phi2_corr)):
        pt3d = np.array([np.sin(t)*np.cos(p),
                         np.sin(t)*np.sin(p),
                         np.cos(t)])
        px2  = project_point(pt3d, center2, coeffs2)
        u2, v2 = int(round(px2[0])), int(round(px2[1]))
        if 0 <= u2 < W and 0 <= v2 < H:
            l2_vals_list.append(l2_smooth[v2, u2])
            valid_idx.append(i)

    valid_idx = np.array(valid_idx)
    l2_vals   = np.array(l2_vals_list)
    l1_vals   = l1_vals[valid_idx]
    theta1    = theta1[valid_idx]
    phi1      = phi1[valid_idx]
    print(f"    valid corresponding pairs: {len(l1_vals)}")

    print("  [4/5] Fitting SH coefficients and solving gains...")
    # Both fitted at same sphere locations (theta1, phi1)
    b,       B_overlap = expand_intensity(l1_vals, theta1, phi1, sh_order)
    b_prime, _         = expand_intensity(l2_vals, theta1, phi1, sh_order)
    print(f"    b      : {np.round(b, 3)}")
    print(f"    b_prime: {np.round(b_prime, 3)}")

    g = fit_gains(b, b_prime, B_overlap)
    print(f"    gains g: {np.round(g, 4)}")

    print("  [5/5] Applying correction to overlap region only...")
    # Compute delta only at overlap pixels
    ys_ov, xs_ov = np.where(mask1 > 0)
    px_ov        = np.stack([xs_ov, ys_ov], axis=1).astype(np.float64)
    theta_ov, phi_ov = pixels_to_sphere(px_ov, center1, coeffs1)
    B_ov         = compute_sh_basis(theta_ov, phi_ov, sh_order)
    delta_flat   = compute_delta_lightness(g, b, B_ov)

    delta_map = np.zeros((H, W), dtype=np.float64)
    delta_map[ys_ov, xs_ov] = delta_flat

    # Apply with tight ratio clamp
    l_safe  = np.clip(l1_smooth, 1e-6, None)
    ratio   = np.abs((l1_smooth + delta_map) / l_safe)
    ratio   = np.clip(ratio, 0.5, 1.5)   # max ±50% change

    # Only apply ratio inside overlap mask
    ratio_map        = np.ones((H, W), dtype=np.float64)
    ratio_map[ys_ov, xs_ov] = ratio[ys_ov, xs_ov]

    img_f = img1_bgr.astype(np.float64)
    for c in range(3):
        img_f[:, :, c] *= ratio_map
    I_c = np.clip(img_f, 0, 255).astype(np.uint8)

    return I_c, delta_map