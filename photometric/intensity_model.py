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
    ratio   = np.clip(ratio, 0.0, 3.0)   # safety: max 3x brightness change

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
    """
    Full intensity compensation: adjust cam1 to match cam2 brightness.

    Args:
        img1_bgr  : (H,W,3) uint8 BGR — cam1 (target I)
        img2_bgr  : (H,W,3) uint8 BGR — cam2 (reference I')
        center1/2 : (2,) optical centers
        coeffs1/2 : (6,) quintic coefficients
        mask1/2   : (H,W) uint8 overlap masks
        sh_order  : SH order (paper uses 3)
        sample_step: subsample overlap pixels for speed
        lp_kernel : Gaussian blur kernel size

    Returns:
        I_c       : (H,W,3) uint8 BGR — intensity-corrected cam1
        delta_map : (H,W) float64    — Δl̃ correction field (for debug)
    """
    H, W = img1_bgr.shape[:2]

    print("  [1/5] Converting to L*C*h*...")
    lch1 = srgb_to_lch(img1_bgr)   # (H,W,3)
    lch2 = srgb_to_lch(img2_bgr)

    print("  [2/5] Low-pass filtering lightness...")
    l1_smooth, l1_raw = lowpass_lightness(lch1, lp_kernel)
    l2_smooth, _      = lowpass_lightness(lch2, lp_kernel)

    print("  [3/5] Sampling overlap pixels...")
    # Sample cam1 overlap pixels
    l1_vals, theta1, phi1, px1 = sample_overlap_pixels(
        l1_smooth, mask1, center1, coeffs1, sample_step
    )
    # Sample cam2 overlap pixels
    l2_vals, theta2, phi2, px2 = sample_overlap_pixels(
        l2_smooth, mask2, center2, coeffs2, sample_step
    )
    print(f"    cam1 overlap samples: {len(l1_vals)}")
    print(f"    cam2 overlap samples: {len(l2_vals)}")

    print("  [4/5] Fitting SH coefficients and solving gains...")
    # Fit SH coefficients for both images in overlap  (Eq. 9)
    b,       B1_overlap = expand_intensity(l1_vals, theta1, phi1, sh_order)
    b_prime, B2_overlap = expand_intensity(l2_vals, theta2, phi2, sh_order)
    print(f"    b      (cam1): {np.round(b, 3)}")
    print(f"    b_prime(cam2): {np.round(b_prime, 3)}")

    # Solve for gains g_m  (Eq. 10)
    g = fit_gains(b, b_prime, B1_overlap)
    print(f"    gains g: {np.round(g, 4)}")

    print("  [5/5] Computing Δl̃ and applying correction...")
    # Compute SH basis at ALL pixels of cam1 for Eq. 11
    # Sample all pixels inside fisheye circle
    ys_all, xs_all = np.where(
        cv2.circle(
            np.zeros((H,W), np.uint8),
            (int(center1[0]), int(center1[1])),
            int(min(W,H)/2), 255, -1
        ) > 0
    )
    px_all    = np.stack([xs_all, ys_all], axis=1).astype(np.float64)
    theta_all, phi_all = pixels_to_sphere(px_all, center1, coeffs1)
    B_full    = compute_sh_basis(theta_all, phi_all, sh_order)   # (M, n²)

    # Δl̃ at all pixels  (Eq. 11)
    delta_flat = compute_delta_lightness(g, b, B_full)   # (M,)

    # Place into full image canvas
    delta_map = np.zeros((H, W), dtype=np.float64)
    delta_map[ys_all, xs_all] = delta_flat

    # Apply correction  (Eq. 12)
    I_c = apply_intensity_correction(img1_bgr, l1_smooth, delta_map)

    return I_c, delta_map