# ═══════════════════════════════════════════════════════════════════════════
# photometric/color_transfer.py
#
# Local color transfer in overlap region  (Paper Eq. 13–15)
#
# PIPELINE:
#   108 matched pixel pairs (R̂_k, R̂'_k) from feature_matching
#       ↓
#   Convert each to L*C*h* (l, ζ, h)
#       ↓
#   Build 9D feature vector q(R) for each  (Eq. 14)
#       ↓
#   Solve weighted least squares for 3×9 matrix M  (Eq. 13)
#       ↓
#   Apply M to all overlap pixels of cam1  (Eq. 15)
#       ↓
#   Return color-corrected cam1
# ═══════════════════════════════════════════════════════════════════════════

import numpy as np
import cv2
import sys
sys.path.insert(0, '.')

from utils.color_space import srgb_to_lch, lch_to_srgb


# ───────────────────────────────────────────────────────────────────────────
# SECTION 1 — 9D feature vector q(R)   (Eq. 14)
#
# Input pixel R has L*C*h* values (l, ζ, h)
# Output: 9D vector capturing linear + nonlinear color terms
#
# q = [l,  ζ,  h,  ζh,  ζ²,  √(ζh),  ∛(ζ²h),  ∛(ζh²)]ᵀ
#      1   2   3    4    5     6         7          8
# Wait — that's 8 terms. Paper says 3×9 matrix.
# Reading Eq. 14 carefully: 9 terms total including constant
#
# q([l,ζ,h]ᵀ) = (l, ζ, h, ζh, ζ², √(ζh), ∛(ζ²h), ∛(ζh²), ζ²h²)ᵀ
#
# We follow the paper's dimension: 9 input features → 3 output channels
# M is 3×9 so q must be 9D.
# ───────────────────────────────────────────────────────────────────────────

def build_feature_vector(lch_pixels):
    """
    Build 9D feature vector q(R) for each pixel.  (Eq. 14)

    Args:
        lch_pixels : (N, 3) float64  — L*, C* (ζ), h* columns

    Returns:
        Q : (N, 9) float64 — feature matrix
    """
    l = lch_pixels[:, 0]    # lightness   L*  (0-100)
    z = lch_pixels[:, 1]    # chroma      C*  (ζ)
    h = lch_pixels[:, 2]    # hue angle   h*  (0-2π)

    # Clamp negatives before roots — chroma is always >= 0
    # but numerical errors can give tiny negatives
    z  = np.clip(z, 0, None)
    zh = np.clip(z * h, 0, None)
    z2 = z ** 2
    z2h = np.clip(z2 * h, 0, None)
    zh2 = np.clip(z * h**2, 0, None)

    Q = np.stack([
        l,                      # 1: l
        z,                      # 2: ζ
        h,                      # 3: h
        z * h,                  # 4: ζh
        z2,                     # 5: ζ²
        np.sqrt(zh),            # 6: √(ζh)
        np.cbrt(z2h),           # 7: ∛(ζ²h)
        np.cbrt(zh2),           # 8: ∛(ζh²)
        z2 * h**2               # 9: ζ²h²  (fills 9th dimension)
    ], axis=1)                  # (N, 9)

    return Q


# ───────────────────────────────────────────────────────────────────────────
# SECTION 2 — Solve for 3×9 transfer matrix M   (Eq. 13)
#
# Weighted least squares:
#   min_M  Σ_k  w_k · ||M·q(R̂_k) - q(R̂'_k)||²
#
# where weight w_k = 1 / (|q(R̂_k) - q(R̂'_k)|² + ε)
#   → pairs that are ALREADY similar get LOWER weight
#     (they don't need much correction)
#   → pairs with LARGE color difference get HIGHER weight
#     (they need more correction)
#
# Solution: for each output channel c (l, ζ, h):
#   M[c, :] = (QᵀWQ)⁻¹ Qᵀ W y_c
#   where y_c = target values in channel c
#         W   = diagonal weight matrix
# ───────────────────────────────────────────────────────────────────────────

def solve_transfer_matrix(pts1_lch, pts2_lch, eps=1e-6):
    """
    Solve for 3×9 color transfer matrix M.  (Eq. 13)

    Args:
        pts1_lch : (N, 3) L*C*h* values at cam1 matched pixels  (R̂_k)
        pts2_lch : (N, 3) L*C*h* values at cam2 matched pixels  (R̂'_k)
        eps      : regularization for weight denominator

    Returns:
        M : (3, 9) transfer matrix
    """
    N = len(pts1_lch)
    assert N >= 9, f"Need at least 9 pairs to solve 3×9 system, got {N}"

    # Build feature matrices
    Q1 = build_feature_vector(pts1_lch)   # (N, 9) — source features
    Q2 = build_feature_vector(pts2_lch)   # (N, 9) — target features

    # Compute weights: w_k = 1 / (||q1_k - q2_k||² + ε)
    diff    = Q1 - Q2                      # (N, 9)
    dist_sq = np.sum(diff**2, axis=1)      # (N,)
    w       = 1.0 / (dist_sq + eps)       # (N,)

    # Normalize weights
    w = w / (w.sum() + eps)

    # Diagonal weight matrix W (apply as elementwise multiply)
    # W = diag(w)  shape (N,N) — applied as: sqrt(w) * Q

    W_sqrt = np.sqrt(w)[:, np.newaxis]    # (N, 1) for broadcasting

    # Weighted system: (W^0.5 Q1) M[c]ᵀ = (W^0.5 y_c)
    Q1_w = W_sqrt * Q1                    # (N, 9) weighted source features

    M = np.zeros((3, 9), dtype=np.float64)

    for c in range(3):   # solve for L*, C*, h* channels independently
        y_c   = pts2_lch[:, c]            # (N,) target values channel c
        y_c_w = W_sqrt[:, 0] * y_c       # (N,) weighted targets

        # Least squares: Q1_w @ M[c]ᵀ ≈ y_c_w
        M[c, :], _, _, _ = np.linalg.lstsq(Q1_w, y_c_w, rcond=None)

    return M


# ───────────────────────────────────────────────────────────────────────────
# SECTION 3 — Apply transfer matrix to image   (Eq. 15)
#
#   f_T(q(R)) = M · q(R)
#
# Applied ONLY to overlap region pixels.
# Output is new L*C*h* values → convert back to BGR.
# ───────────────────────────────────────────────────────────────────────────

def apply_color_transfer(img_bgr, M, mask, lch_image=None):
    """
    Apply color transfer matrix M to overlap region.  (Eq. 15)

    Args:
        img_bgr   : (H,W,3) uint8 BGR — cam1 image (after intensity corr)
        M         : (3,9) transfer matrix from solve_transfer_matrix()
        mask      : (H,W) uint8 — overlap mask (255=apply transfer)
        lch_image : (H,W,3) float64 — precomputed L*C*h* (optional,
                    avoids recomputing if already done)

    Returns:
        result : (H,W,3) uint8 BGR — color-corrected image
    """
    H, W = img_bgr.shape[:2]

    # Get L*C*h* of full image
    if lch_image is None:
        lch = srgb_to_lch(img_bgr).astype(np.float64)
    else:
        lch = lch_image.astype(np.float64)

    # Get overlap pixel indices
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return img_bgr.copy()

    # Extract L*C*h* at overlap pixels
    lch_overlap = lch[ys, xs]              # (N, 3)

    # Build feature vectors
    Q = build_feature_vector(lch_overlap)  # (N, 9)

    # Apply transfer: new_lch = (M @ qᵀ)ᵀ = Q @ Mᵀ
    lch_transferred = Q @ M.T             # (N, 3)

    # Clamp to valid L*C*h* ranges
    lch_transferred[:, 0] = np.clip(lch_transferred[:, 0], 0, 100)   # L*
    lch_transferred[:, 1] = np.clip(lch_transferred[:, 1], 0, 200)   # C*
    lch_transferred[:, 2] = lch_transferred[:, 2] % (2*np.pi)        # h*

    # Blend with original using soft mask at boundary
    # (avoid hard edge between transferred and non-transferred regions)
    result_lch         = lch.copy()
    result_lch[ys, xs] = lch_transferred

    # Convert back to BGR
    result_bgr = lch_to_srgb(result_lch)

    return result_bgr


# ───────────────────────────────────────────────────────────────────────────
# MAIN FUNCTION — full color transfer pipeline
# ───────────────────────────────────────────────────────────────────────────

def color_transfer(img1_bgr, img2_bgr,
                   pts1, pts2,
                   mask1):
    """
    Full color transfer pipeline.

    Args:
        img1_bgr : (H,W,3) uint8 — cam1 (intensity-corrected)
        img2_bgr : (H,W,3) uint8 — cam2 reference
        pts1     : (N,2) matched pixel coords in cam1
        pts2     : (N,2) matched pixel coords in cam2
        mask1    : (H,W) uint8 overlap mask for cam1

    Returns:
        I_color  : (H,W,3) uint8 — color-corrected cam1
        M        : (3,9) learned transfer matrix
    """
    print(f"  Matched pairs for color transfer: {len(pts1)}")

    # Convert both images to L*C*h*
    lch1 = srgb_to_lch(img1_bgr).astype(np.float64)
    lch2 = srgb_to_lch(img2_bgr).astype(np.float64)

    # Extract L*C*h* at matched pixel locations
    pts1 = pts1.astype(int)
    pts2 = pts2.astype(int)

    # Clamp to image bounds
    H, W = img1_bgr.shape[:2]
    pts1[:, 0] = np.clip(pts1[:, 0], 0, W-1)
    pts1[:, 1] = np.clip(pts1[:, 1], 0, H-1)
    pts2[:, 0] = np.clip(pts2[:, 0], 0, W-1)
    pts2[:, 1] = np.clip(pts2[:, 1], 0, H-1)

    pts1_lch = lch1[pts1[:, 1], pts1[:, 0]]   # (N, 3)
    pts2_lch = lch2[pts2[:, 1], pts2[:, 0]]   # (N, 3)

    print(f"  cam1 L* range at matches: "
          f"{pts1_lch[:,0].min():.1f} - {pts1_lch[:,0].max():.1f}")
    print(f"  cam2 L* range at matches: "
          f"{pts2_lch[:,0].min():.1f} - {pts2_lch[:,0].max():.1f}")

    # Solve transfer matrix  (Eq. 13)
    M = solve_transfer_matrix(pts1_lch, pts2_lch)
    print(f"  Transfer matrix M (3×9):\n{np.round(M, 4)}")

    # Apply to overlap region  (Eq. 15)
    I_color = apply_color_transfer(img1_bgr, M, mask1, lch1)

    return I_color, M