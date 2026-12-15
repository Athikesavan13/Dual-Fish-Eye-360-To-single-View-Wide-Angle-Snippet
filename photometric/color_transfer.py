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
def apply_color_transfer(img_bgr, M, mask, pts1,
                         lch_image=None, band_deg=25.0):
    """
    Apply color transfer ONLY near matched keypoint locations.
    Uses a soft feathered mask around the matched region.

    Args:
        img_bgr   : (H,W,3) uint8 BGR
        M         : (3,9) transfer matrix
        mask      : (H,W) uint8 overlap ring mask
        pts1      : (N,2) matched pixel coords in cam1
                    — defines WHERE to apply transfer
        lch_image : (H,W,3) precomputed L*C*h* (optional)
        band_deg  : azimuth half-width to apply transfer (degrees)

    Returns:
        result : (H,W,3) uint8 BGR
    """
    H, W = img_bgr.shape[:2]

    if lch_image is None:
        lch = srgb_to_lch(img_bgr).astype(np.float64)
    else:
        lch = lch_image.astype(np.float64)

    # Build application mask — only near matched points
    # Restrict to left+right seam bands (where matches are)
    apply_mask = np.zeros((H, W), dtype=np.uint8)

    if len(pts1) > 0:
        # Draw circles around each matched point
        for pt in pts1.astype(int):
            u, v = pt[0], pt[1]
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(apply_mask, (u, v), 80, 255, -1)

        # Intersect with overlap ring mask
        apply_mask = cv2.bitwise_and(apply_mask, mask)

        # Feather the mask edge for smooth blending
        apply_mask_f = cv2.GaussianBlur(
            apply_mask.astype(np.float32), (61, 61), 0
        ) / 255.0   # 0-1 float blend weight

    else:
        apply_mask_f = np.zeros((H, W), dtype=np.float32)

    # Get pixels to transfer
    ys, xs = np.where(apply_mask > 0)
    if len(ys) == 0:
        return img_bgr.copy()

    lch_overlap = lch[ys, xs]              # (N, 3)
    Q           = build_feature_vector(lch_overlap)   # (N, 9)
    lch_new     = Q @ M.T                 # (N, 3) transferred values

    # Clamp to valid L*C*h* ranges — TIGHT clamps
    lch_new[:, 0] = np.clip(lch_new[:, 0], 0.0,   100.0)   # L*
    lch_new[:, 1] = np.clip(lch_new[:, 1], 0.0,   150.0)   # C*
    lch_new[:, 2] = lch_new[:, 2] % (2 * np.pi)            # h*

    # Build transferred lch image
    lch_result         = lch.copy()
    lch_result[ys, xs] = lch_new

    # Convert both to BGR
    bgr_transferred = lch_to_srgb(lch_result)

    # Feathered blend: result = weight*transferred + (1-weight)*original
    weight    = apply_mask_f[:, :, np.newaxis]   # (H,W,1)
    img_f     = img_bgr.astype(np.float64)
    trans_f   = bgr_transferred.astype(np.float64)
    blended   = weight * trans_f + (1.0 - weight) * img_f
    result    = np.clip(blended, 0, 255).astype(np.uint8)

    return result


def color_transfer(img1_bgr, img2_bgr, pts1, pts2, mask1):
    """
    Full color transfer pipeline.
    """
    print(f"  Matched pairs for color transfer: {len(pts1)}")

    if len(pts1) < 9:
        print("  Warning: too few matches for color transfer, skipping")
        return img1_bgr.copy(), np.zeros((3, 9))

    lch1 = srgb_to_lch(img1_bgr).astype(np.float64)
    lch2 = srgb_to_lch(img2_bgr).astype(np.float64)

    # Extract L*C*h* at matched locations
    pts1i = pts1.astype(int)
    pts2i = pts2.astype(int)
    H, W  = img1_bgr.shape[:2]

    pts1i[:, 0] = np.clip(pts1i[:, 0], 0, W-1)
    pts1i[:, 1] = np.clip(pts1i[:, 1], 0, H-1)
    pts2i[:, 0] = np.clip(pts2i[:, 0], 0, W-1)
    pts2i[:, 1] = np.clip(pts2i[:, 1], 0, H-1)

    pts1_lch = lch1[pts1i[:, 1], pts1i[:, 0]]
    pts2_lch = lch2[pts2i[:, 1], pts2i[:, 0]]

    print(f"  cam1 L* at matches: "
          f"{pts1_lch[:,0].min():.1f}–{pts1_lch[:,0].max():.1f}")
    print(f"  cam2 L* at matches: "
          f"{pts2_lch[:,0].min():.1f}–{pts2_lch[:,0].max():.1f}")

    # Solve M  (Eq. 13)
    M = solve_transfer_matrix(pts1_lch, pts2_lch)
    print(f"  M diagonal: {np.round(np.diag(M[:,:3]), 4)}")

    # Apply only near matched points with feathering  (Eq. 15)
    I_color = apply_color_transfer(
        img1_bgr, M, mask1, pts1, lch1
    )

    return I_color, M