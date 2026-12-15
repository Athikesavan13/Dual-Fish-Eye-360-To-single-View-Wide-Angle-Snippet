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
    With input normalization and outlier filtering.
    """
    # ── Filter outlier pairs ──────────────────────────────────────────
    # Keep only pairs where L* difference is small (< 30)
    # Large L* difference = different scene content, not color cast
    l_diff = np.abs(pts1_lch[:, 0] - pts2_lch[:, 0])
    keep   = l_diff < 30.0
    print(f"    Pairs after L* filter (<30 diff): {keep.sum()} / {len(keep)}")

    if keep.sum() < 9:
        print("    Warning: too few pairs after filtering, using all")
        keep = np.ones(len(pts1_lch), dtype=bool)

    pts1_f = pts1_lch[keep]
    pts2_f = pts2_lch[keep]

    # ── Normalize L* and C* to 0-1 range before solving ──────────────
    l_scale = 100.0
    c_scale = 150.0
    h_scale = 2 * np.pi

    def normalize(lch):
        n = lch.copy()
        n[:, 0] /= l_scale
        n[:, 1] /= c_scale
        n[:, 2] /= h_scale
        return n

    def denormalize(lch):
        d = lch.copy()
        d[:, 0] *= l_scale
        d[:, 1] *= c_scale
        d[:, 2] *= h_scale
        return d

    pts1_n = normalize(pts1_f)
    pts2_n = normalize(pts2_f)

    N = len(pts1_n)

    Q1 = build_feature_vector(pts1_n)   # (N, 9)
    Q2 = build_feature_vector(pts2_n)   # (N, 9)

    # Weights
    diff    = Q1 - Q2
    dist_sq = np.sum(diff**2, axis=1)
    w       = 1.0 / (dist_sq + eps)
    w       = w / (w.sum() + eps)
    W_sqrt  = np.sqrt(w)[:, np.newaxis]

    Q1_w = W_sqrt * Q1

    M_norm = np.zeros((3, 9), dtype=np.float64)
    for c in range(3):
        y_c   = pts2_n[:, c]
        y_c_w = W_sqrt[:, 0] * y_c
        M_norm[c, :], _, _, _ = np.linalg.lstsq(Q1_w, y_c_w, rcond=None)

    # Clamp M to prevent wild extrapolation
    M_norm = np.clip(M_norm, -5.0, 5.0)

    return M_norm, normalize, denormalize


# ───────────────────────────────────────────────────────────────────────────
# SECTION 3 — Apply transfer matrix to image   (Eq. 15)
#
#   f_T(q(R)) = M · q(R)
#
# Applied ONLY to overlap region pixels.
# Output is new L*C*h* values → convert back to BGR.
# ───────────────────────────────────────────────────────────────────────────



def apply_color_transfer(img_bgr, M, mask, pts1,
                         normalize_fn, denormalize_fn,
                         lch_image=None):
    H, W = img_bgr.shape[:2]

    if lch_image is None:
        lch = srgb_to_lch(img_bgr).astype(np.float64)
    else:
        lch = lch_image.astype(np.float64)

    apply_mask = np.zeros((H, W), dtype=np.uint8)
    if len(pts1) > 0:
        for pt in pts1.astype(int):
            u, v = np.clip(pt[0], 0, W-1), np.clip(pt[1], 0, H-1)
            cv2.circle(apply_mask, (u, v), 80, 255, -1)
        apply_mask = cv2.bitwise_and(apply_mask, mask)

    apply_mask_f = cv2.GaussianBlur(
        apply_mask.astype(np.float32), (61, 61), 0
    ) / 255.0

    ys, xs = np.where(apply_mask > 0)
    if len(ys) == 0:
        return img_bgr.copy()

    lch_overlap  = lch[ys, xs]
    lch_norm     = normalize_fn(lch_overlap)
    Q            = build_feature_vector(lch_norm)
    lch_new_norm = Q @ M.T

    # Denormalize
    lch_new = denormalize_fn(lch_new_norm)

    # Clamp
    lch_new[:, 0] = np.clip(lch_new[:, 0], 0.0,  100.0)
    lch_new[:, 1] = np.clip(lch_new[:, 1], 0.0,  150.0)
    lch_new[:, 2] = lch_new[:, 2] % (2 * np.pi)

    lch_result         = lch.copy()
    lch_result[ys, xs] = lch_new

    bgr_transferred = lch_to_srgb(lch_result)

    weight  = apply_mask_f[:, :, np.newaxis]
    blended = weight * bgr_transferred.astype(np.float64) \
            + (1.0 - weight) * img_bgr.astype(np.float64)
    return np.clip(blended, 0, 255).astype(np.uint8)


def color_transfer(img1_bgr, img2_bgr, pts1, pts2, mask1):
    print(f"  Matched pairs: {len(pts1)}")
    if len(pts1) < 9:
        print("  Too few matches, skipping")
        return img1_bgr.copy(), np.zeros((3, 9))

    lch1 = srgb_to_lch(img1_bgr).astype(np.float64)
    lch2 = srgb_to_lch(img2_bgr).astype(np.float64)

    pts1i = np.clip(pts1.astype(int), 0,
                    np.array([img1_bgr.shape[1]-1,
                               img1_bgr.shape[0]-1]))
    pts2i = np.clip(pts2.astype(int), 0,
                    np.array([img2_bgr.shape[1]-1,
                               img2_bgr.shape[0]-1]))

    pts1_lch = lch1[pts1i[:, 1], pts1i[:, 0]]
    pts2_lch = lch2[pts2i[:, 1], pts2i[:, 0]]

    print(f"  cam1 L*: {pts1_lch[:,0].min():.1f}–{pts1_lch[:,0].max():.1f}")
    print(f"  cam2 L*: {pts2_lch[:,0].min():.1f}–{pts2_lch[:,0].max():.1f}")

    M, norm_fn, denorm_fn = solve_transfer_matrix(pts1_lch, pts2_lch)
    print(f"  M[0,:3]={np.round(M[0,:3],3)}  "
        f"M[1,:3]={np.round(M[1,:3],3)}  "
      f"M[2,:3]={np.round(M[2,:3],3)}")

    I_color = apply_color_transfer(
        img1_bgr, M, mask1, pts1, norm_fn, denorm_fn, lch1
    )
    return I_color, M
