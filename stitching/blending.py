"""
Stage 3g - multiband (Laplacian pyramid) blending of the warped target and the reference along the seam
(paper: "the multi-band blending algorithm [25], [33] is applied", Burt & Adelson).

  L_k(out) = G_k(mask) * L_k(A) + (1 - G_k(mask)) * L_k(B),   out = collapse(L(out))
so each frequency band is blended over a width proportional to its wavelength: fine detail switches at the seam, low frequencies
(brightness, colour) are mixed over ~2^levels px.  [Laplacian pyramids are used here ONLY for blending, not for intensity modelling.]

Panorama specifics:
 * the longitude wraps: columns are padded with the opposite edge before building the pyramids (so the result is shift-equivariant
   around the cylinder), rows are padded by replication;
 * only the rows near the seam are blended; elsewhere the mask is binary and the pixel is copied;
 * ADAPTATION: each image is first extended into its invalid area by the nearest valid pixel, otherwise the black outside the lens image
   bleeds into the low-frequency bands near the seam (levels = 5 mixes over ~64 px, the seam is only 30 px from the lens edge).
"""
import numpy as np
import cv2


def fill_invalid(img, valid):
    """Replace invalid pixels by the colour of the nearest valid pixel (so no black enters the blend)."""
    if valid.all():
        return img
    inv = (~valid).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(valid)
    # labels of valid pixels are 1..K in scan order of the zero pixels of `inv`
    lut_y = np.zeros(labels.max() + 1, np.int32); lut_x = np.zeros(labels.max() + 1, np.int32)
    lab_valid = labels[ys, xs]
    lut_y[lab_valid], lut_x[lab_valid] = ys, xs
    return img[lut_y[labels], lut_x[labels]]


def _gauss_pyr(a, levels):
    p = [a]
    for _ in range(levels):
        p.append(cv2.pyrDown(p[-1]))
    return p


def _lap_pyr(a, levels):
    g = _gauss_pyr(a, levels)
    lap = [g[i] - cv2.pyrUp(g[i + 1], dstsize=(g[i].shape[1], g[i].shape[0])) for i in range(levels)]
    return lap + [g[-1]]


def multiband_blend(A, B, mask, levels=5, margin=None):
    """
    A, B uint8 BGR panoramas (already extended into their invalid areas), mask (H,W) in {0,1} (1 = A) with ONE transition per column.
    Returns uint8 BGR.  Rows more than `margin` (default 2^levels * 3) away from every seam position are copied, the rest is blended.
    """
    H, W = mask.shape
    margin = margin if margin is not None else (2 ** levels) * 3
    seam = (mask.astype(np.int32).sum(0))                                   # rows above the seam are 1: seam row ~ count of ones
    lo, hi = max(0, int(seam.min()) - margin), min(H, int(seam.max()) + margin)
    out = np.where(mask[..., None] > 0, A, B).copy()
    if hi <= lo:
        return out
    pad = (2 ** levels) * 2
    def wrap_pad(x):
        x = np.concatenate([x[:, -pad:], x, x[:, :pad]], 1)
        return cv2.copyMakeBorder(x, pad, pad, 0, 0, cv2.BORDER_REPLICATE)
    sl = slice(lo, hi)
    a = wrap_pad(A[sl].astype(np.float32)); b = wrap_pad(B[sl].astype(np.float32))
    m = wrap_pad(mask[sl].astype(np.float32))
    la, lb, gm = _lap_pyr(a, levels), _lap_pyr(b, levels), _gauss_pyr(m, levels)
    blended = [gm[i][..., None] * la[i] + (1 - gm[i][..., None]) * lb[i] for i in range(levels + 1)]
    res = blended[-1]
    for i in range(levels - 1, -1, -1):
        res = cv2.pyrUp(res, dstsize=(blended[i].shape[1], blended[i].shape[0])) + blended[i]
    res = res[pad:-pad, pad:-pad]
    out[sl] = np.clip(res + 0.5, 0, 255).astype(np.uint8)
    return out
