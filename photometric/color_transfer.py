"""
Colour transfer  (paper Sec. III-B, Eq. 13-15), applied to the intensity-corrected target I_c.

  Eq. 14: q([l, z, h]) = [l, z, h, z*h, z^2, h^2, sqrt(z*h), cbrt(z^2*h), cbrt(z*h^2)]        (9-D)
  Eq. 13: for a pixel R of I_c:  min_{f_T} sum_k  1/||q(R_k) - q(R)||^2 * ||f_T(q(R_k)) - R'_k||^2
  Eq. 15: f_T(q(R)) = M q(R),  M is 3x9, solved by weighted least squares (so M depends on the colour of R)

Paper-silent choices (all ADAPTATION, each a parameter):
  [N]  l, z, h are normalised by 100, 150, 2*pi before building q (distances in Eq. 13 would otherwise be
       dominated by the large-range channels).
  [T]  Eq. 13 as printed compares f_T(q(R_k)) (3-D) with q(R'_k) (9-D); we regress onto R'_k = (l, z, h) (3-D).
  [E]  weights use 1/(||dq||^2 + eps); defaults eps=1, ridge=0.1 were the best held-out setting (see PROGRESS.md).
  [R]  ridge towards the identity colour map M0 (out = in): lam * ||M - M0||^2, so a colour far from every
       match is left (nearly) unchanged instead of extrapolating.
  [G]  M depends only on the colour of R, so it is solved on a 3-D colour grid and trilinearly interpolated.
"""
import numpy as np
import cv2

from utils.color_space import srgb_to_lch, lch_to_srgb, lch_to_lab

SCALE = np.array([100.0, 150.0, 2 * np.pi])
M0 = np.zeros((3, 9)); M0[0, 0] = M0[1, 1] = M0[2, 2] = 1.0       # identity colour map in q-space


def normalise(lch):
    return np.asarray(lch, dtype=np.float64) / SCALE


def denormalise(n):
    return np.asarray(n, dtype=np.float64) * SCALE


def feature_map(n):
    """Eq. 14 on normalised (N,3) [l, z, h] -> (N,9)."""
    l, z, h = n[:, 0], np.clip(n[:, 1], 0, None), np.clip(n[:, 2], 0, None)
    return np.stack([l, z, h, z * h, z ** 2, h ** 2,
                     np.sqrt(z * h), np.cbrt(z ** 2 * h), np.cbrt(z * h ** 2)], axis=1)


def solve_M(q_query, Q_src, Y_tgt, eps=1.0, ridge=0.1):
    """
    Eq. 13 for G query features q_query (G,9): returns M (G,3,9).
    Q_src (N,9): q(R_k) of the target-image matches; Y_tgt (N,3): normalised (l,z,h) of the reference matches.
    """
    d2 = ((Q_src[None, :, :] - q_query[:, None, :]) ** 2).sum(-1)          # (G,N)
    w = 1.0 / (d2 + eps)
    w /= w.sum(1, keepdims=True)
    A = np.einsum("gn,ni,nj->gij", w, Q_src, Q_src) + ridge * np.eye(9)[None]
    B = np.einsum("gn,ni,nc->gic", w, Q_src, Y_tgt) + ridge * M0.T[None]
    return np.linalg.solve(A, B).transpose(0, 2, 1)                         # (G,3,9)


def transform_exact(lch, src_lch, tgt_lch, eps=1.0, ridge=0.1, chunk=2000):
    """f_T for each colour in lch (N,3), solving Eq. 13 exactly per colour. Returns (N,3) L*C*h*."""
    Qs, Yt = feature_map(normalise(src_lch)), normalise(tgt_lch)
    out = np.empty((len(lch), 3))
    for i in range(0, len(lch), chunk):
        q = feature_map(normalise(lch[i:i + chunk]))
        M = solve_M(q, Qs, Yt, eps, ridge)
        out[i:i + chunk] = np.einsum("gij,gj->gi", M, q)
    return _clamp(denormalise(out))


def _clamp(lch):
    lch = lch.copy()
    lch[:, 0] = np.clip(lch[:, 0], 0, 100)
    lch[:, 1] = np.clip(lch[:, 1], 0, 200)
    lch[:, 2] = np.mod(lch[:, 2], 2 * np.pi)
    return lch


class ColorLUT:
    """[G] M on a regular (l, z, h) grid of the normalised colour cube; transform() interpolates trilinearly."""

    def __init__(self, src_lch, tgt_lch, grid=(17, 17, 25), eps=1.0, ridge=0.1):
        self.grid = grid
        ax = [np.linspace(0, 1, n) for n in grid]
        # z only reaches ~0.9 (chroma 135/150) in practice; keep the full cube, it is cheap
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        Qs, Yt = feature_map(normalise(src_lch)), normalise(tgt_lch)
        self.M = solve_M(feature_map(G), Qs, Yt, eps, ridge).reshape(grid + (3, 9))

    def transform(self, lch, chunk=500000):
        out = np.empty((len(lch), 3))
        g = np.array(self.grid) - 1
        for s in range(0, len(lch), chunk):
            n = np.clip(normalise(lch[s:s + chunk]), 0, 1)
            q = feature_map(n)
            f = n * g
            i0 = np.minimum(np.floor(f).astype(int), g - 1)
            t = f - i0
            acc = np.zeros((len(n), 3))
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        wgt = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                        M = self.M[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
                        acc += wgt[:, None] * np.einsum("nij,nj->ni", M, q)
            out[s:s + chunk] = acc
        return _clamp(denormalise(out))


def bgr_to_lch(bgr_pixels):
    """(N,3) uint8 BGR -> (N,3) L*C*h*."""
    return srgb_to_lch(np.ascontiguousarray(bgr_pixels, dtype=np.uint8)[None])[0]


def lch_to_bgr(lch):
    return lch_to_srgb(lch[None])[0]


def apply_to_image(img_bgr, transform, rows=256):
    """Apply a colour transform (lch (N,3) -> lch (N,3)) to a whole image, row-chunked."""
    out = np.empty_like(img_bgr)
    for r in range(0, img_bgr.shape[0], rows):
        blk = img_bgr[r:r + rows]
        h, w = blk.shape[:2]
        lch = srgb_to_lch(blk).reshape(-1, 3)
        out[r:r + rows] = lch_to_srgb(transform(lch).reshape(h, w, 3))
    return out


# ──────────────────────────── correspondences in the overlap ────────────────────────────
def find_color_matches(img1_bgr, img2_bgr, rig, step_deg=0.05, gate_deg=0.8, patch=9, max_de=50.0):
    """
    Matched pixel pairs (R_k in I_c, R'_k in I') in the overlap, found on the shared-sphere strip
    (calibration/rig.py), so the two lenses are compared in the same geometry.
    SIFT, mutual nearest neighbour + ratio test; matches are gated on displacement relative to the median
    displacement (the ring has a near-constant parallax/extrapolation offset, see PROGRESS.md);
    colours are 'patch'x'patch' means at the ORIGINAL-resolution pixels; pairs with deltaE76 > max_de are dropped.
    Returns dict(src_lch (N,3), tgt_lch (N,3), phi_deg (N,), n_raw, n_gated, n_kept).
    """
    S = rig.overlap_strip(step_deg)
    g1 = cv2.cvtColor(cv2.remap(img1_bgr, S["px1"][..., 0], S["px1"][..., 1], cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(cv2.remap(img2_bgr, S["px2"][..., 0], S["px2"][..., 1], cv2.INTER_LINEAR), cv2.COLOR_BGR2GRAY)
    mask = cv2.erode(S["valid"].astype(np.uint8), np.ones((15, 15))) * 255
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(g1, mask)
    k2, d2 = sift.detectAndCompute(g2, mask)
    empty = dict(src_lch=np.zeros((0, 3)), tgt_lch=np.zeros((0, 3)), phi_deg=np.zeros(0), n_raw=0, n_gated=0, n_kept=0)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return empty
    bf = cv2.BFMatcher(cv2.NORM_L2)
    back = {m[0].queryIdx: m[0].trainIdx for m in bf.knnMatch(d2, d1, k=1)}
    pts = []
    for pair in bf.knnMatch(d1, d2, k=2):
        if len(pair) < 2 or pair[0].distance > 0.75 * pair[1].distance:
            continue
        a, b = pair[0].queryIdx, pair[0].trainIdx
        if back.get(b) == a:
            pts.append((k1[a].pt, k2[b].pt))
    if not pts:
        return empty
    P1 = np.array([p[0] for p in pts]); P2 = np.array([p[1] for p in pts])
    disp = (P2 - P1) * step_deg
    disp[:, 0] = (disp[:, 0] + 180) % 360 - 180
    med = np.median(disp, 0)
    keep = np.hypot(*(disp - med).T) < gate_deg
    n_raw, n_gated = len(pts), int(keep.sum())
    P1, P2 = P1[keep], P2[keep]
    # original-resolution pixel positions of the matched points
    def orig(P, px):
        x = np.clip(np.round(P[:, 0]).astype(int), 0, px.shape[1] - 1)
        y = np.clip(np.round(P[:, 1]).astype(int), 0, px.shape[0] - 1)
        return np.round(px[y, x]).astype(int)
    o1, o2 = orig(P1, S["px1"]), orig(P2, S["px2"])
    b1 = cv2.blur(img1_bgr, (patch, patch)); b2 = cv2.blur(img2_bgr, (patch, patch))
    c1 = b1[o1[:, 1], o1[:, 0]]; c2 = b2[o2[:, 1], o2[:, 0]]
    src, tgt = bgr_to_lch(c1), bgr_to_lch(c2)
    de = np.linalg.norm(lch_to_lab(src) - lch_to_lab(tgt), axis=1)
    ok = de <= max_de
    return dict(src_lch=src[ok], tgt_lch=tgt[ok], phi_deg=(P1[:, 0] * step_deg)[ok], n_raw=n_raw, n_gated=n_gated, n_kept=int(ok.sum()))


def delta_e76(lch_a, lch_b):
    return np.linalg.norm(lch_to_lab(np.asarray(lch_a)) - lch_to_lab(np.asarray(lch_b)), axis=1)


def heldout_gain(src_lch, tgt_lch, phi_deg, eps=1.0, ridge=0.1, sectors=6, min_train=30):
    """
    ADAPTATION (safety gate, not in the paper): does the Eq. 13 transfer beat doing nothing on pairs it has NOT seen?
    Folds = azimuth sectors, so test pairs come from a different part of the ring than the training pairs (random folds
    leak neighbouring keypoints; see PROGRESS.md).  Returns (identity_dE, model_dE, n_test): mean dE76 pooled over folds.
    """
    sec = (np.asarray(phi_deg) // (360.0 / sectors)).astype(int) % sectors
    ident, model = [], []
    for k in range(sectors):
        te, tr = sec == k, sec != k
        if te.sum() < 5 or tr.sum() < min_train:
            continue
        ident.append(delta_e76(src_lch[te], tgt_lch[te]))
        model.append(delta_e76(transform_exact(src_lch[te], src_lch[tr], tgt_lch[tr], eps, ridge), tgt_lch[te]))
    if not ident:
        return np.nan, np.nan, 0
    ident, model = np.concatenate(ident), np.concatenate(model)
    return float(ident.mean()), float(model.mean()), int(len(ident))
