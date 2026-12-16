"""
Stage 3c - feature correspondences between the target panorama I_T (lens 1) and the reference panorama I'_T (lens 2) in the
overlap region (paper Sec. III-C: "A feature extraction method [28] is applied to find the corresponding feature points F_k
and F'_k of the k-th mesh patch").  The paper cites [28] without the text I have; the matcher is therefore swappable.

ADAPTATION: the default matcher is OpenCV SIFT (mutual nearest neighbour + ratio test) on the equirectangular strips.
The repo's utils/feature_matching.py (LightGlue on raw fisheye crops) needs torch, which is not installed here; add it by
registering a function with the same signature in MATCHERS.

ADAPTATION [tuned on the dev data, sweep in PROGRESS.md 3c]: SIFT contrastThreshold 0.01 (the default 0.04 finds only 9-73
matches per shot in this low-contrast, vignetted indoor scene; 0.01 finds 166-288 with the same median displacement) and a
30 px margin from the usable lens edges (100 px, used for the photometric fit, leaves the matcher a 2-degree strip).

Matches are then gated against the local displacement (median per azimuth sector): two panoramas of a calibrated rig differ by a
smooth field (small calibration/parallax offset), so matches far from the local median are outliers.
"""
import numpy as np
import cv2

MATCHERS = {}


def register_matcher(name):
    def deco(fn):
        MATCHERS[name] = fn
        return fn
    return deco


@register_matcher("sift")
def sift_matcher(g1, g2, mask, nfeatures=8000, ratio=0.8, contrast=0.01):
    """g1, g2 uint8 gray panoramas, mask uint8 (255 = search here). Returns pts1 (N,2), pts2 (N,2), score (N,) = 1 - ratio."""
    ys = np.nonzero(mask.any(1))[0]
    y0, y1 = ys[0], ys[-1] + 1                                     # crop to the rows that contain the overlap (speed)
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=contrast)
    k1, d1 = sift.detectAndCompute(np.ascontiguousarray(g1[y0:y1]), mask[y0:y1])
    k2, d2 = sift.detectAndCompute(np.ascontiguousarray(g2[y0:y1]), mask[y0:y1])
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    m12 = bf.knnMatch(d1, d2, k=2)
    m21 = {m.queryIdx: m.trainIdx for m in bf.match(d2, d1)}
    a, b, sc = [], [], []
    for pr in m12:
        if len(pr) < 2 or pr[0].distance > ratio * pr[1].distance:
            continue
        if m21.get(pr[0].trainIdx) != pr[0].queryIdx:
            continue
        a.append(k1[pr[0].queryIdx].pt); b.append(k2[pr[0].trainIdx].pt); sc.append(1 - pr[0].distance / pr[1].distance)
    p1, p2 = np.array(a, np.float64).reshape(-1, 2), np.array(b, np.float64).reshape(-1, 2)
    p1[:, 1] += y0; p2[:, 1] += y0
    return p1, p2, np.array(sc)


def wrap_dx(dx, W):
    return (dx + W / 2) % W - W / 2


def gate_by_local_median(p1, p2, W, tol_cells, n_sectors=24):
    """Keep matches whose displacement (p2 - p1) is within tol_cells of the median displacement of their azimuth sector
    (neighbouring sectors included, so a sector with few matches borrows from its neighbours)."""
    d = p2 - p1
    d[:, 0] = wrap_dx(d[:, 0], W)
    sec = np.minimum((p1[:, 0] / W * n_sectors).astype(int), n_sectors - 1)
    keep = np.zeros(len(p1), bool)
    gmed = np.median(d, 0) if len(d) else np.zeros(2)
    for s in range(n_sectors):
        near = (np.abs(((sec - s + n_sectors // 2) % n_sectors) - n_sectors // 2) <= 1)
        med = np.median(d[near], 0) if near.sum() >= 8 else gmed
        mine = sec == s
        keep[mine] = np.hypot(*(d[mine] - med).T) <= tol_cells
    return keep


def cap_per_patch(mesh, p1, score, per_patch=6):
    """Keep at most `per_patch` best-scored matches per mesh patch so textured patches do not dominate Eq. 21."""
    patch, _, _ = mesh.locate(p1)
    order = np.argsort(-score)
    cnt = {}
    keep = np.zeros(len(p1), bool)
    for k in order:
        c = cnt.get(patch[k], 0)
        if c < per_patch:
            keep[k] = True; cnt[patch[k]] = c + 1
    return keep


def find_features(p1, p2, E, matcher="sift", tol_deg=1.0, erode_px=12, margin_px=30, **kw):
    """
    p1 = I_T (lens-1 panorama, BGR), p2 = I'_T (lens-2 panorama). Returns dict(src (N,2) F_k in I_T, dst (N,2) F'_k in I'_T,
    score, n_raw, n_gated).  Matching is restricted to the overlap, away from the vignetted rims (margin_px from the usable
    edge of either lens), where features are unreliable.
    """
    core = E.core_overlap(margin_px) if margin_px else E.overlap
    mask = cv2.erode(core.astype(np.uint8), np.ones((erode_px, erode_px), np.uint8)) * 255
    g1, g2 = cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY), cv2.cvtColor(p2, cv2.COLOR_BGR2GRAY)
    a, b, sc = MATCHERS[matcher](g1, g2, mask, **kw)
    keep = gate_by_local_median(a, b, E.W, tol_deg / E.deg_per_cell()) if len(a) else np.zeros(0, bool)
    return dict(src=a[keep], dst=b[keep], score=sc[keep], n_raw=len(a), n_gated=int(keep.sum()))
