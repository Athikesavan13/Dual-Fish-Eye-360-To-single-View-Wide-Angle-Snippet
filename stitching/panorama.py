"""
Stage 3b - baseline panorama: photometric compensation (step 2) + plain feathered blend, NO mesh warp.
This is the "before" picture that stages 3c-3e (mesh deformation) must improve, and the fallback output.
Not in the paper (the paper blends with seam carving + multiband blending, stage 3f-3g); feathering is my placeholder.
"""
import numpy as np
import cv2

from photometric.intensity_model import intensity_compensation
from photometric import color_transfer as ct
from utils.color_space import srgb_to_lch, lch_to_lab


def feather_weights(E):
    """
    Weight of lens 1 on the panorama grid.  Lens-1-only cells -> 1, lens-2-only -> 0, in the overlap
    d1/(d1+d2) where d_i is the distance (cells) to the nearest cell lens i cannot see, so the weight ramps
    continuously across the overlap.  Longitude wraps, so the masks are tiled horizontally before the transform.
    """
    def dist(valid):
        m = valid.astype(np.uint8)
        t = cv2.distanceTransform(np.tile(m, (1, 3)), cv2.DIST_L2, 5)
        return t[:, E.W:2 * E.W]
    d1, d2 = dist(E.valid1), dist(E.valid2)
    w = np.where(E.overlap, d1 / np.maximum(d1 + d2, 1e-6), E.valid1.astype(np.float32))
    return w.astype(np.float32)


def overlap_profile_rms(pa, pb, E, nb=36, sigma_cells=10, rim_margin_px=None):
    """
    Colour disagreement of two panorama strips over the overlap, parallax-robust: smooth both, take the mean Lab difference
    vector per azimuth bin (scene content and the small ring misalignment average out over theta), RMS over bins.
    Evaluated on the CORE overlap (rim_margin_px away from both lens edges): the vignetted rims are not scene colour.
    """
    ov = E.core_overlap(rim_margin_px)
    sm = lambda x: cv2.GaussianBlur(x, (0, 0), sigma_cells)
    la = lch_to_lab(srgb_to_lch(sm(pa)[ov][None])[0]); lb = lch_to_lab(srgb_to_lch(sm(pb)[ov][None])[0])
    xx = np.nonzero(ov)[1]
    b = np.minimum((xx / E.W * nb).astype(int), nb - 1)
    prof = np.array([(la - lb)[b == k].mean(0) for k in range(nb) if (b == k).sum() > 20])
    if prof.size == 0:                       # no usable overlap cells: cannot measure -> nan, so the gate `after <= before` is False and colour transfer is not applied
        return float("nan")
    return float(np.sqrt((prof ** 2).sum(1).mean()))


def photometric_correct(img1, img2, rig, E, color="auto", min_gain_de=0.5):
    """
    Step-2 pipeline on lens 1 (target) against lens 2 (reference).
    Intensity (Eq. 9-12) at original resolution; colour transfer (Eq. 13-15) applied on the panorama cells lens 1 sees
    (a per-pixel colour map commutes with resampling).
    color: True  = always apply colour transfer, False = never,
           "auto" = ADAPTATION safety gate, two conditions: (1) held-out cross-validation (azimuth-sector folds) lowers
                    the pair dE76 by >= min_gain_de versus doing nothing, AND (2) the smoothed overlap colour disagreement
                    (overlap_profile_rms) does not get worse.  Reason: on the dev data (no real colour cast) the
                    unconditional transfer made the overlap worse in 3 of 6 shots, and condition (1) alone still let one
                    through (pair dE improved 9.5 -> 8.2 while ring-level agreement worsened 3.9 -> 6.2).
    Returns (lens-1 panorama strip, info).
    """
    Ic, ii = intensity_compensation(img1, img2, rig)
    p1 = E.warp1(Ic)
    info = dict(intensity=ii, n_color_pairs=0, color_applied=False, gate=None)
    if color:
        m = ct.find_color_matches(Ic, img2, rig)
        info["n_color_pairs"] = m["n_kept"]
        use = m["n_kept"] >= 30
        if use and color == "auto":
            ident, model, nt = ct.heldout_gain(m["src_lch"], m["tgt_lch"], m["phi_deg"])
            info["gate"] = (ident, model, nt)
            use = np.isfinite(ident) and (ident - model) >= min_gain_de
        if use:
            lut = ct.ColorLUT(m["src_lch"], m["tgt_lch"])
            cand = p1.copy()
            v = E.valid1
            cand[v] = ct.lch_to_bgr(lut.transform(ct.bgr_to_lch(cand[v])))
            if color == "auto":
                p2 = E.warp2(img2)
                before, after = overlap_profile_rms(p1, p2, E), overlap_profile_rms(cand, p2, E)
                info["ring_gate"] = (before, after)
                use = after <= before
            if use:
                p1 = cand
                info["color_applied"] = True
    return p1, info


def blend(p1, p2, w1):
    out = w1[..., None] * p1.astype(np.float32) + (1 - w1[..., None]) * p2.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def baseline_panorama(img1, img2, rig, E, photometric=True):
    """Returns (panorama uint8 BGR, dict(p1, p2, w1, info))."""
    p2 = E.warp2(img2)
    if photometric:
        p1, info = photometric_correct(img1, img2, rig, E)
    else:
        p1, info = E.warp1(img1), {}
    w1 = feather_weights(E)
    return blend(p1, p2, w1), dict(p1=p1, p2=p2, w1=w1, info=info)
