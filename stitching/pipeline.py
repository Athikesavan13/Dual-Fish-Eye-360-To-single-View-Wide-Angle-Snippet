"""
Stage 3h - the whole image stitching pipeline (paper Sec. III-C) for one pair of fisheye photos:

  step 2 photometric compensation of lens 1  ->  3a equirectangular warps  ->  3c features  ->  3d mesh deformation (Eq. 16-21)
  ->  3e render the warped target  ->  3f seam (Eq. 26)  ->  3g multiband blending.

Fallbacks (flagged in info): fewer than `min_features` matches -> identity warp (the baseline of stage 3b); no closed seam inside the allowed region
-> the 3b feathered blend.
"""
import time
import numpy as np
import cv2

from stitching.mesh import Mesh
from stitching.features import find_features
from stitching.mesh_deformation import Structure, solve_mesh, inverse_map, render, feature_residuals
from stitching.seam_carving import seam_cost_map, find_seam, seam_allowed, seam_mask
from stitching.blending import multiband_blend, fill_invalid
from stitching.panorama import photometric_correct, feather_weights, blend


def stitch_pair(img1, img2, rig, E, mesh=None, lam1=2.0, seam_margin=30, levels=5, photometric=True, min_features=30, matcher="sift", p1p2=None):
    """
    img1 = target (lens 1), img2 = reference (lens 2), BGR uint8 fisheye photos.  E = EquirectMaps(rig).
    p1p2: optional precomputed (lens-1 panorama after photometric correction, lens-2 panorama) to skip the step-2 work.
    Returns (panorama BGR uint8, info dict with timings in seconds and the intermediate images under 'parts').
    """
    mesh = mesh or Mesh(E.W, E.H, 30, 60)
    info, T = {}, {}
    t = time.time()
    if p1p2 is not None:
        p1, p2 = p1p2
    else:
        p1 = photometric_correct(img1, img2, rig, E)[0] if photometric else E.warp1(img1)
        p2 = E.warp2(img2)
    T["photometric+equirect"] = time.time() - t

    t = time.time()
    m = find_features(p1, p2, E, matcher=matcher)
    info["n_features"] = m["n_gated"]
    T["features"] = time.time() - t

    t = time.time()
    if m["n_gated"] >= min_features:
        u = solve_mesh(mesh, Structure(mesh, cv2.cvtColor(p1, cv2.COLOR_BGR2GRAY), E.valid1), m["src"], m["dst"])
        info["warp"] = "mesh"
        info["feature_residual_px"] = float(np.median(feature_residuals(mesh, u, m["src"], m["dst"])))
    else:
        u = np.zeros((mesh.rows + 1, mesh.cols, 2)); info["warp"] = "skipped (too few features)"
    T["mesh"] = time.time() - t

    t = time.time()
    ph, vh = render(p1, E.valid1, inverse_map(mesh, u))
    T["render"] = time.time() - t

    t = time.time()
    rows = np.nonzero(E.overlap.any(1))[0]
    y0, y1 = rows[0] - 2, rows[-1] + 3
    try:
        seam, cost = find_seam(seam_cost_map(ph, p2, seam_allowed(E, vh, seam_margin))[y0:y1], lam1=lam1)
        mask = seam_mask((E.H, E.W), seam, y0)
        info["seam"] = "eq26"; info["seam_rows"] = seam + y0
    except ValueError:
        mask = None; info["seam"] = "fallback: feathered blend (no closed seam)"
    T["seam"] = time.time() - t

    t = time.time()
    if mask is None:
        pano = blend(ph, p2, feather_weights(E))
        keep = E.valid1 | E.valid2
    else:
        pano = multiband_blend(fill_invalid(ph, vh), fill_invalid(p2, E.valid2), mask, levels=levels)
        keep = ((mask == 1) & vh) | ((mask == 0) & E.valid2)
    pano[~keep] = 0
    T["blend"] = time.time() - t
    info["time"] = T
    info["parts"] = dict(p1=p1, p2=p2, ph=ph, vh=vh, mask=mask, u=u, keep=keep)
    return pano, info
