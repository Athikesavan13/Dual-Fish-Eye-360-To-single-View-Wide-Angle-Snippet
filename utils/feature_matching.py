import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

DEVICE         = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SUPERPOINT_SIZE = 1024

print(f"[feature_matching] Using device: {DEVICE}")

_extractor = SuperPoint(max_num_keypoints=4096).eval().to(DEVICE)
_matcher   = LightGlue(features="superpoint").eval().to(DEVICE)


def get_overlap_mask(image_shape, center,
                     radius_fraction_min=0.85,
                     radius_fraction_max=1.0):
    """
    Binary mask for overlap ring (85-100% of fisheye radius).
    Returns (H,W) uint8  255=overlap  0=outside
    """
    H, W   = image_shape[:2]
    u0, v0 = center
    max_r  = min(W, H) / 2.0
    r_min  = radius_fraction_min * max_r
    r_max  = radius_fraction_max * max_r

    ys, xs = np.mgrid[0:H, 0:W]
    dist   = np.sqrt((xs - u0)**2 + (ys - v0)**2)

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[(dist >= r_min) & (dist <= r_max)] = 255
    return mask


def _crop_overlap_region(image, center, r_min_frac=0.85, r_max_frac=1.0):
    """
    Crop a tight bounding box around the overlap ring.
    Returns cropped image, crop offset (x0, y0), and scale factor.
    """
    H, W   = image.shape[:2]
    u0, v0 = center
    max_r  = min(W, H) / 2.0
    r_max  = int(r_max_frac * max_r)

    # Bounding box of the full fisheye circle
    x0 = max(0, int(u0 - r_max))
    y0 = max(0, int(v0 - r_max))
    x1 = min(W, int(u0 + r_max))
    y1 = min(H, int(v0 + r_max))

    cropped = image[y0:y1, x0:x1]

    # Resize to SUPERPOINT_SIZE
    ch, cw  = cropped.shape[:2]
    scale   = SUPERPOINT_SIZE / max(ch, cw)
    new_h   = int(ch * scale)
    new_w   = int(cw * scale)
    resized = cv2.resize(cropped, (new_w, new_h))

    return resized, (x0, y0), scale


def _apply_ring_mask_on_crop(gray_crop, center, crop_offset,
                              scale, r_min_frac=0.85, r_max_frac=1.0):
    """
    Zero out pixels outside the overlap ring on the cropped+resized image.
    """
    H, W   = gray_crop.shape[:2]
    x0, y0 = crop_offset
    u0, v0 = center

    # Center in crop coordinates (scaled)
    cu = (u0 - x0) * scale
    cv = (v0 - y0) * scale

    # Original image max radius, scaled
    orig_max_r = min(3264, 3264) / 2.0    # hardcoded for this dataset
    r_min = r_min_frac * orig_max_r * scale
    r_max = r_max_frac * orig_max_r * scale

    ys, xs = np.mgrid[0:H, 0:W]
    dist   = np.sqrt((xs - cu)**2 + (ys - cv)**2)

    mask_crop = np.ones((H, W), dtype=np.float32)
    mask_crop[(dist < r_min) | (dist > r_max)] = 0.0
    gray_crop *= mask_crop

    return gray_crop


def _to_tensor(gray_float):
    """Convert (H,W) float32 numpy to (1,1,H,W) GPU tensor."""
    return torch.from_numpy(gray_float)[None, None].to(DEVICE)


def find_correspondences(img1, img2, center1, center2,
                         overlap_min=0.85, overlap_max=1.0):
    """
    Find matching pixels between cam1 and cam2 in overlap region.

    Returns:
        pts1  : (N,2) pixel coords in cam1 at FULL resolution
        pts2  : (N,2) pixel coords in cam2 at FULL resolution
        mask1 : (H,W) overlap mask cam1
        mask2 : (H,W) overlap mask cam2
    """
    # Full-res overlap masks (for downstream use)
    mask1 = get_overlap_mask(img1.shape, center1, overlap_min, overlap_max)
    mask2 = get_overlap_mask(img2.shape, center2, overlap_min, overlap_max)
    print(f"  Overlap pixels: {(mask1>0).sum()} (cam1)  {(mask2>0).sum()} (cam2)")

    # Crop overlap ring + resize for SuperPoint
    crop1, offset1, scale1 = _crop_overlap_region(img1, center1,
                                                   overlap_min, overlap_max)
    crop2, offset2, scale2 = _crop_overlap_region(img2, center2,
                                                   overlap_min, overlap_max)

    # To grayscale float
    gray1 = cv2.cvtColor(crop1, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gray2 = cv2.cvtColor(crop2, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Zero out non-overlap ring pixels
    gray1 = _apply_ring_mask_on_crop(gray1, center1, offset1, scale1,
                                      overlap_min, overlap_max)
    gray2 = _apply_ring_mask_on_crop(gray2, center2, offset2, scale2,
                                      overlap_min, overlap_max)

    t1 = _to_tensor(gray1)
    t2 = _to_tensor(gray2)

    with torch.no_grad():
        feats1 = _extractor.extract(t1)
        feats2 = _extractor.extract(t2)
        print(f"  Keypoints: {feats1['keypoints'].shape[1]} (cam1)  "
              f"{feats2['keypoints'].shape[1]} (cam2)")

        matches_out = _matcher({"image0": feats1, "image1": feats2})

    feats1, feats2, matches_out = [
        rbd(x) for x in [feats1, feats2, matches_out]
    ]

    kpts1   = feats1["keypoints"].cpu().numpy()
    kpts2   = feats2["keypoints"].cpu().numpy()
    matches = matches_out["matches"].cpu().numpy()
    scores  = matches_out["scores"].cpu().numpy()
    print(f"  LightGlue matches: {len(matches)}")

    if len(matches) == 0:
        return np.array([]), np.array([]), mask1, mask2

    pts1_crop = kpts1[matches[:, 0]].astype(np.float32)
    pts2_crop = kpts2[matches[:, 1]].astype(np.float32)

    # ── Scale back to full resolution ─────────────────────────────────
    # crop coords → full image coords
    pts1 = pts1_crop / scale1 + np.array(offset1)   # (x0,y0)
    pts2 = pts2_crop / scale2 + np.array(offset2)

    # Score filter — keep top 90%
    score_thresh = np.percentile(scores, 10)
    keep  = scores >= score_thresh
    pts1  = pts1[keep].astype(np.float32)
    pts2  = pts2[keep].astype(np.float32)
    print(f"  After score filter: {len(pts1)} matches")

    return pts1, pts2, mask1, mask2


def visualize_matches(img1, img2, pts1, pts2,
                      out_path="test_matches.png",
                      n_draw=100, scale=0.15):
    s1 = cv2.resize(img1, (0,0), fx=scale, fy=scale)
    s2 = cv2.resize(img2, (0,0), fx=scale, fy=scale)

    n = min(n_draw, len(pts1))
    for i in range(n):
        p1 = (int(pts1[i,0]*scale), int(pts1[i,1]*scale))
        p2 = (int(pts2[i,0]*scale), int(pts2[i,1]*scale))
        color = tuple(np.random.randint(100,255,3).tolist())
        cv2.circle(s1, p1, 4, color, -1)
        cv2.circle(s2, p2, 4, color, -1)

    combined = np.hstack([s1, s2])
    cv2.imwrite(out_path, combined)
    print(f"  Saved → {out_path}")