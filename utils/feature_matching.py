import cv2
import numpy as np
import torch
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

# ── Device setup ──────────────────────────────────────────────────────────
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[feature_matching] Using device: {DEVICE}")

# ── Load models once at import time ───────────────────────────────────────
_extractor = SuperPoint(max_num_keypoints=4096).eval().to(DEVICE)
_matcher   = LightGlue(features="superpoint").eval().to(DEVICE)


# Function 1 — get_overlap_mask()

# What it does: Creates a black/white image marking which pixels are in the overlap region.

# How:

# For every pixel (u,v) in the image:
#   dist = distance from optical center (u0,v0)
#   if  75% of radius < dist < 100% of radius:
#       mask = white (255)   ← overlap ring
#   else:
#       mask = black (0)     ← not overlap

# Used by: find_correspondences() to restrict keypoint detection to overlap only.


def get_overlap_mask(image_shape, center,
                     radius_fraction_min=0.75,
                     radius_fraction_max=1.0):
    """
    Binary mask for the overlap ring of the fisheye circle.
    Overlap = outer ring between 75%-100% of fisheye radius.

    Returns: (H,W) uint8  255=overlap  0=outside
    """
    H, W    = image_shape[:2]
    u0, v0  = center
    max_r   = min(W, H) / 2.0
    r_min   = radius_fraction_min * max_r
    r_max   = radius_fraction_max * max_r

    ys, xs  = np.mgrid[0:H, 0:W]
    dist    = np.sqrt((xs - u0)**2 + (ys - v0)**2)

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[(dist >= r_min) & (dist <= r_max)] = 255
    return mask


# Function 2 — _to_tensor()

# What it does: Converts a BGR image to a GPU tensor that SuperPoint can process.

# Steps:

# BGR image (uint8)
#     ↓  cv2 BGR → Gray
# grayscale (uint8)
#     ↓  / 255.0
# grayscale (float32,  0-1)
#     ↓  zero out pixels where mask=0
# masked grayscale
#     ↓  torch.from_numpy()[None, None]
# tensor shape (1, 1, H, W) on GPU

# Why grayscale: SuperPoint was trained on grayscale images — it doesn't use color.

# Why [None, None]: PyTorch expects (batch, channels, H, W) — the two None add those two dimensions.



def _to_tensor(image_bgr, mask=None):
    """
    Convert BGR uint8 image to float32 grayscale tensor [1,1,H,W] on GPU.
    Optionally zero out pixels outside mask.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = gray.astype(np.float32) / 255.0

    if mask is not None:
        gray[mask == 0] = 0.0           # suppress non-overlap region

    tensor = torch.from_numpy(gray)[None, None].to(DEVICE)   # (1,1,H,W)
    return tensor



# Function 3 — find_correspondences() ← MAIN FUNCTION

# What it does: Full pipeline — takes two images, returns matched pixel pairs.

# Steps inside:

# Step 1: build overlap mask for img1 and img2
#               ↓
# Step 2: convert both to GPU tensors (_to_tensor)
#               ↓
# Step 3: SuperPoint extracts keypoints + descriptors from both
#               ↓
# Step 4: LightGlue matches them → index pairs + scores
#               ↓
# Step 5: convert index pairs to pixel coordinates
#               ↓
# Step 6: filter by score (drop bottom 10%)
#               ↓
# return pts1, pts2, mask1, mask2

# What it returns:

# pts1  : (N,2) pixel coords in cam1  ← R̂_k  in paper Eq.13
# pts2  : (N,2) pixel coords in cam2  ← R̂'_k in paper Eq.13
# mask1 : overlap mask for cam1
# mask2 : overlap mask for cam2


def find_correspondences(img1, img2, center1, center2,
                         overlap_min=0.75, overlap_max=1.0):
    """
    Find matching pixels between cam1 and cam2 in overlap region
    using SuperPoint + LightGlue on GPU.

    Args:
        img1, img2  : (H,W,3) uint8 BGR
        center1/2   : (u0,v0) optical centers from calib.json

    Returns:
        pts1  : (N,2) float32 — pixel coords in cam1   (R̂_k  in paper Eq.13)
        pts2  : (N,2) float32 — pixel coords in cam2   (R̂'_k in paper Eq.13)
        mask1 : (H,W) uint8  — overlap mask cam1
        mask2 : (H,W) uint8  — overlap mask cam2
    """
    # Build overlap masks
    mask1 = get_overlap_mask(img1.shape, center1, overlap_min, overlap_max)
    mask2 = get_overlap_mask(img2.shape, center2, overlap_min, overlap_max)
    print(f"  Overlap pixels: {(mask1>0).sum()} (cam1)  {(mask2>0).sum()} (cam2)")

    # Convert to GPU tensors — suppress non-overlap regions
    t1 = _to_tensor(img1, mask1)
    t2 = _to_tensor(img2, mask2)

    with torch.no_grad():
        # Extract SuperPoint keypoints + descriptors
        feats1 = _extractor.extract(t1)
        feats2 = _extractor.extract(t2)
        print(f"  Keypoints: {feats1['keypoints'].shape[1]} (cam1)  "
              f"{feats2['keypoints'].shape[1]} (cam2)")

        # LightGlue matching
        matches_out = _matcher({"image0": feats1, "image1": feats2})

    # Extract matched keypoint coordinates
    feats1, feats2, matches_out = [
        rbd(x) for x in [feats1, feats2, matches_out]
    ]

    kpts1   = feats1["keypoints"].cpu().numpy()      # (N1, 2)
    kpts2   = feats2["keypoints"].cpu().numpy()      # (N2, 2)
    matches = matches_out["matches"].cpu().numpy()   # (M, 2) index pairs
    scores  = matches_out["scores"].cpu().numpy()    # (M,)  confidence

    print(f"  LightGlue matches: {len(matches)}")

    if len(matches) == 0:
        return np.array([]), np.array([]), mask1, mask2

    # Get matched pixel coordinates
    pts1 = kpts1[matches[:, 0]].astype(np.float32)
    pts2 = kpts2[matches[:, 1]].astype(np.float32)

    # Optional: filter by confidence score (keep top 90%)
    score_thresh = np.percentile(scores, 10)
    keep = scores >= score_thresh
    pts1, pts2 = pts1[keep], pts2[keep]
    print(f"  After score filter: {len(pts1)} matches")

    return pts1, pts2, mask1, mask2




# Function 4 — visualize_matches()

# What it does: Draws colored dots on matched pixels and saves side-by-side image.

# Steps:

# Scale both images down (15% size — 3264 is too big to view)
# For each match i:
#     draw colored dot at pts1[i] on left image
#     draw same color dot at pts2[i] on right image
# Stack left and right side by side → save PNG




def visualize_matches(img1, img2, pts1, pts2,
                      out_path="test_matches.png",
                      n_draw=100, scale=0.15):
    """
    Draw matched keypoints side by side and save to file.
    """
    s1 = cv2.resize(img1, (0,0), fx=scale, fy=scale)
    s2 = cv2.resize(img2, (0,0), fx=scale, fy=scale)

    n = min(n_draw, len(pts1))
    for i in range(n):
        p1 = (int(pts1[i,0]*scale), int(pts1[i,1]*scale))
        p2 = (int(pts2[i,0]*scale), int(pts2[i,1]*scale))
        color = tuple(np.random.randint(100, 255, 3).tolist())
        cv2.circle(s1, p1, 4, color, -1)
        cv2.circle(s2, p2, 4, color, -1)

    combined = np.hstack([s1, s2])
    cv2.imwrite(out_path, combined)
    print(f"  Saved → {out_path}")