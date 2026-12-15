import cv2
import numpy as np
import json
import os
import sys
sys.path.insert(0, '.')

from utils.feature_matching import find_correspondences, get_overlap_mask
from photometric.intensity_model import intensity_compensation
from photometric.color_transfer import color_transfer

with open("calib.json") as f:
    calib = json.load(f)

c1 = np.array(calib["lens1"]["center"])
a1 = np.array(calib["lens1"]["coeffs"])
c2 = np.array(calib["lens2"]["center"])
a2 = np.array(calib["lens2"]["coeffs"])

CAM1 = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam1"
CAM2 = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam2"

img1 = cv2.imread(os.path.join(CAM1, sorted(os.listdir(CAM1))[0]))
img2 = cv2.imread(os.path.join(CAM2, sorted(os.listdir(CAM2))[0]))

mask1 = get_overlap_mask(img1.shape, c1, 0.85, 1.0)
mask2 = get_overlap_mask(img2.shape, c2, 0.85, 1.0)

# Step 1: intensity compensation
print("Step 1: Intensity compensation...")
I_c, _ = intensity_compensation(
    img1, img2, c1, a1, c2, a2,
    mask1, mask2, sh_order=3, sample_step=15
)

# Step 2: feature matching
print("\nStep 2: Feature matching...")
pts1, pts2, _, _ = find_correspondences(img1, img2, c1, c2)

# Step 3: color transfer via histogram matching
print("\nStep 3: Color transfer (histogram matching)...")
from photometric.color_transfer import color_transfer_histogram

I_color = color_transfer_histogram(
    I_c, img2,
    c1, a1, c2, a2,
    mask1
)

# Save comparison
scale = 0.2
s_orig  = cv2.resize(img1,    (0,0), fx=scale, fy=scale)
s_int   = cv2.resize(I_c,     (0,0), fx=scale, fy=scale)
s_color = cv2.resize(I_color, (0,0), fx=scale, fy=scale)
s_ref   = cv2.resize(img2,    (0,0), fx=scale, fy=scale)

for img, label in [(s_orig,  "original"),
                   (s_int,   "intensity"),
                   (s_color, "color"),
                   (s_ref,   "cam2 ref")]:
    cv2.putText(img, label, (5,20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

combined = np.hstack([s_orig, s_int, s_color, s_ref])
cv2.imwrite("test_color_transfer.png", combined)
print("\nSaved → test_color_transfer.png")
print("Left to right: original | intensity corrected | color corrected | cam2 ref")
