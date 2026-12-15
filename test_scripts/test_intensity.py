import cv2
import numpy as np
import json
import os
import sys
sys.path.insert(0, '.')

from utils.feature_matching import get_overlap_mask
from photometric.intensity_model import intensity_compensation

# Load calib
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

print("Running intensity compensation...")
I_c, delta_map = intensity_compensation(
    img1, img2, c1, a1, c2, a2,
    mask1, mask2,
    sh_order=3,
    sample_step=15,
    lp_kernel=101
)

# Save results
scale = 0.2
orig  = cv2.resize(img1, (0,0), fx=scale, fy=scale)
corr  = cv2.resize(I_c,  (0,0), fx=scale, fy=scale)
ref   = cv2.resize(img2, (0,0), fx=scale, fy=scale)

cv2.putText(orig, "cam1 original", (5,20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
cv2.putText(corr, "cam1 corrected", (5,20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
cv2.putText(ref,  "cam2 reference", (5,20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

combined = np.hstack([orig, corr, ref])
cv2.imwrite("test_intensity_result.png", combined)

# Delta map visualization
d_vis = np.clip(
    (delta_map - delta_map.min()) /
    (delta_map.max() - delta_map.min() + 1e-8) * 255, 0, 255
).astype(np.uint8)
cv2.imwrite("test_delta_map.png",
            cv2.resize(d_vis, (0,0), fx=scale, fy=scale))

print(f"\nDelta map range: {delta_map.min():.3f} to {delta_map.max():.3f}")
print("Saved → test_intensity_result.png  (orig | corrected | reference)")
print("Saved → test_delta_map.png")
