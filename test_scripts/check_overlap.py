import cv2
import numpy as np
import os
import sys
sys.path.insert(0, '.')

CAM1_DIR = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam1"
CAM2_DIR = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam2"

img1 = cv2.imread(os.path.join(CAM1_DIR, sorted(os.listdir(CAM1_DIR))[0]))
img2 = cv2.imread(os.path.join(CAM2_DIR, sorted(os.listdir(CAM2_DIR))[0]))

scale = 0.15
s1 = cv2.resize(img1, (0,0), fx=scale, fy=scale)
s2 = cv2.resize(img2, (0,0), fx=scale, fy=scale)

H, W = s1.shape[:2]
cx, cy = int(1612*scale), int(1617*scale)

# Draw rings at different radius fractions
max_r = int(min(W,H)/2)
for frac, color, label in [
    (0.5,  (255,0,0),   "50%"),
    (0.65, (0,255,0),   "65%"),
    (0.75, (0,165,255), "75%"),
    (0.85, (0,0,255),   "85%"),
    (0.95, (255,0,255), "95%"),
]:
    r = int(frac * max_r)
    cv2.circle(s1, (cx,cy), r, color, 1)
    cv2.circle(s2, (cx,cy), r, color, 1)
    cv2.putText(s1, label, (cx+r+2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)

combined = np.hstack([s1, s2])
cv2.imwrite("check_overlap_rings.png", combined)
print("Saved → check_overlap_rings.png")
print("Look at the image and tell me which ring contains the overlap region")
print("(where both cam1 and cam2 see the same scene content)")
