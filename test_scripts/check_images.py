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

# Label them
cv2.putText(s1, "CAM1 (fisheye1)", (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
cv2.putText(s2, "CAM2 (fisheye2)", (10,30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

# Draw optical center
cx, cy = int(1612*scale), int(1617*scale)
max_r  = int(min(s1.shape[1], s1.shape[0]) / 2)
cv2.circle(s1, (cx,cy), 3, (0,0,255), -1)
cv2.circle(s2, (cx,cy), 3, (0,0,255), -1)

# Draw overlap ring (85-100%)
cv2.circle(s1, (cx,cy), int(0.85*max_r), (0,165,255), 1)
cv2.circle(s1, (cx,cy), int(1.00*max_r), (0,165,255), 1)
cv2.circle(s2, (cx,cy), int(0.85*max_r), (0,165,255), 1)
cv2.circle(s2, (cx,cy), int(1.00*max_r), (0,165,255), 1)

combined = np.hstack([s1, s2])
cv2.imwrite("check_images.png", combined)
print("Saved → check_images.png")
print(f"img1 shape: {img1.shape}")
print(f"img2 shape: {img2.shape}")

# Check if images look similar or different
# Sample pixels at same location
sample_pts = [(1612,1617), (800,800), (2400,800), (800,2400), (2400,2400)]
print("\nPixel comparison at same locations:")
print(f"{'Location':<20} {'cam1 (BGR)':<25} {'cam2 (BGR)':<25} {'diff'}")
for u,v in sample_pts:
    p1 = img1[v,u].tolist()
    p2 = img2[v,u].tolist()
    diff = np.linalg.norm(np.array(p1)-np.array(p2))
    print(f"  ({u},{v}){'':10} {str(p1):<25} {str(p2):<25} {diff:.1f}")
