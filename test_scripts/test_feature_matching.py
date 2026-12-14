import cv2
import numpy as np
import os
import sys
sys.path.insert(0, '.')

from utils.feature_matching import find_correspondences, visualize_matches

CAM1_DIR = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam1"
CAM2_DIR = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam2"

img1 = cv2.imread(os.path.join(CAM1_DIR, sorted(os.listdir(CAM1_DIR))[0]))
img2 = cv2.imread(os.path.join(CAM2_DIR, sorted(os.listdir(CAM2_DIR))[0]))

center1 = np.array([1612.0, 1617.0])
center2 = np.array([1612.0, 1617.0])

print("Finding correspondences...")
pts1, pts2, mask1, mask2 = find_correspondences(
    img1, img2, center1, center2
)

print(f"\nFinal matched pairs: {len(pts1)}")

if len(pts1) > 0:
    visualize_matches(img1, img2, pts1, pts2,
                      out_path="test_matches.png")

    # Save overlap masks
    scale = 0.15
    cv2.imwrite("test_mask1.png",
                cv2.resize(mask1, (0,0), fx=scale, fy=scale))
    cv2.imwrite("test_mask2.png",
                cv2.resize(mask2, (0,0), fx=scale, fy=scale))

print("Done.")