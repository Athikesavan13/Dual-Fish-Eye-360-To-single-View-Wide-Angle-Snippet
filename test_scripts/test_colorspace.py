import cv2
import numpy as np
import os
import sys
sys.path.insert(0, '.')
from utils.color_space import srgb_to_lch, lch_to_srgb

CAM1_DIR = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages/cam1"
img_path = sorted(os.listdir(CAM1_DIR))[0]
img = cv2.imread(os.path.join(CAM1_DIR, img_path))
print(f"Input  shape : {img.shape}  dtype={img.dtype}")

# Forward: sRGB → LCh
lch = srgb_to_lch(img)
print(f"LCh    shape : {lch.shape}  dtype={lch.dtype}")
print(f"  L* range   : {lch[...,0].min():.2f} to {lch[...,0].max():.2f}  (expect 0-100)")
print(f"  C* range   : {lch[...,1].min():.2f} to {lch[...,1].max():.2f}  (expect 0-150)")
print(f"  h* range   : {lch[...,2].min():.4f} to {lch[...,2].max():.4f}  (expect 0-2π={2*np.pi:.4f})")

# Inverse: LCh → sRGB
reconstructed = lch_to_srgb(lch)
print(f"\nReconstructed shape : {reconstructed.shape}  dtype={reconstructed.dtype}")

# Error between original and reconstructed
diff = img.astype(np.float64) - reconstructed.astype(np.float64)
print(f"Roundtrip error     : mean={np.abs(diff).mean():.4f}  max={np.abs(diff).max():.4f}  (expect < 1.0)")

# Save reconstructed to verify visually
scale = 0.2
small_orig  = cv2.resize(img,          (0,0), fx=scale, fy=scale)
small_recon = cv2.resize(reconstructed,(0,0), fx=scale, fy=scale)
combined = np.hstack([small_orig, small_recon])
cv2.imwrite("test_colorspace.png", combined)
print("\nSaved → test_colorspace.png")
print("Left = original,  Right = reconstructed (should look identical)")