import numpy as np
import json
import sys
sys.path.insert(0, '.')

from calibration.fisheye_model import project_point, unproject_point

# ── Use COLMAP params directly as final calibration ───────────────────────
# No LM needed — COLMAP already optimized across 106 images
c1 = np.array([1612.0, 1617.0])
a1 = np.array([0.0, 1002.5976, 0.0, 34.4474, 0.0, -17.8473])

c2 = np.array([1612.0, 1617.0])
a2 = np.array([0.0, 1001.3754, 0.0, 36.1373, 0.0, -23.5128])

L  = float(np.linalg.norm(c1 - c2))   # baseline (≈ 0 since COLMAP gives same center)

# ── Save to calib.json ────────────────────────────────────────────────────
calib = {
    "lens1": {"center": c1.tolist(), "coeffs": a1.tolist()},
    "lens2": {"center": c2.tolist(), "coeffs": a2.tolist()},
    "baseline_L": L,
    "image_size": [3264, 3264]
}
with open("calib.json", "w") as f:
    json.dump(calib, f, indent=2)

print("Saved → calib.json")
print(json.dumps(calib, indent=2))

# ── Validate: unproject → reproject ──────────────────────────────────────
test_pixel = np.array([800.0, 800.0])
theta, phi = unproject_point(test_pixel, c1, a1)
reprojected = project_point(
    [np.sin(theta)*np.cos(phi),
     np.sin(theta)*np.sin(phi),
     np.cos(theta)],
    c1, a1
)
err = np.linalg.norm(reprojected - test_pixel)
print(f"\nValidation — pixel (800, 800):")
print(f"  theta = {np.degrees(theta):.4f} deg")
print(f"  phi   = {np.degrees(phi):.4f} deg")
print(f"  reprojection error = {err:.8f} px  (should be < 0.001)")