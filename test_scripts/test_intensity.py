"""Intensity compensation (Eq. 9-12) on shot pairs.  Usage: python test_scripts/test_intensity.py [n_shots] [fit_region]"""
import glob, re, sys, os
import numpy as np, cv2
sys.path.insert(0, '.')
from calibration.rig import DualFisheye
from photometric.intensity_model import intensity_compensation

IMG = "/home/user/Downloads/MeetingRoom_In/meetingroom/fisheyeimages"
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
region = sys.argv[2] if len(sys.argv) > 2 else "overlap"
mode = sys.argv[3] if len(sys.argv) > 3 else "per_m"
rig = DualFisheye("calib.json")
f1 = {int(re.search(r"_(\d+)_fisheye1", f).group(1)): f for f in glob.glob(f"{IMG}/cam1/*.png")}
f2 = {int(re.search(r"_(\d+)_fisheye2", f).group(1)): f for f in glob.glob(f"{IMG}/cam2/*.png")}
ids = sorted(set(f1) & set(f2)); ids = ids[::max(1, len(ids) // n)][:n]
os.makedirs("check_out", exist_ok=True)
print(f"fit_region={region} gain_mode={mode}\n shot | mean(l2-l1) before -> after | phi-profile rms before -> after | dl range | guard hit")
for i, sid in enumerate(ids):
    a, b = cv2.imread(f1[sid]), cv2.imread(f2[sid])
    Ic, info = intensity_compensation(a, b, rig, fit_region=region, gain_mode=mode)
    bf, af, pr = info["overlap_diff_before"], info["overlap_diff_after"], info["overlap_diff_predicted"]
    print(f" {sid:4d} | {bf[0]:+6.2f} -> {af[0]:+6.2f} | {info['prof_rms_before']:5.2f} -> {info['prof_rms_after']:5.2f} | "
          f"{info['dl_range'][0]:+6.1f}..{info['dl_range'][1]:+6.1f} | {info['guard_hit_frac']*100:.2f}%")
    if i == 0:
        print("   b :", np.round(info["b"], 1)); print("   b':", np.round(info["b_ref"], 1)); print("   g :", np.round(info["g"], 3))
        s = 0.2
        r = info["ratio_field"]; vis = np.clip((r - 0.5) / 1.0 * 255, 0, 255).astype(np.uint8)
        vis = cv2.applyColorMap(cv2.resize(vis, (653, 653)), cv2.COLORMAP_VIRIDIS)
        row = np.hstack([cv2.resize(x, (653, 653)) for x in (a, Ic, b)] + [vis])
        cv2.imwrite(f"check_out/intensity_{region}_{mode}_{sid}.png", row)
        print(f"   saved check_out/intensity_{region}_{mode}_{sid}.png  (target | corrected | reference | ratio field 0.5..1.5)")
