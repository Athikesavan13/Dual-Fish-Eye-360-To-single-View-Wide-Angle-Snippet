"""
Calibrate the dev stand-in dataset (paper Eq. 2-3 per lens + lens-to-lens rotation) and write calib.json (schema 3).
Run from repo root:  python3 test_scripts/run_calibration.py
The logic lives in calibration/calibrate.py (main.py --colmap ... calls the same function).
"""
import sys
sys.path.insert(0, '.')
from calibration.calibrate import calibrate_from_colmap

ROOT = "/home/user/Downloads/MeetingRoom_In/meetingroom"
calibrate_from_colmap(f"{ROOT}/model", f"{ROOT}/fisheyeimages", "calib.json")
