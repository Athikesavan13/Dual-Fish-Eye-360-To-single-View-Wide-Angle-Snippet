import cv2
import numpy as np

def detect_corners(image, board_shape=(9, 6), square_size_mm=25.0):
    """
    Detect checkerboard corners in a fisheye image.

    Args:
        image         : grayscale or BGR image (numpy array)
        board_shape   : (cols, rows) of inner corners
        square_size_mm: physical size of each square in mm

    Returns:
        obj_points : (N, 3) float32 — 3D world coords (Z=0 plane)
        img_points : (N, 2) float32 — 2D detected pixel coords
        success    : bool
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    cols, rows = board_shape

    # Termination criteria for corner refinement
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # 3D object points: (0,0,0), (25,0,0), (50,0,0) ... in mm
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_mm

    ret, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

    if ret:
        # Refine to sub-pixel accuracy
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        img_points = corners_refined.reshape(-1, 2)
        return objp, img_points, True

    return None, None, False



def collect_calibration_data(image_list, board_shape=(9, 6), square_size_mm=25.0):
    """
    Run corner detection over a list of images (rotation sequence).

    Args:
        image_list : list of numpy arrays (the rotation sequence frames)

    Returns:
        all_obj_points : list of (N,3) arrays — one per successful frame
        all_img_points : list of (N,2) arrays — one per successful frame
    """
    all_obj = []
    all_img = []

    for i, img in enumerate(image_list):
        obj_pts, img_pts, ok = detect_corners(img, board_shape, square_size_mm)
        if ok:
            all_obj.append(obj_pts)
            all_img.append(img_pts)
            print(f"  Frame {i:03d}: {len(img_pts)} corners detected ✓")
        else:
            print(f"  Frame {i:03d}: detection failed ✗")

    print(f"\nTotal usable frames: {len(all_obj)}")
    return all_obj, all_img