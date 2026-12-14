# inspect_colmap.py  (put in dual_fisheye_stitcher/)

import struct
import numpy as np
import os

def read_cameras_binary(path):
    """
    Read COLMAP cameras.bin manually (no pycolmap needed).
    COLMAP binary format:
      uint64 num_cameras
      for each camera:
        uint32 camera_id
        int32  model_id
        uint64 width
        uint64 height
        float64[] params  (number depends on model)
    """
    # COLMAP camera model param counts
    MODEL_PARAMS = {
        0: ("SIMPLE_PINHOLE", 3),   # f, cx, cy
        1: ("PINHOLE", 4),          # fx, fy, cx, cy
        2: ("SIMPLE_RADIAL", 4),    # f, cx, cy, k
        3: ("RADIAL", 5),           # f, cx, cy, k1, k2
        4: ("OPENCV", 8),           # fx,fy,cx,cy,k1,k2,p1,p2
        5: ("OPENCV_FISHEYE", 8),   # fx,fy,cx,cy,k1,k2,k3,k4
        6: ("FULL_OPENCV", 12),
        7: ("FOV", 5),
        8: ("SIMPLE_RADIAL_FISHEYE", 4),
        9: ("RADIAL_FISHEYE", 5),   # f, cx, cy, k1, k2
       10: ("THIN_PRISM_FISHEYE", 12),
    }

    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        print(f"Number of cameras: {num_cameras}")

        for _ in range(num_cameras):
            cam_id  = struct.unpack("<I", f.read(4))[0]
            model_id= struct.unpack("<i", f.read(4))[0]
            width   = struct.unpack("<Q", f.read(8))[0]
            height  = struct.unpack("<Q", f.read(8))[0]

            model_name, num_params = MODEL_PARAMS.get(model_id, ("UNKNOWN", 0))
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))

            cameras[cam_id] = {
                "model"   : model_name,
                "model_id": model_id,
                "width"   : width,
                "height"  : height,
                "params"  : list(params)
            }

            print(f"\nCamera {cam_id}:")
            print(f"  Model  : {model_name} (id={model_id})")
            print(f"  Size   : {width} x {height}")
            print(f"  Params : {params}")

    return cameras


def colmap_to_quintic(camera):
    """
    Convert COLMAP camera params to our quintic model initial guess.
    Works for OPENCV_FISHEYE and RADIAL_FISHEYE models.
    """
    p = camera["params"]
    model = camera["model"]
    W, H = camera["width"], camera["height"]

    if model == "OPENCV_FISHEYE":
        # params: fx, fy, cx, cy, k1, k2, k3, k4
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        k1, k2, k3, k4 = p[4], p[5], p[6], p[7]
        f_mean = (fx + fy) / 2.0
        center = np.array([cx, cy])
        # Map OpenCV fisheye k1..k4 to our quintic a1..a6
        # OpenCV fisheye: theta_d = theta(1 + k1*theta² + k2*theta⁴ + k3*theta⁶ + k4*theta⁸)
        # Our model:      r_tilde = a1 + a2*theta + a3*theta² + ... + a6*theta⁵
        # Approximate mapping:
        coeffs = np.array([0.0, f_mean, 0.0, f_mean*k1, 0.0, f_mean*k2])

    elif model in ("RADIAL_FISHEYE", "SIMPLE_RADIAL_FISHEYE"):
        # params: f, cx, cy, k1, (k2)
        f = p[0]; cx, cy = p[1], p[2]
        k1 = p[3] if len(p) > 3 else 0.0
        k2 = p[4] if len(p) > 4 else 0.0
        center = np.array([cx, cy])
        coeffs = np.array([0.0, f, 0.0, f*k1, 0.0, f*k2])

    elif model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        f_mean = (fx + fy) / 2.0
        center = np.array([cx, cy])
        coeffs = np.array([0.0, f_mean, 0.0, 0.0, 0.0, 0.0])

    else:
        # Fallback: geometric estimate from image size
        radius = min(W, H) / 2.0
        f_init = radius / (np.pi / 2)
        center = np.array([W / 2.0, H / 2.0])
        coeffs = np.array([0.0, f_init, 0.0, 0.0, 0.0, 0.0])
        print(f"  Warning: unknown model {model}, using geometric fallback")

    return center, coeffs


if __name__ == "__main__":
    model_path = "/home/user/Downloads/MeetingRoom_In/meetingroom/model/cameras.bin"

    print("=" * 50)
    print("COLMAP Camera Parameters")
    print("=" * 50)
    cameras = read_cameras_binary(model_path)

    print("\n" + "=" * 50)
    print("Converted to Quintic Model Initial Guess")
    print("=" * 50)
    for cam_id, cam in cameras.items():
        center, coeffs = colmap_to_quintic(cam)
        print(f"\nLens {cam_id}:")
        print(f"  Optical center (u0,v0) : {center}")
        print(f"  Quintic coeffs [a1..a6]: {coeffs}")