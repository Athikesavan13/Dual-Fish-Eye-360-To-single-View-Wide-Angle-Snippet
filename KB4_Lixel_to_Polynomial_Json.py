import numpy as np
import json
import argparse

def fit_eq2_coeffs(fx, k, R_NORM, theta_max, n=2000):
    k1, k2, k3, k4 = k
    thetas = np.linspace(1e-6, theta_max, n)
    d      = thetas + k1*thetas**3 + k2*thetas**5 + k3*thetas**7 + k4*thetas**9
    r_norm = fx * d / R_NORM

    p = np.polyfit(r_norm, thetas, deg=5)
    a = p[::-1]  # a1..a6

    theta_pred = sum(a[i] * r_norm**i for i in range(6))
    rms = np.sqrt(np.mean((theta_pred - thetas)**2))
    dd = 1 + 3*k1*thetas**2 + 5*k2*thetas**4 + 7*k3*thetas**6 + 9*k4*thetas**8
    if dd.min() <= 0:
        raise SystemExit(f"KB4 curve is not monotonic before theta={np.degrees(theta_max):.0f} deg; use a smaller --theta-max-deg")
    r_at_90 = float(r_norm[-1] * R_NORM)   # radius at theta_max
    print(f"  fit RMS: {rms*1000:.4f} mrad  ({np.degrees(rms):.5f} deg)")
    print(f"  image_circle_radius: {r_at_90:.2f} px")
    return a.tolist(), float(r_at_90)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input",  help="path to KB4 calibration JSON")
    parser.add_argument("output", help="path to write converted Eq.2 JSON")
    parser.add_argument("--rnorm", type=float, default=1000.0, help="R_NORM value (default 1000)")
    parser.add_argument("--theta-max-deg", type=float, default=100.0, help="fit range = half field of view in degrees; must be >90 so the two lenses overlap (default 100)")
    parser.add_argument("--rim-margin-px", type=float, default=45.0, help="width (px) of the vignetted lens rim, measured from the brightness profile of Lixel K1 frames "
                        "(steady to r~1420 px, falls sharply beyond ~1440 px); stitcher photometric fits and colour gate ignore it. Remeasure for another lens (default 45)")
    parser.add_argument("--nsamples", type=int, default=2000, help="fit sample points (default 2000)")
    args = parser.parse_args()

    with open(args.input) as f:
        kb4 = json.load(f)

    R_NORM = args.rnorm
    TM = np.radians(args.theta_max_deg)
    c0 = kb4["camera_0"]
    c1 = kb4["camera_1"]

    fx0, fy0, cx0, cy0 = c0["intrinsic"]
    fx1, fy1, cx1, cy1 = c1["intrinsic"]
    k0 = c0["distortion"]
    k1 = c1["distortion"]
    W  = c0["image_width"]
    H  = c0["image_height"]

    # R_rel: top-left 3×3 of camera_1 pose (column-major flat list)
    p = c1["camera_pose"]
    R_rel = [[p[0], p[1], p[2]],
             [p[4], p[5], p[6]],
             [p[8], p[9], p[10]]]

    print("Lens 1 (camera_0):")
    a0, r0 = fit_eq2_coeffs(fx0, k0, R_NORM, TM, args.nsamples)

    print("Lens 2 (camera_1):")
    a1, r1 = fit_eq2_coeffs(fx1, k1, R_NORM, TM, args.nsamples)

    out = {
        "schema": 3,
        "model": "paper Eq.2: theta = sum a_i (r/R_NORM)^(i-1)",
        "R_NORM": R_NORM,
        "image_size": [W, H],
        "lens1": {
            "center": [cx0, cy0],
            "coeffs": a0,
            "image_circle_radius": r0,
            "theta_max_rad": float(TM),
            "fov_deg": 2 * args.theta_max_deg
        },
        "lens2": {
            "center": [cx1, cy1],
            "coeffs": a1,
            "image_circle_radius": r1,
            "theta_max_rad": float(TM),
            "fov_deg": 2 * args.theta_max_deg
        },
        "rim_margin_px": args.rim_margin_px,
        "R_rel_lens1_to_lens2": R_rel
    }

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()