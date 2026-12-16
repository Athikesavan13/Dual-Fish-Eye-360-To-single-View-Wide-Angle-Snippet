"""
Calibration of the dual-fisheye rig from a COLMAP model (paper Eq. 2-3 per lens; lens-to-lens rotation from same-shot poses) -> calib.json (schema 3).

This is the logic that used to live, with hard-coded paths, at the top level of test_scripts/run_calibration.py; moved here unchanged so that main.py can call it.
It is a DEV STAND-IN calibration (see PROVENANCE): replace calib.json by the calibration of your real camera, same schema, and skip this step (main.py --calib).
"""
import glob
import json
import cv2
import numpy as np

from .colmap_io import read_cameras, build_lens_observations, relative_rotation, read_points3d
from .fisheye_model import theta_of_r, project_points
from .single_lens import opencv_fisheye_init, calibrate_single_lens, reprojection_stats

PROVENANCE = ("DEV STAND-IN: per-lens Eq.2 fit to COLMAP observations; R_rel from COLMAP same-shot poses. "
              "WARNING: COLMAP observes only theta<=90 deg, so theta in (90, theta_max] (the overlap ring!) is polynomial EXTRAPOLATION, unverified. "
              "Replace with calibration of the real camera, same schema. baseline_L omitted (not measurable from this data).")


def calibrate_from_colmap(model_dir, image_dir, out_path=None, cam_ids=(1, 2), cam_dirs=("cam1", "cam2"), image_size=(3264, 3264),
                          max_pts=60000, seed=0, verbose=True):
    """
    model_dir : COLMAP sparse model folder (cameras.bin, images.bin, points3D.bin) with one camera id per lens.
    image_dir : folder with one sub-folder per lens (cam_dirs) of PNGs, used to measure the image-circle radius.
    Returns the calibration dict; writes it to out_path (JSON) when given.
    """
    log = print if verbose else (lambda *a, **k: None)
    rng = np.random.default_rng(seed)
    cams = read_cameras(f"{model_dir}/cameras.bin")
    out = {"schema": 3, "model": "paper Eq.2: theta = sum a_i (r/R_NORM)^(i-1)", "R_NORM": 1000.0, "image_size": list(image_size)}

    for lens, cid in (("lens1", cam_ids[0]), ("lens2", cam_ids[1])):
        obs = build_lens_observations(model_dir, cid)
        N = len(obs["uv"])
        sel = rng.choice(N, min(N, max_pts), replace=False)
        Xc, uv = obs["Xc"][sel], obs["uv"][sel]
        c0, a0 = opencv_fisheye_init(cams[cid]["params"])
        log(f"\n=== {lens}: {N} observations, {len(obs['names'])} images (using {len(sel)}) ===")
        log("init   :", {k: tuple(round(x, 2) for x in v) for k, v in reprojection_stats(Xc, uv, c0, a0).items()})
        c, a, res = calibrate_single_lens(Xc, uv, c0, a0)
        st = reprojection_stats(Xc, uv, c, a)
        log("fitted c:", np.round(c, 2), " a:", np.round(a, 5))
        for k, (n, rms, med) in st.items():
            log(f"   {k:28s} n={n:6d}  rms={rms:7.3f}px  median={med:7.3f}px")
        out[lens] = {"center": c.tolist(), "coeffs": a.tolist(), "rms_px": st["all"][1], "n_obs": int(N),
                     "theta_observed_max_rad": float(np.arctan2(np.hypot(obs["Xc"][:, 0], obs["Xc"][:, 1]), obs["Xc"][:, 2]).max())}

    # image-circle radius (measured: first dark pixel along the 4 diagonals)
    w, h = image_size
    for lens, cam in (("lens1", cam_dirs[0]), ("lens2", cam_dirs[1])):
        c = out[lens]["center"]; a = np.array(out[lens]["coeffs"]); rs = []
        for f in sorted(glob.glob(f"{image_dir}/{cam}/*.png"))[::10]:
            g = cv2.imread(f).max(2)
            for ang in np.radians([45, 135, 225, 315]):
                r = np.arange(1500, 2300)
                u = np.round(c[0] + r * np.cos(ang)).astype(int); v = np.round(c[1] + r * np.sin(ang)).astype(int)
                ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
                dark = np.where(g[v[ok], u[ok]] <= 12)[0]
                if len(dark):
                    rs.append(r[ok][dark[0]])
        if not rs:
            raise RuntimeError(f"no images found in {image_dir}/{cam}/*.png to measure the image circle")
        R_circ = float(np.median(rs))
        out[lens]["image_circle_radius"] = R_circ
        th = float(theta_of_r(a, R_circ))
        out[lens]["theta_max_rad"] = th
        out[lens]["fov_deg"] = float(2 * np.degrees(th))
        log(f"{lens}: image circle radius {R_circ:.1f}px -> theta_max {np.degrees(th):.1f} deg (FOV {2 * np.degrees(th):.1f})")

    # lens-to-lens rotation (ADAPTATION: from COLMAP same-shot pose pairs)
    R_rel, dev, shots, pairs = relative_rotation(model_dir)
    out["R_rel_lens1_to_lens2"] = R_rel.tolist()
    out["R_rel_spread_deg"] = {"median": float(np.median(dev)), "max": float(dev.max()), "n_pairs": len(shots)}
    log("R_rel =\n", np.round(R_rel, 4), f"\n spread median {np.median(dev):.2f} max {dev.max():.2f} deg over {len(shots)} pairs")

    # cross-lens validation: same 3D point seen in both lenses of one shot
    P = None
    errs = []
    for s in shots:
        pa, pb = pairs[s][1], pairs[s][2]
        ida = {j: i for i, j in enumerate(pa["p3d_id"]) if j >= 0}
        common = [(ida[j], i) for i, j in enumerate(pb["p3d_id"]) if j >= 0 and j in ida]
        if not common:
            continue
        ia, ib = np.array(common).T
        uvb = pb["xy"][ib]
        if P is None:
            P = read_points3d(f"{model_dir}/points3D.bin")
        X = np.stack([P[j][0] for j in pa["p3d_id"][ia]])
        X1 = X @ pa["R"].T + pa["t"]
        X2 = X1 @ R_rel.T
        th2 = np.arctan2(np.hypot(X2[:, 0], X2[:, 1]), X2[:, 2])
        m = th2 < out["lens2"]["theta_max_rad"]
        if m.any():
            pred = project_points(X2[m], out["lens2"]["center"], np.array(out["lens2"]["coeffs"]))
            errs.append(np.linalg.norm(pred - uvb[m], axis=1))
    if errs:
        e = np.concatenate(errs)
        log(f"cross-lens check (same 3D point, cam1 ray -> R_rel -> cam2 pixel): n={len(e)} median {np.median(e):.1f}px  p90 {np.percentile(e, 90):.1f}px")
        out["cross_lens_check_px"] = {"n": int(len(e)), "median": float(np.median(e)), "p90": float(np.percentile(e, 90))}

    out["provenance"] = PROVENANCE
    if out_path:
        json.dump(out, open(out_path, "w"), indent=2)
        log(f"\nSaved {out_path}")
    return out
