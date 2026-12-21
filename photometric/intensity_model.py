"""
Intensity compensation  (paper Sec. III-B, Eq. 9-12), on the shared sphere of calibration/rig.py.

  Eq. 9 : lightness of each image, low-passed (l_bar), is expanded in SH basis functions on ONE unit
          sphere: lens-1 centre = north pole, lens-2 centre = south pole.
  Eq. 10: per-basis gain g_m = argmin sum_{Omega} |((1+g_m) b_m - b'_m) Y_m|^2 + |g_m|^2
          (independent per m, closed form below), Omega = overlap region.
  Eq. 11: delta_l = sum_m g_m b_m Y_m(theta, phi)
  Eq. 12: I_c = |(l_bar + delta_l) / l_bar| * I          (every channel, WHOLE target image)

Implementation choices (paper silent):  [C1] lightness is smoothed with a Gaussian restricted to the image circle
(normalised convolution, so the black border does not leak in);  [C2] b and b' are least-squares fits on the overlap Omega (see fit_region);  [C3] the correction field is computed on a
downsampled grid (it is smooth, order-3 SH) and upsampled;  [C4] guard: ratio clipped to [0.25, 4] and l_bar
floored at 1 L* unit (fraction hit is reported).  Nothing else is clamped.
"""
import numpy as np
import cv2
from scipy.ndimage import map_coordinates

from utils.color_space import srgb_to_lch
from photometric.spherical_harmonics import compute_sh_basis


def _grid_coords(shape_small, scale):
    """Full-resolution pixel coordinates (u, v) of every pixel of a cv2.INTER_AREA-downsampled image."""
    h, w = shape_small
    u = (np.arange(w) + 0.5) / scale - 0.5
    v = (np.arange(h) + 0.5) / scale - 0.5
    return np.meshgrid(u, v)


def smooth_lightness(img_bgr, center, circle_r, scale=0.25, sigma_full=15.0):
    """
    [C1] Low-passed L* on a downsampled grid, restricted to the image circle.
    Returns l_bar (h,w), valid mask (h,w) bool, and the full-res (u,v) coordinate grids.
    """
    small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    L = srgb_to_lch(small)[..., 0]
    U, V = _grid_coords(L.shape, scale)
    valid = np.hypot(U - center[0], V - center[1]) < (circle_r - 6)
    m = valid.astype(np.float64)
    s = sigma_full * scale
    num = cv2.GaussianBlur(L * m, (0, 0), s)
    den = cv2.GaussianBlur(m, (0, 0), s)
    return num / np.maximum(den, 1e-6), valid, U, V


def _sphere_coords_lens1(rig, U, V, valid):
    px = np.stack([U[valid], V[valid]], 1)
    d = rig.px1_to_sphere(px)
    return d


def _sphere_coords_lens2(rig, U, V, valid):
    px = np.stack([U[valid], V[valid]], 1)
    return rig.px2_to_sphere(px)


def _theta_phi(d):
    return np.arccos(np.clip(d[:, 2], -1, 1)), np.mod(np.arctan2(d[:, 1], d[:, 0]), 2 * np.pi)


def fit_sh(l_vals, d, order=3, max_pts=150000, seed=0):
    """Eq. 9: least-squares SH coefficients of lightness samples l_vals at unit directions d."""
    if len(l_vals) > max_pts:
        idx = np.random.default_rng(seed).choice(len(l_vals), max_pts, replace=False)
        l_vals, d = l_vals[idx], d[idx]
    th, ph = _theta_phi(d)
    B = compute_sh_basis(th, ph, order)
    b = np.linalg.lstsq(B, l_vals, rcond=None)[0]
    return b


def solve_gains(b, b_ref, B_omega, reg=1.0):
    """
    Eq. 10, closed form per basis function m:
      minimise  S_m ((1+g) b_m - b'_m)^2 + reg*g^2,   S_m = sum_{Omega} Y_m^2
      =>  g_m = S_m b_m (b'_m - b_m) / (S_m b_m^2 + reg)
    """
    S = (B_omega ** 2).sum(0)
    return S * b * (b_ref - b) / (S * b ** 2 + reg)


def solve_gains_coupled(b, b_ref, B_omega, reg=1.0):
    """
    Eq. 10 with the sum over m INSIDE the norm (the printed equation is ambiguous; this reading is a coupled
    linear least-squares, consistent with the paper's "sparse linear solver"):
      min_g  sum_{Omega} ( sum_m ((1+g_m) b_m - b'_m) Y_m )^2 + reg*|g|^2
    With x_m = g_m b_m this is  min_x |B x - t|^2 + reg * sum_m x_m^2 / b_m^2,  t = B (b' - b).
    """
    t = B_omega @ (b_ref - b)
    A = B_omega.T @ B_omega + reg * np.diag(1.0 / np.maximum(b ** 2, 1e-9))
    x = np.linalg.solve(A, B_omega.T @ t)
    return x / np.where(np.abs(b) < 1e-9, 1e-9, b)


def intensity_compensation(img1_bgr, img2_bgr, rig, sh_order=3, scale=0.25, sigma_full=15.0,
                           fit_region="overlap", gain_mode="per_m", reg_per_sample=0.0, taper_deg=10.0, rim_margin_px=None, min_omega=500):
    """
    Target = lens 1 (image I), reference = lens 2 (image I').
    fit_region: "overlap" (default, ADAPTATION [C2]: b, b' fitted on the overlap Omega, where the two images see the
                           same scene; fitting over each lens's whole image compares different scene content
                           and made the ring WORSE on all 6 test shots)
                "image"   (b, b' over each lens's whole image circle)
    gain_mode : "per_m" (Eq. 10 as printed) or "coupled" (sum over m inside the norm); numerically identical here.
    taper_deg : ADAPTATION: fade delta_l to 0 over this many degrees of theta beyond Omega (None = paper, whole image).
    rim_margin_px : ADAPTATION: Omega excludes pixels closer than this to the usable image edge (circle or sensor frame) in
                EITHER lens (default None = rig.rim_margin_px, from the calibration, 100 when it has no such field; 100 px ~ 5.5 deg on the dev lens; 200 px leaves no samples at the sensor-clipped longitudes).  Both lenses are strongly vignetted in their last few degrees
                (L* falls from ~52 to ~19); fitting SH there made lens 1 imitate lens 2's rim falloff and darkened lens 1
                by 10-26 L* at theta 68-84 deg, where lens 1 is the main source (found in the stage-3b panorama).
                0 = whole geometric overlap.
    Returns (I_c uint8 BGR, info dict).
    """
    l1, v1, U1, V1 = smooth_lightness(img1_bgr, rig.c1, rig.circle1, scale, sigma_full)
    l2, v2, U2, V2 = smooth_lightness(img2_bgr, rig.c2, rig.circle2, scale, sigma_full)

    d1 = _sphere_coords_lens1(rig, U1, V1, v1)           # global-frame rays of lens-1 pixels
    d2 = _sphere_coords_lens2(rig, U2, V2, v2)           # global-frame rays of lens-2 pixels (south pole = lens-2 axis)

    # Omega: lens-1 pixels whose ray is also inside lens 2's image circle (sample density = small-grid pixels)
    px_in2 = rig.sphere_to_px2(d1)
    r2 = np.hypot(px_in2[:, 0] - rig.c2[0], px_in2[:, 1] - rig.c2[1])
    in_omega = (r2 < rig.circle2 - 6)
    if rim_margin_px is None:
        rim_margin_px = rig.rim_margin_px
    if rim_margin_px:
        e1 = rig.edge_distance(np.stack([U1[v1], V1[v1]], 1), 1)
        e2 = rig.edge_distance(px_in2, 2)
        in_omega &= (e1 >= rim_margin_px) & (e2 >= rim_margin_px)
    if in_omega.sum() < min_omega:                       # nothing to fit on: leave the image unchanged, say so
        return img1_bgr.copy(), dict(skipped=True, n_omega=int(in_omega.sum()), guard_hit_frac=0.0)
    d_om = d1[in_omega]
    th_om, ph_om = _theta_phi(d_om)
    B_om = compute_sh_basis(th_om, ph_om, sh_order)

    if fit_region == "image":
        b = fit_sh(l1[v1], d1, sh_order)
        bp = fit_sh(l2[v2], d2, sh_order)
    else:
        # lens-2 lightness at the same sphere points
        px2s = (px_in2[in_omega] + 0.5) * scale - 0.5
        l2_om = map_coordinates(l2, [px2s[:, 1], px2s[:, 0]], order=1, mode="nearest")
        b = fit_sh(l1[v1][in_omega], d_om, sh_order)
        bp = fit_sh(l2_om, d_om, sh_order)

    reg = 1.0 + reg_per_sample * len(th_om)               # paper: 1.0.  ADAPTATION when reg_per_sample > 0
    g = (solve_gains if gain_mode == "per_m" else solve_gains_coupled)(b, bp, B_om, reg)      # Eq. 10

    # Eq. 11 on every lens-1 pixel of the downsampled grid
    th1, ph1 = _theta_phi(d1)
    dl = np.zeros_like(l1)
    dl[v1] = compute_sh_basis(th1, ph1, sh_order) @ (g * b)
    if taper_deg:
        # ADAPTATION (paper applies delta_l over the whole image): the gains are only constrained on Omega, so fade
        # delta_l to 0 over `taper_deg` degrees of theta towards the lens-1 axis (smoothstep; 1 inside Omega).
        th_lo = th_om.min()
        t = np.clip((th1 - (th_lo - np.radians(taper_deg))) / np.radians(taper_deg), 0, 1)
        w = np.zeros_like(l1); w[v1] = t * t * (3 - 2 * t)
        dl = dl * w

    # Eq. 12  [C4 guards]
    l_safe = np.maximum(l1, 1.0)
    ratio_raw = np.abs((l1 + dl) / l_safe)
    ratio = np.clip(ratio_raw, 0.25, 4.0)
    ratio[~v1] = 1.0
    hit = float(np.mean((ratio_raw[v1] < 0.25) | (ratio_raw[v1] > 4.0)))

    H, W = img1_bgr.shape[:2]
    ratio_full = cv2.resize(ratio.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    I_c = np.clip(img1_bgr.astype(np.float32) * ratio_full[..., None], 0, 255).astype(np.uint8)

    # diagnostics: lightness disagreement across the overlap, before / predicted / actual
    px2s = (px_in2[in_omega] + 0.5) * scale - 0.5
    l2_om = map_coordinates(l2, [px2s[:, 1], px2s[:, 0]], order=1, mode="nearest")
    l1_om = l1[v1][in_omega]
    l1c, _, _, _ = smooth_lightness(I_c, rig.c1, rig.circle1, scale, sigma_full)
    l1c_om = l1c[v1][in_omega]
    def phi_profile_rms(l_a, l_b, nb=36):
        bins = np.minimum((ph_om / (2 * np.pi) * nb).astype(int), nb - 1)
        prof = np.array([np.mean(l_b[bins == k] - l_a[bins == k]) if (bins == k).sum() > 20 else np.nan for k in range(nb)])
        return float(np.sqrt(np.nanmean(prof ** 2)))
    info = dict(prof_rms_before=phi_profile_rms(l1_om, l2_om), prof_rms_after=phi_profile_rms(l1c_om, l2_om),
                b=b, b_ref=bp, g=g, n_omega=int(in_omega.sum()), guard_hit_frac=hit,
                dl_range=(float(dl[v1].min()), float(dl[v1].max())),
                ratio_range=(float(ratio[v1].min()), float(ratio[v1].max())),
                overlap_diff_before=(float((l2_om - l1_om).mean()), float(np.abs(l2_om - l1_om).mean())),
                overlap_diff_predicted=(float((l2_om - (l1_om + dl[v1][in_omega])).mean()),
                                        float(np.abs(l2_om - (l1_om + dl[v1][in_omega])).mean())),
                overlap_diff_after=(float((l2_om - l1c_om).mean()), float(np.abs(l2_om - l1c_om).mean())),
                ratio_field=ratio, valid=v1, dl_field=dl)
    return I_c, info
