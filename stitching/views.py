"""
Stage 3j - perspective (pinhole / rectilinear) views of the sphere, for tools that expect ordinary photos (e.g. Gaussian-splat trainers).

A view = a direction (yaw, pitch), a field of view and a size.  It is a plain pinhole image: straight lines stay straight, nothing is stretched, no black
corners (the field of view is limited, which is the "crop to the part that is a clean perspective image").  Two sources:
  * "fisheye"  : sampled straight from ONE raw fisheye through the calibrated lens model (no stitching, no panorama resampling).  Only views whose whole
                 frustum lies inside that lens's usable area are meaningful; the valid fraction is returned.
  * "panorama" : sampled from the stitched upright panorama (stitching/upright.py), so a view may cross the lens boundary.

World frame of the exported poses (OpenCV/COLMAP style, what splat trainers expect): X right, Y down, Z forward = the lens-1 optical axis, with the
camera up direction `up` (default: the shots are upside down, so up = +y of the lens-1 image).  Camera frame: x right, y down, z viewing direction.
R_c2w maps camera coordinates to world coordinates.  ALL views of one shot share one camera centre: the poses below are ROTATIONS ONLY, relative to the
rig; combine them with the shot's own position/orientation (e.g. from COLMAP) to place them in a scene.
"""
import json
import os
import numpy as np
import cv2

from .upright import upright_basis


def world_from_lens1(up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0)):
    """Rows = world axes (X right, Y down, Z forward) expressed in the lens-1 frame, so  v_world = M @ v_lens1."""
    f, r, u = upright_basis(up, forward)
    return np.stack([r, -u, f])


def view_rotation(yaw_deg, pitch_deg, roll_deg=0.0):
    """R_c2w (3x3, columns = camera x/y/z axes in the world frame) for a camera looking at (yaw, pitch); yaw>0 turns right, pitch>0 looks up."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    z = np.array([np.sin(y) * np.cos(p), -np.sin(p), np.cos(y) * np.cos(p)])     # viewing direction, Y is down
    ref = np.array([0.0, 1.0, 0.0])
    if abs(z @ ref) > 0.999:                                                       # looking straight up/down
        x = np.array([1.0, 0.0, 0.0])                                              # image-down = world-forward when looking up, backward when down
    else:
        x = np.cross(ref, z)
    x = x / np.linalg.norm(x)
    yv = np.cross(z, x)
    if roll_deg:
        c, s = np.cos(np.radians(roll_deg)), np.sin(np.radians(roll_deg))
        x, yv = c * x + s * yv, -s * x + c * yv
    return np.stack([x, yv, z], axis=1)


def intrinsics(fov_deg, size):
    f = (size / 2.0) / np.tan(np.radians(fov_deg) / 2.0)
    return dict(fx=float(f), fy=float(f), cx=size / 2.0, cy=size / 2.0, w=int(size), h=int(size))


def pixel_rays_world(R_c2w, K):
    """(h,w,3) unit rays in the WORLD frame through the pixel centres of a pinhole camera."""
    u = (np.arange(K["w"]) + 0.5 - K["cx"]) / K["fx"]
    v = (np.arange(K["h"]) + 0.5 - K["cy"]) / K["fy"]
    U, V = np.meshgrid(u, v)
    d = np.stack([U, V, np.ones_like(U)], -1)
    d = d @ R_c2w.T
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def render_from_fisheye(img, rig, lens, rays_lens1, margin_px=8, margin_deg=1.0, interp=cv2.INTER_CUBIC):
    """Sample ONE raw fisheye along rays (h,w,3 in the lens-1/global frame).  Returns (view, valid) - valid = usable fisheye area, margins as in 3a."""
    h, w = rays_lens1.shape[:2]
    D = rays_lens1.reshape(-1, 3)
    if lens == 1:
        d_l, project, th_max = D, rig.sphere_to_px1, rig.theta_max1
    else:
        d_l, project, th_max = D @ rig.R_rel.T, rig.sphere_to_px2, rig.theta_max2
    theta = np.arccos(np.clip(d_l[:, 2], -1, 1))
    ok = theta <= th_max - np.radians(margin_deg)
    px = np.full((D.shape[0], 2), -1.0)
    if ok.any():
        px[ok] = project(D[ok])
    ok &= np.isfinite(px).all(1)
    ed = np.full(D.shape[0], -1.0)
    ed[ok] = rig.edge_distance(px[ok], lens)
    valid = ok & (ed >= margin_px)
    px = px.astype(np.float32).reshape(h, w, 2)
    out = cv2.remap(img, px[..., 0], px[..., 1], interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = valid.reshape(h, w)
    out[~valid] = 0
    return out, valid


def render_from_panorama(pano, rays_lens1, up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0), lens1_lon_deg=-90.0, interp=cv2.INTER_CUBIC):
    """Sample the UPRIGHT panorama (stitching/upright.py layout) along rays given in the lens-1 frame."""
    f, r, u = upright_basis(up, forward)
    H, W = pano.shape[:2]
    lon = np.arctan2(rays_lens1 @ r, rays_lens1 @ f) + np.radians(lens1_lon_deg)
    lat = np.arcsin(np.clip(rays_lens1 @ u, -1, 1))
    lon = (lon + np.pi) % (2 * np.pi) - np.pi
    x = ((lon / (2 * np.pi)) + 0.5) * W - 0.5
    y = (0.5 - lat / np.pi) * H - 0.5 + 2
    p = np.concatenate([np.repeat(pano[:1], 2, 0), pano, np.repeat(pano[-1:], 2, 0)], 0)
    return cv2.remap(p, x.astype(np.float32), y.astype(np.float32), interp, borderMode=cv2.BORDER_WRAP)


# ---- view sets ------------------------------------------------------------------------------------------------------------------------------------
def cubemap_views():
    """Six 90-degree faces: front (lens-1 axis), right, back, left, up, down.  (name, yaw, pitch)"""
    return [("front", 0, 0), ("right", 90, 0), ("back", 180, 0), ("left", -90, 0), ("up", 0, 90), ("down", 0, -90)]


def fisheye_views(tilt_deg=45.0, n_ring=6):
    """Views for the RAW fisheyes: per lens one view along its axis plus a ring of n_ring views tilted by tilt_deg away from the axis.
    Yaw/pitch are in the world frame (lens-1 axis = yaw 0, pitch 0; lens-2 axis = yaw 180).  (name, lens, yaw, pitch) via rotations about the axis."""
    out = []
    for lens in (1, 2):
        out.append((f"l{lens}_axis", lens, None, None))
        for k in range(n_ring):
            out.append((f"l{lens}_ring{k}", lens, k * 360.0 / n_ring, tilt_deg))
    return out


def _axis_dir(lens):
    return np.array([0.0, 0.0, 1.0]) if lens == 1 else np.array([0.0, 0.0, -1.0])


def rotation_for_direction(z, roll_about=None):
    """R_c2w for an arbitrary viewing direction z (world frame), keeping the camera y roughly 'down'."""
    z = z / np.linalg.norm(z)
    yaw = np.degrees(np.arctan2(z[0], z[2]))
    pitch = np.degrees(np.arcsin(np.clip(-z[1], -1, 1)))
    return view_rotation(yaw, pitch)


def ring_direction(lens, azimuth_deg, tilt_deg):
    """World-frame direction tilted tilt_deg from the lens axis, azimuth measured around the axis starting from 'up'."""
    a = _axis_dir(lens)
    up = np.array([0.0, -1.0, 0.0])
    side = np.cross(up, a)
    side /= np.linalg.norm(side)
    up2 = np.cross(a, side)
    az, t = np.radians(azimuth_deg), np.radians(tilt_deg)
    return np.cos(t) * a + np.sin(t) * (np.cos(az) * up2 + np.sin(az) * side)


def make_views(source, fov_deg=90.0, size=1600, tilt_deg=45.0, n_ring=6):
    """List of dicts (name, lens, R_c2w, K) for source in {"panorama", "fisheye"}."""
    K = intrinsics(fov_deg, size)
    out = []
    if source == "panorama":
        for name, yaw, pitch in cubemap_views():
            out.append(dict(name=name, lens=None, R=view_rotation(yaw, pitch), K=K))
    else:
        for name, lens, az, tilt in fisheye_views(tilt_deg, n_ring):
            z = _axis_dir(lens) if az is None else ring_direction(lens, az, tilt)
            out.append(dict(name=name, lens=lens, R=rotation_for_direction(z), K=K))
    return out


def render_view(v, source_img, rig, up=(0.0, 1.0, 0.0), forward=(0.0, 0.0, 1.0), lens1_lon_deg=-90.0):
    """-> (image, valid) for one view dict from make_views; source_img = the raw fisheye of v['lens'] or the upright panorama."""
    M = world_from_lens1(up, forward)
    rays_world = pixel_rays_world(v["R"], v["K"])
    rays_l1 = rays_world @ M                      # world -> lens-1 frame  (M orthonormal: v_l1 = M^T v_world)
    if v["lens"] is None:
        img = render_from_panorama(source_img, rays_l1, up, forward, lens1_lon_deg)
        return img, np.ones(img.shape[:2], bool)
    return render_from_fisheye(source_img, rig, v["lens"], rays_l1)


def export_views(out_dir, views, images, valids, extra=None):
    """Write view PNGs and views.json (intrinsics + R_c2w per view, world frame documented in this module's docstring)."""
    os.makedirs(out_dir, exist_ok=True)
    rec = []
    for v, im, va in zip(views, images, valids):
        fn = f"{v['name']}.png"
        cv2.imwrite(os.path.join(out_dir, fn), im)
        rec.append(dict(file=fn, lens=v["lens"], R_c2w=v["R"].tolist(), K={k: v["K"][k] for k in ("fx", "fy", "cx", "cy", "w", "h")},
                        valid_fraction=float(va.mean())))
    meta = dict(convention="world X right, Y down, Z forward=lens-1 axis; camera x right, y down, z forward; R_c2w camera->world; rotations only, "
                           "all views of a shot share one centre", views=rec)
    if extra:
        meta.update(extra)
    json.dump(meta, open(os.path.join(out_dir, "views.json"), "w"), indent=1)
    return meta
