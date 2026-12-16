"""
Stage 3d - mesh deformation (paper Eq. 16-21).

Unknowns: displacement u = V_hat - V0 of every mesh vertex (the panorama has periodic columns, see stitching/mesh.py).

  E_f (Eq. 16)  sum_k | F_hat_k - F'_k |^2,  F_hat_k = sum_i w_i V_hat_i (bilinear, weights sum to 1).  With V0 reproducing F_k
                exactly this is  | sum_i w_i u_i - (F'_k - F_k) |^2.
  E_s (Eq. 17-20) for each patch, four triangles (V_a, V_b, O_k), a-b = TL-BL, BL-BR, BR-TR, TR-TL:
                | O_hat_k - ( V_hat_a + alpha (V_hat_b - V_hat_a) + beta R90 (V_hat_b - V_hat_a) ) |^2,
                O_hat_k = sum_i W_i V_hat_i (bilinear coordinates of the intensity-weighted centroid O_k), R90 = [[0,1],[-1,0]].
  E_I (Eq. 21)  gamma1 E_f + gamma2 E_s, minimised by a sparse linear solver.
Boundary: vertices on the top edge keep y = 0 (they all map to the north pole; paper III-C); left/right edges are the same edge
(periodic vertex columns).

Differences from the printed text (all labelled):
 * CORRECTION: Eq. 17 prints alpha = (O - V1).(V2 - V1)/|V2 - V1|; for Eq. 18 to reproduce O at zero deformation the division must be
   by |V2 - V1|^2 (so alpha, beta are the coordinates of O in the frame (V2 - V1, R90 (V2 - V1))). beta is computed signed (the paper
   takes |.|; with the vertex order used here the sign is always positive, checked in check_3c).
 * ADAPTATION: gamma1, gamma2 are not given in the text; defaults come from the held-out sweep in check_3d.  An extra identity prior
   gamma0 |u|^2 (tiny) removes the free similarity motion of regions without features.
 * ADAPTATION: Huber IRLS on E_f (the paper uses plain least squares); a few wrong matches otherwise drag whole patches.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

TRI = [(0, 1), (1, 2), (2, 3), (3, 0)]          # (a, b) vertex pairs of the four triangles of a patch (TL BL BR TR)


class Structure:
    """E_s operator for a mesh and the target panorama (needs only the intensity-weighted centroids)."""

    def __init__(self, mesh, gray, valid=None):
        self.mesh = mesh
        O, st = mesh.centroids(gray, valid)
        s, t = st[:, 0], st[:, 1]
        self.W = np.stack([(1 - s) * (1 - t), (1 - s) * t, s * t, s * (1 - t)], 1)         # (P,4) bilinear weights of O_k
        Q = mesh.patch_vertex_xy(mesh.V0)                                                    # (P,4,2)
        self.O = np.einsum("pk,pkc->pc", self.W, Q)                                          # O_k consistent with its weights
        self.alpha = np.zeros((mesh.n_patches, 4)); self.beta = np.zeros((mesh.n_patches, 4))
        for n, (a, b) in enumerate(TRI):
            d = Q[:, b] - Q[:, a]
            od = self.O - Q[:, a]
            dd = (d ** 2).sum(1)
            self.alpha[:, n] = (od * d).sum(1) / dd                                          # Eq. 17 (normalised, see header)
            self.beta[:, n] = (od[:, 0] * d[:, 1] - od[:, 1] * d[:, 0]) / dd                 # beta = od . R90 d / |d|^2, R90 d = (d_y, -d_x)
        self.matrix = self._assemble()

    def _assemble(self):
        m = self.mesh
        P = m.n_patches
        rows, cols, vals = [], [], []
        r = 0
        for p in range(P):
            ids = m.ids[p]
            for n, (a, b) in enumerate(TRI):
                al, be = self.alpha[p, n], self.beta[p, n]
                for comp in (0, 1):                                   # 0 = x residual, 1 = y residual
                    cx = {}
                    def add(v, c, val):
                        cx[(v, c)] = cx.get((v, c), 0.0) + val
                    for i in range(4):
                        add(ids[i], comp, self.W[p, i])
                    add(ids[a], comp, -(1 - al)); add(ids[b], comp, -al)
                    if comp == 0:       # -beta (u_by - u_ay)
                        add(ids[b], 1, -be); add(ids[a], 1, +be)
                    else:               # +beta (u_bx - u_ax)
                        add(ids[b], 0, +be); add(ids[a], 0, -be)
                    for (v, c), val in cx.items():
                        rows.append(r); cols.append(2 * v + c); vals.append(val)
                    r += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(r, 2 * m.n_vertices))

    def residual(self, u):
        """Per patch structure energy |O_hat - O_sim|^2 summed over its four triangles, for displacement field u (rows+1, cols, 2)."""
        return (self.matrix @ u.reshape(-1)).reshape(self.mesh.n_patches, 4, 2)


def feature_operator(mesh, pts):
    """Sparse matrix A_f (2N x 2V) with (A_f u)_k = sum_i w_i u_i for each feature point (x rows then y rows interleaved per feature)."""
    p, _, w = mesh.locate(pts)
    N = len(pts)
    ids = mesh.ids[p]                                                  # (N,4)
    rows = np.repeat(np.arange(N)[:, None], 4, 1)
    A = []
    for c in (0, 1):
        A.append(sp.csr_matrix((w.ravel(), ((2 * rows + c).ravel(), (2 * ids + c).ravel())), shape=(2 * N, 2 * mesh.n_vertices)))
    return A[0] + A[1]


def feature_displacement(mesh, src, dst):
    d = dst - src
    d[:, 0] = (d[:, 0] + mesh.W / 2) % mesh.W - mesh.W / 2           # shortest way round the cylinder
    return d


def solve_mesh(mesh, struct, src, dst, gamma1=1.0, gamma2=1.0, gamma0=1e-3, irls=3, huber_px=5.0, weights=None):
    """
    Minimise Eq. 21 for the feature pairs (src in I_T, dst in I'_T). Returns u (rows+1, cols, 2) displacement of the vertices.
    weights: optional per-feature weights (default 1).
    """
    nV = mesh.n_vertices
    S = struct.matrix
    I = sp.identity(2 * nV, format="csr")
    # top edge: y fixed (u_y = 0)
    free = np.ones(2 * nV, bool)
    top = np.arange(mesh.cols)
    free[2 * top + 1] = False
    if len(src) == 0:
        return np.zeros((mesh.rows + 1, mesh.cols, 2))
    Af = feature_operator(mesh, src)
    d = feature_displacement(mesh, src, dst).reshape(-1)
    w = np.ones(len(src)) if weights is None else np.asarray(weights, float)
    r_w = np.repeat(w, 2)
    base = gamma2 * (S.T @ S) + gamma0 * I
    u = np.zeros(2 * nV)
    for it in range(max(1, irls)):
        W = sp.diags(r_w * gamma1)
        A = (base + Af.T @ W @ Af)[free][:, free].tocsc()
        b = (Af.T @ (W @ d))[free]
        u[:] = 0
        u[free] = spla.spsolve(A, b)
        if irls <= 1:
            break
        res = np.hypot(*(Af @ u - d).reshape(-1, 2).T)                # per-feature residual in px
        hub = np.where(res <= huber_px, 1.0, huber_px / np.maximum(res, 1e-9))
        r_w = np.repeat(w * hub, 2)
    return u.reshape(mesh.rows + 1, mesh.cols, 2)


def feature_residuals(mesh, u, src, dst):
    """|F_hat - F'| in px for features (after deformation by u)."""
    Fh = mesh.interpolate(mesh.V0 + u, src)
    d = dst - Fh
    d[:, 0] = (d[:, 0] + mesh.W / 2) % mesh.W - mesh.W / 2
    return np.hypot(d[:, 0], d[:, 1])


def min_corner_area(mesh, u):
    """Smallest signed area of the four corner triangles of any patch of the deformed mesh, relative to the undeformed one
    (> 0 for all patches means no patch is folded or inverted)."""
    Q = mesh.patch_vertex_xy(mesh.V0 + u)
    Q0 = mesh.patch_vertex_xy(mesh.V0)
    def areas(Q):
        out = []
        for a in range(4):
            p, q, r = Q[:, a], Q[:, (a + 1) % 4], Q[:, (a - 1) % 4]
            e1, e2 = q - p, r - p
            out.append(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        return np.stack(out, 1)
    return float((areas(Q) / areas(Q0)).min())          # ratio to the undeformed corner area, same orientation => > 0 unless folded


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3e - texture mapping of the warped target image (paper: "we apply a texture mapping to render the warped target I_hat_T")
# ---------------------------------------------------------------------------------------------------------------------
def _disp_at(mesh, u, x, y):
    """Bilinear (per-patch) interpolation of the vertex displacement u at pixel-index coordinates (x, y): D(x)."""
    p, _, w = mesh.locate(np.stack([x.ravel(), y.ravel()], 1))
    uu = u.reshape(-1, 2)[mesh.ids[p]]                                   # (N,4,2); the wrap offset cancels in a displacement
    return np.einsum("nk,nkc->nc", w, uu).reshape(x.shape + (2,))


class WarpMaps:
    """cv2.remap maps (mx, my) of a warp, the mask of output pixels that HAVE a source pixel, and the fixed-point residual."""
    def __init__(self, mx, my, inside, resid):
        self.mx, self.my, self.inside, self.resid = mx, my, inside, resid


def inverse_map(mesh, u, scale=4, iters=12):
    """
    cv2.remap maps for rendering the warped image: output pixel y takes the source pixel x with x + D(x) = y, found by the fixed-point
    iteration x <- y - D(x) (converges because the mesh is not folded, |grad D| < 1).  Computed on a grid `scale` times coarser
    (padded by one sample on every side so the upsampling is exact up to the border) and upsampled: the field is smooth.
    Output pixels whose source row would fall outside the image (the free bottom boundary pushes content up there) have no
    source: they are reported in `inside` = False and must be treated as invalid.  resid = max |x + D(x) - y| over the others.
    """
    import cv2
    H, W = mesh.H, mesh.W
    while W % scale or H % scale:
        scale -= 1
    nx, ny = W // scale, H // scale
    xc = (np.arange(-1, nx + 1) * scale) + (scale - 1) / 2.0
    yc = (np.arange(-1, ny + 1) * scale) + (scale - 1) / 2.0
    Y, X = np.meshgrid(yc, xc, indexing="ij")
    x, y = X.copy(), Y.copy()
    for _ in range(iters):
        D = _disp_at(mesh, u, x, y)
        x, y = X - D[..., 0], Y - D[..., 1]                       # NOT clipped here: the padding samples must stay linear for the upsampling
    D = _disp_at(mesh, u, x, y)                                    # (the lookup clips y to the image itself)
    inside_c = ((y >= 0) & (y <= H - 1)).astype(np.uint8)
    resid = float(np.hypot(x + D[..., 0] - X, y + D[..., 1] - Y)[inside_c == 1].max())
    def up(a, interp):
        return cv2.resize(a, ((nx + 2) * scale, (ny + 2) * scale), interpolation=interp)[scale:scale + H, scale:scale + W]
    mx = up(x.astype(np.float32), cv2.INTER_LINEAR)
    my = np.clip(up(y.astype(np.float32), cv2.INTER_LINEAR), 0, H - 1)
    inside = up(inside_c, cv2.INTER_NEAREST).astype(bool)
    return WarpMaps(mx, my, inside, resid)


def render(img, valid, maps, thr=0.999):
    """Warped target image and its validity mask (source valid and present). Longitude wraps (BORDER_WRAP)."""
    import cv2
    out = cv2.remap(img, maps.mx, maps.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    vm = (cv2.remap(valid.astype(np.float32), maps.mx, maps.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP) >= thr) & maps.inside
    out[~vm] = 0
    return out, vm
