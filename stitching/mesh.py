"""
Stage 3c - the m x n uniform mesh on the target panorama I_T (paper Sec. III-C) and the assignment of features to patches.

Coordinates are PIXEL-INDEX coordinates (pixel centre at integer x, y), the convention of cv2 keypoints and cv2.remap, so the
mesh spans x in [-0.5, W-0.5], y in [-0.5, H-0.5].
The panorama is 360 deg wide: the left and right edges are the same edge (paper: "the left and right edges of the 360 deg image
are projected onto the same edge"), so the mesh has `cols` UNIQUE vertex columns and the last patch column reuses column 0 with
an x offset of +W.  Vertex grid: (rows+1) x cols.

Patch vertex order (V1..V4) = TL, BL, BR, TR.  Going around in this order, the patch centre always lies on the R90 side of each
edge for the paper's R90 = [[0,1],[-1,0]] in image coordinates (y down), so alpha, beta of Eq. 17 are well defined for all four
triangles.
"""
import numpy as np


class Mesh:
    def __init__(self, W, H, rows=30, cols=60):
        self.W, self.H, self.rows, self.cols = W, H, rows, cols
        self.cw, self.ch = W / cols, H / rows                         # patch width / height in pixels
        xs = -0.5 + np.arange(cols) * self.cw
        ys = -0.5 + np.arange(rows + 1) * self.ch
        self.V0 = np.stack(np.meshgrid(xs, ys), -1).astype(np.float64)     # (rows+1, cols, 2)  (x, y)
        P = rows * cols
        i, j = np.divmod(np.arange(P), cols)
        self.patch_ij = np.stack([i, j], 1)
        self.ids = np.stack([self.vid(i, j), self.vid(i + 1, j), self.vid(i + 1, j + 1), self.vid(i, j + 1)], 1)   # (P,4) TL BL BR TR
        off = np.zeros((P, 4, 2))
        wrap = (j == cols - 1)
        off[wrap, 2:, 0] = W                                          # BR, TR belong to column 0 of the next turn of the cylinder
        self.offs = off

    @property
    def n_vertices(self):
        return (self.rows + 1) * self.cols

    @property
    def n_patches(self):
        return self.rows * self.cols

    def vid(self, i, j):
        return i * self.cols + (j % self.cols)

    def patch_vertex_xy(self, V):
        """Positions (P,4,2) of each patch's 4 vertices (with the wrap offset) for a vertex grid V (rows+1, cols, 2)."""
        return V.reshape(-1, 2)[self.ids] + self.offs

    def locate(self, pts):
        """pts (N,2) pixel-index coords -> patch index (N,), (s,t) in [0,1) (horizontal, vertical fractions), bilinear weights (N,4)."""
        x = np.mod(pts[:, 0] + 0.5, self.W)
        y = np.clip(pts[:, 1] + 0.5, 0, self.H - 1e-6)
        j = np.minimum((x / self.cw).astype(int), self.cols - 1)
        i = np.minimum((y / self.ch).astype(int), self.rows - 1)
        s = x / self.cw - j
        t = y / self.ch - i
        w = np.stack([(1 - s) * (1 - t), (1 - s) * t, s * t, s * (1 - t)], 1)     # TL BL BR TR
        return i * self.cols + j, np.stack([s, t], 1), w

    def interpolate(self, V, pts):
        """Bilinear interpolation of the (deformed) vertices V at the points' patch coordinates: F_hat of Eq. 16."""
        p, _, w = self.locate(pts)
        return np.einsum("nk,nkc->nc", w, self.patch_vertex_xy(V)[p])

    def centroids(self, gray, valid=None):
        """
        O_k of the paper: the coordinate of the patch's pixels weighted by their intensity.  Returns (O (P,2) in pixel coords,
        (s,t) (P,2) its bilinear coordinates inside the patch).  Patches with (almost) no light (outside the lens) fall back to the
        geometric centre.
        """
        H, W = gray.shape
        w = gray.astype(np.float64)
        if valid is not None:
            w = w * valid
        yy, xx = np.mgrid[0:H, 0:W]
        p, _, _ = self.locate(np.stack([xx.ravel(), yy.ravel()], 1).astype(np.float64))
        P = self.n_patches
        sw = np.bincount(p, w.ravel(), P)
        ox = np.bincount(p, (w * xx).ravel(), P)
        oy = np.bincount(p, (w * yy).ravel(), P)
        i, j = self.patch_ij[:, 0], self.patch_ij[:, 1]
        cx0 = -0.5 + (j + 0.5) * self.cw
        cy0 = -0.5 + (i + 0.5) * self.ch
        ok = sw > 1e-3 * self.cw * self.ch
        O = np.stack([np.where(ok, ox / np.maximum(sw, 1e-9), cx0), np.where(ok, oy / np.maximum(sw, 1e-9), cy0)], 1)
        st = np.stack([(O[:, 0] + 0.5 - j * self.cw) / self.cw, (O[:, 1] + 0.5 - i * self.ch) / self.ch], 1)
        return O, np.clip(st, 0.02, 0.98)
