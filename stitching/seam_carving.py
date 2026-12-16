"""
Stage 3f - seam search (paper Eq. 26, static image: the temporal term lambda_2 (s_i(t) - s_i(t-1))^2 is dropped).

  e(I) = | dI/dx + dI/dy |                                              image energy
  min over seams S:  sum_{i=1..eta} | e(I_hat_T(s_i)) - e(I'_T(s_i)) |^2  +  lambda_1 (s_i - s_{i-1})^2
where a seam is a path of eight-connected pixels.  On the equirectangular panorama the seam runs around the equator, one pixel per
column (eta = W), and is CLOSED (the left and right edges are the same edge): |s_0 - s_{W-1}| <= 1.
It is solved exactly by dynamic programming over columns, for a set of start rows in parallel, requiring the end row to be within one
row of the start (closure).  Then "one side of the seam is set to 1 and the other side to 0" (rows above the seam = lens 1 = target).

ADAPTATION: lambda_1 is not given in the text; the default comes from the sweep in check_3f.  The seam is restricted to cells seen
by both lenses (the warped target is valid and so is the reference) AND at least `margin_px` (30) from the usable edge of either lens.
Reason (found by check_3f): Eq. 26 compares gradient energies only, and in the dark, flat, vignetted rim of a lens both images have
e ~ 0, so a seam there costs nothing although the two images differ in brightness; allowing the rim gave a mean gray difference of
8.05 along the seam against 5.69 for a plain mid-overlap line, with the rim excluded 5.43.
Note on Eq. 26 as printed: the cost compares the gradient ENERGIES of the two images, so it is small both where they agree and where they
are both flat; any colour difference between flat areas is handled by the multiband blending (3g), not by the seam.
"""
import numpy as np
import cv2

BIG = 1e9


def edge_energy(bgr, sigma=1.0):
    """e(I) = |dI/dx + dI/dy| on the gray image (Sobel, 3x3, scaled to a per-pixel derivative), lightly smoothed.  Columns are padded
    with the opposite edge so the energy is continuous across the longitude wrap (cv2 filters do not support BORDER_WRAP)."""
    pad = 8
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = np.concatenate([g[:, -pad:], g, g[:, :pad]], 1)
    if sigma:
        g = cv2.GaussianBlur(g, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE) / 8.0
    return np.abs(gx + gy)[:, pad:-pad]


def seam_cost_map(pt_hat, p_ref, allowed):
    """Per-pixel data term of Eq. 26: (e(I_hat_T) - e(I'_T))^2, BIG where the seam may not pass."""
    c = (edge_energy(pt_hat) - edge_energy(p_ref)) ** 2
    c = c.astype(np.float64)
    c[~allowed] = BIG
    return c


def find_seam(cost, lam1=1.0, start_stride=4):
    """
    cost (R, W): data term per pixel (BIG = forbidden).  Returns the seam rows s (W,) (row index into `cost`) of the minimum-cost closed
    8-connected path, and its total Eq. 26 cost.  Exact for starts on the `start_stride` grid (the seam may still end anywhere, but
    must close to within one row of its start).
    """
    R, W = cost.shape
    starts = np.arange(0, R, start_stride)
    starts = starts[cost[starts, 0] < BIG / 2]
    if len(starts) == 0:
        raise ValueError("no allowed start cell in column 0")
    S = len(starts)
    inf = np.float64(BIG * 10)
    prev = np.full((S, R), inf)
    prev[np.arange(S), starts] = cost[starts, 0]
    back = np.zeros((W - 1, S, R), np.int8)
    for x in range(1, W):
        up = np.full_like(prev, inf); up[:, 1:] = prev[:, :-1] + lam1          # came from the row above (step +1)
        dn = np.full_like(prev, inf); dn[:, :-1] = prev[:, 1:] + lam1          # came from the row below (step -1)
        stack = np.stack([up, prev, dn], 0)
        k = stack.argmin(0)
        best = np.take_along_axis(stack, k[None], 0)[0]
        back[x - 1] = (k - 1).astype(np.int8)                                  # -1: from above, 0: straight, +1: from below
        prev = best + cost[:, x][None, :]
    # closure: end row within one row of the start row, plus the wrap step cost lam1 d^2
    total = np.full(S, inf); end_row = np.zeros(S, int)
    for s_i, r0 in enumerate(starts):
        for d in (-1, 0, 1):
            r = r0 + d
            if 0 <= r < R and prev[s_i, r] + lam1 * d * d < total[s_i]:
                total[s_i], end_row[s_i] = prev[s_i, r] + lam1 * d * d, r
    s_best = int(total.argmin())
    if total[s_best] >= BIG / 2:
        raise ValueError("no closed seam exists in the allowed region")
    seam = np.zeros(W, int)
    r = end_row[s_best]
    seam[W - 1] = r
    for x in range(W - 1, 0, -1):
        r = r + int(back[x - 1, s_best, r])                                     # back = k - 1: previous row = r + back
        seam[x - 1] = r
    return seam, float(total[s_best])


def seam_total_cost(cost, seam, lam1):
    """Eq. 26 value of a given closed seam (rows into `cost`)."""
    W = len(seam)
    d = np.diff(np.concatenate([seam, seam[:1]]))
    return float(cost[seam, np.arange(W)].sum() + lam1 * (d ** 2).sum())


def seam_mask(shape, seam, y0=0):
    """Binary mask (1 = take the target I_hat_T, rows above the seam; 0 = take the reference). seam is in rows of the full image + y0."""
    H, W = shape
    rows = np.arange(H)[:, None]
    return (rows <= (seam + y0)[None, :]).astype(np.uint8)


def seam_allowed(E, valid_hat, margin_px=30, erode_px=5):
    """Cells the seam may use: overlap of the warped target and the reference, `margin_px` away from both lens edges, eroded a little."""
    ok = E.core_overlap(margin_px) & valid_hat & E.valid2
    return cv2.erode(ok.astype(np.uint8), np.ones((erode_px, erode_px), np.uint8)).astype(bool)
