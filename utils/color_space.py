import numpy as np

# \[
# \boxed{
# sRGB \rightarrow Linear\ RGB
# \rightarrow XYZ
# \rightarrow Lab
# \rightarrow LCh
# }
# \]

# The important thing is that RGB and LCh represent colour differently.
# - RGB: Represents colour using red, green and blue intensities.
# - XYZ: Represents colour using a standardised tristimulus coordinate system.
# - Lab: Represents colour using lightness and two opponent-colour axes.
# - LCh: Represents colour using lightness, chroma and hue.



# sRGB to Linear (img _ uint 8)
# Removes gamma encoding from the camera image
# Why : Camera Images are stored with gamma applied to  match human perception
# Math does not work on gamma encoded values
# Remove it before the calculation
# ── sRGB → Linear RGB ─────────────────────────────────────────────────────


# Camera pixel 128  →  not actually 50% brightness
#                   →  it's (128/255)^2.4 = 23% brightness in reality

# After removing gamma:
# pixel 128  →  true linear light value = 0.216


def srgb_to_linear(img_uint8):
    """
    Remove gamma encoding from sRGB image.
    Input : (H,W,3) uint8  0-255
    Output: (H,W,3) float64 0-1
    """
    img = img_uint8.astype(np.float64) / 255.0
    # IEC 61966-2-1 standard gamma
    linear = np.where(img <= 0.04045,
                      img / 12.92,
                      ((img + 0.055) / 1.055) ** 2.4)
    return linear


# linear_to_srgb(img_linear)

# What: Puts gamma back when converting back to a displayable image.

# Why: Screens expect gamma-encoded values. If you skip this, image looks washed out.


def linear_to_srgb(img_linear):
    """
    Apply gamma encoding back to sRGB.
    Input : (H,W,3) float64 0-1
    Output: (H,W,3) uint8   0-255
    """
    img = np.clip(img_linear, 0, 1)
    srgb = np.where(img <= 0.0031308,
                    img * 12.92,
                    1.055 * (img ** (1.0 / 2.4)) - 0.055)
    return np.rint(np.clip(srgb, 0, 1) * 255).astype(np.uint8)   # round, don't truncate


# ── Linear RGB → XYZ (D65 illuminant) ────────────────────────────────────
# Standard IEC 61966-2-1 matrix
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]
], dtype=np.float64)

_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)

# D65 white point
_XYZ_D65 = np.array([0.95047, 1.00000, 1.08883])



# linear_rgb_to_xyz(img_linear)

# What: Converts RGB to XYZ color space using a 3×3 matrix.

# Why: RGB values depend on which camera or screen made them. 
# XYZ is device-independent — the same color looks the same in XYZ 
# regardless of which camera captured it. 
# Required step before Lab.

# [X]   [0.4124  0.3576  0.1805] [R]
# [Y] = [0.2127  0.7152  0.0722] [G]
# [Z]   [0.0193  0.1192  0.9503] [B]

def linear_rgb_to_xyz(img_linear):
    """
    Input : (H,W,3) float64  linear RGB 0-1
    Output: (H,W,3) float64  XYZ
    """
    H, W, _ = img_linear.shape
    flat = img_linear.reshape(-1, 3)          # (N, 3)
    xyz  = flat @ _RGB_TO_XYZ.T               # (N, 3)
    return xyz.reshape(H, W, 3)

# xyz_to_linear_rgb(xyz)

# What: Reverse of Function 3 — XYZ back to RGB.

# Used when: Converting back from L*C*h* to displayable image.



def xyz_to_linear_rgb(xyz):
    H, W, _ = xyz.shape
    flat = xyz.reshape(-1, 3)
    rgb  = flat @ _XYZ_TO_RGB.T
    return rgb.reshape(H, W, 3)


# ── XYZ → CIE L*a*b* ─────────────────────────────────────────────────────
def _f(t):
    delta = 6.0 / 29.0
    return np.where(t > delta**3,
                    t ** (1.0/3.0),
                    t / (3 * delta**2) + 4.0/29.0)

# Function 5 — xyz_to_lab(xyz)

# What: Converts XYZ to CIE L*a*b* color space.

# Why: L*a*b* is perceptually uniform — 
# equal numerical difference = equal perceived color difference. 
# This is what the paper uses to measure color error (ΔE).


# L* = lightness    0 (black) to 100 (white)
# a* = green ←→ red axis      (-128 to +127)
# b* = blue  ←→ yellow axis   (-128 to +127)

# L* = 116 × f(Y/Yn) - 16
# a* = 500 × (f(X/Xn) - f(Y/Yn))
# b* = 200 × (f(Y/Yn) - f(Z/Zn))

# where f(t) = t^(1/3)  if t > 0.008856
#              else  7.787t + 16/116

def xyz_to_lab(xyz):
    """
    Input : (H,W,3) XYZ
    Output: (H,W,3) L*a*b*
      L* : 0-100
      a* : -128 to 127
      b* : -128 to 127
    """
    # Normalize by D65 white point
    xyz_n = xyz / _XYZ_D65[np.newaxis, np.newaxis, :]
    fx = _f(xyz_n[..., 0])
    fy = _f(xyz_n[..., 1])
    fz = _f(xyz_n[..., 2])

    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)

    return np.stack([L, a, b], axis=-1)

def lab_to_xyz(lab):
    L, a, b = lab[...,0], lab[...,1], lab[...,2]
    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    delta = 6.0 / 29.0
    def f_inv(t):
        return np.where(t > delta,
                        t**3,
                        3 * delta**2 * (t - 4.0/29.0))

    xyz = np.stack([f_inv(fx), f_inv(fy), f_inv(fz)], axis=-1)
    return xyz * _XYZ_D65[np.newaxis, np.newaxis, :]

# lab_to_lch(lab)

# What: Converts L*a*b* to L*C*h* — the format the paper uses directly.

# Why: Instead of a* and b* (cartesian), use C* and h* (polar). 
# More intuitive — C* is how colorful, h* is which color.


# ── CIE L*a*b* → L*C*h* ──────────────────────────────────────────────────
def lab_to_lch(lab):
    """
    Input : (H,W,3) L*a*b*
    Output: (H,W,3) L*C*h*
      L* : lightness  0-100
      C* : chroma     0-100+
      h* : hue angle  0 to 2π  (radians)
    """
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    C = np.sqrt(a**2 + b**2)
    h = np.arctan2(b, a)          # -π to π
    h = np.where(h < 0, h + 2*np.pi, h)   # shift to 0 to 2π

    return np.stack([L, C, h], axis=-1)

def lch_to_lab(lch):
    L = lch[..., 0]
    C = lch[..., 1]
    h = lch[..., 2]

    a = C * np.cos(h)
    b = C * np.sin(h)
    return np.stack([L, a, b], axis=-1)


# ── Full pipeline: sRGB uint8 → L*C*h* float ─────────────────────────────
def srgb_to_lch(img_uint8):
    """
    Full conversion: sRGB uint8 → L*C*h* float
    Used by photometric compensation module.

    Input : (H,W,3) uint8  BGR (OpenCV format)
    Output: (H,W,3) float64
      channel 0: L*  (lightness,  0-100)
      channel 1: C*  (chroma,     0-~150)
      channel 2: h*  (hue,        0-2π)
    """
    # OpenCV loads BGR → convert to RGB first
    img_rgb = img_uint8[..., ::-1].copy()
    linear  = srgb_to_linear(img_rgb)
    xyz     = linear_rgb_to_xyz(linear)
    lab     = xyz_to_lab(xyz)
    lch     = lab_to_lch(lab)
    return lch


def lch_to_srgb(lch):
    """
    Full conversion back: L*C*h* float → sRGB uint8 BGR
    """
    lab    = lch_to_lab(lch)
    xyz    = lab_to_xyz(lab)
    linear = xyz_to_linear_rgb(xyz)
    srgb   = linear_to_srgb(linear)
    # RGB → BGR for OpenCV
    return srgb[..., ::-1].copy()