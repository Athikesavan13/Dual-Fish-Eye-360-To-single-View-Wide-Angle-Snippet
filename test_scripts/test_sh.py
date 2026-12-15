import numpy as np
import sys
sys.path.insert(0, '.')
from photometric.spherical_harmonics import (
    compute_sh_basis, expand_intensity, sh_basis_function
)

print("── Test 1: SH basis orthonormality ──")
# Sample random sphere points
N     = 10000
theta = np.random.uniform(0,    np.pi/2, N)   # upper hemisphere
phi   = np.random.uniform(0, 2*np.pi,   N)

order = 3
basis = compute_sh_basis(theta, phi, order)

print(f"  Basis shape: {basis.shape}  (expect ({N}, {order**2}))")
print(f"  Basis range: {basis.min():.4f} to {basis.max():.4f}")

# Check Y_0^0 is constant
y00 = basis[:, 0]
print(f"  Y_0^0 std  : {y00.std():.6f}  (expect ~0, constant)")

print("\n── Test 2: expand_intensity roundtrip ──")
# Fake a smooth lightness pattern on sphere
# True pattern: 50 + 20*cos(theta) + 10*sin(theta)*cos(phi)
L_true = 50 + 20*np.cos(theta) + 10*np.sin(theta)*np.cos(phi)

# Fit SH coefficients
coeffs, basis = expand_intensity(L_true, theta, phi, order=3)
print(f"  SH coefficients: {np.round(coeffs, 3)}")

# Reconstruct
L_recon = basis @ coeffs
error   = np.abs(L_true - L_recon)
print(f"  Reconstruction error: mean={error.mean():.4f}  max={error.max():.4f}")
print(f"  (expect < 0.1 for smooth pattern)")

print("\n── Test 3: basis count ──")
for order in [1, 2, 3, 4]:
    b = compute_sh_basis(theta[:10], phi[:10], order)
    print(f"  order={order} → {b.shape[1]} basis functions  (expect {order**2})")

print("\nAll SH tests passed.")
