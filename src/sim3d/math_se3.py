"""Exact SO(3)/SE(3) Lie algebra primitives, Hamilton quaternions, and deterministic PRNG derivation.

Conventions:
  - World frame W: right-handed ENU (+X East, +Y North, +Z Up), g_W = [0, 0, -9.80665] m/s^2.
  - Camera frame C: OpenCV/COLMAP (+X right, +Y down, +Z forward).
  - Quaternions: Hamilton scalar-first [w, x, y, z] internally (matches MuJoCo & COLMAP).
"""

from __future__ import annotations

import hashlib
import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

def derive_seed(master_seed: int, *tags: object) -> int:
    """Derive a cross-platform 64-bit deterministic seed via SHA-256."""
    h = hashlib.sha256()
    h.update(str(int(master_seed)).encode("utf-8"))
    for tag in tags:
        h.update(b"::")
        h.update(str(tag).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)

def make_rng(master_seed: int, *tags: object) -> np.random.Generator:
    """Return a PCG64 generator uniquely keyed to (master_seed, *tags)."""
    return np.random.Generator(np.random.PCG64(derive_seed(master_seed, *tags)))

def hat(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix [v]_x for v in R^3."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]],
        dtype=np.float64,
    )

def vee(M: np.ndarray) -> np.ndarray:
    """Inverse of hat: extracts v from skew-symmetric 3x3 matrix."""
    return np.array([M[2, 1], M[0, 2], M[1, 0]], dtype=np.float64)

def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via Rodrigues' formula with small-angle Taylor series."""
    phi = np.asarray(phi, dtype=np.float64)
    theta2 = float(np.dot(phi, phi))
    K = hat(phi)
    if theta2 < 1e-12:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        theta = np.sqrt(theta2)
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / theta2
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)

def so3_log(R: np.ndarray) -> np.ndarray:
    """Logarithm map SO(3) -> so(3) with numerically stable handling near 0 and pi."""
    R = np.asarray(R, dtype=np.float64)
    cos_theta = np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_theta))
    if theta < 1e-7:
        scale = 0.5 * (1.0 + (theta * theta) / 6.0)
        return scale * vee(R - R.T)
    if np.pi - theta < 1e-6:
        # Near pi: extract axis from symmetric part R + I
        B = 0.5 * (R + np.eye(3, dtype=np.float64))
        idx = int(np.argmax(np.diag(B)))
        axis = B[:, idx] / np.sqrt(max(B[idx, idx], 1e-16))
        return theta * axis
    return (theta / (2.0 * np.sin(theta))) * vee(R - R.T)

def so3_right_jacobian(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian J_r(phi) of SO(3) such that Exp(phi)^T d/dt Exp(phi) = [J_r(phi) dphi/dt]_x."""
    phi = np.asarray(phi, dtype=np.float64)
    theta2 = float(np.dot(phi, phi))
    K = hat(phi)
    if theta2 < 1e-12:
        c1 = 0.5 - theta2 / 24.0
        c2 = 1.0 / 6.0 - theta2 / 120.0
    else:
        theta = np.sqrt(theta2)
        c1 = (1.0 - np.cos(theta)) / theta2
        c2 = (theta - np.sin(theta)) / (theta2 * theta)
    return np.eye(3, dtype=np.float64) - c1 * K + c2 * (K @ K)

def rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit Hamilton quaternion [w, x, y, z] with w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return q

def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to TUM-convention quaternion [x, y, z, w]."""
    w, x, y, z = rotmat_to_quat_wxyz(R)
    return np.array([x, y, z, w], dtype=np.float64)

def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit Hamilton quaternion [w, x, y, z] to 3x3 rotation matrix."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )

def look_at_opencv(cam_pos: np.ndarray, target: np.ndarray, world_up: np.ndarray | None = None) -> np.ndarray:
    """Build R_WC (columns = camera X_right, Y_down, Z_forward in world frame)."""
    if world_up is None:
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    z_fwd = np.asarray(target, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    z_norm = np.linalg.norm(z_fwd)
    if z_norm < 1e-12:
        raise ValueError("cam_pos and target must not coincide")
    z_fwd /= z_norm
    x_right = np.cross(z_fwd, world_up)
    if np.linalg.norm(x_right) < 1e-8:
        x_right = np.cross(z_fwd, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    x_right /= np.linalg.norm(x_right)
    y_down = np.cross(z_fwd, x_right)
    y_down /= np.linalg.norm(y_down)
    return np.column_stack([x_right, y_down, z_fwd])
