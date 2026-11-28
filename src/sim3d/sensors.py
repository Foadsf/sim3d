"""Deterministic lens distortion, CMOS noise/Bayer pipeline, and Allan-variance IMU synthesis."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from sim3d.config import CameraSpec, FaultConfig, ImuSpec
from sim3d.math_se3 import GRAVITY_W, make_rng
from sim3d.trajectory import SE3BSplineTrajectory

def distort_normalized(
    x: np.ndarray,
    y: np.ndarray,
    model: str,
    coeffs: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Forward lens distortion mapping undistorted normalized (x, y) -> distorted (xd, yd)."""
    if model == "PINHOLE" or all(abs(c) < 1e-15 for c in coeffs):
        return x.copy(), y.copy()
    if model == "OPENCV":
        c = list(coeffs) + [0.0] * max(0, 5 - len(coeffs))
        k1, k2, p1, p2, k3 = c[:5]
        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return xd, yd
    if model == "OPENCV_FISHEYE":
        c = list(coeffs) + [0.0] * max(0, 4 - len(coeffs))
        k1, k2, k3, k4 = c[:4]
        r = np.sqrt(x * x + y * y)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        scale = np.where(r > 1e-10, theta_d / np.maximum(r, 1e-10), 1.0)
        return x * scale, y * scale
    raise ValueError(f"Unsupported distortion model: {model}")

def undistort_normalized(
    xd: np.ndarray,
    yd: np.ndarray,
    model: str,
    coeffs: tuple[float, ...],
    iters: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact iterative inversion of distort_normalized via Gauss-Newton / fixed-point."""
    if model == "PINHOLE" or all(abs(c) < 1e-15 for c in coeffs):
        return xd.copy(), yd.copy()
    if model == "OPENCV_FISHEYE":
        c = list(coeffs) + [0.0] * max(0, 4 - len(coeffs))
        k1, k2, k3, k4 = c[:4]
        rd = np.sqrt(xd * xd + yd * yd)
        theta = np.clip(rd, 0.0, 1.48)
        for _ in range(iters):
            t2 = theta * theta
            f = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
            df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
            theta = np.clip(theta - f / np.maximum(np.abs(df), 1e-8), 0.0, 1.52)
        r = np.tan(theta)
        scale = np.where(rd > 1e-10, r / np.maximum(rd, 1e-10), 1.0)
        return xd * scale, yd * scale
    if model == "OPENCV":
        x = xd.copy()
        y = yd.copy()
        eps = 1e-6
        for _ in range(iters):
            fx, fy = distort_normalized(x, y, model, coeffs)
            rx = fx - xd
            ry = fy - yd
            fx_x, fy_x = distort_normalized(x + eps, y, model, coeffs)
            fx_y, fy_y = distort_normalized(x, y + eps, model, coeffs)
            j11 = (fx_x - fx) / eps
            j21 = (fy_x - fy) / eps
            j12 = (fx_y - fx) / eps
            j22 = (fy_y - fy) / eps
            det = j11 * j22 - j12 * j21
            safe = np.where(np.abs(det) > 1e-10, det, 1.0)
            dx = (j22 * rx - j12 * ry) / safe
            dy = (-j21 * rx + j11 * ry) / safe
            x = x - np.clip(dx, -0.5, 0.5)
            y = y - np.clip(dy, -0.5, 0.5)
        return x, y
    raise ValueError(f"Unsupported distortion model: {model}")

def project_point_to_pixel(
    p_c: np.ndarray,
    cam: CameraSpec,
) -> tuple[float, float, bool]:
    """Project a single 3D camera-frame point into pixel coordinates (pixel-center convention)."""
    z = float(p_c[2])
    if z <= 1e-4:
        return 0.0, 0.0, False
    x = np.array([p_c[0] / z], dtype=np.float64)
    y = np.array([p_c[1] / z], dtype=np.float64)
    xd, yd = distort_normalized(x, y, cam.distortion_model, cam.distortion_coeffs)
    u = float(cam.fx * xd[0] + cam.cx)
    v = float(cam.fy * yd[0] + cam.cy)
    in_bounds = (0.0 <= u < cam.width) and (0.0 <= v < cam.height)
    return u, v, in_bounds

def _bayer_rggb_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """Apply RGGB Bayer CFA subsampling followed by vectorized bilinear demosaicing."""
    h, w, _ = rgb.shape
    mosaic = np.zeros((h, w), dtype=np.float64)
    mosaic[0::2, 0::2] = rgb[0::2, 0::2, 0]  # R
    mosaic[0::2, 1::2] = rgb[0::2, 1::2, 1]  # Gr
    mosaic[1::2, 0::2] = rgb[1::2, 0::2, 1]  # Gb
    mosaic[1::2, 1::2] = rgb[1::2, 1::2, 2]  # B

    pad = np.pad(mosaic, 1, mode="reflect")
    # Separable bilinear interpolation per channel mask
    r = np.zeros_like(mosaic)
    g = np.zeros_like(mosaic)
    b = np.zeros_like(mosaic)

    # Known sites
    r[0::2, 0::2] = mosaic[0::2, 0::2]
    g[0::2, 1::2] = mosaic[0::2, 1::2]
    g[1::2, 0::2] = mosaic[1::2, 0::2]
    b[1::2, 1::2] = mosaic[1::2, 1::2]

    # Interpolate R
    r[0::2, 1::2] = 0.5 * (pad[1:-1:2, 1:-1:2] + pad[1:-1:2, 3::2]) if w > 1 else 0.0
    r[1::2, 0::2] = 0.5 * (pad[1:-1:2, 1:-1:2] + pad[3::2, 1:-1:2]) if h > 1 else 0.0
    r[1::2, 1::2] = 0.25 * (
        pad[1:-1:2, 1:-1:2] + pad[1:-1:2, 3::2] + pad[3::2, 1:-1:2] + pad[3::2, 3::2]
    )

    # Interpolate B
    b[1::2, 0::2] = 0.5 * (pad[2::2, 0:-2:2] + pad[2::2, 2::2])
    b[0::2, 1::2] = 0.5 * (pad[0:-2:2, 2::2] + pad[2::2, 2::2])
    b[0::2, 0::2] = 0.25 * (
        pad[0:-2:2, 0:-2:2] + pad[0:-2:2, 2::2] + pad[2::2, 0:-2:2] + pad[2::2, 2::2]
    )

    # Interpolate G at R and B locations
    g[0::2, 0::2] = 0.25 * (
        pad[0:-2:2, 1:-1:2] + pad[2::2, 1:-1:2] + pad[1:-1:2, 0:-2:2] + pad[1:-1:2, 2::2]
    )
    g[1::2, 1::2] = 0.25 * (
        pad[1:-1:2, 2::2] + pad[3::2, 2::2] + pad[2::2, 1:-1:2] + pad[2::2, 3::2]
    )

    return np.stack([r, g, b], axis=-1)

def apply_cmos_and_optics(
    linear_rgb: np.ndarray,
    cam: CameraSpec,
    faults: FaultConfig,
    master_seed: int,
    frame_idx: int,
    apply_distortion_warp: bool = False,
) -> np.ndarray:
    """Apply optional distortion warp, optical PSF, Bayer CFA, Poisson+read noise, and sRGB quantization."""
    img = np.asarray(linear_rgb, dtype=np.float64)
    h, w, _ = img.shape

    if apply_distortion_warp and cam.distortion_model != "PINHOLE":
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
        xd = (uu - cam.cx) / cam.fx
        yd = (vv - cam.cy) / cam.fy
        xu, yu = undistort_normalized(xd, yd, cam.distortion_model, cam.distortion_coeffs)
        src_u = xu * cam.fx + cam.cx - 0.5
        src_v = yu * cam.fy + cam.cy - 0.5
        warped = np.empty_like(img)
        for ch in range(3):
            warped[..., ch] = map_coordinates(img[..., ch], [src_v, src_u], order=1, mode="constant", cval=0.0)
        img = warped

    if cam.psf_sigma_px > 1e-4:
        for ch in range(3):
            img[..., ch] = gaussian_filter(img[..., ch], sigma=cam.psf_sigma_px)

    # Convert linear scene radiance to photo-electrons
    signal_e = np.clip(img * cam.iso_gain * cam.full_well_e, 0.0, cam.full_well_e * 2.0)

    if faults.cmos_noise_enabled:
        rng = make_rng(master_seed, "cmos", cam.cam_id, frame_idx)
        noisy_e = rng.poisson(signal_e).astype(np.float64) + rng.normal(0.0, cam.read_noise_e, size=signal_e.shape)
    else:
        noisy_e = signal_e

    norm = np.clip(noisy_e / cam.full_well_e, 0.0, 1.0)

    if cam.bayer_pattern.upper() == "RGGB" and (h % 2 == 0) and (w % 2 == 0):
        norm = _bayer_rggb_roundtrip(norm)

    # Linear -> sRGB gamma encoding
    srgb = np.where(norm <= 0.0031308, 12.92 * norm, 1.055 * np.power(np.maximum(norm, 1e-12), 1.0 / 2.4) - 0.055)
    srgb = np.clip(srgb, 0.0, 1.0)

    if cam.bit_depth == 16:
        return np.round(srgb * 65535.0).astype(np.uint16)
    return np.round(srgb * 255.0).astype(np.uint8)

def synthesize_imu(
    traj: SE3BSplineTrajectory,
    imu: ImuSpec,
    faults: FaultConfig,
    master_seed: int,
) -> dict[str, np.ndarray]:
    """Generate deterministic high-rate IMU measurements + exact ground truth."""
    dt = 1.0 / float(imu.rate_hz)
    n_samples = int(np.floor((traj.t_end - traj.t_start) / dt)) + 1
    t_s = traj.t_start + np.arange(n_samples, dtype=np.float64) * dt

    gyro_gt = np.zeros((n_samples, 3), dtype=np.float64)
    accel_gt = np.zeros((n_samples, 3), dtype=np.float64)

    for k, tk in enumerate(t_s):
        st = traj.evaluate(tk)
        gyro_gt[k] = st.omega_i
        # Proper acceleration (specific force) in IMU body frame: R^T (a_W - g_W)
        accel_gt[k] = st.R_wi.T @ (st.a_w - GRAVITY_W)

    if not faults.imu_noise_enabled:
        return {
            "t_ns": np.round(t_s * 1e9).astype(np.int64),
            "gyro": gyro_gt.copy(),
            "accel": accel_gt.copy(),
            "gyro_gt": gyro_gt,
            "accel_gt": accel_gt,
            "bg": np.zeros_like(gyro_gt),
            "ba": np.zeros_like(accel_gt),
        }

    rng = make_rng(master_seed, "imu_stream")
    # Static calibration imperfections (scale factor + non-orthogonality)
    s_err = imu.scale_error_ppm * 1e-6
    M_g = np.eye(3) + rng.normal(0.0, imu.misalignment_rad, (3, 3))
    np.fill_diagonal(M_g, 1.0 + rng.normal(0.0, s_err, 3))
    M_a = np.eye(3) + rng.normal(0.0, imu.misalignment_rad, (3, 3))
    np.fill_diagonal(M_a, 1.0 + rng.normal(0.0, s_err, 3))

    # Discrete-time random walks and white noise from continuous Allan densities
    sqrt_dt = np.sqrt(dt)
    inv_sqrt_dt = 1.0 / sqrt_dt

    bg = np.zeros((n_samples, 3), dtype=np.float64)
    ba = np.zeros((n_samples, 3), dtype=np.float64)
    bg[0] = np.asarray(imu.gyro_bias_init, dtype=np.float64)
    ba[0] = np.asarray(imu.accel_bias_init, dtype=np.float64)

    dbg = rng.normal(0.0, imu.gyro_random_walk * sqrt_dt, size=(n_samples - 1, 3))
    dba = rng.normal(0.0, imu.accel_random_walk * sqrt_dt, size=(n_samples - 1, 3))
    bg[1:] = bg[0] + np.cumsum(dbg, axis=0)
    ba[1:] = ba[0] + np.cumsum(dba, axis=0)

    ng = rng.normal(0.0, imu.gyro_noise_density * inv_sqrt_dt, size=(n_samples, 3))
    na = rng.normal(0.0, imu.accel_noise_density * inv_sqrt_dt, size=(n_samples, 3))

    gyro_meas = (gyro_gt @ M_g.T) + bg + ng
    accel_meas = (accel_gt @ M_a.T) + ba + na

    if imu.gyro_quant_step > 0.0:
        gyro_meas = np.round(gyro_meas / imu.gyro_quant_step) * imu.gyro_quant_step
    if imu.accel_quant_step > 0.0:
        accel_meas = np.round(accel_meas / imu.accel_quant_step) * imu.accel_quant_step

    return {
        "t_ns": np.round(t_s * 1e9).astype(np.int64),
        "gyro": gyro_meas,
        "accel": accel_meas,
        "gyro_gt": gyro_gt,
        "accel_gt": accel_gt,
        "bg": bg,
        "ba": ba,
    }
