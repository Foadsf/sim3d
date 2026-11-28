"""Blind pure-CPU Visual-Inertial Multi-Camera 3D Scanner (System Under Test).

Consumes ONLY noisy synthetic PNG frames, noisy IMU logs, and static rig intrinsics/extrinsics.
Never accesses ground-truth trajectories, meshes, or landmark IDs.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, sobel
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from sim3d.config import CameraSpec, parse_experiment_dict
from sim3d.math_se3 import rotmat_to_quat_xyzw, so3_exp, so3_log
from sim3d.scene import write_ply_points
from sim3d.sensors import distort_normalized, undistort_normalized

@dataclass
class MapPoint:
    xyz_w: np.ndarray        # (3,) metric world coordinates
    patch: np.ndarray        # (P*P,) zero-mean unit-norm grayscale descriptor
    obs_count: int = 1

def _load_gray(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]

def _shi_tomasi_corners(gray: np.ndarray, max_corners: int = 160, border: int = 8) -> np.ndarray:
    """Pure-NumPy/SciPy Shi-Tomasi minimum-eigenvalue corner detector."""
    ix = sobel(gray, axis=1)
    iy = sobel(gray, axis=0)
    sxx = gaussian_filter(ix * ix, sigma=1.1)
    syy = gaussian_filter(iy * iy, sigma=1.1)
    sxy = gaussian_filter(ix * iy, sigma=1.1)
    disc = np.sqrt(np.maximum((sxx - syy) ** 2 + 4.0 * sxy * sxy, 0.0))
    lmin = 0.5 * ((sxx + syy) - disc)

    lmin[:border, :] = 0.0
    lmin[-border:, :] = 0.0
    lmin[:, :border] = 0.0
    lmin[:, -border:] = 0.0

    is_peak = (lmin == maximum_filter(lmin, size=7)) & (lmin > np.percentile(lmin, 85) * 0.25 + 1e-6)
    ys, xs = np.nonzero(is_peak)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    scores = lmin[ys, xs]
    order = np.argsort(scores)[::-1][:max_corners]
    return np.column_stack([xs[order].astype(np.float64) + 0.5, ys[order].astype(np.float64) + 0.5])

def _extract_zncc_patches(gray: np.ndarray, uv: np.ndarray, half_win: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized (N, (2h+1)^2) grayscale patches via bilinear interpolation."""
    offs = np.arange(-half_win, half_win + 1, dtype=np.float64)
    du, dv = np.meshgrid(offs, offs)
    du_f = du.ravel()[None, :]  # (1, P)
    dv_f = dv.ravel()[None, :]

    u_grid = uv[:, 0:1] - 0.5 + du_f
    v_grid = uv[:, 1:2] - 0.5 + dv_f
    h, w = gray.shape
    in_b = (
        (uv[:, 0] >= half_win + 1)
        & (uv[:, 0] <= w - half_win - 1)
        & (uv[:, 1] >= half_win + 1)
        & (uv[:, 1] <= h - half_win - 1)
    )
    vals = map_coordinates(gray, [v_grid.ravel(), u_grid.ravel()], order=1, mode="nearest").reshape(len(uv), -1)
    mean = np.mean(vals, axis=1, keepdims=True)
    centered = vals - mean
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    valid = in_b & (norm.ravel() > 0.025)
    patches = centered / np.maximum(norm, 1e-8)
    return patches, valid

def _project_batch(pts_c: np.ndarray, cam: CameraSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) camera-frame points to pixel coordinates (u, v, valid_mask)."""
    z = pts_c[:, 2]
    ok_z = z > 0.04
    z_safe = np.where(ok_z, z, 1.0)
    x = pts_c[:, 0] / z_safe
    y = pts_c[:, 1] / z_safe
    xd, yd = distort_normalized(x, y, cam.distortion_model, cam.distortion_coeffs)
    u = cam.fx * xd + cam.cx
    v = cam.fy * yd + cam.cy
    ok = ok_z & (u >= 4.0) & (u < cam.width - 4.0) & (v >= 4.0) & (v < cam.height - 4.0)
    return u, v, ok

def _gravity_align_rotmat(accel_mean: np.ndarray) -> np.ndarray:
    """Compute initial R_WI aligning measured specific force to +Z world up (yaw = 0)."""
    u = accel_mean / max(float(np.linalg.norm(accel_mean)), 1e-9)
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(u, ez)
    vn = float(np.linalg.norm(v))
    c = float(np.clip(np.dot(u, ez), -1.0, 1.0))
    if vn < 1e-8:
        return np.eye(3) if c > 0.0 else so3_exp(np.array([np.pi, 0.0, 0.0]))
    angle = float(np.arctan2(vn, c))
    return so3_exp((angle / vn) * v)

def _plane_sweep_stereo_depths(
    gray0: np.ndarray,
    gray1: np.ndarray,
    uv0: np.ndarray,
    cam0: CameraSpec,
    cam1: CameraSpec,
    R_c1_c0: np.ndarray,
    t_c1_c0: np.ndarray,
    z_min: float = 0.15,
    z_max: float = 1.60,
    n_planes: int = 56,
    half_win: int = 3,
    min_zncc: float = 0.78,
    unique_radius: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heterogeneous distortion-aware plane-sweep ZNCC stereo depth estimator.

    Returns (pts_c0, patches0, valid_mask) for all matched pixels in uv0.
    """
    patches0, valid0 = _extract_zncc_patches(gray0, uv0, half_win=half_win)
    n_pts = len(uv0)
    if n_pts == 0:
        return np.zeros((0, 3)), np.zeros((0, (2 * half_win + 1) ** 2)), np.zeros(0, dtype=bool)

    xd0 = (uv0[:, 0] - cam0.cx) / cam0.fx
    yd0 = (uv0[:, 1] - cam0.cy) / cam0.fy
    xu0, yu0 = undistort_normalized(xd0, yd0, cam0.distortion_model, cam0.distortion_coeffs)
    rays0 = np.column_stack([xu0, yu0, np.ones(n_pts, dtype=np.float64)])  # (N, 3)

    # Per-pixel rays of every patch tap in cam0. Each fronto-parallel plane hypothesis is warped into
    # cam1 tap-by-tap, so the focal-length ratio and lens distortion of the heterogeneous pair are
    # accounted for (a plain same-size patch at the projected centre decorrelates for f0 != f1).
    offs = np.arange(-half_win, half_win + 1, dtype=np.float64)
    du, dv = np.meshgrid(offs, offs)
    n_tap = du.size
    tap_u = uv0[:, 0:1] + du.ravel()[None, :]
    tap_v = uv0[:, 1:2] + dv.ravel()[None, :]
    txd = (tap_u - cam0.cx) / cam0.fx
    tyd = (tap_v - cam0.cy) / cam0.fy
    txu, tyu = undistort_normalized(txd.ravel(), tyd.ravel(), cam0.distortion_model, cam0.distortion_coeffs)
    tap_rays = np.stack([txu, tyu, np.ones_like(txu)], axis=1)  # (N*P, 3)

    if unique_radius is None:
        unique_radius = max(2, n_planes // 24)  # keep the exclusion zone ~constant in depth span
    inv_depths = np.linspace(1.0 / z_max, 1.0 / z_min, n_planes)
    depths = 1.0 / inv_depths
    scores = np.full((n_pts, n_planes), -1.0, dtype=np.float64)
    h1, w1 = gray1.shape
    margin = half_win + 1.0

    for d_idx, z in enumerate(depths):
        pts_c1 = (tap_rays * z) @ R_c1_c0.T + t_c1_c0[None, :]
        zc = pts_c1[:, 2]
        z_ok = zc > 0.04
        zs = np.where(z_ok, zc, 1.0)
        xd, yd = distort_normalized(pts_c1[:, 0] / zs, pts_c1[:, 1] / zs, cam1.distortion_model, cam1.distortion_coeffs)
        u1 = (cam1.fx * xd + cam1.cx).reshape(n_pts, n_tap)
        v1 = (cam1.fy * yd + cam1.cy).reshape(n_pts, n_tap)
        in_b = z_ok.reshape(n_pts, n_tap) & (u1 >= margin) & (u1 <= w1 - margin) & (v1 >= margin) & (v1 <= h1 - margin)
        ok1 = np.all(in_b, axis=1)
        vals = map_coordinates(gray1, [(v1 - 0.5).ravel(), (u1 - 0.5).ravel()], order=1, mode="nearest").reshape(n_pts, n_tap)
        vals = vals - np.mean(vals, axis=1, keepdims=True)
        nrm = np.linalg.norm(vals, axis=1, keepdims=True)
        p1 = vals / np.maximum(nrm, 1e-8)
        corr = np.sum(patches0 * p1, axis=1)
        scores[:, d_idx] = np.where(valid0 & ok1 & (nrm.ravel() > 0.02), corr, -1.0)

    best_idx = np.argmax(scores, axis=1)
    best_sc = scores[np.arange(n_pts), best_idx]

    # Parabolic sub-plane inverse-depth refinement + uniqueness check
    inv_d_ref = inv_depths[best_idx].copy()
    unique_ok = np.ones(n_pts, dtype=bool)
    for i in range(n_pts):
        bi = int(best_idx[i])
        if best_sc[i] < min_zncc:
            unique_ok[i] = False
            continue
        # Mask +/- 2 neighboring depth planes to check secondary peak margin
        mask_far = np.abs(np.arange(n_planes) - bi) > unique_radius
        if np.any(mask_far) and (best_sc[i] - float(np.max(scores[i, mask_far]))) < 0.03:
            unique_ok[i] = False
            continue
        if 0 < bi < n_planes - 1:
            s_m, s_0, s_p = scores[i, bi - 1], scores[i, bi], scores[i, bi + 1]
            denom = s_m - 2.0 * s_0 + s_p
            if denom < -1e-6:
                delta = np.clip(0.5 * (s_m - s_p) / denom, -0.5, 0.5)
                step = inv_depths[1] - inv_depths[0]
                inv_d_ref[i] = inv_depths[bi] + delta * step

    z_ref = 1.0 / np.maximum(inv_d_ref, 1e-4)
    pts_c0_best = rays0 * z_ref[:, None]
    return pts_c0_best, patches0, valid0 & unique_ok

def _grid_consensus(z: np.ndarray, ok: np.ndarray, rel_tol: float = 0.03, radius: int = 2, min_agree: int = 10) -> np.ndarray:
    """Keep only grid depths that >= min_agree valid grid neighbours (within `radius`) agree with to rel_tol.

    Rejects the isolated wrong plane-sweep matches that dominate the mean surface error.
    """
    ny, nx = z.shape
    zz = np.where(ok, z, np.nan)
    pad = np.pad(zz, radius, constant_values=np.nan)
    stack = np.stack(
        [pad[radius + a : radius + a + ny, radius + b : radius + b + nx]
         for a in range(-radius, radius + 1) for b in range(-radius, radius + 1) if a or b]
    )
    with np.errstate(invalid="ignore"):
        agree = (np.abs(stack - zz[None]) < rel_tol * zz[None]).sum(axis=0)
    return ok & (agree >= min_agree)

def _track_map_in_image(
    gray: np.ndarray,
    map_pts: list[MapPoint],
    R_wc: np.ndarray,
    p_wc: np.ndarray,
    cam: CameraSpec,
    search_radius: int = 8,
    half_win: int = 3,
    min_zncc: float = 0.78,
) -> list[tuple[int, float, float]]:
    """Local ZNCC patch search around projected 3D map points with subpixel refinement."""
    if not map_pts:
        return []
    X_w = np.asarray([m.xyz_w for m in map_pts], dtype=np.float64)
    pts_c = (X_w - p_wc[None, :]) @ R_wc
    u_pred, v_pred, ok = _project_batch(pts_c, cam)

    offs = np.arange(-search_radius, search_radius + 1, dtype=np.float64)
    du, dv = np.meshgrid(offs, offs)
    cand_offsets = np.column_stack([du.ravel(), dv.ravel()])  # (S, 2)
    side = 2 * search_radius + 1

    matches: list[tuple[int, float, float]] = []
    for m_idx in np.nonzero(ok)[0]:
        u0, v0 = u_pred[m_idx], v_pred[m_idx]
        cands = cand_offsets + np.array([[u0, v0]])
        patches, val = _extract_zncc_patches(gray, cands, half_win=half_win)
        if not np.any(val):
            continue
        sc = np.where(val, patches @ map_pts[m_idx].patch, -1.0)
        bi = int(np.argmax(sc))
        if sc[bi] < min_zncc:
            continue
        # Subpixel quadratic refinement inside the search grid
        gr, gc = divmod(bi, side)
        du_sub, dv_sub = 0.0, 0.0
        sc2d = sc.reshape(side, side)
        if 0 < gc < side - 1:
            denom = sc2d[gr, gc - 1] - 2.0 * sc2d[gr, gc] + sc2d[gr, gc + 1]
            if denom < -1e-6:
                du_sub = float(np.clip(0.5 * (sc2d[gr, gc - 1] - sc2d[gr, gc + 1]) / denom, -0.5, 0.5))
        if 0 < gr < side - 1:
            denom = sc2d[gr - 1, gc] - 2.0 * sc2d[gr, gc] + sc2d[gr + 1, gc]
            if denom < -1e-6:
                dv_sub = float(np.clip(0.5 * (sc2d[gr - 1, gc] - sc2d[gr + 1, gc]) / denom, -0.5, 0.5))
        matches.append((int(m_idx), float(cands[bi, 0] + du_sub), float(cands[bi, 1] + dv_sub)))
    return matches

def _refine_multicam_pose_pnp(
    R_wi_init: np.ndarray,
    p_w_init: np.ndarray,
    map_pts: list[MapPoint],
    obs_by_cam: list[tuple[CameraSpec, np.ndarray, np.ndarray, list[tuple[int, float, float]]]],
    gyro_reg_weight: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Joint multi-camera Huber PnP optimizing body pose (R_WI, p_W) with IMU rotation prior."""
    total_obs = sum(len(m) for _, _, _, m in obs_by_cam)
    if total_obs < 6:
        return R_wi_init, p_w_init

    def residuals(xi: np.ndarray) -> np.ndarray:
        dphi = xi[:3]
        dp = xi[3:]
        R_wi = R_wi_init @ so3_exp(dphi)
        p_w = p_w_init + dp
        res = []
        for cam, R_ic, t_ic, matches in obs_by_cam:
            if not matches:
                continue
            R_wc = R_wi @ R_ic
            p_wc = p_w + R_wi @ t_ic
            X_w = np.asarray([map_pts[i].xyz_w for i, _, _ in matches], dtype=np.float64)
            pts_c = (X_w - p_wc[None, :]) @ R_wc
            z = np.maximum(pts_c[:, 2], 0.05)
            xd, yd = distort_normalized(pts_c[:, 0] / z, pts_c[:, 1] / z, cam.distortion_model, cam.distortion_coeffs)
            u_hat = cam.fx * xd + cam.cx
            v_hat = cam.fy * yd + cam.cy
            u_obs = np.asarray([u for _, u, _ in matches], dtype=np.float64)
            v_obs = np.asarray([v for _, _, v in matches], dtype=np.float64)
            res.append(u_hat - u_obs)
            res.append(v_hat - v_obs)
        # Weak IMU gyroscope prior prevents rotational blow-up during textureless frames
        res.append(gyro_reg_weight * dphi)
        return np.concatenate(res)

    sol = least_squares(residuals, np.zeros(6, dtype=np.float64), loss="huber", f_scale=1.5, max_nfev=35)
    return R_wi_init @ so3_exp(sol.x[:3]), p_w_init + sol.x[3:]

def _icp_translation(
    b_pts: np.ndarray,
    R_wi: np.ndarray,
    map_xyz: np.ndarray,
    starts: list[np.ndarray],
    iters: int = 40,
    trim: float = 0.6,
    gate_m: float = 0.12,
) -> tuple[np.ndarray, float]:
    """Trimmed point-to-point ICP for the body position with the gyro-propagated rotation held fixed.

    ``b_pts`` are stereo points in the body frame; world points are ``p + b_pts @ R_wi.T``. Several
    start positions are tried and the one with the lowest truncated residual wins.
    Returns (position, mean truncated residual in metres).
    """
    tree = cKDTree(map_xyz)
    best_p, best_cost = starts[0].copy(), np.inf
    base = b_pts @ R_wi.T
    for p0 in starts:
        p = p0.copy()
        for _ in range(iters):
            q = p[None, :] + base
            d, idx = tree.query(q, distance_upper_bound=gate_m)
            fin = np.isfinite(d)
            if int(fin.sum()) < 20:
                break
            fin_idx = np.nonzero(fin)[0]
            thr = np.quantile(d[fin_idx], trim)
            sel = fin_idx[d[fin_idx] <= thr]
            delta = (map_xyz[idx[sel]] - q[sel]).mean(axis=0)
            p = p + delta
            if float(np.linalg.norm(delta)) < 3e-4:
                break
        d, _ = tree.query(p[None, :] + base, distance_upper_bound=gate_m)
        cost = float(np.mean(np.minimum(np.where(np.isfinite(d), d, gate_m), gate_m)))
        if cost < best_cost:
            best_p, best_cost = p, cost
    return best_p, best_cost

def _inertial_position_smoother(
    t_frames: list[float],
    p_frames: list[np.ndarray],
    imu_t: np.ndarray,
    imu_g: np.ndarray,
    imu_a: np.ndarray,
    R0: np.ndarray,
    sigma_p: float = 0.03,
    sigma_bias: float = 0.05,
    gravity_weight: float = 0.5,
) -> list[np.ndarray] | None:
    """Fit p(t) = p0 + v0 tau + gw tau^2/2 + double-integral of R(f - b) to the frame-to-map positions.

    With the gyro-integrated rotation R(t) known, the accelerometer makes the position trajectory
    linear in 9 unknowns (v0, free gravity vector gw absorbing the unknown world tilt, and accel bias b),
    which averages the independent per-frame registration noise over the whole window.
    Returns smoothed positions, or None when the fit is not trustworthy.
    """
    n = len(t_frames)
    if n < 5 or len(imu_t) < 10:
        return None
    t0 = t_frames[0]
    sel = imu_t >= t0 - 1e-9
    ti, gi, ai = imu_t[sel], imu_g[sel], imu_a[sel]
    if len(ti) < 10 or ti[-1] < t_frames[-1] - 1e-6:
        return None
    # Rotation at every IMU sample (midpoint rule), starting from R0 at the first frame time
    Rs = np.empty((len(ti), 3, 3))
    R = R0.copy()
    Rs[0] = R
    for i in range(1, len(ti)):
        g_mid = 0.5 * (gi[i - 1] + gi[i])
        R = R @ so3_exp(g_mid * (ti[i] - ti[i - 1]))
        Rs[i] = R
    # Accel and bias-direction integrands in the world frame
    a_w = np.einsum("nij,nj->ni", Rs, ai)
    dt = np.diff(ti)

    def double_cumtrapz(y: np.ndarray) -> np.ndarray:
        v = np.zeros_like(y)
        v[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * dt[:, None], axis=0)
        s = np.zeros_like(y)
        s[1:] = np.cumsum(0.5 * (v[1:] + v[:-1]) * dt[:, None], axis=0)
        return s

    P_f = double_cumtrapz(a_w)
    Q = np.stack([double_cumtrapz(Rs[:, :, a]) for a in range(3)], axis=2)  # (N, 3, 3): column a = int int R e_a
    tf = np.asarray(t_frames, dtype=np.float64)
    tau = tf - t0
    Pf_k = np.column_stack([np.interp(tf, ti, P_f[:, a]) for a in range(3)])
    Q_k = np.empty((n, 3, 3))
    for r in range(3):
        for c in range(3):
            Q_k[:, r, c] = np.interp(tf, ti, Q[:, r, c])
    p_obs = np.asarray(p_frames, dtype=np.float64)
    rows_a, rows_y = [], []
    for k in range(1, n):  # frame 0 anchors the gauge (p0 = p_frames[0])
        A = np.zeros((3, 9))
        A[:, 0:3] = tau[k] * np.eye(3)
        A[:, 3:6] = 0.5 * tau[k] ** 2 * np.eye(3)
        A[:, 6:9] = -Q_k[k]
        rows_a.append(A)
        rows_y.append(p_obs[k] - p_obs[0] - Pf_k[k])
    w_b = sigma_p / sigma_bias
    rows_a.append(w_b * np.hstack([np.zeros((3, 6)), np.eye(3)]))
    rows_y.append(np.zeros(3))
    A_all = np.vstack(rows_a)
    y_all = np.concatenate(rows_y)
    x, *_ = np.linalg.lstsq(A_all, y_all, rcond=None)
    # |gw| = 9.80665 (soft, linearised): pins the free gravity vector to its known magnitude
    for _ in range(4):
        gn = x[3:6] / max(float(np.linalg.norm(x[3:6])), 1e-9)
        row = np.zeros((1, 9))
        row[0, 3:6] = gn * gravity_weight
        A_g = np.vstack([A_all, row])
        y_g = np.concatenate([y_all, [9.80665 * gravity_weight]])
        x, *_ = np.linalg.lstsq(A_g, y_g, rcond=None)
    fit = np.vstack(rows_a[:-1]) @ x
    rms = float(np.sqrt(np.mean((fit - np.concatenate(rows_y[:-1])) ** 2)))
    if not np.isfinite(rms) or rms > 0.1:
        return None
    p0 = p_obs[0]
    out = [p0.copy()]
    for k in range(1, n):
        out.append(p0 + Pf_k[k] + A_all[3 * (k - 1) : 3 * k] @ x)
    return out

def run_blind_android_scanner(
    dataset_dir: Path,
    out_dir: Path,
    dense_stride: int = 3,
    dense_keyframe_step: int = 2,
    match_oversample: int = 3,
) -> dict[str, object]:
    """Execute the blind visual-inertial stereo 3D scanner on a sim3d dataset bundle."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = parse_experiment_dict(manifest["config"])
    cams = cfg.rig.cameras
    if len(cams) < 2:
        raise ValueError("Multi-camera stereo scanner requires at least 2 physical cameras in the rig.")
    cam0, cam1 = cams[0], cams[1]

    # Static rig extrinsics (known from factory/empirical calibration, never ground-truth poses)
    R_ic0 = so3_exp(np.asarray(cam0.rotvec_i_c, dtype=np.float64))
    t_ic0 = np.asarray(cam0.t_i_c, dtype=np.float64)
    R_ic1 = so3_exp(np.asarray(cam1.rotvec_i_c, dtype=np.float64))
    t_ic1 = np.asarray(cam1.t_i_c, dtype=np.float64)
    R_c1_c0 = R_ic1.T @ R_ic0
    t_c1_c0 = R_ic1.T @ (t_ic0 - t_ic1)

    # Load noisy IMU CSV
    imu_t, imu_g, imu_a = [], [], []
    with (dataset_dir / "imu0" / "data.csv").open("r", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            imu_t.append(int(row[0]) * 1e-9)
            imu_g.append([float(row[1]), float(row[2]), float(row[3])])
            imu_a.append([float(row[4]), float(row[5]), float(row[6])])
    imu_t_arr = np.asarray(imu_t, dtype=np.float64)
    imu_g_arr = np.asarray(imu_g, dtype=np.float64)
    imu_a_arr = np.asarray(imu_a, dtype=np.float64)

    # Load camera frame index CSVs (timestamps + PNG filenames only)
    def _load_cam_csv(cam_id: str) -> list[tuple[float, Path]]:
        rows = []
        with (dataset_dir / cam_id / "data.csv").open("r", encoding="utf-8") as fh:
            for r in csv.reader(fh):
                if not r or r[0].startswith("#"):
                    continue
                rows.append((int(r[0]) * 1e-9, dataset_dir / cam_id / "data" / r[1]))
        return rows

    stream0 = _load_cam_csv(cam0.cam_id)
    stream1 = _load_cam_csv(cam1.cam_id)
    n_frames = min(len(stream0), len(stream1))

    # Initialize scanner pose at t0 with gravity alignment from noisy accelerometer
    R_wi = _gravity_align_rotmat(np.mean(imu_a_arr[: min(10, len(imu_a_arr))], axis=0))
    p_w = np.zeros(3, dtype=np.float64)
    v_w = np.zeros(3, dtype=np.float64)
    t_prev = stream0[0][0]

    map_pts: list[MapPoint] = []
    dense_cloud: list[np.ndarray] = []
    dense_frames: list[tuple[int, np.ndarray]] = []
    dense_colors: list[np.ndarray] = []
    est_poses: list[tuple[float, np.ndarray, np.ndarray]] = []

    # Regular dense pixel grid for multi-view surface reconstruction
    # The matcher oversamples the requested grid (stride // match_oversample); the neighbour-consensus
    # filter below then removes the extra wrong matches, so the net output is denser and cleaner.
    grid_stride = max(1, int(dense_stride) // max(1, int(match_oversample)))
    uu_d, vv_d = np.meshgrid(
        np.arange(6, cam0.width - 6, grid_stride, dtype=np.float64) + 0.5,
        np.arange(6, cam0.height - 6, grid_stride, dtype=np.float64) + 0.5,
    )
    grid_shape = uu_d.shape
    uv_dense = np.column_stack([uu_d.ravel(), vv_d.ravel()])

    # Coarse per-frame stereo cloud used for frame-to-map registration (the grid is fixed, 2 px)
    uu_c, vv_c = np.meshgrid(
        np.arange(6, cam0.width - 6, 2, dtype=np.float64) + 0.5,
        np.arange(6, cam0.height - 6, 2, dtype=np.float64) + 0.5,
    )
    coarse_shape = uu_c.shape
    uv_coarse = np.column_stack([uu_c.ravel(), vv_c.ravel()])
    map_cloud: list[np.ndarray] = []  # world-frame coarse clouds of previous frames

    for k in range(n_frames):
        t_k, p0_path = stream0[k]
        _, p1_path = stream1[k]
        gray0 = _load_gray(p0_path)
        gray1 = _load_gray(p1_path)

        c_pts, _, c_ok = _plane_sweep_stereo_depths(
            gray0, gray1, uv_coarse, cam0, cam1, R_c1_c0, t_c1_c0, n_planes=48, min_zncc=0.75
        )
        c_ok = _grid_consensus(c_pts[:, 2].reshape(coarse_shape), c_ok.reshape(coarse_shape), min_agree=6).ravel()
        b_pts = t_ic0[None, :] + c_pts[c_ok] @ R_ic0.T  # body-frame stereo points

        if k > 0:
            # 1. Propagate orientation using noisy IMU gyro between t_prev and t_k
            # Piecewise segments [t_prev, samples..., t_k] with the gyro linearly interpolated at each
            # segment midpoint (a sample-and-hold loop drops the tail t_last_sample..t_k: ~1.5% angle).
            inside = imu_t_arr[(imu_t_arr > t_prev) & (imu_t_arr < t_k)]
            knots = np.concatenate([[t_prev], inside, [t_k]])
            mids = 0.5 * (knots[:-1] + knots[1:])
            g_mid = np.column_stack([np.interp(mids, imu_t_arr, imu_g_arr[:, a]) for a in range(3)])
            R_pred = R_wi.copy()
            for seg_dt, g_seg in zip(np.diff(knots), g_mid):
                R_pred = R_pred @ so3_exp(g_seg * seg_dt)
            p_pred = p_w + v_w * (t_k - t_prev)

            # 1b. Frame-to-map translation by trimmed ICP of the stereo cloud (large inter-frame motion
            # defeats a +-8 px patch search; the gyro-propagated rotation is trusted, translation is not).
            if len(b_pts) >= 20 and map_cloud:
                map_xyz = np.vstack(map_cloud[-4:])
                recent_c = map_cloud[-1].mean(axis=0)
                new_c = (p_w[None, :] + b_pts @ R_pred.T).mean(axis=0)
                starts = [p_pred, p_w.copy(), p_w + (recent_c - new_c)]
                p_icp, icp_cost = _icp_translation(b_pts, R_pred, map_xyz, starts)
                if icp_cost < 0.06:
                    p_pred = p_icp

            # 2. Track active 3D map points in both physical cameras
            R_wc0_p, p_wc0_p = R_pred @ R_ic0, p_pred + R_pred @ t_ic0
            R_wc1_p, p_wc1_p = R_pred @ R_ic1, p_pred + R_pred @ t_ic1
            m0 = _track_map_in_image(gray0, map_pts, R_wc0_p, p_wc0_p, cam0)
            m1 = _track_map_in_image(gray1, map_pts, R_wc1_p, p_wc1_p, cam1)

            # 3. Joint multi-camera Huber PnP pose refinement
            R_new, p_new = _refine_multicam_pose_pnp(
                R_pred,
                p_pred,
                map_pts,
                [(cam0, R_ic0, t_ic0, m0), (cam1, R_ic1, t_ic1, m1)],
            )
            # Only accept the patch-based refinement when it is a small, well-supported correction
            small = (
                len(m0) + len(m1) >= 30
                and float(np.linalg.norm(p_new - p_pred)) < 0.01
                and float(np.linalg.norm(so3_log(R_pred.T @ R_new))) < np.deg2rad(0.5)
            )
            if not small:
                R_new, p_new = R_pred, p_pred
            dt_f = max(t_k - t_prev, 1e-4)
            v_w = 0.7 * ((p_new - p_w) / dt_f) + 0.3 * v_w
            R_wi, p_w = R_new, p_new
            t_prev = t_k

        est_poses.append((t_k, p_w.copy(), R_wi.copy()))
        R_wc0, p_wc0 = R_wi @ R_ic0, p_w + R_wi @ t_ic0
        if len(b_pts):
            map_cloud.append(p_w[None, :] + b_pts @ R_wi.T)

        # 4. Replenish sparse 3D stereo map on every frame using heterogeneous plane-sweep
        corners = _shi_tomasi_corners(gray0, max_corners=120)
        pts_c0, patches0, ok_st = _plane_sweep_stereo_depths(
            gray0, gray1, corners, cam0, cam1, R_c1_c0, t_c1_c0, n_planes=48, min_zncc=0.80
        )
        for pt_c, pat in zip(pts_c0[ok_st], patches0[ok_st]):
            pt_w = p_wc0 + R_wc0 @ pt_c
            map_pts.append(MapPoint(xyz_w=pt_w, patch=pat))
        # Cap active sliding-window map size for bounded CPU latency
        if len(map_pts) > 450:
            map_pts = map_pts[-450:]

        # 5. Dense multi-view surface fusion on keyframes
        if k % dense_keyframe_step == 0:
            rgb0 = np.asarray(Image.open(p0_path).convert("RGB"), dtype=np.float64) / 255.0
            d_pts_c0, _, d_ok = _plane_sweep_stereo_depths(
                gray0, gray1, uv_dense, cam0, cam1, R_c1_c0, t_c1_c0, n_planes=48, min_zncc=0.75
            )
            d_ok = _grid_consensus(d_pts_c0[:, 2].reshape(grid_shape), d_ok.reshape(grid_shape)).ravel()
            if np.any(d_ok):
                uv_ok = uv_dense[d_ok]
                cols = rgb0[np.clip(uv_ok[:, 1].astype(int), 0, cam0.height - 1),
                            np.clip(uv_ok[:, 0].astype(int), 0, cam0.width - 1)]
                dense_frames.append((k, d_pts_c0[d_ok]))  # camera-frame points; fused after smoothing
                dense_colors.append(cols)

    # 6. Inertial-aided batch smoothing of the frame-to-map positions (rotation stays gyro-integrated)
    p_smooth = _inertial_position_smoother(
        [e[0] for e in est_poses], [e[1] for e in est_poses], imu_t_arr, imu_g_arr, imu_a_arr, est_poses[0][2]
    )
    if p_smooth is not None:
        est_poses = [(t_s, p_smooth[i], Rw) for i, (t_s, _, Rw) in enumerate(est_poses)]
    for k_f, pts_c in dense_frames:
        _, pw_k, Rw_k = est_poses[k_f]
        dense_cloud.append((pw_k + Rw_k @ t_ic0)[None, :] + pts_c @ (Rw_k @ R_ic0).T)

    out_dir.mkdir(parents=True, exist_ok=True)
    est_traj_path = out_dir / "est_trajectory.tum"
    tum_lines = ["# timestamp tx ty tz qx qy qz qw"]
    for t_s, pw, Rw in est_poses:
        qx, qy, qz, qw = rotmat_to_quat_xyzw(Rw)
        tum_lines.append(
            f"{t_s:.9f} {pw[0]:.8f} {pw[1]:.8f} {pw[2]:.8f} {qx:.8f} {qy:.8f} {qz:.8f} {qw:.8f}"
        )
    est_traj_path.write_text("\n".join(tum_lines) + "\n", encoding="utf-8")

    cloud_xyz = np.vstack(dense_cloud) if dense_cloud else np.zeros((0, 3), dtype=np.float64)
    cloud_rgb = np.vstack(dense_colors) if dense_colors else None
    est_ply_path = out_dir / "est_reconstruction.ply"
    write_ply_points(est_ply_path, cloud_xyz, cloud_rgb)

    return {
        "n_frames_processed": n_frames,
        "n_reconstructed_points": int(len(cloud_xyz)),
        "est_trajectory": str(est_traj_path),
        "est_reconstruction": str(est_ply_path),
    }
