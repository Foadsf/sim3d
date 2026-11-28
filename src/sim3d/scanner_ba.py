"""Rolling-shutter visual-inertial bundle adjustment and multi-view dense stereo for the blind scanner.

The body trajectory is not a free pose per frame: between the IMU samples it *is* the integral of the
gyro and accelerometer, ``p(t) = v0 tau + gw tau^2 / 2 + int int R(t) (a - b_a)`` with ``R(t)`` the
bias-corrected gyro integral. Twelve global numbers (``v0``, free gravity vector ``gw``, accel bias ``b_a``,
gyro bias ``b_g``) therefore fix every camera pose at every image *row* time, which makes the rolling
shutter exact.

Scale: over a ~1 s single-axis orbit metric scale is nearly degenerate with the accelerometer bias (a 5 %
scale change costs < 0.5 mm of IMU misfit once ``b_a`` is free), so the scale is anchored to the 18 mm
stereo baseline instead (``stereo_baseline_scale``; cubic interpolation and 5x5 patches are needed, bilinear
sampling pixel-locks the disparity and biases the scale by 2-3 %). The twelve numbers are then refined by
direct photometric bundle adjustment (normalised patches, Huber, Schur LM over theta + inverse depths,
coarse to fine). Dense depth is a multi-view plane sweep per image, fused by cross-view consistency.

Yaw: positions from another estimator may sit in a frame yawed against the gyro anchor. The IMU model
cannot rotate positions relative to orientations (only a fake body-frame accel bias can mimic it), and
each surface point is seen over only ~+-50 deg of the orbit, so the photometric cost barely resists. The
IMU parameters are therefore fitted with a free rigid alignment of the positions, before and once during
the BA.

Uses only images, IMU samples and the static rig calibration (no ground truth).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, sobel, spline_filter
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from sim3d.config import CameraSpec
from sim3d.sensors import distort_normalized, undistort_normalized

G0 = 9.80665


def so3_exp_batch(w: np.ndarray) -> np.ndarray:
    """Rodrigues for (N, 3) rotation vectors -> (N, 3, 3)."""
    th = np.linalg.norm(w, axis=1)
    small = th < 1e-9
    ths = np.where(small, 1.0, th)
    k = w / ths[:, None]
    K = np.zeros((len(w), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s = np.where(small, 0.0, np.sin(th))[:, None, None]
    c = np.where(small, 0.0, 1.0 - np.cos(th))[:, None, None]
    R = np.eye(3)[None] + s * K + c * (K @ K)
    if np.any(small):  # first order for tiny angles
        Ws = np.zeros((int(small.sum()), 3, 3))
        ws = w[small]
        Ws[:, 0, 1], Ws[:, 0, 2], Ws[:, 1, 2] = -ws[:, 2], ws[:, 1], -ws[:, 0]
        Ws[:, 1, 0], Ws[:, 2, 0], Ws[:, 2, 1] = ws[:, 2], -ws[:, 1], ws[:, 0]
        R[small] = np.eye(3)[None] + Ws
    return R


# ----------------------------------------------------------------------------------------------
# IMU-integrated continuous trajectory
# ----------------------------------------------------------------------------------------------
class ImuTrajectory:
    """Body pose at any time from integrated IMU samples and theta = [v0, gw, b_a, b_g] (12)."""

    def __init__(self, imu_t: np.ndarray, imu_g: np.ndarray, imu_a: np.ndarray, R_anchor: np.ndarray,
                 t_anchor: float):
        self.ti = np.asarray(imu_t, dtype=np.float64)
        self.g_raw = np.asarray(imu_g, dtype=np.float64)
        self.a_raw = np.asarray(imu_a, dtype=np.float64)
        self.t0 = float(self.ti[0])
        self.R_anchor = R_anchor
        self.t_anchor = t_anchor
        self._bg: np.ndarray | None = None
        self._integrate(np.zeros(3))

    def _integrate(self, bg: np.ndarray) -> None:
        if self._bg is not None and np.array_equal(bg, self._bg):
            return
        ti, n = self.ti, len(self.ti)
        dt = np.diff(ti)
        w_mid = 0.5 * (self.g_raw[1:] + self.g_raw[:-1]) - bg[None, :]
        steps = so3_exp_batch(w_mid * dt[:, None])
        Rs = np.empty((n, 3, 3))
        Rs[0] = np.eye(3)
        for i in range(1, n):
            Rs[i] = Rs[i - 1] @ steps[i - 1]
        # left-align so that R(t_anchor) equals the anchor rotation (shared world frame with the initialiser)
        j = int(np.clip(np.searchsorted(ti, self.t_anchor) - 1, 0, n - 2))
        R_at = Rs[j] @ so3_exp_batch((w_mid[j] * (self.t_anchor - ti[j]))[None])[0]
        Rs = (self.R_anchor @ R_at.T)[None] @ Rs
        a_w = np.einsum("nij,nj->ni", Rs, self.a_raw)

        def dbl(y: np.ndarray) -> np.ndarray:
            sh = y.shape[1:]
            yy = y.reshape(n, -1)
            v = np.zeros_like(yy)
            v[1:] = np.cumsum(0.5 * (yy[1:] + yy[:-1]) * dt[:, None], axis=0)
            s = np.zeros_like(yy)
            s[1:] = np.cumsum(0.5 * (v[1:] + v[:-1]) * dt[:, None], axis=0)
            return s.reshape((n,) + sh)

        self.Rs, self.w_mid = Rs, w_mid
        self.Pf = dbl(a_w)                  # int int R a
        self.Q = dbl(Rs)                    # int int R   (multiplies -b_a)
        self._bg = bg.copy()

    def set_bias(self, bg: np.ndarray) -> None:
        self._integrate(np.asarray(bg, dtype=np.float64))

    def _idx(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        j = np.clip(np.searchsorted(self.ti, t) - 1, 0, len(self.ti) - 2)
        return j, t - self.ti[j]

    def rot(self, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        j, d = self._idx(t)
        return self.Rs[j] @ so3_exp_batch(self.w_mid[j] * d[:, None])

    def pos(self, t: np.ndarray, theta: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        j, d = self._idx(t)
        f = (d / (self.ti[j + 1] - self.ti[j]))[:, None]
        Pf = self.Pf[j] * (1 - f) + self.Pf[j + 1] * f
        Q = self.Q[j] * (1 - f)[:, :, None] + self.Q[j + 1] * f[:, :, None]
        tau = (t - self.t0)[:, None]
        v0, gw, ba = theta[0:3], theta[3:6], theta[6:9]
        return v0[None] * tau + 0.5 * gw[None] * tau ** 2 + Pf - np.einsum("nij,j->ni", Q, ba)

    def design(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """pos(t) = A(t) @ theta[:9] + c(t); returns (A (N,3,9), c (N,3))."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        j, d = self._idx(t)
        f = (d / (self.ti[j + 1] - self.ti[j]))[:, None]
        Pf = self.Pf[j] * (1 - f) + self.Pf[j + 1] * f
        Q = self.Q[j] * (1 - f)[:, :, None] + self.Q[j + 1] * f[:, :, None]
        tau = t - self.t0
        A = np.zeros((len(t), 3, 9))
        A[:, :, 0:3] = tau[:, None, None] * np.eye(3)
        A[:, :, 3:6] = 0.5 * (tau ** 2)[:, None, None] * np.eye(3)
        A[:, :, 6:9] = -Q
        return A, Pf


def _kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t minimising |dst - (R src + t)|."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, md - R @ ms


def init_theta_from_positions(traj: ImuTrajectory, t_frames: np.ndarray, p_frames: np.ndarray,
                              fit_rotation: bool = False) -> np.ndarray:
    """Least-squares (v0, gw, b_a) + free offset to rough per-frame positions, |gw| = g softly.

    ``fit_rotation``: the positions come from another estimator whose frame may be rotated relative to
    the IMU world (the anchor rotation). A constant rotation of the anchor is a gauge for the IMU model
    (v0 and gw rotate with it), but positions expressed in a frame yawed against the anchor are not: the
    fit would explain the yaw with a fake accelerometer bias and start the photometric BA in a wrong
    basin (seen: 2-3 deg camera yaw vs positions, ~0.1 m/s^2 bias error, 10 mm cloud offset). Alternate
    the fit with a rigid alignment of the positions into the IMU world instead."""
    if fit_rotation:
        p = np.asarray(p_frames, dtype=np.float64)
        theta = init_theta_from_positions(traj, t_frames, p)
        for _ in range(8):
            R, t = _kabsch(p_frames, traj.pos(t_frames, theta))
            p = p_frames @ R.T + t
            theta = init_theta_from_positions(traj, t_frames, p)
        return theta
    A, c = traj.design(t_frames)
    n = len(t_frames)
    M = np.zeros((3 * n, 12))
    M[:, :9] = A.reshape(3 * n, 9)
    M[:, 9:12] = np.tile(np.eye(3), (n, 1))
    y = (p_frames - c).reshape(-1)
    prior = np.zeros((3, 12))
    prior[:, 6:9] = 0.6 * np.eye(3)  # sigma_p / sigma_b
    M, y = np.vstack([M, prior]), np.concatenate([y, np.zeros(3)])
    x, *_ = np.linalg.lstsq(M, y, rcond=None)
    for _ in range(6):
        row = np.zeros((1, 12))
        row[0, 3:6] = x[3:6] / max(np.linalg.norm(x[3:6]), 1e-9)
        x, *_ = np.linalg.lstsq(np.vstack([M, row]), np.concatenate([y, [G0]]), rcond=None)
    theta = np.zeros(12)
    theta[:9] = x[:9]
    return theta


# ----------------------------------------------------------------------------------------------
# Rolling-shutter camera model
# ----------------------------------------------------------------------------------------------
@dataclass
class RigCam:
    spec: CameraSpec
    R_ic: np.ndarray
    t_ic: np.ndarray
    readout_s: float

    def row_time(self, t_frame: float | np.ndarray, v: np.ndarray) -> np.ndarray:
        """Capture time of image row containing pixel-centre coordinate v (timestamp = mid-readout)."""
        h = self.spec.height
        frac = np.clip((v - 0.5) / max(h - 1, 1), 0.0, 1.0)
        return t_frame + (frac - 0.5) * self.readout_s

    def pose(self, traj: ImuTrajectory, theta: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = traj.rot(t)
        p = traj.pos(t, theta)
        return R @ self.R_ic, p + R @ self.t_ic

    def project_at(self, X: np.ndarray, R_wc: np.ndarray, p_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pc = np.einsum("nji,nj->ni", R_wc, X - p_wc)
        z = pc[:, 2]
        zs = np.where(z > 0.03, z, 1.0)
        xd, yd = distort_normalized(pc[:, 0] / zs, pc[:, 1] / zs, self.spec.distortion_model,
                                    self.spec.distortion_coeffs)
        return self.spec.fx * xd + self.spec.cx, self.spec.fy * yd + self.spec.cy, z

    def project(self, traj: ImuTrajectory, theta: np.ndarray, X: np.ndarray, t_frame: float,
                iters: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project world points with the row time solved by fixed-point iteration."""
        t = np.full(len(X), t_frame)
        for _ in range(iters):
            R_wc, p_wc = self.pose(traj, theta, t)
            u, v, z = self.project_at(X, R_wc, p_wc)
            t = self.row_time(t_frame, v)
        R_wc, p_wc = self.pose(traj, theta, t)
        return self.project_at(X, R_wc, p_wc)

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        s = self.spec
        xu, yu = undistort_normalized((u - s.cx) / s.fx, (v - s.cy) / s.fy, s.distortion_model, s.distortion_coeffs)
        return np.column_stack([xu, yu, np.ones_like(xu)])

    def in_image(self, u: np.ndarray, v: np.ndarray, z: np.ndarray, margin: float) -> np.ndarray:
        s = self.spec
        return (z > 0.03) & (u >= margin) & (u <= s.width - margin) & (v >= margin) & (v <= s.height - margin)


def sample(gray: np.ndarray, u: np.ndarray, v: np.ndarray, order: int = 1) -> np.ndarray:
    """Sample at pixel-centre coordinates; ``order=3`` expects ``gray`` already spline-prefiltered."""
    return map_coordinates(gray, [np.ravel(v) - 0.5, np.ravel(u) - 0.5], order=order, mode="nearest",
                           prefilter=False).reshape(np.shape(u))


def zncc_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """ZNCC between matching last-axis vectors (broadcasting)."""
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    num = (a * b).sum(axis=-1)
    den = np.sqrt((a * a).sum(axis=-1) * (b * b).sum(axis=-1))
    return np.where(den > 1e-6, num / np.maximum(den, 1e-12), -1.0)


# ----------------------------------------------------------------------------------------------
# Sparse tracks and bundle adjustment
# ----------------------------------------------------------------------------------------------
def tap_offsets(half: int) -> np.ndarray:
    o = np.arange(-half, half + 1, dtype=np.float64)
    du, dv = np.meshgrid(o, o)
    return np.column_stack([du.ravel(), dv.ravel()])


# ----------------------------------------------------------------------------------------------
# Direct (photometric) bundle adjustment
# ----------------------------------------------------------------------------------------------
@dataclass
class PhotoPoints:
    """Reference pixels with a small patch, observed in a fixed list of (frame, cam) views."""
    ref_f: np.ndarray        # (N,) reference frame
    ref_c: np.ndarray        # (N,) reference camera
    uv: np.ndarray           # (N, 2)
    rays: np.ndarray         # (N, T, 3) undistorted rays of the patch taps, z = 1
    t_ref: np.ndarray        # (N,) row time of the centre pixel
    rho: np.ndarray          # (N,) inverse depth along the centre ray
    views: list[tuple[int, int]]


def select_points(gray: np.ndarray, n_max: int, border: int = 5, cell: int = 6, sigma: float = 1.0) -> np.ndarray:
    """Pixel centres (u, v) of the strongest smoothed-gradient pixel per cell, best ``n_max``."""
    g = gaussian_filter(gray, sigma)
    mag = np.hypot(sobel(g, axis=1), sobel(g, axis=0))
    h, w = g.shape
    cand = []
    for y0 in range(border, h - border - cell + 1, cell):
        for x0 in range(border, w - border - cell + 1, cell):
            blk = mag[y0:y0 + cell, x0:x0 + cell]
            iy, ix = np.unravel_index(int(np.argmax(blk)), blk.shape)
            cand.append((blk[iy, ix], x0 + ix + 0.5, y0 + iy + 0.5))
    cand.sort(reverse=True)
    thr = np.percentile([c[0] for c in cand], 35) if cand else 0.0
    out = [(u, v) for s, u, v in cand if s >= thr][:n_max]
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def make_photo_points(grays: list[list[np.ndarray]], cams: list[RigCam], t_frames: np.ndarray,
                      per_image: int = 50, half: int = 1, gap: int = 1) -> PhotoPoints:
    taps = tap_offsets(half)
    n = len(t_frames)
    rf, rc, uvs, rays, tr = [], [], [], [], []
    for k in range(n):
        for c in (0, 1):
            uv = select_points(grays[k][c], per_image)
            for u, v in uv:
                r = cams[c].rays(u + taps[:, 0], v + taps[:, 1])
                rf.append(k)
                rc.append(c)
                uvs.append((u, v))
                rays.append(r / r[:, 2:3])
                tr.append(float(cams[c].row_time(t_frames[k], np.array(v))))
    views = [(j, c) for j in range(n) for c in (0, 1)]
    return PhotoPoints(np.array(rf), np.array(rc), np.array(uvs), np.array(rays), np.array(tr),
                       np.full(len(rf), 2.0), views)


def _dense_fd_jac(fun, sparsity):
    """Forward-difference Jacobian evaluated with the sparsity colouring, returned dense (exact TR solver)."""
    from scipy.optimize._numdiff import approx_derivative, group_columns

    S = sparsity.tocsc()
    groups = group_columns(S)

    def jac(x, *_):
        return approx_derivative(fun, x, method="2-point", sparsity=(S, groups)).toarray()
    return jac


def _norm_patch(p: np.ndarray) -> np.ndarray:
    p = p - p.mean(axis=-1, keepdims=True)
    return p / (np.sqrt((p * p).mean(axis=-1, keepdims=True)) + 0.004)


class PhotoProblem:
    """Pairs (point, view) with |frame gap| <= gap; residual = normalised patch difference."""

    def __init__(self, pts: PhotoPoints, imgs: list[list[np.ndarray]], cams: list[RigCam], t_frames: np.ndarray,
                 traj: ImuTrajectory, gap: int = 1, order: int = 1):
        self.pts, self.imgs, self.cams, self.t_frames, self.traj = pts, imgs, cams, t_frames, traj
        self.order = order
        if order == 3:
            self.coef = [[spline_filter(g, order=3, mode="nearest") for g in gk] for gk in imgs]
        else:
            self.coef = imgs
        N, T = pts.rays.shape[:2]
        self.T = T
        ctr = T // 2
        self.ref_patch = np.empty((N, T))
        for c in (0, 1):
            for k in range(len(t_frames)):
                m = (pts.ref_f == k) & (pts.ref_c == c)
                if m.any():
                    uv = pts.uv[m]
                    taps = tap_offsets(int(round((np.sqrt(T) - 1) / 2)))
                    self.ref_patch[m] = sample(imgs[k][c], uv[:, None, 0] + taps[None, :, 0],
                                               uv[:, None, 1] + taps[None, :, 1])
        self.ref_n = _norm_patch(self.ref_patch)
        del ctr
        pi, vj = [], []
        for i in range(N):
            k, c = pts.ref_f[i], pts.ref_c[i]
            for j in range(max(0, k - gap), min(len(t_frames), k + gap + 1)):
                for cc in (0, 1):
                    if j == k and cc == c:
                        continue
                    pi.append(i)
                    vj.append((j, cc))
        self.pair_pt = np.array(pi)
        self.pair_f = np.array([a for a, _ in vj])
        self.pair_c = np.array([b for _, b in vj])
        self.active = np.ones(len(pi), dtype=bool)

    def world_points(self, theta: np.ndarray, rho: np.ndarray) -> np.ndarray:
        p = self.pts
        X = np.empty(p.rays.shape)
        for c in (0, 1):
            m = p.ref_c == c
            if m.any():
                R, t = self.cams[c].pose(self.traj, theta, p.t_ref[m])
                X[m] = t[:, None, :] + np.einsum("nij,ntj->nti", R, p.rays[m]) / rho[m, None, None]
        return X

    def observe(self, theta: np.ndarray, rho: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Target patches (P, T) and in-image mask (P,) for the given pair indices."""
        X = self.world_points(theta, rho)
        out = np.zeros((len(pairs), self.T))
        ok = np.zeros(len(pairs), dtype=bool)
        pf, pc, pp = self.pair_f[pairs], self.pair_c[pairs], self.pair_pt[pairs]
        for j in np.unique(pf):
            for c in (0, 1):
                sel = np.nonzero((pf == j) & (pc == c))[0]
                if len(sel) == 0:
                    continue
                Xs = X[pp[sel]].reshape(-1, 3)
                u, v, z = self.cams[c].project(self.traj, theta, Xs, float(self.t_frames[j]), iters=1)
                u, v, z = (a.reshape(len(sel), self.T) for a in (u, v, z))
                out[sel] = sample(self.coef[j][c], u, v, self.order)
                ok[sel] = np.all(self.cams[c].in_image(u, v, z, 1.0), axis=1)
        return out, ok

    def zncc(self, theta: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        allp = np.arange(len(self.pair_pt))
        tgt, ok = self.observe(theta, rho, allp)
        return zncc_rows(self.ref_patch[self.pair_pt], tgt), ok

    def sweep_depth(self, theta: np.ndarray, z_range: tuple[float, float], n_planes: int = 64,
                    top_k: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Per-point inverse depth by sweeping the centre ray (theta fixed); returns (rho, score).

        The score of a depth is the mean of the ``top_k`` best view ZNCCs."""
        N = len(self.pts.rho)
        inv = np.linspace(1.0 / z_range[1], 1.0 / z_range[0], n_planes)
        S = np.full((N, n_planes), -1.0)
        allp = np.arange(len(self.pair_pt))
        for d, r in enumerate(inv):
            tgt, ok = self.observe(theta, np.full(N, r), allp)
            s = np.where(ok, zncc_rows(self.ref_patch[self.pair_pt], tgt), -2.0)
            # top-k mean per point
            order = np.lexsort((-s, self.pair_pt))
            sp, ss = self.pair_pt[order], s[order]
            first = np.searchsorted(sp, np.arange(N))
            acc = np.zeros(N)
            cnt = np.zeros(N)
            for q in range(top_k):
                idx = first + q
                good = (idx < len(sp)) & (sp[np.minimum(idx, len(sp) - 1)] == np.arange(N))
                vals = ss[np.minimum(idx, len(sp) - 1)]
                good &= vals > -1.5
                acc += np.where(good, vals, 0.0)
                cnt += good
            S[:, d] = np.where(cnt == top_k, acc / top_k, -1.0)
        bi = np.argmax(S, axis=1)
        return inv[bi], S[np.arange(N), bi]

    def solve_lm(self, theta0: np.ndarray, rho0: np.ndarray, iters: int = 30, delta: float = 0.5,
                 sigma_ba: float = 0.1, sigma_bg: float = 0.02, tol: float = 1e-5,
                 sigma_scale: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Levenberg-Marquardt on theta (12) + inverse depths with the depth block eliminated (Schur).

        Huber loss via IRLS. Each iteration costs 14 residual evaluations (12 theta columns, one for all
        depths at once since every residual depends on a single depth, one base). ``sigma_scale`` adds a
        prior that holds the trajectory's size at its starting value: scale trades against the accelerometer
        bias almost for free, and the temporal photometric pairs otherwise let it drift by 1-2 % per solve."""
        pairs = np.nonzero(self.active)[0]
        T = self.T
        pt = self.pair_pt[pairs]
        ref_n = self.ref_n[pt]
        N = len(rho0)
        w_g = 1.0 / 0.05
        row_pt = np.repeat(pt, T)
        ts = np.linspace(self.t_frames[0], self.t_frames[-1], 40)
        self.traj.set_bias(theta0[9:12])
        D0 = self.traj.pos(ts, theta0)
        D0 = D0 - D0.mean(axis=0)
        d00 = float(np.sum(D0 * D0))

        def res(theta: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            self.traj.set_bias(theta[9:12])
            tgt, _ = self.observe(theta, np.maximum(rho, 1e-2), pairs)
            r = (_norm_patch(tgt) - ref_n).ravel()
            pri = [theta[6:9] / sigma_ba, theta[9:12] / sigma_bg, [w_g * (np.linalg.norm(theta[3:6]) - G0)]]
            if sigma_scale:
                D = self.traj.pos(ts, theta)
                pri.append([(float(np.sum((D - D.mean(axis=0)) * D0)) / d00 - 1.0) / sigma_scale])
            return r, np.concatenate(pri)

        def cost(r: np.ndarray, pri: np.ndarray) -> float:
            a = np.abs(r)
            return float(np.sum(np.where(a <= delta, 0.5 * r * r, delta * (a - 0.5 * delta))) + 0.5 * pri @ pri)

        steps = np.array([1e-4] * 9 + [1e-6] * 3)
        theta, rho = theta0.copy(), rho0.copy()
        r, pri = res(theta, rho)
        c0 = cost(r, pri)
        lam = 1e-3
        rel = 1.0
        self.lm_trace = [c0]
        for _ in range(iters):
            Jt = np.empty((len(r), 12))
            Jp = np.empty((len(pri), 12))
            for q in range(12):
                th = theta.copy()
                th[q] += steps[q]
                rq, pq = res(th, rho)
                Jt[:, q] = (rq - r) / steps[q]
                Jp[:, q] = (pq - pri) / steps[q]
            hr = 1e-4 * rho
            rq, _ = res(theta, rho + hr)
            jr = (rq - r) / hr[row_pt]
            a = np.abs(r)
            w = np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))
            Htt = (Jt * w[:, None]).T @ Jt + Jp.T @ Jp
            bt = (Jt * w[:, None]).T @ r + Jp.T @ pri
            Hrr = np.bincount(row_pt, w * jr * jr, minlength=N)
            br = np.bincount(row_pt, w * jr * r, minlength=N)
            Htr = np.stack([np.bincount(row_pt, w * jr * Jt[:, q], minlength=N) for q in range(12)], axis=1)
            improved = False
            for _try in range(8):
                Hrr_d = Hrr * (1 + lam) + 1e-9
                S = Htt + lam * np.diag(np.diag(Htt)) - (Htr / Hrr_d[:, None]).T @ Htr
                g = bt - Htr.T @ (br / Hrr_d)
                try:
                    dt = -np.linalg.solve(S, g)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                dr = -(br + Htr @ dt) / Hrr_d
                th_n, rho_n = theta + dt, np.clip(rho + dr, 0.3, 10.0)
                r_n, p_n = res(th_n, rho_n)
                c_n = cost(r_n, p_n)
                if c_n < c0:
                    rel = (c0 - c_n) / c0
                    theta, rho, r, pri, c0 = th_n, rho_n, r_n, p_n, c_n
                    lam = max(lam / 3, 1e-7)
                    improved = True
                    break
                lam *= 4
            self.lm_trace.append(c0)
            if not improved or rel < tol:
                break
        self.traj.set_bias(theta[9:12])
        return theta, rho

    def solve(self, theta0: np.ndarray, rho0: np.ndarray, f_scale: float = 0.5, max_nfev: int = 40,
              sigma_ba: float = 0.1, sigma_bg: float = 0.02, fix_theta: bool = False,
              tr_solver: str = "exact") -> tuple[np.ndarray, np.ndarray]:
        pairs = np.nonzero(self.active)[0]
        N = len(rho0)
        T = self.T
        ref_n = self.ref_n[self.pair_pt[pairs]]
        w_g = 1.0 / 0.05

        def residuals(x: np.ndarray) -> np.ndarray:
            theta = theta0 if fix_theta else x[:12]
            rho = np.maximum(x[(0 if fix_theta else 12):], 1e-2)
            self.traj.set_bias(theta[9:12])
            tgt, _ = self.observe(theta, rho, pairs)
            r = (_norm_patch(tgt) - ref_n).ravel()
            if fix_theta:
                return r
            pri = np.concatenate([theta[6:9] / sigma_ba, theta[9:12] / sigma_bg,
                                  [w_g * (np.linalg.norm(theta[3:6]) - G0)]])
            return np.concatenate([r, pri])

        nt = 0 if fix_theta else 12
        J = lil_matrix((len(pairs) * T + (0 if fix_theta else 7), nt + N), dtype=np.int8)
        rows = (np.arange(len(pairs))[:, None] * T + np.arange(T)[None, :]).ravel()
        J[rows, nt + np.repeat(self.pair_pt[pairs], T)] = 1
        if not fix_theta:
            J[:, :12] = 1
        x0 = rho0.copy() if fix_theta else np.concatenate([theta0, rho0])
        if tr_solver == "exact" and not fix_theta:
            sol = least_squares(residuals, x0, jac=_dense_fd_jac(residuals, J), loss="huber", f_scale=f_scale,
                                max_nfev=max_nfev, x_scale="jac", method="trf", tr_solver="exact")
        else:
            sol = least_squares(residuals, x0, jac_sparsity=J, loss="huber", f_scale=f_scale, max_nfev=max_nfev,
                                x_scale="jac", method="trf", tr_solver="lsmr")
        self.last = sol
        theta = theta0.copy() if fix_theta else sol.x[:12]
        self.traj.set_bias(theta[9:12])
        return theta, np.maximum(sol.x[nt:], 1e-2)


def stereo_baseline_scale(prob: PhotoProblem, theta: np.ndarray, kappas: np.ndarray | None = None,
                          min_zncc: float = 0.5) -> tuple[float, int]:
    """Metric scale correction from the simultaneous wide/ultrawide pairs.

    Over a one-second orbit the accelerometer bias and the trajectory scale are nearly degenerate
    (a 5 % scale error costs < 0.5 mm of IMU misfit), so the 18 mm stereo baseline is the metric anchor.
    Depths come from the temporal views only (wide baselines, scale-free); the baseline is then scaled by
    kappa until the same-instant other-camera patches agree. A world that is ``s`` times too large needs
    ``kappa = s``; returns ``(1 / kappa*, n_pairs)``: the factor that makes the trajectory metric."""
    import copy

    pts = prob.pts
    rho, _ = prob.sweep_depth(theta, (0.15, 1.2), n_planes=48)
    z, ok = prob.zncc(theta, rho)
    same_cam = prob.pair_c == pts.ref_c[prob.pair_pt]
    temporal = (prob.pair_f != pts.ref_f[prob.pair_pt]) & same_cam
    prob.active = ok & temporal & (z > min_zncc)
    _, rho = prob.solve(theta, rho, max_nfev=20, fix_theta=True, tr_solver="lsmr")
    stereo = np.nonzero((prob.pair_f == pts.ref_f[prob.pair_pt]) & ~same_cam)[0]
    n_used = 0

    def scan(ks: np.ndarray) -> np.ndarray:
        # Mean ZNCC over ONE fixed pair set (in view for every kappa, matching well at its best kappa):
        # a per-kappa inlier set makes the curve jump as pairs enter and leave, which costs ~1 % of scale.
        nonlocal n_used
        Z, OK = [], []
        for kap in ks:
            cams2 = [prob.cams[0], copy.copy(prob.cams[1])]
            cams2[1].t_ic = prob.cams[1].t_ic * kap
            saved, prob.cams = prob.cams, cams2
            try:
                tgt, ok2 = prob.observe(theta, rho, stereo)
            finally:
                prob.cams = saved
            Z.append(zncc_rows(prob.ref_patch[prob.pair_pt[stereo]], tgt))
            OK.append(ok2)
        Z, OK = np.asarray(Z), np.asarray(OK)
        good = OK.all(axis=0) & (Z.max(axis=0) > min_zncc)
        n_used = int(good.sum())
        return Z[:, good].mean(axis=1) if good.any() else np.full(len(ks), -1.0)

    if kappas is None:
        # coarse geometric scan over a wide range (the front-end scale can be off by > 10 %), then 1 % steps
        coarse = np.exp(np.arange(np.log(0.6), np.log(1.7), 0.04))
        kc = float(coarse[int(np.argmax(scan(coarse)))])
        kappas = kc + np.arange(-0.06, 0.0601, 0.01) * kc
    vals = scan(kappas)
    b = int(np.argmax(vals))
    lo, hi = max(0, b - 3), min(len(kappas), b + 4)
    c = np.polyfit(kappas[lo:hi], vals[lo:hi], 2)
    k_best = -c[1] / (2 * c[0]) if c[0] < 0 else kappas[b]
    k_best = float(np.clip(k_best, kappas[0], kappas[-1]))
    return 1.0 / k_best, n_used


def rescale_theta(traj: ImuTrajectory, t_frames: np.ndarray, theta: np.ndarray, s: float) -> np.ndarray:
    """IMU parameters whose trajectory best matches the current one scaled by ``s`` (about its centroid)."""
    tt = np.linspace(t_frames[0], t_frames[-1], 4 * len(t_frames))
    traj.set_bias(theta[9:12])
    P = traj.pos(tt, theta)
    c = P.mean(axis=0)
    th = init_theta_from_positions(traj, tt, c + s * (P - c), fit_rotation=True)
    th[9:12] = theta[9:12]
    return th


# ----------------------------------------------------------------------------------------------
# Multi-view dense plane sweep
# ----------------------------------------------------------------------------------------------
@dataclass
class DepthMap:
    k: int
    cam: int
    depth: np.ndarray        # (H, W) z-depth in the reference camera (0 where invalid)
    score: np.ndarray        # (H, W) aggregated ZNCC of the best plane
    valid: np.ndarray        # (H, W) bool
    X: np.ndarray            # (H, W, 3) world points (rolling-shutter exact), NaN where invalid


def plane_sweep_dense(k: int, rc: int, imgs: list[list[np.ndarray]], cams: list[RigCam], t_frames: np.ndarray,
                      traj: ImuTrajectory, theta: np.ndarray, views: list[tuple[int, int]], inv_depths: np.ndarray,
                      half: int = 2, top_k: int = 2, coarse: int = 4, min_score: float = 0.6,
                      min_std: float = 0.01) -> DepthMap:
    """Whole-image plane sweep for reference (frame k, camera rc) over fronto-parallel planes.

    Each plane is warped into every view with the exact rolling-shutter, distorted projection evaluated
    on a coarse pixel grid and interpolated (the warp is smooth), and compared with box-filtered ZNCC.
    The score of a plane is the mean of the ``top_k`` best views (occlusion-robust)."""
    from scipy.ndimage import uniform_filter

    ref = cams[rc]
    g = imgs[k][rc]
    H, W = g.shape
    size = 2 * half + 1
    vf, uf = np.mgrid[0:H, 0:W].astype(np.float64)
    uc = np.arange(0.0, W - 1 + coarse, coarse)
    vc = np.arange(0.0, H - 1 + coarse, coarse)
    UC, VC = np.meshgrid(uc + 0.5, vc + 0.5)
    rays = ref.rays(UC.ravel(), VC.ravel())
    rays = rays / rays[:, 2:3]
    R_wc, p_wc = ref.pose(traj, theta, ref.row_time(t_frames[k], VC.ravel()))
    dirs = np.einsum("nij,nj->ni", R_wc, rays)
    fine_idx = [vf / coarse, uf / coarse]

    def up(a: np.ndarray) -> np.ndarray:
        return map_coordinates(a.reshape(len(vc), len(uc)), fine_idx, order=1, mode="nearest")

    mu_a = uniform_filter(g, size)
    var_a = np.maximum(uniform_filter(g * g, size) - mu_a ** 2, 0.0)
    nP, nV = len(inv_depths), len(views)
    S = np.full((nP, nV, H, W), -2.0, dtype=np.float32)
    for d, rho in enumerate(inv_depths):
        Xw = p_wc + dirs / rho
        for vi, (j, c) in enumerate(views):
            u, v, z = cams[c].project(traj, theta, Xw, float(t_frames[j]), iters=1)
            U, V, Z = up(u), up(v), up(z)
            w = sample(imgs[j][c], U, V)
            ok = cams[c].in_image(U, V, Z, 0.5).astype(np.float64)
            mu_b = uniform_filter(w, size)
            var_b = np.maximum(uniform_filter(w * w, size) - mu_b ** 2, 0.0)
            cov = uniform_filter(g * w, size) - mu_a * mu_b
            zn = cov / np.sqrt(np.maximum(var_a * var_b, 1e-12))
            full = uniform_filter(ok, size) > 0.999
            S[d, vi] = np.where(full & (var_b > 1e-8), zn, -2.0)
    top = -np.sort(-S, axis=1)[:, :top_k]                      # (nP, top_k, H, W)
    agg = np.where((top > -1.5).all(axis=1), top.mean(axis=1), -1.0)
    bi = np.argmax(agg, axis=0)
    best = np.take_along_axis(agg, bi[None], 0)[0]
    plane = np.arange(nP)[:, None, None]
    second = np.where(np.abs(plane - bi[None]) > 2, agg, -2.0).max(axis=0)
    inner = (bi > 0) & (bi < nP - 1)
    bm = np.clip(bi - 1, 0, nP - 1)
    bp = np.clip(bi + 1, 0, nP - 1)
    sm = np.take_along_axis(agg, bm[None], 0)[0]
    sp = np.take_along_axis(agg, bp[None], 0)[0]
    den = sm - 2 * best + sp
    delta = np.where(inner & (den < -1e-6), np.clip(0.5 * (sm - sp) / np.where(den < -1e-6, den, -1.0), -0.5, 0.5), 0.0)
    step = np.gradient(inv_depths)
    rho_b = inv_depths[bi] + delta * step[bi]
    valid = inner & (best >= min_score) & (best - second >= 0.02) & (np.sqrt(var_a) >= min_std)
    depth = np.where(valid, 1.0 / rho_b, 0.0)
    # exact world points at each pixel's own row time
    X = np.full((H, W, 3), np.nan)
    iy, ix = np.nonzero(valid)
    if len(iy):
        uu, vv = ix + 0.5, iy + 0.5
        r = ref.rays(uu, vv)
        r = r / r[:, 2:3]
        Rp, pp = ref.pose(traj, theta, ref.row_time(t_frames[k], vv))
        X[iy, ix] = pp + np.einsum("nij,nj->ni", Rp, r) * depth[iy, ix][:, None]
    return DepthMap(k, rc, depth, best, valid, X)
# ----------------------------------------------------------------------------------------------
# Pipeline entry points used by the blind scanner
# ----------------------------------------------------------------------------------------------
def refine_trajectory(grays: list[list[np.ndarray]], cams: list[RigCam], t_frames: np.ndarray,
                      p_init: np.ndarray, R_anchor: np.ndarray, imu: tuple[np.ndarray, np.ndarray, np.ndarray],
                      per_image: int = 80, sigma_ba: float = 0.1, sigma_bg: float = 0.02,
                      realign_after: tuple[float, ...] = (2.0,), sigma_scale: float | None = None,
                      scale_tol: float = 0.01, max_rescale: int = 2,
                      log: list | None = None) -> tuple[ImuTrajectory, np.ndarray, float]:
    """IMU-parametrised trajectory from rough per-frame positions.

    0. Initial IMU parameters from the front-end positions with a free rigid alignment
       (``init_theta_from_positions(fit_rotation=True)``): the front-end frame is yawed against the anchor
       rotation by a few degrees, which otherwise lands in a fake accelerometer bias and a wrong BA basin.
    1. Bootstrap the metric scale once from the stereo baseline (``rescale_theta``).
    2. Coarse-to-fine direct photometric BA with the trajectory size free by default (``sigma_scale=None``).
       Holding the size (``sigma_scale=0.001``) optimises the shape at the bootstrap scale, and the bootstrap
       is attenuated when the front-end shape is poor: a +-1 grey-level change of the input images (Linux
       vs Windows renders of the same seed) then moved the result from 3 mm to 16 mm ATE. Free, the solve
       inflates the size by a consistent ~1.5 %, which the final stereo scale removes.
       After the levels in ``realign_after`` the IMU parameters are re-fitted to the BA positions with the
       same free alignment (removes the residual camera-yaw-vs-position error; a time shift along a
       circular orbit is a rotation, so the SE(3) ATE cannot see this error but the cloud can).
    3. Stereo scale of the refined shape = median of several stereo estimates (patch sizes / blur). While it
       disagrees with the current size by more than ``scale_tol``, the trajectory is rescaled
       (``rescale_theta``; |g| is known, so this distorts the shape ~13 mm per 2 %) and the BA levels are run
       again, at most ``max_rescale`` times. The last estimate is returned as a pure similarity factor ``s``
       for the caller to apply to positions and structure about the trajectory centroid.

    Returns ``(traj, theta, s)``."""
    traj = ImuTrajectory(imu[0], imu[1], imu[2], R_anchor, float(t_frames[0]))
    theta = init_theta_from_positions(traj, t_frames, p_init, fit_rotation=True)
    blur: dict[float, list[list[np.ndarray]]] = {}

    def img(s: float) -> list[list[np.ndarray]]:
        if s not in blur:
            blur[s] = [[gaussian_filter(g, s) for g in gk] for gk in grays]
        return blur[s]

    pts_ba = make_photo_points(grays, cams, t_frames, per_image=per_image, half=1)
    pts_st: dict[tuple[int, int], PhotoPoints] = {}

    def stereo_scale(th: np.ndarray, per: int = 40, half: int = 2, sig: float = 0.5) -> tuple[float, int]:
        if (per, half) not in pts_st:
            pts_st[(per, half)] = make_photo_points(grays, cams, t_frames, per_image=per, half=half)
        prob = PhotoProblem(pts_st[(per, half)], img(sig), cams, t_frames, traj, gap=1, order=3)
        s, n = stereo_baseline_scale(prob, th)
        if log is not None:
            log.append(("stereo_scale", per, half, sig, round(s, 5), n))
        return s, n

    def pba(th: np.ndarray, sig: float) -> np.ndarray:
        prob = PhotoProblem(pts_ba, img(sig), cams, t_frames, traj, gap=1)
        rho, sc = prob.sweep_depth(th, (0.15, 1.2), n_planes=48)
        z, ok = prob.zncc(th, rho)
        prob.active = ok & (z > 0.3) & (sc > 0.5)[prob.pair_pt]
        th, _ = prob.solve_lm(th, rho, iters=30, sigma_ba=sigma_ba, sigma_bg=sigma_bg, sigma_scale=sigma_scale)
        if log is not None:
            log.append(("pba", sig, len(prob.lm_trace), round(prob.lm_trace[0], 1), round(prob.lm_trace[-1], 1)))
        return th

    def levels(th: np.ndarray) -> np.ndarray:
        for sig in (2.0, 1.2, 0.7):
            th = pba(th, sig)
            if sig in realign_after:
                th2 = init_theta_from_positions(traj, t_frames, traj.pos(t_frames, th), fit_rotation=True)
                th2[9:] = th[9:]
                th = th2
        return th

    def final_scale(th: np.ndarray) -> float:
        ests = [stereo_scale(th, *c) for c in ((40, 2, 0.5), (40, 2, 0.8), (40, 3, 0.5), (80, 2, 0.5))]
        ests = [s for s, n in ests if n >= 50]
        return float(np.median(ests)) if ests else 1.0

    # one bootstrap on the front-end shape: a second rescale on the still-distorted shape is attenuated/noisy
    s, n = stereo_scale(theta)
    if n >= 50:
        theta = rescale_theta(traj, t_frames, theta, s)
    theta = levels(theta)
    s_final = final_scale(theta)
    # A similarity applied afterwards cannot undo a shape fitted at the wrong size (|g| is fixed), so while
    # the refined shape's stereo scale disagrees with its size, rescale and refine again. On the test data
    # the extra rounds are what make the result insensitive to +-1 grey-level input changes.
    for _ in range(max_rescale):
        if abs(s_final - 1.0) <= scale_tol:
            break
        theta = levels(rescale_theta(traj, t_frames, theta, s_final))
        s_final = final_scale(theta)
    traj.set_bias(theta[9:12])
    return traj, theta, s_final


def _ransac_plane(P: np.ndarray, thr: float = 0.003, iters: int = 400, seed: int = 0) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best, bn, bd = -1, np.array([0.0, 0.0, 1.0]), 0.0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        L = np.linalg.norm(nrm)
        if L < 1e-9:
            continue
        nrm = nrm / L
        d = -float(nrm @ a)
        cnt = int(np.sum(np.abs(P @ nrm + d) < thr))
        if cnt > best:
            best, bn, bd = cnt, nrm, d
    m = np.abs(P @ bn + bd) < thr
    if m.sum() >= 3:
        c = P[m].mean(axis=0)
        bn = np.linalg.svd(P[m] - c)[2][2]
        bd = -float(bn @ c)
    return bn, bd


def dense_reconstruct(grays: list[list[np.ndarray]], cams: list[RigCam], t_frames: np.ndarray,
                      traj: ImuTrajectory, theta: np.ndarray, colors: list[list[np.ndarray]] | None = None,
                      sigma: float = 0.7, n_planes: int = 64, z_range: tuple[float, float] = (0.15, 1.0),
                      top_k: int = 3, min_score: float = 0.6, rel_tol: float = 0.015, plane_tol: float = 0.005,
                      min_consistent: int = 2, sor_k: int = 0, sor_std: float = 2.0,
                      log: list | None = None, _maps: list | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Depth map per image by multi-view plane sweep, fused by cross-view depth consistency, plus the
    raw depths lying on the dominant plane (piecewise-planar prior for the weakly textured support)."""
    n = len(t_frames)
    imgs = [[gaussian_filter(g, sigma) for g in gk] for gk in grays]
    inv = np.linspace(1.0 / z_range[1], 1.0 / z_range[0], n_planes)
    maps: list[DepthMap] = _maps if _maps else []
    for k in range(n if not maps else 0):
        for rc in (0, 1):
            views = [(k, 1 - rc)] + [(j, c) for j in (k - 1, k + 1) for c in (0, 1) if 0 <= j < n]
            views += [(j, rc) for j in (k - 2, k + 2) if 0 <= j < n]
            maps.append(plane_sweep_dense(k, rc, imgs, cams, t_frames, traj, theta, views, inv, top_k=top_k,
                                          min_score=min_score))
    if _maps is not None and not _maps:
        _maps.extend(maps)
    pts, cols, raw_pts, raw_cols = [], [], [], []
    for a in maps:
        X = a.X[a.valid]
        cnt = np.zeros(len(X), dtype=int)
        for b in maps:
            if b is a:
                continue
            u, v, z = cams[b.cam].project(traj, theta, X, float(t_frames[b.k]), iters=1)
            ix, iy = np.floor(u).astype(int), np.floor(v).astype(int)
            inside = (ix >= 0) & (iy >= 0) & (ix < b.depth.shape[1]) & (iy < b.depth.shape[0]) & (z > 0.05)
            d = np.zeros(len(X))
            d[inside] = b.depth[iy[inside], ix[inside]]
            cnt += (d > 0) & (np.abs(d - z) < rel_tol * z)
        c = colors[a.k][a.cam][a.valid] if colors is not None else None
        keep = cnt >= min_consistent
        pts.append(X[keep])
        raw_pts.append(X[~keep])
        if c is not None:
            cols.append(c[keep])
            raw_cols.append(c[~keep])
    cons = np.vstack(pts)
    rest = np.vstack(raw_pts)
    out_c = None
    if len(cons) >= 50 and len(rest):
        nrm, d = _ransac_plane(cons)
        onp = np.abs(rest @ nrm + d) < plane_tol
        cloud = np.vstack([cons, rest[onp]])
        if colors is not None:
            out_c = np.vstack([np.vstack(cols), np.vstack(raw_cols)[onp]])
    else:
        cloud = cons
        if colors is not None:
            out_c = np.vstack(cols)
    if sor_k > 0 and len(cloud) > sor_k + 1:
        # statistical outlier removal: drop points whose mean distance to their k neighbours is unusual
        from scipy.spatial import cKDTree
        dk, _ = cKDTree(cloud).query(cloud, k=sor_k + 1)
        md = dk[:, 1:].mean(axis=1)
        ok = md < md.mean() + sor_std * md.std()
        cloud = cloud[ok]
        out_c = out_c[ok] if out_c is not None else None
    if log is not None:
        log.append(("dense", int(sum(a.valid.sum() for a in maps)), len(cons), len(cloud)))
    return cloud, out_c