"""Continuous-time C^2 cumulative cubic SE(3) B-spline trajectory with exact analytical derivatives.

Produces mathematically consistent:
  - p_W(t), v_W(t), a_W(t)
  - R_WI(t), omega_I(t) (body-frame angular velocity)
  - Optional analytical physiological hand tremor (preserving exact kinematic consistency)
  - Optional 2-DOF damped second-order OIS floating-lens offset delta_t_ois(t)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim3d.config import CameraSpec, OisSpec, TrajectoryConfig
from sim3d.math_se3 import (
    GRAVITY_W,
    look_at_opencv,
    so3_exp,
    so3_log,
    so3_right_jacobian,
)
from sim3d.tremor import SpectralTremorModel, TremorSpec

@dataclass(frozen=True)
class PoseState:
    t: float
    p_w: np.ndarray        # (3,) body/IMU position in world frame
    v_w: np.ndarray        # (3,) linear velocity in world frame
    a_w: np.ndarray        # (3,) linear acceleration in world frame
    R_wi: np.ndarray       # (3,3) body-to-world rotation
    omega_i: np.ndarray    # (3,) angular velocity expressed in body/IMU frame

class SE3BSplineTrajectory:
    """Uniform cubic B-spline on R^3 x SO(3) with closed-form kinematics."""

    def __init__(
        self,
        ctrl_p: np.ndarray,
        ctrl_R: np.ndarray,
        dt: float,
        t_start: float = 0.0,
        tremor_pos_amp_m: float = 0.0,
        tremor_rot_amp_rad: float = 0.0,
        tremor_freq_hz: float = 7.5,
        tremor_model: SpectralTremorModel | None = None,
    ) -> None:
        if len(ctrl_p) < 4 or len(ctrl_R) != len(ctrl_p):
            raise ValueError("Cubic B-spline requires at least 4 matching control poses.")
        self.ctrl_p = np.asarray(ctrl_p, dtype=np.float64)
        self.ctrl_R = np.asarray(ctrl_R, dtype=np.float64)
        self.dt = float(dt)
        self.t_start = float(t_start)
        self.n_segments = len(ctrl_p) - 3
        self.t_end = self.t_start + self.n_segments * self.dt

        # Precompute relative Lie-algebra increments Omega_k = log(R_{k-1}^T R_k)
        self._omegas = np.zeros((len(ctrl_R) - 1, 3), dtype=np.float64)
        for k in range(len(ctrl_R) - 1):
            self._omegas[k] = so3_log(self.ctrl_R[k].T @ self.ctrl_R[k + 1])

        # Deterministic multi-harmonic hand tremor parameters
        self.tremor_pos_amp = float(tremor_pos_amp_m)
        self.tremor_rot_amp = float(tremor_rot_amp_rad)
        w0 = 2.0 * np.pi * float(tremor_freq_hz)
        self._pos_w = np.array([w0, 1.37 * w0, 0.79 * w0], dtype=np.float64)
        self._pos_phase = np.array([0.0, 1.1, 2.4], dtype=np.float64)
        self._rot_w = np.array([1.13 * w0, 0.89 * w0, 1.51 * w0], dtype=np.float64)
        self._rot_phase = np.array([0.7, 2.0, 3.3], dtype=np.float64)
        # Optional broadband wrist-pivot spectral tremor (replaces the simple multi-sine block when set)
        self.tremor_model = tremor_model

    def _clamp_segment(self, t: float) -> tuple[int, float]:
        s = (t - self.t_start) / self.dt
        s = float(np.clip(s, 0.0, self.n_segments - 1e-12))
        idx = int(np.floor(s))
        if idx >= self.n_segments:
            idx = self.n_segments - 1
        u = s - idx
        return idx, u

    def evaluate(self, t: float) -> PoseState:
        """Evaluate exact pose, velocity, acceleration, and body angular rate at time t."""
        i, u = self._clamp_segment(t)
        u2 = u * u
        u3 = u2 * u
        inv_dt = 1.0 / self.dt
        inv_dt2 = inv_dt * inv_dt

        # Uniform cubic B-spline basis for R^3 position
        b = np.array(
            [
                ((1.0 - u) ** 3) / 6.0,
                (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
                (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0,
                u3 / 6.0,
            ],
            dtype=np.float64,
        )
        db = (
            np.array(
                [
                    -0.5 * ((1.0 - u) ** 2),
                    1.5 * u2 - 2.0 * u,
                    -1.5 * u2 + u + 0.5,
                    0.5 * u2,
                ],
                dtype=np.float64,
            )
            * inv_dt
        )
        ddb = np.array([1.0 - u, 3.0 * u - 2.0, 1.0 - 3.0 * u, u], dtype=np.float64) * inv_dt2

        P = self.ctrl_p[i : i + 4]
        p_w = b @ P
        v_w = db @ P
        a_w = ddb @ P

        # Cumulative cubic B-spline basis on SO(3)
        bt1 = (5.0 + 3.0 * u - 3.0 * u2 + u3) / 6.0
        bt2 = (1.0 + 3.0 * u + 3.0 * u2 - 2.0 * u3) / 6.0
        bt3 = u3 / 6.0

        dbt1 = (0.5 * ((1.0 - u) ** 2)) * inv_dt
        dbt2 = (0.5 + u - u2) * inv_dt
        dbt3 = (0.5 * u2) * inv_dt

        O1 = self._omegas[i]
        O2 = self._omegas[i + 1]
        O3 = self._omegas[i + 2]

        A1 = so3_exp(bt1 * O1)
        A2 = so3_exp(bt2 * O2)
        A3 = so3_exp(bt3 * O3)

        R_wi = self.ctrl_R[i] @ A1 @ A2 @ A3
        # Exact body angular velocity: R^T dR/dt = [omega_i]_x
        omega_i = (
            A3.T @ (A2.T @ (dbt1 * O1))
            + A3.T @ (dbt2 * O2)
            + (dbt3 * O3)
        )

        if self.tremor_model is not None and self.tremor_model.spec.enabled:
            # Exact body angular acceleration of the cumulative spline (spec L3219-3260 hook)
            ddbt1 = (u - 1.0) * inv_dt2
            ddbt2 = (1.0 - 2.0 * u) * inv_dt2
            ddbt3 = u * inv_dt2

            v1, dv1 = dbt1 * O1, ddbt1 * O1
            v2, dv2 = dbt2 * O2, ddbt2 * O2
            v3, dv3 = dbt3 * O3, ddbt3 * O3

            a2t_v1 = A2.T @ v1
            w2 = a2t_v1 + v2
            dw2 = A2.T @ dv1 - np.cross(v2, a2t_v1) + dv2
            a3t_w2 = A3.T @ w2
            alpha_i = A3.T @ dw2 - np.cross(v3, a3t_w2) + dv3

            # Exact wrist-pivot spectral tremor
            d, dd, ddd, R_w, omega_w, alpha_w = self.tremor_model.evaluate_wrist_perturbation(t)
            r_p = self.tremor_model.r_pivot

            R0, w0, a0 = R_wi, omega_i, alpha_i
            R_wi = R0 @ R_w
            rwt_w0 = R_w.T @ w0
            omega_i = rwt_w0 + omega_w
            alpha_i = R_w.T @ a0 - np.cross(omega_w, rwt_w0) + alpha_w

            # Exact lever-arm translation, velocity, and centripetal + Euler acceleration
            p_w = p_w + d + R0 @ r_p - R_wi @ r_p
            v_w = v_w + dd + R0 @ np.cross(w0, r_p) - R_wi @ np.cross(omega_i, r_p)
            a_w = (
                a_w + ddd
                + R0 @ (np.cross(w0, np.cross(w0, r_p)) + np.cross(a0, r_p))
                - R_wi @ (np.cross(omega_i, np.cross(omega_i, r_p)) + np.cross(alpha_i, r_p))
            )
        else:
            # Legacy analytically consistent multi-sine hand-tremor superposition
            if self.tremor_pos_amp > 0.0:
                arg = self._pos_w * t + self._pos_phase
                s_arg = np.sin(arg)
                c_arg = np.cos(arg)
                p_w = p_w + self.tremor_pos_amp * s_arg
                v_w = v_w + self.tremor_pos_amp * self._pos_w * c_arg
                a_w = a_w - self.tremor_pos_amp * (self._pos_w ** 2) * s_arg

            if self.tremor_rot_amp > 0.0:
                arg_r = self._rot_w * t + self._rot_phase
                phi = self.tremor_rot_amp * np.sin(arg_r)
                dphi = self.tremor_rot_amp * self._rot_w * np.cos(arg_r)
                dR = so3_exp(phi)
                R_wi = R_wi @ dR
                omega_i = dR.T @ omega_i + so3_right_jacobian(phi) @ dphi

        return PoseState(t=t, p_w=p_w, v_w=v_w, a_w=a_w, R_wi=R_wi, omega_i=omega_i)

    def camera_pose(
        self,
        t: float,
        cam: CameraSpec,
        ois_offset_c: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute camera world pose (R_WC, p_WC) including optional OIS lens shift in camera XY."""
        st = self.evaluate(t)
        R_ic = so3_exp(np.asarray(cam.rotvec_i_c, dtype=np.float64))
        t_ic = np.asarray(cam.t_i_c, dtype=np.float64)
        R_wc = st.R_wi @ R_ic
        p_wc = st.p_w + st.R_wi @ t_ic
        if ois_offset_c is not None:
            p_wc = p_wc + R_wc @ ois_offset_c
        return R_wc, p_wc

class OisOscillator:
    """2-DOF damped spring-mass lens suspension excited by lateral inertial acceleration."""

    def __init__(self, spec: OisSpec, dt: float = 0.001) -> None:
        self.spec = spec
        self.dt = float(dt)
        # (trajectory, rotvec) -> (t0, t1, ts, states): the RK4 solve is reused by later queries
        self._cache: dict[tuple[float, ...], tuple[SE3BSplineTrajectory, float, float, np.ndarray, np.ndarray]] = {}

    def simulate_offsets(
        self,
        traj: SE3BSplineTrajectory,
        cam: CameraSpec,
        t_query: np.ndarray,
    ) -> np.ndarray:
        """Integrate 2-DOF OIS lens displacement (dx, dy, 0) in camera frame via RK4."""
        t_query = np.asarray(t_query, dtype=np.float64)
        if not self.spec.enabled or len(t_query) == 0:
            return np.zeros((len(t_query), 3), dtype=np.float64)

        t0 = float(min(traj.t_start, np.min(t_query)))
        t1 = float(max(traj.t_end, np.max(t_query)))
        key = tuple(float(x) for x in cam.rotvec_i_c)
        hit = self._cache.get(key)
        if hit is not None and hit[0] is traj and hit[1] <= t0 and hit[2] >= t1:
            ts_c, y_c = hit[3], hit[4]
            dx = np.interp(t_query, ts_c, y_c[:, 0])
            dy = np.interp(t_query, ts_c, y_c[:, 1])
            return np.column_stack([dx, dy, np.zeros_like(dx)])
        n_steps = max(2, int(np.ceil((t1 - t0) / self.dt)) + 1)
        ts = np.linspace(t0, t1, n_steps)
        h = ts[1] - ts[0]

        wn = 2.0 * np.pi * self.spec.natural_freq_hz
        zeta = self.spec.damping_ratio
        R_ic = so3_exp(np.asarray(cam.rotvec_i_c, dtype=np.float64))

        def forcing(t: float) -> np.ndarray:
            st = traj.evaluate(t)
            # Inertial specific force in camera XY plane excites floating lens mass
            f_i = st.R_wi.T @ (st.a_w - GRAVITY_W)
            f_c = R_ic.T @ f_i
            return -self.spec.stiffness_coupling * f_c[:2]

        # State: [x, y, vx, vy]
        y = np.zeros((n_steps, 4), dtype=np.float64)

        def deriv(t: float, s: np.ndarray) -> np.ndarray:
            acc = forcing(t) - 2.0 * zeta * wn * s[2:] - (wn * wn) * s[:2]
            return np.array([s[2], s[3], acc[0], acc[1]], dtype=np.float64)

        for k in range(n_steps - 1):
            tk = ts[k]
            sk = y[k]
            k1 = deriv(tk, sk)
            k2 = deriv(tk + 0.5 * h, sk + 0.5 * h * k1)
            k3 = deriv(tk + 0.5 * h, sk + 0.5 * h * k2)
            k4 = deriv(tk + h, sk + h * k3)
            nxt = sk + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # Soft mechanical stop
            nxt[:2] = np.clip(nxt[:2], -self.spec.max_stroke_m, self.spec.max_stroke_m)
            y[k + 1] = nxt

        self._cache[key] = (traj, t0, t1, ts, y)
        dx = np.interp(t_query, ts, y[:, 0])
        dy = np.interp(t_query, ts, y[:, 1])
        return np.column_stack([dx, dy, np.zeros_like(dx)])

def make_tremor_model(
    spec: TremorSpec | None,
    master_seed: int,
    duration_s: float,
) -> SpectralTremorModel | None:
    """Build the wrist-pivot spectral tremor model from a TremorSpec (None / disabled -> None)."""
    if spec is None or not spec.enabled:
        return None
    return SpectralTremorModel(spec, master_seed=master_seed, duration_s=duration_s)

def build_trajectory(
    cfg: TrajectoryConfig,
    tremor: TremorSpec | None = None,
    master_seed: int = 0,
) -> SE3BSplineTrajectory:
    """Construct an SE(3) B-spline trajectory from a declarative pattern.

    When ``tremor`` is given and enabled, the wrist-pivot spectral tremor model replaces the
    legacy multi-sine tremor controlled by ``cfg.tremor_*_amp``.
    """
    if cfg.pattern in ("loop_room_walk", "mono_degenerate_then_orbit"):
        from sim3d.modes import build_modality_trajectory

        return build_modality_trajectory(cfg, tremor=tremor, master_seed=master_seed)
    n = max(6, int(cfg.n_knots))
    target = np.asarray(cfg.target_xyz, dtype=np.float64)
    ctrl_p = np.zeros((n, 3), dtype=np.float64)
    ctrl_R = np.zeros((n, 3, 3), dtype=np.float64)

    s = np.linspace(0.0, 1.0, n)
    if cfg.pattern == "helical_orbit":
        theta = 2.0 * np.pi * s
        r = cfg.radius_m * (1.0 + 0.08 * np.sin(4.0 * np.pi * s))
        z = cfg.z_min_m + (cfg.z_max_m - cfg.z_min_m) * (0.5 - 0.5 * np.cos(2.0 * np.pi * s))
        ctrl_p[:, 0] = target[0] + r * np.cos(theta)
        ctrl_p[:, 1] = target[1] + r * np.sin(theta)
        ctrl_p[:, 2] = z
    elif cfg.pattern == "figure8":
        theta = 2.0 * np.pi * s
        ctrl_p[:, 0] = target[0] + cfg.radius_m * np.sin(theta)
        ctrl_p[:, 1] = target[1] - cfg.radius_m * 0.9 + 0.15 * cfg.radius_m * np.cos(2.0 * theta)
        ctrl_p[:, 2] = 0.5 * (cfg.z_min_m + cfg.z_max_m) + 0.5 * (cfg.z_max_m - cfg.z_min_m) * np.sin(2.0 * theta)
    elif cfg.pattern == "planar_arc":
        theta = np.linspace(-0.75 * np.pi, 0.75 * np.pi, n)
        ctrl_p[:, 0] = target[0] + cfg.radius_m * np.cos(theta)
        ctrl_p[:, 1] = target[1] + cfg.radius_m * np.sin(theta)
        ctrl_p[:, 2] = 0.5 * (cfg.z_min_m + cfg.z_max_m)
    else:
        raise ValueError(f"Unknown trajectory pattern: {cfg.pattern}")

    for k in range(n):
        R_look = look_at_opencv(ctrl_p[k], target)
        # Small smooth roll excitation so gyro roll axis & accelerometer biases stay observable
        roll = 0.12 * np.sin(2.0 * np.pi * s[k])
        ctrl_R[k] = R_look @ so3_exp(np.array([0.0, 0.0, roll], dtype=np.float64))

    dt = cfg.duration_s / float(n - 3)
    return SE3BSplineTrajectory(
        ctrl_p=ctrl_p,
        ctrl_R=ctrl_R,
        dt=dt,
        t_start=0.0,
        tremor_pos_amp_m=cfg.tremor_pos_amp_m,
        tremor_rot_amp_rad=cfg.tremor_rot_amp_rad,
        tremor_freq_hz=cfg.tremor_freq_hz,
        tremor_model=make_tremor_model(tremor, master_seed, cfg.duration_s),
    )
