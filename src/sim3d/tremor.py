"""C^2-continuous broadband physiological hand tremor with wrist-pivot kinematic coupling.

Also supports empirical PSD fitting directly from real Android IMU logs (e.g., phyphox CSV)
to close the sim-to-real gap without external motion-capture hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import welch

from sim3d.math_se3 import make_rng, so3_exp

@dataclass(frozen=True)
class TremorSpec:
    enabled: bool = True
    profile: str = "handheld_normal"  # steady_brace | handheld_normal | fatigued_shaky
    # RMS amplitudes for translational sway (m) and wrist angular tremor (rad)
    sway_pos_rms_m: float = 0.0025       # 0.2 - 2.0 Hz postural drift
    physio_pos_rms_m: float = 0.0008     # 6.0 - 12.0 Hz physiological tremor
    sway_rot_rms_rad: float = 0.006      # 0.2 - 2.0 Hz orientation drift
    physio_rot_rms_rad: float = 0.0045   # 6.0 - 12.0 Hz wrist angular tremor
    fatigue_rot_rms_rad: float = 0.000   # 4.0 - 6.0 Hz fatigue band
    # Wrist pivot vector in unperturbed IMU/body frame (meters)
    wrist_pivot_b: tuple[float, float, float] = (0.0, 0.14, 0.04)
    # Sparse shutter-tap / grip-adjustment impulses
    jerk_rate_hz: float = 0.4
    jerk_rot_amp_rad: float = 0.008
    jerk_sigma_s: float = 0.025
    n_spectral_lines: int = 48

def preset_tremor(profile: str) -> TremorSpec:
    if profile == "steady_brace":
        return TremorSpec(
            enabled=True, profile=profile,
            sway_pos_rms_m=0.0008, physio_pos_rms_m=0.00025,
            sway_rot_rms_rad=0.002, physio_rot_rms_rad=0.0012,
            jerk_rate_hz=0.0,
        )
    if profile == "fatigued_shaky":
        return TremorSpec(
            enabled=True, profile=profile,
            sway_pos_rms_m=0.0055, physio_pos_rms_m=0.0020,
            sway_rot_rms_rad=0.014, physio_rot_rms_rad=0.011,
            fatigue_rot_rms_rad=0.009, jerk_rate_hz=0.9, jerk_rot_amp_rad=0.016,
        )
    return TremorSpec(enabled=True, profile="handheld_normal")

def _band_psd_weights(freqs: np.ndarray, f_lo: float, f_hi: float, f_peak: float | None = None,
                      gamma: float = 1.5, pink_alpha: float = 0.0) -> np.ndarray:
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    w = np.zeros_like(freqs)
    if not np.any(mask):
        return w
    fm = freqs[mask]
    if f_peak is not None:
        # Lorentzian physiological resonance peak
        w[mask] = 1.0 / (1.0 + ((fm - f_peak) / gamma) ** 2)
    elif pink_alpha > 0.0:
        w[mask] = 1.0 / np.maximum(fm, 0.1) ** pink_alpha
    else:
        w[mask] = 1.0
    return w

class SpectralTremorModel:
    """Exact C^2 spectral Gaussian process + micro-jerk generator with wrist-pivot coupling."""

    def __init__(self, spec: TremorSpec, master_seed: int, duration_s: float = 10.0) -> None:
        self.spec = spec
        self.r_pivot = np.asarray(spec.wrist_pivot_b, dtype=np.float64)
        rng = make_rng(master_seed, "spectral_tremor", spec.profile)

        # Log-spaced frequencies from 0.2 Hz to 14.0 Hz covering sway + fatigue + physiological bands
        k = max(16, int(spec.n_spectral_lines))
        self.freqs = np.geomspace(0.2, 14.0, k)
        self.omega_k = 2.0 * np.pi * self.freqs

        # Build PSD weights per band
        w_sway = _band_psd_weights(self.freqs, 0.2, 2.0, pink_alpha=1.5)
        w_fatg = _band_psd_weights(self.freqs, 3.8, 6.5, f_peak=5.0, gamma=0.9)
        w_phys = _band_psd_weights(self.freqs, 6.5, 13.0, f_peak=9.2, gamma=1.6)

        def _scale_amps(rms_target: float, weights: np.ndarray) -> np.ndarray:
            if rms_target <= 0.0 or np.sum(weights) <= 0.0:
                return np.zeros((3, k), dtype=np.float64)
            # For sum_k A_k cos(w_k t + phi_k), E[q^2] = 0.5 * sum_k A_k^2
            # Distribute energy across 3 axes and randomize per-line Rayleigh amplitudes
            amps = np.zeros((3, k), dtype=np.float64)
            for ax in range(3):
                ray = rng.rayleigh(scale=1.0, size=k)
                raw = np.sqrt(weights) * ray
                norm_rms = np.sqrt(0.5 * np.sum(raw * raw))
                amps[ax] = raw * (rms_target / max(norm_rms, 1e-12))
            return amps

        self.pos_amp = _scale_amps(spec.sway_pos_rms_m, w_sway) + _scale_amps(spec.physio_pos_rms_m, w_phys)
        self.rot_amp = (
            _scale_amps(spec.sway_rot_rms_rad, w_sway)
            + _scale_amps(spec.fatigue_rot_rms_rad, w_fatg)
            + _scale_amps(spec.physio_rot_rms_rad, w_phys)
        )
        self.pos_phase = rng.uniform(0.0, 2.0 * np.pi, size=(3, k))
        self.rot_phase = rng.uniform(0.0, 2.0 * np.pi, size=(3, k))

        # Sparse C^infty Gaussian rotational micro-jerks (e.g., thumb tap / wrist slip)
        n_jerks = int(round(spec.jerk_rate_hz * duration_s))
        if spec.enabled and n_jerks > 0:
            self.jerk_t = rng.uniform(0.15 * duration_s, 0.85 * duration_s, size=n_jerks)
            dirs = rng.normal(size=(n_jerks, 3))
            dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
            self.jerk_amp = dirs * spec.jerk_rot_amp_rad
            self.jerk_sigma = float(spec.jerk_sigma_s)
        else:
            self.jerk_t = np.zeros(0, dtype=np.float64)
            self.jerk_amp = np.zeros((0, 3), dtype=np.float64)
            self.jerk_sigma = 0.025

    def _eval_series(self, t: float, amp: np.ndarray, phase: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arg = self.omega_k[None, :] * t + phase
        c = np.cos(arg)
        s = np.sin(arg)
        q = np.sum(amp * c, axis=1)
        dq = np.sum(-amp * self.omega_k[None, :] * s, axis=1)
        ddq = np.sum(-amp * (self.omega_k[None, :] ** 2) * c, axis=1)
        return q, dq, ddq

    def evaluate_wrist_perturbation(
        self,
        t: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (d, d_dot, d_ddot, R_w, omega_w, alpha_w) exactly at time t."""
        if not self.spec.enabled:
            z = np.zeros(3, dtype=np.float64)
            return z, z, z, np.eye(3, dtype=np.float64), z, z

        d, dd, ddd = self._eval_series(t, self.pos_amp, self.pos_phase)
        phi, dphi, ddphi = self._eval_series(t, self.rot_amp, self.rot_phase)

        # Superpose C^infty Gaussian micro-jerks on wrist Euler angles
        if len(self.jerk_t) > 0:
            sig2 = self.jerk_sigma ** 2
            sig4 = sig2 * sig2
            u = t - self.jerk_t
            g = np.exp(-0.5 * (u * u) / sig2)
            dg = -(u / sig2) * g
            ddg = ((u * u) / sig4 - 1.0 / sig2) * g
            phi = phi + g @ self.jerk_amp
            dphi = dphi + dg @ self.jerk_amp
            ddphi = ddphi + ddg @ self.jerk_amp

        # Intrinsic XYZ wrist rotation R_w = Rx(phi_x) Ry(phi_y) Rz(phi_z) -> exact omega_w, alpha_w
        ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        ey = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        R1 = so3_exp(phi[0] * ex)
        R2 = so3_exp(phi[1] * ey)
        R3 = so3_exp(phi[2] * ez)
        R_w = R1 @ R2 @ R3

        v1, dv1 = dphi[0] * ex, ddphi[0] * ex
        v2, dv2 = dphi[1] * ey, ddphi[1] * ey
        v3, dv3 = dphi[2] * ez, ddphi[2] * ez

        r2t_v1 = R2.T @ v1
        w2 = r2t_v1 + v2
        dw2 = R2.T @ dv1 - np.cross(v2, r2t_v1) + dv2

        r3t_w2 = R3.T @ w2
        omega_w = r3t_w2 + v3
        alpha_w = R3.T @ dw2 - np.cross(v3, r3t_w2) + dv3

        return d, dd, ddd, R_w, omega_w, alpha_w

def fit_tremor_spec_from_gyro_log(
    gyro_rad_s: np.ndarray,
    fs_hz: float,
    wrist_pivot_b: tuple[float, float, float] = (0.0, 0.14, 0.04),
) -> TremorSpec:
    """Estimate rotational sway/fatigue/physiological RMS directly from a real Android gyro log."""
    # Compute total 3-axis angular-rate PSD via Welch's method, then integrate S_theta(f) = S_omega(f) / (2*pi*f)^2
    nperseg = min(len(gyro_rad_s), int(round(fs_hz * 4.0)))
    freqs, pxx = welch(gyro_rad_s, fs=fs_hz, axis=0, nperseg=nperseg)
    s_omega = np.mean(pxx, axis=1)  # per-axis average PSD (rad^2 / s^2 / Hz)
    df = freqs[1] - freqs[0]

    def band_angle_rms(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(m):
            return 0.0
        s_theta = s_omega[m] / np.maximum((2.0 * np.pi * freqs[m]) ** 2, 1e-6)
        return float(np.sqrt(np.sum(s_theta) * df))

    return TremorSpec(
        enabled=True,
        profile="empirical_gyro_fit",
        sway_pos_rms_m=0.002,
        physio_pos_rms_m=0.0006,
        sway_rot_rms_rad=band_angle_rms(0.2, 2.0),
        fatigue_rot_rms_rad=band_angle_rms(3.8, 6.5),
        physio_rot_rms_rad=band_angle_rms(6.5, 13.0),
        wrist_pivot_b=wrist_pivot_b,
    )
