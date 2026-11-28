"""Deterministic close-range computational microscopy forward simulator for sim3d.

Models:
  - Oversampled (4x) ground-truth micro-specimens: USAF-1951 target & 3D micro-topography surface.
  - True RAW Bayer RGGB mosaicing with Poisson photon shot noise + Gaussian read noise.
  - Coupled diffraction PSF, thin-lens depth-of-field CoC blur, VCM focus breathing,
    and C^2 wrist-pivot hand tremor integrated over each exposure window.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from sim3d.config import ImuSpec
from sim3d.lighting import LightSource
from sim3d.math_se3 import GRAVITY_W, make_rng
from sim3d.tremor import SpectralTremorModel, TremorSpec, preset_tremor

@dataclass(frozen=True)
class MicroscopeOpticsSpec:
    width: int = 96
    height: int = 96
    oversample: int = 4                 # GT resolution = width*oversample x height*oversample
    pixel_size_um: float = 12.0         # Object-space um per native sensor pixel (~80 mm macro or add-on lens)
    working_distance_m: float = 0.065   # Standoff distance from front lens to specimen
    focal_length_m: float = 0.0043      # Physical focal length (e.g., Galaxy main wide lens)
    f_number: float = 1.8               # Aperture f/N (switchable f/1.5 or f/2.4 on dual-aperture phones)
    wavelength_nm: float = 550.0
    pixel_pitch_um: float = 1.4         # Physical CMOS photosite pitch
    breathing_factor: float = 0.85      # VCM focus breathing scale coupling
    exposure_s: float = 0.004
    fps: float = 30.0
    full_well_e: float = 10000.0
    read_noise_e: float = 2.5
    iso_gain: float = 1.0

@dataclass(frozen=True)
class MicroSpecimen:
    name: str
    rgb_gt: np.ndarray        # (H*S, W*S, 3) float64 linear reflectance in [0, 1]
    height_um_gt: np.ndarray  # (H*S, W*S) float64 micro-height field in micrometers
    um_per_gt_px: float

def build_usaf_resolution_specimen(optics: MicroscopeOpticsSpec) -> MicroSpecimen:
    """Generate a high-contrast sub-pixel USAF-1951 bar chart + fine micro-dots for MTF/SR benchmarking."""
    s = optics.oversample
    h, w = optics.height * s, optics.width * s
    rgb = np.full((h, w, 3), 0.88, dtype=np.float64)
    height_um = np.zeros((h, w), dtype=np.float64)

    # Multi-frequency horizontal & vertical 3-bar groups spanning below and above native Nyquist
    # Native Nyquist = 1 bar per 1 native pixel (= `s` GT pixels half-period -> period 2*s)
    # Periods in GT pixels: [16, 12, 8, 6, 4] -> last two are AT or ABOVE native Bayer Nyquist
    periods_gt = [16, 12, 8, 6, 4]
    y_cursor = int(0.08 * h)
    for g_idx, per in enumerate(periods_gt):
        bar_w = max(1, per // 2)
        bar_len = min(int(0.22 * w), bar_w * 5)
        x0 = int(0.08 * w)
        # Vertical bars (tests horizontal resolution)
        for b in range(3):
            xs = x0 + b * per
            rgb[y_cursor : y_cursor + bar_len, xs : xs + bar_w, :] = 0.06
        # Horizontal bars (tests vertical resolution)
        x1 = int(0.42 * w)
        for b in range(3):
            ys = y_cursor + b * per
            rgb[ys : ys + bar_w, x1 : x1 + bar_len, :] = 0.06
        # Chromatic edge test stripe (exposes Bayer color moire in single-frame demosaicing)
        x2 = int(0.72 * w)
        for b in range(3):
            xs = x2 + b * per
            rgb[y_cursor : y_cursor + bar_len, xs : xs + bar_w, 0] = 0.85 if (g_idx % 2 == 0) else 0.08
            rgb[y_cursor : y_cursor + bar_len, xs : xs + bar_w, 1] = 0.10
            rgb[y_cursor : y_cursor + bar_len, xs : xs + bar_w, 2] = 0.08 if (g_idx % 2 == 0) else 0.85
        y_cursor += max(bar_len + 8, int(0.165 * h))
        if y_cursor + 20 >= h:
            break

    return MicroSpecimen("usaf_1951", rgb, height_um, optics.pixel_size_um / float(s))

def build_3d_micro_surface_specimen(optics: MicroscopeOpticsSpec, master_seed: int = 42) -> MicroSpecimen:
    """Generate a deterministic 3D micro-topography specimen (stepped metallic pad + pits + scratches)."""
    s = optics.oversample
    h, w = optics.height * s, optics.width * s
    rng = make_rng(master_seed, "micro_surface_3d")

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    # Smooth macro dome (0 -> 260 um) + sharp micro-step plateau (+140 um) + micro-roughness
    dome = 160.0 * np.exp(-1.6 * (xx * xx + yy * yy))
    step = np.where((xx > -0.38) & (xx < 0.35) & (yy > -0.35) & (yy < 0.32), 140.0, 0.0)
    step = gaussian_filter(step, sigma=2.5)
    # Directional machining grooves (realistic tribological/electropolished micro-texture)
    grooves = 14.0 * np.sin(2.0 * np.pi * (8.5 * xx + 2.5 * yy)) + 6.0 * np.cos(2.0 * np.pi * 19.0 * yy)
    micro_noise = gaussian_filter(rng.normal(0.0, 18.0, size=(h, w)), sigma=2.2)
    height_um = np.clip(dome + step + grooves + micro_noise, 0.0, 420.0)

    # Rich high-frequency metallic/crystalline surface albedo so SFF focus measure peaks sharply
    grain1 = gaussian_filter(rng.normal(0.0, 1.0, size=(h, w)), sigma=1.1)
    grain2 = gaussian_filter(rng.normal(0.0, 1.0, size=(h, w)), sigma=3.0)
    gy, gx = np.gradient(height_um)
    slope_shade = np.clip(0.68 + 0.045 * gx - 0.035 * gy, 0.25, 0.95)
    tex = np.clip(0.55 + 0.22 * grain1 + 0.14 * grain2, 0.12, 0.96)
    base = np.clip(slope_shade * tex, 0.08, 0.94)

    # Slight bronze/steel tint variation between step plateau and substrate
    is_pad = (step > 70.0).astype(np.float64)
    r = np.clip(base * (0.95 + 0.12 * is_pad), 0.0, 1.0)
    g = np.clip(base * (0.96 + 0.02 * is_pad), 0.0, 1.0)
    b = np.clip(base * (1.02 - 0.16 * is_pad), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)

    return MicroSpecimen("micro_surface_3d", rgb, height_um, optics.pixel_size_um / float(s))

def _diffraction_sigma_gt_px(optics: MicroscopeOpticsSpec) -> float:
    """Airy-disk Gaussian approximation sigma in oversampled GT pixels."""
    # Airy sigma ~= 0.42 * lambda * f_number (on sensor) -> map to native pixels -> GT pixels
    sigma_sensor_um = 0.42 * (optics.wavelength_nm * 1e-3) * optics.f_number
    sigma_native_px = sigma_sensor_um / max(optics.pixel_pitch_um, 1e-3)
    return float(sigma_native_px * optics.oversample)

def _apply_depth_blur_gt(
    rgb_gt: np.ndarray,
    height_um_gt: np.ndarray,
    focus_z_um: float,
    optics: MicroscopeOpticsSpec,
    n_layers: int = 9,
) -> np.ndarray:
    """Apply diffraction + depth-dependent thin-lens CoC defocus blur on the oversampled GT plane."""
    sig_diff = _diffraction_sigma_gt_px(optics)
    # Effective macro magnification M = pixel_pitch_um / pixel_size_um
    mag = optics.pixel_pitch_um / max(optics.pixel_size_um, 1e-3)
    # CoC diameter on sensor for object defocus |dz|: c_sensor = M^2 * |dz| / (f_number * (1 + M))
    # Convert to GT-pixel Gaussian sigma (~0.45 * diameter)
    dz_um = np.abs(height_um_gt - focus_z_um)
    coc_sensor_um = (mag * mag * dz_um) / max(optics.f_number * (1.0 + mag), 1e-6)
    # Amplify macro DoF sensitivity realistically for close-focus inspection (or add-on macro lens)
    sig_coc_gt = (coc_sensor_um / max(optics.pixel_pitch_um, 1e-3)) * optics.oversample * 12.0
    sig_total = np.sqrt(sig_diff * sig_diff + sig_coc_gt * sig_coc_gt)

    max_sig = float(np.max(sig_total))
    min_sig = float(np.min(sig_total))
    if max_sig - min_sig < 0.15:
        out = np.empty_like(rgb_gt)
        for ch in range(3):
            out[..., ch] = gaussian_filter(rgb_gt[..., ch], sigma=max(min_sig, 0.1))
        return out

    edges = np.linspace(min_sig, min(max_sig, 18.0), n_layers)
    stack = np.empty((n_layers,) + rgb_gt.shape, dtype=np.float64)
    for k, sig in enumerate(edges):
        for ch in range(3):
            stack[k, ..., ch] = gaussian_filter(rgb_gt[..., ch], sigma=float(sig)) if sig > 0.08 else rgb_gt[..., ch]

    idx_f = np.clip((sig_total - min_sig) / max(edges[-1] - min_sig, 1e-6) * (n_layers - 1), 0.0, n_layers - 1.0001)
    lo = np.floor(idx_f).astype(np.int32)
    hi = np.minimum(lo + 1, n_layers - 1)
    frac = (idx_f - lo)[..., None]
    rr, cc = np.meshgrid(np.arange(rgb_gt.shape[0]), np.arange(rgb_gt.shape[1]), indexing="ij")
    return (1.0 - frac) * stack[lo, rr, cc] + frac * stack[hi, rr, cc]

def _mosaic_rggb(rgb_lin: np.ndarray) -> np.ndarray:
    """Sample a 3-channel linear image through a physical RGGB Bayer CFA into a 2D raw plane."""
    h, w, _ = rgb_lin.shape
    raw = np.empty((h, w), dtype=np.float64)
    raw[0::2, 0::2] = rgb_lin[0::2, 0::2, 0]  # R
    raw[0::2, 1::2] = rgb_lin[0::2, 1::2, 1]  # Gr
    raw[1::2, 0::2] = rgb_lin[1::2, 0::2, 1]  # Gb
    raw[1::2, 1::2] = rgb_lin[1::2, 1::2, 2]  # B
    return raw

def simulate_microscope_capture(
    specimen: MicroSpecimen,
    optics: MicroscopeOpticsSpec,
    n_frames: int = 16,
    focus_z_schedule_um: np.ndarray | None = None,
    tremor_spec: TremorSpec | None = None,
    imu_spec: ImuSpec | None = None,
    flicker_light: LightSource | None = None,
    master_seed: int = 20261128,
    blur_subsamples: int = 5,
    noise_enabled: bool = True,
) -> dict[str, object]:
    """Simulate a synchronized handheld RAW Bayer burst (or Z-stack) + 400 Hz IMU stream.

    Returns a dictionary containing:
      - raw_bayer_burst: (N, H, W) float64 noisy linear RAW CFA normalized to [0, 1]
      - frame_t_s: (N,) frame exposure start timestamps
      - focus_z_um: (N,) commanded focus plane height (um)
      - breathing_scales: (N,) exact VCM focus breathing magnification factor
      - imu: dict from synthesize_imu (t_ns, gyro, accel)
      - gt_shifts_px: (N, 2) exact mean native-pixel shift (dx, dy) relative to frame 0 (oracle only)
      - gt_blur_speed_px_s: (N,) exact exposure-window motion speed in native px/s (oracle only)
    """
    t_spec = tremor_spec if tremor_spec is not None else preset_tremor("handheld_normal")
    i_spec = imu_spec if imu_spec is not None else ImuSpec(rate_hz=400.0)
    duration_s = float(n_frames) / float(optics.fps) + 0.08

    # Build stationary macro hold trajectory perturbed by exact C^2 wrist-pivot tremor
    # Camera looking straight down (-Z world): +X right, -Y down, -Z forward
    R_down = np.diag([1.0, -1.0, -1.0])
    tremor = SpectralTremorModel(t_spec, master_seed=master_seed, duration_s=duration_s)

    # Synthesize IMU directly from wrist-pivot tremor kinematics (consistent with optical shifts)
    dt_imu = 1.0 / float(i_spec.rate_hz)
    n_imu = int(np.floor(duration_s / dt_imu)) + 1
    t_imu = np.arange(n_imu, dtype=np.float64) * dt_imu
    gyro_gt = np.zeros((n_imu, 3), dtype=np.float64)
    accel_gt = np.zeros((n_imu, 3), dtype=np.float64)
    for k, tk in enumerate(t_imu):
        _, _, ddd, R_w, omega_w, alpha_w = tremor.evaluate_wrist_perturbation(float(tk))
        R_wi = R_down @ R_w
        r_p = tremor.r_pivot
        a_w = ddd - R_wi @ (np.cross(omega_w, np.cross(omega_w, r_p)) + np.cross(alpha_w, r_p))
        gyro_gt[k] = omega_w
        accel_gt[k] = R_wi.T @ (a_w - GRAVITY_W)

    rng_imu = make_rng(master_seed, "microscope_imu")
    inv_sqrt_dt = 1.0 / np.sqrt(dt_imu)
    gyro_meas = gyro_gt + (rng_imu.normal(0.0, i_spec.gyro_noise_density * inv_sqrt_dt, gyro_gt.shape) if noise_enabled else 0.0)
    accel_meas = accel_gt + (rng_imu.normal(0.0, i_spec.accel_noise_density * inv_sqrt_dt, accel_gt.shape) if noise_enabled else 0.0)
    imu_data = {
        "t_ns": np.round(t_imu * 1e9).astype(np.int64),
        "gyro": gyro_meas,
        "accel": accel_meas,
        "gyro_gt": gyro_gt,
    }

    # Optical shift mapping: physical lateral + angular tremor at working_distance -> native pixels
    px_per_m = 1e6 / float(optics.pixel_size_um)

    def _instant_shift_px(t: float) -> np.ndarray:
        d, _, _, R_w, _, _ = tremor.evaluate_wrist_perturbation(t)
        r_p = tremor.r_pivot
        p_cam = d + R_down @ r_p - (R_down @ R_w) @ r_p
        # Small-angle optical-axis tilt sweeps specimen by d_0 * [theta_y, -theta_x]
        axis_w = (R_down @ R_w) @ np.array([0.0, 0.0, 1.0])
        lat_x = p_cam[0] + optics.working_distance_m * (axis_w[0])
        lat_y = -(p_cam[1] + optics.working_distance_m * (axis_w[1]))
        # Scale tremor gently into realistic handheld burst super-res envelope (~0.4-3.5 native px)
        return np.array([lat_x * px_per_m * 0.04, lat_y * px_per_m * 0.04], dtype=np.float64)

    frame_t_s = np.arange(n_frames, dtype=np.float64) / float(optics.fps)
    if focus_z_schedule_um is None:
        focus_z_um = np.full(n_frames, float(np.median(specimen.height_um_gt)), dtype=np.float64)
    else:
        focus_z_um = np.asarray(focus_z_schedule_um, dtype=np.float64)

    # Compute exact VCM focus breathing scale relative to frame 0
    z0_m = optics.working_distance_m - focus_z_um[0] * 1e-6
    f_m = optics.focal_length_m
    breath0 = 1.0 + optics.breathing_factor * (f_m / max(z0_m - f_m, 1e-3))

    shift_ref = _instant_shift_px(float(frame_t_s[0] + 0.5 * optics.exposure_s))
    s = optics.oversample
    h, w = optics.height, optics.width
    cx, cy = 0.5 * w, 0.5 * h
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)

    raw_burst = np.empty((n_frames, h, w), dtype=np.float64)
    gt_shifts_px = np.zeros((n_frames, 2), dtype=np.float64)
    gt_blur_speed = np.zeros(n_frames, dtype=np.float64)
    breathing_scales = np.ones(n_frames, dtype=np.float64)

    sub_fracs = (np.arange(blur_subsamples, dtype=np.float64) + 0.5) / float(blur_subsamples)

    for k in range(n_frames):
        zk_m = optics.working_distance_m - focus_z_um[k] * 1e-6
        breath_k = 1.0 + optics.breathing_factor * (f_m / max(zk_m - f_m, 1e-3))
        scale_k = breath_k / breath0
        breathing_scales[k] = scale_k

        # Apply diffraction + depth-dependent CoC blur on the oversampled GT plane
        blurred_gt = _apply_depth_blur_gt(specimen.rgb_gt, specimen.height_um_gt, float(focus_z_um[k]), optics)

        # Integrate sub-exposure tremor motion blur + optional AC flicker
        acc_rgb = np.zeros((h, w, 3), dtype=np.float64)
        sub_shifts = []
        for frac in sub_fracs:
            t_sub = float(frame_t_s[k] + frac * optics.exposure_s)
            sh = _instant_shift_px(t_sub) - shift_ref
            sub_shifts.append(sh)
            u_nat = cx + (uu - cx) / scale_k + sh[0]
            v_nat = cy + (vv - cy) / scale_k + sh[1]
            # Exact pixel-center alignment between native sensor and Sx oversampled GT
            u_gt = u_nat * s - 0.5
            v_gt = v_nat * s - 0.5
            flk = flicker_light.instantaneous_factor(t_sub) if flicker_light is not None else 1.0
            for ch in range(3):
                acc_rgb[..., ch] += flk * map_coordinates(
                    blurred_gt[..., ch], [v_gt, u_gt], order=1, mode="reflect"
                )

        acc_rgb /= float(blur_subsamples)
        sub_shifts_arr = np.asarray(sub_shifts)
        gt_shifts_px[k] = np.mean(sub_shifts_arr, axis=0)
        if len(sub_shifts_arr) >= 2:
            span = np.linalg.norm(sub_shifts_arr[-1] - sub_shifts_arr[0])
            gt_blur_speed[k] = float(span / max(optics.exposure_s, 1e-6))

        # True physical RGGB Bayer mosaic + shot & read noise
        raw_clean = _mosaic_rggb(acc_rgb)
        sig_e = np.clip(raw_clean * optics.iso_gain * optics.full_well_e, 0.0, optics.full_well_e * 2.0)
        if noise_enabled:
            rng_c = make_rng(master_seed, "microscope_raw", k)
            noisy_e = rng_c.poisson(sig_e).astype(np.float64) + rng_c.normal(0.0, optics.read_noise_e, sig_e.shape)
        else:
            noisy_e = sig_e
        raw_burst[k] = np.clip(noisy_e / optics.full_well_e, 0.0, 1.0)

    return {
        "raw_bayer_burst": raw_burst,
        "frame_t_s": frame_t_s,
        "focus_z_um": focus_z_um,
        "breathing_scales": breathing_scales,
        "imu": imu_data,
        "gt_shifts_px": gt_shifts_px,
        "gt_blur_speed_px_s": gt_blur_speed,
    }
