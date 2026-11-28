"""Time-varying camera intrinsics: optical zoom, digital crop, logical lens handoff,
VCM autofocus breathing, and pure-CPU depth-layered Circle-of-Confusion defocus blur."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter

from sim3d.config import CameraSpec

@dataclass(frozen=True)
class ZoomSchedule:
    mode: str = "locked"              # locked | optical_ramp | digital_ramp | logical_handoff | step_stops
    z_min: float = 1.0
    z_max: float = 1.0
    step_ratios: tuple[float, ...] = (0.6, 1.0, 2.0, 3.0)
    # Focal-length-dependent distortion endpoints for continuous optical zoom
    tele_distortion_coeffs: tuple[float, ...] | None = None
    # Logical multi-camera handoff map: sorted list of (min_zoom_inclusive, cam_id, native_zoom)
    handoff_table: tuple[tuple[float, str, float], ...] = ()

    def zoom_at(self, u_norm: float) -> float:
        """Evaluate requested logical zoom ratio at normalized scan progress u in [0, 1]."""
        u = float(np.clip(u_norm, 0.0, 1.0))
        if self.mode == "locked":
            return float(self.z_min)
        if self.mode in ("optical_ramp", "digital_ramp", "logical_handoff"):
            # Smooth zoom-in then zoom-out triangle/cosine sweep
            s = 0.5 - 0.5 * np.cos(2.0 * np.pi * u)
            return float(self.z_min + (self.z_max - self.z_min) * s)
        if self.mode == "step_stops":
            stops = self.step_ratios if self.step_ratios else (self.z_min, self.z_max)
            idx = min(len(stops) - 1, int(np.floor(u * len(stops))))
            return float(stops[idx])
        raise ValueError(f"Unknown zoom mode: {self.mode}")

@dataclass(frozen=True)
class FocusSpec:
    mode: str = "fixed"               # fixed | continuous_af | hunt_oscillation
    fixed_distance_m: float = 0.55
    af_time_constant_s: float = 0.18  # First-order VCM autofocus tracking lag
    breathing_factor: float = 0.85    # 0.0 = zero-breathing telecentric, 1.0 = thin-lens breathing
    vcm_decenter_px_per_diopter: tuple[float, float] = (0.4, -0.3)
    f_number: float = 1.8
    pixel_pitch_m: float = 1.4e-6     # Typical smartphone 1.4 um CMOS pixel pitch
    enable_dof_blur: bool = True
    dof_depth_layers: int = 7

@dataclass(frozen=True)
class FrameOpticsState:
    active_cam: CameraSpec            # Effective per-frame intrinsics & extrinsics
    physical_cam_id: str
    logical_zoom: float
    optical_zoom: float
    digital_zoom: float
    focus_distance_m: float
    photon_efficiency: float          # Scales linear irradiance under digital crop (1 / z_dig^2)

class DynamicOpticsController:
    """Resolves exact per-frame intrinsics, physical lens handoff, and VCM focus state."""

    def __init__(
        self,
        cameras: tuple[CameraSpec, ...],
        zoom: ZoomSchedule,
        focus: FocusSpec,
    ) -> None:
        self.cam_map = {c.cam_id: c for c in cameras}
        self.primary_cam = cameras[0]
        self.zoom = zoom
        self.focus = focus
        self._focus_d_curr = float(focus.fixed_distance_m)
        self._last_t: float | None = None

    def _select_lens(self, z_req: float) -> tuple[CameraSpec, float, float]:
        """Return (base_cam, optical_zoom, digital_zoom)."""
        if self.zoom.mode == "logical_handoff" and self.zoom.handoff_table:
            chosen = self.zoom.handoff_table[0]
            for entry in self.zoom.handoff_table:
                if z_req >= entry[0]:
                    chosen = entry
            _, cid, z_native = chosen
            base = self.cam_map[cid]
            z_dig = max(1.0, z_req / max(z_native, 1e-6))
            return base, 1.0, z_dig
        if self.zoom.mode == "digital_ramp":
            return self.primary_cam, 1.0, max(1.0, z_req)
        return self.primary_cam, max(0.25, z_req), 1.0

    def step(
        self,
        t_s: float,
        duration_s: float,
        target_depth_m: float,
    ) -> FrameOpticsState:
        """Compute active per-frame CameraSpec with zoom, handoff, and focus breathing."""
        u_norm = t_s / max(duration_s, 1e-6)
        z_req = self.zoom.zoom_at(u_norm)
        base_cam, z_opt, z_dig = self._select_lens(z_req)

        # Update VCM focus distance
        dt = 0.0 if self._last_t is None else max(0.0, t_s - self._last_t)
        self._last_t = t_s
        d_target = float(np.clip(target_depth_m, 0.12, 20.0))

        if self.focus.mode == "fixed":
            d_f = self.focus.fixed_distance_m
        elif self.focus.mode == "continuous_af":
            alpha = 1.0 - np.exp(-dt / max(self.focus.af_time_constant_s, 1e-4)) if dt > 0.0 else 1.0
            self._focus_d_curr = self._focus_d_curr + alpha * (d_target - self._focus_d_curr)
            d_f = self._focus_d_curr
        elif self.focus.mode == "hunt_oscillation":
            d_f = float(np.clip(d_target * (1.0 + 0.18 * np.sin(2.0 * np.pi * 1.4 * t_s)), 0.12, 20.0))
        else:
            raise ValueError(f"Unknown focus mode: {self.focus.mode}")

        # Base focal length scaled by optical & digital zoom
        fx_inf = base_cam.fx * z_opt * z_dig
        fy_inf = base_cam.fy * z_opt * z_dig

        # Thin-lens focus breathing (uses physical focal length in meters, unaffected by digital crop)
        f_phys_m = (base_cam.fx * z_opt) * self.focus.pixel_pitch_m
        d_f_safe = max(d_f, 5.0 * f_phys_m)
        breath_scale = 1.0 + self.focus.breathing_factor * (f_phys_m / (d_f_safe - f_phys_m))
        fx_eff = fx_inf * breath_scale
        fy_eff = fy_inf * breath_scale

        # Slight VCM optical-axis decentering with diopter shift
        diopter = 1.0 / d_f_safe
        cx_eff = base_cam.cx + self.focus.vcm_decenter_px_per_diopter[0] * diopter
        cy_eff = base_cam.cy + self.focus.vcm_decenter_px_per_diopter[1] * diopter

        # Interpolate distortion across continuous optical zoom range
        coeffs = base_cam.distortion_coeffs
        if self.zoom.mode == "optical_ramp" and self.zoom.tele_distortion_coeffs is not None:
            span = max(self.zoom.z_max - self.zoom.z_min, 1e-6)
            w_tele = float(np.clip((z_opt - self.zoom.z_min) / span, 0.0, 1.0))
            n_c = max(len(coeffs), len(self.zoom.tele_distortion_coeffs))
            c0 = list(coeffs) + [0.0] * (n_c - len(coeffs))
            c1 = list(self.zoom.tele_distortion_coeffs) + [0.0] * (n_c - len(self.zoom.tele_distortion_coeffs))
            coeffs = tuple((1.0 - w_tele) * a + w_tele * b for a, b in zip(c0, c1))

        active_cam = replace(
            base_cam,
            fx=fx_eff,
            fy=fy_eff,
            cx=cx_eff,
            cy=cy_eff,
            distortion_coeffs=coeffs,
        )
        return FrameOpticsState(
            active_cam=active_cam,
            physical_cam_id=base_cam.cam_id,
            logical_zoom=z_req,
            optical_zoom=z_opt,
            digital_zoom=z_dig,
            focus_distance_m=d_f_safe,
            photon_efficiency=1.0 / (z_dig * z_dig),
        )

def apply_thin_lens_dof_blur(
    linear_rgb: np.ndarray,
    depth_m: np.ndarray | None,
    optics: FrameOpticsState,
    focus: FocusSpec,
) -> np.ndarray:
    """Pure-CPU depth-layered thin-lens Circle-of-Confusion defocus blur."""
    if not focus.enable_dof_blur or depth_m is None:
        return linear_rgb

    valid = depth_m > 1e-3
    if not np.any(valid):
        return linear_rgb

    # Physical focal length in meters (optical zoom only)
    f_phys_m = (optics.active_cam.fx / max(optics.digital_zoom, 1e-6)) * focus.pixel_pitch_m
    d_f = max(optics.focus_distance_m, 5.0 * f_phys_m)

    # Exact thin-lens CoC diameter in sensor pixels, scaled by digital magnification
    z_safe = np.where(valid, depth_m, d_f)
    coc_m = (f_phys_m * f_phys_m) / (focus.f_number * (d_f - f_phys_m)) * np.abs(z_safe - d_f) / z_safe
    sigma_px = np.clip((coc_m / focus.pixel_pitch_m) * optics.digital_zoom * 0.45, 0.0, 10.0)
    sigma_px = np.where(valid, sigma_px, 0.0)

    max_sig = float(np.max(sigma_px))
    if max_sig < 0.25:
        return linear_rgb

    # Quantize sigma into discrete layers and linearly blend between adjacent blur pyramids
    n_layers = max(3, int(focus.dof_depth_layers))
    edges = np.linspace(0.0, max_sig, n_layers)
    stack = np.empty((n_layers,) + linear_rgb.shape, dtype=np.float64)
    stack[0] = linear_rgb
    for k in range(1, n_layers):
        sig = float(edges[k])
        for ch in range(3):
            stack[k, ..., ch] = gaussian_filter(linear_rgb[..., ch], sigma=sig)

    idx_f = np.clip(sigma_px / max(max_sig, 1e-6) * (n_layers - 1), 0.0, n_layers - 1.0001)
    lo = np.floor(idx_f).astype(np.int32)
    hi = np.minimum(lo + 1, n_layers - 1)
    frac = (idx_f - lo)[..., None]

    h, w, _ = linear_rgb.shape
    rr, cc = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    out = (1.0 - frac) * stack[lo, rr, cc] + frac * stack[hi, rr, cc]
    return out
