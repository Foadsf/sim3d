"""Physically grounded bad-lighting rig: multi-light CCT, AC/PWM flicker, lagged AE, glare & vignetting."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter

def kelvin_to_rgb(kelvin: float) -> np.ndarray:
    """Convert correlated color temperature (1800K - 12000K) to luminance-normalized linear RGB."""
    t = float(np.clip(kelvin, 1800.0, 12000.0)) / 100.0
    if t <= 66.0:
        r = 1.0
        g = np.clip((99.4708 * np.log(max(t, 1.0)) - 161.1196) / 255.0, 0.0, 1.0)
        b = 0.0 if t <= 19.0 else np.clip((138.5177 * np.log(t - 10.0) - 305.0448) / 255.0, 0.0, 1.0)
    else:
        r = np.clip(329.6987 * ((t - 60.0) ** -0.1332) / 255.0, 0.0, 1.0)
        g = np.clip(288.1222 * ((t - 60.0) ** -0.0755) / 255.0, 0.0, 1.0)
        b = 1.0
    # Convert approximate sRGB chromaticity to linear RGB and normalize luminance to 1.0
    lin = np.power(np.array([r, g, b], dtype=np.float64), 2.2)
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return lin / max(lum, 1e-6)

@dataclass(frozen=True)
class LightSource:
    name: str
    kind: str = "directional"       # directional | point | body_torch
    direction_or_pos: tuple[float, float, float] = (0.4, -0.3, 0.86)
    intensity: float = 1.0          # Relative radiance (point lights fall off as 1/r^2)
    cct_kelvin: float = 5500.0
    cast_shadows: bool = True
    # AC mains (100 Hz for 50 Hz grid, 120 Hz for 60 Hz grid) or LED PWM flicker
    flicker_hz: float = 0.0
    flicker_depth: float = 0.0      # Modulation depth m in [0.0, 0.95]
    flicker_phase_rad: float = 0.0
    pwm_duty: float = 1.0           # < 1.0 enables sharp rectangular LED PWM flicker

    def rgb_color(self) -> np.ndarray:
        return kelvin_to_rgb(self.cct_kelvin)

    def instantaneous_factor(self, t: float) -> float:
        """Exact instantaneous light output multiplier at timestamp t."""
        if self.flicker_hz <= 0.0 or self.flicker_depth <= 0.0:
            return 1.0
        if self.pwm_duty < 0.999:
            cyc = (self.flicker_hz * t + self.flicker_phase_rad / (2.0 * np.pi)) % 1.0
            hi = 1.0 / max(self.pwm_duty, 0.05)
            lo = 1.0 - self.flicker_depth
            return float(hi if cyc < self.pwm_duty else lo)
        return float(1.0 + self.flicker_depth * np.cos(2.0 * np.pi * self.flicker_hz * t + self.flicker_phase_rad))

    def exposure_averaged_factor(self, t_start: float, exposure_s: float) -> float:
        """Closed-form time-averaged flicker multiplier over [t_start, t_start + exposure_s]."""
        if self.flicker_hz <= 0.0 or self.flicker_depth <= 0.0:
            return 1.0
        if self.pwm_duty < 0.999 or exposure_s <= 1e-9:
            # 16-point deterministic midpoint quadrature for sharp PWM edges
            ts = t_start + (np.arange(16, dtype=np.float64) + 0.5) * (exposure_s / 16.0)
            return float(np.mean([self.instantaneous_factor(float(tk)) for tk in ts]))
        t_mid = t_start + 0.5 * exposure_s
        return float(
            1.0
            + self.flicker_depth
            * np.sinc(self.flicker_hz * exposure_s)
            * np.cos(2.0 * np.pi * self.flicker_hz * t_mid + self.flicker_phase_rad)
        )

@dataclass(frozen=True)
class LightingScenario:
    name: str = "studio_clean"
    ambient_radiance: float = 0.18
    ambient_cct_kelvin: float = 5500.0
    lights: tuple[LightSource, ...] = (LightSource(name="key_sun"),)
    motion_blur_subsamples: int = 1     # >= 5 integrates intra-exposure tremor blur
    veiling_glare_strength: float = 0.0 # Backlight haze / internal lens scatter
    veiling_glare_sigma_px: float = 18.0
    vignetting_strength: float = 0.0    # Radial cos^4(theta) corner darkening [0..1]
    ae_enabled: bool = False
    ae_target_luma: float = 0.18
    ae_latency_frames: int = 2
    ae_max_exposure_s: float = 0.028
    ae_max_iso_gain: float = 12.0

def preset_lighting(name: str) -> LightingScenario:
    """Canonical bad-lighting presets for automated stress sweeps."""
    if name == "eu_led_flicker_indoor":
        return LightingScenario(
            name=name,
            ambient_radiance=0.06,
            ambient_cct_kelvin=3000.0,
            lights=(
                LightSource("overhead_led_50hz", "point", (0.2, -0.2, 1.4), intensity=1.8,
                            cct_kelvin=3200.0, cast_shadows=True, flicker_hz=100.0, flicker_depth=0.45),
                LightSource("window_fill", "directional", (-0.7, 0.5, 0.5), intensity=0.35,
                            cct_kelvin=6800.0, cast_shadows=False),
            ),
            motion_blur_subsamples=5,
            vignetting_strength=0.35,
            ae_enabled=True,
        )
    if name == "low_lux_dim_room":
        return LightingScenario(
            name=name,
            ambient_radiance=0.015,
            ambient_cct_kelvin=2700.0,
            lights=(
                LightSource("dim_lamp", "point", (0.6, 0.4, 0.9), intensity=0.22,
                            cct_kelvin=2600.0, cast_shadows=True, flicker_hz=100.0, flicker_depth=0.25),
            ),
            motion_blur_subsamples=7,
            vignetting_strength=0.45,
            ae_enabled=True,
            ae_max_exposure_s=0.030,
            ae_max_iso_gain=16.0,
        )
    if name == "harsh_backlight_glare":
        return LightingScenario(
            name=name,
            ambient_radiance=0.05,
            ambient_cct_kelvin=6000.0,
            lights=(
                LightSource("strong_backlight", "directional", (-0.85, -0.35, 0.38), intensity=3.2,
                            cct_kelvin=6500.0, cast_shadows=True),
                LightSource("phone_torch", "body_torch", (0.01, 0.0, 0.0), intensity=0.28,
                            cct_kelvin=5600.0, cast_shadows=False),
            ),
            motion_blur_subsamples=5,
            veiling_glare_strength=0.28,
            vignetting_strength=0.40,
            ae_enabled=True,
        )
    return LightingScenario(name="studio_clean")

class AutoExposureController:
    """Per-camera lagged PI auto-exposure loop mimicking Android Camera2 AE convergence."""

    def __init__(
        self,
        init_exposure_s: float,
        init_iso_gain: float,
        scenario: LightingScenario,
        aperture_factor: float = 1.0,  # e.g., 1.0 for wide f/1.5, 0.46 for ultrawide f/2.2
    ) -> None:
        self.scenario = scenario
        self.aperture_factor = float(aperture_factor)
        self.exposure_s = float(init_exposure_s)
        self.iso_gain = float(init_iso_gain)
        self._queue: deque[tuple[float, float]] = deque(
            [(self.exposure_s, self.iso_gain)] * max(1, scenario.ae_latency_frames)
        )

    def current_settings(self) -> tuple[float, float]:
        """Return (exposure_s, iso_gain) active for the current frame after pipeline latency."""
        return self._queue[0]

    def update_from_linear_frame(self, linear_rgb: np.ndarray) -> None:
        if not self.scenario.ae_enabled:
            return
        exp_now, iso_now = self._queue.popleft()
        # Measure center-weighted linear luminance
        luma = 0.2126 * linear_rgb[..., 0] + 0.7152 * linear_rgb[..., 1] + 0.0722 * linear_rgb[..., 2]
        meas = float(np.clip(np.mean(luma) * self.aperture_factor * (exp_now / 0.008) * iso_now, 1e-4, 4.0))
        ratio = np.clip(self.scenario.ae_target_luma / meas, 0.35, 2.8)
        # Damped proportional step in log-EV space
        gain_step = float(ratio ** 0.55)
        total_ev = (exp_now * iso_now) * gain_step

        # Android AE preference: lengthen exposure up to ceiling before pushing high ISO
        min_exp = 0.001
        max_exp = self.scenario.ae_max_exposure_s
        next_exp = float(np.clip(total_ev, min_exp, max_exp))
        next_iso = float(np.clip(total_ev / next_exp, 0.5, self.scenario.ae_max_iso_gain))
        self._queue.append((next_exp, next_iso))

def apply_optical_degradations(
    linear_rgb: np.ndarray,
    cam_fx: float,
    cam_fy: float,
    cam_cx: float,
    cam_cy: float,
    scenario: LightingScenario,
) -> np.ndarray:
    """Apply radial cos^4(theta) vignetting and wide-kernel veiling glare in linear radiance."""
    img = linear_rgb.copy()
    h, w, _ = img.shape

    if scenario.vignetting_strength > 1e-4:
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
        r2 = ((uu - cam_cx) / cam_fx) ** 2 + ((vv - cam_cy) / cam_fy) ** 2
        cos4 = np.power(1.0 / np.sqrt(1.0 + r2), 4.0)
        vig = (1.0 - scenario.vignetting_strength) + scenario.vignetting_strength * cos4
        img *= vig[..., None]

    if scenario.veiling_glare_strength > 1e-4:
        # Wide scatter from highlights and off-axis bloom reduces dark-region contrast
        glare = np.empty_like(img)
        for ch in range(3):
            glare[..., ch] = gaussian_filter(np.maximum(img[..., ch] - 0.5, 0.0), sigma=scenario.veiling_glare_sigma_px)
        img = img + scenario.veiling_glare_strength * (glare + 0.08 * np.mean(img))

    return img
