"""Verification tests for wrist-pivot tremor kinematics and AC flicker-band physics."""

from __future__ import annotations

import numpy as np

from sim3d.lighting import LightSource
from sim3d.tremor import SpectralTremorModel, preset_tremor

def test_wrist_pivot_tremor_derivatives_exact() -> None:
    model = SpectralTremorModel(preset_tremor("fatigued_shaky"), master_seed=7, duration_s=3.0)
    eps = 1e-6
    for t in [0.42, 1.15, 2.08]:
        d, dd, ddd, Rw, ww, aw = model.evaluate_wrist_perturbation(t)
        dp, ddp, _, Rwp, wwp, _ = model.evaluate_wrist_perturbation(t + eps)
        dm, ddm, _, Rwm, wwm, _ = model.evaluate_wrist_perturbation(t - eps)

        assert np.allclose(dd, (dp - dm) / (2.0 * eps), atol=1e-6)
        assert np.allclose(ddd, (ddp - ddm) / (2.0 * eps), atol=1e-5)

        W_fd = Rw.T @ ((Rwp - Rwm) / (2.0 * eps))
        w_fd = np.array([W_fd[2, 1], W_fd[0, 2], W_fd[1, 0]])
        assert np.allclose(ww, w_fd, atol=1e-6)
        assert np.allclose(aw, (wwp - wwm) / (2.0 * eps), atol=1e-5)

def test_100hz_flicker_cancels_at_10ms_and_bands_at_5ms() -> None:
    # 50 Hz European AC mains -> 100 Hz optical light ripple
    led = LightSource("eu_led", flicker_hz=100.0, flicker_depth=0.5, flicker_phase_rad=0.0)
    row_times = np.linspace(0.0, 0.016, 120)

    # At t_exp = 10 ms (= 1/100 s), sinc(1.0) == 0 -> exact zero flicker banding
    e_10ms = np.array([led.exposure_averaged_factor(float(t), 0.010) for t in row_times])
    assert np.allclose(e_10ms, 1.0, atol=1e-12)

    # At t_exp = 5 ms (= 0.5/100 s), peak modulation is m * sinc(0.5) = 0.5 * (2/pi) ~= 0.3183
    e_5ms = np.array([led.exposure_averaged_factor(float(t), 0.005) for t in row_times])
    expected_amp = 0.5 * (2.0 / np.pi)
    assert np.isclose(0.5 * (np.max(e_5ms) - np.min(e_5ms)), expected_amp, atol=1e-3)
