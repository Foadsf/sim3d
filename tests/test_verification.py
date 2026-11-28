"""Deterministic mathematical and end-to-end regression tests for sim3d."""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pytest

from sim3d.cli import run_experiment
from sim3d.config import (
    CameraSpec,
    ExperimentConfig,
    FaultConfig,
    ImuSpec,
    RigConfig,
    SceneConfig,
    TrajectoryConfig,
)
from sim3d.eval_oracle import evaluate_reconstruction, umeyama_align
from sim3d.math_se3 import so3_exp, so3_log, so3_right_jacobian
from sim3d.sensors import distort_normalized, synthesize_imu, undistort_normalized
from sim3d.trajectory import SE3BSplineTrajectory, build_trajectory
from sim3d.tremor import preset_tremor

def test_so3_exp_log_and_right_jacobian() -> None:
    rng = np.random.default_rng(7)
    for _ in range(20):
        phi = rng.uniform(-1.5, 1.5, size=3)
        R = so3_exp(phi)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.allclose(so3_log(R), phi, atol=1e-11)

        # Verify J_r(phi) against central finite difference of Exp(phi + eps*d)^T d/dt Exp
        dphi = rng.normal(size=3)
        eps = 1e-7
        Rp = so3_exp(phi + eps * dphi)
        Rm = so3_exp(phi - eps * dphi)
        omega_fd = np.array(
            [(R.T @ (Rp - Rm) / (2 * eps))[2, 1],
             (R.T @ (Rp - Rm) / (2 * eps))[0, 2],
             (R.T @ (Rp - Rm) / (2 * eps))[1, 0]]
        )
        omega_an = so3_right_jacobian(phi) @ dphi
        assert np.allclose(omega_an, omega_fd, atol=1e-6)

@pytest.mark.parametrize("tremor_profile", [None, "steady_brace", "fatigued_shaky"])
def test_se3_bspline_exact_derivatives(tremor_profile: str | None) -> None:
    # None -> legacy multi-sine tremor; otherwise broadband wrist-pivot spectral tremor with lever arm
    traj = build_trajectory(
        TrajectoryConfig(duration_s=2.0, n_knots=14, tremor_pos_amp_m=0.002, tremor_rot_amp_rad=0.004),
        tremor=preset_tremor(tremor_profile) if tremor_profile else None,
        master_seed=5,
    )
    eps = 1e-6
    for t in [0.25, 0.77, 1.43]:
        st = traj.evaluate(t)
        sp = traj.evaluate(t + eps)
        sm = traj.evaluate(t - eps)
        v_fd = (sp.p_w - sm.p_w) / (2.0 * eps)
        # Central difference of the analytic velocity (a 2nd difference of p at eps=1e-6 is dominated by
        # float round-off ~1e-4, see docs/SPEC_DEVIATIONS.md)
        a_fd = (sp.v_w - sm.v_w) / (2.0 * eps)
        R_dot_fd = (sp.R_wi - sm.R_wi) / (2.0 * eps)
        W_fd = st.R_wi.T @ R_dot_fd
        omega_fd = np.array([W_fd[2, 1], W_fd[0, 2], W_fd[1, 0]])

        assert np.allclose(st.v_w, v_fd, atol=1e-6)
        assert np.allclose(st.a_w, a_fd, atol=1e-4)
        assert np.allclose(st.omega_i, omega_fd, atol=1e-6)

def test_stationary_imu_reads_plus_1g_upward() -> None:
    ctrl_p = np.zeros((6, 3), dtype=np.float64)
    ctrl_R = np.repeat(np.eye(3)[None, :, :], 6, axis=0)
    traj = SE3BSplineTrajectory(ctrl_p, ctrl_R, dt=0.5)
    out = synthesize_imu(traj, ImuSpec(rate_hz=100.0), FaultConfig(imu_noise_enabled=False), master_seed=1)
    assert np.allclose(out["accel"], np.array([0.0, 0.0, 9.80665]), atol=1e-10)
    assert np.allclose(out["gyro"], 0.0, atol=1e-12)

def test_lens_distortion_roundtrip() -> None:
    x = np.linspace(-0.35, 0.35, 9)
    y = np.linspace(-0.25, 0.25, 9)
    xx, yy = np.meshgrid(x, y)
    for model, coeffs in [
        ("OPENCV", (-0.12, 0.04, 0.001, -0.0008)),
        ("OPENCV_FISHEYE", (-0.05, 0.015, -0.003, 0.0006)),
    ]:
        xd, yd = distort_normalized(xx, yy, model, coeffs)
        xu, yu = undistort_normalized(xd, yd, model, coeffs)
        assert np.allclose(xu, xx, atol=1e-7)
        assert np.allclose(yu, yy, atol=1e-7)

def test_umeyama_sim3_and_chamfer_recovery() -> None:
    rng = np.random.default_rng(123)
    P = rng.normal(size=(50, 3))
    R_true = so3_exp(np.array([0.4, -0.7, 0.25]))
    t_true = np.array([0.12, -0.34, 0.56])
    s_true = 1.18
    Q = s_true * (P @ R_true.T) + t_true[None, :]

    s_hat, R_hat, t_hat = umeyama_align(P, Q, with_scale=True)
    assert np.isclose(s_hat, s_true, atol=1e-10)
    assert np.allclose(R_hat, R_true, atol=1e-10)
    assert np.allclose(t_hat, t_true, atol=1e-10)

    geo = evaluate_reconstruction(Q, Q)
    assert geo["chamfer_l1_mm"] == 0.0
    assert geo["fscore_0p5mm"] == 1.0

def test_end_to_end_bit_exact_determinism(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        name="det_check",
        backend="tier1_cpu",
        master_seed=99,
        rig=RigConfig(
            name="tiny_stereo",
            cameras=(
                CameraSpec("cam0", 32, 24, 28.0, 28.0, 16.0, 12.0, fps=5.0, rolling_shutter_s=0.02),
                CameraSpec("cam1", 32, 24, 20.0, 20.0, 16.0, 12.0, t_i_c=(0.015, 0.0, 0.0), fps=5.0,
                           distortion_model="OPENCV_FISHEYE", distortion_coeffs=(-0.03, 0.01, 0.0, 0.0)),
            ),
        ),
        trajectory=TrajectoryConfig(duration_s=0.6, n_knots=8),
        scene=SceneConfig(preset="calibration_stage", n_landmarks=40),
    )

    r1 = run_experiment(cfg, tmp_path / "run1")
    r2 = run_experiment(cfg, tmp_path / "run2")

    d1, d2 = Path(r1["output_dir"]), Path(r2["output_dir"])
    for rel in ["imu0/data.csv", "gt_trajectory.tum", "colmap_gt/images.txt", "cam0/data.csv"]:
        h1 = hashlib.sha256((d1 / rel).read_bytes()).hexdigest()
        h2 = hashlib.sha256((d2 / rel).read_bytes()).hexdigest()
        assert h1 == h2, f"Non-deterministic output detected in {rel}"
