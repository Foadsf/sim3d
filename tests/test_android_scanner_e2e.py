"""End-to-end closed-loop proof: Android dual-camera virtual scan -> blind 3D scanner -> oracle."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sim3d.android_profile import parse_dumpsys_camera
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
from sim3d.eval_oracle import (
    evaluate_reconstruction,
    evaluate_trajectory,
    load_ply_vertices,
    load_tum_trajectory,
    umeyama_align,
)
from sim3d.scanner_sut import run_blind_android_scanner
from sim3d.scene import build_scene

def test_adb_dumpsys_parser_detects_logical_multicam() -> None:
    sample_dump = """
Camera 20 static information:
  android.logicalMultiCamera.physicalIds (200000): byte[4]
    [0 2]
Camera 0 static information:
  android.sensor.info.pixelArraySize (100000): int32[2]
    [4032 3024]
  android.lens.intrinsicCalibration (100001): float[5]
    [3080.0 3080.0 2016.0 1512.0 0.0]
  android.lens.distortion (100002): float[5]
    [-0.06 0.02 0.0 0.0002 -0.0001]
  android.lens.poseTranslation (100003): float[3]
    [0.0 0.0 0.0]
Camera 2 static information:
  android.sensor.info.pixelArraySize (100000): int32[2]
    [4608 3456]
  android.lens.intrinsicCalibration (100001): float[5]
    [1760.0 1760.0 2304.0 1728.0 0.0]
  android.lens.poseTranslation (100003): float[3]
    [0.0 0.013 0.0]
"""
    parsed = parse_dumpsys_camera(sample_dump, target_width=160, target_height=120)
    assert parsed["logical_groups"]["20"] == ["0", "2"]
    assert parsed["cameras"]["0"]["distortion_model"] == "OPENCV"
    assert parsed["cameras"]["2"]["distortion_model"] == "OPENCV_FISHEYE"
    assert np.isclose(parsed["cameras"]["2"]["t_i_c"][1], 0.013, atol=1e-6)

def test_android_dual_camera_closed_loop_3d_scan(tmp_path: Path) -> None:
    # 1. Configure dual-camera Android rig (wide OPENCV + ultrawide OPENCV_FISHEYE, 18 mm baseline)
    cfg = ExperimentConfig(
        name="android_closed_loop_proof",
        backend="tier1_cpu",
        master_seed=20261128,
        rig=RigConfig(
            name="galaxy_dual_logical20",
            imu=ImuSpec(rate_hz=400.0),
            cameras=(
                CameraSpec(
                    "phys_0_wide", 128, 96, 105.0, 105.0, 64.0, 48.0,
                    distortion_model="OPENCV",
                    distortion_coeffs=(-0.05, 0.02, 0.0, 0.0),
                    t_i_c=(0.0, 0.0, 0.0),
                    fps=10.0,
                    rolling_shutter_s=0.008,
                ),
                CameraSpec(
                    "phys_2_ultrawide", 128, 96, 68.0, 68.0, 64.0, 48.0,
                    distortion_model="OPENCV_FISHEYE",
                    distortion_coeffs=(-0.03, 0.01, 0.0, 0.0),
                    t_i_c=(0.018, 0.0, 0.0),
                    fps=10.0,
                    rolling_shutter_s=0.008,
                ),
            ),
        ),
        trajectory=TrajectoryConfig(
            pattern="helical_orbit",
            duration_s=1.0,
            radius_m=0.40,
            z_min_m=0.18,
            z_max_m=0.28,
            target_xyz=(0.0, 0.0, 0.06),
            n_knots=10,
            tremor_pos_amp_m=0.0008,
            tremor_rot_amp_rad=0.0018,
        ),
        scene=SceneConfig(preset="calibration_stage", n_landmarks=300),
        faults=FaultConfig(rolling_shutter_scale=1.0, cmos_noise_enabled=True, imu_noise_enabled=True),
    )

    # 2. Generate synthetic noisy camera frames + IMU stream
    sim_out = run_experiment(cfg, tmp_path / "sim")
    dataset_dir = Path(str(sim_out["output_dir"]))

    # 3. Run blind visual-inertial stereo 3D scanner (zero ground-truth access)
    scan_dir = tmp_path / "scanner_out"
    scan_res = run_blind_android_scanner(dataset_dir, scan_dir, dense_stride=3, dense_keyframe_step=2)
    assert int(scan_res["n_reconstructed_points"]) >= 400

    # 4. Score estimated trajectory against ground truth via SE(3) & Sim(3) Umeyama oracle
    traj_metrics = evaluate_trajectory(Path(str(scan_res["est_trajectory"])), dataset_dir / "gt_trajectory.tum")
    assert traj_metrics["ate_se3_rmse_mm"] < 15.0, f"SE(3) ATE too high: {traj_metrics}"
    assert traj_metrics["scale_error_pct"] < 5.0, f"Metric stereo scale drift too high: {traj_metrics}"

    # 5. Transform reconstructed cloud into world frame using rigid SE(3) gauge alignment and check accuracy
    t_est, p_est, _ = load_tum_trajectory(Path(str(scan_res["est_trajectory"])))
    t_gt, p_gt, _ = load_tum_trajectory(dataset_dir / "gt_trajectory.tum")
    idx = np.clip(np.searchsorted(t_gt, t_est), 0, len(t_gt) - 1)
    _, R_se3, t_se3 = umeyama_align(p_est, p_gt[idx], with_scale=False)

    est_pts = (load_ply_vertices(Path(str(scan_res["est_reconstruction"]))) @ R_se3.T) + t_se3[None, :]
    mesh, _, _ = build_scene(cfg.scene, cfg.master_seed)
    gt_dense, _ = mesh.sample_surface_points(8000, np.random.default_rng(0))

    geo_metrics = evaluate_reconstruction(est_pts, gt_dense, thresholds_mm=(2.0, 5.0, 10.0))
    assert geo_metrics["accuracy_mean_mm"] < 12.0, f"3D surface accuracy too high: {geo_metrics}"
    assert geo_metrics["fscore_10p0mm"] > 0.65, f"3D F-score too low: {geo_metrics}"
