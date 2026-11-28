"""Verification suite covering optical zoom, focus breathing, SLAM loop closures,
causal packet ordering, and COLMAP multi-camera rig geometry."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sim3d.config import CameraSpec, RigConfig, TrajectoryConfig
from sim3d.math_se3 import quat_wxyz_to_rotmat, so3_exp
from sim3d.modes import (
    SlamStreamFaults,
    build_indoor_loop_room,
    build_modality_trajectory,
    compute_loop_closures,
    export_causal_slam_stream,
    export_colmap_rig_json,
)
from sim3d.optics_zoom import DynamicOpticsController, FocusSpec, ZoomSchedule, apply_thin_lens_dof_blur
from sim3d.renderers.tier0_landmarks import Tier0LandmarkRenderer
from sim3d.config import ExperimentConfig, SceneConfig
from sim3d.sensors import synthesize_imu
from sim3d.trajectory import OisOscillator

def test_focus_breathing_and_logical_zoom_handoff() -> None:
    cams = (
        CameraSpec("uw", 320, 240, 130.0, 130.0, 160.0, 120.0, t_i_c=(0.0, 0.013, 0.0)),
        CameraSpec("wide", 320, 240, 240.0, 240.0, 160.0, 120.0, t_i_c=(0.0, 0.0, 0.0)),
        CameraSpec("tele", 320, 240, 500.0, 500.0, 160.0, 120.0, t_i_c=(0.0, -0.014, 0.0)),
    )
    zoom = ZoomSchedule(
        mode="logical_handoff",
        z_min=0.6,
        z_max=2.6,
        handoff_table=((0.5, "uw", 0.6), (1.0, "wide", 1.0), (2.0, "tele", 2.0)),
    )
    focus = FocusSpec(mode="fixed", fixed_distance_m=0.30, breathing_factor=1.0, pixel_pitch_m=1.4e-6)
    ctrl = DynamicOpticsController(cams, zoom, focus)

    # At u=0.0 -> z=0.6 (ultrawide); at u=0.25 -> z=1.6 (wide + 1.6x digital crop); at u=0.5 -> z=2.6 (tele)
    s0 = ctrl.step(0.0, 4.0, 0.30)
    s1 = ctrl.step(1.0, 4.0, 0.30)
    s2 = ctrl.step(2.0, 4.0, 0.30)
    assert s0.physical_cam_id == "uw"
    assert s1.physical_cam_id == "wide" and np.isclose(s1.digital_zoom, 1.6, atol=1e-6)
    assert s2.physical_cam_id == "tele"
    # Digital crop reduces photon efficiency as 1 / z_dig^2
    assert np.isclose(s1.photon_efficiency, 1.0 / (1.6 ** 2), atol=1e-9)
    # Focus breathing strictly increases effective focal length above infinity focus
    assert s0.active_cam.fx > 130.0

    # Verify depth-layered DoF blur preserves in-focus region and blurs far background
    rgb = np.zeros((40, 40, 3), dtype=np.float64)
    rgb[:, 20:, :] = 1.0
    depth = np.full((40, 40), 0.30, dtype=np.float32)
    depth[20:, :] = 3.0  # Strongly out of focus
    blurred = apply_thin_lens_dof_blur(rgb, depth, s2, focus)
    # Sharp edge at focus plane (row 5), softened edge in out-of-focus band (row 35)
    assert abs(blurred[5, 20, 0] - blurred[5, 19, 0]) > abs(blurred[35, 20, 0] - blurred[35, 19, 0])

def test_slam_loop_closure_and_causal_stream_ordering(tmp_path: Path) -> None:
    mesh, landmarks, _ = build_indoor_loop_room(master_seed=11, n_landmarks=600)
    traj = build_modality_trajectory(TrajectoryConfig(pattern="loop_room_walk", duration_s=10.0, radius_m=1.3, n_knots=32))
    cam = CameraSpec("cam0", 320, 240, 220.0, 220.0, 160.0, 120.0, fps=5.0, rolling_shutter_s=0.0)
    cfg = ExperimentConfig(
        name="slam_test",
        backend="tier0_landmarks",
        rig=RigConfig("mono_slam", (cam,)),
        scene=SceneConfig("indoor_loop_room", n_landmarks=600),
    )
    renderer = Tier0LandmarkRenderer(cfg, mesh, landmarks, traj)
    ts = np.arange(0.0, 9.8, 0.2)
    frames = renderer.render_camera_stream(cam, ts, OisOscillator(cam.ois))

    loops = compute_loop_closures(frames, min_time_gap_s=3.0, min_shared_landmarks=10, max_dist_m=1.5)
    assert len(loops) > 0, "Expected verified spatial loop closures on 1.6-lap room trajectory"

    imu_data = synthesize_imu(traj, cfg.rig.imu, cfg.faults, master_seed=11)
    stream_path = tmp_path / "stream_packets.jsonl"
    stats = export_causal_slam_stream(
        stream_path,
        imu_data,
        {"cam0": frames},
        SlamStreamFaults(blackout_window_s=(4.0, 5.0)),
        master_seed=11,
    )
    assert stats["dropped_frames"] >= 4
    arrivals = [json.loads(line)["t_arrival_ns"] for line in stream_path.read_text(encoding="utf-8").splitlines()]
    assert arrivals == sorted(arrivals), "Causal SLAM packet stream must be monotonically ordered"

def test_colmap_rig_extrinsics_roundtrip(tmp_path: Path) -> None:
    c0 = CameraSpec("cam0", 160, 120, 120.0, 120.0, 80.0, 60.0, t_i_c=(0.01, 0.02, 0.0), rotvec_i_c=(0.0, 0.0, 0.0))
    c1 = CameraSpec("cam1", 160, 120, 80.0, 80.0, 80.0, 60.0, t_i_c=(0.025, 0.02, 0.0), rotvec_i_c=(0.0, 0.05, 0.0))
    rig_path = tmp_path / "rig_config.json"
    export_colmap_rig_json(rig_path, RigConfig("stereo", (c0, c1)))
    data = json.loads(rig_path.read_text(encoding="utf-8"))[0]["cameras"]

    R_c1_from_c0 = quat_wxyz_to_rotmat(np.asarray(data[1]["cam_from_rig_rotation"]))
    t_c1_from_c0 = np.asarray(data[1]["cam_from_rig_translation"])

    # Verify a point in cam0 maps to identical IMU coordinates through cam1
    X_c0 = np.array([0.1, -0.05, 0.8])
    X_c1 = R_c1_from_c0 @ X_c0 + t_c1_from_c0
    X_i_via_c0 = so3_exp(np.asarray(c0.rotvec_i_c)) @ X_c0 + np.asarray(c0.t_i_c)
    X_i_via_c1 = so3_exp(np.asarray(c1.rotvec_i_c)) @ X_c1 + np.asarray(c1.t_i_c)
    assert np.allclose(X_i_via_c0, X_i_via_c1, atol=1e-10)
