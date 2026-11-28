"""Multi-modality scene presets, SLAM loop-closure trajectories, causal packet bus,
and COLMAP multi-camera rig / variable-intrinsics exporters."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from sim3d.config import RigConfig, TrajectoryConfig
from sim3d.math_se3 import look_at_opencv, make_rng, rotmat_to_quat_wxyz, so3_exp, so3_log
from sim3d.renderers.base import FrameRender
from sim3d.scene import TriangleMesh, _make_box, _make_octa_prism, merge_meshes
from sim3d.trajectory import SE3BSplineTrajectory, make_tremor_model
from sim3d.tremor import TremorSpec

@dataclass(frozen=True)
class SlamStreamFaults:
    imu_jitter_std_s: float = 0.0003
    cam_delivery_latency_s: float = 0.012
    cam_jitter_std_s: float = 0.0015
    frame_drop_prob: float = 0.0
    # Optional (t_start_s, t_end_s) tracking-blackout window to test SLAM relocalization
    blackout_window_s: tuple[float, float] | None = None

def build_indoor_loop_room(master_seed: int, n_landmarks: int = 1800) -> tuple[TriangleMesh, np.ndarray, np.ndarray]:
    """Build a 4.5m x 4.0m room with central pillar, benches, and wall features for SLAM loop closure."""
    parts = [
        # Floor & outer perimeter walls (inward-facing thickness)
        _make_box((0.0, 0.0, -0.05), (4.6, 4.2, 0.10), (0.58, 0.56, 0.52), 0.88),
        _make_box((0.0, 2.05, 1.25), (4.6, 0.10, 2.50), (0.82, 0.80, 0.76), 0.90),
        _make_box((0.0, -2.05, 1.25), (4.6, 0.10, 2.50), (0.78, 0.80, 0.82), 0.90),
        _make_box((2.25, 0.0, 1.25), (0.10, 4.2, 2.50), (0.80, 0.76, 0.72), 0.90),
        _make_box((-2.25, 0.0, 1.25), (0.10, 4.2, 2.50), (0.76, 0.78, 0.74), 0.90),
        # Central structural pillar creating occlusion & distinct loop-closure loop
        _make_box((0.0, 0.0, 1.25), (0.75, 0.75, 2.50), (0.68, 0.36, 0.28), 0.65),
        # Asymmetric furniture & landmarks so place recognition is unambiguous
        _make_box((-1.55, 1.25, 0.42), (0.85, 0.55, 0.84), (0.28, 0.48, 0.66), 0.50),
        _make_box((1.45, -1.20, 0.50), (0.90, 0.60, 1.00), (0.34, 0.60, 0.38), 0.55),
        _make_octa_prism((1.35, 1.15, 0.0), 0.28, 1.15, 10, (0.78, 0.66, 0.26), 0.35),
        _make_box((-1.40, -1.35, 0.65), (0.55, 0.55, 1.30), (0.62, 0.44, 0.72), 0.45),
        # Tabletop calibration artifacts on benches
        _make_box((-1.50, 1.20, 0.94), (0.22, 0.18, 0.20), (0.86, 0.28, 0.22), 0.30),
        _make_box((1.40, -1.15, 1.12), (0.24, 0.20, 0.24), (0.75, 0.78, 0.82), 0.18),
    ]
    mesh = merge_meshes(parts)
    rng = make_rng(master_seed, "indoor_loop_room_landmarks")
    landmarks, lm_rgb = mesh.sample_surface_points(n_landmarks, rng)
    return mesh, landmarks, lm_rgb

def build_modality_trajectory(
    cfg: TrajectoryConfig,
    tremor: TremorSpec | None = None,
    master_seed: int = 0,
) -> SE3BSplineTrajectory:
    """Build trajectories tailored for SLAM loop closure or monocular SfM edge cases."""
    n = max(12, int(cfg.n_knots))
    s = np.linspace(0.0, 1.0, n)
    ctrl_p = np.zeros((n, 3), dtype=np.float64)
    ctrl_R = np.zeros((n, 3, 3), dtype=np.float64)

    if cfg.pattern == "loop_room_walk":
        # 1.6 laps around central pillar at human chest/eye height -> guaranteed loop closures
        theta = 3.2 * np.pi * s
        rx = max(1.15, cfg.radius_m)
        ry = max(1.05, cfg.radius_m * 0.92)
        ctrl_p[:, 0] = rx * np.cos(theta) + 0.12 * np.sin(2.0 * theta)
        ctrl_p[:, 1] = ry * np.sin(theta)
        ctrl_p[:, 2] = 1.25 + 0.12 * np.sin(4.0 * np.pi * s)
        for k in range(n):
            # Look forward-inward along hallway tangent with gentle scanning yaw
            t_next = theta[k] + 0.35
            look_pt = np.array([0.55 * rx * np.cos(t_next), 0.55 * ry * np.sin(t_next), 1.05])
            ctrl_R[k] = look_at_opencv(ctrl_p[k], look_pt)

    elif cfg.pattern == "mono_degenerate_then_orbit":
        # First 30% is near-pure rotation (zero baseline -> tests SfM initialization robustness)
        target = np.asarray(cfg.target_xyz, dtype=np.float64)
        split = max(4, int(round(0.30 * n)))
        p_init = np.array([target[0] + cfg.radius_m, target[1], 0.5 * (cfg.z_min_m + cfg.z_max_m)])
        for k in range(n):
            if k < split:
                u = k / max(split - 1, 1)
                ctrl_p[k] = p_init
                yaw_sweep = 0.25 * np.sin(np.pi * u)
                R_base = look_at_opencv(p_init, target)
                ctrl_R[k] = R_base @ so3_exp(np.array([0.0, yaw_sweep, 0.0]))
            else:
                u = (k - split) / max(n - split - 1, 1)
                ang = 1.5 * np.pi * u
                ctrl_p[k, 0] = target[0] + cfg.radius_m * np.cos(ang)
                ctrl_p[k, 1] = target[1] + cfg.radius_m * np.sin(ang)
                ctrl_p[k, 2] = cfg.z_min_m + (cfg.z_max_m - cfg.z_min_m) * (0.5 + 0.5 * np.sin(2.0 * np.pi * u))
                ctrl_R[k] = look_at_opencv(ctrl_p[k], target)
    else:
        raise ValueError(f"Unsupported modality trajectory pattern: {cfg.pattern}")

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

def compute_loop_closures(
    frames: list[FrameRender],
    min_time_gap_s: float = 3.0,
    min_shared_landmarks: int = 25,
    max_dist_m: float = 1.2,
    max_angle_deg: float = 45.0,
) -> list[dict[str, object]]:
    """Derive exact ground-truth SLAM loop-closure pairs from landmark covisibility and pose."""
    lm_sets = [{lm_id for _, _, lm_id in f.observations_2d} for f in frames]
    loops: list[dict[str, object]] = []

    for i in range(len(frames)):
        fi = frames[i]
        for j in range(i + 1, len(frames)):
            fj = frames[j]
            if (fj.t_true_s - fi.t_true_s) < min_time_gap_s:
                continue
            shared = len(lm_sets[i].intersection(lm_sets[j]))
            if shared < min_shared_landmarks:
                continue
            dist = float(np.linalg.norm(fj.p_wc_mid - fi.p_wc_mid))
            ang_deg = float(np.degrees(np.linalg.norm(so3_log(fi.R_wc_mid.T @ fj.R_wc_mid))))
            if dist <= max_dist_m and ang_deg <= max_angle_deg:
                R_ij = fi.R_wc_mid.T @ fj.R_wc_mid
                t_ij = fi.R_wc_mid.T @ (fj.p_wc_mid - fi.p_wc_mid)
                loops.append(
                    {
                        "query_frame_idx": fj.frame_idx,
                        "match_frame_idx": fi.frame_idx,
                        "query_t_ns": fj.t_stamp_ns,
                        "match_t_ns": fi.t_stamp_ns,
                        "shared_landmarks": shared,
                        "dist_m": round(dist, 5),
                        "angle_deg": round(ang_deg, 3),
                        "rel_quat_wxyz": [round(float(x), 7) for x in rotmat_to_quat_wxyz(R_ij)],
                        "rel_trans_m": [round(float(x), 6) for x in t_ij],
                    }
                )
    return loops

def compute_triangulation_stats(
    frames: list[FrameRender],
    landmarks: np.ndarray,
) -> dict[str, object]:
    """Compute per-landmark maximum triangulation parallax angle (critical for mono SfM)."""
    obs_by_lm: dict[int, list[np.ndarray]] = {}
    for fr in frames:
        for _, _, lm_id in fr.observations_2d:
            obs_by_lm.setdefault(lm_id, []).append(fr.p_wc_mid)

    max_angles_deg = []
    for lm_id, cam_centers in obs_by_lm.items():
        if len(cam_centers) < 2:
            continue
        X = landmarks[lm_id]
        rays = np.asarray([c - X for c in cam_centers], dtype=np.float64)
        rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
        dots = np.clip(rays @ rays.T, -1.0, 1.0)
        min_cos = float(np.min(dots))
        max_angles_deg.append(float(np.degrees(np.arccos(min_cos))))

    arr = np.asarray(max_angles_deg, dtype=np.float64)
    return {
        "n_multi_view_landmarks": int(len(arr)),
        "median_parallax_deg": float(np.median(arr)) if len(arr) else 0.0,
        "pct_above_2deg": float(np.mean(arr >= 2.0) * 100.0) if len(arr) else 0.0,
        "pct_above_5deg": float(np.mean(arr >= 5.0) * 100.0) if len(arr) else 0.0,
    }

def export_colmap_rig_json(out_path: Path, rig: RigConfig) -> None:
    """Write COLMAP-compatible multi-camera rig_config.json with exact cam_from_rig extrinsics."""
    if not rig.cameras:
        return
    ref = rig.cameras[0]
    R_i_ref = so3_exp(np.asarray(ref.rotvec_i_c, dtype=np.float64))
    t_i_ref = np.asarray(ref.t_i_c, dtype=np.float64)

    cam_entries = []
    for idx, cam in enumerate(rig.cameras):
        if idx == 0:
            cam_entries.append({"image_prefix": f"{cam.cam_id}/data/", "ref_sensor": True})
            continue
        R_i_c = so3_exp(np.asarray(cam.rotvec_i_c, dtype=np.float64))
        t_i_c = np.asarray(cam.t_i_c, dtype=np.float64)
        # X_c = R_c_from_ref * X_ref + t_c_from_ref
        R_c_from_ref = R_i_c.T @ R_i_ref
        t_c_from_ref = R_i_c.T @ (t_i_ref - t_i_c)
        cam_entries.append(
            {
                "image_prefix": f"{cam.cam_id}/data/",
                "cam_from_rig_rotation": [float(x) for x in rotmat_to_quat_wxyz(R_c_from_ref)],
                "cam_from_rig_translation": [float(x) for x in t_c_from_ref],
            }
        )
    out_path.write_text(json.dumps([{"cameras": cam_entries}], indent=2) + "\n", encoding="utf-8")

def export_causal_slam_stream(
    out_path: Path,
    imu_data: dict[str, np.ndarray],
    camera_streams: dict[str, list[FrameRender]],
    faults: SlamStreamFaults,
    master_seed: int,
    frame_optics_meta: dict[tuple[str, int], dict[str, object]] | None = None,
) -> dict[str, int]:
    """Emit strictly time-ordered JSONL sensor packet stream for real-time SLAM replay."""
    rng = make_rng(master_seed, "causal_slam_stream")
    packets: list[tuple[int, dict[str, object]]] = []
    dropped_frames = 0

    for t_ns, g, a in zip(imu_data["t_ns"], imu_data["gyro"], imu_data["accel"]):
        jit_ns = int(round(rng.normal(0.0, faults.imu_jitter_std_s) * 1e9)) if faults.imu_jitter_std_s > 0 else 0
        arr_ns = max(int(t_ns), int(t_ns) + jit_ns)
        packets.append(
            (
                arr_ns,
                {
                    "type": "imu",
                    "t_stamp_ns": int(t_ns),
                    "t_arrival_ns": arr_ns,
                    "gyro": [round(float(x), 8) for x in g],
                    "accel": [round(float(x), 8) for x in a],
                },
            )
        )

    for cam_id, frames in camera_streams.items():
        for fr in frames:
            if faults.blackout_window_s is not None:
                b0, b1 = faults.blackout_window_s
                if b0 <= fr.t_true_s <= b1:
                    dropped_frames += 1
                    continue
            if faults.frame_drop_prob > 0.0 and rng.random() < faults.frame_drop_prob:
                dropped_frames += 1
                continue
            lat_ns = int(round((faults.cam_delivery_latency_s + rng.normal(0.0, faults.cam_jitter_std_s)) * 1e9))
            arr_ns = max(fr.t_stamp_ns, fr.t_stamp_ns + max(0, lat_ns))
            pkt: dict[str, object] = {
                "type": "frame",
                "cam_id": cam_id,
                "frame_idx": fr.frame_idx,
                "t_stamp_ns": fr.t_stamp_ns,
                "t_arrival_ns": arr_ns,
                "image_relpath": f"{cam_id}/data/{fr.t_stamp_ns}.png",
            }
            if frame_optics_meta and (cam_id, fr.frame_idx) in frame_optics_meta:
                pkt["optics"] = frame_optics_meta[(cam_id, fr.frame_idx)]
            packets.append((arr_ns, pkt))

    packets.sort(key=lambda item: (item[0], 0 if item[1]["type"] == "imu" else 1))
    with out_path.open("w", encoding="utf-8") as fh:
        for _, pkt in packets:
            fh.write(json.dumps(pkt, separators=(",", ":")) + "\n")

    return {"n_packets": len(packets), "dropped_frames": dropped_frames}

def export_frame_intrinsics_gt(
    out_csv: Path,
    records: list[dict[str, object]],
) -> None:
    """Write exact per-frame zoom, focus breathing, and physical lens ID ground truth."""
    fields = [
        "image_id", "cam_id", "physical_cam_id", "frame_idx", "t_stamp_ns",
        "logical_zoom", "optical_zoom", "digital_zoom", "focus_distance_m",
        "fx", "fy", "cx", "cy", "distortion_model", "distortion_coeffs",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(records)
