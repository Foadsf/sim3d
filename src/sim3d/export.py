"""Exports canonical EuRoC, COLMAP text model, TUM trajectory, and PLY ground-truth bundles."""

from __future__ import annotations

import csv
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from PIL import Image

from sim3d.config import CameraSpec, ExperimentConfig, config_hash
from sim3d.lighting import apply_optical_degradations
from sim3d.math_se3 import make_rng, rotmat_to_quat_wxyz, rotmat_to_quat_xyzw
from sim3d.modes import (
    compute_loop_closures,
    export_causal_slam_stream,
    export_colmap_rig_json,
    export_frame_intrinsics_gt,
)
from sim3d.renderers.base import FrameRender
from sim3d.scene import TriangleMesh, write_ply_mesh, write_ply_points
from sim3d.sensors import apply_cmos_and_optics
from sim3d.trajectory import SE3BSplineTrajectory

def _colmap_camera_line(colmap_cam_id: int, cam: CameraSpec) -> str:
    """Format one COLMAP cameras.txt entry matching COLMAP's official parameter ordering."""
    c = list(cam.distortion_coeffs)
    if cam.distortion_model == "PINHOLE":
        params = [cam.fx, cam.fy, cam.cx, cam.cy]
        model = "PINHOLE"
    elif cam.distortion_model == "OPENCV_FISHEYE":
        c = (c + [0.0] * 4)[:4]
        params = [cam.fx, cam.fy, cam.cx, cam.cy, c[0], c[1], c[2], c[3]]
        model = "OPENCV_FISHEYE"
    else:
        c = (c + [0.0] * 4)[:4]
        params = [cam.fx, cam.fy, cam.cx, cam.cy, c[0], c[1], c[2], c[3]]
        model = "OPENCV"
    p_str = " ".join(f"{p:.8f}" for p in params)
    return f"{colmap_cam_id} {model} {cam.width} {cam.height} {p_str}"

def _intrinsics_key(physical_id: str, cam: CameraSpec) -> tuple[object, ...]:
    """Hash key for a unique optical state (spec L4279-4288 item 2)."""
    return (
        physical_id,
        round(cam.fx, 4), round(cam.fy, 4), round(cam.cx, 4), round(cam.cy, 4),
        cam.distortion_model, tuple(round(float(c), 8) for c in cam.distortion_coeffs),
        cam.width, cam.height,
    )

def export_experiment(
    out_dir: Path,
    cfg: ExperimentConfig,
    mesh: TriangleMesh,
    landmarks: np.ndarray,
    landmark_rgb: np.ndarray,
    traj: SE3BSplineTrajectory,
    imu_data: dict[str, np.ndarray],
    camera_streams: dict[str, list[FrameRender]],
) -> Path:
    """Write complete self-contained experiment bundle and return manifest path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    colmap_dir = out_dir / "colmap_gt"
    colmap_dir.mkdir(exist_ok=True)

    # 1. Ground-truth mesh & sparse 3D landmarks
    write_ply_mesh(out_dir / "gt_mesh.ply", mesh)
    write_ply_points(out_dir / "gt_landmarks.ply", landmarks, landmark_rgb)

    # 2. EuRoC-style IMU stream (timestamp_ns, wx, wy, wz, ax, ay, az)
    imu_dir = out_dir / "imu0"
    imu_dir.mkdir(exist_ok=True)
    with (imu_dir / "data.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["#timestamp [ns]", "w_RS_S_x [rad s^-1]", "w_RS_S_y [rad s^-1]", "w_RS_S_z [rad s^-1]",
                    "a_RS_S_x [m s^-2]", "a_RS_S_y [m s^-2]", "a_RS_S_z [m s^-2]"])
        for t_ns, g, a in zip(imu_data["t_ns"], imu_data["gyro"], imu_data["accel"]):
            w.writerow([int(t_ns), f"{g[0]:.9f}", f"{g[1]:.9f}", f"{g[2]:.9f}",
                        f"{a[0]:.9f}", f"{a[1]:.9f}", f"{a[2]:.9f}"])

    # 3. Ground-truth body trajectory in TUM format (timestamp_s tx ty tz qx qy qz qw)
    tum_lines = ["# timestamp tx ty tz qx qy qz qw"]
    for t_ns in imu_data["t_ns"]:
        t_s = float(t_ns) * 1e-9
        st = traj.evaluate(t_s)
        qx, qy, qz, qw = rotmat_to_quat_xyzw(st.R_wi)
        tum_lines.append(
            f"{t_s:.9f} {st.p_w[0]:.8f} {st.p_w[1]:.8f} {st.p_w[2]:.8f} "
            f"{qx:.8f} {qy:.8f} {qz:.8f} {qw:.8f}"
        )
    (out_dir / "gt_trajectory.tum").write_text("\n".join(tum_lines) + "\n", encoding="utf-8")

    # 4. Multi-camera image streams + depth + COLMAP text model
    colmap_cam_lines = ["# Camera list with one line of data per camera:",
                        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    colmap_img_lines = ["# Image list with two lines of data per image:",
                        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
                        "#   POINTS2D[] as (X, Y, POINT3D_ID)"]
    tracks: dict[int, list[tuple[int, int]]] = {i + 1: [] for i in range(len(landmarks))}

    rig_by_id = {c.cam_id: c for c in cfg.rig.cameras}
    ordered_ids = [c.cam_id for c in cfg.rig.cameras if c.cam_id in camera_streams]
    ordered_ids += [sid for sid in camera_streams if sid not in rig_by_id]
    # Locked optics: pre-register each physical camera so COLMAP CAMERA_ID follows rig order.
    colmap_ids: dict[tuple[object, ...], int] = {}

    def _register(physical_id: str, cam_eff: CameraSpec) -> int:
        key = _intrinsics_key(physical_id, cam_eff)
        if key not in colmap_ids:
            colmap_ids[key] = len(colmap_ids) + 1
            colmap_cam_lines.append(_colmap_camera_line(colmap_ids[key], cam_eff))
        return colmap_ids[key]

    for sid in ordered_ids:
        if sid in rig_by_id and not any(fr.intrinsics is not None for fr in camera_streams[sid]):
            _register(sid, rig_by_id[sid])

    lighting = cfg.lighting
    optics_rows: list[dict[str, object]] = []
    optics_meta: dict[tuple[str, int], dict[str, object]] = {}
    image_names: list[str] = []
    image_id = 1
    total_obs = 0
    for sid in ordered_ids:
        stream_cam = rig_by_id.get(sid, cfg.rig.cameras[0])
        cam_dir = out_dir / sid
        img_dir = cam_dir / "data"
        dep_dir = cam_dir / "depth"
        img_dir.mkdir(parents=True, exist_ok=True)
        dep_dir.mkdir(parents=True, exist_ok=True)

        csv_rows = [["#timestamp [ns]", "filename", "t_true_start [s]"]]
        for fr in camera_streams[sid]:
            fname = f"{fr.t_stamp_ns}.png"
            csv_rows.append([str(fr.t_stamp_ns), fname, f"{fr.t_true_s:.9f}"])

            cam_eff = fr.intrinsics if fr.intrinsics is not None else stream_cam
            physical_id = cam_eff.cam_id if fr.intrinsics is not None else sid
            colmap_cam_id = _register(physical_id, cam_eff)

            if fr.rgb_linear is not None:
                rgb_lin = fr.rgb_linear
                cam_sensor = cam_eff
                if lighting is not None and fr.exposure_s is not None:
                    # AE exposure + aperture scaling, vignetting/veiling glare, then AE ISO into the CMOS model
                    rgb_lin = rgb_lin * (fr.aperture_factor * (fr.exposure_s / 0.008))
                    rgb_lin = apply_optical_degradations(
                        rgb_lin, cam_eff.fx, cam_eff.fy, cam_eff.cx, cam_eff.cy, lighting
                    )
                    cam_sensor = replace(cam_eff, iso_gain=cam_eff.iso_gain * fr.iso_gain)
                sensor_img = apply_cmos_and_optics(
                    rgb_lin,
                    cam_sensor,
                    cfg.faults,
                    cfg.master_seed,
                    fr.frame_idx,
                    apply_distortion_warp=not fr.already_distorted,
                )
                Image.fromarray(sensor_img).save(img_dir / fname)

            if fr.depth_m is not None:
                # 16-bit PNG depth in tenths of a millimeter (0.1 mm resolution up to 6.55 m)
                d_u16 = np.clip(np.round(fr.depth_m * 10000.0), 0, 65535).astype(np.uint16)
                Image.fromarray(d_u16).save(dep_dir / fname)

            # COLMAP world-to-camera extrinsics: X_C = R_CW * X_W + t_CW
            R_cw = fr.R_wc_mid.T
            t_cw = -R_cw @ fr.p_wc_mid
            qw, qx, qy, qz = rotmat_to_quat_wxyz(R_cw)
            rel_name = f"{sid}/data/{fname}"
            image_names.append(rel_name)
            colmap_img_lines.append(
                f"{image_id} {qw:.9f} {qx:.9f} {qy:.9f} {qz:.9f} "
                f"{t_cw[0]:.9f} {t_cw[1]:.9f} {t_cw[2]:.9f} {colmap_cam_id} {rel_name}"
            )
            pts2d_tokens = []
            for pt2d_idx, (u, v, lm_idx) in enumerate(fr.observations_2d):
                p3d_id = lm_idx + 1
                pts2d_tokens.append(f"{u:.4f} {v:.4f} {p3d_id}")
                tracks[p3d_id].append((image_id, pt2d_idx))
                total_obs += 1
            colmap_img_lines.append(" ".join(pts2d_tokens))

            if fr.optics is not None:
                o = fr.optics
                row = {
                    "image_id": image_id,
                    "cam_id": sid,
                    "physical_cam_id": o.physical_cam_id,
                    "frame_idx": fr.frame_idx,
                    "t_stamp_ns": fr.t_stamp_ns,
                    "logical_zoom": f"{o.logical_zoom:.6f}",
                    "optical_zoom": f"{o.optical_zoom:.6f}",
                    "digital_zoom": f"{o.digital_zoom:.6f}",
                    "focus_distance_m": f"{o.focus_distance_m:.6f}",
                    "fx": f"{cam_eff.fx:.6f}",
                    "fy": f"{cam_eff.fy:.6f}",
                    "cx": f"{cam_eff.cx:.6f}",
                    "cy": f"{cam_eff.cy:.6f}",
                    "distortion_model": cam_eff.distortion_model,
                    "distortion_coeffs": " ".join(f"{c:.8f}" for c in cam_eff.distortion_coeffs),
                }
                optics_rows.append(row)
                optics_meta[(sid, fr.frame_idx)] = {
                    k: row[k] for k in ("physical_cam_id", "logical_zoom", "optical_zoom", "digital_zoom",
                                        "focus_distance_m", "fx", "fy", "cx", "cy")
                } | {"colmap_camera_id": colmap_cam_id}
            image_id += 1

        with (cam_dir / "data.csv").open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(csv_rows)

    # COLMAP points3D.txt
    colmap_p3d_lines = ["# 3D point list with one line of data per point:",
                        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)"]
    for lm_idx, (pt, rgb) in enumerate(zip(landmarks, landmark_rgb)):
        p3d_id = lm_idx + 1
        c255 = np.clip(np.round(rgb * 255.0), 0, 255).astype(int)
        trk = " ".join(f"{iid} {kidx}" for iid, kidx in tracks[p3d_id])
        colmap_p3d_lines.append(
            f"{p3d_id} {pt[0]:.8f} {pt[1]:.8f} {pt[2]:.8f} {c255[0]} {c255[1]} {c255[2]} 0.0 {trk}"
        )

    (colmap_dir / "cameras.txt").write_text("\n".join(colmap_cam_lines) + "\n", encoding="utf-8")
    (colmap_dir / "images.txt").write_text("\n".join(colmap_img_lines) + "\n", encoding="utf-8")
    (colmap_dir / "points3D.txt").write_text("\n".join(colmap_p3d_lines) + "\n", encoding="utf-8")

    artifacts: dict[str, object] = {}

    # 4b. Modality extras ------------------------------------------------------------------
    if optics_rows:
        export_frame_intrinsics_gt(out_dir / "frame_intrinsics_gt.csv", optics_rows)
        artifacts["frame_intrinsics_gt"] = "frame_intrinsics_gt.csv"
    elif len(cfg.rig.cameras) > 1:
        export_colmap_rig_json(colmap_dir / "rig_config.json", cfg.rig)
        artifacts["colmap_rig_config"] = "colmap_gt/rig_config.json"

    if cfg.shuffle_images:
        perm = make_rng(cfg.master_seed, "unordered_image_list").permutation(len(image_names))
        (colmap_dir / "unordered_image_list.txt").write_text(
            "\n".join(image_names[int(i)] for i in perm) + "\n", encoding="utf-8"
        )
        artifacts["unordered_image_list"] = "colmap_gt/unordered_image_list.txt"

    if cfg.slam_stream is not None:
        first = camera_streams[ordered_ids[0]]
        loops = compute_loop_closures(first)
        (out_dir / "gt_loop_closures.json").write_text(json.dumps(loops, indent=2) + "\n", encoding="utf-8")
        stats = export_causal_slam_stream(
            out_dir / "slam_stream.jsonl", imu_data, camera_streams, cfg.slam_stream, cfg.master_seed,
            frame_optics_meta=optics_meta or None,
        )
        artifacts["slam_stream"] = {"file": "slam_stream.jsonl", **stats}
        artifacts["gt_loop_closures"] = {"file": "gt_loop_closures.json", "n_loops": len(loops)}

    # 5. Experiment manifest
    manifest = {
        "schema_version": "1.0",
        "config_hash": config_hash(cfg),
        "platform": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "summary": {
            "n_cameras": len(cfg.rig.cameras),
            "n_imu_samples": int(len(imu_data["t_ns"])),
            "n_images_total": image_id - 1,
            "n_landmarks": int(len(landmarks)),
            "n_2d_observations": total_obs,
            "n_colmap_cameras": len(colmap_ids),
        },
        "artifacts": artifacts,
        "config": asdict(cfg),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path
