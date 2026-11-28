"""Extract real Android Camera2 intrinsics, logical/physical camera topology,
and IMU specs via ADB dumpsys into a canonical sim3d rig YAML."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any
import numpy as np
import yaml

from sim3d.math_se3 import quat_wxyz_to_rotmat, so3_log

def _run_adb(args: list[str], serial: str | None = None) -> str:
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ADB command failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return proc.stdout

def _bracket_values(block: str, tag: str) -> str | None:
    """Return the text inside the value brackets following `tag`, skipping a `type[N]` declaration.

    dumpsys prints e.g. ``tag (100001): float[5]\\n    [3080.0 3080.0 ...]``; the first bracket pair is
    the array *length* declaration, not the values.
    """
    m = re.search(rf"{re.escape(tag)}\b", block)
    if not m:
        return None
    rest = block[m.end():]
    rest = re.sub(r"^[^\n]*?\b\w+\[\d+\]", "", rest, count=1)
    vm = re.search(r"\[([^\]]+)\]", rest)
    return vm.group(1) if vm else None

def _parse_float_array(block: str, tag: str) -> list[float] | None:
    inner = _bracket_values(block, tag)
    if inner is None:
        return None
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", inner)
    return [float(x) for x in nums]

def _parse_int_array(block: str, tag: str) -> list[int] | None:
    vals = _parse_float_array(block, tag)
    return [int(round(v)) for v in vals] if vals is not None else None

def parse_dumpsys_camera(
    text: str,
    target_width: int = 320,
    target_height: int = 240,
    fps: float = 15.0,
) -> dict[str, Any]:
    """Parse Android `dumpsys media.camera` output into physical camera specs & logical groups."""
    # Split camera static metadata sections ("Camera N static information:" or "Device N is")
    sections = re.split(r"(?m)^(?:Camera\s+(\d+)\s+static\s+information|===\s*Camera\s+(\d+))", text)
    cam_blocks: dict[str, str] = {}
    for idx in range(1, len(sections) - 1, 3):
        cid = sections[idx] or sections[idx + 1]
        if cid is not None:
            cam_blocks[cid.strip()] = sections[idx + 2]

    logical_groups: dict[str, list[str]] = {}
    cameras_parsed: dict[str, dict[str, Any]] = {}

    for cid, blk in cam_blocks.items():
        phys_inner = _bracket_values(blk, "android.logicalMultiCamera.physicalIds")
        if phys_inner is not None:
            pids = re.findall(r"\d+", phys_inner)
            if len(pids) >= 2:
                logical_groups[cid] = pids

        arr_sz = _parse_int_array(blk, "android.sensor.info.pixelArraySize")
        intr = _parse_float_array(blk, "android.lens.intrinsicCalibration")
        dist = _parse_float_array(blk, "android.lens.distortion") or _parse_float_array(
            blk, "android.lens.radialDistortion"
        )
        pose_t = _parse_float_array(blk, "android.lens.poseTranslation")
        pose_q = _parse_float_array(blk, "android.lens.poseRotation")

        raw_w = arr_sz[0] if arr_sz and len(arr_sz) >= 2 else 4032
        raw_h = arr_sz[1] if arr_sz and len(arr_sz) >= 2 else 3024
        sx = target_width / float(max(raw_w, 1))
        sy = target_height / float(max(raw_h, 1))

        if intr and len(intr) >= 4 and intr[0] > 1.0:
            fx, fy, cx, cy = intr[0] * sx, intr[1] * sy, intr[2] * sx, intr[3] * sy
        else:
            # Fallback from focalLength + physicalSize when vendor omits intrinsicCalibration
            fl = _parse_float_array(blk, "android.lens.info.availableFocalLengths") or [4.3]
            ps = _parse_float_array(blk, "android.sensor.info.physicalSize") or [5.6, 4.2]
            fx = (fl[0] / max(ps[0], 1e-3)) * target_width
            fy = (fl[0] / max(ps[1], 1e-3)) * target_height
            cx, cy = 0.5 * target_width, 0.5 * target_height

        # Android Camera2 distortion order: [k1, k2, k3, p1, p2] -> OPENCV [k1, k2, p1, p2]
        if dist and len(dist) >= 5:
            d_coeffs = [dist[0], dist[1], dist[3], dist[4]]
        elif dist and len(dist) >= 4:
            d_coeffs = [dist[0], dist[1], dist[2], dist[3]]
        else:
            d_coeffs = [0.0, 0.0, 0.0, 0.0]

        t_i_c = [pose_t[0], pose_t[1], pose_t[2]] if pose_t and len(pose_t) >= 3 else [0.0, 0.0, 0.0]
        if pose_q and len(pose_q) >= 4:
            # Android poseRotation is [x, y, z, w] -> Hamilton [w, x, y, z]
            R_ic = quat_wxyz_to_rotmat(np.array([pose_q[3], pose_q[0], pose_q[1], pose_q[2]]))
            rotvec = so3_log(R_ic).tolist()
        else:
            rotvec = [0.0, 0.0, 0.0]

        # Classify ultrawide lens by horizontal FOV > 95 deg
        hfov_deg = float(2.0 * np.degrees(np.arctan2(0.5 * target_width, max(fx, 1.0))))
        d_model = "OPENCV_FISHEYE" if hfov_deg > 95.0 else "OPENCV"

        cameras_parsed[cid] = {
            "cam_id": f"phys_{cid}",
            "width": target_width,
            "height": target_height,
            "fx": round(fx, 4),
            "fy": round(fy, 4),
            "cx": round(cx, 4),
            "cy": round(cy, 4),
            "distortion_model": d_model,
            "distortion_coeffs": [round(v, 6) for v in d_coeffs],
            "t_i_c": [round(v, 6) for v in t_i_c],
            "rotvec_i_c": [round(v, 6) for v in rotvec],
            "fps": fps,
            "rolling_shutter_s": 0.016,
            "shutter_offset_s": 0.0,
        }

    return {"logical_groups": logical_groups, "cameras": cameras_parsed}

def parse_dumpsys_imu_rate(sensor_text: str) -> float:
    """Extract maximum gyroscope sampling rate (Hz) from `dumpsys sensorservice`."""
    m = re.search(r"Gyroscope[^\n]*minDelay\s*=\s*(\d+)", sensor_text, re.IGNORECASE)
    if m and int(m.group(1)) > 0:
        return float(min(1000.0, round(1_000_000.0 / int(m.group(1)), 1)))
    return 400.0

def build_rig_from_android_device(
    out_yaml: Path,
    serial: str | None = None,
    logical_id: str | None = None,
    width: int = 160,
    height: int = 120,
    fps: float = 10.0,
    camera_dump_path: Path | None = None,
    sensor_dump_path: Path | None = None,
) -> Path:
    """Profile a connected Android device (or offline dumps) and write a sim3d experiment YAML."""
    cam_txt = (
        camera_dump_path.read_text(encoding="utf-8")
        if camera_dump_path
        else _run_adb(["shell", "dumpsys", "media.camera"], serial=serial)
    )
    sen_txt = (
        sensor_dump_path.read_text(encoding="utf-8")
        if sensor_dump_path
        else _run_adb(["shell", "dumpsys", "sensorservice"], serial=serial)
    )
    model_name = (
        "offline_android_device"
        if camera_dump_path
        else _run_adb(["shell", "getprop", "ro.product.model"], serial=serial).strip().replace(" ", "_")
    )

    parsed = parse_dumpsys_camera(cam_txt, target_width=width, target_height=height, fps=fps)
    imu_hz = parse_dumpsys_imu_rate(sen_txt)

    # Select concurrent physical cameras under logical ID if present (e.g., Galaxy Note 10 ID 20 -> [0, 2])
    selected_cams = []
    if logical_id and logical_id in parsed["logical_groups"]:
        pids = parsed["logical_groups"][logical_id]
        selected_cams = [parsed["cameras"][p] for p in pids if p in parsed["cameras"]]
    elif parsed["logical_groups"]:
        first_lid = sorted(parsed["logical_groups"].keys())[0]
        pids = parsed["logical_groups"][first_lid]
        selected_cams = [parsed["cameras"][p] for p in pids if p in parsed["cameras"]]
    elif "0" in parsed["cameras"]:
        selected_cams = [parsed["cameras"]["0"]]

    if not selected_cams:
        raise ValueError("No rear physical cameras found in dumpsys output.")

    # Ensure a physically plausible non-zero baseline if vendor left poseTranslation as zeros
    if len(selected_cams) >= 2:
        t0 = np.asarray(selected_cams[0]["t_i_c"])
        t1 = np.asarray(selected_cams[1]["t_i_c"])
        if np.linalg.norm(t1 - t0) < 1e-4:
            selected_cams[1]["t_i_c"] = [round(float(t0[0]), 6), round(float(t0[1] + 0.013), 6), round(float(t0[2]), 6)]

    doc = {
        "name": f"twin_{model_name}",
        "backend": "tier1_cpu",
        "master_seed": 20261128,
        "rig": {
            "name": model_name,
            "imu": {"rate_hz": imu_hz},
            "cameras": selected_cams,
        },
        "trajectory": {
            "pattern": "helical_orbit",
            "duration_s": 2.4,
            "radius_m": 0.42,
            "z_min_m": 0.14,
            "z_max_m": 0.32,
            "target_xyz": [0.0, 0.0, 0.06],
            "n_knots": 16,
        },
        "scene": {"preset": "calibration_stage", "n_landmarks": 400},
        "faults": {"rolling_shutter_scale": 1.0, "cmos_noise_enabled": True, "imu_noise_enabled": True},
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out_yaml
