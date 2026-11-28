"""Declarative YAML configuration schemas and Cartesian sweep expansion."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from sim3d.lighting import LightingScenario, LightSource, preset_lighting
from sim3d.tremor import TremorSpec, preset_tremor

if TYPE_CHECKING:  # these modules import CameraSpec from here -> imported lazily at parse time
    from sim3d.modes import SlamStreamFaults
    from sim3d.optics_zoom import FocusSpec, ZoomSchedule

@dataclass(frozen=True)
class OisSpec:
    enabled: bool = False
    natural_freq_hz: float = 18.0
    damping_ratio: float = 0.35
    max_stroke_m: float = 0.00025  # +/- 0.25 mm optical axis shift
    stiffness_coupling: float = 1.0

@dataclass(frozen=True)
class CameraSpec:
    cam_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "OPENCV"  # PINHOLE | OPENCV | OPENCV_FISHEYE
    distortion_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    # Extrinsics T_I_C: camera pose in IMU/body frame
    t_i_c: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotvec_i_c: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fps: float = 15.0
    rolling_shutter_s: float = 0.016
    shutter_offset_s: float = 0.0  # Inter-camera desync relative to cam0
    exposure_s: float = 0.008
    iso_gain: float = 1.0
    full_well_e: float = 10000.0
    read_noise_e: float = 2.5
    psf_sigma_px: float = 0.35
    bayer_pattern: str = "RGGB"  # NONE | RGGB
    bit_depth: int = 8  # 8 | 12 | 16
    ois: OisSpec = field(default_factory=OisSpec)

@dataclass(frozen=True)
class ImuSpec:
    rate_hz: float = 400.0
    # Continuous-time Allan-variance noise densities (SI units)
    gyro_noise_density: float = 1.7e-4     # rad / s / sqrt(Hz)
    gyro_random_walk: float = 2.0e-5       # rad / s^2 / sqrt(Hz)
    accel_noise_density: float = 2.0e-3    # m / s^2 / sqrt(Hz)
    accel_random_walk: float = 3.0e-4      # m / s^3 / sqrt(Hz)
    gyro_bias_init: tuple[float, float, float] = (0.002, -0.001, 0.0015)
    accel_bias_init: tuple[float, float, float] = (0.03, -0.02, 0.04)
    scale_error_ppm: float = 500.0
    misalignment_rad: float = 0.001
    accel_quant_step: float = 0.000598     # ~16-bit +/- 2g
    gyro_quant_step: float = 0.000133      # ~16-bit +/- 250 deg/s

@dataclass(frozen=True)
class FaultConfig:
    cam_imu_time_offset_s: float = 0.0     # Positive: camera timestamps lag IMU
    rolling_shutter_scale: float = 1.0     # Multiplier on camera rolling_shutter_s
    inter_cam_desync_scale: float = 1.0    # Multiplier on camera shutter_offset_s
    ois_enabled_override: bool | None = None
    cmos_noise_enabled: bool = True
    imu_noise_enabled: bool = True

@dataclass(frozen=True)
class TrajectoryConfig:
    pattern: str = "helical_orbit"  # helical_orbit | figure8 | planar_arc
    duration_s: float = 4.0
    radius_m: float = 0.45
    z_min_m: float = 0.12
    z_max_m: float = 0.38
    target_xyz: tuple[float, float, float] = (0.0, 0.0, 0.08)
    n_knots: int = 24
    tremor_pos_amp_m: float = 0.0015       # Handheld physiological tremor (4-12 Hz)
    tremor_rot_amp_rad: float = 0.003
    tremor_freq_hz: float = 7.5

@dataclass(frozen=True)
class SceneConfig:
    preset: str = "calibration_stage"  # calibration_stage | stepped_metal | custom_obj
    mesh_path: str | None = None
    ambient_radiance: float = 0.18
    light_dir: tuple[float, float, float] = (0.4, -0.3, 0.86)
    light_radiance: float = 1.1
    n_landmarks: int = 800

@dataclass(frozen=True)
class RigConfig:
    name: str
    cameras: tuple[CameraSpec, ...]
    imu: ImuSpec = field(default_factory=ImuSpec)

@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    backend: str = "tier1_cpu"  # tier0_landmarks | tier1_cpu | tier1_mujoco | tier2_blender
    master_seed: int = 42
    rig: RigConfig = field(default_factory=lambda: RigConfig(name="default", cameras=()))
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    faults: FaultConfig = field(default_factory=FaultConfig)
    blender_executable: str = "blender"
    blender_samples: int = 32
    # --- optional extension blocks (spec L3219-3600, L4279-4288) ---
    modality: str = "multicam"          # label only: multicam | slam | mono_sfm | mono_sfm_zoom | ...
    shuffle_images: bool = False        # emit colmap_gt/unordered_image_list.txt (seeded permutation)
    tremor: TremorSpec | None = None    # wrist-pivot spectral tremor (replaces legacy trajectory.tremor_*)
    lighting: LightingScenario | None = None
    zoom: ZoomSchedule | None = None
    focus: FocusSpec | None = None
    slam_stream: SlamStreamFaults | None = None

def default_rig() -> RigConfig:
    """Single 160x120 camera rig used when a (sweep) config does not define `rig:`."""
    cam = CameraSpec(
        cam_id="cam0", width=160, height=120, fx=122.0, fy=122.0, cx=80.0, cy=60.0,
        distortion_model="OPENCV", distortion_coeffs=(-0.05, 0.02, 0.0, 0.0), fps=10.0,
    )
    return RigConfig(name="default_single_cam", cameras=(cam,))

def _tuple_f(vals: Any) -> tuple[float, ...]:
    return tuple(float(v) for v in vals)

def _dc_kwargs(cls: type, raw: dict[str, Any]) -> dict[str, Any]:
    names = {f.name for f in fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return dict(raw)

def _parse_tremor(raw: Any) -> TremorSpec | None:
    if raw is None or raw is False:
        return None
    if isinstance(raw, str):
        return preset_tremor(raw)
    raw = dict(raw)
    profile = str(raw.pop("profile", "handheld_normal"))
    if "wrist_pivot_b" in raw:
        raw["wrist_pivot_b"] = _tuple_f(raw["wrist_pivot_b"])
    # A full asdict() round-trip carries every field, so the overrides reproduce it exactly.
    return replace(preset_tremor(profile), profile=profile, **_dc_kwargs(TremorSpec, raw))

def _parse_lighting(raw: Any) -> LightingScenario | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return preset_lighting(raw)
    raw = dict(raw)
    base = preset_lighting(str(raw.pop("preset"))) if "preset" in raw else LightingScenario()
    if "lights" in raw:
        lights = []
        for ld in raw.pop("lights"):
            ld = dict(ld)
            if "direction_or_pos" in ld:
                ld["direction_or_pos"] = _tuple_f(ld["direction_or_pos"])
            lights.append(LightSource(**_dc_kwargs(LightSource, ld)))
        raw["lights"] = tuple(lights)
    return replace(base, **_dc_kwargs(LightingScenario, raw))

def _parse_zoom(raw: Any) -> ZoomSchedule | None:
    from sim3d.optics_zoom import ZoomSchedule

    if raw is None:
        return None
    raw = dict(raw)
    if "step_ratios" in raw:
        raw["step_ratios"] = _tuple_f(raw["step_ratios"])
    if raw.get("tele_distortion_coeffs") is not None:
        raw["tele_distortion_coeffs"] = _tuple_f(raw["tele_distortion_coeffs"])
    if "handoff_table" in raw:
        raw["handoff_table"] = tuple((float(a), str(b), float(c)) for a, b, c in raw["handoff_table"])
    return ZoomSchedule(**_dc_kwargs(ZoomSchedule, raw))

def _parse_focus(raw: Any) -> FocusSpec | None:
    from sim3d.optics_zoom import FocusSpec

    if raw is None:
        return None
    raw = dict(raw)
    if "vcm_decenter_px_per_diopter" in raw:
        raw["vcm_decenter_px_per_diopter"] = _tuple_f(raw["vcm_decenter_px_per_diopter"])
    return FocusSpec(**_dc_kwargs(FocusSpec, raw))

def _parse_slam_stream(raw: Any) -> SlamStreamFaults | None:
    from sim3d.modes import SlamStreamFaults

    if raw is None:
        return None
    raw = dict(raw)
    if raw.get("blackout_window_s") is not None:
        raw["blackout_window_s"] = _tuple_f(raw["blackout_window_s"])
    return SlamStreamFaults(**_dc_kwargs(SlamStreamFaults, raw))

def parse_experiment_dict(raw: dict[str, Any]) -> ExperimentConfig:
    rig_raw = raw.get("rig")
    if rig_raw is None:
        rig_raw = {"name": default_rig().name, "cameras": [asdict(c) for c in default_rig().cameras]}
    cams = []
    for c in rig_raw["cameras"]:
        ois_raw = c.get("ois", {})
        cams.append(
            CameraSpec(
                cam_id=str(c["cam_id"]),
                width=int(c["width"]),
                height=int(c["height"]),
                fx=float(c["fx"]),
                fy=float(c["fy"]),
                cx=float(c["cx"]),
                cy=float(c["cy"]),
                distortion_model=str(c.get("distortion_model", "OPENCV")),
                distortion_coeffs=_tuple_f(c.get("distortion_coeffs", (0.0, 0.0, 0.0, 0.0))),
                t_i_c=_tuple_f(c.get("t_i_c", (0.0, 0.0, 0.0))),
                rotvec_i_c=_tuple_f(c.get("rotvec_i_c", (0.0, 0.0, 0.0))),
                fps=float(c.get("fps", 15.0)),
                rolling_shutter_s=float(c.get("rolling_shutter_s", 0.016)),
                shutter_offset_s=float(c.get("shutter_offset_s", 0.0)),
                exposure_s=float(c.get("exposure_s", 0.008)),
                iso_gain=float(c.get("iso_gain", 1.0)),
                full_well_e=float(c.get("full_well_e", 10000.0)),
                read_noise_e=float(c.get("read_noise_e", 2.5)),
                psf_sigma_px=float(c.get("psf_sigma_px", 0.35)),
                bayer_pattern=str(c.get("bayer_pattern", "RGGB")),
                bit_depth=int(c.get("bit_depth", 8)),
                ois=OisSpec(**ois_raw),
            )
        )

    imu_raw = dict(rig_raw.get("imu", {}))
    if "gyro_bias_init" in imu_raw:
        imu_raw["gyro_bias_init"] = _tuple_f(imu_raw["gyro_bias_init"])
    if "accel_bias_init" in imu_raw:
        imu_raw["accel_bias_init"] = _tuple_f(imu_raw["accel_bias_init"])

    traj_raw = dict(raw.get("trajectory", {}))
    if "target_xyz" in traj_raw:
        traj_raw["target_xyz"] = _tuple_f(traj_raw["target_xyz"])

    scene_raw = dict(raw.get("scene", {}))
    if "light_dir" in scene_raw:
        scene_raw["light_dir"] = _tuple_f(scene_raw["light_dir"])

    modality_raw = raw.get("modality", "multicam")
    shuffle = bool(raw.get("shuffle_images", False))
    if isinstance(modality_raw, dict):
        shuffle = bool(modality_raw.get("shuffle_images", shuffle))
        modality_raw = modality_raw.get("name", "multicam")

    return ExperimentConfig(
        name=str(raw.get("name", "experiment")),
        backend=str(raw.get("backend", "tier1_cpu")),
        master_seed=int(raw.get("master_seed", 42)),
        rig=RigConfig(name=str(rig_raw["name"]), cameras=tuple(cams), imu=ImuSpec(**imu_raw)),
        trajectory=TrajectoryConfig(**traj_raw),
        scene=SceneConfig(**scene_raw),
        faults=FaultConfig(**raw.get("faults", {})),
        blender_executable=str(raw.get("blender_executable", "blender")),
        blender_samples=int(raw.get("blender_samples", 32)),
        modality=str(modality_raw),
        shuffle_images=shuffle,
        tremor=_parse_tremor(raw.get("tremor")),
        lighting=_parse_lighting(raw.get("lighting")),
        zoom=_parse_zoom(raw.get("zoom")),
        focus=_parse_focus(raw.get("focus")),
        slam_stream=_parse_slam_stream(raw.get("slam_stream")),
    )

def load_experiment_config(path: Path) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return parse_experiment_dict(raw)

def _set_nested(d: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cur = d
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value

def expand_sweep_config(path: Path) -> list[ExperimentConfig]:
    """Expand a YAML file containing optional `sweep: {dotted.key: [v1, v2]}` into concrete configs."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    sweep = raw.pop("sweep", None)
    if not sweep:
        return [parse_experiment_dict(raw)]

    keys = sorted(sweep.keys())
    value_lists = [sweep[k] for k in keys]
    configs: list[ExperimentConfig] = []
    for idx, combo in enumerate(itertools.product(*value_lists)):
        variant = copy.deepcopy(raw)
        suffix_parts = []
        for k, v in zip(keys, combo):
            _set_nested(variant, k, v)
            suffix_parts.append(f"{k.split('.')[-1]}={v}")
        variant["name"] = f"{raw.get('name', 'sweep')}_{idx:03d}_{'_'.join(suffix_parts)}"
        configs.append(parse_experiment_dict(variant))
    return configs

def config_hash(cfg: ExperimentConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
