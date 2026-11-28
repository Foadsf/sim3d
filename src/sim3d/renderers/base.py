"""Abstract renderer interface shared by all simulation tiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from sim3d.config import CameraSpec, ExperimentConfig
from sim3d.optics_zoom import DynamicOpticsController, FocusSpec, FrameOpticsState, ZoomSchedule
from sim3d.scene import TriangleMesh
from sim3d.trajectory import OisOscillator, SE3BSplineTrajectory

@dataclass
class FrameRender:
    cam_id: str
    frame_idx: int
    t_true_s: float                 # True physical frame start time (row 0)
    t_stamp_ns: int                 # Reported Android timestamp (includes clock skew)
    R_wc_mid: np.ndarray            # Ground-truth camera pose at mid-frame readout
    p_wc_mid: np.ndarray
    rgb_linear: np.ndarray | None   # (H, W, 3) float64 linear radiance (None for Tier 0)
    depth_m: np.ndarray | None      # (H, W) float32 metric Z depth in meters
    already_distorted: bool         # True if renderer traced distorted rays directly
    observations_2d: list[tuple[float, float, int]]  # [(u, v, landmark_id), ...]
    # --- optional per-frame state (variable optics, auto-exposure); defaults keep legacy behaviour ---
    exposure_s: float | None = None  # Exposure actually used (None -> no exposure rescale in export)
    iso_gain: float = 1.0            # AE ISO multiplier applied on top of CameraSpec.iso_gain
    aperture_factor: float = 1.0
    intrinsics: CameraSpec | None = None      # Effective per-frame intrinsics (zoom/focus breathing)
    optics: FrameOpticsState | None = None

class RendererBackend(ABC):
    def __init__(
        self,
        cfg: ExperimentConfig,
        mesh: TriangleMesh,
        landmarks: np.ndarray,
        traj: SE3BSplineTrajectory,
    ) -> None:
        self.cfg = cfg
        self.mesh = mesh
        self.landmarks = landmarks
        self.traj = traj

    @abstractmethod
    def render_camera_stream(
        self,
        cam: CameraSpec,
        frame_times_true: np.ndarray,
        ois_osc: OisOscillator,
    ) -> list[FrameRender]:
        """Render all frames for one physical camera stream."""

    # ------------------------------------------------------------------ variable optics helpers
    def optics_active(self) -> bool:
        return optics_is_variable(self.cfg)

    def make_optics_controller(self) -> DynamicOpticsController | None:
        """Per-stream zoom / handoff / focus-breathing controller (None when optics are locked)."""
        if not self.optics_active():
            return None
        zoom = self.cfg.zoom if self.cfg.zoom is not None else ZoomSchedule(mode="locked")
        focus = self.cfg.focus if self.cfg.focus is not None else pure_zoom_focus()
        return DynamicOpticsController(self.cfg.rig.cameras, zoom, focus)

    def focus_spec(self) -> FocusSpec:
        return self.cfg.focus if self.cfg.focus is not None else pure_zoom_focus()

    def center_depth_m(self, t_s: float, cam: CameraSpec) -> float:
        """Approximate depth of the scene along the optical axis (default: distance to trajectory target)."""
        R_wc, p_wc = self.traj.camera_pose(t_s, cam, None)
        target = np.asarray(self.cfg.trajectory.target_xyz, dtype=np.float64)
        return float(max(np.linalg.norm(target - p_wc), 0.12))

    def resolve_frame_optics(
        self,
        ctrl: DynamicOpticsController,
        t_s: float,
        ref_cam: CameraSpec,
    ) -> FrameOpticsState:
        duration = max(self.traj.t_end - self.traj.t_start, 1e-6)
        return ctrl.step(t_s - self.traj.t_start, duration, self.center_depth_m(t_s, ref_cam))

def optics_is_variable(cfg: ExperimentConfig) -> bool:
    zoom_var = cfg.zoom is not None and cfg.zoom.mode != "locked"
    focus_var = cfg.focus is not None and cfg.focus.mode != "fixed"
    return bool(zoom_var or focus_var)

def pure_zoom_focus() -> FocusSpec:
    """Focus model with no breathing / decentering / defocus (used when only zoom is configured)."""
    return FocusSpec(
        mode="fixed",
        breathing_factor=0.0,
        vcm_decenter_px_per_diopter=(0.0, 0.0),
        enable_dof_blur=False,
    )
