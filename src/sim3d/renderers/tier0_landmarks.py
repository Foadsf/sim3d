"""Tier 0: High-throughput analytical 2D/3D landmark projector with exact rolling-shutter solving."""

from __future__ import annotations

import numpy as np

from sim3d.config import CameraSpec
from sim3d.renderers.base import FrameRender, RendererBackend
from sim3d.sensors import project_point_to_pixel
from sim3d.trajectory import OisOscillator

class Tier0LandmarkRenderer(RendererBackend):
    """Projects 3D landmarks with fixed-point rolling-shutter row-time solving."""

    def render_camera_stream(
        self,
        cam: CameraSpec,
        frame_times_true: np.ndarray,
        ois_osc: OisOscillator,
    ) -> list[FrameRender]:
        ro_s = cam.rolling_shutter_s * self.cfg.faults.rolling_shutter_scale
        desync_s = cam.shutter_offset_s * self.cfg.faults.inter_cam_desync_scale
        skew_s = self.cfg.faults.cam_imu_time_offset_s

        optics_ctrl = self.make_optics_controller()
        frames: list[FrameRender] = []
        for idx, t_nom in enumerate(frame_times_true):
            t_start = float(t_nom + desync_s)
            t_mid = t_start + 0.5 * ro_s
            optics = self.resolve_frame_optics(optics_ctrl, t_mid, cam) if optics_ctrl is not None else None
            cam_f = optics.active_cam if optics is not None else cam
            ois_mid = ois_osc.simulate_offsets(self.traj, cam_f, np.array([t_mid]))[0]
            R_wc_mid, p_wc_mid = self.traj.camera_pose(t_mid, cam_f, ois_mid)

            obs: list[tuple[float, float, int]] = []
            # Solve fixed point v = pi_y(T(t_start + (v / (H-1)) * ro_s)^-1 X_j)
            h_denom = max(1.0, float(cam_f.height - 1))
            for lm_id, X_w in enumerate(self.landmarks):
                t_est = t_mid
                u, v, ok = 0.0, 0.0, False
                n_iter = 4 if ro_s > 1e-9 else 1
                for _ in range(n_iter):
                    R_wc, p_wc = self.traj.camera_pose(t_est, cam_f, ois_mid)
                    p_c = R_wc.T @ (X_w - p_wc)
                    u, v, ok = project_point_to_pixel(p_c, cam_f)
                    if not ok:
                        break
                    t_est = t_start + (np.clip(v, 0.0, h_denom) / h_denom) * ro_s
                if ok:
                    obs.append((u, v, lm_id))

            frames.append(
                FrameRender(
                    cam_id=cam.cam_id,
                    frame_idx=idx,
                    t_true_s=t_start,
                    t_stamp_ns=int(round((t_mid + skew_s) * 1e9)),
                    R_wc_mid=R_wc_mid,
                    p_wc_mid=p_wc_mid,
                    rgb_linear=None,
                    depth_m=None,
                    already_distorted=True,
                    observations_2d=obs,
                    intrinsics=cam_f if optics is not None else None,
                    optics=optics,
                )
            )
        return frames
