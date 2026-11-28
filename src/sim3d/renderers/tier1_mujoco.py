"""Tier 1b: Optional MuJoCo 3.x/4.x offscreen renderer with 6-DoF chassis & 2-DOF OIS mount.

Notes:
  - Uses standard MJCF + mujoco.Renderer (works with MuJoCo 3.2+ and MuJoCo 4.0).
  - Automatically converts OpenCV (+X right, +Y down, +Z fwd) camera poses to
    MuJoCo (+X right, +Y up, -Z fwd) via diag(1, -1, -1).
  - Global shutter per render; radial distortion is applied deterministically in sensors.py.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np

from sim3d.config import CameraSpec
from sim3d.math_se3 import rotmat_to_quat_wxyz
from sim3d.renderers.base import FrameRender, RendererBackend
from sim3d.sensors import project_point_to_pixel
from sim3d.trajectory import OisOscillator

_R_CV_TO_MJ = np.diag([1.0, -1.0, -1.0])

class Tier1MuJoCoRenderer(RendererBackend):
    """MuJoCo offscreen RGB + metric depth renderer driven by the canonical SE(3) spline."""

    def _build_mjcf(self, cam: CameraSpec, mesh_stl_path: Path) -> str:
        fovy_deg = float(2.0 * np.degrees(np.arctan2(0.5 * cam.height, cam.fy)))
        lx, ly, lz = self.cfg.scene.light_dir
        return f"""<mujoco model="sim3d_scene">
  <compiler angle="radian" autolimits="true"/>
  <visual>
    <global offwidth="{cam.width}" offheight="{cam.height}"/>
    <headlight ambient="{self.cfg.scene.ambient_radiance:.3f} {self.cfg.scene.ambient_radiance:.3f} {self.cfg.scene.ambient_radiance:.3f}" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.82 0.80 0.76" rgb2="0.32 0.34 0.38" width="256" height="256"/>
    <material name="scene_mat" texture="grid_tex" texrepeat="8 8" specular="0.35" shininess="0.4"/>
    <mesh name="target_mesh" file="{mesh_stl_path.as_posix()}"/>
  </asset>
  <worldbody>
    <light pos="{lx * 2.0:.3f} {ly * 2.0:.3f} {lz * 2.0:.3f}" dir="{-lx:.3f} {-ly:.3f} {-lz:.3f}" directional="true" diffuse="0.85 0.85 0.85"/>
    <geom name="target_geom" type="mesh" mesh="target_mesh" material="scene_mat"/>
    <body name="phone_cam_mocap" mocap="true" pos="0 0 0.4">
      <camera name="active_cam" fovy="{fovy_deg:.6f}"/>
    </body>
  </worldbody>
</mujoco>"""

    def _write_binary_stl(self, path: Path) -> None:
        import struct

        verts = self.mesh.vertices
        faces = self.mesh.faces
        normals = self.mesh.face_normals()
        with path.open("wb") as fh:
            fh.write(b"sim3d_binary_stl".ljust(80, b"\x00"))
            fh.write(struct.pack("<I", len(faces)))
            for f_idx, f in enumerate(faces):
                n = normals[f_idx]
                v0, v1, v2 = verts[f[0]], verts[f[1]], verts[f[2]]
                fh.write(
                    struct.pack(
                        "<12fH",
                        float(n[0]), float(n[1]), float(n[2]),
                        float(v0[0]), float(v0[1]), float(v0[2]),
                        float(v1[0]), float(v1[1]), float(v1[2]),
                        float(v2[0]), float(v2[1]), float(v2[2]),
                        0,
                    )
                )

    def render_camera_stream(
        self,
        cam: CameraSpec,
        frame_times_true: np.ndarray,
        ois_osc: OisOscillator,
    ) -> list[FrameRender]:
        try:
            import mujoco
        except ImportError as exc:
            raise RuntimeError(
                "MuJoCo backend requires `pip install mujoco` (Apache-2.0)."
            ) from exc

        ro_s = cam.rolling_shutter_s * self.cfg.faults.rolling_shutter_scale
        desync_s = cam.shutter_offset_s * self.cfg.faults.inter_cam_desync_scale
        skew_s = self.cfg.faults.cam_imu_time_offset_s
        mid_times = frame_times_true + desync_s + 0.5 * ro_s
        ois_offsets = ois_osc.simulate_offsets(self.traj, cam, mid_times)

        frames: list[FrameRender] = []
        with tempfile.TemporaryDirectory(prefix="sim3d_mj_") as tmpdir:
            stl_path = Path(tmpdir) / "scene.stl"
            self._write_binary_stl(stl_path)
            xml_str = self._build_mjcf(cam, stl_path)
            model = mujoco.MjModel.from_xml_string(xml_str)
            data = mujoco.MjData(model)

            with mujoco.Renderer(model, height=cam.height, width=cam.width) as renderer:
                for idx, t_mid in enumerate(mid_times):
                    R_wc, p_wc = self.traj.camera_pose(float(t_mid), cam, ois_offsets[idx])
                    R_mj = R_wc @ _R_CV_TO_MJ
                    data.mocap_pos[0] = p_wc
                    data.mocap_quat[0] = rotmat_to_quat_wxyz(R_mj)
                    mujoco.mj_forward(model, data)

                    renderer.disable_depth_rendering()
                    renderer.update_scene(data, camera="active_cam")
                    rgb_u8 = renderer.render()
                    # Approximate inverse sRGB to linear radiance for unified CMOS pipeline
                    rgb_lin = np.power(rgb_u8.astype(np.float64) / 255.0, 2.2)

                    renderer.enable_depth_rendering()
                    renderer.update_scene(data, camera="active_cam")
                    depth_m = renderer.render().astype(np.float32)

                    obs: list[tuple[float, float, int]] = []
                    for lm_id, X_w in enumerate(self.landmarks):
                        u, v, ok = project_point_to_pixel(R_wc.T @ (X_w - p_wc), cam)
                        if ok:
                            obs.append((u, v, lm_id))

                    frames.append(
                        FrameRender(
                            cam_id=cam.cam_id,
                            frame_idx=idx,
                            t_true_s=float(frame_times_true[idx] + desync_s),
                            t_stamp_ns=int(round((t_mid + skew_s) * 1e9)),
                            R_wc_mid=R_wc,
                            p_wc_mid=p_wc,
                            rgb_linear=rgb_lin,
                            depth_m=depth_m,
                            already_distorted=False,
                            observations_2d=obs,
                        )
                    )
        return frames
