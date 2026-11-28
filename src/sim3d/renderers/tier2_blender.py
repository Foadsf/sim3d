"""Tier 2: Headless Blender Cycles PBR renderer with native top-to-bottom rolling shutter.

Invokes the system `blender` binary non-interactively (`blender --background --python ...`)
using Cycles CPU by default for strict cross-platform hardware agnosticism.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

from sim3d.config import CameraSpec
from sim3d.math_se3 import rotmat_to_quat_wxyz
from sim3d.renderers.base import FrameRender, RendererBackend
from sim3d.scene import write_ply_mesh
from sim3d.sensors import project_point_to_pixel
from sim3d.trajectory import OisOscillator

_R_CV_TO_BLENDER = np.diag([1.0, -1.0, -1.0])

_BLENDER_WORKER_SCRIPT = r'''
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
out_dir = Path(spec["out_dir"])

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = int(spec["samples"])
scene.cycles.use_denoising = False
scene.render.resolution_x = int(spec["width"])
scene.render.resolution_y = int(spec["height"])
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_depth = "16"

# Import PLY scene mesh (Blender 4.x wm.ply_import with fallback)
if hasattr(bpy.ops.wm, "ply_import"):
    bpy.ops.wm.ply_import(filepath=spec["mesh_ply"])
else:
    bpy.ops.import_mesh.ply(filepath=spec["mesh_ply"])

obj = bpy.context.selected_objects[0]
mat = bpy.data.materials.new(name="Sim3DMat")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes.get("Principled BSDF")
tex = nt.nodes.new("ShaderNodeTexChecker")
tex.inputs["Scale"].default_value = 35.0
tex.inputs["Color1"].default_value = (0.78, 0.76, 0.72, 1.0)
tex.inputs["Color2"].default_value = (0.28, 0.30, 0.34, 1.0)
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.45
obj.data.materials.append(mat)

# Directional sun + ambient world
world = bpy.data.worlds.new("SimWorld")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Strength"].default_value = float(spec["ambient"])

light_data = bpy.data.lights.new(name="KeySun", type="SUN")
light_data.energy = float(spec["light_radiance"]) * 3.0
light_obj = bpy.data.objects.new(name="KeySun", object_data=light_data)
scene.collection.objects.link(light_obj)
ld = Vector(spec["light_dir"]).normalized()
light_obj.rotation_euler = ld.to_track_quat("Z", "Y").to_euler()

# Camera intrinsics & native rolling shutter
cam_data = bpy.data.cameras.new(name="SimCam")
cam_data.sensor_width = 36.0
cam_data.lens = 36.0 * float(spec["fx"]) / float(spec["width"])
cam_obj = bpy.data.objects.new("SimCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj
cam_obj.rotation_mode = "QUATERNION"

ro_s = float(spec["rolling_shutter_s"])
exp_s = float(spec["exposure_s"])
fps = float(spec["fps"])
scene.render.fps = max(1, int(round(fps)))

if ro_s > 1e-6:
    scene.render.use_motion_blur = True
    scene.render.motion_blur_position = "START"
    scene.render.motion_blur_shutter = max(1e-4, (ro_s + exp_s) * fps)
    scene.cycles.rolling_shutter_type = "TOP"
    scene.cycles.rolling_shutter_duration = min(1.0, ro_s / max(ro_s + exp_s, 1e-6))
    cam_obj.select_set(True)
else:
    scene.render.use_motion_blur = False

# Keyframe poses at sub-frame resolution so Cycles integrates motion blur + rolling shutter
for kf in spec["keyframes"]:
    f_num = float(kf["frame"])
    cam_obj.location = Vector(kf["pos"])
    cam_obj.rotation_quaternion = Quaternion(kf["quat_wxyz"])
    cam_obj.keyframe_insert(data_path="location", frame=f_num)
    cam_obj.keyframe_insert(data_path="rotation_quaternion", frame=f_num)

for idx in spec["render_frames"]:
    scene.frame_set(int(idx))
    scene.render.filepath = str(out_dir / f"frame_{idx:05d}.png")
    bpy.ops.render.render(write_still=True)
'''

class Tier2BlenderRenderer(RendererBackend):
    """Drives external Blender Cycles for photorealistic PBR + native rolling shutter."""

    def render_camera_stream(
        self,
        cam: CameraSpec,
        frame_times_true: np.ndarray,
        ois_osc: OisOscillator,
    ) -> list[FrameRender]:
        ro_s = cam.rolling_shutter_s * self.cfg.faults.rolling_shutter_scale
        desync_s = cam.shutter_offset_s * self.cfg.faults.inter_cam_desync_scale
        skew_s = self.cfg.faults.cam_imu_time_offset_s

        with tempfile.TemporaryDirectory(prefix="sim3d_blender_") as tmpdir:
            tmp = Path(tmpdir)
            ply_path = tmp / "scene.ply"
            write_ply_mesh(ply_path, self.mesh)
            out_dir = tmp / "renders"
            out_dir.mkdir()

            # Sample 4x sub-frame keyframes across the scan for smooth Cycles shutter integration
            t0 = float(frame_times_true[0] + desync_s)
            t1 = float(frame_times_true[-1] + desync_s + ro_s + cam.exposure_s)
            n_kf = max(len(frame_times_true) * 4, 16)
            t_kf = np.linspace(t0, t1, n_kf)
            ois_kf = ois_osc.simulate_offsets(self.traj, cam, t_kf)
            keyframes = []
            for tk, okf in zip(t_kf, ois_kf):
                R_wc, p_wc = self.traj.camera_pose(float(tk), cam, okf)
                q_bl = rotmat_to_quat_wxyz(R_wc @ _R_CV_TO_BLENDER)
                keyframes.append(
                    {
                        "frame": float((tk - t0) * cam.fps),
                        "pos": p_wc.tolist(),
                        "quat_wxyz": q_bl.tolist(),
                    }
                )

            spec = {
                "out_dir": str(out_dir),
                "mesh_ply": str(ply_path),
                "samples": self.cfg.blender_samples,
                "width": cam.width,
                "height": cam.height,
                "fx": cam.fx,
                "fps": cam.fps,
                "rolling_shutter_s": ro_s,
                "exposure_s": cam.exposure_s,
                "ambient": self.cfg.scene.ambient_radiance,
                "light_radiance": self.cfg.scene.light_radiance,
                "light_dir": list(self.cfg.scene.light_dir),
                "keyframes": keyframes,
                "render_frames": list(range(len(frame_times_true))),
            }
            spec_path = tmp / "spec.json"
            worker_path = tmp / "worker.py"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            worker_path.write_text(_BLENDER_WORKER_SCRIPT, encoding="utf-8")

            cmd = [
                self.cfg.blender_executable,
                "--background",
                "--factory-startup",
                "--python",
                str(worker_path),
                "--",
                str(spec_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"Blender Cycles render failed:\n{proc.stderr}")

            frames: list[FrameRender] = []
            mid_times = frame_times_true + desync_s + 0.5 * ro_s
            ois_mid = ois_osc.simulate_offsets(self.traj, cam, mid_times)
            for idx, t_mid in enumerate(mid_times):
                img_path = out_dir / f"frame_{idx:05d}.png"
                arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float64) / 255.0
                rgb_lin = np.power(arr, 2.2)
                R_wc, p_wc = self.traj.camera_pose(float(t_mid), cam, ois_mid[idx])
                obs = []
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
                        depth_m=None,
                        already_distorted=False,
                        observations_2d=obs,
                    )
                )
        return frames
