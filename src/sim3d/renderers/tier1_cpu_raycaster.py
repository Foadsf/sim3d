"""Tier 1a: Pure-CPU, hardware-agnostic vectorized raytracer with exact per-row rolling shutter.

Features:
  - Runs identically on Linux/Windows/macOS and x86_64/ARM64 with zero GPU drivers.
  - Evaluates SE(3) spline + OIS offset at every individual sensor scanline row t_row(r).
  - Traces exact undistorted rays for OPENCV and OPENCV_FISHEYE lenses (zero resampling loss).
  - Adds deterministic 3D procedural high-frequency surface texture for realistic SfM corner tracking.
  - Optional multi-light shading with ray-traced cast shadows, per-scanline AC/PWM flicker,
    lagged auto-exposure and intra-exposure temporal supersampling (``cfg.lighting``).
  - Optional per-frame variable intrinsics: optical/digital zoom, lens handoff, focus breathing and
    thin-lens defocus blur (``cfg.zoom`` / ``cfg.focus``).
"""

from __future__ import annotations

import numpy as np

from sim3d.config import CameraSpec
from sim3d.lighting import AutoExposureController, LightingScenario, kelvin_to_rgb
from sim3d.optics_zoom import apply_thin_lens_dof_blur
from sim3d.renderers.base import FrameRender, RendererBackend
from sim3d.sensors import project_point_to_pixel, undistort_normalized
from sim3d.trajectory import OisOscillator

def _procedural_texture(pts_w: np.ndarray) -> np.ndarray:
    """Deterministic multi-scale 3D procedural texture providing crisp SfM corners everywhere."""
    # High-contrast checkerboard + subtle sinusoidal grain in world meters
    s1 = np.floor(pts_w * 45.0).astype(np.int64)
    chk1 = ((s1[:, 0] ^ s1[:, 1] ^ s1[:, 2]) & 1).astype(np.float64)
    s2 = np.floor(pts_w * 130.0).astype(np.int64)
    chk2 = ((s2[:, 0] ^ s2[:, 1] ^ s2[:, 2]) & 1).astype(np.float64)
    grain = 0.5 + 0.5 * np.sin(pts_w[:, 0] * 190.0) * np.cos(pts_w[:, 1] * 210.0)
    return 0.65 + 0.25 * chk1 + 0.06 * chk2 + 0.04 * grain

class Tier1CpuRaycaster(RendererBackend):
    """Vectorized Moller-Trumbore ray-triangle renderer with exact rolling shutter."""

    def _trace_rays_chunk(
        self,
        origins: np.ndarray,
        dirs: np.ndarray,
        v0: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (min_t, hit_face_idx) for M rays against F triangles."""
        m = origins.shape[0]
        f = v0.shape[0]
        # Chunk over rays to keep peak RAM < 25 MB on SBCs / laptops
        chunk = max(256, min(4096, int(1_500_000 // max(f, 1))))
        best_t = np.full(m, np.inf, dtype=np.float64)
        best_f = np.full(m, -1, dtype=np.int32)

        for start in range(0, m, chunk):
            end = min(m, start + chunk)
            O = origins[start:end, None, :]  # (C, 1, 3)
            D = dirs[start:end, None, :]     # (C, 1, 3)

            pvec = np.cross(D, e2[None, :, :])          # (C, F, 3)
            det = np.sum(e1[None, :, :] * pvec, axis=2) # (C, F)
            valid = np.abs(det) > 1e-9
            inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

            tvec = O - v0[None, :, :]
            u = np.sum(tvec * pvec, axis=2) * inv_det
            valid &= (u >= 0.0) & (u <= 1.0)

            qvec = np.cross(tvec, e1[None, :, :])
            v = np.sum(D * qvec, axis=2) * inv_det
            valid &= (v >= 0.0) & (u + v <= 1.0)

            t = np.sum(e2[None, :, :] * qvec, axis=2) * inv_det
            valid &= t > 1e-4

            t_masked = np.where(valid, t, np.inf)
            f_idx = np.argmin(t_masked, axis=1)
            t_min = t_masked[np.arange(end - start), f_idx]
            hit = np.isfinite(t_min)
            best_t[start:end] = t_min
            best_f[start:end] = np.where(hit, f_idx, -1)

        return best_t, best_f

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def _pixel_rays(cam: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
        """Normalized undistorted camera-frame ray directions for every pixel -> ((H, W, 3), z_cos (H, W))."""
        h, w = cam.height, cam.width
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
        xd = (uu - cam.cx) / cam.fx
        yd = (vv - cam.cy) / cam.fy
        xu, yu = undistort_normalized(xd, yd, cam.distortion_model, cam.distortion_coeffs)
        dirs_c = np.stack([xu, yu, np.ones_like(xu)], axis=-1)
        dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)
        return dirs_c, dirs_c[..., 2]  # z_cos: Z_depth = t * z_cos

    def _mesh_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v0 = self.mesh.vertices[self.mesh.faces[:, 0]]
        v1 = self.mesh.vertices[self.mesh.faces[:, 1]]
        v2 = self.mesh.vertices[self.mesh.faces[:, 2]]
        return v0, v1 - v0, v2 - v0, self.mesh.face_normals()

    def center_depth_m(self, t_s: float, cam: CameraSpec) -> float:
        """Exact optical-axis hit distance (falls back to target distance on a miss)."""
        R_wc, p_wc = self.traj.camera_pose(t_s, cam, None)
        v0, e1, e2, _ = self._mesh_arrays()
        d = R_wc[:, 2][None, :]
        hit_t, hit_f = self._trace_rays_chunk(p_wc[None, :], d, v0, e1, e2)
        if hit_f[0] >= 0:
            return float(max(hit_t[0], 0.12))
        return super().center_depth_m(t_s, cam)

    def _ray_batch(
        self,
        cam: CameraSpec,
        dirs_c: np.ndarray,
        row_times: np.ndarray,
        ois_rows: np.ndarray,
        rolling: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """World-frame ray origins/directions (H, W, 3) with per-row pose evaluation."""
        h, w = dirs_c.shape[:2]
        origins = np.empty((h, w, 3), dtype=np.float64)
        dirs_w = np.empty((h, w, 3), dtype=np.float64)
        if not rolling:
            R_wc, p_wc = self.traj.camera_pose(float(row_times[0]), cam, ois_rows[0])
            origins[...] = p_wc[None, None, :]
            dirs_w = np.einsum("ij,hwj->hwi", R_wc, dirs_c)
        else:
            for r in range(h):
                R_wc_r, p_wc_r = self.traj.camera_pose(float(row_times[r]), cam, ois_rows[r])
                origins[r, :, :] = p_wc_r[None, :]
                dirs_w[r, :, :] = dirs_c[r] @ R_wc_r.T
        return origins, dirs_w

    # ------------------------------------------------------------------ shading
    def _shade_hits_multi_light(
        self,
        pts_hit: np.ndarray,
        n_hit: np.ndarray,
        v_dir: np.ndarray,
        f_hit: np.ndarray,
        row_times_hit: np.ndarray,
        exposure_s: float,
        use_instant_flicker: bool,
        cam_pos_w: np.ndarray,
        lighting: LightingScenario,
        v0: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
    ) -> np.ndarray:
        """Multi-light Blinn-Phong shading with hard ray-traced shadows and per-row flicker (spec L3504-3573)."""
        tex = _procedural_texture(pts_hit)
        albedo = self.mesh.face_albedo[f_hit] * tex[:, None]
        rough = self.mesh.face_roughness[f_hit]
        shininess = np.clip(2.0 / np.maximum(rough ** 4, 1e-4) - 2.0, 4.0, 256.0)
        spec_strength = (1.0 - rough) * 0.65

        amb_rgb = kelvin_to_rgb(lighting.ambient_cct_kelvin) * lighting.ambient_radiance
        rad = albedo * amb_rgb[None, :]

        # Flicker only depends on the row timestamp -> evaluate once per unique time
        uniq_t, inv_t = np.unique(row_times_hit, return_inverse=True)

        for light in lighting.lights:
            l_rgb = light.rgb_color() * light.intensity
            if light.kind == "directional":
                l_dir = np.asarray(light.direction_or_pos, dtype=np.float64)
                l_dir = np.broadcast_to(l_dir / np.linalg.norm(l_dir), pts_hit.shape)
                max_dist = np.full(len(pts_hit), np.inf, dtype=np.float64)
                atten = np.ones(len(pts_hit), dtype=np.float64)
            else:
                offs = np.asarray(light.direction_or_pos, dtype=np.float64)
                l_pos = np.atleast_2d(cam_pos_w + offs) if light.kind == "body_torch" else offs[None, :]
                diff = l_pos - pts_hit
                dist = np.linalg.norm(diff, axis=1)
                l_dir = diff / np.maximum(dist[:, None], 1e-9)
                max_dist = dist
                atten = 1.0 / np.maximum(dist * dist, 0.04)

            # Hard shadow occlusion test via the existing Moller-Trumbore raytracer
            vis = np.ones(len(pts_hit), dtype=np.float64)
            if light.cast_shadows:
                sh_o = pts_hit + 1e-4 * n_hit
                sh_t, sh_f = self._trace_rays_chunk(sh_o, np.ascontiguousarray(l_dir), v0, e1, e2)
                occluded = (sh_f >= 0) & (sh_t < max_dist - 1e-4)
                vis = np.where(occluded, 0.0, 1.0)

            # Per-scanline flicker modulation
            if light.flicker_hz > 0.0 and light.flicker_depth > 0.0:
                if use_instant_flicker:
                    per_t = np.array([light.instantaneous_factor(float(t)) for t in uniq_t])
                else:
                    per_t = np.array([light.exposure_averaged_factor(float(t), exposure_s) for t in uniq_t])
                flk = per_t[inv_t.reshape(-1)]
            else:
                flk = np.ones(len(pts_hit), dtype=np.float64)

            ndotl = np.clip(np.sum(n_hit * l_dir, axis=1), 0.0, 1.0)
            half_v = l_dir + v_dir
            half_v /= np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-12)
            spec = spec_strength * np.power(np.clip(np.sum(n_hit * half_v, axis=1), 0.0, 1.0), shininess)

            scale = (vis * atten * flk)[:, None] * l_rgb[None, :]
            rad = rad + scale * (albedo * ndotl[:, None] + spec[:, None])

        return rad

    def _render_pass(
        self,
        cam_f: CameraSpec,
        dirs_c: np.ndarray,
        z_cos: np.ndarray,
        row_times: np.ndarray,
        ois_rows: np.ndarray,
        rolling: bool,
        exposure_s: float,
        use_instant_flicker: bool,
        geom: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        light_dir: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Trace + shade one full image at one set of per-row times -> (rgb (H*W, 3), depth (H*W,))."""
        h, w = dirs_c.shape[:2]
        v0, e1, e2, normals = geom
        lighting = self.cfg.lighting

        origins, dirs_w = self._ray_batch(cam_f, dirs_c, row_times, ois_rows, rolling)
        flat_o = origins.reshape(-1, 3)
        flat_d = dirs_w.reshape(-1, 3)
        hit_t, hit_f = self._trace_rays_chunk(flat_o, flat_d, v0, e1, e2)

        bg = lighting.ambient_radiance if lighting is not None else self.cfg.scene.ambient_radiance
        rgb = np.full((h * w, 3), bg * 0.4, dtype=np.float64)
        depth = np.zeros(h * w, dtype=np.float32)

        mask = hit_f >= 0
        if np.any(mask):
            f_hit = hit_f[mask]
            t_hit = hit_t[mask]
            pts_hit = flat_o[mask] + t_hit[:, None] * flat_d[mask]
            n_hit = normals[f_hit]
            v_dir = -flat_d[mask]
            # Double-sided normal orientation
            flip = np.sum(n_hit * v_dir, axis=1) < 0.0
            n_hit = np.where(flip[:, None], -n_hit, n_hit)

            if lighting is None:
                ndotl = np.clip(np.sum(n_hit * light_dir[None, :], axis=1), 0.0, 1.0)
                half_vec = light_dir[None, :] + v_dir
                half_vec /= np.maximum(np.linalg.norm(half_vec, axis=1, keepdims=True), 1e-12)
                rough = self.mesh.face_roughness[f_hit]
                shininess = np.clip(2.0 / np.maximum(rough ** 4, 1e-4) - 2.0, 4.0, 256.0)
                spec_strength = (1.0 - rough) * 0.65
                spec = spec_strength * np.power(np.clip(np.sum(n_hit * half_vec, axis=1), 0.0, 1.0), shininess)

                tex = _procedural_texture(pts_hit)
                albedo = self.mesh.face_albedo[f_hit] * tex[:, None]
                radiance = (
                    albedo * (self.cfg.scene.ambient_radiance + self.cfg.scene.light_radiance * ndotl[:, None])
                    + self.cfg.scene.light_radiance * spec[:, None]
                )
            else:
                row_idx = np.repeat(np.arange(h), w)[mask]
                radiance = self._shade_hits_multi_light(
                    pts_hit, n_hit, v_dir, f_hit, row_times[row_idx], exposure_s,
                    use_instant_flicker, flat_o[mask], lighting, v0, e1, e2,
                )
            rgb[mask] = np.clip(radiance, 0.0, 1.5)
            depth[mask] = (t_hit * z_cos.reshape(-1)[mask]).astype(np.float32)
        return rgb, depth

    # ------------------------------------------------------------------ main entry
    def render_camera_stream(
        self,
        cam: CameraSpec,
        frame_times_true: np.ndarray,
        ois_osc: OisOscillator,
    ) -> list[FrameRender]:
        lighting = self.cfg.lighting
        ro_s = cam.rolling_shutter_s * self.cfg.faults.rolling_shutter_scale
        desync_s = cam.shutter_offset_s * self.cfg.faults.inter_cam_desync_scale
        skew_s = self.cfg.faults.cam_imu_time_offset_s
        rolling = ro_s > 1e-9

        optics_ctrl = self.make_optics_controller()
        focus = self.focus_spec()
        ray_cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

        def rays_for(c: CameraSpec) -> tuple[np.ndarray, np.ndarray]:
            key = (c.width, c.height, c.fx, c.fy, c.cx, c.cy, c.distortion_model, tuple(c.distortion_coeffs))
            if key not in ray_cache:
                ray_cache.clear()  # keep memory bounded when intrinsics change every frame
                ray_cache[key] = self._pixel_rays(c)
            return ray_cache[key]

        geom = self._mesh_arrays()
        light_dir = np.asarray(self.cfg.scene.light_dir, dtype=np.float64)
        light_dir = light_dir / np.linalg.norm(light_dir)

        n_sub = max(1, int(lighting.motion_blur_subsamples)) if lighting is not None else 1
        ae = AutoExposureController(cam.exposure_s, 1.0, lighting) if lighting is not None else None

        frames: list[FrameRender] = []
        for idx, t_nom in enumerate(frame_times_true):
            t_start = float(t_nom + desync_s)
            t_mid = t_start + 0.5 * ro_s

            optics = self.resolve_frame_optics(optics_ctrl, t_mid, cam) if optics_ctrl is not None else None
            cam_f = optics.active_cam if optics is not None else cam
            h, w = cam_f.height, cam_f.width
            row_fracs = np.linspace(0.0, 1.0, h) if h > 1 else np.zeros(1)
            row_times = t_start + row_fracs * ro_s
            dirs_c, z_cos = rays_for(cam_f)

            if ae is not None:
                exposure_s, iso_ae = ae.current_settings()
            else:
                exposure_s, iso_ae = cam.exposure_s, 1.0

            # Temporal supersampling across [row_time, row_time + exposure] (tremor x blur x flicker)
            sub_offsets = (np.arange(n_sub) + 0.5) / n_sub * exposure_s if n_sub > 1 else np.zeros(1)
            rgb_acc = None
            depth = None
            for k, off in enumerate(sub_offsets):
                t_rows = row_times + off
                ois_rows = ois_osc.simulate_offsets(self.traj, cam_f, t_rows).reshape(h, 3)
                rgb_k, depth_k = self._render_pass(
                    cam_f, dirs_c, z_cos, t_rows, ois_rows, rolling, exposure_s,
                    n_sub > 1, geom, light_dir,
                )
                rgb_acc = rgb_k if rgb_acc is None else rgb_acc + rgb_k
                if k == n_sub // 2:
                    depth = depth_k
            rgb = rgb_acc / float(n_sub)
            assert depth is not None

            rgb_img = rgb.reshape(h, w, 3)
            depth_img = depth.reshape(h, w)
            if optics is not None:
                rgb_img = rgb_img * optics.photon_efficiency
                rgb_img = apply_thin_lens_dof_blur(rgb_img, depth_img, optics, focus)

            if ae is not None:
                ae.update_from_linear_frame(rgb_img)

            # Ground-truth visible 2D landmark projections at mid-frame
            ois_mid = ois_osc.simulate_offsets(self.traj, cam_f, np.array([t_mid]))[0]
            R_wc_mid, p_wc_mid = self.traj.camera_pose(t_mid, cam_f, ois_mid)
            obs: list[tuple[float, float, int]] = []
            for lm_id, X_w in enumerate(self.landmarks):
                p_c = R_wc_mid.T @ (X_w - p_wc_mid)
                u, v, ok = project_point_to_pixel(p_c, cam_f)
                if ok:
                    obs.append((u, v, lm_id))

            frames.append(
                FrameRender(
                    cam_id=cam.cam_id,
                    frame_idx=idx,
                    t_true_s=t_start,
                    t_stamp_ns=int(round((t_start + 0.5 * ro_s + skew_s) * 1e9)),
                    R_wc_mid=R_wc_mid,
                    p_wc_mid=p_wc_mid,
                    rgb_linear=rgb_img,
                    depth_m=depth_img,
                    already_distorted=True,
                    observations_2d=obs,
                    exposure_s=float(exposure_s) if lighting is not None else None,
                    iso_gain=float(iso_ae),
                    aperture_factor=float(ae.aperture_factor) if ae is not None else 1.0,
                    intrinsics=cam_f if optics is not None else None,
                    optics=optics,
                )
            )
        return frames
