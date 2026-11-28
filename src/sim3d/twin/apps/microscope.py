"""Behaviour model of ``io.github.foadsf.instruments.microscope`` (android-instruments).

It honours the same intent extras and writes the same files, with the same names, schemas, atomic
``.tmp`` + rename and folder layout as the Kotlin app (MainActivity / RunMode / SeriesMode /
SweepMode / TimingMode / ScaleSave / BurstRecorder / Station), so ``tools/microscope/run_live.py``
and the calibration tools run unchanged against the twin. Pixels and metadata come from
``sim3d.twin.camera`` driven by the world (``twinctl world``).

Every report also carries a ``sim3d_twin`` block (profile, world, seed) so twin evidence can never
be mistaken for phone evidence.
"""
from __future__ import annotations

import json
import math
import posixpath
from typing import Any

import numpy as np

from sim3d.twin.camera import Camera, CamSpec, Rig, i420, png_gray, rng_for, sharpness
from sim3d.twin.device import Intent, VirtualApp
from sim3d.twin.world import World

PKG = "io.github.foadsf.instruments.microscope"
TAG = "Microscope"
GATE_PAD_NS = 5_000_000
MIN_GAP_MS = 600
STILL_RAD_S = 0.01
MOVED_RAD_S = 0.02
MOVE_START_RAD_S = 0.15


def _num(v: Any) -> Any:
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


class Station:
    """The app's camera station: one open camera, torch, stream statistics and bursts."""

    def __init__(self, app: "MicroscopeApp"):
        self.app = app
        self.dev = app.device
        self.cam: Camera | None = None
        self.spec: CamSpec | None = None
        self.open_id: str | None = None
        self.torch_on = False
        self.ois_off = False
        self.focus_d: float | None = None
        self.max_exposure_ns: int | None = None
        self.stream_fps = 0.0

    @property
    def listed(self) -> list[str]:
        return self.dev.camera_ids()

    @property
    def flash_ids(self) -> list[str]:
        return list(self.dev.profile.camera.get("flash_ids", ["0", "2"]))

    def open(self, cam_id: str) -> None:
        if cam_id not in self.listed or cam_id not in self.dev.profile.camera.get("physics", {}):
            raise RuntimeError(
                "java.lang.IllegalArgumentException: getCameraCharacteristics:784: Unable to retrieve camera "
                f"characteristics for unknown device {cam_id}: No such file or directory (-2)")
        spec = CamSpec.from_profile(self.dev.profile, cam_id)
        world = self.app.world
        if spec.facing == "front":  # looks away from the target: the ceiling
            world = World(dict(world.data, scene="flat", distance_m=2.2, tilt_deg=[0, 0]))
        self.cam = Camera(spec, world, self.app.rig)
        self.cam.ois_on = not self.ois_off
        self.spec = spec
        self.open_id = cam_id
        self.app.log("I", TAG, f"opened camera {cam_id} at {spec.width}x{spec.height}")

    def close(self) -> None:
        self.cam = None
        self.open_id = None
        self.torch_on = False

    def set_torch(self, mode: str) -> dict[str, Any]:
        cid = self.open_id or "0"
        flash = self.flash_ids
        if mode == "off":
            how = "off"
        elif mode == "on":
            how = "request" if cid in flash else "mode"
        elif mode in ("request", "mode"):
            how = mode
        else:
            raise RuntimeError(f"java.lang.IllegalStateException: torch must be off, on, request or mode, not {mode}")
        out: dict[str, Any] = {"requested": mode, "method": how, "flash_ids": flash}
        if how == "mode":
            out["target"] = flash[0] if flash else cid
        self.torch_on = how != "off"
        return out

    # -- exposure / timing -------------------------------------------------------------------
    def exposure(self) -> tuple[int, int]:
        assert self.cam is not None
        lux = self.cam.illuminance(self.dev.boottime_s(), self.torch_on)
        return self.cam.auto_exposure(lux, self.max_exposure_ns)

    def sensor_fps(self) -> float:
        assert self.spec is not None
        exp, _ = self.exposure()
        return min(1e9 / self.cam.frame_duration_ns(exp), self.spec.stream_fps_cap)  # type: ignore[union-attr]

    def stream(self, ms: int) -> dict[str, Any]:
        """Preview stream for ``ms``: frame count and rate the app's callback sees."""
        assert self.spec is not None
        s = self.spec
        r = rng_for(self.app.seed, "stream", self.app.run_id, self.open_id)
        work = np.clip(r.normal(s.work_ms[0], s.work_ms[1], 4096), 3, None)
        fps = min(self.sensor_fps(), 1000.0 / float(work.mean())) * float(r.normal(1.0, 0.02))
        live_s = max(ms - s.stream_latency_ms, 0) / 1000.0
        frames = max(int(live_s * fps) + (1 if live_s > 0 else 0), 0)
        self.app.sleep(ms / 1000.0)
        self.stream_fps = fps
        w = work[:max(frames, 1)]
        return {"frames": frames, "elapsed_s": ms / 1000.0, "fps": fps if frames > 1 else 0.0, "capture_failures": 0,
                "work_ms_mean": float(w.mean()) if frames else 0.0, "work_ms_max": float(w.max()) if frames else 0.0}

    def burst_period_s(self) -> tuple[float, float]:
        s = self.spec
        assert s is not None
        if s.burst_fps:
            return 1.0 / s.burst_fps[0], s.burst_fps[1] / s.burst_fps[0] ** 2
        fps = min(self.sensor_fps(), 1000.0 / (s.work_ms[0] * 0.93))
        return 1.0 / fps, 0.03 / fps

    def timestamps(self, n: int, purpose: str) -> list[int]:
        period, sd = self.burst_period_s()
        r = rng_for(self.app.seed, "ts", purpose)
        t0 = self.dev.boottime_ns() + int(r.uniform(5e6, 30e6))
        ts = [t0]
        for _ in range(n - 1):
            ts.append(ts[-1] + int(max(period + r.normal(0, sd), period * 0.6) * 1e9))
        return ts

    def frame_meta(self, ts_ns: int) -> dict[str, Any]:
        assert self.cam is not None and self.spec is not None
        s = self.spec
        exp, iso = self.exposure()
        true_d, reported = self.cam.af_focus(self.app.world["distance_m"] * 1000.0, self.focus_d)
        if not s.reports_metadata:
            return {"focus": None, "af_mode": 4, "af_state": None, "exposure_ns": None, "frame_duration_ns": None,
                    "ois_mode": 0, "skew_ns": None, "iso": None, "_exp": exp, "_iso": iso, "_true_d": true_d}
        return {"focus": round(reported, 7), "af_mode": 0 if self.focus_d is not None else 4,
                "af_state": 0 if self.focus_d is not None else 2, "exposure_ns": exp,
                "frame_duration_ns": self.cam.frame_duration_ns(exp),
                "ois_mode": 0 if (self.ois_off or not s.ois) else 1, "skew_ns": s.skew_ns, "iso": iso,
                "_exp": exp, "_iso": iso, "_true_d": true_d}

    def burst(self, dir_dev: str, name: str, n: int, purpose: str, torch: Any = None,
              imu: bool = False) -> dict[str, Any]:
        """BurstRecorder: n consecutive I420 frames + preview.png + burst.json."""
        assert self.cam is not None and self.spec is not None
        s = self.spec
        n = max(1, min(int(n), 32))
        vfs = self.dev.vfs
        vfs.mkdir(dir_dev, parents=True)
        ts = self.timestamps(n, purpose)
        metas, sharp0 = [], None
        for k, t in enumerate(ts):
            m = self.frame_meta(t)
            luma = self.cam.capture(t / 1e9, m["_exp"], m["_iso"], m["_true_d"], self.torch_on)
            vfs.write(posixpath.join(dir_dev, f"frame_{k:02d}.yuv"), i420(luma, hash((purpose, k)) & 0xFFFF))
            if k == 0:
                sharp0 = sharpness(luma)
                vfs.write(posixpath.join(dir_dev, "preview.png"), png_gray(luma))
            metas.append(m)
        while self.dev.boottime_ns() < ts[-1]:
            self.app.sleep(0.01)
        fps = (n - 1) * 1e9 / (ts[-1] - ts[0]) if n > 1 else 0.0
        out = {"dir": name, "format": "I420", "width": s.width, "height": s.height, "frames_requested": n,
               "frames": n, "complete": True, "timestamps_ns": ts, "fps": fps, "sharpness_frame0": sharp0,
               "sharpness_roi": "centre half",
               "focus_distance_diopters": [m["focus"] for m in metas], "af_mode": [m["af_mode"] for m in metas],
               "af_state": [m["af_state"] for m in metas], "exposure_ns": [m["exposure_ns"] for m in metas],
               "frame_duration_ns": [m["frame_duration_ns"] for m in metas],
               "ois_mode": [m["ois_mode"] for m in metas],
               "rolling_shutter_skew_ns": [m["skew_ns"] for m in metas], "iso": [m["iso"] for m in metas],
               "torch": torch}
        self.app.write_json(posixpath.join(dir_dev, "burst.json"), out)
        out = dict(out)
        out["camera_id"] = self.open_id
        return out

    def window(self, ts_ns: int, meta: dict[str, Any]) -> tuple[int, int]:
        """Exposure window [start, end] ns of the centre row, as the app gates it."""
        s = self.spec
        assert s is not None
        if s.exposure_window_ms:
            return ts_ns + int(s.exposure_window_ms[0] * 1e6), ts_ns + int(s.exposure_window_ms[1] * 1e6)
        exp = meta["_exp"]
        return ts_ns, ts_ns + exp + s.skew_ns


class MicroscopeApp(VirtualApp):
    package = PKG
    label = "Microscope"

    def __init__(self, device):
        super().__init__(device)
        self.world: World = device.world
        self.rig = Rig(self.world)
        self.run_id = "interactive"
        self.seed = self.world.get("seed", 1)

    # -- helpers -------------------------------------------------------------------------------
    def provenance(self) -> dict[str, Any]:
        return {"twin": True, "profile": self.device.profile.root.name, "world": self.world.to_dict(),
                "time_scale": self.device.time_scale, "generator": "sim3d.twin.apps.microscope"}

    def write_json(self, path: str, obj: dict[str, Any], atomic: bool = False) -> None:
        text = json.dumps(obj, indent=2, default=_num)
        if atomic:
            self.device.vfs.write(path + ".tmp", text.encode())
            self.device.vfs.rename(path + ".tmp", path)
        else:
            self.device.vfs.write(path, text.encode())

    def imu_csv(self, t0_ns: int, t1_ns: int, rate: float = 500.0, accel_rate: float | None = None) -> bytes:
        ts, gyro, acc = self.rig.imu(t0_ns / 1e9, t1_ns / 1e9, rate, purpose=f"imu-{self.run_id}-{t0_ns}")
        lines = ["type,ts_ns,x,y,z"]
        step = max(int(round(rate / accel_rate)), 1) if accel_rate else 1
        for i in range(len(ts)):
            t = int(ts[i] * 1e9)
            lines.append(f"g,{t},{gyro[i, 0]:.7g},{gyro[i, 1]:.7g},{gyro[i, 2]:.7g}")
            if i % step == 0:
                lines.append(f"a,{t + 731},{acc[i, 0]:.7g},{acc[i, 1]:.7g},{acc[i, 2]:.7g}")
        return ("\n".join(lines) + "\n").encode()

    def gyro_stats(self, t0_ns: int, t1_ns: int, rate: float = 500.0) -> dict[str, Any]:
        ts, gyro, acc = self.rig.imu(t0_ns / 1e9, t1_ns / 1e9, rate, purpose=f"g-{t0_ns}")
        mag = np.linalg.norm(gyro, axis=1)
        return {"max": float(mag.max()) if len(mag) else None, "n": int(len(mag)),
                "gyro_mean": [float(v) for v in gyro.mean(0)], "accel_mean": [float(v) for v in acc.mean(0)],
                "accel_n": int(len(acc))}

    def cameras_from(self, intent: Intent, default_one: bool = True) -> list[str]:
        csv = intent.extras.get("cameras")
        if csv:
            return [c.strip() for c in str(csv).split(",") if c.strip()]
        one = intent.extras.get("camera")
        if one:
            return [str(one)]
        listed = self.device.camera_ids()
        return ["2"] if "2" in listed else ([listed[0]] if listed else [])

    @property
    def rear_ids(self) -> list[str]:
        phys = self.device.profile.camera.get("physics", {})
        return sorted(k for k, v in phys.items() if v.get("facing", "back") == "back")

    # -- entry point ---------------------------------------------------------------------------
    def run(self, intent: Intent) -> None:
        ex = intent.extras
        if "run_id" not in ex:
            self.log("I", TAG, "interactive viewer (no run_id); idling")
            self.stop_event.wait()
            return
        self.run_id = str(ex["run_id"])
        self.rig = Rig(self.world)
        self.log("I", TAG, f"run {self.run_id} extras={ex}")
        out_dir = self.files_dir
        try:
            if int(ex.get("scale_bursts", 0) or 0) > 0:
                self.scale_mode(ex, out_dir)
            elif int(ex.get("timing", 0) or 0) > 0:
                self.timing_mode(ex, out_dir)
            elif int(ex.get("sweep", 0) or 0) > 0:
                self.sweep_mode(ex, out_dir)
            elif int(ex.get("series", 0) or 0) > 0:
                self.series_mode(ex, out_dir)
            else:
                self.live_mode(ex, out_dir)
        except _Stopped:
            self.log("W", TAG, "run interrupted (force-stop)")
            return
        except Exception as e:  # MainActivity: runCatching around the non-live modes -> nothing written
            self.log("E", TAG, f"run {self.run_id} failed: {e!r}")
        self.log("I", TAG, f"run {self.run_id} finished")
        # finish(): the process stays cached but the activity is gone

    def sleep(self, seconds: float) -> bool:
        if not super().sleep(seconds):
            raise _Stopped()
        return True

    # -- live (RunMode) --------------------------------------------------------------------------
    def live_mode(self, ex: dict[str, Any], out_dir: str) -> None:
        st = Station(self)
        stream_ms = int(ex.get("stream_ms", 10_000))
        burst = int(ex.get("burst", 16))
        torch = str(ex.get("torch", "off"))
        st.ois_off = str(ex.get("ois", "")) == "off"
        report: dict[str, Any] = {
            "unit": "microscope-live", "run_id": self.run_id, "model": self.device.props.get("ro.product.model"),
            "android_release": self.device.props.get("ro.build.version.release", "13"), "listed_ids": st.listed,
            "rear_ids": self.rear_ids, "stream_ms": stream_ms, "burst_frames": burst, "torch": torch,
            "ois": "off" if st.ois_off else "camera default", "cameras": []}
        for cid in self.cameras_from_extras(ex):
            entry: dict[str, Any] = {"camera_id": cid}
            try:
                st.open(cid)
                assert st.spec is not None
                entry.update({"width": st.spec.width, "height": st.spec.height, "open_attempts": 1})
                entry["torch"] = st.set_torch(torch)
                entry["stream"] = st.stream(stream_ms)
                entry["burst"] = st.burst(posixpath.join(out_dir, "captures", f"{self.run_id}_cam{cid}"),
                                          f"{self.run_id}_cam{cid}", burst, f"{self.run_id}-{cid}", entry["torch"])
            except _Stopped:
                raise
            except Exception as e:
                entry["error"] = str(e)
            finally:
                st.close()
            report["cameras"].append(entry)
        report["sim3d_twin"] = self.provenance()
        self.write_json(posixpath.join(out_dir, f"microscope_live_{self.run_id}.json"), report, atomic=True)

    def cameras_from_extras(self, ex: dict[str, Any]) -> list[str]:
        return self.cameras_from(Intent(extras=ex))

    # -- series (SeriesMode) ----------------------------------------------------------------------
    def _next_pose(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        r = rng_for(self.seed, "pose", self.run_id, i)
        d = float(self.world["distance_m"]) * 1000.0 * r.uniform(0.75, 1.3)
        tilt = r.uniform(3, 30)
        az = r.uniform(0, 2 * math.pi)
        ang = np.radians([tilt * math.cos(az), tilt * math.sin(az), r.uniform(-20, 20)])
        pos = np.array([r.uniform(-0.12, 0.12) * d, r.uniform(-0.12, 0.12) * d, d])
        # aim at the target centre: shift so the optical axis roughly passes through the origin
        pos[0] += d * math.tan(ang[1]) * 0.9
        pos[1] -= d * math.tan(ang[0]) * 0.9
        return ang, pos

    def series_mode(self, ex: dict[str, Any], out_dir: str) -> None:
        st = Station(self)
        poses_n = int(ex.get("series", 0))
        burst_n = int(ex.get("burst", 4))
        still_ms = int(ex.get("still_ms", 1000))
        focus = ex.get("focus_diopters")
        focus = float(focus) if focus is not None and float(focus) >= 0 else None
        ois_default = str(ex.get("ois", "")) == "default"
        st.ois_off = not ois_default
        st.focus_d = focus
        cams = self.cameras_from_extras(ex)
        root = posixpath.join(out_dir, "captures", f"{self.run_id}_series")
        self.device.vfs.mkdir(root, parents=True)
        summary: dict[str, Any] = {
            "unit": "camera_calibration_series", "run_id": self.run_id,
            "model": self.device.props.get("ro.product.model"), "cameras": cams, "poses_requested": poses_n,
            "still_ms": still_ms, "still_rad_s": STILL_RAD_S, "moved_rad_s": MOVED_RAD_S, "focus_diopters": focus,
            "ois": "camera default" if ois_default else "off", "gyroscope": True, "end": "in progress", "poses": []}
        auto = self.world.get("pose_change", "auto") == "auto"
        for i in range(poses_n):
            now = self.device.boottime_s()
            if i > 0:
                if not auto:
                    self.sleep(180.0)
                    summary["end"] = f"no movement after pose {i - 1}"
                    break
                ang, pos = self._next_pose(i)
                self.rig.move_to(now + 0.4, 1.4, ang, pos)
                self.sleep(1.8)
            elif auto and poses_n > 1:
                ang, pos = self._next_pose(0)
                self.rig.move_to(now, 0.8, ang, pos)
                self.sleep(1.0)
            self.sleep(still_ms / 1000.0)
            pose_dir = f"pose_{i:02d}"
            t0 = self.device.boottime_ns()
            bursts, cam_meta = {}, {}
            for cid in cams:
                try:
                    st.open(cid)
                    st.stream(400)
                    b = st.burst(posixpath.join(root, pose_dir, f"cam{cid}"), f"{pose_dir}/cam{cid}", burst_n,
                                 f"{self.run_id}-{i}-{cid}")
                    bursts[cid] = f"{pose_dir}/cam{cid}"
                    cam_meta[cid] = {"frames": b["frames"], "focus_diopters": b["focus_distance_diopters"][0],
                                     "af_mode": b["af_mode"][0], "exposure_ns": b["exposure_ns"][0],
                                     "ois_mode": b["ois_mode"][0]}
                except _Stopped:
                    raise
                except Exception as e:
                    cam_meta[cid] = {"error": str(e)}
                finally:
                    st.close()
            t1 = self.device.boottime_ns()
            g = self.gyro_stats(t0, t1, rate=50.0)
            summary["poses"].append({
                "index": i, "dir": pose_dir, "status": "ok" if (g["max"] or 0) <= MOVED_RAD_S else "moved",
                "gyro_max_rad_s": g["max"], "accel_mean": g["accel_mean"], "gyro_mean": g["gyro_mean"],
                "accel_samples": g["accel_n"], "capture_s": (t1 - t0) / 1e9, "bursts": bursts, "cameras": cam_meta})
            self.write_json(posixpath.join(root, "series.json"), summary)
        if summary["end"] == "in progress":
            summary["end"] = "completed"
        summary["sim3d_twin"] = self.provenance()
        self.write_json(posixpath.join(root, "series.json"), summary)
        self.write_json(posixpath.join(out_dir, f"microscope_series_{self.run_id}.json"), summary, atomic=True)

    # -- sweep (SweepMode) -------------------------------------------------------------------------
    def sweep_mode(self, ex: dict[str, Any], out_dir: str) -> None:
        st = Station(self)
        want = int(ex.get("sweep", 0))
        gates = {}
        for part in str(ex.get("gate_rad_s", "0:0.04,2:0.02")).split(","):
            k, v = part.split(":")
            gates[k.strip()] = float(v)
        bw = ex.get("bridge_window_ms")
        bridge = [float(x) for x in str(bw).split(",")] if bw else None
        max_exp_us = int(ex.get("max_exposure_us", 0) or 0)
        st.max_exposure_ns = max_exp_us * 1000 if max_exp_us > 0 else None
        focus = ex.get("focus_diopters")
        focus = float(focus) if focus is not None and float(focus) >= 0 else None
        st.focus_d = focus
        st.ois_off = str(ex.get("ois", "")) != "default"
        cams = self.cameras_from_extras(ex)
        for c in cams:
            if c not in gates:
                raise RuntimeError(f"java.lang.IllegalArgumentException: no gyro gate for camera {c}")
        root = posixpath.join(out_dir, "captures", f"{self.run_id}_series")
        self.device.vfs.mkdir(root, parents=True)
        t_start = self.device.boottime_ns()
        per_camera: dict[str, Any] = {}
        poses: list[dict[str, Any]] = []
        end = "completed"
        auto = self.world.get("pose_change", "auto") == "auto"
        for cid in cams:
            st.open(cid)
            assert st.spec is not None and st.cam is not None
            st.stream(500)
            exp0, iso0 = st.exposure()
            exposure_info = None
            if st.spec.reports_metadata:
                exposure_info = {"max_exposure_ns": st.max_exposure_ns, "ae_exposure_ns": exp0, "ae_iso": iso0,
                                 "action": "manual" if st.max_exposure_ns else "none: AE within the cap",
                                 "exposure_ns": exp0, "iso": iso0, "iso_wanted": iso0}
            kept, rejected = 0, {"gyro": 0, "samples": 0, "gap": 0}
            cand_g: list[float] = []
            lags: list[float] = []
            last_kept = -10**18
            t_cam0 = self.device.boottime_ns()
            deadline = t_cam0 + int(300e9)
            period = 1.0 / max(st.stream_fps or 15.0, 1.0)
            r = rng_for(self.seed, "sweep", self.run_id, cid)
            next_move = self.device.boottime_s() + 0.5
            while kept < want:
                now_s = self.device.boottime_s()
                if now_s * 1e9 > deadline:
                    end = f"camera {cid}: {kept} of {want} frames in 300 s"
                    break
                if auto and now_s >= next_move:  # the simulated hand moves to a new view
                    ang, pos = self._next_pose(int(now_s * 10))
                    self.rig.move_to(now_s, 0.7, ang, pos)
                    next_move = now_s + 0.7 + r.uniform(1.0, 2.0)
                self.sleep(period)
                ts = self.device.boottime_ns() - int(r.uniform(0, period * 1e9))
                meta = st.frame_meta(ts)
                if st.spec.exposure_window_ms:
                    a, b = bridge if bridge else (-150.0, 0.0)
                    pad = 10.0 if bridge else 0.0
                    w0, w1 = ts + int((a - pad) * 1e6), ts + int((b + pad) * 1e6)
                else:
                    w0, w1 = ts - GATE_PAD_NS, ts + meta["_exp"] + st.spec.skew_ns + GATE_PAD_NS
                g = self.gyro_stats(w0, w1)
                if g["n"] < 4:
                    rejected["samples"] += 1
                    continue
                cand_g.append(round(g["max"], 4))
                if g["max"] > gates[cid]:
                    rejected["gyro"] += 1
                    continue
                if (ts - last_kept) / 1e6 < MIN_GAP_MS:
                    rejected["gap"] += 1
                    continue
                last_kept = ts
                vdir = f"cam{cid}/v{kept:03d}"
                luma = st.cam.capture(ts / 1e9, meta["_exp"], meta["_iso"], meta["_true_d"], st.torch_on)
                d = posixpath.join(root, vdir)
                self.device.vfs.mkdir(d, parents=True)
                self.device.vfs.write(posixpath.join(d, "frame_00.yuv"), luma.tobytes())
                self.write_json(posixpath.join(d, "burst.json"),
                                {"format": "Y", "width": st.spec.width, "height": st.spec.height, "frames": 1,
                                 "timestamps_ns": [ts]})
                lag = float(r.normal(*st.spec.arrival_lag_ms))
                lags.append(max(lag, 1.0))
                poses.append({"index": len(poses), "camera": cid, "dir": vdir, "status": "ok", "ts_ns": ts,
                              "gate_window_ns": [w0, w1], "gyro_max_rad_s": g["max"], "gyro_samples": g["n"],
                              "gyro_mean": g["gyro_mean"], "accel_mean": g["accel_mean"], "bursts": {cid: vdir},
                              "cameras": {cid: {"focus_diopters": meta["focus"], "af_mode": meta["af_mode"],
                                                "exposure_ns": meta["exposure_ns"], "iso": meta["iso"],
                                                "rolling_shutter_skew_ns": meta["skew_ns"],
                                                "ois_mode": meta["ois_mode"],
                                                "timing": "bridge stamp at delivery" if st.spec.exposure_window_ms
                                                else "sensor start of exposure"}}})
                kept += 1
            lags_sorted = sorted(lags) or [0.0]
            per_camera[cid] = {"kept": kept, "seconds": (self.device.boottime_ns() - t_cam0) / 1e9,
                               "rejected": rejected, "candidate_gyro_max_rad_s": cand_g[-200:],
                               "arrival_lag_ms": {"median": lags_sorted[len(lags_sorted) // 2],
                                                  "min": lags_sorted[0], "max": lags_sorted[-1]},
                               "gate_rad_s": gates[cid]}
            if exposure_info:
                per_camera[cid] = {"exposure": exposure_info, **per_camera[cid]}
            st.close()
            if end != "completed":
                break
        t_end = self.device.boottime_ns()
        self.device.vfs.write(posixpath.join(root, "imu.csv"), self.imu_csv(t_start, t_end))
        summary = {"unit": "camera_calibration_series", "capture": "hand-held sweep", "run_id": self.run_id,
                   "model": self.device.props.get("ro.product.model"), "cameras": cams, "frames_requested": want,
                   "gate_rad_s": gates, "gate_pad_ns": GATE_PAD_NS, "min_gap_ms": MIN_GAP_MS,
                   "max_exposure_ns": st.max_exposure_ns, "bridge_window_ms": bridge, "focus_diopters": focus,
                   "ois": "off" if st.ois_off else "camera default", "gyroscope": True, "imu_log": "imu.csv",
                   "per_camera": per_camera, "end": end, "poses": poses, "sim3d_twin": self.provenance()}
        self.write_json(posixpath.join(root, "series.json"), summary)
        self.write_json(posixpath.join(out_dir, f"microscope_series_{self.run_id}.json"), summary, atomic=True)

    # -- timing (TimingMode) -----------------------------------------------------------------------
    def timing_mode(self, ex: dict[str, Any], out_dir: str) -> None:
        """Vibration pulses during a stream; per-frame sharpness and diff (reduced-order model: one
        rendered reference frame, then blur/shift from the gyro over each frame's exposure)."""
        st = Station(self)
        seconds = int(ex.get("timing", 0))
        max_exp_us = int(ex.get("max_exposure_us", 0) or 0)
        st.max_exposure_ns = max_exp_us * 1000 if max_exp_us > 0 else None
        cams = self.cameras_from_extras(ex)
        root = posixpath.join(out_dir, "captures", f"{self.run_id}_timing")
        self.device.vfs.mkdir(root, parents=True)
        t_start = self.device.boottime_ns()
        out: dict[str, Any] = {"unit": "frame_timing", "run_id": self.run_id,
                               "model": self.device.props.get("ro.product.model"), "imu_log": "imu.csv",
                               "cameras": {}}
        for cid in cams:
            st.open(cid)
            assert st.spec is not None and st.cam is not None
            st.stream(500)
            exp, iso = st.exposure()
            r = rng_for(self.seed, "timing", self.run_id, cid)
            t0 = self.device.boottime_s()
            pulses = []
            t = t0 + 0.5
            while t < t0 + seconds - 0.2:
                pulses.append(t)
                self.rig.vibrate(t, 0.060)
                t += 0.060 + r.uniform(0.35, 0.8)
            fps = st.stream_fps or 20.0
            frame_ts = []
            t = t0 + 0.05
            while t < t0 + seconds:
                frame_ts.append(t)
                t += 1.0 / fps * float(r.normal(1.0, 0.03))
            meta0 = st.frame_meta(int(frame_ts[0] * 1e9))
            ref = st.cam.capture(frame_ts[0], meta0["_exp"], meta0["_iso"], meta0["_true_d"], st.torch_on)
            s_ref = sharpness(ref)
            fx = st.spec.fx_at(meta0["_true_d"])[0]
            frames = []
            prev_shift = None
            n_meta = len(frame_ts)
            ois_k = 0.1 if (st.spec.ois and not st.ois_off) else 1.0
            for k, tf in enumerate(frame_ts):
                ts_ns = int(tf * 1e9)
                if st.spec.exposure_window_ms:  # bridged camera: one effective window per frame
                    wins = [st.window(ts_ns, meta0)]
                else:
                    # rolling shutter: row r/h is exposed over [r/h skew, r/h skew + exposure] after the
                    # stamp; the sharpness metric sees the centre half of the rows (r/h in 1/4..3/4)
                    wins = [(ts_ns + int(f * st.spec.skew_ns), ts_ns + int(f * st.spec.skew_ns) + meta0["_exp"])
                            for f in np.linspace(0.25, 0.75, 5)]
                gain = 0.0
                for w0, w1 in wins:
                    rate = self.rig.state(np.linspace(w0 / 1e9, w1 / 1e9, 16))["rate"]
                    blur_px = fx * float(np.linalg.norm(rate, axis=0).mean()) * (w1 - w0) / 1e9 * ois_k
                    gain += 1 / (1 + (blur_px / 0.9) ** 2) / len(wins)
                w0, w1 = wins[0][0], wins[-1][1]
                shift = fx * self.rig.state(np.array([(w0 + w1) / 2e9]))["jitter"][:2, 0]
                sharp = s_ref * gain * float(r.normal(1.0, 0.01))
                diff = None if prev_shift is None else float(
                    0.6 * np.linalg.norm(shift - prev_shift) + abs(r.normal(0.35, 0.05)))
                prev_shift = shift
                recent = k >= n_meta - 120
                frames.append({"ts_ns": ts_ns, "sharpness": sharp, "diff": diff,
                               "exposure_ns": meta0["exposure_ns"] if recent else None,
                               "skew_ns": meta0["skew_ns"] if recent else None})
            while self.device.boottime_s() < t0 + seconds:
                self.sleep(0.05)
            cmd_ns = [int((p - float(r.uniform(0.002, 0.006))) * 1e9) for p in pulses]
            exposure = None
            if st.spec.reports_metadata:
                exposure = {"max_exposure_ns": st.max_exposure_ns, "ae_exposure_ns": exp, "ae_iso": iso,
                            "action": "manual" if st.max_exposure_ns else "none: AE within the cap",
                            "exposure_ns": exp, "iso": iso, "iso_wanted": iso}
            out["cameras"][cid] = {"vibrator": True, "pulse_ms": 60, "pulse_command_ns": cmd_ns,
                                   "exposure": exposure, "frames": frames}
            st.close()
        t_end = self.device.boottime_ns()
        self.device.vfs.write(posixpath.join(root, "imu.csv"), self.imu_csv(t_start, t_end))
        out["sim3d_twin"] = self.provenance()
        self.write_json(posixpath.join(root, "timing.json"), out)
        self.write_json(posixpath.join(out_dir, f"microscope_timing_{self.run_id}.json"), out)

    # -- scale (ScaleSave) -------------------------------------------------------------------------
    def scale_mode(self, ex: dict[str, Any], out_dir: str) -> None:
        st = Station(self)
        n = int(ex.get("scale_bursts", 0))
        gap_ms = int(ex.get("gap_ms", 5000))
        st.ois_off = True
        st.focus_d = None
        st.open("0")
        assert st.spec is not None and st.cam is not None
        st.stream(1000)
        root = posixpath.join(out_dir, "captures", f"{self.run_id}_scale")
        dists = self.world.get("scale_distances_m") or [0.095 + 0.105 * k / max(n - 1, 1) for k in range(n)]
        base_world = dict(self.world.data)
        bursts = []
        fx0, d0, off = 1136.5, 2.5, 0.824
        width = st.spec.width
        pitch = 5.645 / width
        v0 = fx0 * width / 1440 * pitch
        focal = 1.0 / (1.0 / v0 + (d0 + off) / 1000.0)
        try:
            for i in range(n):
                self.sleep(gap_ms / 1000.0)
                self.world.data["distance_m"] = float(dists[i % len(dists)])
                self.world.version += 1
                self.rig = Rig(self.world)
                st.cam.rig = self.rig
                bdir = posixpath.join(root, f"b{i:02d}")
                t0 = self.device.boottime_ns() - 300_000_000
                b = st.burst(bdir, f"b{i:02d}", 16, f"{self.run_id}-scale-{i}", None)
                t1 = self.device.boottime_ns() + 100_000_000
                self.device.vfs.write(posixpath.join(bdir, "imu.csv"), self.imu_csv(t0, t1))
                frames = []
                for k, t in enumerate(b["timestamps_ns"]):
                    d = b["focus_distance_diopters"][k]
                    dt = d + off if d and d > 0 else None
                    fxp = None
                    um = None
                    if dt is not None:
                        inv = 1.0 / focal - dt / 1000.0
                        if inv > 0:
                            fxp = (1.0 / inv) / pitch
                            um = 1e6 / (dt * fxp)
                    exp = b["exposure_ns"][k] or 0
                    skew = b["rolling_shutter_skew_ns"][k] or 0
                    g = self.gyro_stats(t - GATE_PAD_NS, t + exp + skew + GATE_PAD_NS)
                    frames.append({"ts_ns": t, "focus_diopters": d, "focus_true_diopters": dt, "fx_px": fxp,
                                   "um_per_px": um, "gyro_max_rad_s": g["max"]})
                scale = {"camera_id": "0", "width": width, "height": st.spec.height,
                         "model": "thin-lens-breathing-2-focus-offset", "calibrated": True, "reason": None,
                         "calibration_runs": ["20261115_155558-d0aa", "20261115_163037-f2e7"], "fx0_px": fx0,
                         "d0_diopters": d0, "focus_offset_diopters": off, "focus_offset_run": "20261115_190102-7738",
                         "focal_mm": focal, "pitch_mm": pitch, "frames": frames}
                self.write_json(posixpath.join(bdir, "scale.json"), scale)
                bursts.append({"dir": f"b{i:02d}", "frames": b["frames"], "complete": b["complete"], "scale": scale})
        finally:
            self.world.data.update(base_world)
            self.world.version += 1
            st.close()
        report = {"run_id": self.run_id, "unit": "microscope_scale", "camera_id": "0", "ois": "off",
                  "af": "camera default (continuous)", "folder": f"{self.run_id}_scale", "bursts": bursts,
                  "sim3d_twin": self.provenance()}
        self.write_json(posixpath.join(out_dir, f"microscope_scale_{self.run_id}.json"), report, atomic=True)


class _Stopped(Exception):
    pass
