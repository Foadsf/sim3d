"""Physics of the twin's cameras and motion sensors.

Everything a host tool can measure from the real phone is driven from here: images (ray-cast
target plane, Brown-Conrady distortion with the phone's calibrated coefficients, thin-lens defocus
with focus breathing, motion blur, vignetting, shot + read noise, PRNU, the HAL1 bridge's temporally
correlated noise, gamma, I420), capture metadata (AE exposure/ISO, AF focus with the measured
0.824 D bias, rolling-shutter skew, OIS mode), frame timing (stream/burst rates, timestamp jitter,
arrival lag) and the gyroscope/accelerometer streams on the same CLOCK_BOOTTIME base.

All randomness is seeded from (world seed, camera id, purpose), so a run is reproducible.
Parameters come from ``profiles/<model>/camera.json``; each carries its source.
"""
from __future__ import annotations

import collections
import hashlib
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import ndimage

from sim3d.twin.world import World

G = 9.80665
GYRO_LSB_RAD_S = 0.035 * math.pi / 180   # LSM6DSL, +-1000 dps full scale
GYRO_NOISE_RAD_S = 4e-4


def rng_for(*parts: Any) -> np.random.Generator:
    h = hashlib.sha256("/".join(str(p) for p in parts).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:16], "little")))


# ------------------------------------------------------------------------------------------
# Camera specification
# ------------------------------------------------------------------------------------------
@dataclass
class CamSpec:
    id: str
    facing: str = "back"
    width: int = 1440
    height: int = 1080
    fx: float = 1136.5
    fy: float = 1136.8
    cx: float = 735.0
    cy: float = 536.0
    dist: tuple[float, float, float, float, float] = (0.15, -0.39, 0.0, 0.0, 0.0)
    f_mm: float = 4.39
    f_number: float = 1.7
    sensor_w_mm: float = 5.645
    calib_focus_true_d: float = 3.324   # focus (true diopters) at which fx was calibrated
    breathing: bool = True              # fx follows the thin-lens image distance
    focus_bias_d: float = 0.824         # reported = true - bias
    focus_scatter_d: float = 0.05
    min_focus_true_d: float = 10.824
    af: bool = True
    reports_metadata: bool = True       # False for the HAL1 bridge (camera 2)
    ois: bool = True
    psf_sigma_px: float = 0.55
    electrons_per_lux_s: float = 353.0
    full_well_e: float = 6000.0
    read_noise_e: float = 2.5
    prnu: float = 0.008
    temporal_rho: tuple[float, float] = (0.0, 0.0)   # (dark, lit) AR(1) noise correlation
    noise_spatial_sigma: float = 0.6
    iso_range: tuple[int, int] = (50, 1250)
    exposure_max_ns: int = 66_000_000
    exposure_fixed_ns: int | None = None
    frame_duration_min_ns: int = 33_333_000
    skew_ns: int = 31_998_455
    stream_fps_cap: float = 30.0
    work_ms: tuple[float, float] = (80.0, 8.0)       # app per-frame work (mean, sd) in stream mode
    burst_fps: tuple[float, float] | None = None     # override burst rate (mean, sd)
    stream_latency_ms: float = 250.0
    arrival_lag_ms: tuple[float, float] = (153.0, 12.0)
    exposure_window_ms: tuple[float, float] | None = None  # relative to the stamp (bridge)
    offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)  # position in the phone frame
    vignetting: float = 0.30
    notes: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_profile(cls, profile: Any, cam_id: str) -> "CamSpec":
        cams = (profile.camera or {}).get("physics", {})
        d = dict(cams.get(str(cam_id), {}))
        if not d:
            raise KeyError(f"camera {cam_id} has no physics model in profile {profile.root.name}")
        for k in ("dist", "temporal_rho", "iso_range", "work_ms", "burst_fps", "arrival_lag_ms",
                  "exposure_window_ms", "offset_mm"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        known = {f for f in cls.__dataclass_fields__}
        return cls(id=str(cam_id), **{k: v for k, v in d.items() if k in known and k != "id"})

    @property
    def pitch_mm(self) -> float:
        return self.sensor_w_mm / self.width

    def fx_at(self, focus_true_d: float) -> tuple[float, float]:
        """Focal length in px at a focus setting (thin lens: image distance grows as focus nears)."""
        if not self.breathing:
            return self.fx, self.fy
        v_cal = 1.0 / (1.0 / self.f_mm - self.calib_focus_true_d / 1000.0)
        v = 1.0 / (1.0 / self.f_mm - focus_true_d / 1000.0)
        s = v / v_cal
        return self.fx * s, self.fy * s


# ------------------------------------------------------------------------------------------
# Motion: how the phone moves (holder, tremor, sway, pose changes, vibrator) -> gyro, accel, pose
# ------------------------------------------------------------------------------------------
class Rig:
    """Phone orientation as small Euler angles (rad) about phone x, y, z over CLOCK_BOOTTIME seconds.

    World frame: target on the table in the X-Y plane, Z up. Base attitude: phone screen-up above
    the target, so the back cameras look straight down. ``tilt_deg`` and pose changes rotate it.
    """

    R_PC = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # cam axes in phone frame

    def __init__(self, world: World):
        self.world = world
        self.seed = world.get("seed", 1)
        self.poses: list[tuple[float, np.ndarray, np.ndarray]] = []  # (t, angles, position_mm)
        self.moves: list[tuple[float, float]] = []  # (t_start, t_end) of each transition
        self.vibrations: list[tuple[float, float]] = []
        r = rng_for(self.seed, "tremor")
        self.trem_f = r.uniform(7.5, 11.5, (3, 4))
        self.trem_p = r.uniform(0, 2 * np.pi, (3, 4))
        self.sway_f = r.uniform(0.15, 1.2, (3, 3))
        self.sway_p = r.uniform(0, 2 * np.pi, (3, 3))
        self.drift_f = r.uniform(0.05, 0.12, (3, 2))
        self.drift_p = r.uniform(0, 2 * np.pi, (3, 2))
        self.gyro_bias = r.normal(0, 0.0004, 3)  # residual after Android's gyro calibration
        self.acc_bias = r.normal(0, 0.02, 3)

    # -- base pose schedule ------------------------------------------------------------------
    def base_angles(self) -> np.ndarray:
        tx, ty = (list(self.world.get("tilt_deg", [0, 0])) + [0, 0])[:2]
        return np.radians([tx, ty, 0.0])

    def base_position(self) -> np.ndarray:
        return np.array([0.0, 0.0, float(self.world["distance_m"]) * 1000.0])

    def move_to(self, t_start: float, duration: float, angles: np.ndarray, position_mm: np.ndarray) -> None:
        if not self.poses:
            self.poses.append((-1e9, self.base_angles(), self.base_position()))
        self.poses.append((t_start + duration, np.asarray(angles, float), np.asarray(position_mm, float)))
        self.moves.append((t_start, t_start + duration))

    def vibrate(self, t_start: float, duration: float) -> None:
        self.vibrations.append((t_start, t_start + duration))

    def _base(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """angles (3,n), angular rate (3,n), position (3,n)."""
        n = t.size
        if not self.poses:
            a = np.repeat(self.base_angles()[:, None], n, 1)
            return a, np.zeros((3, n)), np.repeat(self.base_position()[:, None], n, 1)
        ang = np.repeat(self.poses[0][1][:, None], n, 1).astype(float)
        pos = np.repeat(self.poses[0][2][:, None], n, 1).astype(float)
        rate = np.zeros((3, n))
        for (t_prev_end, a_prev, p_prev), (t_end, a_new, p_new), (t0, t1) in zip(
                self.poses[:-1], self.poses[1:], self.moves):
            dur = max(t1 - t0, 1e-3)
            s = np.clip((t - t0) / dur, 0, 1)
            w = 0.5 - 0.5 * np.cos(np.pi * s)
            dw = np.where((s > 0) & (s < 1), 0.5 * np.pi * np.sin(np.pi * s) / dur, 0.0)
            after = t >= t0
            ang = np.where(after, a_prev[:, None] + (a_new - a_prev)[:, None] * w, ang)
            pos = np.where(after, p_prev[:, None] + (p_new - p_prev)[:, None] * w, pos)
            rate = rate + (a_new - a_prev)[:, None] * dw
        return ang, rate, pos

    def _jitter(self, t: np.ndarray, holder: str) -> tuple[np.ndarray, np.ndarray]:
        """Hand tremor + sway (handheld) or structure vibration (stand/tripod): angles, rates."""
        tt = t[None, None, :]
        if holder == "handheld":
            w_rms = float(self.world.get("tremor_rad_s", 0.06))
            om = 2 * np.pi * self.trem_f[:, :, None]
            # amplitude per component so the 3-axis RMS angular speed equals w_rms
            amp = w_rms / math.sqrt(3 * 4 / 2) / om
            ang = (amp * np.sin(om * tt + self.trem_p[:, :, None])).sum(1)
            rate = (amp * om * np.cos(om * tt + self.trem_p[:, :, None])).sum(1)
            sway = float(self.world.get("sway_mrad", 3.0)) * 1e-3 / math.sqrt(3)
            om2 = 2 * np.pi * self.sway_f[:, :, None]
            ang = ang + (sway * np.sin(om2 * tt + self.sway_p[:, :, None])).sum(1)
            rate = rate + (sway * om2 * np.cos(om2 * tt + self.sway_p[:, :, None])).sum(1)
        else:
            # sized so a still pose peaks at ~0.002 (stand) / ~0.004 (tripod) rad/s gyro norm, the
            # range of the real phone's tripod series poses (0.0014-0.0056)
            amp = 4e-6 if holder == "tripod" else 1.5e-6
            om = 2 * np.pi * self.trem_f[:, :, None] * 3
            ang = (amp * np.sin(om * tt + self.trem_p[:, :, None])).sum(1)
            rate = (amp * om * np.cos(om * tt + self.trem_p[:, :, None])).sum(1)
        for v0, v1 in self.vibrations:  # ERM vibrator: ~170 Hz buzz, strongest about phone z
            on = (t >= v0) & (t < v1)
            if on.any():
                om = 2 * np.pi * 170.0
                k = np.array([0.25, 0.25, 0.8])[:, None]
                env = on.astype(float)
                ang = ang + k / om * np.sin(om * t)[None] * env
                rate = rate + k * np.cos(om * t)[None] * env
        return ang, rate

    def ois_drift(self, t: np.ndarray, ois_on: bool) -> np.ndarray:
        """Slow image drift (rad) the OIS group adds on a still phone (burst-merge.md: ~0.5 px / 2 s
        with OIS, ~0.1 px with OIS off)."""
        a = 4e-4 if ois_on else 8e-5
        om = 2 * np.pi * self.drift_f[:, :, None]
        return (a * np.sin(om * t[None, None, :] + self.drift_p[:, :, None])).sum(1)

    def state(self, t: np.ndarray | float) -> dict[str, np.ndarray]:
        t = np.atleast_1d(np.asarray(t, float))
        holder = self.world.get("holder", "stand")
        ang, rate, pos = self._base(t)
        jang, jrate = self._jitter(t, holder)
        return {"t": t, "base": ang, "jitter": jang, "angles": ang + jang, "rate": rate + jrate, "pos": pos}

    @staticmethod
    def rot(angles: np.ndarray) -> np.ndarray:
        rx, ry, rz = angles
        cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        return Rz @ Ry @ Rx

    def imu(self, t0: float, t1: float, rate_hz: float = 500.0, purpose: str = "imu"
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(ts_s, gyro (n,3) rad/s, accel (n,3) m/s^2) between t0 and t1 (BOOTTIME seconds)."""
        n = max(int((t1 - t0) * rate_hz), 1)
        r = rng_for(self.seed, purpose, round(t0, 3))
        ts = t0 + (np.arange(n) + r.uniform(0, 0.1, n)) / rate_hz
        st = self.state(ts)
        # LSM6DSL at +-1000 dps: 35 mdps/LSB (6.109e-4 rad/s, measured in real imu.csv); tripod poses
        # peak at 0.0014-0.0056 rad/s norm on the real phone, so the white noise is ~0.4 mrad/s/axis.
        gyro = st["rate"].T + self.gyro_bias + r.normal(0, GYRO_NOISE_RAD_S, (n, 3))
        gyro = np.round(gyro / GYRO_LSB_RAD_S) * GYRO_LSB_RAD_S
        acc = np.empty((n, 3))
        for i in range(n):
            R = self.rot(st["angles"][:, i])
            acc[i] = R.T @ np.array([0.0, 0.0, G])
        acc += self.acc_bias + r.normal(0, 0.015, (n, 3))
        return ts, gyro, acc


# ------------------------------------------------------------------------------------------
# Scenes: reflectance textures in target millimetres
# ------------------------------------------------------------------------------------------
def _hash2(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + seed * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF).astype(np.float32) / 65535.0


def value_noise(x: np.ndarray, y: np.ndarray, scale: float, seed: int) -> np.ndarray:
    xs, ys = x / scale, y / scale
    ix, iy = np.floor(xs), np.floor(ys)
    fx, fy = xs - ix, ys - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _hash2(ix, iy, seed), _hash2(ix + 1, iy, seed)
    c, d = _hash2(ix, iy + 1, seed), _hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


def value_noise_grid(gx: np.ndarray, gy: np.ndarray, scale: float, seed: int) -> np.ndarray:
    """``value_noise`` on ``meshgrid(gx, gy)``: hash only the lattice, interpolate separably."""
    xs, ys = np.asarray(gx, np.float64) / scale, np.asarray(gy, np.float64) / scale
    ix, iy = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = (xs - ix).astype(np.float32), (ys - iy).astype(np.float32)
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    lx, ly = np.arange(ix.min(), ix.max() + 2), np.arange(iy.min(), iy.max() + 2)
    LX, LY = np.meshgrid(lx, ly)
    lat = _hash2(LX, LY, seed)
    cx, cy = ix - lx[0], iy - ly[0]
    a, b = lat[np.ix_(cy, cx)], lat[np.ix_(cy, cx + 1)]
    top = a + (b - a) * fx[None, :]
    a, b = lat[np.ix_(cy + 1, cx)], lat[np.ix_(cy + 1, cx + 1)]
    bot = a + (b - a) * fx[None, :]
    return top + (bot - top) * fy[:, None]


def usaf_rects(width_mm: float) -> list[tuple[float, float, float, float]]:
    """Bars of a USAF-1951-style chart on a ``width_mm`` x ``0.8 width_mm`` card, in mm.

    One column per group (elements 1..6 stacked along Y), from the coarsest group whose column
    fits the card down to group 7 (228 lp/mm); every bar lies on the card."""
    W, H = width_mm, 0.8 * width_mm
    margin = 0.04 * W

    def col(g: int) -> tuple[float, float]:  # (width, height) of a group's column
        ws = [1 / (2 * 2 ** (g + (e - 1) / 6)) for e in range(1, 7)]
        return max(12 * w for w in ws), sum(7 * w for w in ws) + 0.3 * 5

    g0 = next(g for g in range(-4, 8) if col(g)[1] <= H - 2 * margin and col(g)[0] <= W / 3)
    rects = []
    x_cursor = -W / 2 + margin
    for g in range(g0, 8):
        cw, _ = col(g)
        if x_cursor + cw > W / 2 - margin:
            break
        y_cursor = -H / 2 + margin
        for e in range(1, 7):
            w = 1 / (2 * 2 ** (g + (e - 1) / 6))
            L = 5 * w
            for k in range(3):  # horizontal bars
                rects.append((x_cursor, y_cursor + 2 * k * w, x_cursor + L, y_cursor + 2 * k * w + w))
            for k in range(3):  # vertical bars
                x0 = x_cursor + L + 2 * w + 2 * k * w
                rects.append((x0, y_cursor, x0 + w, y_cursor + L))
            y_cursor += L + 2 * w + 0.3
        x_cursor += cw + max(0.6, cw * 0.15)
    return rects


@lru_cache(maxsize=4)
def _charuco_bitmap(px_per_mm: float) -> tuple[np.ndarray, float, float] | None:
    try:
        import cv2
    except ImportError:
        return None
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    board = cv2.aruco.CharucoBoard((10, 8), 20.0, 14.0, d)
    img = board.generateImage((int(200 * px_per_mm), int(160 * px_per_mm)), marginSize=0)
    return img.astype(np.float32) / 255.0, 200.0, 160.0


def _load_image(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        a = np.load(path).astype(np.float32)
    else:
        try:
            import cv2
            a = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if a is None:
                raise FileNotFoundError(path)
            a = a.astype(np.float32)
        except ImportError:
            from PIL import Image  # type: ignore
            a = np.asarray(Image.open(path).convert("L"), np.float32)
    return a / max(float(a.max()), 1.0)


def scene_reflectance(world: World, X: np.ndarray, Y: np.ndarray,
                      grid: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Reflectance (0..1) at target-plane points (mm; origin at the target centre).

    ``grid=(gx, gy)`` says X, Y are ``meshgrid(gx, gy)`` (sorted axes): vector scenes then fill
    rectangles by slicing instead of masking the whole array per bar."""
    seed = int(world.get("seed", 1))
    scene = world["scene"]
    W = world.target_width_mm

    def vn(scale: float, s: int) -> np.ndarray:
        return value_noise_grid(grid[0], grid[1], scale, s) if grid is not None else value_noise(X, Y, scale, s)

    bg = 0.30 + 0.06 * (vn(3.0, seed + 7) - 0.5) + 0.03 * (vn(0.4, seed + 8) - 0.5)
    if scene == "flat":
        return (0.5 + 0.004 * (vn(0.2, seed) - 0.5)).astype(np.float32)
    inside_w = np.abs(X) <= W / 2
    if scene == "usaf1951":
        H = W * 0.8
        inside = inside_w & (np.abs(Y) <= H / 2)
        out = np.where(inside, 0.85, bg).astype(np.float32)
        for x0, y0, x1, y1 in usaf_rects(W):
            if grid is not None:
                gx, gy = grid
                c0, c1 = np.searchsorted(gx, [x0, x1])
                r0, r1 = np.searchsorted(gy, [y0, y1])
                out[r0:r1, c0:c1] = 0.05
            else:
                out[(X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)] = 0.05
        return out
    if scene == "checkerboard":
        sq = 20.0
        bw, bh = 10 * sq, 8 * sq
        board = (np.abs(X) <= bw / 2) & (np.abs(Y) <= bh / 2)
        chk = ((np.floor((X + bw / 2) / sq) + np.floor((Y + bh / 2) / sq)) % 2 == 0)
        page = inside_w & (np.abs(Y) <= W * 0.707 / 2)
        return np.where(board, np.where(chk, 0.05, 0.85), np.where(page, 0.85, bg)).astype(np.float32)
    if scene == "charuco":
        bm = _charuco_bitmap(8.0)
        if bm is None:  # no OpenCV: fall back to the checkerboard geometry
            w2 = World(dict(world.data, scene="checkerboard"))
            return scene_reflectance(w2, X, Y)
        img, bw, bh = bm
        # The target plane is seen from +Z, so the top of a page is +Y (image row 0 = largest Y);
        # sampling rows along +Y would show the camera a mirrored board that ArUco cannot decode.
        # width_mm scales the whole page: 297 = A4 board (20 mm squares); 108.0 gives the
        # 7.275 mm squares of android-instruments' 20 px screen target.
        k = W / 297.0
        page = (np.abs(X) <= W / 2) & (np.abs(Y) <= 210 * k / 2)
        bx = (X + W / 2) / k - 12.0          # board origin on the page as in make_target.default_spec
        by = (210 * k / 2 - Y) / k - 20.0    # page coordinates run top-down
        r = by * img.shape[0] / bh
        c = bx * img.shape[1] / bw
        val = ndimage.map_coordinates(img, [r.ravel(), c.ravel()], order=1, cval=1.0).reshape(X.shape)
        return np.where(page, 0.05 + 0.8 * val, bg).astype(np.float32)
    if scene == "speckle":
        v = (0.45 * vn(2.0, seed) + 0.3 * vn(0.5, seed + 1)
             + 0.25 * vn(0.12, seed + 2))
        v = np.clip((v - 0.5) * 2.2 + 0.5, 0.03, 0.95)
        return np.where(inside_w & (np.abs(Y) <= W / 2), v, bg).astype(np.float32)
    if scene == "paper":
        page = inside_w & (np.abs(Y) <= W * 1.414 / 2)
        fibre = 0.86 + 0.04 * (vn(0.08, seed) - 0.5) + 0.03 * (vn(1.0, seed + 3) - 0.5)
        cw, ch = 2.2, 4.5
        ix, iy = np.floor(X / cw), np.floor(Y / ch)
        lx, ly = X / cw - ix, Y / ch - iy
        h1, h2 = _hash2(ix, iy, seed + 11), _hash2(ix, iy, seed + 12)
        glyph = (h1 > 0.18) & (ly > 0.25) & (ly < 0.75) & (lx > 0.1) & (lx < 0.85) & (
            (np.abs(lx - 0.15 - 0.6 * h2) < 0.08) | (np.abs(ly - 0.5) < 0.04) | (np.abs(lx - 0.75) < 0.06))
        line_gap = (np.floor(Y / ch) % 7 == 6)
        return np.where(page, np.where(glyph & ~line_gap, 0.08, fibre), bg).astype(np.float32)
    if scene == "slanted_edge":
        a = math.radians(5.0)
        inside = inside_w & (np.abs(Y) <= W / 2)
        return np.where(inside, np.where(X * math.cos(a) + Y * math.sin(a) > 0, 0.8, 0.08), bg).astype(np.float32)
    if scene == "image":
        img = _load_image(str(world["scene_image"]))
        h_mm = W * img.shape[0] / img.shape[1]
        r = (h_mm / 2 - Y) * img.shape[0] / h_mm  # image row 0 is the top (+Y), see charuco
        c = (X + W / 2) * img.shape[1] / W
        val = ndimage.map_coordinates(img, [r.ravel(), c.ravel()], order=1, cval=-1).reshape(X.shape)
        return np.where(val >= 0, val, bg).astype(np.float32)
    raise ValueError(f"unknown scene {scene}")


# ------------------------------------------------------------------------------------------
# Renderer
# ------------------------------------------------------------------------------------------
_TEX_CACHE: "collections.OrderedDict[tuple, tuple[np.ndarray, float, float, float]]" = collections.OrderedDict()
_TEX_LOCK = threading.Lock()


class Camera:
    """One physical camera of the twin: renders frames and produces their capture metadata."""

    def __init__(self, spec: CamSpec, world: World, rig: Rig):
        self.spec = spec
        self.world = world
        self.rig = rig
        self._rays: dict[tuple, np.ndarray] = {}
        self._tex: dict[tuple, tuple[np.ndarray, float, float, float]] = {}
        r = rng_for(world.get("seed", 1), "prnu", spec.id)
        self.prnu = (1 + spec.prnu * r.standard_normal((spec.height, spec.width))).astype(np.float32)
        self._noise_prev: np.ndarray | None = None
        self.ois_on = True
        self.frame_index = 0
        self._ae: tuple[int, int] | None = None

    # -- geometry ------------------------------------------------------------------------------
    def rays(self, fx: float, fy: float) -> np.ndarray:
        """Undistorted normalized coordinates (2, H, W) of every pixel centre (cached)."""
        key = (round(fx, 1), round(fy, 1))
        if key not in self._rays:
            s = self.spec
            u, v = np.meshgrid(np.arange(s.width, dtype=np.float64), np.arange(s.height, dtype=np.float64))
            xd, yd = (u - s.cx) / fx, (v - s.cy) / fy
            k1, k2, p1, p2, k3 = s.dist
            x, y = xd.copy(), yd.copy()
            for _ in range(8):
                r2 = x * x + y * y
                rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                x = (xd - dx) / rad
                y = (yd - dy) / rad
            self._rays = {key: np.stack([x, y]).astype(np.float32)}
        return self._rays[key]

    def project(self, R_wc: np.ndarray, C_w: np.ndarray, fx: float, fy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Target-plane coordinates (mm) seen by every pixel; also the ray length (for falloff)."""
        xy = self.rays(fx, fy)
        dx = R_wc[0, 0] * xy[0] + R_wc[0, 1] * xy[1] + R_wc[0, 2]
        dy = R_wc[1, 0] * xy[0] + R_wc[1, 1] * xy[1] + R_wc[1, 2]
        dz = R_wc[2, 0] * xy[0] + R_wc[2, 1] * xy[1] + R_wc[2, 2]
        dz = np.where(dz < -1e-6, dz, -1e-6)
        lam = -C_w[2] / dz
        return C_w[0] + lam * dx, C_w[1] + lam * dy, lam

    def texture(self, X: np.ndarray, Y: np.ndarray, texel: float) -> tuple[np.ndarray, float, float, float]:
        x0, x1 = float(np.percentile(X, 0.5)), float(np.percentile(X, 99.5))
        y0, y1 = float(np.percentile(Y, 0.5)), float(np.percentile(Y, 99.5))
        pad = 0.15 * max(x1 - x0, y1 - y0)
        x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
        texel = max(texel, (x1 - x0) / 4096, (y1 - y0) / 4096)
        texel = 2.0 ** (math.floor(math.log2(texel) * 4) / 4)  # quarter-octave steps: reuse across distances
        q = 20.0
        wd = self.world.data
        key = (wd["scene"], wd.get("scene_image"), wd.get("width_mm"), wd.get("seed", 1), round(texel, 6),
               math.floor(x0 / q), math.floor(y0 / q), math.ceil(x1 / q), math.ceil(y1 / q))
        if key in _TEX_CACHE:
            _TEX_CACHE.move_to_end(key)
            return _TEX_CACHE[key]
        with _TEX_LOCK:
            x0, y0 = math.floor(x0 / q) * q, math.floor(y0 / q) * q
            x1, y1 = math.ceil(x1 / q) * q, math.ceil(y1 / q) * q
            ss = 2  # supersample the vector scenes, then box-filter
            gx = x0 + (np.arange(int((x1 - x0) / texel * ss)) + 0.5) * texel / ss
            gy = y0 + (np.arange(int((y1 - y0) / texel * ss)) + 0.5) * texel / ss
            GX, GY = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
            tex = scene_reflectance(self.world, GX, GY, grid=(gx, gy))
            del GX, GY
            h, w = (tex.shape[0] // ss) * ss, (tex.shape[1] // ss) * ss
            tex = tex[:h, :w].reshape(h // ss, ss, w // ss, ss).mean((1, 3)).astype(np.float32)
            _TEX_CACHE[key] = (tex, x0, y0, texel)
            while len(_TEX_CACHE) > 6:
                _TEX_CACHE.popitem(last=False)
        return _TEX_CACHE[key]

    # -- optics --------------------------------------------------------------------------------
    def af_focus(self, distance_mm: float, requested_d: float | None) -> tuple[float, float]:
        """(true focus diopters, reported diopters)."""
        s = self.spec
        if requested_d is not None and requested_d >= 0:
            reported = float(requested_d)
            true = reported + s.focus_bias_d
        else:
            target_d = 1000.0 / max(distance_mm, 1.0)
            true = min(target_d, s.min_focus_true_d) if s.af else min(target_d, s.min_focus_true_d) * 0 + 1.0
            reported = max(true - s.focus_bias_d, 0.0)
        r = rng_for(self.world.get("seed", 1), "af", s.id, self.frame_index // 64)
        reported = max(reported + float(r.normal(0, s.focus_scatter_d)), 0.0)
        return min(true, s.min_focus_true_d), reported

    def blur_sigma_px(self, fx: float, focus_true_d: float, distance_mm: float) -> float:
        s = self.spec
        aperture_m = s.f_mm / s.f_number / 1000.0
        coc = fx * aperture_m * abs(1000.0 / distance_mm - focus_true_d)
        return math.sqrt((0.4 * coc) ** 2 + s.psf_sigma_px ** 2)

    # -- exposure ------------------------------------------------------------------------------
    def illuminance(self, t: float, torch: bool) -> float:
        w = self.world
        lux = float(w["lux"])
        if w.get("flicker_hz", 0) and w.get("flicker_depth", 0):
            lux *= 1 + float(w["flicker_depth"]) * math.sin(2 * math.pi * float(w["flicker_hz"]) * t)
        if torch:
            d = float(w["distance_m"])
            lux += float(w.get("torch_lux_at_10cm", 4000.0)) * (0.1 / max(d, 0.02)) ** 2
        return max(lux, 0.0)

    def auto_exposure(self, lux: float, max_exposure_ns: int | None = None) -> tuple[int, int]:
        """(exposure_ns, iso) the AE settles on for a mid-grey scene at this illuminance."""
        s = self.spec
        if s.exposure_fixed_ns:
            return s.exposure_fixed_ns, s.iso_range[0]
        target_e = 0.18 * s.full_well_e  # linear mid-grey
        e_per_s = max(lux * 0.5 * s.electrons_per_lux_s, 1e-3)
        cap = min(s.exposure_max_ns, max_exposure_ns or s.exposure_max_ns)
        iso_lo, iso_hi = s.iso_range
        exp = target_e / e_per_s * 1e9
        iso = iso_lo
        if exp > 33_000_000 and cap > 33_000_000:  # first raise ISO to 4x base, then exposure
            gain = min(exp / 33_000_000, 4.0)
            iso = int(iso_lo * gain)
            exp = exp / gain
        if exp > cap:
            gain = exp / cap
            iso = int(min(iso * gain, iso_hi))
            exp = cap
        exp = max(exp, 100_000)
        return int(round(exp / 10_000) * 10_000), int(iso)

    def frame_duration_ns(self, exposure_ns: int) -> int:
        return max(self.spec.frame_duration_min_ns, exposure_ns + 1_500_000)

    # -- rendering -------------------------------------------------------------------------------
    def pose_at(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        """(R_wc, C_w mm, angular speed rad/s) of this camera's image at BOOTTIME t, OIS applied."""
        st = self.rig.state(np.array([t]))
        base, jit = st["base"][:, 0], st["jitter"][:, 0]
        ois = self.spec.ois and self.ois_on
        img_angles = base + (0.1 if ois else 1.0) * jit
        img_angles = img_angles + self.rig.ois_drift(np.array([t]), ois)[:, 0]
        R_wp = Rig.rot(img_angles)
        C = st["pos"][:, 0] + R_wp @ np.asarray(self.spec.offset_mm)
        speed = float(np.linalg.norm(st["rate"][:, 0])) * (0.1 if ois else 1.0)
        return R_wp @ Rig.R_PC, C, speed

    def capture(self, t_stamp: float, exposure_ns: int, iso: int, focus_true_d: float, torch: bool,
                temporal: bool = True) -> np.ndarray:
        """Render one frame; returns the luma plane (uint8, H x W)."""
        s = self.spec
        exp_s = exposure_ns / 1e9
        if s.exposure_window_ms:  # bridge stamps at delivery: exposure happened before the stamp
            t_mid = t_stamp + 0.5 * (s.exposure_window_ms[0] + s.exposure_window_ms[1]) / 1000.0
        else:
            t_mid = t_stamp + (s.skew_ns / 2 + exposure_ns / 2) / 1e9
        R_wc, C, speed = self.pose_at(t_mid)
        fx, fy = s.fx_at(focus_true_d)
        X, Y, lam = self.project(R_wc, C, fx, fy)
        dist_mm = float(C[2])
        texel = dist_mm / fx / 1.5
        tex, x0, y0, tl = self.texture(X, Y, texel)
        refl = ndimage.map_coordinates(tex, [((Y - y0) / tl).ravel(), ((X - x0) / tl).ravel()], order=1,
                                       mode="nearest").reshape(X.shape)
        sigma = self.blur_sigma_px(fx, focus_true_d, dist_mm)
        motion = speed * exp_s * fx
        sigma = math.sqrt(sigma ** 2 + (motion / math.sqrt(12)) ** 2)
        refl = ndimage.gaussian_filter(refl, sigma, mode="nearest")
        # illumination (+ flicker banding through the rolling shutter), vignetting
        lux = self.illuminance(t_mid, torch)
        rows = np.arange(s.height, dtype=np.float32)
        if self.world.get("flicker_hz", 0) and self.world.get("flicker_depth", 0) and not s.exposure_window_ms:
            f = float(self.world["flicker_hz"])
            tr = t_stamp + rows * (s.skew_ns / 1e9 / s.height) + exp_s / 2
            att = abs(np.sinc(f * exp_s)) if exp_s > 0 else 1.0
            band = 1 + float(self.world["flicker_depth"]) * att * np.sin(2 * np.pi * f * tr)
            base_lux = float(self.world["lux"])
            lux_rows = base_lux * band + (lux - base_lux * (1 + float(self.world["flicker_depth"]) *
                                                            math.sin(2 * math.pi * f * t_mid)))
        else:
            lux_rows = np.full(s.height, lux, np.float32)
        xy = self.rays(fx, fy)
        vig = 1 - s.vignetting * np.clip((xy[0] ** 2 + xy[1] ** 2) / 0.55, 0, 1.5)
        e = refl * lux_rows[:, None] * s.electrons_per_lux_s * exp_s * vig * self.prnu
        e = np.minimum(e, s.full_well_e)
        # noise: shot + read, ISP denoise (spatial), bridge recursion (temporal)
        r = rng_for(self.world.get("seed", 1), "noise", s.id, self.frame_index)
        w = r.standard_normal(e.shape, dtype=np.float32)
        if s.noise_spatial_sigma > 0:
            w = ndimage.gaussian_filter(w, s.noise_spatial_sigma)
            w *= 1.0 / math.sqrt(1.0 / (4 * math.pi * s.noise_spatial_sigma ** 2))
            w *= 0.55  # residual after the ISP's denoiser
        rho_dark, rho_lit = s.temporal_rho
        mean_e = float(e.mean())
        rho = rho_dark + (rho_lit - rho_dark) * min(mean_e / (0.18 * s.full_well_e), 1.0)
        if rho > 0 and temporal and self._noise_prev is not None and self._noise_prev.shape == w.shape:
            w = rho * self._noise_prev + math.sqrt(1 - rho * rho) * w
        self._noise_prev = w
        gain_iso = iso / s.iso_range[0]
        sig = np.sqrt(e + s.read_noise_e ** 2 * gain_iso)
        lin = (e + sig * w) * gain_iso / s.full_well_e
        y = 255.0 * np.power(np.clip(lin, 0, 1), 1 / 2.2)
        self.frame_index += 1
        return np.clip(np.rint(y), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------------------------------
# Frame packing and measures shared with the apps
# ------------------------------------------------------------------------------------------
def i420(luma: np.ndarray, seed_index: int = 0) -> bytes:
    h, w = luma.shape
    r = rng_for("chroma", seed_index)
    u = (128 + r.normal(0, 0.8, (h // 2, w // 2))).clip(0, 255).astype(np.uint8)
    v = (128 + r.normal(0, 0.8, (h // 2, w // 2))).clip(0, 255).astype(np.uint8)
    return luma.tobytes() + u.tobytes() + v.tobytes()


def sharpness(luma: np.ndarray) -> float:
    """core/Sharpness.kt: mean squared 4-neighbour Laplacian over the interior of the centre half."""
    h, w = luma.shape
    roi = luma[h // 4: h // 4 + h // 2, w // 4: w // 4 + w // 2].astype(np.int64)
    lap = 4 * roi[1:-1, 1:-1] - roi[1:-1, :-2] - roi[1:-1, 2:] - roi[:-2, 1:-1] - roi[2:, 1:-1]
    return float((lap * lap).mean())


def png_gray(luma: np.ndarray) -> bytes:
    import struct
    import zlib
    h, w = luma.shape
    raw = b"".join(b"\0" + luma[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
