"""``screencap -p`` for the twin: a 1440x2960 portrait PNG of what the phone would show.

Screen off -> black. Keyguard -> dark lock screen. Microscope in the foreground -> the live view of
camera 0 (rendered from the world, rotated to portrait as the app's preview is). Otherwise a launcher
grey with the foreground package name (text only when OpenCV is installed).
"""
from __future__ import annotations

import struct
import zlib

import numpy as np


def png_rgb(img: np.ndarray) -> bytes:
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[i].tobytes() for i in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _text(img: np.ndarray, text: str, y: int, scale: float = 2.0) -> None:
    try:
        import cv2
    except ImportError:
        return
    cv2.putText(img, text, (60, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), 3, cv2.LINE_AA)


def _size(device) -> tuple[int, int]:
    s = str(device.props.get("sim3d.display.size", "1440x2960"))
    w, h = (int(v) for v in s.split("x"))
    return w, h


def foreground(device) -> str | None:
    for pkg, app in reversed(list(device.am.running.items())):
        if app.running:
            return pkg
    return None


def render_screen(device) -> np.ndarray:
    w, h = _size(device)
    if not device.screen_on:
        return np.zeros((h, w, 3), np.uint8)
    img = np.full((h, w, 3), 32, np.uint8)
    img[:90] = 12  # status bar
    if device.keyguard or device.world.get("keyguard"):
        img[:] = (18, 22, 30)
        _text(img, "locked (twin)", h // 3, 3.0)
        return img
    pkg = foreground(device)
    if pkg == "io.github.foadsf.instruments.microscope":
        try:
            from sim3d.twin.camera import Camera, CamSpec, Rig
            spec = CamSpec.from_profile(device.profile, "0")
            cam = Camera(spec, device.world, Rig(device.world))
            t = device.boottime_s()
            lux = cam.illuminance(t, False)
            exp, iso = cam.auto_exposure(lux)
            true_d, _ = cam.af_focus(device.world["distance_m"] * 1000.0, None)
            luma = cam.capture(t, exp, iso, true_d, False)
            view = np.rot90(luma, -1)[::2, ::2]  # sensor landscape -> portrait preview, half size
            vh, vw = view.shape
            scale = max(1, w // vw)
            view = np.kron(view, np.ones((scale, scale), np.uint8))[:h - 200, :w]
            y0 = 200
            img[y0:y0 + view.shape[0], :view.shape[1]] = view[:, :, None]
        except Exception as e:  # keep screencap alive whatever the renderer does
            _text(img, f"preview error: {e}"[:60], 400, 1.2)
        _text(img, "Microscope (twin)", 160, 2.2)
        return img
    _text(img, pkg or "launcher (twin)", h // 2, 2.0)
    return img


def render_screen_png(device) -> bytes:
    return png_rgb(render_screen(device))
