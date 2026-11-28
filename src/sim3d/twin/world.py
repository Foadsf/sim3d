"""The physical world around the twin: what the cameras look at, light, and how the phone is held.

The world is the twin's only "experiment knob". Host tools never see it (they only see what the
phone reports), so agents change it out of band: ``sim3d twin world set distance_m=0.12`` or, from
the same adb channel, ``adb shell twinctl world set holder=tripod``. It persists in
``<state_dir>/world.json``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

SCENES: dict[str, dict[str, Any]] = {
    "usaf1951": {"doc": "USAF-1951-style resolution target (coarsest fitting group .. group 7) on grey card", "width_mm": 60.0},
    "charuco": {"doc": "android-instruments A4 ChArUco board (10x8, 20 mm, DICT_5X5_100); needs OpenCV",
                "width_mm": 297.0},
    "checkerboard": {"doc": "plain 10x8 checkerboard, 20 mm squares (no OpenCV needed)", "width_mm": 240.0},
    "speckle": {"doc": "multi-scale random speckle: registration / MFSR / SfM friendly", "width_mm": 200.0},
    "paper": {"doc": "printed-text-like strokes on paper fibre texture", "width_mm": 210.0},
    "slanted_edge": {"doc": "ISO 12233 slanted edge (5 deg) for MTF", "width_mm": 80.0},
    "flat": {"doc": "uniform grey card (noise / PRNU / flat-field)", "width_mm": 200.0},
    "image": {"doc": "any image file: set scene_image=<path> and width_mm", "width_mm": 100.0},
}

DEFAULT: dict[str, Any] = {
    "scene": "usaf1951",
    "scene_image": None,       # for scene=image
    "width_mm": None,          # target width; None -> scene default
    "distance_m": 0.10,        # lens to target plane along the optical axis
    "tilt_deg": [0.0, 0.0],    # target tilt about camera x, y
    "lux": 300.0,              # ambient illuminance on the target
    "flicker_hz": 100.0,       # mains flicker of the ambient light (0: DC)
    "flicker_depth": 0.0,      # 0..1 modulation depth
    "torch_lux_at_10cm": 4000.0,
    "holder": "stand",         # stand | tripod | handheld
    "tremor_rad_s": 0.06,      # handheld: RMS angular velocity of physiological tremor
    "sway_mrad": 3.0,          # handheld: low-frequency hand sway amplitude
    "pose_change": "auto",     # series/sweep: auto (simulated user moves the phone) | none
    "scale_distances_m": None,  # scale run: distance per burst (None: 9.5 cm .. 20 cm sweep)
    "keyguard": False,
    "seed": 1,
}


def _parse(v: str) -> Any:
    try:
        return json.loads(v)
    except (json.JSONDecodeError, TypeError):
        return v


class World:
    def __init__(self, data: dict[str, Any] | None = None, path: Path | None = None):
        self.data = copy.deepcopy(DEFAULT)
        if data:
            self.data.update(data)
        self.path = path
        self.version = 0  # bumped on every change so renderers can drop caches

    @classmethod
    def load(cls, path: Path, profile: Any = None) -> "World":
        data = json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).is_file() else None
        w = cls(data, Path(path))
        if data is None:
            w.save()
        return w

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.data)

    def __getitem__(self, k: str) -> Any:
        return self.data[k]

    def get(self, k: str, default: Any = None) -> Any:
        return self.data.get(k, default)

    def set(self, key: str, value: Any) -> None:
        value = _parse(value) if isinstance(value, str) else value
        parts = key.split(".")
        if parts[0] not in DEFAULT:
            raise KeyError(f"unknown world key '{parts[0]}' (known: {', '.join(DEFAULT)})")
        if parts[0] == "scene" and value not in SCENES:
            raise ValueError(f"unknown scene '{value}' (known: {', '.join(SCENES)})")
        if parts[0] == "holder" and value not in ("stand", "tripod", "handheld"):
            raise ValueError("holder must be stand, tripod or handheld")
        node = self.data
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
        self.version += 1
        self.save()

    def update(self, **kw: Any) -> None:
        for k, v in kw.items():
            self.set(k, v)

    def reset(self) -> None:
        self.data = copy.deepcopy(DEFAULT)
        self.version += 1
        self.save()

    @property
    def target_width_mm(self) -> float:
        return float(self.data.get("width_mm") or SCENES[self.data["scene"]]["width_mm"])
