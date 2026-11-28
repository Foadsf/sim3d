# sim3d

FLOSS simulation platform for Android-phone instruments: multi-camera 3D scanning, visual-inertial odometry, microscopy and burst super-resolution — and a **digital twin of a real phone** that AI agents can develop against without the phone being plugged in.

Two parts:

1. **`sim3d` (the simulator)** — physically based multi-camera + IMU data generator with ground truth: SE(3) B-spline trajectories with wrist-pivot tremor, rolling shutter, OIS, Brown-Conrady distortion, defocus, multi-light shading with flicker, zoom/handoff on logical cameras, SLAM streams with loop closures, COLMAP/TUM ground-truth export, and reference "systems under test" (blind dual-camera scanner, handheld RAW MFSR microscope) with oracle evaluators. Driven by YAML experiment configs.
2. **`sim3d twin` (the digital twin)** — a virtual Samsung Galaxy Note8 (SM-N950F) served over the real ADB protocol. `adb connect 127.0.0.1:5600` and the stock tools of [android-instruments](https://github.com/Foadsf/android-instruments) (`run_live.py`, `run_probe.py`) run against it unmodified and produce the same reports, bursts and logs as the phone. See [docs/TWIN.md](docs/TWIN.md).

## Install

```sh
git clone https://github.com/Foadsf/sim3d
cd sim3d
pip install -e ".[dev]"          # optional extras: [screen] (text in screencaps), [mujoco]
```

Python >= 3.11. The twin needs Android platform-tools (`adb`) on the host only to connect to it; the twin itself is pure Python + NumPy/SciPy.

## Digital twin quick start

```sh
sim3d twin up                                   # starts the twin in the background and runs `adb connect`
export ANDROID_SERIAL=127.0.0.1:5600            # PowerShell: $env:ANDROID_SERIAL = "127.0.0.1:5600"
adb shell getprop ro.product.model              # SM-N950F
adb shell getprop ro.sim3d.twin                 # 1  (0/empty on the real phone)
adb install -r -g microscope-debug.apk
python tools/microscope/run_live.py --serial 127.0.0.1:5600 --cameras 0,2 --results results-twin   # in android-instruments
sim3d twin world set scene=speckle              # change what the camera sees
sim3d twin status
sim3d twin down
```

Every report the twin's apps write carries a `sim3d_twin` key, and agents should file twin results under `results-twin/`, never under the phone's `results/`.

## Simulator quick start

```sh
python -m sim3d run configs/example_dual_cam_sweep.yaml -o out/
```

writes per-camera frames, IMU CSV, ground-truth trajectory (TUM), landmarks and mesh (PLY), COLMAP ground truth and a `manifest.json`.

## Tests

```sh
python -m pytest -q
ruff check --select F,E9 src tests
```

Known failure: `tests/test_android_scanner_e2e.py::test_android_dual_camera_closed_loop_3d_scan` misses four of its accuracy gates (ATE 27.8 mm vs < 15, scale 7.3 % vs < 5, accuracy 12.7 mm vs < 12, F-score 0.14 vs > 0.65). The thresholds come from the original specification and are left unchanged pending a decision; see [docs/SPEC_DEVIATIONS.md](docs/SPEC_DEVIATIONS.md).

## Documentation

- [docs/TWIN.md](docs/TWIN.md) — twin architecture, fidelity (replayed / calibrated / assumed / not modelled), world control, profile capture.
- [docs/SPEC_DEVIATIONS.md](docs/SPEC_DEVIATIONS.md) — where the code departs from the specification it was built from, and why.
- [AGENTS.md](AGENTS.md) — rules for AI agents working with this repository or the twin.

## License

Apache-2.0. See [LICENSE](LICENSE).
