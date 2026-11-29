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

To look at a dataset, and optionally a scan of it, in a browser:

```sh
python -m sim3d viz out/<run_dir> --scan <scanner_out> -o view.html
```

writes one self-contained HTML page (three.js from a CDN): the scene, the true phone path and the camera at every frame, the frames themselves, the IMU stream, and the scanner's path and point cloud placed with the end-to-end test's rigid fit, coloured by distance to the true surface, with the test's metrics and gates.

## Tests

```sh
python -m pytest -q
ruff check --select F,E9 src tests
```

The blind-scanner end-to-end test (`tests/test_android_scanner_e2e.py`) takes up to ~10 minutes on a laptop. It passes the specification's gates unchanged on Windows and Linux (ATE ~3 mm vs < 15, scale < 0.3 % vs < 5, accuracy ~7.3 mm vs < 12, F-score 0.69-0.71 vs > 0.65); how the scanner gets there and its limits on other seeds are in [docs/SPEC_DEVIATIONS.md](docs/SPEC_DEVIATIONS.md).

## Documentation

- [docs/TWIN.md](docs/TWIN.md) — twin architecture, fidelity (replayed / calibrated / assumed / not modelled), world control, profile capture.
- [docs/SPEC_DEVIATIONS.md](docs/SPEC_DEVIATIONS.md) — where the code departs from the specification it was built from, and why.
- [AGENTS.md](AGENTS.md) — rules for AI agents working with this repository or the twin.

## License

Apache-2.0. See [LICENSE](LICENSE).
