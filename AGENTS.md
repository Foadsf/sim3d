# Agent guide

Rules for AI agents developing with this repository, in particular against the SM-N950F digital twin instead of the real phone.

## Using the twin

1. Start it: `sim3d twin up` (or `python -m sim3d twin up` from a checkout with `PYTHONPATH=src`). It listens on `127.0.0.1:5600` and runs `adb connect` for you. `sim3d twin status` shows whether it is up; `sim3d twin down` stops it; `sim3d twin reset` wipes its state (installed APKs, files, world).
2. Target it explicitly. The real phone may be attached at the same time, so set `ANDROID_SERIAL=127.0.0.1:5600` or pass `--serial 127.0.0.1:5600` / `adb -s 127.0.0.1:5600`. Never rely on "the only device".
3. Know which device you are on: `adb shell getprop ro.sim3d.twin` prints `1` on the twin and nothing on the phone.
4. File evidence separately. Twin runs go to `--results results-twin` (and bursts outside the repository). Every twin report carries a `sim3d_twin` key; never copy a twin report into `results/<model>/` or cite it as a phone measurement.
5. Set the scene before a run: `adb shell twinctl world set scene=charuco width_mm=108 distance_m=0.12` (all keys and scenes: `adb shell twinctl world`, `twinctl scenes`, and [docs/TWIN.md](docs/TWIN.md)). `twinctl timescale N` runs the device clock N times faster for long waits.
6. Root and the camera shim behave as on the phone: `adb root`, `adb remount`, `adb shell mount`/`umount`, `adb reboot` (re-applies `/system/etc/init/instruments_camshim.rc`).

## What a twin pass does and does not show

A pass on the twin shows that tools, protocols, file formats and app flows work end to end. It does not show that the phone's optics, timing or sensor noise behave the same; read "Where the twin is kinder than the phone" in [docs/TWIN.md](docs/TWIN.md) before drawing a physical conclusion, and confirm physical claims on the phone.

## Changing the twin

- Behaviour models of the apps live in `src/sim3d/twin/apps/`. When the real app changes (`android-instruments/android/...`), update the model in the same change: same extras, file names, JSON fields, exit/error strings.
- Calibrated numbers must cite their source (a results file, a measurement doc, or code in android-instruments). Mark guesses as assumptions in `docs/TWIN.md`.
- Refresh the profile from the phone with `sim3d twin profile capture --serial <phone>` (read-only commands, redacted) and check with `sim3d twin parity --serial <phone>`. Review the diff before committing; never commit unredacted serials, IMEI, MAC addresses or account data.

## Checks before committing

```sh
python -m pytest -q tests/test_twin.py      # fast twin suite (wire protocol, shell, physics)
python -m pytest -q                         # everything (~2 min)
ruff check --select F,E9 src tests
```

The scanner end-to-end test (`tests/test_android_scanner_e2e.py`, up to ~10 min on a laptop) passes its spec gates on the test seed; its robustness on other seeds is listed under "Unresolved" in `docs/SPEC_DEVIATIONS.md`. Do not change its thresholds without the maintainer's decision.
