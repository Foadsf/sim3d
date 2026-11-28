# Device profiles

One directory per phone model. `SM-N950F/` was built by `sim3d twin profile build` from android-instruments evidence (`results/sm-n950f/`) and refreshed with `sim3d twin profile capture`.

| File | Content | Source |
|---|---|---|
| `profile.json` | model, Android version, display, boottime offset, capture metadata | build/capture |
| `props.json` | `getprop` output, identifiers replaced (`ro.serialno=TWIN00000000`) | phone, redacted |
| `camera.json` | camera ids, characteristics, physics per camera (`physics`), camshim (`shim`), probe trial rates | probe reports + calibration + assumptions (see docs/TWIN.md) |
| `calibration.json` | cam0 intrinsics/distortion | android-instruments calibration |
| `commands.json`, `commands/*.txt` | replayed command output (`dumpsys media.camera` with and without the shim, ...) | phone |
| `probe_template.json` | probe report skeleton | real probe report |
| `packages.json`, `sensors.json`, `mounts_base.txt` | system packages, sensor list, `/proc/mounts` without the shim lines | phone |
| `fs/` | files seeded into the device filesystem (`/proc/*`, camshim init script, placeholder HAL libraries) | phone (text), placeholders (binaries) |

The `.so` files under `fs/` are one-line text placeholders ("twin placeholder: ..."), not Samsung or shim binaries; the twin only needs them to exist so mounts and `ls` behave.
