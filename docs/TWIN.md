# The SM-N950F digital twin

`sim3d twin` runs a virtual Samsung Galaxy Note8 (SM-N950F, Android 13 custom ROM as used by `android-instruments`) behind a real ADB daemon protocol on `127.0.0.1:5600`. The stock `adb` binary connects to it like a phone over Wi-Fi ADB (no authentication), so tools written for the phone run unmodified: `adb shell`, `push`/`pull`, `install`, `reverse`, `am start`, `pm grant`, `dumpsys`, `logcat`, `screencap`, `root`/`remount`.

What makes it a twin rather than an emulator: it does not run Android. It replays the phone's captured identity (props, `dumpsys media.camera`, packages, sensors, `/proc` files, mounts) and executes *behaviour models* of the two apps the agents develop against, `io.github.foadsf.instruments.microscope` and `io.github.foadsf.instruments.probe`, on top of a physics renderer for the cameras and IMU. The outputs (bursts, `burst.json`, reports, event logs, IMU CSV) have the same file names, formats and field sets as the real apps write.

## Layout

| Module | Role |
|---|---|
| `protocol.py`, `adbd.py` | ADB transport (CNXN/OPEN/WRTE/OKAY/CLSE), services `shell` (v1 + shell_v2), `exec`, `sync` (SEND/RECV/STAT/LIST, v1), `reverse`, `tcp`, `root`, `unroot`, `remount`, `reboot` |
| `shell.py` | mksh-like shell: `;`/`&&`/`||` lists expanded per command, pipes, redirections, `$(...)`, `$((...))`, field splitting, `if`/`elif`/`else`, `for`, `while`/`until`, `break`/`continue`, compound commands piped or redirected (`done \| sort`, `done > f`); not modelled: functions, `case`, `read`, piping *into* a loop, background jobs (`&` runs in the foreground). 88 commands incl. `am`, `pm`, `cmd`, `dumpsys`, `getprop`/`setprop`, `logcat`, `screencap`, `input`, `wm`, `mount`/`umount`, `su`, `twinctl` |
| `vfs.py` | device filesystem on a host directory; `/sdcard` aliases, read-only partitions, bind mounts, generated `/proc` files |
| `device.py` | props, package manager (parses the real APK's binary manifest), activity manager, logcat ring, clock (BOOTTIME), init scripts |
| `camera.py`, `world.py` | ray-cast camera physics and the scene the phone looks at; IMU at 500 Hz |
| `apps/microscope.py`, `apps/probe.py` | behaviour models of the two apps |
| `screen.py` | what `screencap` returns |
| `profile_build.py`, `profiles/SM-N950F/` | profile built from the real phone's evidence, redacted |

## Fidelity: measured, modelled, assumed

**Replayed from the real phone** (exact): build props (serials replaced by `TWIN00000000`), `dumpsys media.camera` with and without the camera shim, camera characteristics, system package list, sensor list, `/proc/cpuinfo`, `/proc/meminfo`, `/proc/version`, base `/proc/mounts`, display size.

**Calibrated against real measurements**:
- cam0 (wide) intrinsics and distortion from `android-instruments` calibration; streaming work time 86 +- 9 ms, burst rate 12.9 fps, AF focus reporting offset 0.824 D (`Optics.kt`).
- cam2 (telephoto via camshim) stream cap 23 fps, burst rate 30.9 fps, no capture metadata (`focus_diopters`/`exposure_ns` are null, `af_mode` 4, `ois_mode` 0), temporally correlated noise as measured through the HAL1 bridge.
- Probe trial frame rates per camera (26.4 / 30 / 29 fps).
- Gyro: 35 mdps LSB (LSM6DSL at +-1000 dps, measured in real `imu.csv`); still-rig peaks 0.002-0.005 rad/s, matching the real tripod series poses (0.0014-0.0056).

**Assumed** (no direct measurement yet; replace when one exists):
- cam2 optics: f 6.0 mm, f/2.4, 4.0 mm sensor, minimum focus 2.5 D (40 cm), mount offset `[-11.15, -0.38, 2.22]` mm from cam0. At the microscope's 10 cm working distance cam2 is therefore strongly defocused; whether the real tele is equally blurred at 10 cm has not been checked.
- cam1 (front) fx 1061.5 px, rendered against a flat scene at 2.2 m.
- Timing mode uses a reduced-order sharpness/difference model of the vibration pulses, not a full rolling-shutter render.
- Hand tremor 0.06 rad/s RMS, sway 3 mrad (literature-typical values).

**Where the twin is kinder than the phone** (do not use a twin pass as evidence for these):
- *Scale (µm/px)*: the twin renders cam0 with the same thin-lens/breathing model the app uses (`Optics.kt`), so `scale_check.py` passes at < 1 % on the twin by construction. The real phone has failed the same check at 6-19 % (results of 2026-11-15). A twin pass says the pipeline runs, not that the optics model is right.
- *Frame timing*: `frame_timing.py` recovers the window with r = 0.99 (cam0) / 0.94 (cam2) on the twin against 0.83 / 0.82 on the best real run; the twin has no hand drift, AE hunting or scene changes.
- *Telephoto sharpness at 10 cm*: assumed optics (above), not measured.

**Not modelled**: Android itself (no Dalvik, no real HAL), any app other than the two above (other APKs install and `am start` succeeds, but nothing runs), Wi-Fi/Bluetooth/telephony, thermal throttling, battery drain, real `logcat` volume.

## Controlling the world

Inside the twin (`adb shell`), or from the host with `sim3d twin world`:

```sh
adb -s 127.0.0.1:5600 shell twinctl world                       # show
adb -s 127.0.0.1:5600 shell twinctl world set scene=speckle
adb -s 127.0.0.1:5600 shell twinctl world set distance_m=0.12
adb -s 127.0.0.1:5600 shell twinctl world set holder=handheld
adb -s 127.0.0.1:5600 shell twinctl scenes                      # list scenes
adb -s 127.0.0.1:5600 shell twinctl timescale 4                 # run the device clock 4x
adb -s 127.0.0.1:5600 shell twinctl world reset
```

Scenes: `usaf1951`, `charuco` (needs OpenCV; `width_mm=297` is the A4 board with 20 mm squares, `width_mm=108` matches `target_screen_lg_fhd_20px.json` with 7.275 mm squares), `checkerboard`, `speckle`, `paper`, `slanted_edge`, `flat`, `image` (`scene_image=<path>`). Other keys: `tilt_deg`, `lux`, `flicker_hz`, `flicker_depth`, `torch_lux_at_10cm`, `tremor_rad_s`, `sway_mrad`, `pose_change` (`auto` moves the phone between series/sweep poses), `scale_distances_m`, `keyguard`, `seed`.

## Camera shim

As on the real phone, camera id `2` is listed only while `/system/lib/hw/camera.universal8895.so` is bind-mounted. At boot the twin applies `mount none SRC DST bind` lines from `/system/etc/init/instruments_camshim.rc`. The seeded state has the shim installed, matching the phone's current 3-camera state. `adb root; adb shell umount /system/lib/hw/camera.universal8895.so` takes it back to 2 cameras, and `dumpsys media.camera` follows.

## Rebuilding the profile

```sh
sim3d twin profile build --results <android-instruments>/results/sm-n950f      # offline, from evidence
sim3d twin profile capture --serial <phone serial>                             # live, read-only adb
sim3d twin parity --serial <phone serial>                                      # diff twin vs phone
```

`capture` runs only read-only commands (`getprop`, `wm size`, `pm list packages -s`, `dumpsys`, `cat /proc/...`) and, before writing anything, redacts props matching serial numbers, IMEI/MEID, MAC addresses, `android_id`, CPU and bootloader ids, and any MAC-shaped string in command output. Review a fresh capture before committing it; it is not a guarantee against every identifier a ROM might expose.
