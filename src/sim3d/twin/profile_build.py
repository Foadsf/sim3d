"""Build a twin profile from what the real phone produced.

Two sources, combinable:

* ``build_from_results(results_dir, out)``: android-instruments' ``results/<model>/`` (probe reports,
  ``dumpsys media.camera`` captures, camera calibrations, live/series/timing reports). Everything the
  phone reported goes in verbatim; values the results do not contain are filled with documented
  assumptions and listed in ``profile.json["assumed"]``.
* ``capture_live(serial, out)``: reads the phone over adb (getprop, package list, dumpsys, /proc) and
  overwrites the assumed values with measured ones. Identifiers (serial, MACs, IMEI, Android id) are
  redacted before anything is written.
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REDACT_PROPS = re.compile(r"serial|imei|meid|macaddr|wifimac|btmac|bt\.addr|android_id|ro\.boot\.ap_serial|"
                          r"ril\.serialnumber|uniqueid|cpuid|\.bootloader$|ro\.boot\.em\.did", re.I)
MAC = re.compile(r"\b[0-9a-f]{2}(?::[0-9a-f]{2}){5}\b", re.I)
# Props that place the owner (carrier, country, time zone): replaced by neutral values.
NEUTRAL_PROPS = {re.compile(r"operator\.(numeric|iso-country|alpha)$|simoperator|sim\.operator", re.I): ",",
                 re.compile(r"^persist\.sys\.timezone$"): "Etc/UTC"}


def redact_prop(k: str, v: str) -> str:
    if REDACT_PROPS.search(k):
        return "TWIN00000000" if "serial" in k.lower() else "REDACTED"
    for rx, neutral in NEUTRAL_PROPS.items():
        if rx.search(k):
            return neutral
    return redact_text(v)


def redact_text(s: str) -> str:
    return MAC.sub("02:00:00:00:00:00", s)


def _newest(pattern: str) -> Path | None:
    files = sorted(glob.glob(pattern))
    return Path(files[-1]) if files else None


def _camera_count(text: str) -> int | None:
    m = re.search(r"Number of camera devices: (\d+)", text)
    return int(m.group(1)) if m else None


def _props_from_probe(dev: dict[str, Any]) -> dict[str, str]:
    abis = dev.get("abis", ["arm64-v8a", "armeabi-v7a", "armeabi"])
    incr = dev.get("rom", {}).get("incremental", "")
    build_id = (dev.get("build_display", "").split() + ["", "", ""])[2] or "TQ3A.230901.001"
    p = {
        "ro.product.manufacturer": dev.get("manufacturer", "samsung"),
        "ro.product.brand": "samsung",
        "ro.product.model": dev.get("model", "SM-N950F"),
        "ro.product.device": dev.get("device", "greatlte"),
        "ro.product.name": "lineage_" + dev.get("device", "greatlte"),
        "ro.product.board": "universal8895",
        "ro.build.product": dev.get("device", "greatlte"),
        "ro.build.version.release": dev.get("android_release", "13"),
        "ro.build.version.release_or_codename": dev.get("android_release", "13"),
        "ro.build.version.sdk": str(dev.get("sdk_int", 33)),
        "ro.build.version.security_patch": dev.get("security_patch", ""),
        "ro.build.version.incremental": incr,
        "ro.build.display.id": dev.get("build_display", ""),
        "ro.build.type": dev.get("build_type", "userdebug"),
        "ro.build.tags": "test-keys",
        "ro.build.id": build_id,
        "ro.build.fingerprint": f"samsung/lineage_{dev.get('device', 'greatlte')}/{dev.get('device', 'greatlte')}:"
                                f"{dev.get('android_release', '13')}/{build_id}/{incr}:{dev.get('build_type', 'userdebug')}"
                                "/test-keys",
        "ro.lineage.version": dev.get("rom", {}).get("lineage", ""),
        "ro.lineage.device": dev.get("device", "greatlte"),
        "ro.modversion": dev.get("rom", {}).get("lineage", ""),
        "ro.board.platform": dev.get("board_platform", "exynos5"),
        "ro.soc.model": dev.get("soc", "Samsung Exynos 8895"),
        "ro.hardware": "samsungexynos8895",
        "ro.product.cpu.abi": abis[0],
        "ro.product.cpu.abilist": ",".join(abis),
        "ro.product.cpu.abilist64": ",".join(a for a in abis if "64" in a),
        "ro.product.cpu.abilist32": ",".join(a for a in abis if "64" not in a),
        "ro.debuggable": "1",
        "ro.secure": "1",
        "ro.adb.secure": "1",
        "ro.serialno": "TWIN00000000",
        "ro.boot.serialno": "TWIN00000000",
        "ro.sf.lcd_density": "560",
        "sim3d.display.size": "1440x2960",
        "persist.sys.usb.config": "adb",
        "sys.usb.config": "adb",
        "ro.opengles.version": "196610",
        "ro.hardware.egl": "mali",
        "ro.hardware.vulkan": "mali",
        "persist.sys.timezone": "Etc/UTC",
        "ro.product.locale": "en-US",
        "gsm.version.baseband": "N950FXXUGDUG7",
        "init.svc.cameraserver": "running",
        "init.svc.vendor.camera-provider-2-5": "running",
    }
    return p


ASSUMED = [
    "props: only the probe's device block is measured; the rest (fingerprint, density, baseband, ...) is "
    "assumed until `sim3d twin profile capture`",
    "packages.json: a LineageOS 20 system package set, not the phone's list",
    "sensors.json: Note8 sensor hub parts from public teardown data, not dumpsys sensorservice",
    "mounts_base.txt: typical LineageOS 20 greatlte layout, not the phone's /proc/mounts",
    "fs/proc/cpuinfo, meminfo: from the probe (8 cores, max kHz, RAM) with generic field text",
    "camera physics: noise, AE, stream/burst timing tuned to the live/series/timing reports, see notes",
]

SYSTEM_PACKAGES = """android com.android.bluetooth com.android.camera2 com.android.carrierconfig com.android.certinstaller
com.android.contacts com.android.defcontainer com.android.deskclock com.android.dialer com.android.documentsui
com.android.externalstorage com.android.gallery3d com.android.htmlviewer com.android.inputdevices
com.android.inputmethod.latin com.android.keychain com.android.launcher3 com.android.location.fused
com.android.managedprovisioning com.android.messaging com.android.mms.service com.android.mtp
com.android.networkstack com.android.nfc com.android.packageinstaller com.android.permissioncontroller
com.android.phone com.android.printspooler com.android.providers.calendar com.android.providers.contacts
com.android.providers.downloads com.android.providers.media com.android.providers.settings
com.android.providers.telephony com.android.providers.userdictionary com.android.server.telecom com.android.settings
com.android.shell com.android.storagemanager com.android.systemui com.android.vending.fake com.android.wallpaper
com.android.webview org.lineageos.aperture org.lineageos.audiofx org.lineageos.eleven org.lineageos.etar
org.lineageos.jelly org.lineageos.lineagesettings org.lineageos.recorder org.lineageos.updater
org.lineageos.lineageparts com.android.vending org.lineageos.settings.device""".split()
SYSTEM_PACKAGES = [p for p in SYSTEM_PACKAGES if p != "com.android.vending.fake"]

SENSORS = [
    {"handle": 1, "name": "LSM6DSL Accelerometer", "vendor": "STMicroelectronics", "type": 1,
     "string_type": "android.sensor.accelerometer", "max_rate_hz": 500, "resolution": 0.0023928226, "range": 78.4532},
    {"handle": 2, "name": "LSM6DSL Gyroscope", "vendor": "STMicroelectronics", "type": 4,
     "string_type": "android.sensor.gyroscope", "max_rate_hz": 500, "resolution": 0.0012217305, "range": 34.906586},
    {"handle": 3, "name": "AK09916C Magnetic field Sensor", "vendor": "Asahi Kasei Microdevices", "type": 2,
     "string_type": "android.sensor.magnetic_field", "max_rate_hz": 100, "resolution": 0.06, "range": 4911.9995},
    {"handle": 4, "name": "TMD4906 Light Sensor", "vendor": "AMS", "type": 5, "string_type": "android.sensor.light",
     "max_rate_hz": 5, "resolution": 1.0, "range": 60000.0},
    {"handle": 5, "name": "TMD4906 Proximity Sensor", "vendor": "AMS", "type": 8,
     "string_type": "android.sensor.proximity", "max_rate_hz": 5, "resolution": 1.0, "range": 8.0},
    {"handle": 6, "name": "LPS22H Barometer Sensor", "vendor": "STMicroelectronics", "type": 6,
     "string_type": "android.sensor.pressure", "max_rate_hz": 25, "resolution": 0.00024414062, "range": 1260.0},
]

MOUNTS_BASE = """/dev/root / ext4 ro,seclabel,relatime 0 0
tmpfs /dev tmpfs rw,seclabel,nosuid,relatime,size=2700000k,nr_inodes=675000,mode=755 0 0
devpts /dev/pts devpts rw,seclabel,relatime,mode=600,ptmxmode=000 0 0
proc /proc proc rw,relatime,gid=3009,hidepid=invisible 0 0
sysfs /sys sysfs rw,seclabel,relatime 0 0
selinuxfs /sys/fs/selinux selinuxfs rw,relatime 0 0
tmpfs /mnt tmpfs rw,seclabel,nosuid,nodev,noexec,relatime,size=2700000k,nr_inodes=675000,mode=755,gid=1000 0 0
/dev/block/sda21 /vendor ext4 ro,seclabel,relatime 0 0
/dev/block/sda28 /data ext4 rw,seclabel,nosuid,nodev,noatime,noauto_da_alloc 0 0
/dev/block/sda17 /efs ext4 rw,seclabel,nosuid,nodev,noatime 0 0
/dev/block/sda24 /cache ext4 rw,seclabel,nosuid,nodev,noatime 0 0
tmpfs /apex tmpfs rw,seclabel,nosuid,nodev,noexec,relatime,size=2700000k,nr_inodes=675000,mode=755 0 0
/dev/fuse /storage/emulated fuse rw,lazytime,nosuid,nodev,noexec,noatime,user_id=0,group_id=0,allow_other 0 0
"""


def _cpuinfo(dev: dict[str, Any]) -> str:
    out = []
    for i, khz in enumerate(dev.get("cpu_max_khz", [1690000] * 4 + [2314000] * 4)):
        big = khz > 2000000
        out.append(f"processor\t: {i}\nBogoMIPS\t: 52.00\nFeatures\t: fp asimd evtstrm aes pmull sha1 sha2 crc32\n"
                   f"CPU implementer\t: {'0x53' if big else '0x41'}\nCPU architecture: 8\nCPU variant\t: "
                   f"{'0x1' if big else '0x0'}\nCPU part\t: {'0x001' if big else '0xd03'}\nCPU revision\t: "
                   f"{'0' if big else '4'}\n")
    return "\n".join(out) + "\nHardware\t: Samsung Exynos 8895\n"


def _meminfo(dev: dict[str, Any]) -> str:
    kb = int(dev.get("ram_bytes", 5638709248)) // 1024
    return (f"MemTotal:       {kb:>8} kB\nMemFree:        {kb // 6:>8} kB\nMemAvailable:   {kb // 2:>8} kB\n"
            f"Buffers:        {16384:>8} kB\nCached:         {kb // 4:>8} kB\nSwapCached:     {0:>8} kB\n"
            f"SwapTotal:      {2097148:>8} kB\nSwapFree:       {2097148:>8} kB\n")


def _physics(cal: dict[str, Any], probe: dict[str, Any]) -> dict[str, Any]:
    c0 = cal.get("0", {})
    c2 = cal.get("2", {})
    return {
        "0": {
            "facing": "back", "width": 1440, "height": 1080,
            "fx": c0.get("fx", 1136.68), "fy": c0.get("fy", 1136.94), "cx": c0.get("cx", 736.5),
            "cy": c0.get("cy", 536.4), "dist": c0.get("dist", [0.151, -0.391, 0.0006, 0.00026, 0.0]),
            "f_mm": 4.3, "f_number": 1.7, "sensor_w_mm": 5.645, "calib_focus_true_d": 3.324, "breathing": True,
            "focus_bias_d": 0.824, "min_focus_true_d": 10.824, "af": True, "reports_metadata": True, "ois": True,
            "psf_sigma_px": 0.55, "read_noise_e": 2.5, "prnu": 0.008, "temporal_rho": [0.0, 0.0],
            "noise_spatial_sigma": 0.6, "iso_range": [50, 1250], "exposure_max_ns": 66000000,
            "frame_duration_min_ns": 33333000, "skew_ns": 31998455, "stream_fps_cap": 30.0,
            "work_ms": [86.0, 9.0], "burst_fps": [12.87, 0.35], "stream_latency_ms": 250.0,
            "arrival_lag_ms": [40.0, 6.0], "offset_mm": [0.0, 0.0, 0.0], "vignetting": 0.30,
            "notes": {"intrinsics": "camera_calibration 155558-d0aa (OpenCV, 27 views, held-out RMS 0.17 px)",
                      "focus": "Optics.kt: thin-lens breathing about 2.5 D + 0.824 D offset",
                      "timing": "microscope_live 130950-7e1a: stream 12.05 fps (work 86 ms), burst 12.87 fps"}},
        "1": {
            "facing": "front", "width": 1440, "height": 1080, "fx": 1061.5, "fy": 1061.5, "cx": 720.0, "cy": 540.0,
            "dist": [0.02, -0.05, 0.0, 0.0, 0.0], "f_mm": 2.95, "f_number": 1.7, "sensor_w_mm": 4.002,
            "breathing": False, "af": True, "min_focus_true_d": 10.0, "focus_bias_d": 0.0,
            "reports_metadata": True, "ois": False, "read_noise_e": 3.0, "prnu": 0.01, "iso_range": [50, 1600],
            "work_ms": [50.0, 5.0], "stream_fps_cap": 30.0, "skew_ns": 30000000, "vignetting": 0.35,
            "notes": {"model": "front camera: probe characteristics only; renders a flat ceiling"}},
        "2": {
            "facing": "back", "width": 1440, "height": 1080,
            "fx": c2.get("fx", 2163.25), "fy": c2.get("fy", 2165.46), "cx": c2.get("cx", 755.9),
            "cy": c2.get("cy", 555.4), "dist": c2.get("dist", [0.323, -1.884, 0.0008, 0.0013, 0.0]),
            "f_mm": 6.0, "f_number": 2.4, "sensor_w_mm": 4.0, "breathing": False, "focus_bias_d": 0.0,
            "min_focus_true_d": 2.5, "af": True, "reports_metadata": False, "ois": False, "psf_sigma_px": 0.8,
            "read_noise_e": 3.5, "prnu": 0.01, "temporal_rho": [0.55, 0.25], "noise_spatial_sigma": 0.9,
            "iso_range": [50, 800], "exposure_max_ns": 50000000, "frame_duration_min_ns": 33333000,
            "skew_ns": 28000000, "stream_fps_cap": 23.0, "work_ms": [9.0, 2.0], "burst_fps": [30.9, 1.2],
            "stream_latency_ms": 600.0, "arrival_lag_ms": [153.0, 12.0], "exposure_window_ms": [-150.0, 0.0],
            "offset_mm": [-11.15, -0.38, 2.22], "vignetting": 0.25,
            "notes": {"intrinsics": "camera_calibration 155558-d0aa (8 views; halves disagree 5 %: indicative)",
                      "bridge": "HAL1 bridge through the camshim: no per-frame metadata, stamps at delivery",
                      "focus": "probe says min focus 10 D (bridge fake); physics assumes the tele stops at 2.5 D",
                      "offset": "stereo T of 124641-dbc4, mapped to the phone frame (approximate)"}},
    }


def build_from_results(results_dir: str | Path, out: str | Path) -> Path:
    res, out = Path(results_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "commands").mkdir(exist_ok=True)
    probe_f = _newest(str(res / "probe_*.json"))
    if probe_f is None:
        raise FileNotFoundError(f"no probe_*.json in {res}")
    probe = json.loads(probe_f.read_text(encoding="utf-8"))
    dev = probe.get("device", {})
    shutil.copyfile(probe_f, out / "probe_template.json")

    # dumpsys media.camera: newest capture with and without the telephoto shim
    commands: dict[str, Any] = {}
    with_shim = without = None
    for f in sorted(res.glob("dumpsys_media_camera_*.txt")):
        n = _camera_count(f.read_text(encoding="utf-8", errors="replace"))
        if n == 3:
            with_shim = f
        elif n == 2:
            without = f
    if with_shim:
        shutil.copyfile(with_shim, out / "commands" / "dumpsys_media_camera.txt")
        commands["dumpsys media.camera"] = {"file": "commands/dumpsys_media_camera.txt", "exit": 0,
                                            "source": with_shim.name}
    if without:
        shutil.copyfile(without, out / "commands" / "dumpsys_media_camera_noshim.txt")
        commands["dumpsys media.camera#noshim"] = {"file": "commands/dumpsys_media_camera_noshim.txt", "exit": 0,
                                                   "source": without.name}
    (out / "commands.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")

    # camera calibration (newest run that has each camera)
    cal: dict[str, Any] = {}
    cal_runs = []
    for f in sorted(res.glob("camera_calibration_*.json")):
        c = json.loads(f.read_text(encoding="utf-8"))
        cal_runs.append(f.name)
        for cid, cc in c.get("cameras", {}).items():
            if cid not in cal or len(cc.get("train", [])) >= len(cal[cid].get("train", [])):
                cal[cid] = {k: cc[k] for k in ("fx", "fy", "cx", "cy", "dist", "std", "fit_rms", "views", "train")
                            if k in cc}
                cal[cid]["run"] = f.name
    (out / "calibration.json").write_text(json.dumps({"cameras": cal, "runs": cal_runs}, indent=2),
                                          encoding="utf-8")

    # trial frame rates from every probe
    fps: dict[str, float] = {}
    for f in sorted(res.glob("probe_*.json")):
        for t in json.loads(f.read_text(encoding="utf-8")).get("stream_trials", []):
            if t.get("verdict") == "WORKS" and t.get("duration_ms"):
                fps[t["open_id"]] = round(sum(t["frames"]) * 1000.0 / t["duration_ms"], 2)
    entries = probe.get("cameras", {}).get("entries", [])
    camera = {
        "listed_ids": probe.get("cameras", {}).get("listed_ids", ["0", "1", "2"]),
        "rear_ids": ["0", "2"], "flash_ids": ["0", "2"],
        "shim": {"target": "/system/lib/hw/camera.universal8895.so", "adds_ids": ["2"],
                 "doc": "android-instruments tools/camshim: without the bind mount the service lists 0 and 1"},
        "probe_trial_fps": fps,
        "characteristics": {e["id"]: e.get("characteristics", {}) for e in entries},
        "physics": _physics(cal, probe),
    }
    (out / "camera.json").write_text(json.dumps(camera, indent=2), encoding="utf-8")

    (out / "props.json").write_text(json.dumps(_props_from_probe(dev), indent=2, sort_keys=True), encoding="utf-8")
    (out / "packages.json").write_text(json.dumps(sorted(SYSTEM_PACKAGES), indent=2), encoding="utf-8")
    (out / "sensors.json").write_text(json.dumps(SENSORS, indent=2), encoding="utf-8")
    (out / "mounts_base.txt").write_text(MOUNTS_BASE, encoding="utf-8")
    fs = out / "fs"
    for rel, text in {
        "proc/cpuinfo": _cpuinfo(dev),
        "proc/meminfo": _meminfo(dev),
        "proc/version": "Linux version 4.4.111-lineage (twin) (clang) #1 SMP PREEMPT\n",
        "system/etc/init/instruments_camshim.rc": (
            "# android-instruments: bind-mount the camera shim over the camera HAL at every boot, before\n"
            "# the camera provider starts (twin copy of tools/camshim/note8_telephoto.py persist)\n"
            "on post-fs-data\n"
            "    mount none /data/local/tmp/instruments/camera.universal8895.so "
            "/system/lib/hw/camera.universal8895.so bind\n"),
        "system/lib/hw/camera.universal8895.so": "twin placeholder: vendor camera HAL (32-bit)\n",
        "system/lib/libexynoscamera3.so": "twin placeholder: vendor libexynoscamera3\n",
        "data/local/tmp/instruments/camera.universal8895.so": "twin placeholder: instruments camera shim\n",
    }.items():
        p = fs / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")

    meta = {
        "model": dev.get("model", "SM-N950F"), "name": "Samsung Galaxy Note8 (greatlte), LineageOS 20",
        "boottime_offset_s": 80000, "built_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": {"results": str(res.name), "probe": probe_f.name,
                    "dumpsys": [x.name for x in (with_shim, without) if x], "calibration": cal_runs},
        "assumed": ASSUMED, "captured_live": False,
    }
    (out / "profile.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------
# Live capture from the real phone
# ------------------------------------------------------------------------------------------
def _adb(serial: str, *args: str, timeout: int = 60) -> str:
    r = subprocess.run(["adb", "-s", serial, *args], capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)}: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.replace("\r\n", "\n")


def capture_live(serial: str, out: str | Path) -> dict[str, Any]:
    """Overwrite a profile's assumed parts with measurements read from the phone. Returns a summary."""
    out = Path(out)
    meta = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    state = _adb(serial, "get-state").strip()
    if state != "device":
        raise RuntimeError(f"phone {serial} is '{state}', not 'device' (authorise USB debugging on the phone)")
    props: dict[str, str] = {}
    for line in _adb(serial, "shell", "getprop").splitlines():
        m = re.match(r"\[(.*?)\]: \[(.*)\]", line)
        if m:
            k, v = m.group(1), m.group(2)
            props[k] = redact_prop(k, v)
    props.setdefault("sim3d.display.size", "1440x2960")
    size = re.search(r"(\d+)x(\d+)", _adb(serial, "shell", "wm", "size"))
    if size:
        props["sim3d.display.size"] = f"{size.group(1)}x{size.group(2)}"
    (out / "props.json").write_text(json.dumps(props, indent=2, sort_keys=True), encoding="utf-8")
    pk = sorted(x[8:].strip() for x in _adb(serial, "shell", "pm", "list", "packages", "-s").splitlines()
                if x.startswith("package:"))
    (out / "packages.json").write_text(json.dumps(pk, indent=2), encoding="utf-8")
    commands = json.loads((out / "commands.json").read_text(encoding="utf-8")) if (out / "commands.json").is_file() else {}
    for cmd in ("dumpsys media.camera", "dumpsys sensorservice", "dumpsys battery", "dumpsys display",
                "uname -a", "cat /proc/version", "df"):  # no `ps -A`: it lists the owner's apps
        try:
            text = redact_text(_adb(serial, "shell", cmd))
        except Exception as e:  # keep going: one failing service must not lose the rest
            text = f"(capture failed: {e})\n"
        slug = re.sub(r"[^a-z0-9]+", "_", cmd.lower()).strip("_")
        (out / "commands" / f"{slug}.txt").write_text(text, encoding="utf-8")
        if cmd == "dumpsys media.camera" and _camera_count(text) == 2:
            commands["dumpsys media.camera#noshim"] = {"file": f"commands/{slug}.txt", "exit": 0, "source": "live"}
            continue
        if cmd.startswith("cat ") or cmd in ("df",):
            continue
        commands[cmd] = {"file": f"commands/{slug}.txt", "exit": 0, "source": "live"}
    (out / "commands.json").write_text(json.dumps(commands, indent=2), encoding="utf-8")
    for rel in ("proc/cpuinfo", "proc/meminfo", "proc/version"):
        try:
            (out / "fs" / rel).write_text(_adb(serial, "shell", "cat", "/" + rel), encoding="utf-8", newline="\n")
        except Exception:
            pass
    try:
        mounts = _adb(serial, "shell", "cat", "/proc/mounts")
        base = "".join(line + "\n" for line in mounts.splitlines()
                       if not line.split()[1:2] or not line.split()[1].startswith(
                           ("/system/lib/hw/camera.universal8895.so", "/system/lib/libexynoscamera3.so")))
        (out / "mounts_base.txt").write_text(base, encoding="utf-8", newline="\n")
    except Exception:
        pass
    meta["captured_live"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    meta["assumed"] = [a for a in meta.get("assumed", []) if a.startswith(("sensors", "camera physics"))]
    (out / "profile.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"props": len(props), "packages": len(pk), "commands": sorted(commands)}
