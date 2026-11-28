"""The virtual device: profile, filesystem, packages, activities, logcat and settings.

A ``Device`` is what the adb daemon and the shell talk to. Everything stateful lives under
``state_dir`` so a twin survives restarts like a phone survives a reboot, and ``reset()`` gives a
clean slate (factory reset).
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from sim3d.twin.axml import apk_info
from sim3d.twin.vfs import Vfs

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"
LEVELS = "VDIWEF"


# ------------------------------------------------------------------------------------------
# Profile
# ------------------------------------------------------------------------------------------
@dataclass
class Profile:
    """Everything measured on the real phone. See ``profiles/README.md`` for the layout."""

    root: Path
    meta: dict[str, Any]
    props: dict[str, str]
    commands: dict[str, dict[str, Any]]
    camera: dict[str, Any]
    sensors: list[dict[str, Any]]
    calibration: dict[str, Any]
    packages: list[str]

    @classmethod
    def load(cls, name_or_path: str | Path) -> "Profile":
        p = Path(name_or_path)
        if not p.exists():
            p = PROFILES_DIR / str(name_or_path)
        if not (p / "profile.json").is_file():
            raise FileNotFoundError(f"no profile.json in {p}")

        def _j(name: str, default: Any) -> Any:
            f = p / name
            return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else default

        meta = _j("profile.json", {})
        commands = _j("commands.json", {})
        # Large recorded outputs live in commands/<slug>.txt; commands.json points at them.
        for _cmd, rec in commands.items():
            if "file" in rec and "stdout" not in rec:
                rec["stdout"] = (p / rec["file"]).read_text(encoding="utf-8", errors="replace")
        return cls(root=p, meta=meta, props=_j("props.json", {}), commands=commands,
                   camera=_j("camera.json", {}), sensors=_j("sensors.json", []),
                   calibration=_j("calibration.json", {}), packages=_j("packages.json", []))

    @property
    def model(self) -> str:
        return self.props.get("ro.product.model", self.meta.get("model", "unknown"))


# ------------------------------------------------------------------------------------------
# Logcat
# ------------------------------------------------------------------------------------------
@dataclass
class LogEntry:
    t: float
    pid: int
    tid: int
    level: str
    tag: str
    msg: str

    def format(self, fmt: str = "threadtime") -> str:
        ts = dt.datetime.fromtimestamp(self.t)
        stamp = ts.strftime("%m-%d %H:%M:%S.") + f"{ts.microsecond // 1000:03d}"
        if fmt == "brief":
            return f"{self.level}/{self.tag}({self.pid:5d}): {self.msg}"
        if fmt == "tag":
            return f"{self.level}/{self.tag}: {self.msg}"
        if fmt == "raw":
            return self.msg
        if fmt == "time":
            return f"{stamp} {self.level}/{self.tag}({self.pid:5d}): {self.msg}"
        return f"{stamp} {self.pid:5d} {self.tid:5d} {self.level} {self.tag}: {self.msg}"


class Logcat:
    def __init__(self, maxlen: int = 50_000):
        self.buf: collections.deque[LogEntry] = collections.deque(maxlen=maxlen)
        self.cond = threading.Condition()

    def log(self, level: str, tag: str, msg: str, pid: int = 1000, tid: int | None = None) -> None:
        with self.cond:
            for line in str(msg).splitlines() or [""]:
                self.buf.append(LogEntry(time.time(), pid, tid or pid, level, tag, line))
            self.cond.notify_all()

    def clear(self) -> None:
        with self.cond:
            self.buf.clear()


# ------------------------------------------------------------------------------------------
# Intents, apps
# ------------------------------------------------------------------------------------------
@dataclass
class Intent:
    component: str | None = None  # "pkg/.Activity" or "pkg/pkg.Activity"
    action: str | None = None
    data: str | None = None
    categories: list[str] = field(default_factory=list)
    extras: dict[str, Any] = field(default_factory=dict)
    wait: bool = False
    force_stop_first: bool = False

    @property
    def package(self) -> str | None:
        return self.component.split("/", 1)[0] if self.component else None

    @property
    def activity(self) -> str | None:
        if not self.component or "/" not in self.component:
            return None
        pkg, act = self.component.split("/", 1)
        return pkg + act if act.startswith(".") else act

    def describe(self) -> str:
        parts = []
        if self.action:
            parts.append(f"act={self.action}")
        if self.data:
            parts.append(f"dat={self.data}")
        if self.component:
            parts.append(f"cmp={self.component}")
        if self.extras:
            parts.append("(has extras)")
        return "Intent { " + " ".join(parts) + " }"


_EXTRA_TYPES: dict[str, Callable[[str], Any]] = {
    "--es": str, "-e": str, "--ei": int, "--el": int, "--ef": float, "--ed": float,
    "--eu": str, "--ecn": str,
    "--ez": lambda v: v.lower() in ("true", "t", "1"),
}
_ARRAY_TYPES: dict[str, Callable[[str], Any]] = {
    "--esa": str, "--eia": int, "--ela": int, "--efa": float, "--eda": float,
}


def parse_intent(args: list[str]) -> Intent:
    """Parse ``am start`` / ``am broadcast`` arguments the way ``am`` does."""
    it = Intent()
    i = 0
    while i < len(args):
        a = args[i]
        nxt = args[i + 1] if i + 1 < len(args) else ""
        if a == "-n":
            it.component, i = nxt, i + 2
        elif a == "-a":
            it.action, i = nxt, i + 2
        elif a == "-d":
            it.data, i = nxt, i + 2
        elif a == "-c":
            it.categories.append(nxt)
            i += 2
        elif a in ("-t", "-f", "--user", "--display", "--windowingMode", "--activityType", "-p"):
            i += 2
        elif a == "-W":
            it.wait, i = True, i + 1
        elif a == "-S":
            it.force_stop_first, i = True, i + 1
        elif a == "--esn":
            it.extras[nxt] = None
            i += 2
        elif a in _EXTRA_TYPES:
            it.extras[nxt] = _EXTRA_TYPES[a](args[i + 2]) if i + 2 < len(args) else None
            i += 3
        elif a in _ARRAY_TYPES:
            vals = args[i + 2].split(",") if i + 2 < len(args) else []
            it.extras[nxt] = [_ARRAY_TYPES[a](v) for v in vals]
            i += 3
        elif a.startswith("-"):
            i += 1
        else:
            if it.component is None and "/" in a:
                it.component = a
            i += 1
    return it


class VirtualApp:
    """Behaviour model of an Android app. Subclasses set ``package`` and override ``run``."""

    package = ""
    label = ""

    def __init__(self, device: "Device"):
        self.device = device
        self.pid = device.next_pid()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.intent: Intent | None = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    @property
    def files_dir(self) -> str:
        """``Context.getExternalFilesDir(null)``."""
        return f"/storage/emulated/0/Android/data/{self.package}/files"

    def log(self, level: str, tag: str, msg: str) -> None:
        self.device.logcat.log(level, tag, msg, pid=self.pid)

    def start(self, intent: Intent) -> None:
        self.intent = intent
        self.stop_event.clear()
        self.device.vfs.mkdir(self.files_dir, parents=True)
        self.thread = threading.Thread(target=self._guarded, name=f"app:{self.package}", daemon=True)
        self.thread.start()

    def _guarded(self) -> None:
        try:
            self.run(self.intent or Intent())
        except Exception:  # an app crash: logged like AndroidRuntime does
            import traceback
            self.log("E", "AndroidRuntime", f"FATAL EXCEPTION: main\nProcess: {self.package}, PID: {self.pid}\n"
                     + traceback.format_exc())

    def run(self, intent: Intent) -> None:  # pragma: no cover - default does nothing
        self.stop_event.wait()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)

    def sleep(self, seconds: float) -> bool:
        """Sleep in simulated time; returns False if the app was stopped meanwhile."""
        return not self.stop_event.wait(seconds / max(self.device.time_scale, 1e-6))


class GenericApp(VirtualApp):
    """Installed app without a behaviour model: it starts, idles, logs, and can be stopped."""

    def run(self, intent: Intent) -> None:
        self.log("I", "sim3d.twin", f"{self.package}: no behaviour model; idling (start extras {intent.extras})")
        self.stop_event.wait()


# ------------------------------------------------------------------------------------------
# Package manager
# ------------------------------------------------------------------------------------------
class PackageManager:
    def __init__(self, device: "Device"):
        self.device = device
        self.path = device.state_dir / "packages.json"
        self.user: dict[str, dict[str, Any]] = (
            json.loads(self.path.read_text(encoding="utf-8")) if self.path.is_file() else {}
        )

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.user, indent=2), encoding="utf-8")

    @property
    def system(self) -> list[str]:
        return self.device.profile.packages

    def all(self) -> list[str]:
        return sorted(set(self.system) | set(self.user))

    def installed(self, pkg: str) -> bool:
        return pkg in self.user or pkg in self.system

    def install(self, apk: bytes, flags: list[str]) -> str:
        try:
            info = apk_info(apk)
        except Exception as e:  # not a zip / no manifest
            return f"Failure [INSTALL_PARSE_FAILED_NOT_APK: {e}]"
        pkg = info.get("package")
        if not pkg:
            return "Failure [INSTALL_PARSE_FAILED_MANIFEST_MALFORMED]"
        if pkg in self.user and "-r" not in flags and "--replace" not in flags:
            pass  # Android >= 7 replaces by default; keep for fidelity with modern pm
        apk_dir = f"/data/app/~~sim3d/{pkg}-1"
        self.device.vfs.mkdir(apk_dir, parents=True, force=True)
        self.device.vfs.write(f"{apk_dir}/base.apk", apk, force=True)
        perms = info.get("permissions", []) if "-g" in flags else []
        prev = self.user.get(pkg, {})
        self.user[pkg] = {
            "path": f"{apk_dir}/base.apk", "versionCode": info.get("versionCode"),
            "versionName": info.get("versionName"), "activities": info.get("activities"),
            "launcher": info.get("launcher"), "requested": info.get("permissions"),
            "granted": sorted(set(prev.get("granted", [])) | set(perms)),
            "installed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        self._save()
        self.device.logcat.log("I", "PackageManager", f"Package {pkg} installed (twin)")
        return "Success"

    def uninstall(self, pkg: str) -> str:
        if pkg not in self.user:
            return "Failure [DELETE_FAILED_INTERNAL_ERROR]"
        self.device.am.force_stop(pkg)
        del self.user[pkg]
        self._save()
        for d in (f"/storage/emulated/0/Android/data/{pkg}", f"/data/data/{pkg}"):
            if self.device.vfs.exists(d):
                shutil.rmtree(self.device.vfs.host(d), ignore_errors=True)
        return "Success"

    def grant(self, pkg: str, perm: str, grant: bool = True) -> str | None:
        if not self.installed(pkg):
            return f"Exception occurred while executing 'grant':\njava.lang.IllegalArgumentException: Unknown package: {pkg}"
        if pkg in self.user:
            g = set(self.user[pkg].get("granted", []))
            (g.add if grant else g.discard)(perm)
            self.user[pkg]["granted"] = sorted(g)
            self._save()
        return None

    def clear(self, pkg: str) -> str:
        if not self.installed(pkg):
            return "Failed"
        self.device.am.force_stop(pkg)
        for d in (f"/storage/emulated/0/Android/data/{pkg}", f"/data/data/{pkg}"):
            if self.device.vfs.exists(d):
                shutil.rmtree(self.device.vfs.host(d), ignore_errors=True)
        return "Success"


# ------------------------------------------------------------------------------------------
# Activity manager
# ------------------------------------------------------------------------------------------
class ActivityManager:
    def __init__(self, device: "Device"):
        self.device = device
        self.running: dict[str, VirtualApp] = {}
        self.lock = threading.Lock()

    def app_class(self, pkg: str) -> type[VirtualApp]:
        from sim3d.twin.apps import REGISTRY
        return REGISTRY.get(pkg, GenericApp)

    def start(self, intent: Intent) -> tuple[str, int]:
        pkg = intent.package
        lines = [f"Starting: {intent.describe()}"]
        if not pkg or not self.device.pm.installed(pkg):
            lines.append(f"Error type 3\nError: Activity class {{{intent.component}}} does not exist.")
            return "\n".join(lines) + "\n", 0
        with self.lock:
            if intent.force_stop_first:
                self.force_stop(pkg)
            app = self.running.get(pkg)
            launch = "WARM" if app and app.running else "COLD"
            if not (app and app.running):
                cls = self.app_class(pkg)
                app = cls(self.device)
                app.package = pkg
                self.running[pkg] = app
                self.device.logcat.log("I", "ActivityTaskManager",
                                       f"START u0 {{{intent.describe()[9:-2]}}} from uid 2000", pid=1312)
                app.start(intent)
            else:
                self.device.logcat.log("I", "ActivityTaskManager",
                                       f"START u0 (new intent to running app) {intent.component}", pid=1312)
                if hasattr(app, "on_new_intent"):
                    app.on_new_intent(intent)
        if intent.wait:
            act = intent.component
            lines += ["Status: ok", f"LaunchState: {launch}", f"Activity: {act}", "TotalTime: 412",
                      "WaitTime: 418", "Complete"]
        return "\n".join(lines) + "\n", 0

    def force_stop(self, pkg: str) -> None:
        app = self.running.pop(pkg, None)
        if app:
            app.stop()
            self.device.logcat.log("I", "ActivityManager", f"Force stopping {pkg} appid=10200 user=0: from pid 2000",
                                   pid=1312)

    def pid_of(self, pkg: str) -> int | None:
        app = self.running.get(pkg)
        return app.pid if app and app.running else None


# ------------------------------------------------------------------------------------------
# Device
# ------------------------------------------------------------------------------------------
class Device:
    def __init__(self, profile: Profile | str = "SM-N950F", state_dir: Path | None = None,
                 time_scale: float = 1.0, world: Any = None):
        self.profile = profile if isinstance(profile, Profile) else Profile.load(profile)
        default_state = Path.home() / ".sim3d" / "twins" / self.profile.model
        self.state_dir = Path(state_dir) if state_dir else default_state
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.vfs = Vfs(self.state_dir / "fs")
        self.time_scale = time_scale
        self.boot_time = time.time()
        self.logcat = Logcat()
        self._pid = 5000
        self._pid_lock = threading.Lock()
        settings_file = self.state_dir / "settings.json"
        self.settings: dict[str, dict[str, str]] = (
            json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.is_file()
            else {"system": {}, "secure": {}, "global": {}}
        )
        self.root = False
        self.reverse: dict[str, str] = {}
        self.forward: dict[str, str] = {}
        self.reverse_transport: Any = None  # adbd transport that carries `adb reverse` streams
        self.listeners: dict[int, Callable[[Any], None]] = {}  # device localhost services
        self.daemon: Any = None
        self.pm = PackageManager(self)
        self.am = ActivityManager(self)
        self.props = dict(self.profile.props)
        self.props.update({"sys.boot_completed": "1", "dev.bootcomplete": "1", "init.svc.adbd": "running",
                           "ro.sim3d.twin": "1", "ro.sim3d.profile": self.profile.root.name})
        self.screen_on = True
        self.keyguard = False
        if world is None:
            from sim3d.twin.world import World
            world = World.load(self.state_dir / "world.json", self.profile)
        self.world = world
        self._seed_fs()
        self.vfs.dynamic["/proc/mounts"] = lambda: self.proc_mounts().encode()
        self.vfs.dynamic["/proc/self/mounts"] = self.vfs.dynamic["/proc/mounts"]
        self.vfs.dynamic["/proc/uptime"] = lambda: f"{self.uptime():.2f} {self.uptime() * 6.1:.2f}\n".encode()
        self._init_scripts()
        self.logcat.log("I", "sim3d.twin", f"twin of {self.profile.model} booted (state {self.state_dir})", pid=1)

    # -- mounts and the camera shim ------------------------------------------------------------
    def proc_mounts(self) -> str:
        f = self.profile.root / "mounts_base.txt"
        base = f.read_text(encoding="utf-8") if f.is_file() else "/dev/root / ext4 ro,seclabel,relatime 0 0\n"
        if self.vfs.system_writable:
            base = base.replace("/dev/root / ext4 ro,", "/dev/root / ext4 rw,")
        dev_of = {"/data": "/dev/block/sda28 ", "/system": "/dev/root "}
        extra = "".join(
            f"{dev_of['/data'] if src.startswith('/data') else dev_of['/system']}{dst} ext4 "
            "rw,seclabel,nosuid,nodev,noatime,noauto_da_alloc 0 0\n" for dst, src in self.vfs.binds.items())
        return base + extra

    def _init_scripts(self) -> None:
        """init: apply `mount none SRC DST bind` lines of /system/etc/init/*.rc (camshim persist)."""
        d = self.vfs.host("/system/etc/init")
        if not d.is_dir():
            return
        for rc in sorted(d.glob("*.rc")):
            for line in rc.read_text(encoding="utf-8", errors="replace").splitlines():
                w = line.split()
                if len(w) == 5 and w[0] == "mount" and w[4] == "bind" and self.vfs.exists(w[2]):
                    self.vfs.binds[w[3]] = w[2]
                    self.logcat.log("I", "init", f"{rc.name}: bind {w[2]} -> {w[3]}", pid=1)

    def camera_ids(self) -> list[str]:
        """Camera ids the camera service lists now (the telephoto needs the shim bind-mounted)."""
        ids = list(self.profile.camera.get("listed_ids", ["0", "1", "2"]))
        shim = self.profile.camera.get("shim")
        if shim and shim.get("target") not in self.vfs.binds:
            ids = [i for i in ids if i not in shim.get("adds_ids", [])]
        return ids

    def next_pid(self) -> int:
        with self._pid_lock:
            self._pid += 7
            return self._pid

    def save_settings(self) -> None:
        (self.state_dir / "settings.json").write_text(json.dumps(self.settings, indent=2), encoding="utf-8")

    def _seed_fs(self) -> None:
        seed = self.profile.root / "fs"
        if not seed.is_dir():
            return
        for f in seed.rglob("*"):
            if f.is_file():
                dst = self.vfs.root / f.relative_to(seed)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(f, dst)

    def uptime(self) -> float:
        """Seconds since boot on the twin's clock (runs ``time_scale`` times faster than the wall)."""
        return (time.time() - self.boot_time) * self.time_scale

    def set_time_scale(self, scale: float) -> None:
        """Change the clock rate without making BOOTTIME jump."""
        up = self.uptime()
        self.time_scale = max(float(scale), 1e-3)
        self.boot_time = time.time() - up / self.time_scale

    def boottime_s(self) -> float:
        return self.boottime_ns() / 1e9

    def boottime_ns(self) -> int:
        """CLOCK_BOOTTIME in ns (the base of camera and sensor timestamps on this phone)."""
        return int(self.uptime() * 1e9) + int(self.profile.meta.get("boottime_offset_s", 80_000) * 1e9)

    def on_file_pushed(self, path: str) -> None:
        self.logcat.log("D", "adbd", f"sync: wrote {path}", pid=2350)

    def reboot(self) -> None:
        for pkg in list(self.am.running):
            self.am.force_stop(pkg)
        self.boot_time = time.time()
        self.root = False
        self.vfs.system_writable = False
        self.vfs.binds.clear()
        self.reverse.clear()
        self.logcat.clear()
        self._init_scripts()
        self.logcat.log("I", "sim3d.twin", f"twin of {self.profile.model} rebooted", pid=1)

    def reset(self) -> None:
        """Factory reset: stop apps, wipe state, reseed."""
        for pkg in list(self.am.running):
            self.am.force_stop(pkg)
        shutil.rmtree(self.state_dir, ignore_errors=True)
        self.__init__(self.profile, self.state_dir, self.time_scale)
