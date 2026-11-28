"""``sim3d twin``: run and steer the digital twin of a phone.

    sim3d twin up [--port 5600] [--profile SM-N950F] [--time-scale 1]   start in the background, adb connect
    sim3d twin serve ...                                                 same, in the foreground
    sim3d twin status | down | reset
    sim3d twin world show | set k=v ... | reset | scenes
    sim3d twin profile build --results DIR [--out DIR]
    sim3d twin profile capture --serial SERIAL [--out DIR]
    sim3d twin parity --serial SERIAL                                    twin vs phone, same commands

Host tools then talk to ``127.0.0.1:5600`` with plain adb. With the real phone also attached, set
``ANDROID_SERIAL=127.0.0.1:5600`` (or pass ``-s``) so nothing reaches the phone by accident.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_PORT = 5600
DEFAULT_PROFILE = "SM-N950F"


def _state_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "state", None):
        return Path(args.state).expanduser().resolve()
    return Path.home() / ".sim3d" / "twins" / args.profile


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _adb(*a: str, timeout: int = 30) -> subprocess.CompletedProcess:
    exe = shutil.which("adb")
    if not exe:
        return subprocess.CompletedProcess(a, 127, "", "adb not found on PATH")
    return subprocess.run([exe, *a], capture_output=True, text=True, timeout=timeout)


def _info_file(state: Path) -> Path:
    return state / "daemon.json"


# ------------------------------------------------------------------------------------------
# serve / up / down / status
# ------------------------------------------------------------------------------------------
def cmd_serve(args: argparse.Namespace) -> int:
    from sim3d.twin.adbd import AdbDaemon
    from sim3d.twin.device import Device

    state = _state_dir(args)
    dev = Device(args.profile, state, time_scale=args.time_scale)
    daemon = AdbDaemon(dev, host=args.host, port=args.port)
    daemon.start()
    _info_file(state).write_text(json.dumps({"pid": os.getpid(), "host": args.host, "port": args.port,
                                             "serial": daemon.serial, "profile": args.profile,
                                             "time_scale": args.time_scale, "started": time.time()}, indent=2),
                                 encoding="utf-8")
    print(f"sim3d twin of {dev.profile.model} listening on {daemon.serial} (state {state})", flush=True)
    if args.connect:
        r = _adb("connect", daemon.serial)
        print((r.stdout or r.stderr).strip(), flush=True)
    stop = {"flag": False}

    def _stop(*_: Any) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    try:
        while not stop["flag"]:
            time.sleep(0.3)
    finally:
        daemon.stop()
        for pkg in list(dev.am.running):
            dev.am.force_stop(pkg)
        try:
            _info_file(state).unlink()
        except FileNotFoundError:
            pass
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    state = _state_dir(args)
    state.mkdir(parents=True, exist_ok=True)
    serial = f"{args.host}:{args.port}"
    if _port_open(args.host, args.port):
        print(f"already running on {serial}")
    else:
        cmd = [sys.executable, "-m", "sim3d", "twin", "serve", "--port", str(args.port), "--host", args.host,
               "--profile", args.profile, "--state", str(state), "--time-scale", str(args.time_scale)]
        log = open(state / "daemon.log", "ab")  # noqa: SIM115 - handed to the child
        kw: dict[str, Any] = {"stdout": log, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL}
        if os.name == "nt":
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000  # CREATE_NO_WINDOW
        else:
            kw["start_new_session"] = True
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(cmd, env=env, **kw)
        for _ in range(100):
            if _port_open(args.host, args.port):
                break
            if proc.poll() is not None:
                print(f"twin exited with {proc.returncode}; see {state / 'daemon.log'}", file=sys.stderr)
                return 1
            time.sleep(0.1)
        else:
            print(f"twin did not open {serial} in 10 s; see {state / 'daemon.log'}", file=sys.stderr)
            return 1
        print(f"twin of {args.profile} up on {serial} (pid {proc.pid}, state {state})")
    if not args.no_connect:
        r = _adb("connect", serial)
        print((r.stdout or r.stderr).strip())
    print(f"use: adb -s {serial} shell   (or set ANDROID_SERIAL={serial})")
    return 0


def cmd_down(args: argparse.Namespace) -> int:
    state = _state_dir(args)
    info_f = _info_file(state)
    serial = f"{args.host}:{args.port}"
    _adb("disconnect", serial)
    if not info_f.is_file():
        print("not running (no daemon.json)")
        return 0
    info = json.loads(info_f.read_text(encoding="utf-8"))
    pid = int(info["pid"])
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass
    for _ in range(50):
        if not _port_open(info.get("host", args.host), int(info.get("port", args.port))):
            break
        time.sleep(0.1)
    try:
        info_f.unlink()
    except FileNotFoundError:
        pass
    print(f"twin on {info.get('serial', serial)} stopped")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    state = _state_dir(args)
    info_f = _info_file(state)
    up = _port_open(args.host, args.port)
    out: dict[str, Any] = {"serial": f"{args.host}:{args.port}", "listening": up, "state_dir": str(state)}
    if info_f.is_file():
        out["daemon"] = json.loads(info_f.read_text(encoding="utf-8"))
    r = _adb("devices")
    out["adb_devices"] = [line for line in r.stdout.splitlines()[1:] if line.strip()] if r.returncode == 0 else r.stderr
    wf = state / "world.json"
    if wf.is_file():
        out["world"] = json.loads(wf.read_text(encoding="utf-8"))
    print(json.dumps(out, indent=2))
    return 0 if up else 1


def cmd_reset(args: argparse.Namespace) -> int:
    state = _state_dir(args)
    if _port_open(args.host, args.port):
        print("twin is running; `sim3d twin down` first", file=sys.stderr)
        return 1
    if state.is_dir():
        shutil.rmtree(state)
    print(f"factory reset: removed {state}")
    return 0


# ------------------------------------------------------------------------------------------
# world
# ------------------------------------------------------------------------------------------
def cmd_world(args: argparse.Namespace) -> int:
    from sim3d.twin.world import SCENES, World

    state = _state_dir(args)
    serial = f"{args.host}:{args.port}"
    running = _port_open(args.host, args.port)
    if args.action == "scenes":
        for k, v in SCENES.items():
            print(f"{k:14s} {v['doc']} (default width {v['width_mm']} mm)")
        return 0
    if running and args.action in ("set", "reset"):  # the live twin owns the world: go through twinctl
        r = _adb("-s", serial, "shell", "twinctl", "world", args.action, *args.pairs)
        sys.stdout.write(r.stdout)
        sys.stderr.write(r.stderr)
        return r.returncode
    w = World.load(state / "world.json")
    if args.action == "set":
        for pair in args.pairs:
            k, _, v = pair.partition("=")
            w.set(k, v)
    elif args.action == "reset":
        w.reset()
    print(json.dumps(w.to_dict(), indent=2))
    return 0


# ------------------------------------------------------------------------------------------
# profile
# ------------------------------------------------------------------------------------------
def cmd_profile(args: argparse.Namespace) -> int:
    from sim3d.twin import profile_build
    from sim3d.twin.device import PROFILES_DIR

    out = Path(args.out) if args.out else PROFILES_DIR / args.profile
    if args.action == "build":
        if not args.results:
            print("--results DIR is required (android-instruments results/<model>)", file=sys.stderr)
            return 2
        print(profile_build.build_from_results(args.results, out))
        return 0
    if args.action == "capture":
        if not args.serial:
            print("--serial SERIAL of the real phone is required", file=sys.stderr)
            return 2
        print(json.dumps(profile_build.capture_live(args.serial, out), indent=2))
        return 0
    return 2


# ------------------------------------------------------------------------------------------
# parity: same commands on the phone and on the twin
# ------------------------------------------------------------------------------------------
PARITY_COMMANDS = [
    "getprop ro.product.model", "getprop ro.product.device", "getprop ro.build.version.release",
    "getprop ro.build.version.sdk", "getprop ro.debuggable", "getprop ro.board.platform", "id -u",
    "echo $((1+1))", "ls /sdcard/Android/data", "wm size", "pm path android", "uname -m",
    # shell grammar: per-command expansion, loops, conditionals, field splitting
    "X=7; echo $X $((X*3))", "for i in 3 1 2; do echo $i; done | sort",
    "if [ -d /sdcard ]; then echo y; else echo n; fi; echo $(echo a; echo b)",
]


def cmd_parity(args: argparse.Namespace) -> int:
    twin = f"{args.host}:{args.port}"
    rows, diffs = [], 0
    for cmd in PARITY_COMMANDS + list(args.extra or []):
        real = _adb("-s", args.serial, "shell", cmd)
        tw = _adb("-s", twin, "shell", cmd)
        ro, to = real.stdout.strip(), tw.stdout.strip()
        same = ro == to and real.returncode == tw.returncode
        diffs += not same
        rows.append({"command": cmd, "same": same, "phone": ro[:300], "twin": to[:300],
                     "phone_exit": real.returncode, "twin_exit": tw.returncode})
    for name, cmd in (("camera devices", "dumpsys media.camera"),):
        import re
        counts = []
        for s in (args.serial, twin):
            m = re.search(r"Number of camera devices: (\d+)", _adb("-s", s, "shell", cmd).stdout)
            counts.append(m.group(1) if m else None)
        same = counts[0] == counts[1]
        diffs += not same
        rows.append({"command": f"{cmd} ({name})", "same": same, "phone": counts[0], "twin": counts[1]})
    report = {"phone": args.serial, "twin": twin, "differences": diffs, "rows": rows}
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0 if diffs == 0 else 1


# ------------------------------------------------------------------------------------------
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", default=DEFAULT_PROFILE, help="profile name or directory (default SM-N950F)")
    p.add_argument("--state", help="state directory (default ~/.sim3d/twins/<profile>)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)


def register(subparsers: Any) -> None:
    twin = subparsers.add_parser("twin", help="digital twin of a phone, reachable with plain adb")
    tsub = twin.add_subparsers(dest="twin_cmd", required=True)

    for name, fn, hlp in (("serve", cmd_serve, "run the twin in the foreground"),
                          ("up", cmd_up, "start the twin in the background and adb connect")):
        p = tsub.add_parser(name, help=hlp)
        _common(p)
        p.add_argument("--time-scale", type=float, default=1.0,
                       help="twin clock rate vs the wall clock (2 = runs twice as fast)")
        if name == "serve":
            p.add_argument("--connect", action="store_true", help="adb connect once listening")
        else:
            p.add_argument("--no-connect", action="store_true", help="do not run adb connect")
        p.set_defaults(func=fn)
    for name, fn, hlp in (("down", cmd_down, "stop the background twin"),
                          ("status", cmd_status, "is the twin up; adb devices; world"),
                          ("reset", cmd_reset, "factory reset: wipe the state directory")):
        p = tsub.add_parser(name, help=hlp)
        _common(p)
        p.set_defaults(func=fn)

    p = tsub.add_parser("world", help="what the cameras see, light, how the phone is held")
    _common(p)
    p.add_argument("action", choices=["show", "set", "reset", "scenes"])
    p.add_argument("pairs", nargs="*", help="key=value (JSON values), e.g. distance_m=0.12 holder=handheld")
    p.set_defaults(func=cmd_world)

    p = tsub.add_parser("profile", help="build a profile from results, or capture one from the phone")
    _common(p)
    p.add_argument("action", choices=["build", "capture"])
    p.add_argument("--results", help="android-instruments results/<model> directory (build)")
    p.add_argument("--serial", help="adb serial of the real phone (capture)")
    p.add_argument("--out", help="profile directory to write (default: the packaged profile)")
    p.set_defaults(func=cmd_profile)

    p = tsub.add_parser("parity", help="run the same shell commands on the phone and on the twin")
    _common(p)
    p.add_argument("--serial", required=True, help="adb serial of the real phone")
    p.add_argument("--extra", nargs="*", help="more shell commands to compare")
    p.add_argument("--out", help="write the JSON report here")
    p.set_defaults(func=cmd_parity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sim3d-twin")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    args = parser.parse_args(["twin", *(sys.argv[1:] if argv is None else argv)])
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
