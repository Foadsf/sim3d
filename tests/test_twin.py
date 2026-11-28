"""Digital twin of the SM-N950F: shell, filesystem, camshim model, ADB wire protocol, apps.

The wire-protocol tests drive the twin with a minimal ADB *host* written here from AOSP
protocol.txt, so they run without platform-tools. ``test_real_adb_*`` additionally use the real
``adb`` binary when it is on PATH (skipped otherwise)."""
from __future__ import annotations

import json
import shutil
import socket
import struct
import subprocess
import time

import numpy as np
import pytest

from sim3d.twin.adbd import AdbDaemon
from sim3d.twin.device import Device
from sim3d.twin.protocol import (A_CLSE, A_CNXN, A_OKAY, A_OPEN, A_VERSION, A_WRTE, HEADER, MAX_PAYLOAD,
                                 SHELL_EXIT, SHELL_PKT, SHELL_STDOUT, Message, unpack_header)
from sim3d.twin.shell import Shell


@pytest.fixture()
def dev(tmp_path):
    d = Device("SM-N950F", tmp_path / "state")
    yield d
    for pkg in list(d.am.running):
        d.am.force_stop(pkg)


def sh(d: Device, line: str, stdin: bytes = b"") -> tuple[str, str, int]:
    o, e, c = Shell(d).capture(line, stdin)
    return o.decode(), e.decode(), c


# -- identity and provenance -----------------------------------------------------------------
def test_identity_props(dev):
    assert sh(dev, "getprop ro.product.model")[0].strip() == "SM-N950F"
    assert sh(dev, "getprop ro.sim3d.twin")[0].strip() == "1"  # agents can always tell twin from phone
    assert sh(dev, "getprop ro.serialno")[0].strip().startswith("TWIN")
    assert sh(dev, "id")[0].startswith("uid=2000(shell)")


def test_shell_parity_cases(dev):
    """Commands that differed from the real phone in `sim3d twin parity` (2026-11-28)."""
    assert sh(dev, "id -u")[0] == "2000\n"
    assert sh(dev, "echo $((1+1))")[0] == "2\n"
    assert sh(dev, 'X=7; echo "$(( X * 3 - -1 ))" $((7/2)) $((-7/2)) $((2>1))')[0] == "22 3 -3 1\n"
    assert sh(dev, "pm path android")[0] == "package:/system/framework/framework-res.apk\n"


@pytest.mark.parametrize("line, out", [
    ("X=7; echo $X", "7\n"),  # expansion happens when each command runs, not when the line is read
    ("X=7 && echo $X", "7\n"),
    ("for i in 3 1 2; do echo $i; done | sort", "1\n2\n3\n"),
    ("for f in a b c; do [ $f = b ] && continue; echo $f; done", "a\nc\n"),
    ("i=0; while [ $i -lt 3 ]; do echo $i; i=$((i+1)); done", "0\n1\n2\n"),
    ("if false; then echo a; elif [ -d /sdcard ]; then echo b; else echo c; fi", "b\n"),
    ("false || echo fallback; echo $?", "fallback\n0\n"),
    ("echo $(echo e; echo f) $EMPTY 'g;h'", "e f g;h\n"),  # field splitting, empty expansion, quoting
    ("echo a # b; echo c", "a\n"),
])
def test_shell_lists_and_compound_commands(dev, line, out):
    assert sh(dev, line)[0] == out


def test_shell_syntax_error(dev):
    o, e, c = sh(dev, "if true; then echo x")
    assert (o, c) == ("", 1) and "syntax error" in e


# -- filesystem ------------------------------------------------------------------------------
def test_sdcard_alias_and_readonly_system(dev):
    o, e, c = sh(dev, "echo hi > /sdcard/Download/a.txt && cat /storage/emulated/0/Download/a.txt")
    assert (o, c) == ("hi\n", 0)
    o, e, c = sh(dev, "touch /system/x")
    assert c != 0 and "Read-only file system" in e
    assert "DCIM" in sh(dev, "ls /sdcard")[0]


# -- camshim: the bind mount decides whether the telephoto (id 2) is listed ------------------
def test_camshim_bind_controls_camera_list(dev):
    assert dev.camera_ids() == ["0", "1", "2"]  # seeded state = shim persisted, like the real phone
    assert "camera.universal8895.so" in sh(dev, "cat /proc/mounts")[0]
    o, e, c = sh(dev, "umount /system/lib/hw/camera.universal8895.so")
    assert c != 0, "umount must need root"
    dev.root = True
    assert sh(dev, "umount /system/lib/hw/camera.universal8895.so")[2] == 0
    assert dev.camera_ids() == ["0", "1"]
    assert "Device 2" not in sh(dev, "dumpsys media.camera")[0]
    assert sh(dev, "umount /system/lib/hw/camera.universal8895.so")[2] != 0  # not mounted any more
    dev.reboot()  # init re-applies instruments_camshim.rc
    assert dev.camera_ids() == ["0", "1", "2"]


def test_mount_requires_root_and_remount(dev):
    assert sh(dev, "mount -o remount,rw /system")[2] != 0
    dev.root = True
    assert sh(dev, "mount -o remount,rw /system")[2] == 0
    assert sh(dev, "touch /system/x")[2] == 0


# -- clock ---------------------------------------------------------------------------------
def test_boottime_offset_and_monotonic(dev):
    t0 = dev.boottime_ns()
    time.sleep(0.05)
    t1 = dev.boottime_ns()
    assert t1 > t0 and t0 > 80_000 * 10**9  # profile boottime offset, like a phone up for a day


# -- physics -------------------------------------------------------------------------------
def test_still_rig_gyro_matches_real_tripod_range(dev):
    """Real SM-N950F tripod series poses peak at 0.0014-0.0056 rad/s (gyro norm); 35 mdps LSB."""
    from sim3d.twin.camera import GYRO_LSB_RAD_S, Rig
    from sim3d.twin.world import World
    for holder in ("stand", "tripod"):
        w = World()
        w.set("holder", holder)
        _, g, _ = Rig(w).imu(100.0, 105.0)
        peak = np.linalg.norm(g, axis=1).max()
        assert 0.001 < peak < 0.0056, (holder, peak)
        assert np.allclose(np.round(g / GYRO_LSB_RAD_S), g / GYRO_LSB_RAD_S, atol=1e-6)


def test_usaf_bars_stay_on_card():
    from sim3d.twin.camera import usaf_rects
    for W in (20.0, 60.0, 200.0):
        r = np.array(usaf_rects(W))
        assert len(r) > 100
        assert r[:, [0, 2]].min() >= -W / 2 and r[:, [0, 2]].max() <= W / 2
        assert r[:, [1, 3]].min() >= -0.4 * W and r[:, [1, 3]].max() <= 0.4 * W


def test_charuco_render_decodes_and_scales(dev):
    """The camera must see the board un-mirrored (ArUco decodes it) at the requested size."""
    cv2 = pytest.importorskip("cv2")
    from sim3d.twin.camera import Camera, CamSpec, Rig
    from sim3d.twin.world import World
    spec = CamSpec.from_profile(dev.profile, "0")
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100))
    sizes = {}
    for width in (297.0, 108.0):  # A4 board (20 mm squares), screen target (7.275 mm squares)
        w = World()
        w.update(scene="charuco", width_mm=width, distance_m=0.10)
        cam = Camera(spec, w, Rig(w))
        y = cam.capture(100.0, 10_000_000, 100, 10.0, False)
        corners, ids, _ = det.detectMarkers(y)
        assert ids is not None and len(ids) >= 4, width
        sizes[width] = float(np.mean([np.linalg.norm(c[0][0] - c[0][1]) for c in corners]))
    assert sizes[108.0] / sizes[297.0] == pytest.approx(108.0 / 297.0, rel=0.05)


# -- minimal ADB host --------------------------------------------------------------------------
class Host:
    def __init__(self, port: int):
        self.s = socket.create_connection(("127.0.0.1", port), timeout=20)
        self.next_id = 1
        self.send(Message(A_CNXN, A_VERSION, MAX_PAYLOAD, b"host::\0"))
        m = self.recv()
        assert m.command == A_CNXN
        self.banner = m.data.decode()

    def send(self, m: Message) -> None:
        self.s.sendall(m.pack())

    def _exact(self, n: int) -> bytes:
        b = b""
        while len(b) < n:
            chunk = self.s.recv(n - len(b))
            if not chunk:
                raise EOFError
            b += chunk
        return b

    def recv(self) -> Message:
        cmd, a0, a1, n, _, _ = unpack_header(self._exact(HEADER.size))
        return Message(cmd, a0, a1, self._exact(n) if n else b"")

    def service(self, name: str, payload: bytes = b"") -> bytes:
        """Open ``name``, optionally write ``payload``, return everything until CLSE."""
        lid = self.next_id
        self.next_id += 1
        self.send(Message(A_OPEN, lid, 0, name.encode() + b"\0"))
        m = self.recv()
        assert m.command == A_OKAY, m.name
        rid = m.arg0
        if payload:
            self.send(Message(A_WRTE, lid, rid, payload))
        out = b""
        while True:
            m = self.recv()
            if m.command == A_WRTE:
                out += m.data
                self.send(Message(A_OKAY, lid, rid))
            elif m.command == A_CLSE:
                self.send(Message(A_CLSE, lid, rid))
                return out


def shell_v2_stdout(raw: bytes) -> tuple[bytes, int]:
    out, code, i = b"", None, 0
    while i < len(raw):
        kind, n = SHELL_PKT.unpack_from(raw, i)
        body = raw[i + SHELL_PKT.size:i + SHELL_PKT.size + n]
        i += SHELL_PKT.size + n
        if kind == SHELL_STDOUT:
            out += body
        elif kind == SHELL_EXIT:
            code = body[0]
    return out, code


@pytest.fixture()
def daemon(dev):
    d = AdbDaemon(dev, port=0).start()
    yield d
    d.stop()


def test_wire_banner_and_shell_v2(daemon):
    h = Host(daemon.port)
    assert h.banner.startswith("device::") and "ro.product.model=SM-N950F" in h.banner
    assert "shell_v2" in h.banner
    out, code = shell_v2_stdout(h.service("shell,v2,raw:getprop ro.product.model; exit 3"))
    assert out == b"SM-N950F\n" and code == 3


def test_wire_sync_push_pull_roundtrip(daemon):
    data = bytes(range(256)) * 400  # 100 KB, several DATA chunks
    h = Host(daemon.port)
    path = b"/data/local/tmp/blob.bin"
    send = b"SEND" + struct.pack("<I", len(path) + 6) + path + b",33188"
    for k in range(0, len(data), 64 * 1024):
        c = data[k:k + 64 * 1024]
        send += b"DATA" + struct.pack("<I", len(c)) + c
    send += b"DONE" + struct.pack("<I", 1_700_000_000) + b"QUIT" + struct.pack("<I", 0)
    reply = h.service("sync:", send)
    assert reply[:4] == b"OKAY", reply[:40]
    recv = b"RECV" + struct.pack("<I", len(path)) + path + b"QUIT" + struct.pack("<I", 0)
    raw, got, i = h.service("sync:", recv), b"", 0
    while raw[i:i + 4] == b"DATA":
        n = struct.unpack_from("<I", raw, i + 4)[0]
        got += raw[i + 8:i + 8 + n]
        i += 8 + n
    assert raw[i:i + 4] == b"DONE" and got == data


def test_wire_reverse_list_has_no_extra_okay(daemon):
    """Device adbd answers list-forward with a bare length-prefixed string (the OKAY is host-side)."""
    h = Host(daemon.port)
    assert h.service("reverse:forward:tcp:19780;tcp:19780") == b"OKAY"
    lst = h.service("reverse:list-forward")
    n = int(lst[:4], 16)
    assert lst[4:4 + n] == b"UsbFfs tcp:19780 tcp:19780\n"


# -- real adb.exe (optional) ---------------------------------------------------------------------
ADB = shutil.which("adb")


@pytest.mark.skipif(ADB is None, reason="platform-tools adb not on PATH")
def test_real_adb_connect_shell_push(daemon, tmp_path):
    serial = daemon.serial

    def adb(*a: str) -> subprocess.CompletedProcess:
        return subprocess.run([ADB, *a], capture_output=True, text=True, timeout=60)

    try:
        assert "connected" in adb("connect", serial).stdout
        assert adb("-s", serial, "shell", "getprop", "ro.product.model").stdout.strip() == "SM-N950F"
        r = adb("-s", serial, "shell", "exit 7")
        assert r.returncode == 7  # shell_v2 exit status reaches the host
        f = tmp_path / "x.bin"
        f.write_bytes(np.random.default_rng(0).bytes(300_000))
        assert adb("-s", serial, "push", str(f), "/sdcard/x.bin").returncode == 0
        back = tmp_path / "y.bin"
        assert adb("-s", serial, "pull", "/sdcard/x.bin", str(back)).returncode == 0
        assert back.read_bytes() == f.read_bytes()
        out = json.dumps(adb("-s", serial, "shell", "ls", "/sdcard").stdout)
        assert "x.bin" in out
    finally:
        adb("disconnect", serial)
