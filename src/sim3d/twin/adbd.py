"""Device-side adb daemon over TCP, speaking the real ADB transport protocol.

Stock ``adb`` attaches with ``adb connect 127.0.0.1:<port>`` and then ``adb shell``, ``push``,
``pull``, ``install``, ``logcat``, ``reverse``, ``forward``, ``root`` ... work as on the phone.

Implemented services: ``shell:`` (v1 and v2 protocol, raw and pty, interactive), ``exec:``,
``sync:`` (STAT/LIST/SEND/RECV/QUIT), ``reboot:``, ``root:``, ``unroot:``, ``remount:``,
``tcpip:``, ``usb:``, ``reverse:`` (forward/list/kill, with device-initiated streams to the host)
and ``tcp:<port>`` (target of ``adb forward``).

No AUTH: the twin replies to the host's CNXN with its own banner straight away, like a device
with ``ro.adb.secure=0``.
"""
from __future__ import annotations

import logging
import queue
import re
import shlex
import socket
import socketserver
import struct
import threading
from typing import Callable

from sim3d.twin.device import Device
from sim3d.twin.protocol import (
    A_AUTH, A_CLSE, A_CNXN, A_OKAY, A_OPEN, A_STLS, A_VERSION, A_WRTE, HEADER, MAX_PAYLOAD,
    SHELL_CLOSE_STDIN, SHELL_EXIT, SHELL_PKT, SHELL_STDERR, SHELL_STDIN, SHELL_STDOUT, SHELL_WINDOW_SIZE,
    Message, shell_packet, unpack_header,
)
from sim3d.twin.shell import Shell
from sim3d.twin.vfs import S_IFDIR, VfsError

log = logging.getLogger("sim3d.twin.adbd")

FEATURES = ("shell_v2", "cmd", "fixed_push_mkdir")
SYNC_DATA_MAX = 64 * 1024


class StreamClosed(Exception):
    pass


# ------------------------------------------------------------------------------------------
# Streams
# ------------------------------------------------------------------------------------------
class Stream:
    """One adb stream (socket pair). Writes block until the host OKAYs the previous WRTE."""

    def __init__(self, transport: "Transport", local_id: int, remote_id: int):
        self.t = transport
        self.local_id = local_id
        self.remote_id = remote_id
        self.ready = threading.Event()
        self.ready.set()
        self.closed = threading.Event()
        self.inbox: "queue.Queue[bytes | None]" = queue.Queue()
        self.on_data: Callable[[bytes], None] | None = None

    # host -> device
    def deliver(self, data: bytes) -> None:
        if self.on_data is not None:
            self.on_data(data)
        else:
            self.inbox.put(data)

    def read(self, timeout: float | None = None) -> bytes | None:
        """Next chunk from the host, or None once the stream is closed."""
        if self.closed.is_set() and self.inbox.empty():
            return None
        try:
            return self.inbox.get(timeout=timeout)
        except queue.Empty:
            return b""

    # device -> host
    def write(self, data: bytes) -> None:
        mv = memoryview(data)
        step = self.t.max_payload
        while len(mv):
            if not self._wait_ready():
                raise StreamClosed()
            chunk = bytes(mv[:step])
            mv = mv[step:]
            self.ready.clear()
            self.t.send(Message(A_WRTE, self.local_id, self.remote_id, chunk))

    def _wait_ready(self) -> bool:
        while not self.ready.wait(0.5):
            if self.closed.is_set() or self.t.dead.is_set():
                return False
        return not self.closed.is_set()

    def close(self) -> None:
        if not self.closed.is_set():
            self.closed.set()
            self.inbox.put(None)
            self.t.send(Message(A_CLSE, self.local_id, self.remote_id))
            self.t.forget(self.local_id)

    def remote_closed(self) -> None:
        self.closed.set()
        self.ready.set()
        self.inbox.put(None)


class ReverseConnection:
    """A device-initiated stream to a host port (what ``adb reverse`` makes possible).

    Virtual apps use it like a socket: ``sendall``, ``recv``, ``close``."""

    def __init__(self, stream: Stream):
        self.stream = stream
        self._buf = b""

    def sendall(self, data: bytes) -> None:
        self.stream.write(data)

    def recv(self, n: int = 65536, timeout: float | None = None) -> bytes:
        while not self._buf:
            chunk = self.stream.read(timeout)
            if chunk is None:
                return b""
            if chunk == b"" and timeout is not None:
                raise TimeoutError()
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def close(self) -> None:
        self.stream.close()


# ------------------------------------------------------------------------------------------
# Transport (one TCP connection from the adb server)
# ------------------------------------------------------------------------------------------
class Transport:
    def __init__(self, sock: socket.socket, daemon: "AdbDaemon"):
        self.sock = sock
        self.daemon = daemon
        self.device: Device = daemon.device
        self.shell = daemon.shell
        self.max_payload = 4096
        self.streams: dict[int, Stream] = {}
        self.pending_open: dict[int, tuple[threading.Event, list]] = {}
        self.next_id = 1
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.dead = threading.Event()
        self.online = False
        self.host_features: set[str] = set()

    # -- low level -----------------------------------------------------------------------------
    def send(self, msg: Message) -> None:
        if self.dead.is_set():
            return
        try:
            with self.send_lock:
                self.sock.sendall(msg.pack())
        except OSError:
            self.dead.set()

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("host closed connection")
            buf += chunk
        return bytes(buf)

    def recv_message(self) -> Message:
        cmd, a0, a1, length, _crc, _magic = unpack_header(self._recv_exact(HEADER.size))
        data = self._recv_exact(length) if length else b""
        return Message(cmd, a0, a1, data)

    def alloc(self) -> int:
        with self.lock:
            i = self.next_id
            self.next_id += 1
            return i

    def forget(self, local_id: int) -> None:
        with self.lock:
            self.streams.pop(local_id, None)

    def banner(self) -> bytes:
        p = self.device.props
        props = (f"ro.product.name={p.get('ro.product.name', '')};ro.product.model={p.get('ro.product.model', '')};"
                 f"ro.product.device={p.get('ro.product.device', '')};")
        return f"device::{props}features={','.join(FEATURES)}".encode()

    # -- main loop -----------------------------------------------------------------------------
    def serve(self) -> None:
        try:
            while not self.dead.is_set():
                msg = self.recv_message()
                self.dispatch(msg)
        except (ConnectionError, OSError, ValueError) as e:
            log.debug("transport ended: %s", e)
        finally:
            self.dead.set()
            for s in list(self.streams.values()):
                s.remote_closed()
            for ev, _box in self.pending_open.values():
                ev.set()
            try:
                self.sock.close()
            except OSError:
                pass

    def dispatch(self, m: Message) -> None:
        if m.command == A_CNXN:
            self.max_payload = max(4096, min(m.arg1 or MAX_PAYLOAD, MAX_PAYLOAD))
            text = m.data.rstrip(b"\0").decode("utf-8", "replace")
            if "features=" in text:
                self.host_features = set(text.split("features=", 1)[1].split(";")[0].split(","))
            self.send(Message(A_CNXN, A_VERSION, MAX_PAYLOAD, self.banner()))
            self.online = True
            log.info("host connected: %s", text[:120])
        elif m.command in (A_AUTH, A_STLS):
            # We never asked for AUTH/TLS; answer with our CNXN, which ends the handshake.
            self.send(Message(A_CNXN, A_VERSION, MAX_PAYLOAD, self.banner()))
        elif m.command == A_OPEN:
            service = m.data.rstrip(b"\0").decode("utf-8", "replace")
            self.open_service(m.arg0, service)
        elif m.command == A_OKAY:
            s = self.streams.get(m.arg1)
            if s is not None:
                if s.remote_id == 0:
                    s.remote_id = m.arg0
                s.ready.set()
            pend = self.pending_open.pop(m.arg1, None)
            if pend:
                pend[1].append(m.arg0)
                pend[0].set()
        elif m.command == A_WRTE:
            s = self.streams.get(m.arg1)
            if s is None:
                self.send(Message(A_CLSE, 0, m.arg0))
                return
            self.send(Message(A_OKAY, s.local_id, s.remote_id))
            s.deliver(m.data)
        elif m.command == A_CLSE:
            s = self.streams.pop(m.arg1, None)
            if s is not None:
                s.remote_closed()
            pend = self.pending_open.pop(m.arg1, None)
            if pend:
                pend[0].set()

    # -- services ------------------------------------------------------------------------------
    def open_service(self, remote_id: int, service: str) -> None:
        log.info("OPEN %s", service)
        handler = self.daemon.route(service)
        if handler is None:
            self.send(Message(A_CLSE, 0, remote_id))
            return
        local = self.alloc()
        s = Stream(self, local, remote_id)
        with self.lock:
            self.streams[local] = s
        self.send(Message(A_OKAY, local, remote_id))

        def run() -> None:
            try:
                handler(self, s, service)
            except StreamClosed:
                pass
            except Exception:  # never take the transport down with a service bug
                log.exception("service %s failed", service)
                try:
                    s.write(b"sim3d twin: internal error in service\n")
                except StreamClosed:
                    pass
            finally:
                s.close()

        threading.Thread(target=run, name=f"svc:{service[:30]}", daemon=True).start()

    def open_to_host(self, destination: str, timeout: float = 5.0) -> Stream | None:
        """Open a device-initiated stream (e.g. ``tcp:19780``) to the host; None if refused."""
        local = self.alloc()
        s = Stream(self, local, 0)
        s.ready.clear()
        ev = threading.Event()
        box: list = []
        with self.lock:
            self.streams[local] = s
            self.pending_open[local] = (ev, box)
        self.send(Message(A_OPEN, local, 0, destination.encode() + b"\0"))
        if not ev.wait(timeout) or not box:
            self.forget(local)
            return None
        s.remote_id = box[0]
        s.ready.set()
        return s


# ------------------------------------------------------------------------------------------
# Service implementations
# ------------------------------------------------------------------------------------------
def _needs_stdin(cmd: str) -> int | None:
    """-1: read stdin until closed; N>0: read exactly N bytes; None: no stdin."""
    m = re.search(r"(?:^|\s)-S\s+(\d+)", cmd)
    if m and ("install" in cmd):
        return int(m.group(1))
    try:
        words = shlex.split(cmd)
    except ValueError:
        return None
    if not words:
        return -1
    head = words[0].rsplit("/", 1)[-1]
    rest = [w for w in words[1:] if not w.startswith("-")]
    if head in ("cat", "sh", "base64", "md5sum", "sha256sum", "wc") and (not rest or ">" in cmd.split()):
        return -1
    if head == "tee" or (head == "cat" and ">" in cmd):
        return -1
    if "install-write" in cmd and words[-1] == "-":
        return -1
    return None


def svc_shell(t: Transport, s: Stream, service: str) -> None:
    head, _, cmd = service.partition(":")
    args = head.split(",")[1:]
    v2 = "v2" in args
    # adbd defaults: PTY for interactive, raw for a command; explicit raw/pty args override.
    pty = "pty" in args or (not cmd and "raw" not in args)
    env_extra = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in args if "=" in a}

    def out_raw(data: bytes) -> None:
        if pty:
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        if v2:
            s.write(shell_packet(SHELL_STDOUT, data))
        else:
            s.write(data)

    def err_raw(data: bytes) -> None:
        if pty:
            out_raw(data)
        elif v2:
            s.write(shell_packet(SHELL_STDERR, data))
        else:
            s.write(data)

    cancelled = threading.Event()
    stdin_buf = bytearray()
    stdin_closed = threading.Event()
    v2_pending = bytearray()

    def on_data(data: bytes) -> None:
        if not v2:
            stdin_buf.extend(data)
            return
        v2_pending.extend(data)
        while len(v2_pending) >= SHELL_PKT.size:
            kind, n = SHELL_PKT.unpack_from(v2_pending)
            if len(v2_pending) < SHELL_PKT.size + n:
                break
            payload = bytes(v2_pending[SHELL_PKT.size:SHELL_PKT.size + n])
            del v2_pending[:SHELL_PKT.size + n]
            if kind == SHELL_STDIN:
                stdin_buf.extend(payload)
            elif kind == SHELL_CLOSE_STDIN:
                stdin_closed.set()
            elif kind == SHELL_WINDOW_SIZE:
                pass

    s.on_data = on_data
    env = t.shell.default_env()
    env.update(env_extra)

    if not cmd:  # interactive shell
        code = _interactive(t, s, out_raw, stdin_buf, stdin_closed, env)
    else:
        need = _needs_stdin(cmd)
        if need is not None:
            while not s.closed.is_set():
                if need > 0 and len(stdin_buf) >= need:
                    break
                if need < 0 and stdin_closed.is_set():
                    break
                if need < 0 and not v2 and stdin_buf:
                    break
                stdin_closed.wait(0.05)

        def watch() -> None:
            s.closed.wait()
            cancelled.set()

        threading.Thread(target=watch, daemon=True).start()
        code = t.shell.run(cmd, out_raw, err_raw, bytes(stdin_buf), cancelled, "/", env)
    if v2 and not s.closed.is_set():
        s.write(shell_packet(SHELL_EXIT, bytes([code & 0xFF])))


def _interactive(t: Transport, s: Stream, out: Callable[[bytes], None], stdin_buf: bytearray,
                 stdin_closed: threading.Event, env: dict[str, str]) -> int:
    dev = t.device
    cwd = ["/"]

    def prompt() -> None:
        name = dev.props.get("ro.product.device", "android")
        out(f"{name}:{cwd[0]} {'#' if dev.root else '$'} ".encode())

    prompt()
    line = bytearray()
    code = 0
    while not s.closed.is_set() and not stdin_closed.is_set():
        if not stdin_buf:
            stdin_closed.wait(0.03)
            continue
        data = bytes(stdin_buf)
        del stdin_buf[:]
        for b in data:
            ch = bytes([b])
            if ch in (b"\r", b"\n"):
                out(b"\n")
                text = line.decode("utf-8", "replace").strip()
                line.clear()
                if text in ("exit", "logout"):
                    return code
                if text:
                    from sim3d.twin.shell import Ctx
                    ctx = Ctx(dev, out, out, b"", cwd[0], dict(env), threading.Event(), "shell")
                    try:
                        code = t.shell.run_line(ctx, text)
                    except Exception as e:  # keep the session alive
                        out(f"sh: {e}\n".encode())
                        code = 1
                    cwd[0] = ctx.cwd
                prompt()
            elif ch == b"\x04" and not line:
                return code
            elif ch in (b"\x7f", b"\x08"):
                if line:
                    line.pop()
                    out(b"\x08 \x08")
            elif ch == b"\x03":
                line.clear()
                out(b"^C\n")
                prompt()
            elif b >= 32 or ch == b"\t":
                line.extend(ch)
                out(ch)
    return code


def svc_exec(t: Transport, s: Stream, service: str) -> None:
    cmd = service.split(":", 1)[1]
    need = _needs_stdin(cmd)
    buf = bytearray()
    if need is not None and need > 0:
        while len(buf) < need:
            chunk = s.read(timeout=30)
            if chunk is None:
                break
            buf.extend(chunk)
    cancelled = threading.Event()
    threading.Thread(target=lambda: (s.closed.wait(), cancelled.set()), daemon=True).start()
    t.shell.run(cmd, s.write, lambda d: None, bytes(buf), cancelled)


class SyncReader:
    def __init__(self, s: Stream):
        self.s = s
        self.buf = bytearray()

    def take(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.s.read(timeout=60)
            if chunk is None:
                raise StreamClosed()
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def request(self) -> tuple[bytes, bytes | int]:
        hdr = self.take(8)
        rid, n = hdr[:4], struct.unpack("<I", hdr[4:])[0]
        if rid in (b"DATA", b"DONE"):
            return rid, n
        return rid, self.take(n)


def _fail(s: Stream, msg: str) -> None:
    b = msg.encode()
    s.write(b"FAIL" + struct.pack("<I", len(b)) + b)


def svc_sync(t: Transport, s: Stream, service: str) -> None:
    vfs = t.device.vfs
    r = SyncReader(s)
    while True:
        rid, payload = r.request()
        path = payload.decode("utf-8", "replace") if isinstance(payload, bytes) else ""
        if rid == b"QUIT":
            return
        if rid == b"STAT":
            st = vfs.stat(path)
            s.write(b"STAT" + struct.pack("<III", *(st or (0, 0, 0))))
        elif rid == b"LIST":
            out = bytearray()
            try:
                names = vfs.listdir(path)
            except VfsError:
                names = []
            for name in names:
                st = vfs.stat(f"{path.rstrip('/')}/{name}") or (0, 0, 0)
                nb = name.encode()
                out += b"DENT" + struct.pack("<IIII", st[0], st[1], st[2], len(nb)) + nb
                if len(out) > 32 * 1024:
                    s.write(bytes(out))
                    out.clear()
            out += b"DONE" + struct.pack("<IIII", 0, 0, 0, 0)
            s.write(bytes(out))
        elif rid == b"SEND":
            spec = path
            target, _, _mode = spec.rpartition(",")
            target = target or spec
            data = bytearray()
            while True:
                kind, n = r.request()
                if kind == b"DATA":
                    data.extend(r.take(int(n)))
                elif kind == b"DONE":
                    break
                else:
                    _fail(s, f"invalid data message '{kind!r}'")
                    return
            try:
                dev = vfs.norm(target)
                parent = dev.rsplit("/", 1)[0] or "/"
                if not vfs.isdir(parent):
                    vfs.mkdir(parent, parents=True)
                if vfs.isdir(dev):
                    raise VfsError(21, "Is a directory")
                vfs.write(dev, bytes(data))
                s.write(b"OKAY" + struct.pack("<I", 0))
                t.device.on_file_pushed(dev)
            except VfsError as e:
                _fail(s, f"couldn't create file: {e.strerror}")
        elif rid == b"RECV":
            try:
                data = vfs.read(path)
            except VfsError as e:
                _fail(s, e.strerror or "No such file or directory")
                continue
            out = bytearray()
            for i in range(0, len(data), SYNC_DATA_MAX):
                chunk = data[i:i + SYNC_DATA_MAX]
                out += b"DATA" + struct.pack("<I", len(chunk)) + chunk
                if len(out) >= 4 * SYNC_DATA_MAX:
                    s.write(bytes(out))
                    out.clear()
            out += b"DONE" + struct.pack("<I", 0)
            s.write(bytes(out))
        else:
            _fail(s, f"unknown sync request {rid!r}")
            return


def _okay(s: Stream, payload: str | None = None) -> None:
    if payload is None:
        s.write(b"OKAY")
    else:
        b = payload.encode()
        s.write(b"OKAY" + f"{len(b):04x}".encode() + b)


def _fail_proto(s: Stream, msg: str) -> None:
    b = msg.encode()
    s.write(b"FAIL" + f"{len(b):04x}".encode() + b)


def svc_reverse(t: Transport, s: Stream, service: str) -> None:
    dev = t.device
    req = service.split(":", 1)[1]
    if req == "list-forward":  # device adbd: SendProtocolString only (the OKAY is ADB_HOST-only)
        b = "".join(f"UsbFfs {k} {v}\n" for k, v in dev.reverse.items()).encode()
        s.write(f"{len(b):04x}".encode() + b)
        return
    if req == "killforward-all":
        dev.reverse.clear()
        _okay(s)  # device: one OKAY ("On the host: 1st OKAY is connect, 2nd OKAY is status")
        return
    if req.startswith("killforward:"):
        key = req.split(":", 1)[1]
        if key not in dev.reverse:
            _fail_proto(s, f"listener '{key}' not found")
            return
        del dev.reverse[key]
        _okay(s)  # device: one OKAY ("On the host: 1st OKAY is connect, 2nd OKAY is status")
        return
    if req.startswith("forward:"):
        spec = req.split(":", 1)[1]
        norebind = spec.startswith("norebind:")
        if norebind:
            spec = spec.split(":", 1)[1]
        local, _, remote = spec.partition(";")
        if not local.startswith(("tcp:", "localabstract:", "localfilesystem:", "localreserved:")):
            _fail_proto(s, f"cannot bind listener: unknown socket specification '{local}'")
            return
        if norebind and local in dev.reverse:
            _fail_proto(s, "cannot rebind existing socket")
            return
        dev.reverse[local] = remote
        dev.reverse_transport = t
        dev.logcat.log("I", "adbd", f"reverse {local} -> host {remote}", pid=2350)
        _okay(s)  # device: one OKAY ("On the host: 1st OKAY is connect, 2nd OKAY is status")
        return
    _fail_proto(s, f"unknown reverse request {req}")


def svc_tcp(t: Transport, s: Stream, service: str) -> None:
    """Target of ``adb forward tcp:A tcp:B``: connect to the device's localhost:B."""
    port = int(service.split(":")[1])
    handler = t.device.listeners.get(port)
    if handler is not None:
        handler(s)
        return
    try:
        sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    except OSError:
        return
    sock.settimeout(None)

    def pump_up() -> None:
        try:
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                s.write(data)
        except (OSError, StreamClosed):
            pass
        s.close()

    threading.Thread(target=pump_up, daemon=True).start()
    while True:
        chunk = s.read()
        if chunk is None:
            break
        if chunk:
            sock.sendall(chunk)
    sock.close()


def svc_root(t: Transport, s: Stream, service: str) -> None:
    dev = t.device
    if dev.props.get("ro.debuggable", "1") != "1":
        s.write(b"adbd cannot run as root in production builds\n")
        return
    if dev.root:
        s.write(b"adbd is already running as root\n")
        return
    dev.root = True
    s.write(b"restarting adbd as root\n")


def svc_unroot(t: Transport, s: Stream, service: str) -> None:
    dev = t.device
    if not dev.root:
        s.write(b"adbd not running as root\n")
        return
    dev.root = False
    s.write(b"restarting adbd as non root\n")


def svc_remount(t: Transport, s: Stream, service: str) -> None:
    if not t.device.root:
        s.write(b"Not running as root. Try \"adb root\" first.\n")
        return
    t.device.vfs.system_writable = True
    s.write(b"remount succeeded\n")


def svc_reboot(t: Transport, s: Stream, service: str) -> None:
    t.device.reboot()
    s.close()
    threading.Timer(0.3, t.sock.close).start()


def svc_tcpip(t: Transport, s: Stream, service: str) -> None:
    s.write(f"restarting in TCP mode port: {service.split(':')[1]}\n".encode())


def svc_usb(t: Transport, s: Stream, service: str) -> None:
    s.write(b"restarting in USB mode\n")


# ------------------------------------------------------------------------------------------
# Server
# ------------------------------------------------------------------------------------------
class AdbDaemon:
    def __init__(self, device: Device, host: str = "127.0.0.1", port: int = 5600):
        self.device = device
        self.shell = Shell(device)
        self.host, self.port = host, port
        self.transports: list[Transport] = []
        self._server: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None
        device.daemon = self

    def route(self, service: str):
        name = service.split(":", 1)[0].split(",", 1)[0]
        return {
            "shell": svc_shell, "exec": svc_exec, "sync": svc_sync, "reverse": svc_reverse,
            "tcp": svc_tcp, "root": svc_root, "unroot": svc_unroot, "remount": svc_remount,
            "reboot": svc_reboot, "tcpip": svc_tcpip, "usb": svc_usb,
        }.get(name)

    def start(self) -> "AdbDaemon":
        daemon = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                t = Transport(self.request, daemon)
                daemon.transports.append(t)
                try:
                    t.serve()
                finally:
                    daemon.transports.remove(t)

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = False
            daemon_threads = True

        self._server = Server((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, name="adbd", daemon=True)
        self._thread.start()
        log.info("twin adbd for %s listening on %s:%d", self.device.profile.model, self.host, self.port)
        return self

    @property
    def serial(self) -> str:
        return f"{self.host}:{self.port}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        for t in list(self.transports):
            t.dead.set()
            try:
                t.sock.close()
            except OSError:
                pass
        for pkg in list(self.device.am.running):
            self.device.am.force_stop(pkg)

    def serve_forever(self) -> None:
        if self._thread is None:
            self.start()
        assert self._thread is not None
        try:
            while self._thread.is_alive():
                self._thread.join(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()


def connect_reverse(device: Device, device_port: int, timeout: float = 5.0) -> ReverseConnection:
    """From inside a virtual app: connect to the device's ``localhost:device_port``.

    With ``adb reverse tcp:<device_port> tcp:<host_port>`` in place this reaches the host
    service, through the adb transport exactly as on the phone."""
    remote = device.reverse.get(f"tcp:{device_port}")
    t: Transport | None = getattr(device, "reverse_transport", None)
    if remote is None or t is None or t.dead.is_set():
        raise ConnectionRefusedError(f"connect to localhost:{device_port} refused (no adb reverse)")
    s = t.open_to_host(remote, timeout)
    if s is None:
        raise ConnectionRefusedError(f"host refused {remote}")
    return ReverseConnection(s)


__all__ = ["AdbDaemon", "Transport", "Stream", "connect_reverse", "S_IFDIR"]
