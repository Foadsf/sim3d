"""Device filesystem backed by a host directory.

Device paths are POSIX absolute paths. ``/sdcard``, ``/mnt/sdcard`` and ``/storage/self/primary``
are aliases of ``/storage/emulated/0``, as on a real phone. Read-only partitions refuse writes
with the same wording toybox prints on a real device.
"""
from __future__ import annotations

import posixpath
import shutil
import stat as st
from pathlib import Path
from typing import Any

ALIASES = {
    "/sdcard": "/storage/emulated/0",
    "/mnt/sdcard": "/storage/emulated/0",
    "/storage/self/primary": "/storage/emulated/0",
    "/mnt/user/0/primary": "/storage/emulated/0",
}
READ_ONLY = ("/system", "/vendor", "/product", "/odm", "/proc", "/sys", "/apex")
# Paths an unprivileged `shell` user may list/read on Android 13 (coarse model).
SHELL_READABLE = ("/sdcard", "/storage", "/data/local/tmp", "/proc", "/system", "/vendor", "/product",
                  "/odm", "/apex", "/sys", "/dev", "/etc", "/mnt", "/config", "/")
S_IFDIR = 0o040000
S_IFREG = 0o100000


class VfsError(OSError):
    """Error whose str() is the toybox message tail, e.g. 'No such file or directory'."""


class Vfs:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.system_writable = False  # set by `adb remount`
        self.dynamic: dict[str, Any] = {}  # device path -> callable returning bytes (/proc/mounts, ...)
        self.binds: dict[str, str] = {}  # bind mounts: target -> source (device paths)
        self.root.mkdir(parents=True, exist_ok=True)
        for d in ("storage/emulated/0", "data/local/tmp", "data/data", "data/app", "system", "vendor",
                  "proc", "dev"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        for d in ("Alarms", "Android/data", "Android/media", "Android/obb", "Audiobooks", "DCIM", "Documents",
                  "Download", "Movies", "Music", "Notifications", "Pictures", "Podcasts", "Recordings",
                  "Ringtones"):
            (self.root / "storage/emulated/0" / d).mkdir(parents=True, exist_ok=True)

    # -- path handling ---------------------------------------------------------------------
    @staticmethod
    def norm(path: str, cwd: str = "/") -> str:
        p = path if path.startswith("/") else posixpath.join(cwd, path)
        p = posixpath.normpath(p)
        if p.startswith("//"):
            p = p[1:]
        for alias, target in ALIASES.items():
            if p == alias or p.startswith(alias + "/"):
                p = target + p[len(alias):]
                break
        return p

    def host(self, path: str, cwd: str = "/") -> Path:
        dev = self.norm(path, cwd)
        if dev in self.binds:
            dev = self.binds[dev]
        if dev in self.dynamic:  # materialise generated files so every reader sees fresh content
            h = self.root / dev.lstrip("/")
            h.parent.mkdir(parents=True, exist_ok=True)
            h.write_bytes(self.dynamic[dev]())
            return h
        rel = dev.lstrip("/")
        return self.root / rel if rel else self.root

    def _check_write(self, dev: str) -> None:
        def under(*roots: str) -> bool:
            return any(dev == r or dev.startswith(r + "/") for r in roots)

        if self.system_writable and not under("/proc", "/sys"):  # note: "/system" is not under "/sys"
            return
        if under(*READ_ONLY):
            raise VfsError(30, "Read-only file system")

    # -- queries -----------------------------------------------------------------------------
    def exists(self, path: str, cwd: str = "/") -> bool:
        return self.host(path, cwd).exists()

    def isdir(self, path: str, cwd: str = "/") -> bool:
        return self.host(path, cwd).is_dir()

    def stat(self, path: str, cwd: str = "/") -> tuple[int, int, int] | None:
        """(mode, size, mtime) like the sync protocol's STAT, or None if missing."""
        h = self.host(path, cwd)
        if not h.exists():
            return None
        s = h.stat()
        if h.is_dir():
            return (S_IFDIR | 0o771, 4096, int(s.st_mtime))
        return (S_IFREG | 0o660, s.st_size, int(s.st_mtime))

    def listdir(self, path: str, cwd: str = "/") -> list[str]:
        h = self.host(path, cwd)
        if not h.exists():
            raise VfsError(2, "No such file or directory")
        if not h.is_dir():
            raise VfsError(20, "Not a directory")
        return sorted(p.name for p in h.iterdir())

    def read(self, path: str, cwd: str = "/") -> bytes:
        h = self.host(path, cwd)
        if not h.exists():
            raise VfsError(2, "No such file or directory")
        if h.is_dir():
            raise VfsError(21, "Is a directory")
        return h.read_bytes()

    # -- mutations ---------------------------------------------------------------------------
    def write(self, path: str, data: bytes, cwd: str = "/", append: bool = False, force: bool = False) -> None:
        dev = self.norm(path, cwd)
        if not force:
            self._check_write(dev)
        h = self.host(dev)
        if not h.parent.is_dir():
            raise VfsError(2, "No such file or directory")
        if h.is_dir():
            raise VfsError(21, "Is a directory")
        with open(h, "ab" if append else "wb") as fh:
            fh.write(data)

    def mkdir(self, path: str, cwd: str = "/", parents: bool = False, force: bool = False) -> None:
        dev = self.norm(path, cwd)
        if not force:
            self._check_write(dev)
        h = self.host(dev)
        if h.exists() and not parents:
            raise VfsError(17, "File exists")
        if not parents and not h.parent.is_dir():
            raise VfsError(2, "No such file or directory")
        h.mkdir(parents=parents, exist_ok=parents)

    def remove(self, path: str, cwd: str = "/", recursive: bool = False) -> None:
        dev = self.norm(path, cwd)
        self._check_write(dev)
        h = self.host(dev)
        if not h.exists():
            raise VfsError(2, "No such file or directory")
        if h.is_dir():
            if not recursive:
                raise VfsError(21, "Is a directory")
            shutil.rmtree(h)
        else:
            h.unlink()

    def rename(self, src: str, dst: str, cwd: str = "/") -> None:
        s, d = self.norm(src, cwd), self.norm(dst, cwd)
        self._check_write(s)
        self._check_write(d)
        hs, hd = self.host(s), self.host(d)
        if not hs.exists():
            raise VfsError(2, "No such file or directory")
        if hd.is_dir():
            hd = hd / hs.name
        shutil.move(str(hs), str(hd))

    def copy(self, src: str, dst: str, cwd: str = "/", recursive: bool = False) -> None:
        s, d = self.norm(src, cwd), self.norm(dst, cwd)
        self._check_write(d)
        hs, hd = self.host(s), self.host(d)
        if not hs.exists():
            raise VfsError(2, "No such file or directory")
        if hd.is_dir():
            hd = hd / hs.name
        if hs.is_dir():
            if not recursive:
                raise VfsError(21, "Is a directory")
            shutil.copytree(hs, hd, dirs_exist_ok=True)
        else:
            shutil.copyfile(hs, hd)

    def walk_files(self, path: str, cwd: str = "/"):
        """Yield device paths of every file below ``path`` (for find/du)."""
        base = self.norm(path, cwd)
        h = self.host(base)
        if h.is_file():
            yield base
            return
        for p in sorted(h.rglob("*")):
            yield posixpath.join(base, p.relative_to(h).as_posix())


def mode_string(mode: int) -> str:
    kind = "d" if st.S_ISDIR(mode) else "-"
    bits = "".join(c if mode & (1 << (8 - i)) else "-" for i, c in enumerate("rwxrwxrwx"))
    return kind + bits
