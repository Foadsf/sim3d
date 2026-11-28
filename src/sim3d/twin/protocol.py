"""ADB transport wire format (device side).

Reference: AOSP ``packages/modules/adb/protocol.txt`` and ``SYNC.TXT``. Every message is a
24-byte little-endian header ``command, arg0, arg1, data_length, data_crc32, magic`` followed by
``data_length`` bytes of payload. ``magic == command ^ 0xFFFFFFFF``; ``data_crc32`` is the plain
byte sum of the payload (adb >= 1.0.32 no longer checks it for protocol version >= 0x01000001,
but we always fill it so older hosts work too).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

A_SYNC = 0x434E5953
A_CNXN = 0x4E584E43
A_AUTH = 0x48545541
A_OPEN = 0x4E45504F
A_OKAY = 0x59414B4F
A_CLSE = 0x45534C43
A_WRTE = 0x45545257
A_STLS = 0x534C5453

A_VERSION = 0x01000001
MAX_PAYLOAD = 256 * 1024

NAMES = {A_SYNC: "SYNC", A_CNXN: "CNXN", A_AUTH: "AUTH", A_OPEN: "OPEN", A_OKAY: "OKAY",
         A_CLSE: "CLSE", A_WRTE: "WRTE", A_STLS: "STLS"}

HEADER = struct.Struct("<6I")


@dataclass
class Message:
    command: int
    arg0: int
    arg1: int
    data: bytes = b""

    @property
    def name(self) -> str:
        return NAMES.get(self.command, f"0x{self.command:08x}")

    def pack(self) -> bytes:
        return HEADER.pack(self.command, self.arg0, self.arg1, len(self.data),
                           sum(self.data) & 0xFFFFFFFF, self.command ^ 0xFFFFFFFF) + self.data


def unpack_header(raw: bytes) -> tuple[int, int, int, int, int, int]:
    cmd, a0, a1, length, crc, magic = HEADER.unpack(raw)
    if magic != cmd ^ 0xFFFFFFFF:
        raise ValueError(f"bad adb magic for command 0x{cmd:08x}")
    return cmd, a0, a1, length, crc, magic


# --- shell protocol v2 (feature "shell_v2") -------------------------------------------------
SHELL_STDIN = 0
SHELL_STDOUT = 1
SHELL_STDERR = 2
SHELL_EXIT = 3
SHELL_CLOSE_STDIN = 4
SHELL_WINDOW_SIZE = 5
SHELL_PKT = struct.Struct("<BI")


def shell_packet(kind: int, payload: bytes) -> bytes:
    return SHELL_PKT.pack(kind, len(payload)) + payload
