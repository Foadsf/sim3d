"""Minimal Android binary-XML (AXML) reader: enough to read package name, version and
activities from an APK's ``AndroidManifest.xml`` with the standard library only."""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

RES_STRING_POOL = 0x0001
RES_XML_START_ELEMENT = 0x0102
RES_XML_END_ELEMENT = 0x0103
UTF8_FLAG = 1 << 8
ANDROID_NS = "http://schemas.android.com/apk/res/android"
TYPE_STRING = 0x03
TYPE_INT_DEC = 0x10
TYPE_INT_HEX = 0x11
TYPE_BOOL = 0x12


def _strings(buf: bytes, off: int) -> list[str]:
    _t, hsize, _size, count, _styles, flags, s_start, _st_start = struct.unpack_from("<HHIIIIII", buf, off)
    utf8 = bool(flags & UTF8_FLAG)
    offs = struct.unpack_from(f"<{count}I", buf, off + hsize)
    base = off + s_start
    out = []
    for o in offs:
        p = base + o
        if utf8:
            n = buf[p]
            p += 2 if n & 0x80 else 1
            n = buf[p]
            if n & 0x80:
                n = ((n & 0x7F) << 8) | buf[p + 1]
                p += 2
            else:
                p += 1
            out.append(buf[p:p + n].decode("utf-8", "replace"))
        else:
            n = struct.unpack_from("<H", buf, p)[0]
            p += 2
            if n & 0x8000:
                n = ((n & 0x7FFF) << 16) | struct.unpack_from("<H", buf, p)[0]
                p += 2
            out.append(buf[p:p + 2 * n].decode("utf-16-le", "replace"))
    return out


def parse_manifest(buf: bytes) -> list[tuple[str, dict[str, object]]]:
    """Return start elements as (tag, {attr: value}) in document order."""
    _t, hsize, size = struct.unpack_from("<HHI", buf, 0)
    off = hsize
    strings: list[str] = []
    elems: list[tuple[str, dict[str, object]]] = []
    while off < min(size, len(buf)):
        ctype, chsize, csize = struct.unpack_from("<HHI", buf, off)
        if csize <= 0:
            break
        if ctype == RES_STRING_POOL:
            strings = _strings(buf, off)
        elif ctype == RES_XML_START_ELEMENT:
            body = off + chsize
            _ns, name, a_start, a_size, a_count = struct.unpack_from("<IIHHH", buf, body)
            attrs: dict[str, object] = {}
            for i in range(a_count):
                a = body + a_start + i * a_size
                _ans, aname, araw, _sz, _r, dtype, data = struct.unpack_from("<IIIHBBI", buf, a)
                key = strings[aname] if aname < len(strings) else str(aname)
                if dtype == TYPE_STRING:
                    val: object = strings[data] if data < len(strings) else ""
                elif dtype in (TYPE_INT_DEC, TYPE_INT_HEX):
                    val = data
                elif dtype == TYPE_BOOL:
                    val = data != 0
                elif araw != 0xFFFFFFFF and araw < len(strings):
                    val = strings[araw]
                else:
                    val = data
                attrs[key] = val
            elems.append((strings[name] if name < len(strings) else str(name), attrs))
        off += csize
    return elems


def apk_info(apk: Path | bytes) -> dict[str, object]:
    """Package name, versionCode, versionName, activities and launcher activity of an APK."""
    src = apk if isinstance(apk, Path) else __import__("io").BytesIO(apk)
    with zipfile.ZipFile(src) as z:
        man = z.read("AndroidManifest.xml")
    elems = parse_manifest(man)
    info: dict[str, object] = {"package": None, "versionCode": 0, "versionName": "", "activities": [],
                               "launcher": None, "permissions": []}
    current_activity = None
    for tag, attrs in elems:
        if tag == "manifest":
            info["package"] = attrs.get("package")
            info["versionCode"] = attrs.get("versionCode", 0)
            info["versionName"] = attrs.get("versionName", "")
        elif tag == "uses-permission":
            info["permissions"].append(attrs.get("name"))
        elif tag in ("activity", "activity-alias"):
            name = str(attrs.get("name", ""))
            if name.startswith(".") and info["package"]:
                name = f"{info['package']}{name}"
            current_activity = name
            info["activities"].append(name)
        elif tag == "category" and attrs.get("name") == "android.intent.category.LAUNCHER":
            if current_activity and not info["launcher"]:
                info["launcher"] = current_activity
    return info
