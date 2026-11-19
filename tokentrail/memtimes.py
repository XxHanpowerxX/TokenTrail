"""Times for a memory image (RAM capture or process dump), which has no file system.

Two kinds:
- When the memory was captured. A Windows minidump (.dmp from Task Manager or ProcDump) records it in
  its header, with the dumped process's name, id and start time; a 64-bit Windows crash dump
  (PAGEDU64) records the system time of the dump. A raw capture (.raw from WinPmem, DumpIt, FTK
  Imager) has no header: the dump file's modified time stands in (usually when the capture finished),
  unless the examiner gives the capture time.
- Times written in the data near a chat found in memory: an API reply's "created" (llama-server,
  LM Studio's server), Ollama's "created_at", LM Studio's "createdAt", an HTTP "Date:" header. They
  are kept only if plausible (2015 up to the capture time) and are not verified: nothing proves a
  time belongs to that chat rather than to one next to it.
"""

from __future__ import annotations

import datetime as _dt
import email.utils
import mmap
import os
import re
import struct
from pathlib import Path
from typing import Optional

EARLIEST = _dt.datetime(2015, 1, 1, tzinfo=_dt.timezone.utc).timestamp()
WINDOW = 64 * 1024  # bytes searched before and after an item for times
MAX_PER_ITEM = 3
FILETIME_EPOCH = 116444736000000000  # 1601-01-01 to 1970-01-01, in 100 ns


def _filetime(v: int) -> Optional[float]:
    return (v - FILETIME_EPOCH) / 1e7 if v > FILETIME_EPOCH else None


def _plausible(t: Optional[float], latest: float) -> bool:
    return t is not None and EARLIEST <= t <= latest


def _minidump(mm) -> Optional[dict]:
    """Capture time, and the process's name, id and start time, from a minidump (MDMP)."""
    if len(mm) < 32 or mm[:4] != b"MDMP":
        return None
    n_streams, dir_rva, _, stamp = struct.unpack_from("<IIII", mm, 8)
    out = {"captured": float(stamp) if stamp else None, "source": "minidump header"}
    for i in range(min(n_streams, 4096)):
        off = dir_rva + 12 * i
        if off + 12 > len(mm):
            break
        stype, size, rva = struct.unpack_from("<III", mm, off)
        if stype == 15 and size >= 24 and rva + 24 <= len(mm):  # MiscInfoStream
            _, flags, pid, created = struct.unpack_from("<IIII", mm, rva)
            if flags & 1:
                out["process_id"] = pid
            if flags & 2 and created:
                out["process_started"] = float(created)
        elif stype == 4 and size >= 4 and rva + 4 <= len(mm):  # ModuleListStream: module 0 is the program
            if struct.unpack_from("<I", mm, rva)[0] and rva + 4 + 24 <= len(mm):
                name_rva = struct.unpack_from("<I", mm, rva + 4 + 20)[0]
                if name_rva + 4 <= len(mm):
                    n = struct.unpack_from("<I", mm, name_rva)[0]
                    if 0 < n < 2048 and name_rva + 4 + n <= len(mm):
                        name = bytes(mm[name_rva + 4 : name_rva + 4 + n]).decode("utf-16-le", "replace")
                        out["process"] = name.replace("/", "\\").rsplit("\\", 1)[-1]
    return out


def _crash_dump(mm) -> Optional[dict]:
    """System time of the dump from a 64-bit Windows crash dump header (PAGEDU64)."""
    if len(mm) < 0xFB0 or mm[:8] != b"PAGEDU64":
        return None
    return {"captured": _filetime(struct.unpack_from("<Q", mm, 0xFA8)[0]), "source": "crash dump header"}


def capture_info(path: Path, captured: Optional[float] = None) -> dict:
    """When the memory was captured, and how that is known."""
    path = Path(path)
    info: dict = {}
    if path.stat().st_size:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            info = _minidump(mm) or _crash_dump(mm) or {}
    now = _dt.datetime.now(_dt.timezone.utc).timestamp() + 86400
    if not _plausible(info.get("captured"), now):
        info.pop("captured", None)
    if not _plausible(info.get("process_started"), now):
        info.pop("process_started", None)
    if captured is not None:
        info.update(captured=captured, source="given by the examiner")
    elif "captured" not in info:
        info.update(captured=os.stat(path).st_mtime,
                    source="dump file modified time, usually when the capture finished")
    return info


# times in the data: (regex on ASCII text, how to read the value, label)
_ISO = rb"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
PATTERNS = [
    (re.compile(rb'"created"\s*:\s*(\d{10})\b'), "epoch", '"created" (API reply)'),
    (re.compile(rb'"created_at"\s*:\s*"(' + _ISO + rb')"'), "iso", '"created_at" (Ollama)'),
    (re.compile(rb'"createdAt"\s*:\s*(\d{13})\b'), "epoch_ms", '"createdAt" (LM Studio)'),
    (re.compile(rb'"createdAt"\s*:\s*"(' + _ISO + rb')"'), "iso", '"createdAt"'),
    (re.compile(rb'"timestamp"\s*:\s*(\d{10}|\d{13})\b'), "epoch_auto", '"timestamp"'),
    (re.compile(rb"\r\nDate: ([A-Z][a-z]{2}, \d{2} [A-Z][a-z]{2} \d{4} \d{2}:\d{2}:\d{2} GMT)"), "http",
     "HTTP Date header"),
]


def _read(value: bytes, how: str) -> Optional[float]:
    s = value.decode("ascii", "replace")
    try:
        if how == "epoch":
            return float(s)
        if how == "epoch_ms":
            return int(s) / 1000
        if how == "epoch_auto":
            return int(s) / (1000 if len(s) == 13 else 1)
        if how == "iso":
            s = s.replace(" ", "T").replace("Z", "+00:00")
            if "." in s:  # Python before 3.11 wants at most 6 fraction digits
                head, frac = s.split(".", 1)
                digits = re.match(r"\d+", frac).group()
                s = f"{head}.{digits[:6]}{frac[len(digits):]}"
            t = _dt.datetime.fromisoformat(s)
            if t.tzinfo is None:
                t = t.replace(tzinfo=_dt.timezone.utc)  # no zone given: read as UTC
            return t.timestamp()
        if how == "http":
            return email.utils.parsedate_to_datetime(s).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def _scan(buf: bytes, base: int, latest: float) -> list[dict]:
    """Every plausible time in buf (ASCII, and UTF-16-LE read at both alignments)."""
    found = []
    views = [(buf, 1, 0)]
    if b"\x00" in buf:
        views += [(buf[0::2], 2, 0), (buf[1::2], 2, 1)]
    for view, step, shift in views:
        for rx, how, label in PATTERNS:
            for m in rx.finditer(view):
                t = _read(m.group(1), how)
                if _plausible(t, latest):
                    found.append({"time": t, "what": label, "offset": base + m.start() * step + shift,
                                  "text": m.group(0).decode("ascii", "replace").strip()[:80]})
    return found


def content_times(path: Path, items: list, latest: float) -> int:
    """Attach to each memory-scan item (chat text, token run) the times found within WINDOW bytes
    of it, nearest first (at most MAX_PER_ITEM distinct times). Returns how many items got one."""
    targets = [it for it in items if it.discovered_via == "memory-scan" and it.offset is not None]
    if not targets or not Path(path).stat().st_size:
        return 0
    n = 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for it in targets:
            start, end = max(0, it.offset - WINDOW), min(len(mm), it.offset + it.size + WINDOW)
            found = _scan(bytes(mm[start:end]), start, latest)
            for x in found:  # bytes from the item: 0 if inside it, else the gap to its nearer end
                x["distance"] = (it.offset - x["offset"] if x["offset"] < it.offset
                                 else max(0, x["offset"] - (it.offset + it.size)))
            found.sort(key=lambda x: (x["distance"], x["offset"]))
            keep, seen = [], set()
            for x in found:
                if x["time"] not in seen:
                    seen.add(x["time"])
                    keep.append(x)
                if len(keep) == MAX_PER_ITEM:
                    break
            if keep:
                it.memory_times = keep
                it.notes.append(f"{len(keep)} time(s) found in memory near it (not verified): "
                                + "; ".join(x["text"] for x in keep))
                n += 1
    return n
