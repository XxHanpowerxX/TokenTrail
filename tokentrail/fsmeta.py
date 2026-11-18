"""File-system records inside a disk image, for the times of carved items.

Carving reads the image as raw bytes, so a carved slot has no name and no file times. If the image
holds a file system The Sleuth Kit can read (NTFS, ext2/3/4, FAT, exFAT, HFS+, APFS ...), its
records still say which file's data starts where. This module walks every file system in the image
(a partition table or a bare file system), including deleted names and TSK's $OrphanFiles (inodes
or MFT entries whose name is gone), and maps the image offset of each file's first data byte to
that file's record: path, modified / metadata-changed / opened / created times, and whether it is
deleted. A carved item whose offset is in the map gets those times.

What it cannot do: a deleted file whose record was reused, or whose block map the file system
wiped on delete (Linux ext4 usually clears a deleted inode's extents), has no entry; small NTFS
files whose data sits inside the MFT record (resident) have no data offset either.

pytsk3 is optional: without it, or when no file system is found, the map is empty and carving
works as before.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

MAX_ENTRIES = 2_000_000  # stop walking a huge file system after this many entries
MAX_DEPTH = 64


def _time(meta, name: str) -> Optional[float]:
    t = getattr(meta, name, 0) or 0
    if not t:
        return None
    return t + (getattr(meta, name + "_nano", 0) or 0) / 1e9


def _first_data_offset(f, fs_offset: int, block_size: int) -> Optional[int]:
    """Image offset of the first non-sparse block of the file's default data stream."""
    import pytsk3

    data_types = (pytsk3.TSK_FS_ATTR_TYPE_DEFAULT, pytsk3.TSK_FS_ATTR_TYPE_NTFS_DATA,
                  pytsk3.TSK_FS_ATTR_TYPE_HFS_DATA)
    for attr in f:
        info = attr.info
        if info.type not in data_types:
            continue
        if info.type == pytsk3.TSK_FS_ATTR_TYPE_NTFS_DATA and info.name:
            continue  # an alternate data stream, not the file's content
        for run in attr:
            if run.len and run.addr and not (int(run.flags) & int(pytsk3.TSK_FS_ATTR_RUN_FLAG_SPARSE)):
                return fs_offset + run.addr * block_size
        return None
    return None


def _walk(fs, fs_offset: int, label: str, out: dict, notes: list) -> None:
    import pytsk3

    block_size = fs.info.block_size
    seen: set[int] = set()
    count = 0

    def walk(directory, parent: str, depth: int) -> None:
        nonlocal count
        for entry in directory:
            if count >= MAX_ENTRIES:
                return
            name = entry.info.name.name.decode("utf-8", "replace")
            if name in (".", "..") or entry.info.meta is None:
                continue
            count += 1
            meta = entry.info.meta
            path = f"{parent}/{name}"
            if meta.type == pytsk3.TSK_FS_META_TYPE_DIR:
                if meta.addr not in seen and depth < MAX_DEPTH:
                    seen.add(meta.addr)
                    try:
                        walk(entry.as_directory(), path, depth + 1)
                    except (OSError, IOError, RuntimeError):
                        pass  # an unreadable or deleted directory
                continue
            if meta.type != pytsk3.TSK_FS_META_TYPE_REG or not meta.size:
                continue
            try:
                off = _first_data_offset(entry, fs_offset, block_size)
            except (OSError, IOError, RuntimeError):
                off = None
            if off is None:
                continue
            deleted = bool(int(entry.info.name.flags) & int(pytsk3.TSK_FS_NAME_FLAG_UNALLOC)) or bool(
                int(meta.flags) & int(pytsk3.TSK_FS_META_FLAG_UNALLOC))
            rec = {"fs": label, "path": path, "inode": int(meta.addr), "size": int(meta.size),
                   "deleted": deleted, "mtime": _time(meta, "mtime"), "ctime": _time(meta, "ctime"),
                   "atime": _time(meta, "atime"), "crtime": _time(meta, "crtime")}
            old = out.get(off)
            # several names can point at the same data (hard link, a deleted name and its orphan
            # inode): keep the allocated record, else the first one found
            if old is None or (old["deleted"] and not deleted):
                out[off] = rec

    root = fs.open_dir("/")
    seen.add(fs.info.root_inum)
    walk(root, "", 0)
    if count >= MAX_ENTRIES:
        notes.append(f"{label}: stopped after {MAX_ENTRIES} entries; later files have no times")


def _fs_type(pytsk3, ftype) -> str:
    for n in dir(pytsk3):
        if n.startswith("TSK_FS_TYPE_") and not n.endswith(("_DETECT", "_ENUM")):
            if int(getattr(pytsk3, n)) == int(ftype):
                return n[len("TSK_FS_TYPE_"):]
    return f"type {int(ftype)}"


def records_by_offset(image: Path) -> tuple[dict[int, dict], list[str]]:
    """{image offset of a file's first data byte: its record} for every file system in the image,
    and notes on what was read. Empty when pytsk3 is missing or no file system is found."""
    try:
        import pytsk3
    except ImportError:
        return {}, ["file-system records not read: pytsk3 is not installed"]
    out: dict[int, dict] = {}
    notes: list[str] = []
    try:
        img = pytsk3.Img_Info(str(image))
    except (OSError, IOError, RuntimeError) as e:
        return {}, [f"file-system records not read: {e}"]

    offsets: list[tuple[int, str]] = []
    try:
        vol = pytsk3.Volume_Info(img)
        bs = vol.info.block_size
        for part in vol:
            if int(part.flags) & int(pytsk3.TSK_VS_PART_FLAG_ALLOC) and part.len > 0:
                offsets.append((part.start * bs, f"partition {part.addr} ({part.desc.decode('utf-8', 'replace')})"))
    except (OSError, IOError, RuntimeError):
        pass  # no partition table: maybe a bare file system
    if not offsets:
        offsets = [(0, "file system")]

    for off, label in offsets:
        try:
            fs = pytsk3.FS_Info(img, offset=off)
        except (OSError, IOError, RuntimeError):
            continue  # not a file system TSK knows (swap, unformatted, a memory dump ...)
        label = f"{label}, {_fs_type(pytsk3, fs.info.ftype)}"
        before = len(out)
        try:
            _walk(fs, off, label, out, notes)
        except (OSError, IOError, RuntimeError) as e:
            notes.append(f"{label}: walk stopped: {e}")
        notes.append(f"{label} at byte {off}: {len(out) - before} file records with a data offset")
    if not notes:
        notes.append("no file system found in the image: carved items have no file times")
    return out, notes


def apply(items: list, records: dict[int, dict]) -> int:
    """Give each carved item the times of the file record whose data starts at its offset."""
    n = 0
    for it in items:
        rec = records.get(it.offset) if it.offset is not None else None
        if rec is None:
            continue
        it.mtime, it.ctime, it.atime, it.crtime = rec["mtime"], rec["ctime"], rec["atime"], rec["crtime"]
        it.fs_record = rec
        state = "deleted file" if rec["deleted"] else "file"
        it.notes.append(f"file times from the image's file system: {state} {rec['path']} "
                        f"(inode/MFT entry {rec['inode']}, {rec['fs']})")
        n += 1
    return n
