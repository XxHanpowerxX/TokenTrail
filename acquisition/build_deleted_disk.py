#!/usr/bin/env python3
"""Build a raw ext4 disk image holding slot files, some deleted, then used a little more.

Runs without root by driving the filesystem with e2fsprogs (mkfs.ext4 + debugfs), so it
needs Linux or WSL. The files go through a real filesystem: `rm` frees the inode and
blocks and leaves the data on disk until the allocator reuses it.

Writes, into --out:
  disk.img        the raw image handed to carving
  manifest.json   every file's SHA-256 and block extents, which were deleted and when,
                  and how many blocks of each deleted file survived the later writes

  python3 build_deleted_disk.py --slots runs/*/slots/*.bin --delete 0,2,5 --out work/disk
"""

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BLOCK = 4096
EXTENT_RE = re.compile(r"(\d+)\s*-\s*(\d+)\s+(\d+)\s*-\s*(\d+)\s+(\d+)")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def debugfs(image: Path, *commands: str) -> str:
    """Run debugfs commands in one session, so `cd` carries over."""
    with tempfile.NamedTemporaryFile("w", suffix=".cmds", delete=False) as f:
        f.write("\n".join(commands) + "\n")
    try:
        r = subprocess.run(["debugfs", "-w", "-f", f.name, str(image)],
                           capture_output=True, text=True, check=True)
    finally:
        os.unlink(f.name)
    return r.stdout


def extents(image: Path, name: str) -> list[dict]:
    """Physical block runs of /slots/<name>, in file order."""
    out = debugfs(image, f"dump_extents /slots/{name}")
    runs = []
    for m in EXTENT_RE.finditer(out):
        logical, _, physical, _, length = map(int, m.groups())
        runs.append({"logical": logical, "physical": physical, "length": length})
    return sorted(runs, key=lambda r: r["logical"])


def surviving_blocks(image: Path, source: str, runs: list[dict]) -> int:
    """Blocks of a deleted file that still match the original in the finished image."""
    same = 0
    with open(image, "rb") as img, open(source, "rb") as src:
        for run in runs:
            for i in range(run["length"]):
                src.seek((run["logical"] + i) * BLOCK)
                want = src.read(BLOCK)
                img.seek((run["physical"] + i) * BLOCK)
                same += img.read(len(want)) == want
    return same


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slots", nargs="+", required=True, help="slot files or globs")
    ap.add_argument("--delete", required=True, help="comma-separated indexes into the sorted slots")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size-mb", type=int, default=2048)
    ap.add_argument("--filler-mb", default="64,128,32", help="files written after the deletions")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    slots = sorted(p for pattern in a.slots for p in glob.glob(pattern))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)     # never overwrite an earlier image
    image = out / "disk.img"
    delete = {int(i) for i in a.delete.split(",")}

    with open(image, "wb") as f:
        f.truncate(a.size_mb << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-b", str(BLOCK), "-m", "0", str(image)], check=True)
    debugfs(image, "mkdir /slots")

    timeline = [{"utc": now(), "event": "filesystem created"}]
    files = []
    for i, path in enumerate(slots):
        # run name + file name, so slots from different runs can share a directory
        name = f"{Path(path).parent.parent.name}__{Path(path).name}"
        debugfs(image, "cd /slots", f'write "{path}" {name}')
        files.append({"index": i, "name": name, "source": path, "size": os.path.getsize(path),
                      "sha256": sha256(path), "extents": extents(image, name),
                      "written_utc": now(), "deleted_utc": None})
    timeline.append({"utc": now(), "event": f"{len(files)} slot files written"})

    for f in files:
        if f["index"] in delete:
            debugfs(image, f"rm /slots/{f['name']}")
            f["deleted_utc"] = now()
            timeline.append({"utc": f["deleted_utc"], "event": f"deleted {f['name']}"})

    rng = __import__("random").Random(a.seed)
    fillers = []
    with tempfile.TemporaryDirectory() as d:
        for i, mb in enumerate(int(x) for x in a.filler_mb.split(",")):
            tmp = Path(d) / f"filler_{i}.dat"
            tmp.write_bytes(rng.randbytes(mb << 20))
            debugfs(image, f'write "{tmp}" /filler_{i}.dat')
            fillers.append({"name": f"filler_{i}.dat", "mb": mb, "sha256": sha256(tmp),
                            "written_utc": now()})
    timeline.append({"utc": now(), "event": f"{len(fillers)} filler files written after deletions"})

    for f in files:
        total = sum(r["length"] for r in f["extents"])
        f["blocks_total"] = total
        f["blocks_surviving"] = (surviving_blocks(image, f["source"], f["extents"])
                                 if f["deleted_utc"] else total)

    manifest = {
        "tool": "build_deleted_disk.py", "filesystem": "ext4", "block_size": BLOCK,
        "image": {"file": image.name, "size": image.stat().st_size, "sha256": sha256(image)},
        "created_utc": now(), "timeline": timeline, "files": files, "fillers": fillers,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for f in files:
        state = "kept" if not f["deleted_utc"] else "DELETED"
        print(f"{state:8}{f['name']:<44}{f['blocks_surviving']}/{f['blocks_total']} blocks intact")
    print("image sha256:", manifest["image"]["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
