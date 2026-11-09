"""
TokenTrail - acquisition pipeline  (Module 1: Acquisition & Integrity
                                    Module 2: Artifact Discovery / Carving)
=============================================================================

The front of the TokenTrail pipeline. Given ONE of:

  * a single file           (a slot/session file, a chat DB, a model, ...)
  * a directory             (live-triage: walk and classify every file)
  * a raw disk/memory image (carve embedded artifacts by signature)

it (1) preserves integrity - read-only access, SHA-256 of every input and
every recovered artifact, with source/offset/timestamps recorded for chain of
custody; (2) discovers and carves the target artifacts - llama.cpp slot/session
files (the conversation evidence), plus adjacent SQLite chat DBs and GGUF models
(needed later for spoliation cross-check and model provenance); and (3) extracts
the token history from each slot artifact via tokentrail_extract.

Output is a single chain-of-custody evidence manifest (JSON). Carved artifacts
can optionally be written out for downstream decode / Tier-C work.

Nothing here decodes the KV tensors (that is Tier-C) and nothing modifies the
input. Decoding token ids -> text happens in the extractor and needs the model
tokenizer; acquisition itself needs only the standard library.

Usage:
  python tokentrail_acquire.py <path> [--out DIR] [--manifest FILE]
                                       [--image] [--carve-full] [--selftest]
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import mmap
import os
import struct
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from tokentrail import extract as tt  # the extractor

TOOL = "tokentrail-acquire"
TOOL_VERSION = "0.1"

# Byte signatures (on-disk / in-memory representations).
SIG_GGSN = struct.pack("<I", tt.MAGIC_GGSN)   # llama session file
SIG_GGSQ = struct.pack("<I", tt.MAGIC_GGSQ)   # llama sequence/slot file
SIG_SQLITE = b"SQLite format 3\x00"           # Ollama / LM Studio chat DBs
SIG_GGUF = b"GGUF"                             # model weights (provenance)

# What we scan a raw image for. (kind, signature)
CARVE_SIGNATURES = [
    ("llama_session", SIG_GGSN),
    ("llama_slot",    SIG_GGSQ),
    ("sqlite_db",     SIG_SQLITE),
    ("gguf_model",    SIG_GGUF),
]

HEAD_BYTES = 64                       # bytes read to classify a file
MAX_CARVE_FULL = 512 * 1024 * 1024    # cap when dumping a full carved region


# --------------------------------------------------------------------------- #
# Evidence record (chain of custody)                                           #
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceItem:
    id: str
    kind: str                       # llama_slot|llama_session|sqlite_db|gguf_model|lmstudio_json|unknown
    discovered_via: str             # "filesystem" | "carved"
    source: str                     # path, or "<container>@<offset>"
    size: int
    sha256: str
    container: Optional[str] = None   # image path, if carved
    offset: Optional[int] = None      # byte offset in container, if carved
    mtime: Optional[float] = None
    atime: Optional[float] = None
    ctime: Optional[float] = None
    carved_path: Optional[str] = None     # where we wrote the recovered bytes, if any
    extraction: Optional[dict] = None     # slot token-history extraction summary
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Integrity helpers                                                            #
# --------------------------------------------------------------------------- #
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_head(path: Path, n: int = HEAD_BYTES) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


# --------------------------------------------------------------------------- #
# Classification                                                               #
# --------------------------------------------------------------------------- #
def classify_head(head: bytes) -> str:
    if len(head) >= tt.HEADER_SIZE:
        magic = struct.unpack_from("<I", head, 0)[0]
        if magic == tt.MAGIC_GGSN:
            return "llama_session"
        if magic == tt.MAGIC_GGSQ:
            return "llama_slot"
    if head[:16] == SIG_SQLITE:
        return "sqlite_db"
    if head[:4] == SIG_GGUF:
        return "gguf_model"
    return "unknown"


def _looks_like_conversation_json(path: Path, head: bytes) -> bool:
    """Cheap heuristic for an LM-Studio-style conversation JSON file."""
    if path.suffix.lower() != ".json":
        return False
    s = head.lstrip()[:1]
    if s not in (b"{", b"["):
        return False
    try:
        chunk = path.read_bytes()[:4096].decode("utf-8", "ignore")
    except Exception:
        return False
    return ('"role"' in chunk and '"content"' in chunk) or '"messages"' in chunk


# --------------------------------------------------------------------------- #
# Acquire: a single file on the filesystem                                     #
# --------------------------------------------------------------------------- #
def _stat_times(st: os.stat_result) -> dict:
    return {"mtime": st.st_mtime, "atime": st.st_atime, "ctime": st.st_ctime}


def acquire_file(path: Path, item_id: str) -> Optional[EvidenceItem]:
    """Classify and record one filesystem file; parse it if it is a slot."""
    try:
        head = _read_head(path)
    except Exception as e:
        return EvidenceItem(id=item_id, kind="unknown", discovered_via="filesystem",
                            source=str(path), size=-1, sha256="",
                            notes=[f"unreadable: {e}"])

    kind = classify_head(head)
    if kind == "unknown" and _looks_like_conversation_json(path, head):
        kind = "lmstudio_json"
    if kind == "unknown":
        return None   # not an artifact we track

    st = path.stat()
    item = EvidenceItem(
        id=item_id, kind=kind, discovered_via="filesystem", source=str(path),
        size=st.st_size, sha256=tt.sha256_file(path), **_stat_times(st),
    )

    if kind in ("llama_slot", "llama_session"):
        try:
            ex = tt.parse_slot_file(path)
            item.extraction = ex.summary()
            item.extraction["tokens"] = ex.tokens        # keep the ids in the manifest
            item.notes += ex.notes
        except tt.SlotFormatError as e:
            item.notes.append(f"header matched but parse failed: {e}")
    return item


def acquire_directory(root: Path) -> list[EvidenceItem]:
    """Live-triage: walk a directory tree, record every tracked artifact."""
    items: list[EvidenceItem] = []
    n = 0
    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            p = Path(dirpath) / name
            if not p.is_file() or p.is_symlink():
                continue
            it = acquire_file(p, item_id=f"fs-{n:05d}")
            if it is not None:
                items.append(it)
                n += 1
    return items


# --------------------------------------------------------------------------- #
# Acquire: carve a raw disk / memory image                                     #
# --------------------------------------------------------------------------- #
def _scan_signatures(mm) -> list[dict]:
    """Return every signature hit in the mapped image, sorted by offset."""
    hits: list[dict] = []
    size = len(mm)
    for kind, sig in CARVE_SIGNATURES:
        start = 0
        while True:
            i = mm.find(sig, start)
            if i == -1:
                break
            hits.append({"offset": i, "kind": kind})
            start = i + 1
    hits.sort(key=lambda h: h["offset"])
    return hits


def acquire_image(path: Path, out_dir: Optional[Path] = None,
                  carve_full: bool = False) -> list[EvidenceItem]:
    """
    Carve a raw disk/memory image for embedded artifacts by signature. For each
    slot/session hit the token history is extracted directly from the mapped
    image (no copy needed). The KV blob is only *located* - its extent is bounded
    by the next artifact header or EOF, since the header does not record a length.
    """
    items: list[EvidenceItem] = []
    size = path.stat().st_size
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            hits = _scan_signatures(mm)
            offsets = [h["offset"] for h in hits]

            for idx, h in enumerate(hits):
                off, kind = h["offset"], h["kind"]
                region_end = offsets[idx + 1] if idx + 1 < len(offsets) else size
                item_id = f"carve-{idx:05d}"
                src = f"{path.name}@{off}"

                if kind in ("llama_slot", "llama_session"):
                    try:
                        ex = tt.parse_slot_buffer(mm, off, source=src, region_end=region_end)
                    except tt.SlotFormatError as e:
                        # a magic can occur by chance in binary data; skip quietly
                        continue
                    # exact token-complete slice (header + tokens): small & certain
                    tok_slice = bytes(mm[off: ex.kv_blob_offset])
                    it = EvidenceItem(
                        id=item_id, kind=kind, discovered_via="carved", source=src,
                        container=str(path), offset=off,
                        size=ex.size, sha256=sha256_bytes(tok_slice),
                        notes=[f"token-complete slice hashed; KV blob located at "
                               f"offset {ex.kv_blob_offset}, bounded by {region_end} "
                               f"(length not recorded in header)"] + ex.notes,
                    )
                    it.extraction = ex.summary()
                    it.extraction["tokens"] = ex.tokens
                    it.extraction["kv_region_end"] = region_end
                    if out_dir is not None:
                        it.carved_path = _write_carved(
                            out_dir, item_id, mm, off, ex.kv_blob_offset,
                            region_end if carve_full else ex.kv_blob_offset)
                    items.append(it)

                else:  # sqlite_db / gguf_model -> record location (for spoliation / provenance)
                    # hash a bounded window so a huge DB/model doesn't dominate
                    window_end = min(region_end, off + (16 << 20))  # 16 MiB window
                    blob = bytes(mm[off:window_end])
                    items.append(EvidenceItem(
                        id=item_id, kind=kind, discovered_via="carved", source=src,
                        container=str(path), offset=off,
                        size=region_end - off, sha256=sha256_bytes(blob),
                        notes=[f"signature hit; sha256 over first "
                               f"{window_end - off} bytes (bounded window)"],
                    ))
        finally:
            mm.close()
    return items


def _write_carved(out_dir: Path, item_id: str, mm, start: int,
                  tok_end: int, end: int) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    end = min(end, start + MAX_CARVE_FULL)
    dest = out_dir / f"{item_id}.slot.bin"
    with open(dest, "wb") as o:
        o.write(bytes(mm[start:end]))
    return str(dest)


# --------------------------------------------------------------------------- #
# Orchestration + manifest                                                     #
# --------------------------------------------------------------------------- #
def acquire(path: str | Path, *, out_dir: Optional[str | Path] = None,
            force_image: bool = False, carve_full: bool = False) -> dict:
    path = Path(path)
    out = Path(out_dir) if out_dir else None
    if not path.exists():
        raise FileNotFoundError(path)

    manifest = {
        "tool": TOOL, "tool_version": TOOL_VERSION,
        "acquired_utc": _utc_now(),
        "input": str(path), "input_size": path.stat().st_size,
    }

    if path.is_dir():
        manifest["mode"] = "directory-triage"
        items = acquire_directory(path)
    else:
        # A single file: carve it if asked or if it is not itself a tracked
        # artifact (i.e. treat it as an image/container).
        head = _read_head(path)
        kind = classify_head(head)
        manifest["input_sha256"] = tt.sha256_file(path)
        if force_image or kind == "unknown":
            manifest["mode"] = "image-carve"
            items = acquire_image(path, out, carve_full)
        else:
            manifest["mode"] = "single-file"
            it = acquire_file(path, "fs-00000")
            items = [it] if it else []

    manifest["item_count"] = len(items)
    manifest["counts_by_kind"] = _count_kinds(items)
    manifest["items"] = [asdict(it) for it in items]
    return manifest


def _count_kinds(items: list[EvidenceItem]) -> dict:
    out: dict[str, int] = {}
    for it in items:
        out[it.kind] = out.get(it.kind, 0) + 1
    return out


def _print_summary(manifest: dict) -> None:
    print(f"[{manifest['mode']}] {manifest['input']}")
    print(f"  acquired : {manifest['acquired_utc']}")
    if "input_sha256" in manifest:
        print(f"  sha256   : {manifest['input_sha256']}")
    print(f"  artifacts: {manifest['item_count']}  {manifest['counts_by_kind']}")
    for it in manifest["items"]:
        loc = it["source"]
        extra = ""
        if it.get("extraction"):
            extra = f"  n_tokens={it['extraction']['n_tokens']}"
        print(f"    - [{it['kind']}] {loc}{extra}")


# --------------------------------------------------------------------------- #
# Self-test: synthetic image + directory, end to end                           #
# --------------------------------------------------------------------------- #
def _selftest() -> int:
    import tempfile
    toks = [1, 15043, 29892, 920, 526, 366, 29973, 2]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)

        # 1) directory triage: a real-format slot file + a fake sqlite DB
        tt._build_synthetic(d / "session_0.bin", tt.MAGIC_GGSQ, 2, toks)
        (d / "chat.sqlite").write_bytes(SIG_SQLITE + b"\x00" * 200)
        dir_items = acquire_directory(d)
        kinds = {it.kind for it in dir_items}
        assert "llama_slot" in kinds, kinds
        assert "sqlite_db" in kinds, kinds
        slot_item = next(it for it in dir_items if it.kind == "llama_slot")
        assert slot_item.extraction["tokens"] == toks, slot_item.extraction

        # 2) image carve: embed a slot + sqlite + gguf inside junk
        slot_bytes = (d / "session_0.bin").read_bytes()
        img = (b"\x00" * 100 + slot_bytes + b"\xFF" * 50
               + SIG_SQLITE + b"db" * 30 + b"\x00" * 20
               + SIG_GGUF + b"model" * 10)
        (d / "mem.raw").write_bytes(img)
        man = acquire(d / "mem.raw", out_dir=d / "out", force_image=True)
        ck = man["counts_by_kind"]
        assert ck.get("llama_slot") == 1, ck
        assert ck.get("sqlite_db") == 1 and ck.get("gguf_model") == 1, ck
        carved = next(i for i in man["items"] if i["kind"] == "llama_slot")
        assert carved["offset"] == 100, carved
        assert carved["extraction"]["tokens"] == toks, carved["extraction"]
        assert carved["carved_path"] and Path(carved["carved_path"]).exists()

    print("SELFTEST OK: directory triage, slot extraction, and image carving "
          "(slot + sqlite + gguf) all pass.")
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="TokenTrail acquisition pipeline")
    ap.add_argument("path", nargs="?", help="file, directory, or raw image")
    ap.add_argument("--out", help="write carved artifacts to this directory")
    ap.add_argument("--manifest", help="write the evidence manifest JSON here")
    ap.add_argument("--image", action="store_true",
                    help="force raw-image carve mode on a single file")
    ap.add_argument("--carve-full", action="store_true",
                    help="dump the full candidate region (header..next artifact), not just the token-complete slice")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if not args.path:
        ap.error("path is required (or use --selftest)")

    manifest = acquire(args.path, out_dir=args.out,
                       force_image=args.image, carve_full=args.carve_full)
    _print_summary(manifest)

    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest, indent=2))
        print(f"\nwrote manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
