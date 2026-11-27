"""Acquisition: hash and record a file, a folder or a raw disk or memory image. Read-only.

Images are carved for llama.cpp slot and session files, SQLite chat DBs and GGUF models.
Standard library only.

Usage: python -m tokentrail.acquire <path> [--out DIR] [--manifest FILE] [--image] [--carve-full]
                                     [--no-db] [--mem-scan] [--anchor-token ID] [--min-run N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import shutil
import struct
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from tokentrail import extract as tt
from tokentrail.case import utc_now

TOOL = "tokentrail-acquire"

SIG_GGSN = struct.pack("<I", tt.MAGIC_GGSN)   # llama session file
SIG_GGSQ = struct.pack("<I", tt.MAGIC_GGSQ)   # llama sequence/slot file
SIG_SQLITE = b"SQLite format 3\x00"           # Ollama / LM Studio chat DBs
SIG_GGUF = b"GGUF"                             # model weights

CARVE_SIGNATURES = [
    ("llama_session", SIG_GGSN),
    ("llama_slot",    SIG_GGSQ),
    ("sqlite_db",     SIG_SQLITE),
    ("gguf_model",    SIG_GGUF),
]

# Where local-LLM apps keep their files, under each user's home (live machine or a mounted image
# root). llama.cpp has no default slot-save folder, so auto mode finds slots only under these.
KNOWN_HOME_SUBPATHS = [
    ".ollama",                                # Ollama: models, logs, keys, history DB
    ".lmstudio",                              # LM Studio: models, conversations
    ".cache/lm-studio",
    ".cache/llama.cpp",
    ".local/share/Ollama",
    "Library/Application Support/Ollama",      # macOS
    "Library/Application Support/LM Studio",    # macOS
    "AppData/Local/Ollama",                     # Windows
    "AppData/Roaming/LM Studio",                # Windows
    "AppData/Roaming/Open WebUI",
]
# Absolute system locations (live machine; joined under a root in image mode).
KNOWN_SYSTEM_PATHS = [
    "/usr/share/ollama/.ollama",
    "/usr/local/share/ollama",
    "/var/lib/ollama",
]

# Path fragments that mark a file as belonging to a local-LLM app.
LLM_APP_PATH_HINTS = ("ollama", "lmstudio", "lm-studio", "lm studio", "open webui", "open-webui")

HEAD_BYTES = 64                       # bytes read to classify a file
MAX_CARVE_FULL = 512 * 1024 * 1024    # cap when dumping a full carved region


@dataclass
class EvidenceItem:
    id: str
    kind: str                       # llama_slot|llama_session|sqlite_db|sqlite_wal|gguf_model|lmstudio_json|app_log|cli_history|token_run|chat_text|unknown
    discovered_via: str             # "filesystem" | "carved"
    source: str                     # path, or "<container>@<offset>"
    size: int
    sha256: str
    hashed_bytes: Optional[int] = None  # carved items: how many bytes from the start sha256 covers
    container: Optional[str] = None   # image path, if carved
    offset: Optional[int] = None      # byte offset in container, if carved
    mtime: Optional[float] = None
    atime: Optional[float] = None
    ctime: Optional[float] = None
    crtime: Optional[float] = None    # created; only from a file-system record inside an image
    fs_record: Optional[dict] = None  # carved item: the image's file-system record of its file
    memory_times: Optional[list] = None  # memory-scan item: times found in memory near it (not verified)
    carved_path: Optional[str] = None     # where we wrote the recovered bytes, if any
    collected_path: Optional[str] = None  # where we copied the source artifact, if any
    extraction: Optional[dict] = None     # slot token-history extraction summary
    notes: list[str] = field(default_factory=list)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _read_head(path: Path, n: int = HEAD_BYTES) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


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


def _classify_app_file(path: Path) -> str:
    """Match app logs, CLI history and SQLite WALs (no magic) by name, under an LLM app's folder."""
    if not any(h in str(path).lower() for h in LLM_APP_PATH_HINTS):
        return "unknown"
    name = path.name.lower()
    if name.endswith("-wal"):
        return "sqlite_wal"
    if name.endswith(".log"):
        return "app_log"
    if name == "history":
        return "cli_history"
    return "unknown"


def _looks_like_conversation_json(path: Path, head: bytes) -> bool:
    """Whether a .json file looks like an LM Studio conversation."""
    if path.suffix.lower() != ".json":
        return False
    if path.name.lower().endswith(".conversation.json"):
        return True
    s = head.lstrip()[:1]
    if s not in (b"{", b"["):
        return False
    try:
        chunk = path.read_bytes()[:4096].decode("utf-8", "ignore")
    except Exception:
        return False
    return ('"role"' in chunk and '"content"' in chunk) or '"messages"' in chunk


def _stat_times(st: os.stat_result) -> dict:
    """Return the file's times as the operating system reports them.

    On Windows, st_ctime is the creation time. It is kept as crtime, and no metadata-change time is
    kept. Elsewhere, st_ctime is the metadata-change time, and st_birthtime (if any) the creation time.
    """
    times = {"mtime": st.st_mtime, "atime": st.st_atime}
    birth = getattr(st, "st_birthtime", None)
    if os.name == "nt":
        times["crtime"] = birth if birth is not None else st.st_ctime
    else:
        times["ctime"] = st.st_ctime
        if birth is not None:
            times["crtime"] = birth
    return times


def acquire_file(path: Path, item_id: str, skip_db: bool = False) -> Optional[EvidenceItem]:
    """Classify and record one filesystem file; parse it if it is a slot."""
    try:
        # times first: reading the file below can set its last-access time to now
        before = path.stat()
        head = _read_head(path)
    except Exception as e:
        return EvidenceItem(id=item_id, kind="unknown", discovered_via="filesystem",
                            source=str(path), size=-1, sha256="",
                            notes=[f"unreadable: {e}"])

    kind = classify_head(head)
    if kind == "unknown" and _looks_like_conversation_json(path, head):
        kind = "lmstudio_json"
    if kind == "unknown":
        kind = _classify_app_file(path)
    if kind == "unknown":
        return None
    if skip_db and kind in ("sqlite_db", "sqlite_wal"):
        return None

    st = path.stat()
    ex, notes = None, []
    if kind in ("llama_slot", "llama_session"):
        try:
            ex = tt.parse_slot_file(path)  # hashes the file too: no second read
        except tt.SlotFormatError as e:
            notes.append(f"header matched but parse failed: {e}")
    item = EvidenceItem(
        id=item_id, kind=kind, discovered_via="filesystem", source=str(path),
        size=st.st_size, sha256=ex.sha256 if ex else tt.sha256_file(path), notes=notes,
        **_stat_times(before),
    )
    if ex:
        item.extraction = ex.summary()
        item.extraction["tokens"] = ex.tokens
        item.notes += ex.notes
    return item


def acquire_directory(root: Path, skip_db: bool = False) -> list[EvidenceItem]:
    """Walk a folder and record every tracked file."""
    items: list[EvidenceItem] = []
    n = 0
    for dirpath, _dirs, files in os.walk(root, onerror=lambda e: None):
        for name in sorted(files):
            p = Path(dirpath) / name
            if not p.is_file() or p.is_symlink():
                continue
            it = acquire_file(p, item_id=f"fs-{n:05d}", skip_db=skip_db)
            if it is not None:
                items.append(it)
                n += 1
    return items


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
            # the magics occur by chance in binary data: a real header has sane fields
            ok = kind == "sqlite_db" or i + 24 <= size
            if ok and kind == "gguf_model":
                version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, i + 4)
                ok = 1 <= version <= 8 and n_tensors < 1 << 20 and n_kv < 1 << 20
            elif ok and kind != "sqlite_db":
                version, f8, f12 = struct.unpack_from("<IIi", mm, i + 4)
                n_tokens = struct.unpack_from("<I", mm, i + 20)[0] if f12 < 0 else f8  # extended layout
                ok = 1 <= version <= 32 and n_tokens <= tt.MAX_PLAUSIBLE_TOKENS  # slot v4, session v11
            if ok:
                hits.append({"offset": i, "kind": kind})
            start = i + 1
    hits.sort(key=lambda h: h["offset"])
    return hits


def acquire_image(path: Path, out_dir: Optional[Path] = None,
                  carve_full: bool = False, skip_db: bool = False) -> list[EvidenceItem]:
    """Carve an image by signature.

    A slot ends where its KV structure ends, if that parses. Else it ends at the next slot header,
    or at the end of the image.
    """
    items: list[EvidenceItem] = []
    size = path.stat().st_size
    if size == 0:
        return items
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            hits = _scan_signatures(mm)
            claimed_until = -1   # end of the last exactly-carved slot
            # the next slot header only: a chance "GGUF" or "SQLite" in a KV blob is not its end
            slot_offsets = sorted(h["offset"] for h in hits
                                  if h["kind"] in ("llama_slot", "llama_session"))

            for idx, h in enumerate(hits):
                off, kind = h["offset"], h["kind"]
                item_id = f"carve-{idx:05d}"
                src = f"{path.name}@{off}"
                if off < claimed_until:
                    continue   # chance signature bytes inside a slot's KV data

                if kind in ("llama_slot", "llama_session"):
                    # next slot header strictly after this one, else EOF
                    region_end = next((o for o in slot_offsets if o > off), size)
                    try:
                        ex = tt.parse_slot_buffer(mm, off, source=src, region_end=region_end)
                    except tt.SlotFormatError:
                        continue
                    if ex.slot_end is not None:
                        exact = mm[off:ex.slot_end]
                        it = EvidenceItem(
                            id=item_id, kind=kind, discovered_via="carved", source=src,
                            container=str(path), offset=off,
                            size=ex.size, sha256=sha256_bytes(exact), hashed_bytes=ex.size,
                            notes=[f"exact slot carved ({ex.size} bytes, end parsed from "
                                   f"the KV structure); sha256 over the whole slot"] + ex.notes,
                        )
                        carve_end = claimed_until = ex.slot_end
                    else:  # only header and tokens are certain: those are hashed
                        tok_slice = bytes(mm[off: ex.kv_blob_offset])
                        it = EvidenceItem(
                            id=item_id, kind=kind, discovered_via="carved", source=src,
                            container=str(path), offset=off,
                            size=ex.size, sha256=sha256_bytes(tok_slice),
                            hashed_bytes=ex.kv_blob_offset - off,
                            notes=[f"token-complete slice hashed; KV blob located at "
                                   f"offset {ex.kv_blob_offset}, bounded by {region_end} "
                                   f"(KV structure not parsed)"] + ex.notes,
                        )
                        carve_end = region_end if carve_full else ex.kv_blob_offset
                    it.extraction = ex.summary()
                    it.extraction["tokens"] = ex.tokens
                    it.extraction["kv_region_end"] = region_end
                    if out_dir is not None:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        if ex.slot_end is None:
                            carve_end = min(carve_end, off + MAX_CARVE_FULL)
                        dest = out_dir / f"{item_id}.slot.bin"
                        dest.write_bytes(bytes(mm[off:carve_end]))
                        it.carved_path = str(dest)
                    items.append(it)

                else:  # sqlite_db / gguf_model: location and a hash only
                    if skip_db and kind == "sqlite_db":
                        continue
                    all_offsets = sorted(x["offset"] for x in hits)
                    region_end = next((o for o in all_offsets if o > off), size)
                    window_end = min(region_end, off + (16 << 20))  # models are GBs: hash 16 MiB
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


# A running engine keeps the active chat with no ggsq header: tokens as a bare int32 (llama.cpp) or
# int64 (Go) array, prompt and request JSON as text. Token runs are found by a chat-template token.
DEFAULT_ANCHOR_TOKENS = {
    151644: "<|im_start|> (Qwen / ChatML)",
    128000: "<|begin_of_text|> (Llama 3)",
    128006: "<|start_header_id|> (Llama 3)",
}
TEXT_MARKERS = [b"<|im_start|>", b"<|start_header_id|>", b'"role":"user"', b'"role": "user"']
VOCAB_MAX = 262_144          # largest common vocab (Gemma 3); a bigger id ends a run
MIN_TOKEN_RUN = 16
MAX_REPEAT = 16              # one id repeated this often in a row = padding, not text
MAX_TOKEN_RUN = 1 << 20
MIN_STRIDED_TOKENS = 8       # a struct-field token array must show this many ids
MAX_TEXT_REGION = 256 * 1024
MIN_TEXT_CHARS = 32          # shorter hits are bare marker strings (vocab, template)


def _token_run_bounds(mm, hit: int, width: int, vocab_max: int) -> tuple[int, int]:
    """Grow a token run both ways from an anchor hit while values look like ids."""
    fmt = "<i" if width == 4 else "<q"
    size = len(mm)

    def grow(pos: int, step: int, inside) -> int:
        prev, rep, n = None, 0, 0
        while inside(pos) and n < MAX_TOKEN_RUN:
            v = struct.unpack_from(fmt, mm, pos if step > 0 else pos + step)[0]
            if not 0 <= v < vocab_max:
                break
            rep = rep + 1 if v == prev else 1
            if rep > MAX_REPEAT:          # back off the padding we already took
                pos -= step * (rep - 1)
                break
            prev, n, pos = v, n + 1, pos + step
        return pos

    start = grow(hit, -width, lambda p: p - width >= 0)
    end = grow(hit + width, width, lambda p: p + width <= size)
    return start, end


def _deinterleave(ids: list[int]) -> tuple[list[int], int]:
    """Return (ids, stride) for a token field in an array of structs: [id, 0, ..., id, 0, ...].

    Takes the longest prefix whose off-stride slots are all zero. Larger strides are tried first, so
    {id, 0, 0, 0} is not read as stride 2.
    """
    for stride in (4, 3, 2):
        k = 0
        while k < len(ids) and (k % stride == 0 or ids[k] == 0):
            k += 1
        n = (k + stride - 1) // stride
        if n >= MIN_STRIDED_TOKENS:
            return ids[0:k:stride], stride
    return ids, 1


def _is_index_table(ids: list[int]) -> bool:
    """Whether ids mostly step by one constant, as a vocabulary table does and text does not."""
    diffs = Counter(b - a for a, b in zip(ids, ids[1:]))
    return bool(diffs) and diffs.most_common(1)[0][1] > len(ids) // 2


def scan_token_runs(mm, anchors: dict[int, str], min_run: int = MIN_TOKEN_RUN,
                    vocab_max: int = VOCAB_MAX) -> list[dict]:
    """Find token-id arrays (int32 and int64) containing a chat-template anchor."""
    runs: dict[str, dict] = {}            # sha256 of the ids -> run (dedupes copies)
    for width, fmt in ((4, "<i"), (8, "<q")):
        covered: list[tuple[int, int]] = []
        hits = []
        for tid in anchors:
            sig, start = struct.pack(fmt, tid), 0
            while (i := mm.find(sig, start)) != -1:
                hits.append(i)
                start = i + 1
        for hit in sorted(hits):
            if any(a <= hit < b for a, b in covered):
                continue
            a, b = _token_run_bounds(mm, hit, width, vocab_max)
            covered.append((a, b))
            ids = list(struct.unpack_from(f"<{(b - a) // width}{fmt[1]}", mm, a))
            # a transcript starts at its anchor; what precedes it is usually heap bytes: kept as a note
            first = next(k for k, v in enumerate(ids) if v in anchors)
            leading, ids = ids[:first], ids[first:]
            a += first * width
            ids, stride = _deinterleave(ids)
            while ids and ids[-1] == 0:       # vector slack / zero padding
                ids.pop()
            b = a + ((len(ids) - 1) * stride + 1) * width if ids else a
            if len(ids) < min_run or len(set(ids)) < 4 or _is_index_table(ids):
                continue
            w, s = width, stride
            if width == 4 and stride == 2:
                w, s = 8, 1                   # [id, 0, id, 0, ...] == little-endian int64
            key = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
            if key in runs:
                seen = [runs[key]["offset"]] + [c["offset"] for c in runs[key]["copies"]]
                if a not in seen:
                    runs[key]["copies"].append({"offset": a, "width": w, "stride": s})
                continue
            runs[key] = {"offset": a, "end": b, "width": w, "stride": s, "tokens": ids,
                         "leading": leading[-8:],
                         "sha256": sha256_bytes(bytes(mm[a:b])), "ids_sha256": key,
                         "anchors": {str(t): ids.count(t) for t in anchors if t in ids},
                         "copies": []}
    return sorted(runs.values(), key=lambda r: r["offset"])


def _text_region(mm, hit: int, utf16: bool) -> tuple[int, int]:
    """Grow a printable-text region (UTF-8 or UTF-16LE) around a marker hit."""
    step, size = (2 if utf16 else 1), len(mm)

    def ok(o: int) -> bool:
        if utf16:
            cp = mm[o] | (mm[o + 1] << 8)
            return cp in (9, 10, 13) or (0x20 <= cp < 0xD800 and cp != 0x7F) or 0xE000 <= cp < 0xFFFE
        b = mm[o]
        return b in (9, 10, 13) or (b >= 0x20 and b != 0x7F)

    start = hit
    while start - step >= 0 and hit - start < MAX_TEXT_REGION and ok(start - step):
        start -= step
    end = hit
    while end + step <= size and end - hit < MAX_TEXT_REGION and ok(end):
        end += step
    return start, end


def scan_chat_text(mm) -> list[dict]:
    """Find chat-template / chat-JSON text (UTF-8 and UTF-16LE) and carve it."""
    found: dict[str, dict] = {}
    for utf16 in (False, True):
        covered: list[tuple[int, int]] = []
        enc = "utf-16-le" if utf16 else "utf-8"
        hits = []
        for marker in TEXT_MARKERS:
            sig, start = marker.decode().encode(enc), 0
            while (i := mm.find(sig, start)) != -1:
                hits.append(i)
                start = i + 1
        for hit in sorted(hits):
            if any(a <= hit < b for a, b in covered):
                continue
            a, b = _text_region(mm, hit, utf16)
            covered.append((a, b))
            text = bytes(mm[a:b]).decode(enc, errors="replace")
            if len(text) < MIN_TEXT_CHARS:
                continue
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if key in found:
                found[key]["copies"].append({"offset": a, "encoding": enc})
                continue
            found[key] = {"offset": a, "end": b, "encoding": enc, "text": text,
                          "sha256": sha256_bytes(bytes(mm[a:b])), "copies": [],
                          "template_like": "{%" in text}
    return sorted(found.values(), key=lambda r: r["offset"])


def acquire_memory(path: Path, out_dir: Optional[Path] = None,
                   anchors: Optional[dict[int, str]] = None,
                   min_run: int = MIN_TOKEN_RUN,
                   vocab_size: int = VOCAB_MAX) -> list[EvidenceItem]:
    """Find header-less token runs and chat text in a memory image; ids >= vocab_size end a run."""
    anchors = anchors or DEFAULT_ANCHOR_TOKENS
    items: list[EvidenceItem] = []
    if path.stat().st_size == 0:
        return items
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            runs = scan_token_runs(mm, anchors, min_run, vocab_size)
            texts = scan_chat_text(mm)
        finally:
            mm.close()

    for i, r in enumerate(runs):
        item_id = f"mem-tok-{i:05d}"
        it = EvidenceItem(
            id=item_id, kind="token_run", discovered_via="memory-scan",
            source=f"{path.name}@{r['offset']}", container=str(path), offset=r["offset"],
            size=r["end"] - r["offset"], sha256=r["sha256"],
            notes=[f"header-less int{r['width'] * 8} token array"
                   + (f" (token field every {r['stride']} slots)" if r["stride"] > 1 else "")
                   + f"; anchors {r['anchors']}; "
                   f"{len(r['copies'])} identical cop(ies) elsewhere"],
        )
        it.extraction = {"n_tokens": len(r["tokens"]), "tokens": r["tokens"],
                         "width": r["width"], "stride": r["stride"],
                         "ids_sha256": r["ids_sha256"],
                         "leading_ids_before_anchor": r["leading"],
                         "copies": r["copies"]}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f"{item_id}.tokens.json"
            dest.write_text(json.dumps(r["tokens"]))
            it.carved_path = str(dest)
        items.append(it)

    for i, t in enumerate(texts):
        item_id = f"mem-txt-{i:05d}"
        note = (["looks like the model's chat TEMPLATE (jinja), not a conversation"]
                if t["template_like"] else [])
        it = EvidenceItem(
            id=item_id, kind="chat_text", discovered_via="memory-scan",
            source=f"{path.name}@{t['offset']}", container=str(path), offset=t["offset"],
            size=t["end"] - t["offset"], sha256=t["sha256"],
            notes=[f"{t['encoding']} text, {len(t['text'])} chars; "
                   f"{len(t['copies'])} identical cop(ies) elsewhere"] + note,
        )
        it.extraction = {"encoding": t["encoding"], "chars": len(t["text"]),
                         "preview": t["text"][:200], "copies": t["copies"]}
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            dest = out_dir / f"{item_id}.txt"
            dest.write_text(t["text"], encoding="utf-8")
            it.carved_path = str(dest)
        items.append(it)
    return items


def collect_items(items: list[EvidenceItem], out_dir: str | Path,
                  kinds: Optional[tuple] = None) -> None:
    """Copy each file-system item into out_dir, keeping its times (carved items are already written)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for it in items:
        if it.discovered_via != "filesystem":
            continue
        if it.kind == "gguf_model":
            it.notes.append("model file not copied (several GB); hash recorded")
            continue
        if kinds is not None and it.kind not in kinds:
            continue
        src = Path(it.source)
        if not src.is_file():
            continue
        first = dest = out / f"{it.id}__{src.name}"
        i = 1
        while dest.exists():
            dest, i = first.with_name(f"{first.stem}.{i}{first.suffix}"), i + 1
        try:
            shutil.copy2(src, dest)
            it.collected_path = str(dest)
        except Exception as e:
            it.notes.append(f"collect failed: {e}")


def default_locations(root: Optional[Path] = None) -> list[Path]:
    """Known app folders on the live machine (root None), or under each user home of a mounted root."""
    cands: list[Path] = []
    if root is None:
        home = Path.home()
        cands += [home / s for s in KNOWN_HOME_SUBPATHS]
        cands += [Path(p) for p in KNOWN_SYSTEM_PATHS]
    else:
        root = Path(root)
        user_homes: list[Path] = []
        for base in ("home", "Users"):
            d = root / base
            if d.is_dir():
                user_homes += [p for p in d.iterdir() if p.is_dir()]
        if (root / "root").is_dir():
            user_homes.append(root / "root")
        for uh in user_homes:
            cands += [uh / s for s in KNOWN_HOME_SUBPATHS]
        cands += [root / p.lstrip("/") for p in KNOWN_SYSTEM_PATHS]
    return cands


def acquire_auto(roots: Optional[list] = None, skip_db: bool = False):
    """Sweep the known app folders (live machine, or the mounted roots); return (items, scanned)."""
    roots = roots if roots else [None]
    candidates: list[Path] = []
    for r in roots:
        candidates += default_locations(Path(r) if r is not None else None)

    seen_loc: set[str] = set()
    scanned: list[str] = []
    items: list[EvidenceItem] = []
    for c in candidates:
        try:
            if not c.exists():
                continue
        except Exception:
            continue
        key = str(c)
        if key in seen_loc:
            continue
        seen_loc.add(key)
        scanned.append(key)
        if c.is_dir():
            items += acquire_directory(c, skip_db=skip_db)
        elif c.is_file():
            it = acquire_file(c, item_id="tmp", skip_db=skip_db)
            if it:
                items.append(it)

    uniq: dict[str, EvidenceItem] = {}
    for it in items:
        uniq.setdefault(it.source, it)
    items = list(uniq.values())
    for i, it in enumerate(items):
        it.id = f"auto-{i:05d}"
    return items, scanned


def acquire(path: str | Path, *, out_dir: Optional[str | Path] = None,
            force_image: bool = False, carve_full: bool = False,
            skip_db: bool = False, mem_scan: bool = False,
            anchors: Optional[dict[int, str]] = None,
            min_run: int = MIN_TOKEN_RUN, vocab_size: int = VOCAB_MAX,
            collect_kinds: Optional[tuple] = None, captured: Optional[float] = None) -> dict:
    path = Path(path)
    out = Path(out_dir) if out_dir else None
    if not path.exists():
        raise FileNotFoundError(path)

    manifest = {
        "tool": TOOL,
        "acquired_utc": utc_now(),
        "input": str(path), "input_size": path.stat().st_size,
    }

    if path.is_dir():
        manifest["mode"] = "directory-triage"
        items = acquire_directory(path, skip_db=skip_db)
        if out:
            collect_items(items, out, collect_kinds)
    else:
        # a file that is not itself a tracked artifact is carved as an image
        head = _read_head(path)
        kind = classify_head(head)
        if force_image or mem_scan or kind == "unknown":
            manifest["input_sha256"] = tt.sha256_file(path)
            manifest["mode"] = "image-carve+memory-scan" if mem_scan else "image-carve"
            items = acquire_image(path, out, carve_full, skip_db=skip_db)
            if items:  # times for carved items from the image's own file system, if it has one
                from tokentrail import fsmeta

                records, fs_notes = fsmeta.records_by_offset(path)
                manifest["filesystem"] = {"notes": fs_notes, "items_with_times": fsmeta.apply(items, records)}
            if mem_scan:
                items += acquire_memory(path, out, anchors, min_run, vocab_size)
                # memory has no file system: the capture time, and times written near the chats
                from tokentrail import memtimes

                cap = memtimes.capture_info(path, captured)
                manifest["capture"] = cap
                manifest["capture"]["items_with_times"] = memtimes.content_times(
                    path, items, latest=cap["captured"] + 86400)
        else:
            manifest["mode"] = "single-file"
            it = acquire_file(path, "fs-00000", skip_db=skip_db)
            items = [it] if it else []
            manifest["input_sha256"] = it.sha256 if it and it.sha256 else tt.sha256_file(path)
            if out:
                collect_items(items, out, collect_kinds)

    manifest["item_count"] = len(items)
    manifest["counts_by_kind"] = dict(Counter(it.kind for it in items))
    manifest["items"] = [asdict(it) for it in items]
    return manifest


def _print_summary(manifest: dict) -> None:
    target = manifest.get("input") or f"{len(manifest.get('scanned_locations', []))} known location(s) found"
    print(f"[{manifest['mode']}] {target}")
    print(f"  acquired : {manifest['acquired_utc']}")
    if "input_sha256" in manifest:
        print(f"  sha256   : {manifest['input_sha256']}")
    for loc in manifest.get("scanned_locations", []):
        print(f"  scanned  : {loc}")
    print(f"  artifacts: {manifest['item_count']}  {manifest['counts_by_kind']}")
    for it in manifest["items"]:
        loc = it["source"]
        extra = ""
        ext = it.get("extraction") or {}
        if "n_tokens" in ext:
            extra = f"  n_tokens={ext['n_tokens']}"
        elif "chars" in ext:
            extra = f"  chars={ext['chars']}"
        dest = it.get("collected_path") or it.get("carved_path")
        arrow = f"  ->  {dest}" if dest else ""
        print(f"    - [{it['kind']}] {loc}{extra}{arrow}")


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m tokentrail.acquire",
                                 description="Hash and record evidence, and carve images (read-only).")
    ap.add_argument("path", nargs="?",
                    help="file, folder or raw image; without it, sweep the known app folders")
    ap.add_argument("--auto", action="store_true",
                    help="sweep the known local-LLM app folders")
    ap.add_argument("--root", action="append", metavar="DIR",
                    help="sweep under this mounted image root, not the live machine (repeatable)")
    ap.add_argument("--out", help="write carved items to this folder")
    ap.add_argument("--manifest", help="write the evidence manifest JSON here")
    ap.add_argument("--image", action="store_true",
                    help="carve a single file as an image, even if it is itself a slot")
    ap.add_argument("--carve-full", action="store_true",
                    help="write a slot up to the next header, not only its header and tokens")
    ap.add_argument("--no-db", action="store_true",
                    help="do not read or hash SQLite databases (for real machines)")
    ap.add_argument("--mem-scan", action="store_true",
                    help="memory image or process dump: also find token arrays and chat text")
    ap.add_argument("--anchor-token", type=int, action="append", metavar="ID",
                    help="chat-template token that starts a token array (repeatable; "
                         "default: Qwen <|im_start|>, Llama 3 <|begin_of_text|> and <|start_header_id|>)")
    ap.add_argument("--min-run", type=int, default=MIN_TOKEN_RUN,
                    help=f"shortest token array to report (default {MIN_TOKEN_RUN})")
    ap.add_argument("--vocab-size", type=int, default=VOCAB_MAX,
                    help=f"the model's vocabulary size; a larger id ends a token array "
                         f"(default {VOCAB_MAX}; Qwen3 151936, Llama 3 128256)")
    args = ap.parse_args()

    if (args.path and Path(args.path).is_dir() and not args.no_db) or \
       (not args.path and not args.root and not args.no_db):
        print("note: SQLite databases found will be read and hashed. On a real machine, "
              "use --no-db.", file=sys.stderr)

    if args.auto or not args.path:
        items, scanned = acquire_auto(roots=args.root, skip_db=args.no_db)
        if args.out:
            collect_items(items, args.out)
        manifest = {
            "tool": TOOL, "acquired_utc": utc_now(),
            "mode": "auto-triage",
            "roots": args.root or ["<live machine>"],
            "scanned_locations": scanned,
            "item_count": len(items),
            "counts_by_kind": dict(Counter(it.kind for it in items)),
            "items": [asdict(it) for it in items],
        }
    else:
        anchors = ({t: "user-supplied" for t in args.anchor_token}
                   if args.anchor_token else None)
        manifest = acquire(args.path, out_dir=args.out,
                           force_image=args.image, carve_full=args.carve_full,
                           skip_db=args.no_db, mem_scan=args.mem_scan,
                           anchors=anchors, min_run=args.min_run,
                           vocab_size=args.vocab_size)
    _print_summary(manifest)

    if args.manifest:
        Path(args.manifest).write_text(json.dumps(manifest, indent=2))
        print(f"\nwrote manifest -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
