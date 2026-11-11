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

For RAM images / process dumps, --mem-scan also recovers header-less evidence
from running engines (Ollama, LM Studio, live llama-server): token-id arrays
anchored on a chat-template token, and chat-template / chat-JSON text.

Usage:
  python -m tokentrail.acquire <path> [--out DIR] [--manifest FILE]
                                       [--image] [--carve-full] [--no-db]
                                       [--mem-scan] [--anchor-token ID] [--min-run N]
                                       [--selftest]
"""

from __future__ import annotations

import argparse
import datetime as _dt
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

# Well-known default locations where local-LLM apps keep artifacts. Home-relative
# entries are checked under each user's home - this works both on the LIVE machine
# and under a mounted image root (root/home/<user>, root/Users/<user>, root/root).
# NOTE: llama.cpp itself has NO default slot-save location (the path is chosen by
# whoever ran it), so auto mode only finds llama.cpp slots if they happen to sit
# under one of these app dirs; otherwise point the tool at that directory.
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


# --------------------------------------------------------------------------- #
# Evidence record (chain of custody)                                           #
# --------------------------------------------------------------------------- #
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
    carved_path: Optional[str] = None     # where we wrote the recovered bytes, if any
    collected_path: Optional[str] = None  # where we copied the source artifact, if any
    collected_sha256: Optional[str] = None  # sha256 of that copy; differs if the source changed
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


def _classify_app_file(path: Path) -> str:
    """App logs, CLI history and SQLite WALs carry no magic, so they are matched by
    name, and only under a local-LLM app's folder. A WAL can still hold chats that
    were deleted from the main DB, which the spoliation check needs."""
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
    """Cheap heuristic for an LM-Studio-style conversation JSON file."""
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


# --------------------------------------------------------------------------- #
# Acquire: a single file on the filesystem                                     #
# --------------------------------------------------------------------------- #
def _stat_times(st: os.stat_result) -> dict:
    return {"mtime": st.st_mtime, "atime": st.st_atime, "ctime": st.st_ctime}


def acquire_file(path: Path, item_id: str, skip_db: bool = False) -> Optional[EvidenceItem]:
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
        kind = _classify_app_file(path)
    if kind == "unknown":
        return None   # not an artifact we track
    if skip_db and kind in ("sqlite_db", "sqlite_wal"):
        return None   # --no-db: do not read/hash SQLite databases (privacy on real machines)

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


def acquire_directory(root: Path, skip_db: bool = False) -> list[EvidenceItem]:
    """Live-triage: walk a directory tree, record every tracked artifact."""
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


# --------------------------------------------------------------------------- #
# Acquire: carve a raw disk / memory image                                     #
# --------------------------------------------------------------------------- #
def _plausible_gguf(mm, off: int, size: int) -> bool:
    """"GGUF" is common by chance in weights; a real header has sane version and counts."""
    if off + 24 > size:
        return False
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", mm, off + 4)
    return 1 <= version <= 8 and n_tensors < 1 << 20 and n_kv < 1 << 20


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
            if kind != "gguf_model" or _plausible_gguf(mm, i, size):
                hits.append({"offset": i, "kind": kind})
            start = i + 1
    hits.sort(key=lambda h: h["offset"])
    return hits


def acquire_image(path: Path, out_dir: Optional[Path] = None,
                  carve_full: bool = False, skip_db: bool = False) -> list[EvidenceItem]:
    """
    Carve a raw disk/memory image for embedded artifacts by signature. For each
    slot/session hit the token history is extracted directly from the mapped
    image (no copy needed). The KV blob is only *located* - its extent is bounded
    by the next artifact header or EOF, since the header does not record a length.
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
            # Bound a carved slot by the NEXT REAL SLOT/SESSION header, not by the
            # next signature of any kind: a chance "GGUF"/"SQLite" byte run inside a
            # slot's KV blob must not truncate the carve (card-2 #3).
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
                        # a magic can occur by chance in binary data; skip quietly
                        continue
                    if ex.slot_end is not None:
                        # KV structure walked: the slot's exact extent is known
                        exact = mm[off:ex.slot_end]
                        it = EvidenceItem(
                            id=item_id, kind=kind, discovered_via="carved", source=src,
                            container=str(path), offset=off,
                            size=ex.size, sha256=sha256_bytes(exact), hashed_bytes=ex.size,
                            notes=[f"exact slot carved ({ex.size} bytes, end parsed from "
                                   f"the KV structure); sha256 over the whole slot"] + ex.notes,
                        )
                        carve_end = claimed_until = ex.slot_end
                    else:
                        # exact token-complete slice (header + tokens): small & certain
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
                        it.carved_path = _write_carved(
                            out_dir, item_id, mm, off, ex.kv_blob_offset, carve_end,
                            exact=ex.slot_end is not None)
                    items.append(it)

                else:  # sqlite_db / gguf_model -> record location (spoliation / provenance)
                    if skip_db and kind == "sqlite_db":
                        continue
                    all_offsets = sorted(x["offset"] for x in hits)
                    region_end = next((o for o in all_offsets if o > off), size)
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
                  tok_end: int, end: int, exact: bool = False) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not exact:
        end = min(end, start + MAX_CARVE_FULL)
    dest = out_dir / f"{item_id}.slot.bin"
    with open(dest, "wb") as o:
        o.write(bytes(mm[start:end]))
    return str(dest)


# --------------------------------------------------------------------------- #
# Memory scan: header-less conversation evidence in RAM / process dumps        #
# --------------------------------------------------------------------------- #
# A running engine (Ollama, LM Studio, a live llama-server) never writes a ggsq
# header for the active chat: the token history sits in memory as a bare int32
# (llama.cpp) or int64 (Go) array, and the rendered prompt / request JSON as
# text. So a memory image is scanned for (a) token-id runs anchored on a chat-
# template special token and (b) chat-template / chat-JSON text.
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
    """A token field inside a struct array (or an int64 array read as int32)
    shows up as [id, 0, ..., id, 0, ...] starting at the anchor (ids[0]). Take the
    longest prefix whose off-stride slots are all zero; larger strides first, so
    {id,0,0,0} isn't read as stride 2. Returns (token ids, stride)."""
    for stride in (4, 3, 2):
        k = 0
        while k < len(ids) and (k % stride == 0 or ids[k] == 0):
            k += 1
        n = (k + stride - 1) // stride
        if n >= MIN_STRIDED_TOKENS:
            return ids[0:k:stride], stride
    return ids, 1


def _is_index_table(ids: list[int]) -> bool:
    """Tokenizer/vocab tables (128000, 128001, ... or steps of 256) are not text:
    in real token streams consecutive differences are not mostly constant."""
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
            # a transcript starts at its template anchor; what precedes it is
            # usually heap bytes that happen to be small ints - keep it as a note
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
    """Scan a RAM image / process dump for header-less token runs and chat text.
    Pass the model's exact vocab_size: ids at or above it end a run."""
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


# --------------------------------------------------------------------------- #
# Collection: copy the discovered filesystem artifacts out                     #
# --------------------------------------------------------------------------- #
def _unique_dest(out: Path, name: str) -> Path:
    dest = out / name
    i = 1
    while dest.exists():
        dest = out / f"{dest.stem}.{i}{dest.suffix}"
        i += 1
    return dest


def collect_items(items: list[EvidenceItem], out_dir: str | Path,
                  kinds: Optional[tuple] = None) -> None:
    """
    Copy each filesystem-discovered artifact into out_dir (preserving mtime).
    This is the 'extract the artifacts from the system' step. Carved-from-image
    items are already written by the carver, so they are skipped here.
    """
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
        dest = _unique_dest(out, f"{it.id}__{src.name}")
        try:
            shutil.copy2(src, dest)   # copy2 preserves timestamps
            it.collected_path = str(dest)
            it.collected_sha256 = tt.sha256_file(dest)
            if it.collected_sha256 != it.sha256:  # e.g. a running app wrote to its database
                it.notes.append("copy does not match the hash taken when the file was found: "
                                "the file changed in between")
                print(f"WARNING: {src} changed between hashing and copying", file=sys.stderr)
        except Exception as e:
            it.notes.append(f"collect failed: {e}")


# --------------------------------------------------------------------------- #
# Auto-triage: sweep the known default locations (no path needed)              #
# --------------------------------------------------------------------------- #
def default_locations(root: Optional[Path] = None) -> list[Path]:
    """
    Candidate artifact locations. root=None -> the LIVE machine (this user's home
    plus system dirs). root=<dir> -> treat it as a mounted image root and look
    under each user home found inside it.
    """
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
    """
    Sweep the well-known default locations and return (items, scanned_locations).
    roots=None sweeps the live machine; pass mounted image roots to sweep those.
    """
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

    # de-duplicate artifacts by source and re-id
    uniq: dict[str, EvidenceItem] = {}
    for it in items:
        uniq.setdefault(it.source, it)
    items = list(uniq.values())
    for i, it in enumerate(items):
        it.id = f"auto-{i:05d}"
    return items, scanned


# --------------------------------------------------------------------------- #
# Orchestration + manifest                                                     #
# --------------------------------------------------------------------------- #
def acquire(path: str | Path, *, out_dir: Optional[str | Path] = None,
            force_image: bool = False, carve_full: bool = False,
            skip_db: bool = False, mem_scan: bool = False,
            anchors: Optional[dict[int, str]] = None,
            min_run: int = MIN_TOKEN_RUN, vocab_size: int = VOCAB_MAX,
            collect_kinds: Optional[tuple] = None) -> dict:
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
        items = acquire_directory(path, skip_db=skip_db)
        if out:
            collect_items(items, out, collect_kinds)
    else:
        # A single file: carve it if asked or if it is not itself a tracked
        # artifact (i.e. treat it as an image/container).
        head = _read_head(path)
        kind = classify_head(head)
        manifest["input_sha256"] = tt.sha256_file(path)
        if force_image or mem_scan or kind == "unknown":
            manifest["mode"] = "image-carve+memory-scan" if mem_scan else "image-carve"
            items = acquire_image(path, out, carve_full, skip_db=skip_db)
            if mem_scan:
                items += acquire_memory(path, out, anchors, min_run, vocab_size)
        else:
            manifest["mode"] = "single-file"
            it = acquire_file(path, "fs-00000", skip_db=skip_db)
            items = [it] if it else []
            if out:
                collect_items(items, out, collect_kinds)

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
               + SIG_GGUF + struct.pack("<IQQ", 3, 10, 10) + b"model" * 10
               + b"\x00" * 8 + SIG_GGUF + b"noise in weights!!!!!!!!")
        (d / "mem.raw").write_bytes(img)
        man = acquire(d / "mem.raw", out_dir=d / "out", force_image=True)
        ck = man["counts_by_kind"]
        assert ck.get("llama_slot") == 1, ck
        assert ck.get("sqlite_db") == 1 and ck.get("gguf_model") == 1, ck
        carved = next(i for i in man["items"] if i["kind"] == "llama_slot")
        assert carved["offset"] == 100, carved
        assert carved["extraction"]["tokens"] == toks, carved["extraction"]
        assert carved["carved_path"] and Path(carved["carved_path"]).exists()

        # 3) auto-triage under a mounted-image-root layout
        ollama = d / "img" / "home" / "alice" / ".ollama"
        ollama.mkdir(parents=True)
        tt._build_synthetic(ollama / "session.bin", tt.MAGIC_GGSQ, 2, toks)
        (ollama / "history.sqlite").write_bytes(SIG_SQLITE + b"\x00" * 128)
        (ollama / "history.sqlite-wal").write_bytes(b"\x37\x7f\x06\x82" + b"\x00" * 60)
        (ollama / "server-1.log").write_text("time=now level=INFO msg=request\n")
        (ollama / "history").write_text("what is a run key\n")
        (ollama / "notes.txt").write_text("not an artifact\n")
        lmchat = d / "img" / "home" / "alice" / ".lmstudio" / "conversations"
        lmchat.mkdir(parents=True)
        (lmchat / "1.conversation.json").write_text('{"name": "x"}')
        auto_items, scanned = acquire_auto(roots=[d / "img"])
        kinds3 = {it.kind for it in auto_items}
        assert str(ollama) in scanned, scanned
        assert "llama_slot" in kinds3 and "sqlite_db" in kinds3, (kinds3, scanned)
        assert {"sqlite_wal", "app_log", "cli_history", "lmstudio_json"} <= kinds3, kinds3
        assert not any(it.source.endswith("notes.txt") for it in auto_items), auto_items
        # a same-named log outside an LLM app's folder is not touched
        (d / "server.log").write_text("unrelated\n")
        assert "app_log" not in {it.kind for it in acquire_directory(d / "out")}
        assert acquire_file(d / "server.log", "x") is None or "ollama" in str(d).lower()

        # 4) collection: copy the discovered artifacts out
        coll = d / "collected"
        collect_items(auto_items, coll)
        copied = list(coll.glob("*"))
        assert len(copied) >= 2, copied
        for it in auto_items:
            if it.kind in ("llama_slot", "sqlite_db"):
                assert it.collected_path and Path(it.collected_path).exists(), it

        # 5) --no-db skips SQLite databases (privacy guard)
        nodb_items, _ = acquire_auto(roots=[d / "img"], skip_db=True)
        assert not {"sqlite_db", "sqlite_wal"} & {it.kind for it in nodb_items}, nodb_items
        assert "llama_slot" in {it.kind for it in nodb_items}, nodb_items
        # ... and in image mode it drops only SQLite, not GGUF models
        ck_nodb = acquire(d / "mem.raw", force_image=True, skip_db=True)["counts_by_kind"]
        assert "sqlite_db" not in ck_nodb and ck_nodb.get("gguf_model") == 1, ck_nodb

        # 6) exact-end carve: a structurally real slot with "GGUF" bytes in its KV
        kv = bytearray(tt._build_kv_section(len(toks)))
        kv[-20:-16] = SIG_GGUF                       # chance signature inside KV data
        tt._build_synthetic_ext(d / "real.bin", 4, toks, kv_blob=bytes(kv))
        real = (d / "real.bin").read_bytes()
        (d / "mem2.raw").write_bytes(b"\x00" * 64 + real + b"\xEE" * 300)
        man2 = acquire(d / "mem2.raw", out_dir=d / "out2", force_image=True)
        assert man2["counts_by_kind"] == {"llama_slot": 1}, man2["counts_by_kind"]
        c2 = man2["items"][0]
        assert c2["size"] == len(real) and Path(c2["carved_path"]).read_bytes() == real, c2
        assert c2["sha256"] == sha256_bytes(real)

        # 7) memory scan: header-less int32 + int64 runs and UTF-8 / UTF-16 text
        conv = [151644, 8948, 198, 2610, 525, 1207, 151645, 198,
                151644, 872, 198, 852, 2326, 4185, 5515, 151645, 198, 151644, 77091]
        text = "<|im_start|>user\nList three persistence techniques.<|im_end|>"
        mem = (b"\xFF" * 40 + struct.pack(f"<{len(conv)}i", *conv) + b"\x00" * 128
               + b"\xFF" * 8 + struct.pack(f"<{len(conv)}q", *conv) + b"\xFF" * 8
               + b"\x00" + text.encode() + b"\x00\x00"
               + text.encode("utf-16-le") + b"\x00\x00"
               + struct.pack(f"<{len(conv)}i", *conv) + b"\xFF" * 8   # duplicate copy
               + b"".join(struct.pack("<iii", t, 0, 0) for t in conv) + b"\xFF" * 8)  # struct field
        (d / "proc.dmp").write_bytes(mem)
        man3 = acquire(d / "proc.dmp", out_dir=d / "out3", mem_scan=True)
        runs = [i for i in man3["items"] if i["kind"] == "token_run"]
        assert len(runs) == 1 and runs[0]["extraction"]["tokens"] == conv, runs
        assert runs[0]["offset"] == 40, runs
        assert sorted((c["width"], c["stride"]) for c in runs[0]["extraction"]["copies"]) \
            == [(4, 1), (4, 3), (8, 1)], runs
        texts = [i for i in man3["items"] if i["kind"] == "chat_text"]
        assert len(texts) == 1 and "persistence" in texts[0]["extraction"]["preview"], texts
        assert texts[0]["extraction"]["preview"].startswith("<|im_start|>user"), texts
        assert texts[0]["extraction"]["copies"] == [
            {"offset": texts[0]["offset"] + len(text) + 2, "encoding": "utf-16-le"}], texts
        assert all(Path(i["carved_path"]).exists() for i in runs + texts)

        # 8) empty input doesn't crash
        (d / "empty.raw").write_bytes(b"")
        assert acquire(d / "empty.raw", mem_scan=True)["item_count"] == 0

    print("SELFTEST OK: directory triage, slot extraction, image carving, exact-end "
          "carving, auto-triage, collection, --no-db guard, and memory scan all pass.")
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="TokenTrail acquisition pipeline")
    ap.add_argument("path", nargs="?",
                    help="file, directory, or raw image. Omit (or use --auto) to "
                         "sweep the known default locations automatically.")
    ap.add_argument("--auto", action="store_true",
                    help="sweep the known local-LLM default locations (no path needed)")
    ap.add_argument("--root", action="append", metavar="DIR",
                    help="in auto mode, sweep known locations under this mounted "
                         "image root instead of the live machine (repeatable)")
    ap.add_argument("--out", help="write carved artifacts to this directory")
    ap.add_argument("--manifest", help="write the evidence manifest JSON here")
    ap.add_argument("--image", action="store_true",
                    help="force raw-image carve mode on a single file")
    ap.add_argument("--carve-full", action="store_true",
                    help="dump the full candidate region (header..next artifact), not just the token-complete slice")
    ap.add_argument("--no-db", action="store_true",
                    help="skip SQLite databases entirely (do not read/hash them). "
                         "Use on a real machine to avoid touching browser/app DBs.")
    ap.add_argument("--mem-scan", action="store_true",
                    help="RAM image / process dump: also find header-less token-id "
                         "runs and chat text (Ollama, LM Studio, live llama-server)")
    ap.add_argument("--anchor-token", type=int, action="append", metavar="ID",
                    help="chat-template token id that anchors a token run (repeatable; "
                         "default: 151644 Qwen <|im_start|>, 128006 Llama-3 <|start_header_id|>)")
    ap.add_argument("--min-run", type=int, default=MIN_TOKEN_RUN,
                    help=f"minimum token-run length to report (default {MIN_TOKEN_RUN})")
    ap.add_argument("--vocab-size", type=int, default=VOCAB_MAX,
                    help=f"the model's vocab size; larger ids end a token run "
                         f"(default {VOCAB_MAX}; Qwen2.5/Qwen3 = 151936, Llama 3 = 128256)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    # Safety note for broad live sweeps.
    if (args.path and Path(args.path).is_dir() and not args.no_db) or \
       (not args.path and not args.root and not args.no_db):
        import sys
        print("note: SQLite databases found will be read and hashed. On a real "
              "machine use --no-db, or point at a test folder / VM image.", file=sys.stderr)

    if args.auto or not args.path:
        items, scanned = acquire_auto(roots=args.root, skip_db=args.no_db)
        if args.out:
            collect_items(items, args.out)
        manifest = {
            "tool": TOOL, "tool_version": TOOL_VERSION, "acquired_utc": _utc_now(),
            "mode": "auto-triage",
            "roots": args.root or ["<live machine>"],
            "scanned_locations": scanned,
            "item_count": len(items),
            "counts_by_kind": _count_kinds(items),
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
