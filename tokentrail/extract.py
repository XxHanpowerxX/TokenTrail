"""
TokenTrail - llama.cpp slot / session state extraction
=======================================================

Extracts the TOKEN HISTORY (the verbatim-transcript source) and locates the
KV-CACHE blob inside llama.cpp state files, i.e. the artifacts produced by:

  * llama_state_save_file       -> `--prompt-cache <file>` (whole-context session)
  * llama_state_seq_save_file   -> llama-server `POST /slots/{id}?action=save`

On-disk layout (little-endian), confirmed against the llama.cpp state writers.
The HEADER + token block is the stable part this tool relies on. For slot (ggsq)
files the KV section's STRUCTURE (cell metadata, per-layer row headers) is also
walked to find exactly where the slot ends; the tensor contents are not decoded
(that is Tier-C / inversion territory):

    offset 0   : magic         uint32   'ggsn'=0x6767736E (session)
                                         'ggsq'=0x67677371 (sequence/slot)
    offset 4   : version       uint32   (varies by build - informational)
    offset 8   : n_token_count uint32
    offset 12  : tokens        int32 * n_token_count   (llama_token)
    offset 12+4n: KV / state blob, then optional server appendices
                  ('SCKP' context checkpoints, 'SDFT' draft state)

IMPORTANT (forensics): the magic/version numbers above are the documented
constants, but builds drift. Do NOT trust them blindly - run
`differential_locate_tokens()` on two slot files that differ by one appended
token to confirm the count-field offset and token stride for YOUR build, and
always `validate_extraction()` by decoding and checking the result is text.

Parsing the token history needs only the standard library. Decoding tokens -> text needs the model's tokenizer
(llama-cpp-python, imported lazily) - which a forensic examiner has, since the
co-located .gguf is what establishes provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

from tokentrail import tokens as token_block

# --------------------------------------------------------------------------- #
# Known llama.cpp constants. VERIFY against your build (see module docstring). #
# --------------------------------------------------------------------------- #
MAGIC_GGSN = 0x6767736E  # 'ggsn' - session file (llama_state_save_file)
MAGIC_GGSQ = 0x67677371  # 'ggsq' - sequence/slot file (llama_state_seq_save_file)

MAGIC_NAMES = {
    MAGIC_GGSN: "session (ggsn / --prompt-cache)",
    MAGIC_GGSQ: "sequence-slot (ggsq / server slot-save)",
}

HEADER_FMT = "<III"           # magic u32, version u32, n_token_count u32
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 12
TOKEN_SIZE = 4                # llama_token == int32_t

# Sanity ceiling: no real context is larger than this many tokens. Guards
# against reading a corrupt/huge n_token_count as if it were real.
MAX_PLAUSIBLE_TOKENS = 4_000_000


class SlotFormatError(Exception):
    """Raised when a file does not look like a llama.cpp state file."""


@dataclass
class SlotExtraction:
    path: str
    size: int
    sha256: str
    magic: int
    magic_name: str
    version: int
    n_tokens: int               # real token ids, without the server_tokens wrapper
    tokens_offset: int          # byte offset where the token array begins
    kv_blob_offset: int         # byte offset where the KV/state blob begins
    kv_blob_size: int           # size of the KV/state blob in bytes
    tokens: list[int] = field(default_factory=list)
    validated: bool = False
    token_format: str = ""           # "plain" or "server_tokens_v1"
    slot_end: Optional[int] = None   # exact end offset of the slot structure, when parsed
    kv_info: dict = field(default_factory=dict)   # KV structure walked to find slot_end
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        # token lists can be huge; keep the summary light
        d["tokens"] = f"<{len(self.tokens)} token ids>"
        return d


# --------------------------------------------------------------------------- #
# Integrity                                                                    #
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of the file as-is. Compute on ingest for chain of custody."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Header layout detection (handles classic AND the newer extended ggsq layout) #
# --------------------------------------------------------------------------- #
# Classic layout:   magic(4) version(4) n_token_count(4) tokens...
# Extended ggsq (llama.cpp build ~b11xxx, "server: save draft state in slot
# file") inserts three fields after the version, so the count moves from +8 to
# +20 and the token array from +12 to +24. The server wraps the token list as
# [-1, version, count, ids..., media_count, media...], and field@8 is the whole
# wrapper's length in int32 words, so the KV blob starts at exactly 12 + 4*@8:
#     magic(4) version(4) wrap_len(4) [-1](4) [1](4) n_token_count(4) tokens... media_count(4)
# Auto-detect: in the extended layout the int32 at +12 is -1 (never a valid
# token id), so a negative value there means the extended layout.
MIN_HEADER = 24   # bytes needed to inspect both layouts
WRAPPER_HEADER = 12   # [-1, version, count] before the ids in the extended layout


def _parse_header(buf, base: int, total: int, strict_magic: bool):
    """Return (magic, version, n_tokens, tokens_offset, trailer, notes) for either
    layout. `trailer` is the number of bytes between the end of the token array
    and the KV blob (the media_count int32 in the extended layout, else 0)."""
    if base + MIN_HEADER > total:
        raise SlotFormatError("source too small to inspect a state header")
    magic, version = struct.unpack_from("<Ii", buf, base)
    known = magic in MAGIC_NAMES
    if strict_magic and not known:
        raise SlotFormatError(
            f"unknown magic 0x{magic:08X} (expected ggsn 0x{MAGIC_GGSN:08X} "
            f"or ggsq 0x{MAGIC_GGSQ:08X}). Re-run with strict_magic=False to "
            f"parse anyway, then validate by decoding."
        )
    notes: list[str] = [] if known else [f"unrecognised magic 0x{magic:08X}; best-effort parse"]

    f8 = struct.unpack_from("<I", buf, base + 8)[0]
    f12 = struct.unpack_from("<i", buf, base + 12)[0]
    if f12 < 0:                              # extended layout
        n_tokens = struct.unpack_from("<I", buf, base + 20)[0]
        tokens_offset = base + 24
        notes.append(f"extended slot layout (v{version}): count@+20, tokens@+24")
        if f8 < n_tokens + 4:
            raise SlotFormatError(
                f"wrapper length @+8 is {f8}, smaller than n_tokens+4={n_tokens + 4}; "
                f"not a consistent extended slot header")
        trailer = (f8 - 3 - n_tokens) * TOKEN_SIZE   # media_count (+ any media data)
    else:                                    # classic layout
        n_tokens = f8
        tokens_offset = base + 12
        trailer = 0

    if n_tokens > MAX_PLAUSIBLE_TOKENS or tokens_offset + n_tokens * TOKEN_SIZE + trailer > total:
        raise SlotFormatError(
            f"implausible n_tokens={n_tokens} for a {total}-byte source; the "
            f"layout may have changed again - dump the header with "
            f"`od -A d -t d4 <file> | head` and review."
        )
    return magic, version, n_tokens, tokens_offset, trailer, notes


def _unpack_token_block(block: bytes, n_tokens: int, notes: list[str]) -> tuple[list[int], str]:
    """Return (token ids, format) for a stored token block; plain lists pass through."""
    words = list(struct.unpack(f"<{len(block) // TOKEN_SIZE}i", block))
    try:
        unpacked = token_block.unpack(words)
    except ValueError as e:
        raise SlotFormatError(f"token block not recognised: {e}") from e
    if len(unpacked["ids"]) != n_tokens:
        raise SlotFormatError(
            f"token block holds {len(unpacked['ids'])} ids, header says {n_tokens}")
    if unpacked["n_media"]:
        notes.append(f"conversation includes {unpacked['n_media']} media chunk(s), not decoded")
    return unpacked["ids"], unpacked["format"]


# --------------------------------------------------------------------------- #
# Exact slot end: walk the KV section structure (llama_kv_cache::state_write)  #
# --------------------------------------------------------------------------- #
# Per stream: cell_count, then per cell pos(i32) n_seq_id(u32) [ext 12B] seq_ids,
# then v_trans, n_layer, n_rot_k, n_rot_v and per-layer K (and V) row blocks,
# each prefixed by type(i32) + row size(u64). The server may append context
# checkpoints ('SCKP') and draft state ('SDFT'), each length-prefixed.
SLOT_CKPT_MAGIC = 0x504B4353    # 'SCKP'
SLOT_DRAFT_MAGIC = 0x54464453   # 'SDFT'
CELL_EXT_SIZE = 12              # llama_kv_cell_ext: x, y, tok (M-RoPE / PLE models)
MAX_STREAMS = 64
MAX_LAYERS = 1024
MAX_SEQ_PER_CELL = 256
MAX_GGML_TYPE = 64
MAX_ROW_BYTES = 1 << 24


def _u32(buf, o: int, limit: int) -> int:
    if o + 4 > limit:
        raise SlotFormatError("KV structure runs past the end of the data")
    return struct.unpack_from("<I", buf, o)[0]


def _u64(buf, o: int, limit: int) -> int:
    if o + 8 > limit:
        raise SlotFormatError("KV structure runs past the end of the data")
    return struct.unpack_from("<Q", buf, o)[0]


def _kv_cells_end(buf, o: int, limit: int, cell_count: int):
    """Walk the cell metadata; try without, then with, the per-cell ext record.
    Returns (offset after the cells, has_ext, pos_min, pos_max)."""
    for ext in (0, CELL_EXT_SIZE):
        p, pos_min, pos_max = o, None, None
        try:
            for _ in range(cell_count):
                pos, n_seq = struct.unpack_from("<iI", buf, p) if p + 8 <= limit else (-1, 0)
                if pos < 0 or not 1 <= n_seq <= MAX_SEQ_PER_CELL:
                    raise SlotFormatError("bad cell")
                pos_min = pos if pos_min is None else min(pos_min, pos)
                pos_max = pos if pos_max is None else max(pos_max, pos)
                p += 8 + ext + 4 * n_seq
            if _u32(buf, p, limit) in (0, 1) and 1 <= _u32(buf, p + 4, limit) <= MAX_LAYERS:
                return p, bool(ext), pos_min, pos_max
        except SlotFormatError:
            pass
    raise SlotFormatError("KV cell metadata not recognised")


def _kv_rows_end(buf, o: int, limit: int, n_layer: int, cell_count: int) -> int:
    for _ in range(n_layer):
        typ, row = _u32(buf, o, limit), _u64(buf, o + 4, limit)
        if typ >= MAX_GGML_TYPE or not 0 < row <= MAX_ROW_BYTES:
            raise SlotFormatError(f"implausible tensor row header at {o}")
        o += 12 + cell_count * row
    return o


def _kv_cache_end(buf, off: int, limit: int) -> tuple[int, dict]:
    """End offset of one llama_kv_cache state_write section starting at `off`."""
    n_stream = _u32(buf, off, limit)
    if not 1 <= n_stream <= MAX_STREAMS:
        raise SlotFormatError(f"implausible n_stream={n_stream}")
    o = off + 4
    info = {"n_stream": n_stream, "cell_count": 0}
    for _ in range(n_stream):
        cell_count = _u32(buf, o, limit)
        o += 4
        if cell_count == 0:
            continue
        if cell_count > MAX_PLAUSIBLE_TOKENS:
            raise SlotFormatError(f"implausible cell_count={cell_count}")
        o, ext, pos_min, pos_max = _kv_cells_end(buf, o, limit, cell_count)
        v_trans, n_layer = _u32(buf, o, limit), _u32(buf, o + 4, limit)
        o += 16                                   # v_trans, n_layer, n_rot_k, n_rot_v
        o = _kv_rows_end(buf, o, limit, n_layer, cell_count)          # K
        if not v_trans:
            o = _kv_rows_end(buf, o, limit, n_layer, cell_count)      # V
        else:
            for _ in range(n_layer):                                  # V, transposed
                typ, el, n_embd = (_u32(buf, o, limit), _u32(buf, o + 4, limit),
                                   _u32(buf, o + 8, limit))
                if typ >= MAX_GGML_TYPE or not 0 < el <= 64:
                    raise SlotFormatError(f"implausible transposed V header at {o}")
                o += 12 + n_embd * cell_count * el
        if o > limit:
            raise SlotFormatError("KV data runs past the end of the data")
        info.update(cell_count=info["cell_count"] + cell_count, n_layer=n_layer,
                    v_trans=bool(v_trans), cell_ext=ext, pos_min=pos_min, pos_max=pos_max)
    return o, info


def _skip_bufs(buf, o: int, limit: int, n: int) -> int:
    for _ in range(n):
        o += 8 + _u64(buf, o, limit)
    if o > limit:
        raise SlotFormatError("appendix runs past the end of the data")
    return o


def locate_slot_end(buf, kv_off: int, limit: int) -> tuple[int, dict]:
    """
    Walk the KV section(s) and any server appendices from `kv_off` and return
    (exact end offset, info). Raises SlotFormatError if the structure doesn't
    match, in which case the caller falls back to bounding by region.
    """
    end, info = _kv_cache_end(buf, kv_off, limit)
    info["kv_end"] = end
    info["kv_sections"] = 1
    info["appendices"] = []
    while end + 8 <= limit:
        magic = _u32(buf, end, limit)
        if magic == SLOT_CKPT_MAGIC:
            count = _u32(buf, end + 8, limit)
            o = end + 12
            for _ in range(count):
                o = _skip_bufs(buf, o + 16, limit, 3)   # n_tokens(i64) pos_min pos_max
            info["appendices"].append({"kind": "checkpoints", "offset": end, "count": count})
            end = o
        elif magic == SLOT_DRAFT_MAGIC:
            o = _skip_bufs(buf, end + 8, limit, 2)
            info["appendices"].append({"kind": "draft_state", "offset": end})
            end = o
        elif not info["appendices"]:
            try:                              # iSWA / hybrid caches write a second section
                end2, _ = _kv_cache_end(buf, end, limit)
            except SlotFormatError:
                break
            info["kv_sections"] += 1
            info["kv_end"] = end = end2
        else:
            break
    return end, info


def _apply_slot_end(ex: "SlotExtraction", buf, limit: int) -> None:
    """Fill ex.slot_end / ex.kv_info (slot files only); note what was checked."""
    if ex.magic != MAGIC_GGSQ:
        ex.notes.append("exact end not computed (only slot/ggsq files are walked)")
        return
    try:
        end, info = locate_slot_end(buf, ex.kv_blob_offset, limit)
    except SlotFormatError as e:
        ex.notes.append(f"KV structure not recognised ({e}); slot end bounded by region only")
        return
    ex.slot_end, ex.kv_info = end, info
    ex.kv_blob_size = info["kv_end"] - ex.kv_blob_offset
    if info["cell_count"] != ex.n_tokens:
        ex.notes.append(f"KV cell_count={info['cell_count']} != n_tokens={ex.n_tokens} "
                        f"(context shift / truncation / partial cache?)")


# --------------------------------------------------------------------------- #
# Core raw parser (no model needed)                                            #
# --------------------------------------------------------------------------- #
def parse_slot_file(path: str | Path, *, strict_magic: bool = True) -> SlotExtraction:
    """
    Parse a llama.cpp slot/session state file and extract its token history,
    plus the location (offset + size) of the KV/state blob. Handles both the
    classic and the newer extended slot layouts automatically.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < MIN_HEADER:
        raise SlotFormatError(f"file too small ({size} bytes) to be a state file")

    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            magic, version, n_tokens, tokens_offset, trailer, notes = _parse_header(mm, 0, size, strict_magic)
            kv_blob_offset = tokens_offset + n_tokens * TOKEN_SIZE + trailer
            block_start = tokens_offset - (WRAPPER_HEADER if trailer else 0)
            tokens, token_format = _unpack_token_block(mm[block_start:kv_blob_offset], n_tokens, notes)

            ex = SlotExtraction(
                path=str(path),
                size=size,
                sha256=sha256_file(path),
                magic=magic,
                magic_name=MAGIC_NAMES.get(magic, f"unknown(0x{magic:08X})"),
                version=version,
                n_tokens=n_tokens,
                tokens_offset=tokens_offset,
                kv_blob_offset=kv_blob_offset,
                kv_blob_size=size - kv_blob_offset,
                tokens=tokens,
                token_format=token_format,
                notes=notes,
            )
            _apply_slot_end(ex, mm, size)
        finally:
            mm.close()

    if ex.slot_end is not None:
        if ex.slot_end == size:
            ex.notes.append("structure verified: parsed slot end == file size")
        else:
            ex.notes.append(f"{size - ex.slot_end} trailing bytes after the parsed slot end")
    return ex


# --------------------------------------------------------------------------- #
# Buffer parser: parse a slot structure embedded in a blob (for carving)       #
# --------------------------------------------------------------------------- #
def parse_slot_buffer(buf, offset: int = 0, *, source: str = "<buffer>",
                      sha256_hex: str = "", strict_magic: bool = True,
                      region_end: Optional[int] = None) -> SlotExtraction:
    """
    Parse a slot/session state structure out of an in-memory buffer (bytes or
    mmap) starting at `offset`. Use this when carving from a disk/memory image
    where the artifact is embedded rather than a standalone file.

    `region_end` bounds how far the KV blob may extend (e.g. the offset of the
    next carved header, or len(buf)); it defaults to len(buf). Offsets in the
    returned record are absolute within the buffer.
    """
    total = len(buf) if region_end is None else region_end
    if total - offset < MIN_HEADER:
        raise SlotFormatError(f"buffer too small at offset {offset} for a header")

    hdr = bytes(buf[offset:offset + MIN_HEADER])
    magic, version, n_tokens, tokens_off, trailer, notes = _parse_header(hdr, 0, total - offset, strict_magic)
    tokens_off += offset        # _parse_header's offsets are relative to hdr (base 0)
    tokens_nbytes = n_tokens * TOKEN_SIZE

    kv_off = tokens_off + tokens_nbytes + trailer
    block_start = tokens_off - (WRAPPER_HEADER if trailer else 0)
    tokens, token_format = _unpack_token_block(bytes(buf[block_start:kv_off]), n_tokens, notes)
    kv_size = total - kv_off  # candidate KV extent, bounded by region_end

    ex = SlotExtraction(
        path=source, size=total - offset, sha256=sha256_hex,
        magic=magic, magic_name=MAGIC_NAMES.get(magic, f"unknown(0x{magic:08X})"),
        version=version, n_tokens=n_tokens,
        tokens_offset=tokens_off, kv_blob_offset=kv_off, kv_blob_size=kv_size,
        tokens=tokens, token_format=token_format, notes=notes,
    )
    _apply_slot_end(ex, buf, total)       # exact end, if the KV structure parses
    if ex.slot_end is not None:
        ex.size = ex.slot_end - offset
    return ex


# --------------------------------------------------------------------------- #
# Carving: find state-file headers inside a raw blob (disk image / memory)     #
# --------------------------------------------------------------------------- #
def find_state_headers(blob: bytes | memoryview) -> list[dict]:
    """
    Scan a raw blob (unallocated space, pagefile, hiberfil, RAM image) for
    llama.cpp state-file headers by magic signature. Returns candidate hits
    with a cheap plausibility check on the following token count. This is the
    signature your Module-2 carver keys on, since slot files carry no reliable
    extension.
    """
    data = bytes(blob) if isinstance(blob, memoryview) else blob
    hits: list[dict] = []
    for magic in (MAGIC_GGSN, MAGIC_GGSQ):
        sig = struct.pack("<I", magic)
        start = 0
        while True:
            i = data.find(sig, start)
            if i == -1:
                break
            # peek version + count (classic or extended layout) if present
            if i + HEADER_SIZE <= len(data):
                _m, ver, n = struct.unpack(HEADER_FMT, data[i:i + HEADER_SIZE])
                try:
                    _, _, n, _, _, _ = _parse_header(data, i, len(data), True)
                    plausible = True
                except SlotFormatError:
                    plausible = False
                hits.append({
                    "offset": i,
                    "magic": magic,
                    "magic_name": MAGIC_NAMES[magic],
                    "version": ver,
                    "n_tokens": n,
                    "plausible": plausible,
                })
            start = i + 1
    hits.sort(key=lambda h: h["offset"])
    return hits


# --------------------------------------------------------------------------- #
# Differential analysis: confirm the token layout for YOUR build               #
# --------------------------------------------------------------------------- #
def differential_locate_tokens(path_a: str | Path, path_b: str | Path) -> dict:
    """
    Structural comparison of two slot files parsed with the layout-aware parser.
    When B is a continuation of A (same opening prompt), A's token array should
    be a prefix of B's. Reported for information; the authoritative validation is
    decoding the recovered tokens and matching the known conversation.
    """
    exa = parse_slot_file(path_a)
    exb = parse_slot_file(path_b)
    prefix = (len(exa.tokens) <= len(exb.tokens)
              and exa.tokens == exb.tokens[:len(exa.tokens)])
    return {
        "a_n_tokens": exa.n_tokens, "b_n_tokens": exb.n_tokens,
        "a_tokens_offset": exa.tokens_offset, "b_tokens_offset": exb.tokens_offset,
        "a_kv_blob_offset": exa.kv_blob_offset, "b_kv_blob_offset": exb.kv_blob_offset,
        "magic_match": exa.magic == exb.magic,
        "version_a": exa.version, "version_b": exb.version,
        "token_prefix_confirmed": prefix,
        "layout_confirmed": (exa.magic == exb.magic and exb.n_tokens > exa.n_tokens and prefix),
    }


# --------------------------------------------------------------------------- #
# Decode + role segmentation (needs the model's tokenizer)                     #
# --------------------------------------------------------------------------- #
def _load_vocab(model_path: str | Path):
    """Load only the tokenizer/vocab from a .gguf (cheap). Requires llama-cpp-python."""
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise RuntimeError(
            "decoding needs llama-cpp-python: pip install llama-cpp-python"
        ) from e
    return Llama(model_path=str(model_path), vocab_only=True, verbose=False)


def decode_tokens(tokens: list[int], model_path: str | Path) -> str:
    """Exact detokenisation of the token ids with the model's own tokenizer."""
    llm = _load_vocab(model_path)
    return llm.detokenize(tokens).decode("utf-8", errors="replace")


def segment_transcript(tokens: list[int], model_path: str | Path) -> list[dict]:
    """
    Produce a role-attributed transcript by splitting the token stream on the
    model's SPECIAL tokens (the chat-template role markers). Each piece is
    detokenised exactly. Role labelling is left generic: the marker piece text
    (e.g. '<|im_start|>user') is attached so the caller can map it per template.
    """
    llm = _load_vocab(model_path)
    n_vocab = llm.n_vocab()

    def is_special(tid: int) -> bool:
        # llama.cpp flags control/special tokens; fall back to piece heuristic.
        try:
            # token type 3 == CONTROL in llama.cpp vocab
            return llm.token_get_attr(tid) != 0 or llm.token_get_text(tid).startswith(b"<|")
        except Exception:
            try:
                return llm.detokenize([tid]).startswith(b"<|")
            except Exception:
                return False

    segments: list[dict] = []
    cur_marker: Optional[str] = None
    cur: list[int] = []

    def flush():
        if cur or cur_marker is not None:
            segments.append({
                "marker": cur_marker,
                "text": llm.detokenize(cur).decode("utf-8", errors="replace") if cur else "",
                "n_tokens": len(cur),
            })

    for tid in tokens:
        if is_special(tid):
            flush()
            cur = []
            try:
                cur_marker = llm.detokenize([tid]).decode("utf-8", errors="replace")
            except Exception:
                cur_marker = f"<special:{tid}>"
        else:
            cur.append(tid)
    flush()
    return segments


def validate_extraction(extraction: SlotExtraction, model_path: str | Path) -> SlotExtraction:
    """
    Confirm the extraction really is a conversation: decode and require that a
    reasonable fraction of the result is printable. Sets .validated and notes.
    """
    try:
        text = decode_tokens(extraction.tokens, model_path)
    except Exception as e:
        extraction.notes.append(f"decode failed: {e}")
        return extraction
    if not text:
        extraction.notes.append("decoded to empty string")
        return extraction
    printable = sum(ch.isprintable() or ch in "\n\t" for ch in text) / len(text)
    extraction.validated = printable > 0.90
    extraction.notes.append(f"decoded {len(text)} chars, {printable:.0%} printable")
    return extraction


# --------------------------------------------------------------------------- #
# Self-test: synthetic round-trip proves the PARSER logic (not the real build) #
# --------------------------------------------------------------------------- #
def _build_synthetic(path: Path, magic: int, version: int,
                     tokens: list[int], kv_blob: bytes = b"\xAB" * 64) -> None:
    """Classic layout: magic, version, count@8, tokens@12."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IiI", magic, version, len(tokens)))
        f.write(struct.pack(f"<{len(tokens)}i", *tokens))
        f.write(kv_blob)


def _build_synthetic_ext(path: Path, version: int, tokens: list[int],
                         kv_blob: bytes = b"\xAB" * 64) -> None:
    """Extended ggsq layout: magic, version, wrap_len@8, -1@12, 1@16, count@20,
    tokens@24, media_count after the ids."""
    with open(path, "wb") as f:
        f.write(struct.pack("<IiI", MAGIC_GGSQ, version, len(tokens) + 4))  # @0,@4,@8
        f.write(struct.pack("<iiI", -1, 1, len(tokens)))                    # @12,@16,@20
        f.write(struct.pack(f"<{len(tokens)}i", *tokens))                   # @24
        f.write(struct.pack("<i", 0))                                       # media_count
        f.write(kv_blob)


def _build_kv_section(n_cells: int, n_layer: int = 2, row: int = 8,
                      cell_ext: bool = False) -> bytes:
    """A structurally real llama_kv_cache section: 1 stream, n_cells cells of seq 0."""
    out = struct.pack("<II", 1, n_cells)
    for pos in range(n_cells):
        out += struct.pack("<iI", pos, 1) + (b"\x00" * CELL_EXT_SIZE if cell_ext else b"") \
               + struct.pack("<i", 0)
    out += struct.pack("<IIII", 0, n_layer, 64, 64)            # v_trans=0, n_layer, n_rot
    for _ in range(2 * n_layer):                                # K rows then V rows
        out += struct.pack("<iQ", 1, row) + b"\xCD" * (n_cells * row)
    return out


def _selftest() -> int:
    import tempfile
    toks = [1, 15043, 29892, 920, 526, 366, 29973, 2]   # arbitrary ids
    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "a.bin"
        b = Path(d) / "b.bin"
        _build_synthetic(a, MAGIC_GGSQ, 2, toks)
        _build_synthetic(b, MAGIC_GGSQ, 2, toks + [31854, 99])   # continuation

        # classic layout
        ex = parse_slot_file(a)
        assert ex.magic == MAGIC_GGSQ and ex.n_tokens == len(toks), ex.summary()
        assert ex.tokens == toks, ex.tokens
        assert ex.tokens_offset == 12, ex.tokens_offset
        assert ex.kv_blob_offset == 12 + len(toks) * 4 and ex.kv_blob_size == 64

        # extended (build-11889-style) layout
        e = Path(d) / "ext.bin"
        _build_synthetic_ext(e, 4, toks)
        exe = parse_slot_file(e)
        assert exe.n_tokens == len(toks), exe.summary()
        assert exe.tokens == toks, exe.tokens
        assert exe.tokens_offset == 24, exe.tokens_offset          # tokens after 3 extra fields
        assert exe.kv_blob_offset == 24 + len(toks) * 4 + 4, exe.kv_blob_offset   # + media_count
        assert exe.kv_blob_size == 64, exe.kv_blob_size

        # differential (now layout-aware, prefix-based)
        diff = differential_locate_tokens(a, b)
        assert diff["token_prefix_confirmed"] is True, diff
        assert diff["layout_confirmed"] is True, diff

        # carving still finds + parses an embedded slot (classic and extended)
        for payload_path in (a, e):
            payload = payload_path.read_bytes()
            blob = b"\x11" * 7 + payload + b"\x22" * 5
            plausible = [h for h in find_state_headers(blob) if h["plausible"]]
            assert plausible and plausible[0]["offset"] == 7, plausible
            carved = parse_slot_buffer(blob, 7, region_end=7 + len(payload))
            assert carved.tokens == toks, (payload_path.name, carved.tokens)

        # exact slot end: real KV structure + draft appendix, standalone and carved
        draft = struct.pack("<II", SLOT_DRAFT_MAGIC, 1) + struct.pack("<Q", 5) + b"draft" \
                + struct.pack("<Q", 0)
        for ext in (False, True):
            k = Path(d) / f"kv{int(ext)}.bin"
            _build_synthetic_ext(k, 4, toks, kv_blob=_build_kv_section(len(toks), cell_ext=ext) + draft)
            exk = parse_slot_file(k)
            assert exk.slot_end == k.stat().st_size, (exk.slot_end, exk.notes)
            assert exk.kv_info["cell_count"] == len(toks) and exk.kv_info["cell_ext"] == ext
            assert exk.kv_info["appendices"][0]["kind"] == "draft_state", exk.kv_info
            payload = k.read_bytes()
            blob = b"\x11" * 7 + payload + b"GGUF" + b"\x22" * 99   # junk after the slot
            carved = parse_slot_buffer(blob, 7)
            assert carved.slot_end == 7 + len(payload), (carved.slot_end, carved.notes)

        # a structure that doesn't parse falls back to region bounding, no crash
        assert exe.slot_end is None and any("not recognised" in n for n in exe.notes)

    print("SELFTEST OK: classic + extended layout parse, token extraction, "
          "KV-blob location, exact slot end, differential, and carving all pass.")
    return 0


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="TokenTrail llama.cpp slot/session extractor")
    ap.add_argument("slotfile", nargs="?", help="path to a slot/session state file")
    ap.add_argument("--model", help="path to the matching .gguf (enables decode)")
    ap.add_argument("--transcript", action="store_true", help="print role-segmented transcript")
    ap.add_argument("--json", metavar="OUT", help="write extraction metadata as JSON")
    ap.add_argument("--loose", action="store_true", help="parse even on unknown magic")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic round-trip test")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"),
                    help="differential-locate the token layout between two slot files")
    ap.add_argument("--tokens-json", action="store_true",
                    help="print ONLY the extracted token-id array as JSON (for piping to a detokenizer)")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if args.tokens_json:
        if not args.slotfile:
            ap.error("--tokens-json needs a slotfile")
        ex = parse_slot_file(args.slotfile, strict_magic=not args.loose)
        print(json.dumps(ex.tokens))
        return 0
    if args.diff:
        a, b = args.diff
        exa = parse_slot_file(a, strict_magic=not args.loose)
        exb = parse_slot_file(b, strict_magic=not args.loose)
        diff = differential_locate_tokens(a, b)
        print(json.dumps({"slotA": exa.summary(), "slotB": exb.summary(),
                          "differential": diff}, indent=2))
        ok = bool(diff.get("layout_confirmed"))
        print("\n>>> FORMAT VALIDATED for this build <<<" if ok else
              "\n>>> NOT confirmed — inspect the differential output above <<<")
        return 0 if ok else 2
    if not args.slotfile:
        ap.error("slotfile is required (or use --selftest / --diff)")

    ex = parse_slot_file(args.slotfile, strict_magic=not args.loose)
    if args.model:
        validate_extraction(ex, args.model)

    print(json.dumps(ex.summary(), indent=2))

    if args.model and args.transcript:
        print("\n--- TRANSCRIPT (role markers shown verbatim) ---")
        for seg in segment_transcript(ex.tokens, args.model):
            label = seg["marker"] or "(preamble)"
            print(f"\n[{label}]\n{seg['text']}")

    if args.json:
        payload = ex.summary()
        payload["tokens"] = ex.tokens            # full ids in the JSON export
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
