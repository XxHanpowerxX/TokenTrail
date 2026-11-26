"""Read the token history of llama.cpp state files, and find their KV blob. Standard library only.

Session files are ggsn (--prompt-cache). Slot files are ggsq (llama-server slot save).

Classic layout, little-endian:
  magic u32 | version u32 | n_tokens u32 | tokens i32[n] | KV blob | server appendices
The appendices are optional: 'SCKP' checkpoints, 'SDFT' draft state.

Builds drift. Check a new build with differential_locate_tokens(), on two slots that differ by
one appended token.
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

MAGIC_GGSN = 0x6767736E  # 'ggsn': session file (llama_state_save_file)
MAGIC_GGSQ = 0x67677371  # 'ggsq': slot file (llama_state_seq_save_file)

MAGIC_NAMES = {
    MAGIC_GGSN: "session (ggsn / --prompt-cache)",
    MAGIC_GGSQ: "sequence-slot (ggsq / server slot-save)",
}

HEADER_FMT = "<III"           # magic u32, version u32, n_token_count u32
HEADER_SIZE = struct.calcsize(HEADER_FMT)   # 12
TOKEN_SIZE = 4                # llama_token == int32_t

MAX_PLAUSIBLE_TOKENS = 4_000_000


class SlotFormatError(Exception):
    """Not a llama.cpp state file."""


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
    token_format: str = ""           # "plain" or "server_tokens_v1"
    slot_end: Optional[int] = None   # exact end offset of the slot structure, when parsed
    kv_info: dict = field(default_factory=dict)   # KV structure walked to find slot_end
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d["tokens"] = f"<{len(self.tokens)} token ids>"
        return d


def sha256_file(path: str | Path, limit: int | None = None) -> str:
    """Return the SHA-256 of a file, or of its first `limit` bytes (the tool's one file hash)."""
    h, left = hashlib.sha256(), limit
    with open(path, "rb") as f:
        while left is None or left > 0:
            block = f.read(1 << 24 if left is None else min(1 << 24, left))
            if not block:
                break
            h.update(block)
            if left is not None:
                left -= len(block)
    return h.hexdigest()


# Extended ggsq (llama.cpp ~b11xxx): the server wraps the tokens as [-1, 1, count, ids..., media_count,
# media...] and @8 is the wrapper's length in words, so the KV blob starts at 12 + 4*@8:
#     magic(4) version(4) wrap_len(4) -1(4) 1(4) n_tokens(4) tokens... media_count(4)
# A negative int32 at +12 (never a token id) means this layout.
MIN_HEADER = 24   # bytes needed to inspect both layouts
WRAPPER_HEADER = 12   # [-1, version, count] before the ids in the extended layout


def _parse_header(buf, base: int, total: int, strict_magic: bool):
    """Return (magic, version, n_tokens, tokens_offset, trailer, notes); trailer is the bytes
    between the tokens and the KV blob (media_count in the extended layout, else 0)."""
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
    notes: list[str] = [] if known else [f"unrecognised magic 0x{magic:08X}; parsed anyway"]

    f8 = struct.unpack_from("<I", buf, base + 8)[0]
    f12 = struct.unpack_from("<i", buf, base + 12)[0]
    if f12 < 0:  # extended layout
        n_tokens = struct.unpack_from("<I", buf, base + 20)[0]
        tokens_offset = base + 24
        notes.append(f"extended slot layout (v{version}): count@+20, tokens@+24")
        if f8 < n_tokens + 4:
            raise SlotFormatError(
                f"wrapper length @+8 is {f8}, smaller than n_tokens+4={n_tokens + 4}; "
                f"not a consistent extended slot header")
        trailer = (f8 - 3 - n_tokens) * TOKEN_SIZE   # media_count (+ any media data)
    else:
        n_tokens = f8
        tokens_offset = base + 12
        trailer = 0

    if n_tokens > MAX_PLAUSIBLE_TOKENS or tokens_offset + n_tokens * TOKEN_SIZE + trailer > total:
        raise SlotFormatError(
            f"implausible n_tokens={n_tokens} for a {total}-byte source; the layout may have "
            f"changed (see the header with `od -A d -t d4 <file> | head`)"
        )
    return magic, version, n_tokens, tokens_offset, trailer, notes


def _unpack_token_block(block: bytes, n_tokens: int, notes: list[str]) -> tuple[list[int], str]:
    """Return (token ids, format) of a stored token block."""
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
    """Return (offset after the cells, has_ext, pos_min, pos_max); tries without, then with, the
    per-cell ext record."""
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
    """Return the end offset and info of the llama_kv_cache section at `off`."""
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
        o += 16  # v_trans, n_layer, n_rot_k, n_rot_v
        o = _kv_rows_end(buf, o, limit, n_layer, cell_count)  # K
        if not v_trans:
            o = _kv_rows_end(buf, o, limit, n_layer, cell_count)  # V
        else:
            for _ in range(n_layer):  # V, transposed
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
    """Return (end offset, info) of the KV section(s) and server appendices at `kv_off`.

    Raises SlotFormatError if the structure does not match.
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
    """Set ex.slot_end and ex.kv_info (slot files only)."""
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


def parse_slot_file(path: str | Path, *, strict_magic: bool = True) -> SlotExtraction:
    """Parse a slot or session file: its token history and where its KV blob is."""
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


def parse_slot_buffer(buf, offset: int = 0, *, source: str = "<buffer>",
                      sha256_hex: str = "", strict_magic: bool = True,
                      region_end: Optional[int] = None) -> SlotExtraction:
    """Parse a slot or session embedded in a buffer (bytes or mmap) at `offset`, for carving.

    region_end (default len(buf)) bounds the KV blob; offsets returned are within buf.
    """
    total = len(buf) if region_end is None else region_end
    if total - offset < MIN_HEADER:
        raise SlotFormatError(f"buffer too small at offset {offset} for a header")

    hdr = bytes(buf[offset:offset + MIN_HEADER])
    magic, version, n_tokens, tokens_off, trailer, notes = _parse_header(hdr, 0, total - offset, strict_magic)
    tokens_off += offset  # relative to hdr
    tokens_nbytes = n_tokens * TOKEN_SIZE

    kv_off = tokens_off + tokens_nbytes + trailer
    block_start = tokens_off - (WRAPPER_HEADER if trailer else 0)
    tokens, token_format = _unpack_token_block(bytes(buf[block_start:kv_off]), n_tokens, notes)
    kv_size = total - kv_off

    ex = SlotExtraction(
        path=source, size=total - offset, sha256=sha256_hex,
        magic=magic, magic_name=MAGIC_NAMES.get(magic, f"unknown(0x{magic:08X})"),
        version=version, n_tokens=n_tokens,
        tokens_offset=tokens_off, kv_blob_offset=kv_off, kv_blob_size=kv_size,
        tokens=tokens, token_format=token_format, notes=notes,
    )
    _apply_slot_end(ex, buf, total)
    if ex.slot_end is not None:
        ex.size = ex.slot_end - offset
    return ex


def find_state_headers(blob: bytes | memoryview) -> list[dict]:
    """Return every ggsn/ggsq magic in a raw blob, with its header fields and whether they are plausible."""
    data = bytes(blob) if isinstance(blob, memoryview) else blob
    hits: list[dict] = []
    for magic in (MAGIC_GGSN, MAGIC_GGSQ):
        sig = struct.pack("<I", magic)
        start = 0
        while True:
            i = data.find(sig, start)
            if i == -1:
                break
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


def differential_locate_tokens(path_a: str | Path, path_b: str | Path) -> dict:
    """Compare two slot files where B continues A: A's tokens must be a prefix of B's."""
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
    """A llama_kv_cache section: 1 stream, n_cells cells of seq 0."""
    out = struct.pack("<II", 1, n_cells)
    for pos in range(n_cells):
        out += struct.pack("<iI", pos, 1) + (b"\x00" * CELL_EXT_SIZE if cell_ext else b"") \
               + struct.pack("<i", 0)
    out += struct.pack("<IIII", 0, n_layer, 64, 64)            # v_trans=0, n_layer, n_rot
    for _ in range(2 * n_layer):                                # K rows then V rows
        out += struct.pack("<iQ", 1, row) + b"\xCD" * (n_cells * row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m tokentrail.extract",
                                 description="Read the token history of a llama.cpp slot or session file.")
    ap.add_argument("slotfile", nargs="?", help="path to a slot/session state file")
    ap.add_argument("--json", metavar="OUT", help="write the header, tokens and KV layout as JSON")
    ap.add_argument("--loose", action="store_true", help="parse even on unknown magic")
    ap.add_argument("--diff", nargs=2, metavar=("A", "B"),
                    help="check the token layout on two slots, where B continues A")
    ap.add_argument("--tokens-json", action="store_true",
                    help="print only the token ids, as JSON")
    args = ap.parse_args()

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
        print("\nlayout confirmed for this build" if ok else
              "\nlayout not confirmed: see the differential output above")
        return 0 if ok else 2
    if not args.slotfile:
        ap.error("slotfile is required (or use --diff)")

    ex = parse_slot_file(args.slotfile, strict_magic=not args.loose)
    print(json.dumps(ex.summary(), indent=2))

    if args.json:
        payload = ex.summary()
        payload["tokens"] = ex.tokens
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"\nwrote {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
