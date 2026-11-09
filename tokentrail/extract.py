"""
TokenTrail - llama.cpp slot / session state extraction
=======================================================

Extracts the TOKEN HISTORY (the verbatim-transcript source) and locates the
KV-CACHE blob inside llama.cpp state files, i.e. the artifacts produced by:

  * llama_state_save_file       -> `--prompt-cache <file>` (whole-context session)
  * llama_state_seq_save_file   -> llama-server `POST /slots/{id}?action=save`

On-disk layout (little-endian), confirmed against the llama.cpp state writers.
The HEADER + token block is the stable part this tool relies on; the KV blob
that follows is version-specific and is only *located*, not parsed, here (that
is Tier-C / inversion territory):

    offset 0   : magic         uint32   'ggsn'=0x6767736E (session)
                                         'ggsq'=0x67677371 (sequence/slot)
    offset 4   : version       uint32   (varies by build - informational)
    offset 8   : n_token_count uint32
    offset 12  : tokens        int32 * n_token_count   (llama_token)
    offset 12+4n: KV / state blob ... to EOF

IMPORTANT (forensics): the magic/version numbers above are the documented
constants, but builds drift. Do NOT trust them blindly - run
`differential_locate_tokens()` on two slot files that differ by one appended
token to confirm the count-field offset and token stride for YOUR build, and
always `validate_extraction()` by decoding and checking the result is text.

This module has no hard dependency: parsing the token history needs only the
standard library. Decoding tokens -> text needs the model's tokenizer
(llama-cpp-python, imported lazily) - which a forensic examiner has, since the
co-located .gguf is what establishes provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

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
    n_tokens: int
    tokens_offset: int          # byte offset where the token array begins
    kv_blob_offset: int         # byte offset where the KV/state blob begins
    kv_blob_size: int           # size of the KV/state blob in bytes
    tokens: list[int] = field(default_factory=list)
    validated: bool = False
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
# Core raw parser (no model needed)                                            #
# --------------------------------------------------------------------------- #
def parse_slot_file(path: str | Path, *, strict_magic: bool = True) -> SlotExtraction:
    """
    Parse a llama.cpp slot/session state file and extract its token history,
    plus the location (offset + size) of the KV/state blob.

    strict_magic=True  -> require a known magic ('ggsn'/'ggsq').
    strict_magic=False -> parse anyway (use when carving/odd builds); the
                          validation step is then your safety net.
    """
    path = Path(path)
    size = path.stat().st_size
    if size < HEADER_SIZE:
        raise SlotFormatError(f"file too small ({size} bytes) to be a state file")

    with open(path, "rb") as f:
        header = f.read(HEADER_SIZE)
        magic, version, n_tokens = struct.unpack(HEADER_FMT, header)

        known = magic in MAGIC_NAMES
        if strict_magic and not known:
            raise SlotFormatError(
                f"unknown magic 0x{magic:08X} (expected ggsn 0x{MAGIC_GGSN:08X} "
                f"or ggsq 0x{MAGIC_GGSQ:08X}). If this is a valid file from a "
                f"different build, re-run with strict_magic=False and validate."
            )

        notes: list[str] = []
        if not known:
            notes.append(f"unrecognised magic 0x{magic:08X}; parsed on a best-effort basis")

        tokens_offset = HEADER_SIZE
        tokens_nbytes = n_tokens * TOKEN_SIZE

        # Guard against a bogus count (corruption / wrong offset / wrong build).
        if n_tokens > MAX_PLAUSIBLE_TOKENS or tokens_offset + tokens_nbytes > size:
            raise SlotFormatError(
                f"implausible n_tokens={n_tokens} for a {size}-byte file; the "
                f"count-field offset is likely wrong for this build - confirm "
                f"with differential_locate_tokens()."
            )

        raw = f.read(tokens_nbytes)

    tokens = list(struct.unpack(f"<{n_tokens}i", raw)) if n_tokens else []

    kv_blob_offset = tokens_offset + tokens_nbytes
    kv_blob_size = size - kv_blob_offset

    return SlotExtraction(
        path=str(path),
        size=size,
        sha256=sha256_file(path),
        magic=magic,
        magic_name=MAGIC_NAMES.get(magic, f"unknown(0x{magic:08X})"),
        version=version,
        n_tokens=n_tokens,
        tokens_offset=tokens_offset,
        kv_blob_offset=kv_blob_offset,
        kv_blob_size=kv_blob_size,
        tokens=tokens,
        notes=notes,
    )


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
    if total - offset < HEADER_SIZE:
        raise SlotFormatError(f"buffer too small at offset {offset} for a header")

    magic, version, n_tokens = struct.unpack(HEADER_FMT, bytes(buf[offset:offset + HEADER_SIZE]))
    known = magic in MAGIC_NAMES
    if strict_magic and not known:
        raise SlotFormatError(f"unknown magic 0x{magic:08X} at offset {offset}")

    notes: list[str] = [] if known else [f"unrecognised magic 0x{magic:08X} at offset {offset}"]
    tokens_off = offset + HEADER_SIZE
    tokens_nbytes = n_tokens * TOKEN_SIZE
    if n_tokens > MAX_PLAUSIBLE_TOKENS or tokens_off + tokens_nbytes > total:
        raise SlotFormatError(f"implausible n_tokens={n_tokens} at offset {offset}")

    raw = bytes(buf[tokens_off:tokens_off + tokens_nbytes])
    tokens = list(struct.unpack(f"<{n_tokens}i", raw)) if n_tokens else []
    kv_off = tokens_off + tokens_nbytes
    kv_size = total - kv_off  # candidate KV extent, bounded by region_end

    return SlotExtraction(
        path=source, size=total - offset, sha256=sha256_hex,
        magic=magic, magic_name=MAGIC_NAMES.get(magic, f"unknown(0x{magic:08X})"),
        version=version, n_tokens=n_tokens,
        tokens_offset=tokens_off, kv_blob_offset=kv_off, kv_blob_size=kv_size,
        tokens=tokens, notes=notes,
    )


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
            # peek version + count if present
            if i + HEADER_SIZE <= len(data):
                _m, ver, n = struct.unpack(HEADER_FMT, data[i:i + HEADER_SIZE])
                plausible = 0 <= n <= MAX_PLAUSIBLE_TOKENS and (
                    i + HEADER_SIZE + n * TOKEN_SIZE <= len(data)
                )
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
    Week-1 robustness check. Save two slot files from the SAME build where B is
    A plus exactly ONE more appended token (e.g. same prompt, one extra word).
    The first byte that differs marks where the appended token lives, and the
    count field should differ by 1. This confirms the header/token offset and
    stride without trusting the hard-coded constants.
    """
    a = Path(path_a).read_bytes()
    b = Path(path_b).read_bytes()

    first_diff = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))

    out = {"first_diff_offset": first_diff, "len_a": len(a), "len_b": len(b),
           "size_delta": len(b) - len(a)}
    if len(a) >= HEADER_SIZE and len(b) >= HEADER_SIZE:
        ma, va, na = struct.unpack(HEADER_FMT, a[:HEADER_SIZE])
        mb, vb, nb = struct.unpack(HEADER_FMT, b[:HEADER_SIZE])

        # Appending a token increments the count field (at offset 8) AND adds a
        # token at the end of the token block, so the FIRST differing byte is
        # normally the count field - that alone confirms the count offset/type.
        # The real layout proof is that A's token block is a byte-for-byte
        # prefix of B's token block (same prompt prefix), which pins the token
        # array to [HEADER_SIZE, HEADER_SIZE + n*4) as contiguous int32.
        prefix_end = HEADER_SIZE + na * TOKEN_SIZE
        token_prefix_confirmed = (
            len(a) >= prefix_end and len(b) >= prefix_end and
            a[HEADER_SIZE:prefix_end] == b[HEADER_SIZE:prefix_end]
        )
        appended_token = None
        if nb == na + 1 and len(b) >= prefix_end + TOKEN_SIZE:
            appended_token = struct.unpack_from("<i", b, prefix_end)[0]

        # layout_confirmed: the general proof that works for ANY positive append
        # (same magic, A's tokens are a byte-prefix of B's, and B has more).
        # count_field_confirmed: the stricter single-token-append proof, only
        # meaningful when B was built as exactly A + 1 token.
        layout_confirmed = (ma == mb) and token_prefix_confirmed and (nb > na)
        out.update({
            "count_a": na, "count_b": nb, "count_delta": nb - na,
            "magic_match": ma == mb, "version_a": va, "version_b": vb,
            "count_field_offset": 8,
            "tokens_start_offset": HEADER_SIZE,
            "token_prefix_confirmed": token_prefix_confirmed,
            "layout_confirmed": layout_confirmed,
            "count_field_confirmed": (nb - na == 1 and first_diff == 8),
            "appended_token_id": appended_token,
        })
    return out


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
    with open(path, "wb") as f:
        f.write(struct.pack(HEADER_FMT, magic, version, len(tokens)))
        f.write(struct.pack(f"<{len(tokens)}i", *tokens))
        f.write(kv_blob)


def _selftest() -> int:
    import tempfile, os
    toks = [1, 15043, 29892, 920, 526, 366, 29973, 2]   # arbitrary ids
    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "a.bin"
        b = Path(d) / "b.bin"
        _build_synthetic(a, MAGIC_GGSQ, 2, toks)
        _build_synthetic(b, MAGIC_GGSQ, 2, toks + [31854])   # one extra token

        ex = parse_slot_file(a)
        assert ex.magic == MAGIC_GGSQ, ex.magic
        assert ex.n_tokens == len(toks), ex.n_tokens
        assert ex.tokens == toks, ex.tokens
        assert ex.kv_blob_offset == HEADER_SIZE + len(toks) * TOKEN_SIZE
        assert ex.kv_blob_size == 64, ex.kv_blob_size

        diff = differential_locate_tokens(a, b)
        assert diff["count_delta"] == 1, diff
        assert diff["count_field_confirmed"] is True, diff
        assert diff["token_prefix_confirmed"] is True, diff
        assert diff["appended_token_id"] == 31854, diff

        hits = find_state_headers(b.read_bytes())
        assert any(h["offset"] == 0 and h["plausible"] for h in hits), hits

        # parse_slot_buffer: embed a real-format slot inside a larger blob
        pre = b"\x11" * 7
        payload = a.read_bytes()                       # header + tokens + kv
        blob = pre + payload + b"\x22" * 5
        plausible = [h for h in find_state_headers(blob) if h["plausible"]]
        assert plausible and plausible[0]["offset"] == len(pre), plausible
        carved = parse_slot_buffer(blob, plausible[0]["offset"],
                                   region_end=len(pre) + len(payload))
        assert carved.tokens == toks, carved.tokens

    print("SELFTEST OK: header parse, token extraction, KV-blob location, "
          "differential offset, header carving, and buffer carve all pass.")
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
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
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
