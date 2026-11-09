"""Read only what each method needs from a slot file, by seeking past the rest.

E1 needs the header and tokens[] (the first few KB). E2 needs the cell positions and layer 0's
K and V rows (a few percent of the file); every other layer is skipped by its recorded size and
never read. Layout of a llama-server slot file (ggsq v4) in poc/src/parse_state.py.

Both readers keep what is complete in a cut-off file (a damaged or partly carved slot) and say so:
E1 the token words that are there, E2 the cells whose layer-0 V row is complete.
"""

import struct
from pathlib import Path

from tokentrail import tokens as _tokens

GGSQ = 0x67677371


class _Reader:
    """Little-endian reads from a file, counting the bytes actually read."""

    def __init__(self, f, size: int):
        self.f, self.size, self.read_bytes = f, size, 0

    def left(self) -> int:
        return self.size - self.f.tell()

    def raw(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"file ends at byte {self.size:,}; needed {n:,} bytes more")
        self.read_bytes += n
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.raw(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.raw(8))[0]

    def skip(self, n: int) -> None:
        self.f.seek(n, 1)


def read_tokens(path: str | Path) -> dict:
    """E1 input: header + tokens[] only.

    Returns {magic, version, words, format, ids, read_bytes, truncated}.
    """
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f, size)
        magic, version, n = r.u32(), r.u32(), r.u32()
        have = min(n, r.left() // 4)
        words = list(struct.unpack(f"<{have}i", r.raw(4 * have))) if have else []
    tk = _tokens.unpack(words, partial=have < n)
    return {"magic": magic, "version": version, "words": words, "format": tk["format"],
            "ids": tk["ids"], "read_bytes": r.read_bytes, "truncated": have < n,
            "n_words": n, "words_read": have}


def read_layer0(path: str | Path) -> dict:
    """E2 input: cell positions and layer-0 K and V rows, skipping tokens[] and every other layer.

    Returns a parsed-state dict for recovery.slots.invert_state (V in streams[0]["V"][0], K in
    streams[0]["K"][0] or absent), plus read_bytes, file_size, cells_total, cells_read and truncated.
    """
    import numpy as np

    import recovery  # noqa: F401  (puts poc/src on sys.path)
    from gguf import GGMLQuantizationType
    from parse_state import decode_rows

    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f, size)
        magic, version, n_words = r.u32(), r.u32(), r.u32()
        if magic != GGSQ:
            raise ValueError("E2 reads llama-server slot files (ggsq); this is a session file (ggsn)")
        if version != 4:
            raise ValueError(f"slot format version {version}; E2 is written for version 4")
        r.skip(4 * n_words)  # tokens[]: E2 does not look at it
        try:
            n_stream = r.u32()
            for _ in range(n_stream):
                cc = r.u32()
                if cc:
                    break
            else:
                raise ValueError("the slot holds no KV cells")
            pos = np.empty(cc, np.int64)
            for c in range(cc):
                pos[c] = r.i32()
                r.skip(4 * r.u32())  # seq ids
            v_trans, n_layer, n_rot_k, n_rot_v = r.u32(), r.u32(), r.u32(), r.u32()
        except EOFError as e:
            raise ValueError(f"the file is cut before the KV cache starts ({e})") from None

        stream = {"cell_count": cc, "pos": pos, "v_trans": v_trans, "n_layer": n_layer,
                  "n_rot_k": n_rot_k, "n_rot_v": n_rot_v, "K": {}, "V": {}}
        try:
            for il in range(n_layer):  # K: layer 0 read, the rest skipped
                kt, row = r.i32(), r.u64()
                if il == 0:
                    stream["k_type"] = GGMLQuantizationType(kt).name
                    if r.left() >= row * cc:
                        stream["K"][0] = decode_rows(r.raw(row * cc), kt, cc)
                        continue
                r.skip(row * cc)
            vt = r.i32()
        except EOFError as e:
            raise ValueError(f"the file is cut before layer 0's V rows ({e})") from None

        stream["v_type"] = GGMLQuantizationType(vt).name
        if not v_trans:
            row = r.u64()
            keep = min(cc, r.left() // row) if row else 0
            if keep == 0:
                raise ValueError("the file is cut before the first complete layer-0 V row")
            stream["V"][0] = decode_rows(r.raw(row * keep), vt, keep)
        else:
            el, ne = r.u32(), r.u32()
            if vt not in (0, 1):
                raise ValueError("transposed V must be F16/F32")
            if r.left() < el * ne * cc:
                raise ValueError("layer-0 V is stored transposed and cut short: no cell is complete")
            keep = cc
            dt = np.float16 if vt == 1 else np.float32
            stream["V"][0] = np.frombuffer(r.raw(el * ne * cc), dt).reshape(ne, cc).T.astype(np.float32)
    stream["pos"] = pos[:keep]
    stream["cell_count"] = keep
    if 0 in stream["K"]:
        stream["K"][0] = stream["K"][0][:keep]
    return {"streams": [stream], "tokens": None, "read_bytes": r.read_bytes, "file_size": size,
            "cells_total": cc, "cells_read": keep, "truncated": keep < cc}
