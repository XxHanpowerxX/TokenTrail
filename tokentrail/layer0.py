"""Read only what each method needs from a slot file, by seeking past the rest.

E1 needs the header and tokens[] (the first few KB). E2 needs the cell positions and layer 0's
V rows (a few percent of the file); every other layer is skipped by its recorded size and never
read. Layout of a llama-server slot file (ggsq v4) in poc/src/parse_state.py.
"""

import struct
from pathlib import Path

from tokentrail import tokens as _tokens

GGSQ = 0x67677371


class _Reader:
    """Little-endian reads from a file, counting the bytes actually read."""

    def __init__(self, f):
        self.f, self.read_bytes = f, 0

    def raw(self, n: int) -> bytes:
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(f"truncated slot: needed {n} bytes at offset {self.f.tell() - len(b)}")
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
    """E1 input: header + tokens[] only. Returns {magic, version, words, format, ids, read_bytes}."""
    with open(path, "rb") as f:
        r = _Reader(f)
        magic, version, n = r.u32(), r.u32(), r.u32()
        words = list(struct.unpack(f"<{n}i", r.raw(4 * n))) if n else []
    tk = _tokens.unpack(words)
    return {"magic": magic, "version": version, "words": words, "format": tk["format"],
            "ids": tk["ids"], "read_bytes": r.read_bytes}


def read_layer0_v(path: str | Path) -> dict:
    """E2 input: cell positions and layer-0 V rows, skipping tokens[] and every other layer.

    Returns a parsed-state dict for recovery.slots.invert_state, plus read_bytes and file_size.
    """
    import numpy as np
    import recovery  # noqa: F401  (puts poc/src on sys.path)
    from parse_state import decode_rows

    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        r = _Reader(f)
        magic, version, n_words = r.u32(), r.u32(), r.u32()
        if magic != GGSQ:
            raise ValueError("E2 reads llama-server slot files (ggsq); this is a session file (ggsn)")
        if version != 4:
            raise ValueError(f"slot format version {version}; E2 is written for version 4")
        r.skip(4 * n_words)  # tokens[]: E2 does not look at it
        streams = []
        for s in range(r.u32()):
            cc = r.u32()
            if cc == 0:
                streams.append({"stream": s, "cell_count": 0})
                continue
            pos = np.empty(cc, np.int64)
            for c in range(cc):
                pos[c] = r.i32()
                r.skip(4 * r.u32())  # seq ids
            v_trans, n_layer, _n_rot_k, n_rot_v = r.u32(), r.u32(), r.u32(), r.u32()
            for _ in range(n_layer):  # K of every layer: skipped
                r.i32()
                r.skip(r.u64() * cc)
            vt = r.i32()
            if not v_trans:
                rows = decode_rows(r.raw(r.u64() * cc), vt, cc)
            else:
                el, ne = r.u32(), r.u32()
                if vt not in (0, 1):
                    raise ValueError("transposed V must be F16/F32")
                dt = np.float16 if vt == 1 else np.float32
                rows = np.frombuffer(r.raw(el * ne * cc), dt).reshape(ne, cc).T.astype(np.float32)
            from gguf import GGMLQuantizationType

            streams.append({"stream": s, "cell_count": cc, "pos": pos, "V": {0: rows},
                            "v_type": GGMLQuantizationType(vt).name, "n_rot_v": n_rot_v,
                            "v_trans": v_trans, "n_layer": n_layer})
            break  # the first stream with cells is the one recovered; the rest is not read
    return {"streams": streams, "tokens": None, "read_bytes": r.read_bytes, "file_size": size}
