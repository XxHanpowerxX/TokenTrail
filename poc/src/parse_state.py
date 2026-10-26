"""Parse a llama.cpp per-sequence state file (llama-server slot save, magic 'ggsq').

Layout, checked against llama.cpp b11793 (commit 824eaecf4):
  src/llama-context.cpp  state_seq_save_file
  src/llama-kv-cache.cpp state_write / state_write_meta / state_write_data
  tools/server/server-common.cpp server_tokens::serialize
  tools/server/server-context.cpp save_slot_checkpoints

  u32 magic 0x67677371 | u32 version (4) | u32 n_token | i32 tokens[n_token]
     llama-server does not store plain token ids here: tokens[] is a packed
     server_tokens blob (padded to 4 bytes):
       i32 -1 (LLAMA_TOKEN_NULL marker) | u32 version (1) | u32 n | i32 ids[n]
       | u32 n_media | u32 media_start[n_media] | n_media x {u32 len, bytes}
     A list whose first entry is not -1 is a plain token list (older servers,
     or llama_state_seq_save_file called directly).
  u32 n_stream
  per stream: u32 cell_count            (empty streams stop here)
     cell_count x { i32 pos | u32 n_seq_id | [cell ext: i32 x, i32 y, i32 tok] | i32 seq_id[n_seq_id] }
        cell ext is only present when has_cell_ext(): M-RoPE (n_pos_per_embd > 1)
        or PLE n-gram models. Never for Qwen3.
     u32 v_trans | u32 n_layer | u32 n_rot_k | u32 n_rot_v
     n_layer x { i32 k_type | u64 k_row_bytes | k_row_bytes*cell_count }
     if !v_trans: n_layer x { i32 v_type | u64 v_row_bytes | v_row_bytes*cell_count }
     else       : n_layer x { i32 v_type | u32 el_size | u32 n_embd_v_gqa | n_embd_v_gqa x cell_count x el_size }
  optional appendix (llama-server context checkpoints, used for SWA/recurrent models):
     u32 'SCKP' 0x504b4353 | u32 version | u32 count | ...
"""
import json
import struct
import sys
import hashlib
import mmap
import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

GGSQ = 0x67677371
SCKP = 0x504b4353
LLAMA_TOKEN_NULL = -1


class R:
    def __init__(self, b):
        self.b, self.o = b, 0

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]; self.o += 4; return v

    def i32(self):
        v = struct.unpack_from("<i", self.b, self.o)[0]; self.o += 4; return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.o)[0]; self.o += 8; return v

    def raw(self, n):
        if self.o + n > len(self.b):
            raise ValueError(f"truncated file: need {n} bytes at offset {self.o}, have {len(self.b) - self.o}")
        v = self.b[self.o:self.o + n]; self.o += n; return v


def unpack_server_tokens(words: np.ndarray) -> dict:
    """Decode llama-server's packed server_tokens blob (see module docstring)."""
    if len(words) == 0 or int(words[0]) != LLAMA_TOKEN_NULL:
        return {"format": "plain", "ids": words.astype(np.int64), "media": []}
    w = words.view(np.uint32)
    ver, n = int(w[1]), int(w[2])
    if ver != 1:
        raise ValueError(f"unsupported server_tokens version {ver}")
    ids = words[3:3 + n].astype(np.int64)
    o = 3 + n
    n_media = int(w[o]); o += 1
    media = [int(x) for x in w[o:o + n_media]]
    return {"format": f"server_tokens_v{ver}", "ids": ids, "media": media}


def decode_rows(data, ggml_type: int, n_rows: int) -> np.ndarray:
    """Turn raw cache rows into float32 (n_rows, n_embd_gqa)."""
    t = GGMLQuantizationType(ggml_type)
    if t == GGMLQuantizationType.F16:
        return np.frombuffer(data, np.float16).reshape(n_rows, -1).astype(np.float32)
    if t == GGMLQuantizationType.F32:
        return np.frombuffer(data, np.float32).reshape(n_rows, -1).copy()
    raw = np.frombuffer(data, np.uint8).reshape(n_rows, -1)
    return dequantize(raw, t).reshape(n_rows, -1).astype(np.float32)


def parse(path, want_layers=(0,), cell_ext=False):
    with open(path, "rb") as f:
        b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    r = R(b)
    out = {"file": path, "sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}
    magic, ver = r.u32(), r.u32()
    if magic != GGSQ:
        raise ValueError(f"not a ggsq state file (magic {magic:#x})")
    if ver != 4:
        raise ValueError(f"state version {ver}, parser written for 4")
    out["version"] = ver
    n_tok = r.u32()
    words = np.frombuffer(r.raw(4 * n_tok), np.int32)
    tk = unpack_server_tokens(words)
    out["token_format"], out["tokens"], out["media"] = tk["format"], tk["ids"], tk["media"]
    out["n_token_words"] = n_tok
    n_stream = r.u32()
    out["n_stream"] = n_stream
    streams = []
    for s in range(n_stream):
        cc = r.u32()
        if cc == 0:
            streams.append(dict(stream=s, cell_count=0))
            continue
        pos, seqs, ext = np.empty(cc, np.int64), [], []
        for c in range(cc):
            pos[c] = r.i32()
            ns = r.u32()
            if cell_ext:
                ext.append((r.i32(), r.i32(), r.i32()))
            seqs.append([r.i32() for _ in range(ns)])
        v_trans, n_layer, n_rot_k, n_rot_v = r.u32(), r.u32(), r.u32(), r.u32()
        K, V, k_type, v_type = {}, {}, {}, {}
        for il in range(n_layer):
            kt, row = r.i32(), r.u64()
            data = r.raw(row * cc)
            k_type[il] = GGMLQuantizationType(kt).name
            if il in want_layers:
                K[il] = decode_rows(data, kt, cc)
        for il in range(n_layer):
            vt = r.i32()
            v_type[il] = GGMLQuantizationType(vt).name
            if not v_trans:
                row = r.u64()
                data = r.raw(row * cc)
                if il in want_layers:
                    V[il] = decode_rows(data, vt, cc)
            else:
                el, ne = r.u32(), r.u32()
                data = r.raw(el * ne * cc)
                if il in want_layers:
                    if vt not in (0, 1):
                        raise ValueError("transposed V must be F16/F32")
                    dt = np.float16 if vt == 1 else np.float32
                    V[il] = np.frombuffer(data, dt).reshape(ne, cc).T.astype(np.float32)
        streams.append(dict(stream=s, cell_count=cc, pos=pos, seq=seqs, ext=ext, v_trans=v_trans,
                            n_layer=n_layer, n_rot_k=n_rot_k, n_rot_v=n_rot_v,
                            k_type=k_type.get(0), v_type=v_type.get(0), K=K, V=V))
    out["streams"] = streams
    out["kv_end_offset"] = r.o
    trailing = len(b) - r.o
    out["trailing_bytes"] = trailing
    out["appendix"] = None
    if trailing >= 12:
        m, v, cnt = struct.unpack_from("<III", b, r.o)
        out["appendix"] = {"magic": hex(m), "is_sckp": m == SCKP, "version": v, "count": cnt}
    return out


def summary(st) -> dict:
    s = next(x for x in st["streams"] if x["cell_count"])
    return {
        "file": st["file"], "sha256": st["sha256"], "size": st["size"], "version": st["version"],
        "token_format": st["token_format"], "n_tokens": int(len(st["tokens"])), "n_media": len(st["media"]),
        "n_stream": st["n_stream"], "cell_count": s["cell_count"],
        "pos_min": int(s["pos"].min()), "pos_max": int(s["pos"].max()),
        "pos_contiguous": bool((np.diff(s["pos"]) == 1).all()),
        "v_trans": s["v_trans"], "n_layer": s["n_layer"], "n_rot_k": s["n_rot_k"], "n_rot_v": s["n_rot_v"],
        "k_type": s["k_type"], "v_type": s["v_type"],
        "trailing_bytes": st["trailing_bytes"], "appendix": st["appendix"],
    }


if __name__ == "__main__":
    print(json.dumps(summary(parse(sys.argv[1])), indent=1))
