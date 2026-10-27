"""TokenTrail PoC - shared helpers.

Model-side knowledge needed to turn layer-0 KV-cache rows back into tokens
for Qwen3-family GGUF models (llama.cpp / Ollama / LM Studio).

Layer-0 K/V depend ONLY on (token, position)  (llama.cpp src/models/qwen3.cpp):
    h   = RMSNorm(tok_embd[t]) * attn_norm
    v   = W_v h                                   -> stored in cache_v_l0 (no RoPE)
    k   = RoPE_neox( RMSNorm_head(W_k h) * k_norm, pos )  -> stored in cache_k_l0
So a table over the whole vocabulary inverts the cache by nearest-neighbour lookup.
If the cache is quantised, llama.cpp first applies an orthonormal Walsh-Hadamard
rotation per n_rot block (src/llama-kv-cache.cpp ggml_gen_hadamard); H is symmetric
and H @ H = I, so applying it again undoes it.
"""
from __future__ import annotations

import hashlib
import json
import os
import numpy as np
import gguf
from gguf.quants import dequantize


def sha256_file(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- GGUF
class Model:
    def __init__(self, path: str):
        self.path = path
        self.r = gguf.GGUFReader(path)  # memory-mapped, read-only
        self.kv = {f.name: f for f in self.r.fields.values()}
        arch = self._s("general.architecture")
        if arch != "qwen3":
            raise ValueError(f"layer-0 maths in this PoC is for qwen3, got {arch}")
        self.arch = arch
        self.n_layer = self._i(f"{arch}.block_count")
        self.n_embd = self._i(f"{arch}.embedding_length")
        self.n_head = self._i(f"{arch}.attention.head_count")
        self.n_head_kv = self._i(f"{arch}.attention.head_count_kv")
        self.head_dim = self._i(f"{arch}.attention.key_length", self.n_embd // self.n_head)
        self.eps = self._f(f"{arch}.attention.layer_norm_rms_epsilon")
        self.rope_base = self._f(f"{arch}.rope.freq_base", 10000.0)
        if any(k.startswith(f"{arch}.rope.scaling") for k in self.kv):
            raise NotImplementedError("RoPE scaling (YaRN etc.) not handled in this PoC")
        self.tensors = {t.name: t for t in self.r.tensors}
        toks = self.kv["tokenizer.ggml.tokens"]
        self.vocab = [bytes(toks.parts[i]).decode("utf-8") for i in toks.data]
        tt = self.kv.get("tokenizer.ggml.token_type")
        self.token_type = [int(tt.parts[i][0]) for i in tt.data] if tt else None
        self.n_vocab = len(self.vocab)
        self.tok_id = {s: i for i, s in enumerate(self.vocab)}

    def _field(self, k):
        return self.kv[k] if k in self.kv else None

    def _s(self, k):
        f = self.kv[k]
        return bytes(f.parts[f.data[0]]).decode()

    def _i(self, k, d=None):
        f = self._field(k)
        return int(f.parts[f.data[0]][0]) if f else d

    def _f(self, k, d=None):
        f = self._field(k)
        return float(f.parts[f.data[0]][0]) if f else d

    def weight(self, name: str, rows: slice | None = None) -> np.ndarray:
        """Dequantize a tensor to float32, shape (ne1, ne0) i.e. numpy row-major.

        GGUFReader exposes a 2-D quantised tensor as uint8 of shape (ne1, bytes_per_row)
        (gguf-py quant_shape_to_byte_shape), and a float tensor as (ne1, ne0). Either way
        axis 0 is the row (e.g. one vocabulary entry of token_embd), so slicing axis 0
        selects whole rows, each starting on a block boundary.
        """
        t = self.tensors[name]
        ne = [int(x) for x in t.shape]  # ggml order: ne0 (fastest), ne1, ...
        data = t.data
        if rows is not None:
            if data.ndim != 2:
                raise ValueError(f"row slicing needs a 2-D tensor, {name} is {data.shape}")
            data = data[rows]
        w = dequantize(data, t.tensor_type)
        return w.reshape(-1, ne[0]).astype(np.float32)

    def fingerprint(self) -> dict:
        return {
            "file": os.path.basename(self.path),
            "architecture": self.arch,
            "name": self._s("general.name") if "general.name" in self.kv else None,
            "n_layer": self.n_layer, "n_embd": self.n_embd, "n_head": self.n_head,
            "n_head_kv": self.n_head_kv, "head_dim": self.head_dim,
            "n_vocab": self.n_vocab, "rope_base": self.rope_base, "eps": self.eps,
            "tok_embd_type": self.tensors["token_embd.weight"].tensor_type.name,
            "attn_k0_type": self.tensors["blk.0.attn_k.weight"].tensor_type.name,
            "attn_v0_type": self.tensors["blk.0.attn_v.weight"].tensor_type.name,
        }


# ------------------------------------------------------------------ tokenizer
def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _bytes_to_unicode()

# llama.cpp token types (gguf TokenType)
TT_NORMAL, TT_UNKNOWN, TT_CONTROL, TT_USER_DEFINED, TT_UNUSED, TT_BYTE = 1, 2, 3, 4, 5, 6


def token_bytes(model: Model, i: int, show_special=True) -> bytes:
    """Bytes for one token, following llama_vocab::token_to_piece for gpt2-style vocabularies:
    CONTROL/UNKNOWN text only when show_special; USER_DEFINED (<think>, <tool_call>) always
    verbatim; NORMAL tokens through the byte-level BPE unicode->byte map."""
    if i < 0 or i >= model.n_vocab:
        return f"<?{i}>".encode()
    s = model.vocab[i]
    t = model.token_type[i] if model.token_type is not None else TT_NORMAL
    if t in (TT_CONTROL, TT_UNKNOWN):
        return s.encode() if show_special else b""
    if t in (TT_USER_DEFINED, TT_UNUSED):
        return s.encode()
    try:
        return bytes(_U2B[c] for c in s)
    except KeyError:
        return s.encode()


def detok(model: Model, ids, show_special=True) -> str:
    """Byte-level BPE detokenizer (GPT-2 / Qwen style), offline - no engine needed."""
    out = bytearray()
    for i in ids:
        out += token_bytes(model, int(i), show_special)
    return out.decode("utf-8", errors="replace")


def split_chatml(model: Model, ids) -> list[dict]:
    """Split a token stream into role-attributed turns using Qwen ChatML control tokens
    <|im_start|>ROLE\\n ... <|im_end|>. Returns [{role, text, start, end, closed}] where
    start/end index into ids. Tokens outside any turn (before the first <|im_start|>, or between
    <|im_end|> and the next <|im_start|>) become a role-None entry at their real position, unless
    they are only whitespace - the template's "\\n" separator between turns is not a turn."""
    im_start, im_end = model.tok_id["<|im_start|>"], model.tok_id["<|im_end|>"]
    turns, cur, i = [], None, 0
    ids = [int(x) for x in ids]
    gap, gap_start = [], 0

    def flush_gap():
        text = detok(model, gap)
        if text.strip():
            turns.append({"role": None, "body": gap[:], "lead": "", "start": gap_start,
                          "end": gap_start + len(gap), "closed": False})
        gap.clear()

    while i < len(ids):
        t = ids[i]
        if t == im_start:
            if cur is not None:  # unterminated turn
                cur["end"], cur["closed"] = i, False
                turns.append(cur)
            flush_gap()
            # role header runs up to the first newline
            j = i + 1
            hdr = bytearray()
            while j < len(ids) and b"\n" not in hdr:
                hdr += token_bytes(model, ids[j])
                j += 1
            role, _, rest = bytes(hdr).decode("utf-8", "replace").partition("\n")
            cur = {"role": role.strip(), "body": [], "lead": rest, "start": i}
            i = j
            continue
        if t == im_end and cur is not None:
            cur["end"], cur["closed"] = i + 1, True
            turns.append(cur)
            cur = None
            gap_start = i + 1
        elif cur is not None:
            cur["body"].append(t)
        else:
            gap.append(t)
        i += 1
    if cur is not None:
        cur["end"], cur["closed"] = len(ids), False
        turns.append(cur)
    flush_gap()
    return [{"role": c["role"], "text": c["lead"] + detok(model, c["body"]),
             "start": c["start"], "end": c["end"], "closed": c["closed"]} for c in turns]


def strip_think(text: str) -> tuple[str, str | None]:
    """Separate a leading <think>...</think> block from an assistant turn."""
    s = text.lstrip("\n")
    if s.startswith("<think>"):
        body, sep, rest = s[len("<think>"):].partition("</think>")
        if sep:
            return rest.lstrip("\n"), body.strip("\n")
        return "", body.strip("\n")
    return text, None


# ---------------------------------------------------------------- layer-0 math
def rms_norm(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope_neox(k: np.ndarray, pos: np.ndarray, head_dim: int, base: float) -> np.ndarray:
    """k: (N, n_head_kv, head_dim) unrotated; pos: (N,). NEOX pairs (i, i+d/2),
    theta_i = pos * base^(-2i/d) (ggml rope, n_dims = head_dim, freq_scale = 1)."""
    half = head_dim // 2
    inv = base ** (-np.arange(half, dtype=np.float64) * 2.0 / head_dim)
    ang = pos.astype(np.float64)[:, None] * inv[None, :]  # (N, half)
    c, s = np.cos(ang)[:, None, :].astype(np.float32), np.sin(ang)[:, None, :].astype(np.float32)
    x0, x1 = k[..., :half], k[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def hadamard(n: int) -> np.ndarray:
    """Orthonormal Sylvester Walsh-Hadamard matrix, identical to llama.cpp ggml_gen_hadamard."""
    h = np.array([[1.0]], np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(n)).astype(np.float32)


def unrotate(x: np.ndarray, n_rot: int) -> np.ndarray:
    """Undo llama.cpp's KV-cache Hadamard rotation on rows of x (N, D), D % n_rot == 0."""
    if not n_rot:
        return x
    n, d = x.shape
    H = hadamard(n_rot)
    return (x.reshape(n, d // n_rot, n_rot).astype(np.float32) @ H).reshape(n, d)


def build_tables(model: Model, out_path: str, chunk: int = 8192):
    """Precompute layer-0 V and un-rotated K for every vocabulary token (float16)."""
    attn_norm = model.weight("blk.0.attn_norm.weight").reshape(-1)
    wk = model.weight("blk.0.attn_k.weight")  # (n_kv*hd, n_embd)
    wv = model.weight("blk.0.attn_v.weight")
    k_norm = model.weight("blk.0.attn_k_norm.weight").reshape(-1)
    nkv, hd = model.n_head_kv, model.head_dim
    V = np.zeros((model.n_vocab, nkv * hd), np.float16)
    K = np.zeros((model.n_vocab, nkv * hd), np.float16)
    for a in range(0, model.n_vocab, chunk):
        b = min(a + chunk, model.n_vocab)
        e = model.weight("token_embd.weight", slice(a, b))
        h = rms_norm(e, attn_norm, model.eps)
        V[a:b] = (h @ wv.T).astype(np.float16)
        k = (h @ wk.T).reshape(-1, nkv, hd)
        k = rms_norm(k, k_norm, model.eps)
        K[a:b] = k.reshape(-1, nkv * hd).astype(np.float16)
    meta = dict(model.fingerprint(), model_sha256=sha256_file(model.path))
    np.savez(out_path, V=V, K=K, meta=json.dumps(meta))
    return V, K


class Inverter:
    """Nearest-neighbour inversion of layer-0 KV rows."""

    def __init__(self, tables_path: str, model: Model):
        z = np.load(tables_path)
        self.meta = json.loads(str(z["meta"]))
        self.V = z["V"].astype(np.float32)
        self.K = z["K"].astype(np.float32)
        self.m = model
        self.Vn = (self.V * self.V).sum(1)

    def invert_v(self, v_rows: np.ndarray, batch: int = 256, topk: int = 1):
        """Return (token_ids, rel_err, margin, cand). rel_err = ||v - V[t]|| / ||v||,
        margin = dist(2nd best) / dist(best); cand = (N, topk) best candidates in order."""
        v_rows = v_rows.astype(np.float32)
        k = max(2, topk)
        n = len(v_rows)
        ids = np.empty(n, np.int64)
        err = np.empty(n, np.float32)
        margin = np.empty(n, np.float32)
        cand = np.empty((n, k), np.int64)
        for a in range(0, n, batch):
            x = v_rows[a:a + batch]
            d = self.Vn[None, :] - 2.0 * (x @ self.V.T)  # ||x||^2 omitted (constant per row)
            top = np.argpartition(d, k, axis=1)[:, :k]
            dd = np.take_along_axis(d, top, 1)
            o = np.argsort(dd, 1)
            top, dd = np.take_along_axis(top, o, 1), np.take_along_axis(dd, o, 1)
            xn = (x * x).sum(1)
            d1 = np.sqrt(np.maximum(dd[:, 0] + xn, 0))
            d2 = np.sqrt(np.maximum(dd[:, 1] + xn, 0))
            ids[a:a + batch] = top[:, 0]
            cand[a:a + batch] = top
            err[a:a + batch] = d1 / np.sqrt(xn + 1e-12)
            margin[a:a + batch] = d2 / np.maximum(d1, 1e-12)
        return ids, err, margin, cand[:, :topk]

    def k_err(self, ids: np.ndarray, k_rows: np.ndarray, pos: np.ndarray):
        """Recompute K for (token, pos) and compare with the cached key. Returns rel_err per cell."""
        nkv, hd = self.m.n_head_kv, self.m.head_dim
        k_pred = rope_neox(self.K[ids].reshape(-1, nkv, hd), pos, hd, self.m.rope_base).reshape(len(ids), -1)
        k_obs = k_rows.astype(np.float32)
        return np.linalg.norm(k_obs - k_pred, axis=1) / (np.linalg.norm(k_obs, axis=1) + 1e-12)

    verify_k = k_err

    def invert_k_posfree(self, k_rows: np.ndarray, batch: int = 256):
        """Position-free inversion from K only: RoPE preserves the norm of each rotated pair."""
        nkv, hd = self.m.n_head_kv, self.m.head_dim
        half = hd // 2

        def pairnorm(x):
            x = x.reshape(len(x), nkv, hd).astype(np.float32)
            return np.sqrt(x[..., :half] ** 2 + x[..., half:] ** 2).reshape(len(x), -1)

        if not hasattr(self, "_Kp"):
            self._Kp = pairnorm(self.K)
            self._Kpn = (self._Kp ** 2).sum(1)
        P = pairnorm(k_rows)
        ids = np.empty(len(P), np.int64)
        for a in range(0, len(P), batch):
            x = P[a:a + batch]
            ids[a:a + batch] = np.argmin(self._Kpn[None, :] - 2.0 * (x @ self._Kp.T), 1)
        return ids
