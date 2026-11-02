"""Build layer-0 V/K vocabulary tables with llama.cpp's arithmetic."""

import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "poc", "src"))

from tt_common import Model, rope_neox, sha256_file, unrotate  # noqa: E402

QK_K, QK8_0 = 256, 32


def q8k(x: np.ndarray) -> np.ndarray:
    """Round-trip through Q8_K (256-element blocks)."""
    n, d = x.shape
    b = x.reshape(n, d // QK_K, QK_K)
    i = np.abs(b).argmax(2)[..., None]
    mx = np.take_along_axis(b, i, 2)
    iscale = np.divide(-127.0, mx, out=np.zeros_like(mx), where=mx != 0)
    q = np.minimum(np.rint(iscale * b), 127)
    scale = np.divide(1.0, iscale, out=np.zeros_like(iscale), where=iscale != 0)
    return (q * scale).reshape(n, d).astype(np.float32)


def q8_0(x: np.ndarray) -> np.ndarray:
    """Round-trip through Q8_0 (32-element blocks)."""
    n, d = x.shape
    b = x.reshape(n, d // QK8_0, QK8_0)
    amax = np.abs(b).max(2, keepdims=True)
    s = amax / 127.0
    ids = np.divide(127.0, amax, out=np.zeros_like(amax), where=amax != 0)
    q = np.clip(np.rint(b * ids), -128, 127)
    return (q * s.astype(np.float16).astype(np.float32)).reshape(n, d).astype(np.float32)


def to_f16(x: np.ndarray) -> np.ndarray:
    """Round-trip through float16."""
    return x.astype(np.float16).astype(np.float32)


def rms_norm_engine(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """Apply RMSNorm as ggml's float32 implementation does."""
    sq = (x * x).astype(np.float64).sum(-1, keepdims=True)
    mean = (sq / x.shape[-1]).astype(np.float32)
    scale = np.float32(1.0) / np.sqrt(mean + np.float32(eps))
    return x * scale * w


def to_cache(x: np.ndarray, ggml_type: str, n_rot: int) -> np.ndarray:
    """Return rows x as an F16 or (rotated) Q8_0 cache stores them."""
    if ggml_type == "F16":
        return to_f16(x)
    if ggml_type == "Q8_0":
        return q8_0(unrotate(x, n_rot))
    raise ValueError(f"no engine table for cache type {ggml_type}")


def build(m: Model, chunk: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Compute layer-0 V and pre-RoPE K for every token, before cache quantisation."""
    types = (
        m.tensors[n].tensor_type.name
        for n in ("token_embd.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight")
    )
    if not all(t.endswith("_K") for t in types):
        raise ValueError("the Q8_K activation step only applies to Q4_K/Q5_K/Q6_K weights")
    attn_norm = m.weight("blk.0.attn_norm.weight").reshape(-1)
    # float64 to match ggml's exact integer dot product
    wk = m.weight("blk.0.attn_k.weight").astype(np.float64)
    wv = m.weight("blk.0.attn_v.weight").astype(np.float64)
    k_norm = m.weight("blk.0.attn_k_norm.weight").reshape(-1)
    nkv, hd = m.n_head_kv, m.head_dim
    V, K = np.empty((m.n_vocab, nkv * hd), np.float32), np.empty((m.n_vocab, nkv * hd), np.float32)
    for a in range(0, m.n_vocab, chunk):
        b = min(a + chunk, m.n_vocab)
        h = q8k(
            rms_norm_engine(m.weight("token_embd.weight", slice(a, b)), attn_norm, m.eps)
        ).astype(np.float64)
        V[a:b] = (h @ wv.T).astype(np.float32)
        K[a:b] = rms_norm_engine(
            (h @ wk.T).astype(np.float32).reshape(-1, nkv, hd), k_norm, m.eps
        ).reshape(-1, nkv * hd)
    return V, K


def load(m: Model, cache: str) -> "EngineTables":
    """Load the tables from cache, building them on first use."""
    sha = sha256_file(m.path)
    if os.path.exists(cache):
        z = np.load(cache)
        if json.loads(str(z["meta"]))["model_sha256"] != sha:
            raise ValueError(f"{cache} was built from a different model than {m.path}")
        return EngineTables(m, z["V"], z["K"], sha)
    V, K = build(m)
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    np.savez(cache, V=V, K=K, meta=json.dumps(dict(m.fingerprint(), model_sha256=sha)))
    return EngineTables(m, V, K, sha)


class EngineTables:
    """Float32 V/K tables for one model, with a stored-form table per cache type."""

    def __init__(self, m: Model, V: np.ndarray, K: np.ndarray, model_sha256: str = ""):
        """Wrap tables V and K built from model m."""
        self.m, self.V, self.K, self.model_sha256 = m, V, K, model_sha256
        self._cache = {}

    def for_cache(self, v_type: str, n_rot_v: int) -> "CacheTable":
        """Return the V table in the form a cache of this type stores it."""
        key = (v_type, n_rot_v)
        if key not in self._cache:
            self._cache[key] = CacheTable(to_cache(self.V, v_type, n_rot_v))
        return self._cache[key]

    def predict_k(self, ids: np.ndarray, pos: np.ndarray, k_type: str, n_rot_k: int) -> np.ndarray:
        """Return K for each (token, position) in stored form."""
        nkv, hd = self.m.n_head_kv, self.m.head_dim
        k = rope_neox(self.K[ids].reshape(-1, nkv, hd), pos, hd, self.m.rope_base).reshape(
            len(ids), -1
        )
        return to_cache(k, k_type, n_rot_k)


class CacheTable:
    """Distinct stored V rows, each with the tokens that produce it."""

    def __init__(self, rows: np.ndarray):
        """Deduplicate rows, which are indexed by token id."""
        unique, inverse, counts = np.unique(rows, axis=0, return_inverse=True, return_counts=True)
        self.rows = unique.astype(np.float64)
        self.row_norm2 = (self.rows * self.rows).sum(1)
        self.counts = counts
        self.row_of = inverse.ravel()
        order = np.argsort(self.row_of, kind="stable")
        self.tokens = np.split(order, np.cumsum(counts)[:-1])
        # number duplicate groups by lowest token id
        dup = sorted(int(t[0]) for t in self.tokens if len(t) > 1)
        self.group_of_row = {int(self.row_of[t]): g for g, t in enumerate(dup)}

    @property
    def groups(self) -> list[np.ndarray]:
        """Token ids of each duplicate group, in group order."""
        rows = sorted(self.group_of_row, key=self.group_of_row.get)
        return [self.tokens[r] for r in rows]
