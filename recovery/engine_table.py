"""Build the layer-0 V table with llama.cpp's arithmetic: V = W_v @ Q8_K(h) or Q8_0(h)."""

import json
import os

import numpy as np
from tt_common import Model, sha256_file, unrotate

QK_K, QK8_0 = 256, 32
K_QUANTS = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")  # vec_dot_type Q8_K in ggml-cpu


def load(m: Model, cache: str, model_sha256: str = "") -> "EngineTables":
    """Load the V table from cache, building it on first use; pass the SHA-256 if known."""
    # The exact file only: experiments/mismatched_model measured near matches on a few files,
    # which is evidence, not grounds to accept a different file here.
    sha = model_sha256 or sha256_file(m.path)
    if os.path.exists(cache):
        z = np.load(cache)
        if json.loads(str(z["meta"]))["model_sha256"] != sha:
            raise ValueError(f"{cache} was built from a different model than {m.path}")
        return EngineTables(z["V"], sha)
    V = build(m)
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    np.savez(cache, V=V, meta=json.dumps(dict(m.fingerprint(), model_sha256=sha)))
    return EngineTables(V, sha)


class EngineTables:
    """Float32 V table for one model, with a stored-form table per cache type."""

    def __init__(self, V: np.ndarray, model_sha256: str = ""):
        """Wrap table V of the model with this SHA-256."""
        self.V, self.model_sha256 = V, model_sha256
        self._cache = {}

    def for_cache(self, v_type: str, n_rot_v: int) -> "CacheTable":
        """Return the V table in the form a cache of this type stores it."""
        key = (v_type, n_rot_v)
        if key not in self._cache:
            self._cache[key] = CacheTable(to_cache(self.V, v_type, n_rot_v))
        return self._cache[key]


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
        dup = sorted(
            (r for r, t in enumerate(self.tokens) if len(t) > 1), key=lambda r: self.tokens[r][0]
        )
        self.group_of_row = {r: g for g, r in enumerate(dup)}
        self.groups = [self.tokens[r] for r in dup]


def build(m: Model, chunk: int = 8192) -> np.ndarray:
    """Compute layer-0 V for every token, before cache quantisation.

    ggml-cpu quantises the activation to the weight's vec_dot_type first: Q8_K for K-quants,
    Q8_0 for Q8_0.
    """
    q_act = act_quantiser(m.tensors["blk.0.attn_v.weight"].tensor_type.name)
    attn_norm = m.weight("blk.0.attn_norm.weight").reshape(-1)
    # float64 to match ggml's exact integer dot product
    wv = m.weight("blk.0.attn_v.weight").astype(np.float64)
    V = np.empty((m.n_vocab, m.n_head_kv * m.head_dim), np.float32)
    for a in range(0, m.n_vocab, chunk):
        b = min(a + chunk, m.n_vocab)
        h = q_act(
            rms_norm_engine(m.weight("token_embd.weight", slice(a, b)), attn_norm, m.eps)
        ).astype(np.float64)
        V[a:b] = (h @ wv.T).astype(np.float32)
    return V


def act_quantiser(w_type: str):
    """Return the round trip ggml-cpu applies to the activation before a matmul with w_type."""
    if w_type in K_QUANTS:
        return q8k
    if w_type == "Q8_0":
        return q8_0
    raise ValueError(f"no activation quantiser for {w_type} weights")


def to_cache(x: np.ndarray, ggml_type: str, n_rot: int) -> np.ndarray:
    """Return rows x as an F16 or (rotated) Q8_0 cache stores them."""
    if ggml_type == "F16":
        return to_f16(x)
    if ggml_type == "Q8_0":
        return q8_0(unrotate(x, n_rot))
    raise ValueError(f"no engine table for cache type {ggml_type}")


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
