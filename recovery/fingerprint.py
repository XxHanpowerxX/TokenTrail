"""Find the model file that made a slot: its shape must fit, then layer-0 K and V must match.

Method, thresholds and policy: recovery/README.md, "Model file check".
"""

import os

import gguf
import numpy as np
from parse_state import parse
from tt_common import Model, sha256_file

from recovery import REPO
from recovery.engine_table import act_quantiser, load, rms_norm_engine, to_cache
from recovery.verdicts import NOISE_REL, nearest_tokens

EXACT, SAME_MODEL, NO_MATCH = LABELS = ("exact_file", "same_model", "no_match")  # best first
SAME_MODEL_MAX = 0.10  # median gap; the largest same-model median measured is 7.0% (Q2_K)
NEAREST_SAMPLE = 512  # cells matched by nearest V row when tokens[] is not used
TABLES_DIR = os.path.join(REPO, "work", "engine_tables")


class NoModelMatch(Exception):
    """No candidate file may be used for this slot."""


def fingerprint(
    slot_path: str, model_paths: list[str], use_tokens: bool = True, tables_dir: str = TABLES_DIR
) -> dict:
    """Compare a slot file with each model file. Return the slot's shape and the files, best first.

    With use_tokens False, tokens[] is ignored (it may be edited) and each cell's token is its
    nearest V row, which builds and caches each fitting file's V table.
    """
    st = parse(slot_path, want_layers=(0,))
    s = next(x for x in st["streams"] if x["cell_count"])
    tokens = st["tokens"] if use_tokens else st["tokens"][:0]
    known = tokens[tokens >= 0]
    slot = {
        "n_layer": s["n_layer"],
        "k_width": s["K"][0].shape[1],
        "v_width": s["V"][0].shape[1],
        "k_type": s["k_type"],
        "v_type": s["v_type"],
        "cells": s["cell_count"],
        "max_token": int(known.max()) if len(known) else -1,
    }
    out = []
    for path in model_paths:
        c = {"path": path, "label": NO_MATCH, "reason": ""}
        try:  # a non-qwen3 file, another cache type or a half-downloaded file is no_match
            c["reason"] = "; ".join(shape_mismatch(slot, model_shape(gguf.GGUFReader(path))))
            if not c["reason"]:
                v, k, c["tokens_from"] = layer0_gaps(Model(path), s, tokens, tables_dir)
                c.update(v_gap=float(np.median(v)), k_gap=float(np.median(k)))
                c.update(max_gap=float(max(v.max(), k.max())), cells=len(v))
                c["label"] = classify(c["v_gap"], c["k_gap"], s["v_type"], s["k_type"])
        except (ValueError, NotImplementedError, OSError) as e:
            c["reason"] = str(e)
        out.append(c)
    out.sort(key=lambda c: (LABELS.index(c["label"]), max(c.get("v_gap", 9), c.get("k_gap", 9))))
    return {"slot": slot_path, "shape": slot, "candidates": out}


def classify(v_gap: float, k_gap: float, v_type: str, k_type: str) -> str:
    """Label a file whose shape fits from its median V and K gaps."""
    if v_gap <= NOISE_REL[v_type] and k_gap <= NOISE_REL[k_type]:
        return EXACT
    return SAME_MODEL if max(v_gap, k_gap) <= SAME_MODEL_MAX else NO_MATCH


def select(fp: dict, allow_same_model: bool = False) -> tuple[dict, str]:
    """Return the candidate to recover with and a warning (empty for the exact file).

    Raises NoModelMatch when no file may be used.
    """
    best = fp["candidates"][0] if fp["candidates"] else {"label": NO_MATCH}
    if best["label"] == EXACT:
        return best, ""
    if best["label"] == SAME_MODEL:
        msg = (
            f"no exact file; nearest is {os.path.basename(best['path'])}, another file of the "
            f"same model (median gap V {best['v_gap']:.1%}, K {best['k_gap']:.1%}). Near-match "
            "recovery was tested on 3 layer-0 inputs from one publisher only"
        )
        if not allow_same_model:
            raise NoModelMatch(f"{msg}. Pass --allow-same-model to use it.")
        return best, f"WARNING: {msg}."
    why = "; ".join(f"{os.path.basename(c['path'])}: {c['reason']}" for c in fp["candidates"])
    raise NoModelMatch(f"no file matches this slot ({why or 'no candidates'})")


def shape_mismatch(slot: dict, m: dict) -> list[str]:
    """Return why a model cannot have written this slot (empty if its shape fits)."""
    out = [
        f"{m[key]} {what}, slot has {slot[key]}"
        for key, what in (("n_layer", "layers"), ("k_width", "K width"), ("v_width", "V width"))
        if slot[key] != m[key]
    ]
    if slot["max_token"] >= m["n_vocab"]:
        out.append(f"vocabulary {m['n_vocab']}, slot has token {slot['max_token']}")
    return out


def model_shape(reader: gguf.GGUFReader) -> dict:
    """Return the layer count, layer-0 K and V widths, and vocabulary size from a GGUF header."""
    f = reader.fields

    def get(key, default=None):
        return f[key].contents() if key in f else default

    arch = get("general.architecture")
    n_head = get(f"{arch}.attention.head_count")
    n_kv = get(f"{arch}.attention.head_count_kv", n_head)
    head = get(f"{arch}.embedding_length") // n_head
    return {
        "n_layer": get(f"{arch}.block_count"),
        "k_width": n_kv * get(f"{arch}.attention.key_length", head),
        "v_width": n_kv * get(f"{arch}.attention.value_length", head),
        "n_vocab": len(f["tokenizer.ggml.tokens"].data),
    }


def layer0_gaps(m: Model, s: dict, tokens: np.ndarray, tables_dir: str = TABLES_DIR):
    """Return per-cell V and K gaps of a parsed slot stream against model m, and token source."""
    pos = s["pos"]
    known = pos < len(tokens)
    known[known] = tokens[pos[known]] >= 0
    if known.any():
        cells, ids, source = np.flatnonzero(known), tokens[pos[known]], "tokens[]"
    else:
        cells = np.unique(np.linspace(0, len(pos) - 1, NEAREST_SAMPLE).astype(np.int64))
        sha = sha256_file(m.path)
        table = load(m, tables_path(sha, tables_dir), sha).for_cache(s["v_type"], s["n_rot_v"])
        ids, source = nearest_tokens(table, s["V"][0][cells])[0], "nearest V row"
    v, k = simulate_kv(m, ids, pos[cells])
    v = to_cache(v, s["v_type"], s["n_rot_v"])
    k = to_cache(k, s["k_type"], s["n_rot_k"])
    return rel_gap(s["V"][0][cells], v), rel_gap(s["K"][0][cells], k), source


def simulate_kv(m: Model, ids: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return layer-0 V and K for tokens at positions, as ggml-cpu computes them before caching.

    V = W_v @ q(h); K = RoPE_neox(RMSNorm_head(W_k @ q(h)) * k_norm, pos), where q is the
    activation round trip of each weight's type (qwen3 graph, llama.cpp src/models/qwen3.cpp).
    """
    h = rms_norm_engine(
        m.weight("token_embd.weight", ids), m.weight("blk.0.attn_norm.weight").reshape(-1), m.eps
    )
    out = []
    for name in ("blk.0.attn_v.weight", "blk.0.attn_k.weight"):
        q = act_quantiser(m.tensors[name].tensor_type.name)
        out.append(q(h).astype(np.float64) @ m.weight(name).astype(np.float64).T)
    v, k = (x.astype(np.float32) for x in out)
    k = k.reshape(len(ids), m.n_head_kv, m.head_dim)
    k = rms_norm_engine(k, m.weight("blk.0.attn_k_norm.weight").reshape(-1), m.eps)
    return v, rope_neox(k, pos, m.rope_base).reshape(len(ids), -1)


def rope_neox(k: np.ndarray, pos: np.ndarray, base: float) -> np.ndarray:
    """Rotate (cells, heads, dim) with NEOX RoPE, angles built as ggml-cpu builds them.

    ggml_rope_cache_init multiplies theta by base^(-2/dim) in float32 once per pair, so the
    rounding grows with the pair index; float64 angles would miss the stored K by up to 1e-3.
    """
    half = k.shape[-1] // 2
    scale = np.float32(np.power(np.float32(base), np.float32(-2.0) / np.float32(k.shape[-1])))
    theta = pos.astype(np.float32)
    cos, sin = np.empty((len(pos), half), np.float32), np.empty((len(pos), half), np.float32)
    for i in range(half):
        t = theta.astype(np.float64)  # cosf and sinf: rounded to float32 once
        cos[:, i], sin[:, i] = np.cos(t), np.sin(t)
        theta = theta * scale
    c, s = cos[:, None, :], sin[:, None, :]
    x0, x1 = k[..., :half], k[..., half:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1)


def rel_gap(stored: np.ndarray, recomputed: np.ndarray) -> np.ndarray:
    """Return |stored - recomputed| / |stored| per row (0 for a zero row that matches)."""
    num = np.linalg.norm(stored - recomputed, axis=1)
    den = np.linalg.norm(stored, axis=1)
    return np.divide(num, den, out=np.where(num > 0, np.inf, 0.0), where=den > 0)


def tables_path(model_sha256: str, tables_dir: str = TABLES_DIR) -> str:
    """Return where the V table of the model with this SHA-256 is cached."""
    return os.path.join(tables_dir, f"{model_sha256[:16]}.npz")


def model_files(path: str) -> list[str]:
    """Return a GGUF path as a list, or every GGUF in a folder."""
    if os.path.isdir(path):
        names = sorted(n for n in os.listdir(path) if n.lower().endswith(".gguf"))
        return [os.path.join(path, n) for n in names]
    return [path]


def describe(fp: dict) -> list[str]:
    """Return the fingerprint as text lines, best match first."""
    s = fp["shape"]
    lines = [
        f"slot: {s['n_layer']} layers, K/V width {s['k_width']}/{s['v_width']}, "
        f"cache {s['v_type']}, {s['cells']} cells, max token {s['max_token']}"
    ]
    for c in fp["candidates"]:
        detail = c["reason"]
        if "v_gap" in c:
            detail = f"median gap V {c['v_gap']:.1e} K {c['k_gap']:.1e} ({c['tokens_from']})"
        lines.append(f"  {c['label']:<10} {os.path.basename(c['path']):<40} {detail}")
    return lines
