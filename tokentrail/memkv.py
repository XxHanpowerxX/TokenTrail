"""RAM / process-dump scanner for header-less layer-0 V rows (E2) and token-ID arrays (E1).

In live RAM, llama.cpp keeps a KV cache buffer per layer with no ``ggsq`` file header, and
keeps token history as bare int32/int64 arrays. This standalone module performs best-effort
forensic recovery from raw memory dumps without modifying any existing TokenTrail scripts:

1. Scans mapped memory bytes for contiguous blocks of layer-0 V rows (non-transposed F16 and
   Hadamard-rotated Q8_0) matching a candidate GGUF model's vocabulary V table.
2. Groups grid-aligned nearby V blocks into sessions (tracking missing-cell gaps and duplicate
   copies in RAM) and recovers tokens with E2 (``recovery.verdicts``).
3. Scans mapped memory bytes directly for header-less token-ID arrays (E1) using both generic
   chat-template anchors and the candidate GGUF's own anchor token IDs, and looks them up in the
   GGUF's vocabulary.
4. Also reports chat-template / chat-JSON text fragments and any headered ``ggsq``/``ggsn`` slots,
   summarising clearly what was and was not found.

Usage:
    python3 -m tokentrail.memkv [--dump PATH] [--model MODEL.gguf|DIR] [--out DIR] [--json FILE]
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import hashlib
import json
import mmap
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CHUNK_BYTES = 4 * 1024 * 1024
DEFAULT_MIN_KV_CELLS = 4
DEFAULT_MAX_GAP_CELLS = 16
DEFAULT_MIN_TOKEN_RUN = 16
F16_MATCH_TOL = 5e-4
Q8_0_MATCH_TOL = 5e-3
SUB_DIM = 16
KEY_DIMS = 8           # leading values of a row that form its lookup key
VERIFY_BATCH = 4096    # candidate rows compared with the full table at a time (bounds memory)

@dataclass
class KVBlock:
    """One contiguous run of layer-0 V rows found in a memory dump."""

    start: int
    end: int
    v_type: str
    n_rot_v: int
    row_bytes: int
    rows: np.ndarray        # (n_cells, kv_dim) float32
    rel_dists: np.ndarray   # (n_cells,) float64


@dataclass
class KVSession:
    """One or more grid-aligned layer-0 V blocks grouped into a memory session."""

    start: int
    end: int
    v_type: str
    n_rot_v: int
    row_bytes: int
    rows: np.ndarray        # (n_cells, kv_dim) float32
    pos: np.ndarray         # (n_cells,) int64 relative positions within the buffer
    blocks: list[tuple[int, int, int]]
    gaps: list[dict] = field(default_factory=list)
    copies: list[dict] = field(default_factory=list)
    sha256: str = ""
    median_rel_err: float = 0.0


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _decode_f16(raw: bytes | memoryview, n_rows: int, kv_dim: int) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.frombuffer(raw, dtype=np.float16).reshape(n_rows, kv_dim).astype(np.float32)


def _decode_q8_0(raw: bytes | memoryview, n_rows: int, kv_dim: int) -> np.ndarray:
    nb = kv_dim // 32
    b = np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, nb, 34)
    with np.errstate(invalid="ignore"):
        d = b[:, :, :2].view(np.float16).astype(np.float32)
    qs = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (d * qs).reshape(n_rows, kv_dim)


def _f16_candidates(
    chunk: memoryview, phase: int, kv_dim: int, n2_min: float, n2_max: float
) -> list[int]:
    """Return byte offsets inside `chunk` (at `phase` parity) passing finite/nonzero/norm bounds."""
    n_u16 = (len(chunk) - phase) // 2
    if n_u16 < kv_dim:
        return []
    u = np.frombuffer(chunk[phase : phase + n_u16 * 2], dtype=np.uint16)
    fin = (u & 0x7C00) != 0x7C00
    nz = (u & 0x7FFF) != 0
    x32 = np.where(fin, u, 0).view(np.float16).astype(np.float32)

    cs_bad = np.empty(n_u16 + 1, dtype=np.int32)
    cs_bad[0] = 0
    np.cumsum(~fin, out=cs_bad[1:])

    cs_nz = np.empty(n_u16 + 1, dtype=np.int32)
    cs_nz[0] = 0
    np.cumsum(nz, out=cs_nz[1:])

    cs_n2 = np.empty(n_u16 + 1, dtype=np.float64)
    cs_n2[0] = 0.0
    np.cumsum(x32 * x32, out=cs_n2[1:])

    bad = cs_bad[kv_dim:] - cs_bad[:-kv_dim]
    cnt_nz = cs_nz[kv_dim:] - cs_nz[:-kv_dim]
    n2 = cs_n2[kv_dim:] - cs_n2[:-kv_dim]
    idx = np.flatnonzero(
        (bad == 0) & (cnt_nz >= max(1, kv_dim // 4)) & (n2 >= n2_min) & (n2 <= n2_max)
    )
    return [phase + int(i) * 2 for i in idx]


def _q8_0_candidates(chunk: memoryview, phase: int, kv_dim: int, d_max: float) -> list[int]:
    """Return byte offsets inside `chunk` passing Q8_0 block-scale and max-quantized invariants."""
    nb = kv_dim // 32
    n_u16 = (len(chunk) - phase) // 2
    m_cands = n_u16 - 17 * nb + 1
    if m_cands <= 0:
        return []
    sub = chunk[phase : phase + n_u16 * 2]
    u = np.frombuffer(sub, dtype=np.uint16)
    fin_pos = ((u & 0x7C00) != 0x7C00) & ((u & 0x8000) == 0)
    d_safe = np.where(fin_pos, u, 0).view(np.float16).astype(np.float32)
    d_ok = fin_pos & (d_safe <= d_max)
    d_nz = fin_pos & (d_safe > 0)

    valid = d_ok[:m_cands].copy()
    any_nz = d_nz[:m_cands].copy()
    for b in range(1, nb):
        sl = slice(17 * b, 17 * b + m_cands)
        valid &= d_ok[sl]
        any_nz |= d_nz[sl]
    cands = np.flatnonzero(valid & any_nz)
    if not len(cands):
        return []

    raw_u8 = np.frombuffer(sub, dtype=np.uint8)
    offsets = cands[:, None] * 2 + np.arange(nb, dtype=np.int64)[None, :] * 34
    d_vals = d_safe[cands[:, None] + np.arange(nb, dtype=np.int64)[None, :] * 17]
    qs_idx = offsets[:, :, None] + (2 + np.arange(32, dtype=np.int64))[None, None, :]
    qs = raw_u8[qs_idx].view(np.int8)
    max_q = np.abs(qs.astype(np.int16)).max(axis=2)
    ok_rows = np.all((d_vals == 0) | (max_q >= 125), axis=1)
    return [phase + int(c) * 2 for c in cands[ok_rows]]


# ---------------------------------------------------------------------------------------------
# Lookup prefilter. Real memory holds hundreds of MB of other 16-bit tensors (every layer's KV
# cache, weights, scratch buffers) in which almost every byte offset passes the cheap shape checks
# above. Comparing each of those with the whole table is what made a full RAM image take days.
# A stored layer-0 row equals its table row within match_tol * |row|, so its first KEY_DIMS values,
# binned on a grid wider than that tolerance, give a key the table also has. The table is indexed
# once (rows near a bin edge under both bins), and every offset of a chunk is keyed and looked up in
# one vectorised pass; only the few offsets whose key is in the table go on to the full comparison.
# ---------------------------------------------------------------------------------------------
@dataclass
class PrefixIndex:
    """Sorted lookup keys of a table's rows, and the grid step used to bin them."""

    step: float
    keys: np.ndarray  # sorted unique uint64
    dims: int
    bitmap: np.ndarray | None = None  # bool[2**HASH_BITS]: hash of every key; a fast first test


HASH_BITS = 26
_HASH_MUL = np.uint64(0x9E3779B97F4A7C15)


def _hash(key: np.ndarray) -> np.ndarray:
    """Spread a key's bits over HASH_BITS (Fibonacci hashing)."""
    return ((key * _HASH_MUL) >> np.uint64(64 - HASH_BITS)).astype(np.int64)


def _lookup(idx: "PrefixIndex", key: np.ndarray) -> np.ndarray:
    """Indices of the keys that are in the index: bitmap test first, binary search on the rest."""
    if idx.bitmap is not None:
        maybe = np.flatnonzero(idx.bitmap[_hash(key)])
    else:
        maybe = np.arange(len(key))
    if not len(maybe):
        return maybe
    k = key[maybe]
    pos = np.minimum(np.searchsorted(idx.keys, k), len(idx.keys) - 1)
    return maybe[idx.keys[pos] == k]


def _bin_keys(vals: np.ndarray, step: float) -> np.ndarray:
    """Pack the bins of each row's leading values (rows of `vals`, shape (n, dims)) into uint64."""
    b = np.floor(np.nan_to_num(vals, nan=1e30, posinf=1e30, neginf=-1e30) / step)
    b = (np.clip(b, -128, 127) + 128).astype(np.uint64)
    key = np.zeros(len(vals), dtype=np.uint64)
    for d in range(vals.shape[1]):
        key |= b[:, d] << np.uint64(8 * d)
    return key


Q8_CODE_TOL = 2.0   # the engine's and the table's 8-bit codes differ by at most this (rounding)
Q8_CODE_STEP = 8.0  # bin width for 8-bit codes


def _q8_codes(rows: np.ndarray, dims: int) -> np.ndarray:
    """8-bit codes of first `dims` values of each row's first Q8_0 block (rows dequantised)."""
    blk = rows[:, :32]
    d = np.abs(blk).max(axis=1, keepdims=True) / 127.0
    return np.round(np.divide(blk[:, :dims], d, out=np.zeros_like(blk[:, :dims]), where=d > 0))


def prefix_index(table, match_tol: float, q8: bool = False) -> PrefixIndex:
    """Index `table`'s rows by the bins of their first KEY_DIMS values (cached on the table).

    F16: the values themselves, binned on a grid 3x the per-row tolerance match_tol * |row|.
    Q8_0 (`q8`): the first block's 8-bit codes, which the engine reproduces to within a rounding
    step; values are too coarse a key there (the Q8_0 tolerance is wide), codes are not.
    """
    cached = getattr(table, "_memkv_prefix", None)
    if cached is not None and cached[0] == (match_tol, q8):
        return cached[1]
    rows = np.asarray(table.rows, dtype=np.float64)
    dims = min(KEY_DIMS, rows.shape[1])
    if q8:
        lead = _q8_codes(rows, dims)
        tol = np.full(len(rows), Q8_CODE_TOL)
        step = Q8_CODE_STEP
    else:
        lead = rows[:, :dims]
        norm2 = np.asarray(table.row_norm2, dtype=np.float64)
        tol = match_tol * np.sqrt(norm2)  # per-row tolerance
        step = 3.0 * float(tol.max()) if float(tol.max()) > 0 else 1.0  # a window spans <= 2 bins
    b = np.floor(lead / step)
    frac = lead / step - b
    edge = tol[:, None] + 1e-9 * step  # a value exactly tol from a bin edge is indexed under both
    alt = np.where(frac * step <= edge, b - 1, np.where((1 - frac) * step <= edge, b + 1, np.nan))
    bins = [b]
    alts = [alt]
    for d in range(dims):  # a row near a bin edge is indexed under both bins of that value
        new_b, new_a = [], []
        for bb, aa in zip(bins, alts):
            m = ~np.isnan(aa[:, d])
            if m.any():
                nb = bb[m].copy()
                nb[:, d] = aa[m, d]
                new_b.append(nb)
                new_a.append(aa[m])
        bins += new_b
        alts += new_a
    allb = np.concatenate(bins)
    keys = np.unique(_bin_keys(allb * step + step / 2, step))
    bitmap = np.zeros(1 << HASH_BITS, dtype=bool)
    with np.errstate(over="ignore"):
        bitmap[_hash(keys)] = True
    idx = PrefixIndex(step=step, keys=keys, dims=dims, bitmap=bitmap)
    try:
        table._memkv_prefix = ((match_tol, q8), idx)
    except AttributeError:
        pass
    return idx


def _in_index(idx: PrefixIndex, lead: np.ndarray) -> np.ndarray:
    """Boolean mask: rows of `lead` (n, idx.dims) whose key is in the index."""
    if not len(lead):
        return np.zeros(0, dtype=bool)
    out = np.zeros(len(lead), dtype=bool)
    out[_lookup(idx, _bin_keys(lead, idx.step))] = True
    return out


def _f16_candidates_indexed(
    chunk: memoryview, phase: int, kv_dim: int, n2_min: float, n2_max: float, idx: PrefixIndex
) -> list[int]:
    """`_f16_candidates`, but only at offsets whose first values are in the table's index."""
    n_u16 = (len(chunk) - phase) // 2
    if n_u16 < kv_dim:
        return []
    u = np.frombuffer(chunk[phase : phase + n_u16 * 2], dtype=np.uint16)
    fin = (u & 0x7C00) != 0x7C00
    x32 = np.where(fin, u, 0).view(np.float16).astype(np.float32)
    m = n_u16 - kv_dim + 1
    # bins of each value once, then each offset's key from shifted views (same as _bin_keys)
    b = np.floor(np.where(fin, x32, np.float32(1e30)) / np.float32(idx.step))
    b = (np.clip(b, -128, 127) + 128).astype(np.uint64)
    key = b[:m].copy()
    for d in range(1, idx.dims):
        key |= b[d : d + m] << np.uint64(8 * d)
    cand = _lookup(idx, key)
    if not len(cand):
        return []
    # the shape checks of _f16_candidates, evaluated only at the offsets that passed the lookup
    nz = (u & 0x7FFF) != 0
    cs_bad = np.concatenate(([0], np.cumsum(~fin, dtype=np.int64)))
    cs_nz = np.concatenate(([0], np.cumsum(nz, dtype=np.int64)))
    cs_n2 = np.concatenate(([0.0], np.cumsum(x32.astype(np.float64) ** 2)))
    bad = cs_bad[cand + kv_dim] - cs_bad[cand]
    cnt_nz = cs_nz[cand + kv_dim] - cs_nz[cand]
    n2 = cs_n2[cand + kv_dim] - cs_n2[cand]
    ok = (bad == 0) & (cnt_nz >= max(1, kv_dim // 4)) & (n2 >= n2_min) & (n2 <= n2_max)
    return [phase + int(i) * 2 for i in cand[ok]]


def _q8_0_candidates_indexed(
    chunk: memoryview, phase: int, kv_dim: int, d_max: float, idx: PrefixIndex
) -> list[int]:
    """`_q8_0_candidates`, with the table lookup on the first dequantised values done before the
    per-block max|q| check (which builds a large index array per candidate)."""
    nb = kv_dim // 32
    n_u16 = (len(chunk) - phase) // 2
    m_cands = n_u16 - 17 * nb + 1
    if m_cands <= 0:
        return []
    sub = chunk[phase : phase + n_u16 * 2]
    u = np.frombuffer(sub, dtype=np.uint16)
    fin_pos = ((u & 0x7C00) != 0x7C00) & ((u & 0x8000) == 0)
    d_safe = np.where(fin_pos, u, 0).view(np.float16).astype(np.float32)
    d_ok = fin_pos & (d_safe <= d_max)
    d_nz = fin_pos & (d_safe > 0)
    valid = d_ok[:m_cands].copy()
    any_nz = d_nz[:m_cands].copy()
    for b in range(1, nb):
        sl = slice(17 * b, 17 * b + m_cands)
        valid &= d_ok[sl]
        any_nz |= d_nz[sl]
    cands = np.flatnonzero(valid & any_nz)
    if not len(cands):
        return []
    raw_u8 = np.frombuffer(sub, dtype=np.uint8)
    # lookup on the first block's first 8-bit codes (see prefix_index)
    q0 = raw_u8[cands[:, None] * 2 + 2 + np.arange(idx.dims)].view(np.int8).astype(np.float32)
    cands = cands[_in_index(idx, q0)]
    if not len(cands):
        return []
    offsets = cands[:, None] * 2 + np.arange(nb, dtype=np.int64)[None, :] * 34
    d_vals = d_safe[cands[:, None] + np.arange(nb, dtype=np.int64)[None, :] * 17]
    qs_idx = offsets[:, :, None] + (2 + np.arange(32, dtype=np.int64))[None, None, :]
    qs = raw_u8[qs_idx].view(np.int8)
    max_q = np.abs(qs.astype(np.int16)).max(axis=2)
    ok_rows = np.all((d_vals == 0) | (max_q >= 125), axis=1)
    return [phase + int(c) * 2 for c in cands[ok_rows]]


def _min_rel_errors(table, q: np.ndarray, match_tol: float, batch: int = 256) -> np.ndarray:
    """Return min distance / ||row|| to `table.rows` for each query row, with prefix pruning."""
    m = len(q)
    out = np.full(m, np.inf, dtype=np.float64)
    q64 = q.astype(np.float64)
    qnorm = np.linalg.norm(q64, axis=1)
    qnorm2 = qnorm * qnorm

    use_sub = table.rows.shape[1] > SUB_DIM
    if use_sub:  # the small prefix is copied once per table and cached; the full table is a view
        cached = getattr(table, "_memkv_sub", None)
        if cached is None:
            sub_t = np.ascontiguousarray(table.rows[:, :SUB_DIM].T)
            cached = (sub_t, (sub_t * sub_t).sum(0))
            try:
                table._memkv_sub = cached
            except AttributeError:
                pass
        sub_t, sub_norm2 = cached
    full_t = table.rows.T  # BLAS multiplies by a transposed view without copying 1+ GB each call

    for a in range(0, m, batch):
        b = min(a + batch, m)
        x = q64[a:b]
        qn = np.maximum(qnorm[a:b], 1e-12)
        qn2 = qnorm2[a:b]
        thresh2 = (match_tol * qn) ** 2 + 1e-8 * np.maximum(qn2, 1.0)

        if use_sub:
            xs = x[:, :SUB_DIM]
            xs2 = (xs * xs).sum(1, keepdims=True)
            d2_sub = sub_norm2[None, :] - 2.0 * (xs @ sub_t) + xs2
            pass_sub = np.flatnonzero(d2_sub.min(axis=1) <= thresh2)
            if not len(pass_sub):
                continue
            xf = x[pass_sub]
            xf2 = qn2[pass_sub, None]
            d2 = table.row_norm2[None, :] - 2.0 * (xf @ full_t) + xf2
            best = np.sqrt(np.maximum(0.0, d2.min(axis=1)))
            out[a + pass_sub] = best / np.maximum(qnorm[a + pass_sub], 1e-12)
        else:
            d2 = table.row_norm2[None, :] - 2.0 * (x @ full_t) + qn2[:, None]
            best = np.sqrt(np.maximum(0.0, d2.min(axis=1)))
            out[a:b] = best / qn
    return out


def _expand_run(
    mm,
    file_size: int,
    hit_off: int,
    row_bytes: int,
    kv_dim: int,
    decoder,
    table,
    match_tol: float,
    step_rows: int = 32,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Expand a confirmed row hit backward and forward by `row_bytes` across the memory map."""
    back_rows: list[np.ndarray] = []
    back_errs: list[np.ndarray] = []
    cur = hit_off
    while cur >= row_bytes:
        n = min(step_rows, cur // row_bytes)
        blk_start = cur - n * row_bytes
        rows = decoder(mm[blk_start:cur], n, kv_dim)
        errs = _min_rel_errors(table, rows, match_tol)
        bad = np.flatnonzero((errs > match_tol) | ~np.isfinite(errs))
        if len(bad):
            keep_from = int(bad[-1]) + 1
            if keep_from < n:
                back_rows.append(rows[keep_from:])
                back_errs.append(errs[keep_from:])
            cur = blk_start + keep_from * row_bytes
            break
        back_rows.append(rows)
        back_errs.append(errs)
        cur = blk_start
    start_off = cur
    back_rows.reverse()
    back_errs.reverse()

    fwd_rows: list[np.ndarray] = []
    fwd_errs: list[np.ndarray] = []
    cur = hit_off
    while cur + row_bytes <= file_size:
        n = min(step_rows, (file_size - cur) // row_bytes)
        blk_end = cur + n * row_bytes
        rows = decoder(mm[cur:blk_end], n, kv_dim)
        errs = _min_rel_errors(table, rows, match_tol)
        bad = np.flatnonzero((errs > match_tol) | ~np.isfinite(errs))
        if len(bad):
            keep = int(bad[0])
            if keep > 0:
                fwd_rows.append(rows[:keep])
                fwd_errs.append(errs[:keep])
            cur += keep * row_bytes
            break
        fwd_rows.append(rows)
        fwd_errs.append(errs)
        cur = blk_end
    end_off = cur

    all_rows = np.concatenate(back_rows + fwd_rows, axis=0)
    all_errs = np.concatenate(back_errs + fwd_errs, axis=0)
    return start_off, end_off, all_rows, all_errs


def _scan_layout(
    mm,
    file_size: int,
    table,
    v_type: str,
    n_rot_v: int,
    kv_dim: int,
    min_cells: int,
    progress=None,
) -> list[KVBlock]:
    """Scan mapped dump for runs of contiguous layer-0 V rows of one `(v_type, n_rot_v)` layout.

    `progress(done_bytes, total_bytes)`, if given, is called after each chunk.
    """
    if v_type == "F16":
        row_bytes = kv_dim * 2
        decoder = _decode_f16
        match_tol = F16_MATCH_TOL
    elif v_type == "Q8_0":
        if kv_dim % 32 != 0:
            return []
        row_bytes = (kv_dim // 32) * 34
        decoder = _decode_q8_0
        match_tol = Q8_0_MATCH_TOL
    else:
        return []

    if file_size < row_bytes * min_cells:
        return []

    n2_min = float(table.row_norm2.min()) * 0.96
    n2_max = float(table.row_norm2.max()) * 1.04
    d_max = float(np.abs(table.rows).max()) / 127.0 * 1.25

    idx = prefix_index(table, match_tol, q8=v_type == "Q8_0")
    blocks: list[KVBlock] = []
    covered: list[tuple[int, int]] = []
    step = CHUNK_BYTES
    overlap = max(0, row_bytes - 2)

    def is_covered(o: int) -> bool:
        return any(a <= o < b for a, b in covered)

    # memory bytes read as numbers include NaN/inf: they never match
    with np.errstate(all="ignore"):
        for chunk_start in range(0, file_size, step):
            chunk_end = min(file_size, chunk_start + step + overlap)
            if chunk_end - chunk_start < row_bytes:
                break
            chunk = memoryview(mm)[chunk_start:chunk_end]
            cand_rel: list[int] = []
            for phase in (0, 1):
                if v_type == "F16":
                    cand_rel.extend(
                        _f16_candidates_indexed(chunk, phase, kv_dim, n2_min, n2_max, idx)
                    )
                else:
                    cand_rel.extend(_q8_0_candidates_indexed(chunk, phase, kv_dim, d_max, idx))
            cand_abs = sorted({chunk_start + r for r in cand_rel})
            cand_abs = [o for o in cand_abs if not is_covered(o)]
            for a in range(0, len(cand_abs), VERIFY_BATCH):  # bounded memory in dense regions
                batch = [o for o in cand_abs[a : a + VERIFY_BATCH] if not is_covered(o)]
                if not batch:
                    continue
                raw_batch = b"".join(bytes(mm[o : o + row_bytes]) for o in batch)
                rows = decoder(raw_batch, len(batch), kv_dim)
                errs = _min_rel_errors(table, rows, match_tol)
                for hit_off in (batch[i] for i in np.flatnonzero(errs <= match_tol)):
                    if is_covered(hit_off):
                        continue
                    s_off, e_off, run_rows, run_errs = _expand_run(
                        mm, file_size, hit_off, row_bytes, kv_dim, decoder, table, match_tol
                    )
                    covered.append((s_off, e_off))
                    if len(run_rows) >= min_cells:
                        blocks.append(
                            KVBlock(s_off, e_off, v_type, n_rot_v, row_bytes, run_rows, run_errs)
                        )
            if progress is not None:
                progress(min(chunk_start + step, file_size), file_size)

    return blocks


# Each context size tried is a full pass over the dump, so sizes are read from the dump, and only
# LM Studio's default is guessed; saved per-chat caches are found whatever the size.
DEFAULT_TRANSPOSED_CTX = 4096


def _ctx_sizes_in_dump(mm) -> list[int]:
    """Context sizes the runner left in its memory: `--ctx-size N` and llama.cpp's `n_ctx = N`."""
    found: list[int] = []
    for needle, enc in ((b"--ctx-size", "utf-8"), ("--ctx-size".encode("utf-16-le"), "utf-16-le"),
                        (b"n_ctx", "utf-8")):
        i = mm.find(needle)
        while i != -1:
            text = bytes(mm[i : i + 64]).decode(enc, "ignore")
            m = re.match(r"(?:--ctx-size|n_ctx)\s*=?\s*(\d+)", text)
            if m and int(m.group(1)) not in found:  # n_ctx_train, n_ctx_seq do not match
                found.append(int(m.group(1)))
            i = mm.find(needle, i + 1)
    return found


def _detect_ctx_size(dump_path: Path) -> int | None:
    """Attempt to detect n_ctx from an adjacent manifest.json or runner command line."""
    for cand_dir in (dump_path.parent, dump_path.parent.parent):
        man_path = cand_dir / "manifest.json"
        if man_path.exists():
            try:
                data = json.loads(man_path.read_text(encoding="utf-8"))
                if "ctx" in data and isinstance(data["ctx"], int):
                    return data["ctx"]
                cmd = (data.get("runner") or {}).get("CommandLine", "")
                m = re.search(r"--ctx(?:-size|\s+)(\d+)", cmd)
                if m:
                    return int(m.group(1))
            except Exception:
                pass
    return None


def _read_transposed_f16(
    mm,
    start_off: int,
    k_cols: int,
    kv_dim: int,
    stride_bytes: int,
) -> np.ndarray:
    """Extract `k_cols` consecutive columns starting at `start_off`.

    Returns float32 array of shape (k_cols, kv_dim).
    """
    rows = [
        np.frombuffer(
            mm[start_off + d * stride_bytes : start_off + d * stride_bytes + k_cols * 2],
            dtype=np.float16,
        )
        for d in range(kv_dim)
    ]
    return np.stack(rows, axis=0).T.astype(np.float32)


def _scan_transposed_f16(
    mm,
    file_size: int,
    table,
    n_ctx: int,
    kv_dim: int,
    min_cells: int,
    progress=None,
) -> list[KVBlock]:
    """Scan memory for layer-0 V cache stored in transposed F16 layout (--flash-attn off)."""
    stride_bytes = n_ctx * 2
    tensor_bytes = kv_dim * stride_bytes
    if file_size < tensor_bytes:
        return []

    match_tol = F16_MATCH_TOL
    idx = prefix_index(table, match_tol, q8=False)
    blocks: list[KVBlock] = []
    covered: list[tuple[int, int]] = []
    step = CHUNK_BYTES
    overlap = idx.dims * stride_bytes

    def is_covered(o: int) -> bool:
        return any(a <= o < b for a, b in covered)

    with np.errstate(all="ignore"):
        for chunk_start in range(0, file_size, step):
            chunk_end = min(file_size, chunk_start + step + overlap)
            if chunk_end - chunk_start < overlap:
                break
            chunk = memoryview(mm)[chunk_start:chunk_end]
            cand_rel: list[int] = []

            for phase in (0, 1):
                n_u16 = (len(chunk) - phase) // 2
                m_cols = n_u16 - idx.dims * n_ctx
                if m_cols <= 0:
                    continue
                u = np.frombuffer(chunk[phase : phase + n_u16 * 2], dtype=np.uint16)
                fin = (u & 0x7C00) != 0x7C00
                x32 = np.where(fin, u, 0).view(np.float16).astype(np.float32)

                b = np.floor(np.where(fin, x32, np.float32(1e30)) / np.float32(idx.step))
                b = (np.clip(b, -128, 127) + 128).astype(np.uint64)
                key = b[:m_cols].copy()
                for d in range(1, idx.dims):
                    key |= b[d * n_ctx : d * n_ctx + m_cols] << np.uint64(8 * d)

                cand = _lookup(idx, key)
                if len(cand):
                    cand_rel.extend(phase + int(c) * 2 for c in cand)

            cand_abs = sorted({chunk_start + r for r in cand_rel})
            cand_abs = [o for o in cand_abs if not is_covered(o)]

            for hit_off in cand_abs:
                if is_covered(hit_off):
                    continue
                if hit_off + (kv_dim - 1) * stride_bytes + 2 > file_size:
                    continue

                try:
                    col = _read_transposed_f16(mm, hit_off, 1, kv_dim, stride_bytes)
                    err = _min_rel_errors(table, col, match_tol)[0]
                except Exception:
                    continue

                if err > match_tol:
                    continue

                # Expand backward
                back_cols: list[np.ndarray] = []
                back_errs: list[np.ndarray] = []
                cur = hit_off - 2
                while cur >= 0:
                    rel_col_back = (hit_off - cur) // 2
                    if rel_col_back >= n_ctx:
                        break
                    n_back = min(64, (cur // 2) + 1, n_ctx - rel_col_back)
                    if n_back <= 0:
                        break
                    batch_start = cur - (n_back - 1) * 2
                    batch = _read_transposed_f16(mm, batch_start, n_back, kv_dim, stride_bytes)
                    errs = _min_rel_errors(table, batch, match_tol)
                    bad = np.flatnonzero((errs > match_tol) | ~np.isfinite(errs))
                    if len(bad):
                        stop_idx = int(bad[-1])
                        keep = n_back - 1 - stop_idx
                        if keep > 0:
                            back_cols.append(batch[stop_idx + 1 :])
                            back_errs.append(errs[stop_idx + 1 :])
                        cur = batch_start + (stop_idx + 1) * 2
                        break
                    else:
                        back_cols.append(batch)
                        back_errs.append(errs)
                        cur = batch_start - 2
                s_off = cur

                # Expand forward
                fwd_cols: list[np.ndarray] = []
                fwd_errs: list[np.ndarray] = []
                cur = hit_off
                while cur + 2 <= file_size:
                    rel_col_fwd = (cur - s_off) // 2
                    if rel_col_fwd >= n_ctx:
                        break
                    n_fwd = min(64, (file_size - cur) // 2, n_ctx - rel_col_fwd)
                    if n_fwd <= 0:
                        break
                    batch = _read_transposed_f16(mm, cur, n_fwd, kv_dim, stride_bytes)
                    errs = _min_rel_errors(table, batch, match_tol)
                    bad = np.flatnonzero((errs > match_tol) | ~np.isfinite(errs))
                    if len(bad):
                        keep = int(bad[0])
                        if keep > 0:
                            fwd_cols.append(batch[:keep])
                            fwd_errs.append(errs[:keep])
                        cur += keep * 2
                        break
                    else:
                        fwd_cols.append(batch)
                        fwd_errs.append(errs)
                        cur += n_fwd * 2
                e_off = cur

                if back_cols:
                    back_cols.reverse()
                    back_errs.reverse()
                    run_rows = np.concatenate(back_cols + fwd_cols, axis=0)
                    run_errs = np.concatenate(back_errs + fwd_errs, axis=0)
                else:
                    run_rows = np.concatenate(fwd_cols, axis=0)
                    run_errs = np.concatenate(fwd_errs, axis=0)

                covered.append((s_off, e_off))
                if len(run_rows) >= min_cells:
                    blocks.append(
                        KVBlock(
                            start=s_off,
                            end=e_off,
                            v_type="F16",
                            n_rot_v=0,
                            row_bytes=2,
                            rows=run_rows,
                            rel_dists=run_errs,
                        )
                    )

            if progress is not None:
                progress(min(chunk_start + step, file_size), file_size)

    return blocks


def _scan_saved_transposed_f16(mm, table, kv_dim: int, min_cells: int) -> list[KVBlock]:
    """Find saved sequence states with transposed F16 V, e.g. LM Studio's per-chat caches.

    llama.cpp writes each V layer as a header (v_type 1 = F16, element size 2, kv_dim) and then
    kv_dim rows of cell_count values, so cell_count (the stride) is the distance to the next header.
    """
    head = struct.pack("<iII", 1, 2, kv_dim)
    hits, i = [], mm.find(head)
    while i != -1:
        hits.append(i)
        i = mm.find(head, i + 1)
    blocks: list[KVBlock] = []
    for h, nxt in zip(hits, hits[1:]):
        n_cells, rest = divmod(nxt - h - len(head), 2 * kv_dim)  # next layer's header follows
        if rest or n_cells < min_cells:
            continue
        start = h + len(head)
        first = _read_transposed_f16(mm, start, min(8, n_cells), kv_dim, 2 * n_cells)
        if np.any(_min_rel_errors(table, first, F16_MATCH_TOL) > F16_MATCH_TOL):
            continue  # layer 1+, or a chance pair of headers: read no further
        rows = _read_transposed_f16(mm, start, n_cells, kv_dim, 2 * n_cells)
        errs = _min_rel_errors(table, rows, F16_MATCH_TOL)
        bad = np.flatnonzero(errs > F16_MATCH_TOL)
        n_ok = int(bad[0]) if len(bad) else n_cells  # keep the matching cells from the start
        if n_ok >= min_cells:
            blocks.append(KVBlock(start, start + 2 * n_ok, "F16", 0, 2, rows[:n_ok], errs[:n_ok]))
    return blocks


def q8_rot_for_model(m) -> int:
    """Return llama.cpp's Hadamard rotation width for Q8_0 V cache given `m.head_dim`."""
    if m.head_dim >= 64:
        return 64
    if m.head_dim > 0 and (m.head_dim & (m.head_dim - 1)) == 0:
        return m.head_dim
    return 0


def scan_kv_blocks(
    dump_path: str | Path,
    m,
    tables,
    *,
    min_cells: int = DEFAULT_MIN_KV_CELLS,
    progress=None,
    ctx_sizes: list[int] | None = None,
) -> tuple[list[KVBlock], list[str]]:
    """Scan a RAM / process dump for contiguous layer-0 V-row blocks matching `m`.

    `progress(stage, done_bytes, total_bytes)`, if given, reports each layout's scan.

    Checks non-transposed F16 (`n_rot_v=0`), Hadamard-rotated Q8_0, and transposed F16
    (`--flash-attn off`). Returns `(blocks, checked_layouts)`.
    """
    kv_dim = m.n_head_kv * m.head_dim
    layouts: list[tuple[str, int]] = [("F16", 0)]
    if kv_dim % 32 == 0:
        layouts.append(("Q8_0", q8_rot_for_model(m)))

    checked = [f"{vt}(rot={nr})" for vt, nr in layouts]
    p = Path(dump_path)
    size = p.stat().st_size
    if size == 0:
        return [], checked

    blocks: list[KVBlock] = []
    with open(p, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            # 1. Non-transposed layouts (F16 and rotated Q8_0)
            for vt, nr in layouts:
                table = tables.for_cache(vt, nr)
                cb = None
                if progress is not None:
                    def cb(done, total, _vt=vt):
                        progress(f"working memory ({_vt})", done, total)
                blocks.extend(_scan_layout(mm, size, table, vt, nr, kv_dim, min_cells, cb))

            # 2. Transposed F16 layout (--flash-attn off)
            detected_ctx = _detect_ctx_size(p)
            cands_ctx = list(ctx_sizes or [])
            for c in [detected_ctx, *_ctx_sizes_in_dump(mm)]:
                if c and 256 <= c and c * kv_dim * 2 <= size and c not in cands_ctx:
                    cands_ctx.append(c)
            if not cands_ctx:
                cands_ctx = [DEFAULT_TRANSPOSED_CTX]

            f16_table = tables.for_cache("F16", 0)
            checked.append("F16(transposed,saved state)")
            blocks.extend(_scan_saved_transposed_f16(mm, f16_table, kv_dim, min_cells))
            for c_ctx in cands_ctx:
                lbl = f"F16(transposed,ctx={c_ctx})"
                checked.append(lbl)
                cb = None
                if progress is not None:
                    def cb(done, total, _lbl=lbl):
                        progress(f"working memory ({_lbl})", done, total)
                t_blocks = _scan_transposed_f16(
                    mm, size, f16_table, c_ctx, kv_dim, min_cells, cb
                )
                if t_blocks:
                    blocks.extend(t_blocks)
                    break
        finally:
            mm.close()
    blocks.sort(key=lambda b: (b.start, b.v_type))
    return blocks, checked


def group_kv_sessions(
    blocks: list[KVBlock],
    *,
    max_gap_cells: int = DEFAULT_MAX_GAP_CELLS,
) -> list[KVSession]:
    """Group grid-aligned nearby V-row blocks into sessions and deduplicate identical copies."""
    if not blocks:
        return []

    by_layout: dict[tuple[str, int, int], list[KVBlock]] = {}
    for b in blocks:
        by_layout.setdefault((b.v_type, b.n_rot_v, b.row_bytes), []).append(b)

    grouped: list[KVSession] = []
    for (v_type, n_rot_v, row_bytes), items in by_layout.items():
        items.sort(key=lambda x: x.start)
        cur_blocks = [items[0]]

        def flush(run: list[KVBlock]) -> None:
            pos_parts: list[np.ndarray] = []
            row_parts: list[np.ndarray] = []
            err_parts: list[np.ndarray] = []
            gaps: list[dict] = []
            blk_meta: list[tuple[int, int, int]] = []
            cur_pos = 0
            for idx, blk in enumerate(run):
                if idx > 0:
                    gap_cells = (blk.start - run[idx - 1].end) // row_bytes
                    if gap_cells > 0:
                        gaps.append({
                            "after_pos": cur_pos - 1,
                            "missing_cells": int(gap_cells),
                            "byte_offset": int(run[idx - 1].end),
                            "byte_size": int(blk.start - run[idx - 1].end),
                        })
                        cur_pos += int(gap_cells)
                n = len(blk.rows)
                pos_parts.append(np.arange(cur_pos, cur_pos + n, dtype=np.int64))
                row_parts.append(blk.rows)
                err_parts.append(blk.rel_dists)
                blk_meta.append((int(blk.start), int(blk.end), int(n)))
                cur_pos += n
            rows = np.concatenate(row_parts, axis=0)
            pos = np.concatenate(pos_parts, axis=0)
            errs = np.concatenate(err_parts, axis=0)
            digest = hashlib.sha256(rows.tobytes() + pos.tobytes()).hexdigest()
            grouped.append(KVSession(
                start=run[0].start,
                end=run[-1].end,
                v_type=v_type,
                n_rot_v=n_rot_v,
                row_bytes=row_bytes,
                rows=rows,
                pos=pos,
                blocks=blk_meta,
                gaps=gaps,
                sha256=digest,
                median_rel_err=float(np.median(errs)),
            ))

        for nxt in items[1:]:
            gap_bytes = nxt.start - cur_blocks[-1].end
            if 0 <= gap_bytes <= max_gap_cells * row_bytes and gap_bytes % row_bytes == 0:
                cur_blocks.append(nxt)
            else:
                flush(cur_blocks)
                cur_blocks = [nxt]
        flush(cur_blocks)

    grouped.sort(key=lambda s: s.start)
    deduped: dict[tuple[str, int, str], KVSession] = {}
    for s in grouped:
        key = (s.v_type, s.n_rot_v, s.sha256)
        if key in deduped:
            deduped[key].copies.append({
                "offset": s.start, "end": s.end, "n_cells": int(len(s.pos)),
            })
        else:
            deduped[key] = s
    return sorted(deduped.values(), key=lambda s: s.start)


def session_transcript_ids(m, r, sess: KVSession) -> tuple[object, list[int]]:
    """Build marked `(Model, ids)` from verdicts `r`, inserting markers at missing-cell gaps."""
    import recovery  # noqa: F401
    from recovery.render import transcript_ids
    from tt_common import TT_USER_DEFINED

    marked, raw_ids = transcript_ids(m, r)
    if not sess.gaps:
        return marked, raw_ids

    marked = copy.copy(marked)
    marked.vocab, marked.token_type = list(marked.vocab), list(marked.token_type)
    ids: list[int] = []
    for i, tid in enumerate(raw_ids):
        if i > 0 and r.pos[i] - r.pos[i - 1] > 1:
            missing = int(r.pos[i] - r.pos[i - 1] - 1)
            marker_id = len(marked.vocab)
            marked.vocab.append(
                f"⟦MISSING {missing} cell(s) at pos {int(r.pos[i - 1]) + 1}..{int(r.pos[i]) - 1}⟧"
            )
            marked.token_type.append(TT_USER_DEFINED)
            ids.append(marker_id)
        ids.append(tid)
    marked.n_vocab = len(marked.vocab)
    return marked, ids


def recover_kv_session(m, tables, sess: KVSession) -> dict:
    """Run E2 recovery on one grouped RAM layer-0 V session."""
    import recovery  # noqa: F401
    from e1_transcript import render, transcript
    from recovery.render import report
    from recovery.verdicts import NOISE_REL, verdicts

    table = tables.for_cache(sess.v_type, sess.n_rot_v)
    r = verdicts(table, sess.rows, sess.pos, NOISE_REL[sess.v_type])
    r.v_type = sess.v_type
    marked, ids = session_transcript_ids(m, r, sess)
    turns = transcript(marked, ids)
    rep = report(r)
    verdict_counts = rep.pop("status")
    return dict(
        rep,
        status="ok",
        offset=sess.start,
        end_offset=sess.end,
        cache_type=sess.v_type,
        n_rot_v=sess.n_rot_v,
        verdicts=verdict_counts,
        turns=turns,
        text=render(turns),
        cells_total=int(sess.pos[-1] + 1) if len(sess.pos) else len(sess.pos),
        cells_read=len(sess.pos),
        truncated=bool(sess.gaps),
        median_v_gap=sess.median_rel_err,
        blocks=[{"start": s, "end": e, "cells": c} for s, e, c in sess.blocks],
        gaps=sess.gaps,
        copies=sess.copies,
        sha256=sess.sha256,
    )


def scan_model_token_runs(
    dump_path: str | Path,
    m,
    *,
    min_run: int = DEFAULT_MIN_TOKEN_RUN,
) -> list[dict]:
    """Scan `dump_path` for token-ID arrays using generic AND `m`'s own chat-template anchor IDs."""
    from tokentrail import acquire

    p = Path(dump_path)
    size = p.stat().st_size
    if size == 0:
        return []

    anchors: dict[int, str] = {
        tid: name for tid, name in acquire.DEFAULT_ANCHOR_TOKENS.items() if tid < m.n_vocab
    }
    for tok in (
        "<|im_start|>", "<|im_end|>", "<|begin_of_text|>",
        "<|start_header_id|>", "<|eot_id|>", "<start_of_turn>", "<end_of_turn>",
    ):
        tid = m.tok_id.get(tok)
        if tid is not None and tid > 0:
            anchors[int(tid)] = f"{tok} ({os.path.basename(m.path)})"

    pair_sigs: list[tuple[int, int]] = []
    im_start = m.tok_id.get("<|im_start|>")
    if im_start == 0:
        for role in ("system", "user", "assistant"):
            rid = m.tok_id.get(role)
            if rid is not None and rid > 0:
                pair_sigs.append((0, int(rid)))

    runs: dict[str, dict] = {}
    with open(p, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if anchors:
                for r in acquire.scan_token_runs(mm, anchors, min_run=min_run, vocab_max=m.n_vocab):
                    runs[r["ids_sha256"]] = r
            if pair_sigs:
                for width, fmt in ((4, "<i"), (8, "<q")):
                    covered: list[tuple[int, int]] = []
                    hits: list[int] = []
                    for a_id, b_id in pair_sigs:
                        sig = struct.pack(fmt + fmt[1], a_id, b_id)
                        start = 0
                        while (i := mm.find(sig, start)) != -1:
                            hits.append(i)
                            start = i + 1
                    for hit in sorted(hits):
                        if any(a <= hit < b for a, b in covered):
                            continue
                        a, b = acquire._token_run_bounds(mm, hit, width, m.n_vocab)
                        covered.append((a, b))
                        if hit > a:
                            cnt_lead = (hit - a) // width
                            leading = list(struct.unpack_from(f"<{cnt_lead}{fmt[1]}", mm, a))
                            cnt_ids = (b - hit) // width
                            ids = list(struct.unpack_from(f"<{cnt_ids}{fmt[1]}", mm, hit))
                            a = hit
                        else:
                            leading = []
                            ids = list(struct.unpack_from(f"<{(b - a) // width}{fmt[1]}", mm, a))
                        ids, stride = acquire._deinterleave(ids)
                        while ids and ids[-1] == 0:
                            ids.pop()
                        end = a + ((len(ids) - 1) * stride + 1) * width if ids else a
                        if len(ids) < min_run or len(set(ids)) < 4 or acquire._is_index_table(ids):
                            continue
                        w, s = (8, 1) if (width == 4 and stride == 2) else (width, stride)
                        key = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
                        if key in runs:
                            seen = [runs[key]["offset"]] + [
                                c["offset"] for c in runs[key]["copies"]
                            ]
                            if a not in seen:
                                runs[key]["copies"].append({"offset": a, "width": w, "stride": s})
                            continue
                        runs[key] = {
                            "offset": a, "end": end, "width": w, "stride": s, "tokens": ids,
                            "leading": leading[-8:],
                            "sha256": acquire.sha256_bytes(bytes(mm[a:end])), "ids_sha256": key,
                            "anchors": {"<|im_start|>+role": 1}, "copies": [],
                        }
        finally:
            mm.close()
    out = sorted(runs.values(), key=lambda r: (r["offset"], -len(r["tokens"])))
    kept: list[dict] = []
    for r in out:
        if any(
            k["width"] == r["width"]
            and k["stride"] == r["stride"]
            and k["offset"] <= r["offset"]
            and r["end"] <= k["end"]
            and len(k["tokens"]) >= len(r["tokens"])
            for k in kept
        ):
            continue
        kept.append(r)
    return kept


def recover_token_run(m, ids: list[int], width: int = 4, stride: int = 1) -> dict:
    """Recover a header-less RAM token-ID array with E1 using `m`'s vocabulary."""
    import recovery  # noqa: F401
    from e1_transcript import render, transcript

    trimmed = False
    clean_ids = list(ids)
    if any(not 0 <= t < m.n_vocab for t in clean_ids):
        best_slice: list[int] = []
        cur: list[int] = []
        for t in clean_ids:
            if 0 <= t < m.n_vocab:
                cur.append(t)
            else:
                if len(cur) > len(best_slice):
                    best_slice = cur
                cur = []
        if len(cur) > len(best_slice):
            best_slice = cur
        if not best_slice:
            return {
                "status": "failed",
                "n_tokens": len(ids),
                "error": f"all {len(ids)} token ids fall outside model vocabulary ({m.n_vocab})",
            }
        clean_ids = best_slice
        trimmed = True

    turns = transcript(m, clean_ids)
    return {
        "status": "ok",
        "token_format": f"raw_int{width * 8}" + (f"_stride{stride}" if stride > 1 else ""),
        "n_tokens": len(clean_ids),
        "ids": clean_ids,
        "truncated": trimmed,
        "turns": turns,
        "text": render(turns),
    }


def _collect_dump_files(source: Path) -> list[Path]:
    """Return memory dump file(s) from a file or directory path."""
    if source.is_file():
        return [source]
    if source.is_dir():
        from tokentrail import acquire

        dumps: list[Path] = []
        for p in sorted(source.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            head = acquire._read_head(p)
            kind = acquire.classify_head(head)
            if kind in ("gguf_model", "sqlite_db"):
                continue
            dumps.append(p)
        return dumps
    raise FileNotFoundError(f"memory dump path not found: {source}")


def analyze_memory(
    dump_path: str | Path,
    model_path: str | Path,
    *,
    tables=None,
    cache: str | None = None,
    min_kv_cells: int = DEFAULT_MIN_KV_CELLS,
    max_gap_cells: int = DEFAULT_MAX_GAP_CELLS,
    min_token_run: int = DEFAULT_MIN_TOKEN_RUN,
    dump_sha256: str | None = None,
    progress=None,
    ctx_sizes: list[int] | None = None,
) -> dict[str, Any]:
    """Run best-effort RAM recovery on one memory dump file against one GGUF model.

    `dump_sha256`: the dump's SHA-256 if the caller already has it (saves reading it again).
    `progress(stage, done, total)`: called as the scan moves through the dump.

    Scans for:
      - Layer-0 V-row blocks -> grouped into sessions -> recovered with E2
      - Token-ID arrays -> recovered with E1
      - Chat text fragments & headered slots (ggsq/ggsn)

    Returns a structured dict reporting both what WAS found and what WAS NOT found.
    """
    import recovery  # noqa: F401
    from recovery.engine_table import load as load_tables
    from recovery.fingerprint import tables_path
    from tokentrail import acquire
    from tt_common import Model, sha256_file

    dp = Path(dump_path)
    mp = Path(model_path)
    if not dp.is_file():
        raise FileNotFoundError(f"memory dump not found: {dp}")
    if not mp.is_file():
        raise FileNotFoundError(f"model file not found: {mp}")

    dump_size = dp.stat().st_size
    say = progress or (lambda *a: None)
    if dump_sha256:
        dump_sha = dump_sha256
    else:
        say("hashing the memory image", 0, dump_size)
        dump_sha = sha256_file(str(dp))
    m = Model(str(mp))
    m_sha = sha256_file(str(mp))

    # 1. Layer-0 V scan + session grouping + E2 recovery
    e2_sessions: list[dict] = []
    layouts_checked: list[str] = []
    e2_error: str | None = None
    blocks_found = 0
    try:
        if tables is None:
            say("building or loading the model's table", 0, 1)
        tbl = tables if tables is not None else load_tables(m, cache or tables_path(m_sha), m_sha)
        blocks, layouts_checked = scan_kv_blocks(
            dp, m, tbl, min_cells=min_kv_cells, progress=progress, ctx_sizes=ctx_sizes
        )
        blocks_found = len(blocks)
        grouped = group_kv_sessions(blocks, max_gap_cells=max_gap_cells)
        for idx, sess in enumerate(grouped):
            rec = recover_kv_session(m, tbl, sess)
            rec["id"] = f"mem-kv-{idx:05d}"
            e2_sessions.append(rec)
    except Exception as exc:
        e2_error = f"{type(exc).__name__}: {exc}"

    # 2. Direct token-ID arrays + E1 recovery
    e1_sessions: list[dict] = []
    say("word lists (token arrays)", 0, dump_size)
    runs = scan_model_token_runs(dp, m, min_run=min_token_run)
    for idx, run in enumerate(runs):
        e1_res = recover_token_run(m, run["tokens"], width=run["width"], stride=run["stride"])
        entry = {
            "id": f"mem-tok-{idx:05d}",
            "offset": run["offset"],
            "end_offset": run["end"],
            "width": run["width"],
            "stride": run["stride"],
            "sha256": run["sha256"],
            "copies": run["copies"],
            "anchors": run["anchors"],
            **{k: v for k, v in e1_res.items() if k != "ids"},
        }
        e1_sessions.append(entry)

    # 3. Chat text fragments & headered slots (for completeness reporting)
    chat_texts: list[dict] = []
    headered_slots: list[dict] = []
    if dump_size > 0:
        say("chat text and session headers", 0, dump_size)
        with open(dp, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                chat_texts = acquire.scan_chat_text(mm)
                headered_slots = [
                    h for h in acquire._scan_signatures(mm)
                    if h["kind"] in ("llama_slot", "llama_session")
                ]
            finally:
                mm.close()

    # 4. Cross-check whether E1 and E2 recovered matching conversations in RAM
    cross_check: list[dict] = []
    for e2s in e2_sessions:
        e2_turns = [(t.get("role"), t.get("text", "").strip()) for t in e2s["turns"]]
        for e1s in e1_sessions:
            if e1s["status"] != "ok":
                continue
            e1_turns = [(t.get("role"), t.get("text", "").strip()) for t in e1s["turns"]]
            if e1_turns == e2_turns or (
                e1_turns and e2_turns and (
                    all(t in e1_turns for t in e2_turns) or all(t in e2_turns for t in e1_turns)
                )
            ):
                cross_check.append({
                    "e2_session": e2s["id"], "e1_session": e1s["id"],
                    "match": "exact_turns" if e1_turns == e2_turns else "overlapping_turns",
                })

    # 5. Best-effort report: what WAS and WAS NOT found
    e1_ok = [s for s in e1_sessions if s["status"] == "ok"]
    e2_cells = sum(s["cells_read"] for s in e2_sessions)
    e2_blocks = sum(len(s["blocks"]) for s in e2_sessions)
    found = {
        "kv_v_sessions": len(e2_sessions),
        "kv_v_blocks": e2_blocks,
        "kv_v_blocks_total": blocks_found,
        "kv_v_cells": e2_cells,
        "token_runs": len(e1_ok),
        "token_runs_failed": len(e1_sessions) - len(e1_ok),
        "chat_text_fragments": len(chat_texts),
        "headered_slots": len(headered_slots),
    }

    not_found: list[str] = []
    if e2_error:
        not_found.append(f"Layer-0 V-row table scan (E2) could not run: {e2_error}")
    elif found["kv_v_sessions"] == 0:
        checked_desc = ", ".join(layouts_checked) or "none"
        not_found.append(
            f"No header-less layer-0 V-row blocks matching {mp.name} ({checked_desc}). "
            "Possible causes: GPU offload (VRAM) or cleared/overwritten cache."
        )
    if found["token_runs"] == 0:
        not_found.append(
            "No direct token-ID arrays (int32/int64) recovered via E1."
        )
    if found["chat_text_fragments"] == 0:
        not_found.append("No UTF-8/UTF-16LE chat-template or chat-JSON text fragments found.")
    if found["headered_slots"] == 0:
        not_found.append("No headered llama.cpp slot/session artifacts (ggsq/ggsn) found.")

    return {
        "scanned_utc": _utc_now(),
        "dump": {"path": str(dp), "size": dump_size, "sha256": dump_sha},
        "model": {"path": str(mp), "sha256": m_sha, "fingerprint": m.fingerprint()},
        "layouts_checked": layouts_checked,
        "found": found,
        "not_found": not_found,
        "e2_sessions": e2_sessions,
        "e1_token_runs": e1_sessions,
        "chat_texts": [
            {"offset": t["offset"], "end": t["end"], "encoding": t["encoding"],
             "chars": len(t["text"]), "preview": t["text"][:200], "copies": len(t["copies"])}
            for t in chat_texts
        ],
        "headered_slots": headered_slots,
        "cross_check": cross_check,
    }


def analyze_memory_path(
    source: str | Path,
    model_source: str | Path,
    *,
    out_dir: str | Path | None = None,
    tables=None,
    cache: str | None = None,
    min_kv_cells: int = DEFAULT_MIN_KV_CELLS,
    max_gap_cells: int = DEFAULT_MAX_GAP_CELLS,
    min_token_run: int = DEFAULT_MIN_TOKEN_RUN,
    progress=None,
) -> list[dict[str, Any]]:
    """Run `analyze_memory` on a dump file/folder against a GGUF file or folder of GGUFs."""
    from recovery.fingerprint import model_files

    src = Path(source)
    dumps = _collect_dump_files(src)
    models = model_files(str(model_source))
    if not models:
        raise FileNotFoundError(f"no .gguf model files found at: {model_source}")

    results: list[dict[str, Any]] = []
    for dp in dumps:
        for mp in models:
            results.append(
                analyze_memory(
                    dp, mp,
                    tables=tables if len(models) == 1 else None,
                    cache=cache if len(models) == 1 else None,
                    min_kv_cells=min_kv_cells,
                    max_gap_cells=max_gap_cells,
                    min_token_run=min_token_run,
                    progress=progress,
                )
            )
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "memory_recovery.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for idx, res in enumerate(results):
            prefix = f"r{idx:02d}_" if len(results) > 1 else ""
            for s in res["e2_sessions"]:
                (out / f"{prefix}{s['id']}.e2.txt").write_text(s["text"], encoding="utf-8")
            for s in res["e1_token_runs"]:
                if s.get("status") == "ok":
                    (out / f"{prefix}{s['id']}.e1.txt").write_text(s["text"], encoding="utf-8")
    return results


def console_progress(write=None, every: float = 0.05):
    """Return a progress(stage, done, total) callback that prints at every `every` step."""
    import time

    write = write or (lambda line: print(line, file=sys.stderr, flush=True))
    state = {"stage": None, "next": 0.0, "t0": time.time()}

    def cb(stage: str, done: int, total: int) -> None:
        if stage != state["stage"]:
            state.update(stage=stage, next=0.0, t0=time.time())
            if total <= 1:
                write(f"  {stage} ...")
                return
        if total <= 1:
            return
        frac = done / total
        if frac + 1e-9 >= state["next"]:
            mins = (time.time() - state["t0"]) / 60
            gb_done = done / 2**30
            gb_total = total / 2**30
            write(f"  {stage}: {gb_done:,.2f} of {gb_total:,.2f} GB ({frac:.0%}, {mins:.1f} min)")
            state["next"] = frac + every

    return cb


def format_report(results: list[dict[str, Any]]) -> str:
    """Format a human-readable summary showing what was and was not found across dumps."""
    lines: list[str] = []
    for res in results:
        dp, f = res["dump"], res["found"]
        dp_size = dp["size"]
        dp_sha = dp["sha256"][:16]
        lines.append(f"Memory dump : {dp['path']} ({dp_size:,} bytes, sha256 {dp_sha}...)")
        layouts_str = ", ".join(res["layouts_checked"]) or "none"
        lines.append(f"Model       : {res['model']['path']} (layouts checked: {layouts_str})")
        lines.append("Found:")
        lines.append(f"  - Layer-0 V sessions (E2) : {f['kv_v_sessions']} session(s) "
                     f"[{f['kv_v_blocks']} block(s), {f['kv_v_cells']} cell(s)]")
        lines.append(f"  - Token-ID arrays (E1)    : {f['token_runs']} array(s)")
        lines.append(f"  - Chat text fragments     : {f['chat_text_fragments']}")
        lines.append(f"  - Headered ggsq/ggsn      : {f['headered_slots']}")
        if res["not_found"]:
            lines.append("Not found:")
            for item in res["not_found"]:
                lines.append(f"  - {item}")
        for s in res["e2_sessions"]:
            v = s["verdicts"]
            lines.append(
                f"\n  [{s['id']} E2 @ 0x{s['offset']:X}..0x{s['end_offset']:X} "
                f"{s['cache_type']} rot={s['n_rot_v']} blocks={len(s['blocks'])} "
                f"gaps={len(s['gaps'])} copies={len(s['copies'])} "
                f"median_gap={s['median_v_gap']:.2e} verdicts={v}]"
            )
            lines.append(s["text"])
        for s in res["e1_token_runs"]:
            if s.get("status") == "ok":
                lines.append(
                    f"\n  [{s['id']} E1 @ 0x{s['offset']:X}..0x{s['end_offset']:X} "
                    f"{s['token_format']} n_tokens={s['n_tokens']} copies={len(s['copies'])}]"
                )
                lines.append(s["text"])
        if res["cross_check"]:
            lines.append("\nE1 vs E2 cross-check:")
            for cc in res["cross_check"]:
                lines.append(f"  - {cc['e2_session']} <-> {cc['e1_session']}: {cc['match']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", type=Path, required=True, help="Memory dump file or folder")
    ap.add_argument("--model", type=Path, required=True,
                    help="Candidate .gguf model file or directory")
    ap.add_argument("--out", type=Path, default=None,
                    help="Optional output directory for memory_recovery.json and .txt transcripts")
    ap.add_argument("--cache", type=str, default=None,
                    help="Optional .npz cache path for EngineTables")
    ap.add_argument("--min-kv-cells", type=int, default=DEFAULT_MIN_KV_CELLS)
    ap.add_argument("--max-gap-cells", type=int, default=DEFAULT_MAX_GAP_CELLS)
    ap.add_argument("--min-token-run", type=int, default=DEFAULT_MIN_TOKEN_RUN)
    ap.add_argument("--json", type=Path, default=None,
                    help="Optional JSON file path for full machine-readable results")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results = analyze_memory_path(
        args.dump,
        args.model,
        out_dir=args.out,
        cache=args.cache,
        min_kv_cells=args.min_kv_cells,
        max_gap_cells=args.max_gap_cells,
        min_token_run=args.min_token_run,
        progress=console_progress(),
    )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(format_report(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
