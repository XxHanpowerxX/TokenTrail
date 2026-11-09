"""Measure the key check on the 16 PoC slots: gaps of correct and wrong tokens per cell.

Wrong tokens per cell: the nearest other row of the V table (the hardest swap) and a random
token. The chats hold no token of the cluster (experiments/vocab_collision/), so each
cluster token is also simulated at a random position and swapped for its nearest other row.
Writes results/results.csv: per cache type and kind of token, the cells passing the cutoff
and the gaps. Run from the repo root with the poc/.venv Python, at most 8 threads (README):

    python -m experiments.key_check.run <poc dir>
"""

import csv
import glob
import os
import sys

import numpy as np
from parse_state import parse
from tt_common import Model, sha256_file

from recovery.engine_table import load, to_cache
from recovery.fingerprint import kv_gaps, simulate_kv, tables_path
from recovery.keycheck import CUTOFF
from recovery.verdicts import _nearest

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.csv")
KINDS = ("correct", "nearest other token", "random token")
CLUSTER_GAP = 0.02  # nearest other V row within 2% of the row's norm, as vocab_collision S0
HIGH_NORM = 6000  # rows searched for the cluster, largest norm first (it sits at the top 1.5%)


def wrong_tokens(table, v: np.ndarray, true_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each cell's nearest other token by V, and whether its true token is a duplicate."""
    rows, _ = _nearest(table, v, 8)
    out, dup = np.empty(len(v), np.int64), np.zeros(len(v), bool)
    for i, (r, t) in enumerate(zip(rows, true_ids, strict=True)):
        own = [x for x in r if t in table.tokens[x]]
        dup[i] = bool(own) and table.counts[own[0]] > 1
        out[i] = next(table.tokens[x][0] for x in r if t not in table.tokens[x])
    return out, dup


def cluster_swaps(m: Model, tables, s: dict, rng) -> tuple[np.ndarray, int, int]:
    """Return the gaps of cluster tokens swapped for their nearest other row.

    Each cluster token is simulated at a random position in the stored form of stream s. Also
    returns the number of cluster tokens, and how many share their row (duplicates).
    """
    table = tables.for_cache(s["v_type"], s["n_rot_v"])
    norm = np.sqrt(table.row_norm2)
    top = np.argsort(norm)[-HIGH_NORM:]
    rows, dist = _nearest(table, table.rows[top], 2)  # [0] is the row itself
    near = dist[:, 1] / np.maximum(norm[top], 1e-30) < CLUSTER_GAP
    own, other = top[near], rows[near, 1]
    n_tokens = int(table.counts[own].sum())
    dups = int(table.counts[own][table.counts[own] > 1].sum())
    t = np.array([table.tokens[r][0] for r in own])
    u = np.array([table.tokens[r][0] for r in other])
    pos = rng.integers(0, 4096, len(t))
    v, k = simulate_kv(m, t, pos)
    stream = dict(s, pos=pos)
    stream["V"] = [to_cache(v, s["v_type"], s["n_rot_v"])]
    stream["K"] = [to_cache(k, s["k_type"], s["n_rot_k"])]
    v, k = kv_gaps(m, stream, u, np.arange(len(u)))
    return np.maximum(v, k), n_tokens, dups


def main(poc: str) -> None:
    """Write results/results.csv from the PoC slots and qwen3-4b.gguf."""
    path = os.path.join(poc, "models", "qwen3-4b.gguf")
    m, sha = Model(path), sha256_file(path)
    tables = load(m, tables_path(sha), sha)
    rng = np.random.default_rng(0)
    gaps = {}  # (cache, kind) -> list of per-cell max(V gap, K gap)
    dups, streams, cluster = {}, {}, {}
    for slot in sorted(glob.glob(os.path.join(poc, "runs", "*", "slots", "*.bin"))):
        st = parse(slot, want_layers=(0,))
        s = next(x for x in st["streams"] if x["cell_count"])
        cache, cells = s["v_type"], np.arange(s["cell_count"])
        true_ids = st["tokens"][s["pos"]]
        table = tables.for_cache(cache, s["n_rot_v"])
        near, dup = wrong_tokens(table, s["V"][0], true_ids)
        rand = rng.integers(0, m.n_vocab, len(cells))
        rand = np.where(rand == true_ids, (rand + 1) % m.n_vocab, rand)
        for kind, ids in zip(KINDS, (true_ids, near, rand), strict=True):
            v, k = kv_gaps(m, s, ids, cells)
            gaps.setdefault((cache, kind), []).append(np.maximum(v, k))
        dups[cache] = dups.get(cache, 0) + int(dup.sum())
        print(os.path.relpath(slot, poc), cache, len(cells), "cells", flush=True)
        streams[cache] = s
    for cache, s in streams.items():
        g, n, d = cluster_swaps(m, tables, s, rng)
        gaps[(cache, "cluster, nearest other token")] = [g]
        cluster[cache] = (n, d)
        print(cache, "cluster:", n, "tokens,", d, "in duplicate rows", flush=True)
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["cache", "token", "cells", "pass", "gap_min", "gap_median", "gap_max", "duplicates"]
        )
        for (cache, kind), parts in sorted(gaps.items()):
            g = np.concatenate(parts)
            row = [cache, kind, len(g), int((g <= CUTOFF[cache]).sum())]
            row += [f"{x:.3g}" for x in (g.min(), np.median(g), g.max())]
            extra = {"correct": dups[cache], "cluster, nearest other token": cluster[cache][1]}
            w.writerow([*row, extra.get(kind, "")])
    with open(RESULTS, encoding="utf-8") as f:
        print(f.read())


if __name__ == "__main__":
    main(sys.argv[1])
