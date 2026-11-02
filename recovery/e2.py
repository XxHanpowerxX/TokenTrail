"""Recover tokens from layer-0 V, marking each cell confident, ambiguous or duplicate."""

import argparse
import copy
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine_table import CacheTable, EngineTables, load  # first: it puts poc/src on the path

# isort: split
from parse_state import parse
from tt_common import TT_USER_DEFINED, Model, token_bytes

CONFIDENT, AMBIGUOUS, DUPLICATE, RESOLVED_E1 = "confident", "ambiguous", "duplicate", "resolved_e1"

# Thresholds are explained in recovery/NOTES.md.
NOISE_REL = {"F16": 1e-4, "Q8_0": 2e-3}
MARGIN_MIN = 2.0
SHORTLIST = 32


def nearest(table: CacheTable, q: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return (rows, distances) of the SHORTLIST nearest table rows per query, closest first."""
    n, k = len(q), min(SHORTLIST, len(table.rows) - 1)
    rows, dist = np.empty((n, k), np.int64), np.empty((n, k), np.float64)
    q = q.astype(np.float64)
    workers = os.cpu_count() or 1
    with ThreadPoolExecutor(workers) as pool:
        for a in range(0, n, batch):
            x = q[a : a + batch]
            # float64: float32 cannot rank rows this close together
            d = table.row_norm2[None, :] - 2.0 * (x @ table.rows.T)
            parts = np.array_split(d, workers)
            top = np.concatenate(
                list(pool.map(lambda r: np.argpartition(r, k, axis=1)[:, :k], parts))
            )
            dc = np.linalg.norm(x[:, None, :] - table.rows[top], axis=2)
            o = np.argsort(dc, axis=1, kind="stable")
            rows[a : a + len(x)] = np.take_along_axis(top, o, 1)
            dist[a : a + len(x)] = np.take_along_axis(dc, o, 1)
    return rows, dist


def fill_truncated(table: CacheTable, q: np.ndarray, c: dict, batch: int = 256) -> None:
    """List all candidate rows for cells whose candidates overflowed the shortlist."""
    todo = np.flatnonzero(c["truncated"])
    q = q.astype(np.float64)
    for a in range(0, len(todo), batch):
        at = todo[a : a + batch]
        x = q[at]
        d2 = table.row_norm2[None, :] - 2.0 * (x @ table.rows.T) + (x * x).sum(1, keepdims=True)
        for i, row in zip(at, d2, strict=True):
            c["cand_rows"][i] = np.flatnonzero(row <= c["radius"][i] ** 2)


def open_cells(table: CacheTable, c: dict) -> dict:
    """Return the candidates of each non-confident cell, keyed by cell index."""
    return {
        int(i): {
            "candidates": [
                int(t) for r in c["cand_rows"][i] if table.counts[r] == 1 for t in table.tokens[r]
            ],
            "groups": [
                table.group_of_row[int(r)] for r in c["cand_rows"][i] if table.counts[r] > 1
            ],
        }
        for i in np.flatnonzero(c["status"] != CONFIDENT)
    }


def verdicts(
    table: CacheTable, v: np.ndarray, noise: float, margin_min: float = MARGIN_MIN
) -> dict:
    """Return status, token (-1 if open), margin and open-cell candidates for V rows v."""
    rows, dist = nearest(table, v)
    vnorm = np.linalg.norm(v, axis=1).astype(np.float64)
    base = np.maximum(dist[:, 0], noise * vnorm)
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.nan_to_num(dist[:, 1] / base, nan=np.inf)
    within = dist <= margin_min * base[:, None]
    within[:, 0] = True
    shared = table.counts[rows[:, 0]] > 1
    status = np.where(
        shared, DUPLICATE, np.where(margin < margin_min, AMBIGUOUS, CONFIDENT)
    ).astype(object)
    c = {
        "status": status,
        "cand_rows": [r[w] for r, w in zip(rows, within, strict=True)],
        "radius": margin_min * base,
        "truncated": within[:, -1],
    }
    fill_truncated(table, v, c)
    best = np.array([table.tokens[r][0] for r in rows[:, 0]])
    ids = np.where(status == CONFIDENT, best, -1)
    return {
        "table": table,
        "status": status,
        "ids": ids,
        "margin": margin,
        "cells": open_cells(table, c),
    }


def invert_file(tables: EngineTables, path: str, margin_min: float = MARGIN_MIN) -> dict:
    """Return the verdicts for one slot file, cells in position order."""
    st = parse(path, want_layers=(0,))
    s = next(x for x in st["streams"] if x["cell_count"])
    order = np.argsort(s["pos"], kind="stable")
    v, v_type = s["V"][0][order], s["v_type"]
    r = verdicts(tables.for_cache(v_type, s["n_rot_v"]), v, NOISE_REL[v_type], margin_min)
    return dict(r, state=st, pos=s["pos"][order], v=v, v_type=v_type)


def candidates(table: CacheTable, cell: dict) -> set[int]:
    """Return every token a non-confident cell could be, duplicate groups expanded."""
    groups = table.groups
    return set(cell["candidates"]).union(*(map(int, groups[g]) for g in cell["groups"]))


def resolve_with_e1(r: dict, stored: np.ndarray) -> dict:
    """Resolve open cells whose stored tokens[] entry is among their candidates."""
    status, ids = r["status"].copy(), r["ids"].copy()
    for i, cell in r["cells"].items():
        if r["pos"][i] < len(stored):
            t = int(stored[r["pos"][i]])
            if t in candidates(r["table"], cell):
                status[i], ids[i] = RESOLVED_E1, t
    return dict(r, status=status, ids=ids)


def _label(m: Model, r: dict, i: int) -> str:
    cell = r["cells"][i]
    if r["status"][i] == DUPLICATE:
        n = len(candidates(r["table"], cell))
        groups = ",".join(map(str, cell["groups"]))
        return f"⟦DUPLICATE pos {r['pos'][i]}: 1 of {n} tokens, group {groups}⟧"
    shown = [token_bytes(m, t).decode("utf-8", "replace") for t in cell["candidates"][:4]]
    more = len(candidates(r["table"], cell)) - len(shown)
    return f"⟦AMBIGUOUS pos {r['pos'][i]}: {'|'.join(shown)}{f' +{more} more' if more > 0 else ''}⟧"


def transcript_ids(m: Model, r: dict) -> tuple[Model, list[int]]:
    """Return a model copy and ids for transcript(), with open cells as marker tokens."""
    marked = copy.copy(m)
    marked.vocab, marked.token_type = list(m.vocab), list(m.token_type)
    ids = [int(t) for t in r["ids"]]
    for i in np.flatnonzero(r["ids"] < 0):
        ids[i] = len(marked.vocab)
        marked.vocab.append(_label(m, r, int(i)))
        marked.token_type.append(TT_USER_DEFINED)
    marked.n_vocab = len(marked.vocab)
    return marked, ids


def status_counts(r: dict) -> dict:
    """Return the number of cells per status."""
    names, counts = np.unique(r["status"].astype(str), return_counts=True)
    return {str(k): int(v) for k, v in zip(names, counts, strict=True)}


def report(r: dict) -> dict:
    """Return a JSON report of open cells and duplicate groups."""
    used = sorted({g for cell in r["cells"].values() for g in cell["groups"]})
    cells = [
        dict(cell, pos=int(r["pos"][i]), status=str(r["status"][i]), token=int(r["ids"][i]))
        for i, cell in r["cells"].items()
    ]
    return {
        "cells": len(r["pos"]),
        "status": status_counts(r),
        "cache_type": r["v_type"],
        "open_cells": cells,
        "duplicate_groups": {str(g): [int(t) for t in r["table"].groups[g]] for g in used},
    }


if __name__ == "__main__":
    from e1_transcript import render, transcript

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("slot")
    ap.add_argument("--cache", default=os.path.join("work", "engine_tables.npz"))
    ap.add_argument(
        "--use-stored", action="store_true", help="resolve open cells from the file's tokens[] (E1)"
    )
    ap.add_argument("--json", help="write the per-cell report here")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(a.model)
    r = invert_file(load(m, a.cache), a.slot)
    if a.use_stored:
        r = resolve_with_e1(r, r["state"]["tokens"])
    print(f"cells={len(r['ids'])} cache={r['v_type']} {status_counts(r)}", end=" ")
    print(f"min margin={r['margin'].min():.3f}")
    marked, ids = transcript_ids(m, r)
    print(render(transcript(marked, ids)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report(r), f, ensure_ascii=False, indent=1)
