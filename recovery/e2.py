"""E2 with a verdict per cell: recover tokens from layer-0 KV alone and say how far to trust each.

Every cell gets one status:
  confident   one table row fits and the next row is too far away to be the true one
  ambiguous   another row is too close for V to rule out; every such token is listed
  duplicate   the best row is shared by several tokens: no KV layer can tell them apart

Only confident cells carry a token. A low K error never earns that status, because wrong tokens in
the low-norm cluster pass K too (median 0.17%). K can only take it away: a confident cell whose K
does not fit is downgraded. Stored tokens[] are never read here unless resolve_with_e1 is called.

  python recovery/e2.py <model.gguf> <slot.bin> [--cache work/engine_tables.npz] [--use-stored] [--json out.json]
"""
import argparse
import copy
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine_table import CacheTable, EngineTables, load
from parse_state import parse
from tt_common import TT_USER_DEFINED, Model, token_bytes

CONFIDENT, AMBIGUOUS, DUPLICATE, RESOLVED_E1, CONFLICT_E1 = "confident", "ambiguous", "duplicate", "resolved_e1", "conflict_e1"

# How far a real cell can sit from its own row, relative to its norm, so a nearer row proves nothing.
# Rounded up from the files they were picked on (0.0062% F16, 0.109% q8_0); held-out files reached
# 0.0126% and 0.0998%, which MARGIN_MIN still covers. See recovery/NOTES.md.
NOISE_REL = {"F16": 1e-4, "Q8_0": 2e-3}
MARGIN_MIN = 2.0  # reasoning and measurements in recovery/NOTES.md
K_LIMIT_REL = 2e-3  # the true token's K error reached 0.045% (F16) and 0.096% (q8_0)
SHORTLIST = 32


def nearest(table: CacheTable, q: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """The SHORTLIST closest table rows per query, closest first: (rows, distances).

    The squared-distance shortcut runs in double because thousands of rows lie within 1e-3 of each
    other, which float32 cannot rank. Reported distances come straight from the rows, so a cell
    equal to its row is at exactly 0.
    """
    n, k = len(q), min(SHORTLIST, len(table.rows) - 1)
    rows, dist = np.empty((n, k), np.int64), np.empty((n, k), np.float64)
    q = q.astype(np.float64)
    workers = os.cpu_count() or 1
    with ThreadPoolExecutor(workers) as pool:
        for a in range(0, n, batch):
            x = q[a:a + batch]
            d = table.row_norm2[None, :] - 2.0 * (x @ table.rows.T)
            parts = np.array_split(d, workers)
            top = np.concatenate(list(pool.map(lambda r: np.argpartition(r, k, axis=1)[:, :k], parts)))
            dc = np.linalg.norm(x[:, None, :] - table.rows[top], axis=2)
            o = np.argsort(dc, axis=1, kind="stable")
            rows[a:a + len(x)] = np.take_along_axis(top, o, 1)
            dist[a:a + len(x)] = np.take_along_axis(dc, o, 1)
    return rows, dist


def floored_margin(dist: np.ndarray, vnorm: np.ndarray, noise: float) -> tuple[np.ndarray, np.ndarray]:
    """(margin, radius base): runner-up distance over the best distance, floored at the noise level.

    The floor matters when a cell lands exactly on a row. The plain ratio is then infinite, yet the
    true row may be the runner-up, a few F16 steps away. With the floor, a true row within the noise
    level always gives margin <= 1, so any cutoff above 1 keeps such a cell from being confident.
    """
    base = np.maximum(dist[:, 0], noise * vnorm)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(dist[:, 1] / base, nan=np.inf), base


def classify(table: CacheTable, rows: np.ndarray, dist: np.ndarray, vnorm: np.ndarray, noise: float,
             margin_min: float = MARGIN_MIN) -> dict:
    """Status, margin and candidate rows per cell. Candidates are the rows margin_min cannot rule out."""
    margin, base = floored_margin(dist, vnorm, noise)
    within = dist <= margin_min * base[:, None]
    within[:, 0] = True
    shared = table.counts[rows[:, 0]] > 1
    status = np.where(shared, DUPLICATE, np.where(margin < margin_min, AMBIGUOUS, CONFIDENT)).astype(object)
    return {"status": status, "margin": margin, "cand_rows": [r[w] for r, w in zip(rows, within)],
            "radius": margin_min * base, "truncated": within[:, -1]}


def fill_truncated(table: CacheTable, q: np.ndarray, c: dict, batch: int = 256) -> None:
    """A cell can have more rows in range than the shortlist holds: search the whole table for those."""
    todo = np.flatnonzero(c["truncated"])
    q = q.astype(np.float64)
    for a in range(0, len(todo), batch):
        at = todo[a:a + batch]
        x = q[at]
        d2 = table.row_norm2[None, :] - 2.0 * (x @ table.rows.T) + (x * x).sum(1, keepdims=True)
        for i, row in zip(at, d2):
            c["cand_rows"][i] = np.flatnonzero(row <= c["radius"][i] ** 2)


def apply_k(status: np.ndarray, reason: np.ndarray, k_err: np.ndarray) -> None:
    """K can only lower a verdict: a confident cell whose K does not fit becomes ambiguous."""
    bad = (status == CONFIDENT) & (k_err > K_LIMIT_REL)
    status[bad], reason[bad] = AMBIGUOUS, "k_mismatch"


def open_cells(table: CacheTable, c: dict) -> dict:
    """Candidates of every cell that is not confident, keyed by cell index."""
    return {int(i): {"candidates": [int(t) for r in c["cand_rows"][i] if table.counts[r] == 1 for t in table.tokens[r]],
                     "groups": [table.group_of_row[int(r)] for r in c["cand_rows"][i] if table.counts[r] > 1]}
            for i in np.flatnonzero(c["status"] != CONFIDENT)}


def invert_file(tables: EngineTables, path: str, margin_min: float = MARGIN_MIN) -> dict:
    st = parse(path, want_layers=(0,))
    s = next(x for x in st["streams"] if x["cell_count"])
    order = np.argsort(s["pos"], kind="stable")
    pos, v, k = s["pos"][order], s["V"][0][order], s["K"][0][order]
    v_type, k_type = s["v_type"], s["k_type"]
    table = tables.for_cache(v_type, s["n_rot_v"])
    rows, dist = nearest(table, v)
    vnorm = np.linalg.norm(v, axis=1).astype(np.float64)
    c = classify(table, rows, dist, vnorm, NOISE_REL[v_type], margin_min)
    fill_truncated(table, v, c)
    knorm = np.linalg.norm(k, axis=1) + 1e-12

    def k_err(ids, at):
        return np.linalg.norm(k[at] - tables.predict_k(ids, pos[at], k_type, s["n_rot_k"]), axis=1) / knorm[at]

    best = np.array([table.tokens[r][0] for r in rows[:, 0]])
    k_best = k_err(best, np.arange(len(pos)))
    status, reason = c["status"], np.full(len(pos), "", dtype=object)
    reason[status == AMBIGUOUS], reason[status == DUPLICATE] = "v_margin", "identical_rows"
    apply_k(status, reason, k_best)
    ids = np.where(status == CONFIDENT, best, -1)
    cells = open_cells(table, c)
    return {"state": st, "stream": s, "table": table, "pos": pos, "ids": ids, "best_row": rows[:, 0], "status": status,
            "reason": reason, "margin": c["margin"], "v_err": dist[:, 0] / (vnorm + 1e-12), "k_err": k_best,
            "cells": cells, "v_type": v_type, "n_rot_v": s["n_rot_v"]}


def candidates(table: CacheTable, cell: dict) -> set[int]:
    """Every token a non-confident cell could be, with its duplicate groups expanded."""
    groups = table.groups
    return set(cell["candidates"]).union(*(map(int, groups[g]) for g in cell["groups"]))


def resolve_with_e1(r: dict, stored: np.ndarray) -> dict:
    """Settle non-confident cells from the stored token list, and check confident cells against it.

    A stored token among a cell's candidates resolves it. One outside them, or one that disagrees
    with a confident cell, is a conflict between two pieces of evidence and is left open: the cell
    drops its token and keeps stored_token for the examiner. Resolved tokens rest on tokens[], not
    on KV, which is why they keep a status of their own.
    """
    status, ids = r["status"].copy(), r["ids"].copy()
    table, cells = r["table"], {i: dict(c) for i, c in r["cells"].items()}
    in_range = np.flatnonzero(r["pos"] < len(stored))
    for i in map(int, in_range):
        t = int(stored[r["pos"][i]])
        if status[i] == CONFIDENT:
            if ids[i] != t:
                cells[i] = {"candidates": [int(ids[i])], "groups": [], "stored_token": t}
                status[i], ids[i] = CONFLICT_E1, -1
        elif t in candidates(table, cells[i]):
            status[i], ids[i] = RESOLVED_E1, t
        else:
            cells[i]["stored_token"] = t
            status[i] = CONFLICT_E1
    return dict(r, status=status, ids=ids, cells=cells, cells_without_stored=int(len(r["pos"]) - len(in_range)))


def _label(m: Model, r: dict, i: int) -> str:
    cell = r["cells"][i]
    if r["status"][i] == DUPLICATE:
        n = len(candidates(r["table"], cell))
        return f"⟦DUPLICATE pos {r['pos'][i]}: 1 of {n} tokens, group {','.join(map(str, cell['groups']))}⟧"
    shown = [token_bytes(m, t).decode("utf-8", "replace") for t in cell["candidates"][:4]]
    more = len(candidates(r["table"], cell)) - len(shown)
    tag = "CONFLICT" if r["status"][i] == CONFLICT_E1 else "AMBIGUOUS"
    return f"⟦{tag} pos {r['pos'][i]}: {'|'.join(shown)}{f' +{more} more' if more > 0 else ''}⟧"


def transcript_ids(m: Model, r: dict) -> tuple[Model, list[int]]:
    """A model and id list for poc's transcript(): open cells become visible markers in the text.

    Each marker is an extra USER_DEFINED vocabulary entry, which detok prints verbatim. Only the
    copy of the model is extended, and no text in the conversation can produce one.
    """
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
    return {str(k): int(v) for k, v in zip(*np.unique(r["status"].astype(str), return_counts=True))}


def report(r: dict) -> dict:
    """JSON view: one entry per open cell, and each duplicate group once."""
    open_cells = []
    used = set()
    for i, cell in r["cells"].items():
        used.update(cell["groups"])
        open_cells.append(dict(cell, pos=int(r["pos"][i]), status=str(r["status"][i]), reason=str(r["reason"][i]),
                               token=int(r["ids"][i]) if r["ids"][i] >= 0 else None, margin=float(r["margin"][i]),
                               v_err=float(r["v_err"][i]), k_err=float(r["k_err"][i])))
    groups = r["table"].groups
    return {"cells": int(len(r["pos"])), "status": status_counts(r), "cache_type": r["v_type"], "n_rot_v": int(r["n_rot_v"]),
            "min_margin": float(r["margin"].min()), "open_cells": open_cells,
            "duplicate_groups": {str(g): [int(t) for t in groups[g]] for g in sorted(used)}}


if __name__ == "__main__":
    from e1_transcript import render, transcript

    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("slot")
    ap.add_argument("--cache", default=os.path.join("work", "engine_tables.npz"))
    ap.add_argument("--use-stored", action="store_true", help="resolve open cells from the file's tokens[] (E1)")
    ap.add_argument("--json", help="write the per-cell report here")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(a.model)
    r = invert_file(load(m, a.cache), a.slot)
    if a.use_stored:
        r = resolve_with_e1(r, r["state"]["tokens"])
    print(f"cells={len(r['ids'])} cache={r['v_type']} {status_counts(r)} min margin={r['margin'].min():.3f}")
    marked, ids = transcript_ids(m, r)
    print(render(transcript(marked, ids)))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report(r), f, ensure_ascii=False, indent=1)
