"""Verdict rules: match V rows to a table and mark each cell confident, ambiguous or duplicate."""

import enum
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from recovery.engine_table import CacheTable

# Thresholds are explained in recovery/README.md.
NOISE_REL = {"F16": 1e-4, "Q8_0": 2e-3}
MARGIN_MIN = 2.0
SHORTLIST = 32


class Status(enum.StrEnum):
    """Verdict of one cell."""

    CONFIDENT = "confident"
    AMBIGUOUS = "ambiguous"
    DUPLICATE = "duplicate"
    RESOLVED_E1 = "resolved_e1"


@dataclass(frozen=True)
class OpenCell:
    """Tokens a non-confident cell could be: single tokens and duplicate group numbers."""

    candidates: list[int]
    groups: list[int]


@dataclass
class Verdicts:
    """Per-cell verdicts for one KV stream, cells in position order."""

    table: CacheTable
    status: np.ndarray  # Status per cell
    ids: np.ndarray  # token id, or -1 for an open cell
    margin: np.ndarray
    cells: dict[int, OpenCell]  # open cells by cell index
    pos: np.ndarray
    v: np.ndarray
    v_type: str = ""
    state: dict | None = None


def verdicts(
    table: CacheTable,
    v: np.ndarray,
    pos: np.ndarray,
    noise: float,
    margin_min: float = MARGIN_MIN,
    shortlist: int = SHORTLIST,
) -> Verdicts:
    """Return the verdict of each V row v against the table.

    Margin is runner-up distance over max(best distance, noise * |v|); below margin_min the cell
    is ambiguous, and a best row shared by several tokens makes it a duplicate.
    """
    rows, dist = _nearest(table, v, shortlist)
    vnorm = np.linalg.norm(v, axis=1).astype(np.float64)
    base = np.maximum(dist[:, 0], noise * vnorm)
    with np.errstate(divide="ignore", invalid="ignore"):
        margin = np.nan_to_num(dist[:, 1] / base, nan=np.inf)
    code = np.where(table.counts[rows[:, 0]] > 1, 2, np.where(margin < margin_min, 1, 0))
    status = np.array([Status.CONFIDENT, Status.AMBIGUOUS, Status.DUPLICATE], dtype=object)[code]
    cand_rows = _rows_in_radius(table, v, rows, dist, margin_min * base)
    best = np.array([table.tokens[r][0] for r in rows[:, 0]])
    ids = np.where(status == Status.CONFIDENT, best, -1)
    return Verdicts(table, status, ids, margin, _open_cells(table, status, cand_rows), pos, v)


def nearest_tokens(table: CacheTable, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the lowest token id of each V row's nearest table row, and its distance."""
    rows, dist = _nearest(table, v, 2)
    return np.array([table.tokens[r][0] for r in rows[:, 0]], np.int64), dist[:, 0]


def candidates(table: CacheTable, cell: OpenCell) -> set[int]:
    """Return every token a non-confident cell could be, duplicate groups expanded."""
    return set(cell.candidates).union(*(map(int, table.groups[g]) for g in cell.groups))


def resolve_with_e1(r: Verdicts, stored: np.ndarray) -> Verdicts:
    """Resolve open cells whose stored tokens[] entry is among their candidates."""
    status, ids = r.status.copy(), r.ids.copy()
    for i, cell in r.cells.items():
        if r.pos[i] < len(stored):
            t = int(stored[r.pos[i]])
            if t in candidates(r.table, cell):
                status[i], ids[i] = Status.RESOLVED_E1, t
    return replace(r, status=status, ids=ids)


def status_counts(r: Verdicts) -> dict[str, int]:
    """Return the number of cells per status."""
    names, counts = np.unique(r.status.astype(str), return_counts=True)
    return {str(k): int(v) for k, v in zip(names, counts, strict=True)}


def _nearest(
    table: CacheTable, q: np.ndarray, shortlist: int, batch: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Return (rows, distances) of the `shortlist` nearest table rows per query, closest first."""
    n, k = len(q), min(shortlist, len(table.rows) - 1)
    rows, dist = np.empty((n, k), np.int64), np.empty((n, k), np.float64)
    q = q.astype(np.float64)
    # at most TT_THREADS worker threads (default 8), so E2 does not take every core
    workers = min(os.cpu_count() or 1, int(os.environ.get("TT_THREADS", 8)))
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


def _rows_in_radius(
    table: CacheTable,
    q: np.ndarray,
    rows: np.ndarray,
    dist: np.ndarray,
    radius: np.ndarray,
    batch: int = 256,
) -> list[np.ndarray]:
    """Return the table rows within radius of each query, searching the whole table if needed."""
    within = dist <= radius[:, None]
    within[:, 0] = True
    found = [r[w] for r, w in zip(rows, within, strict=True)]
    todo = np.flatnonzero(within[:, -1])  # the shortlist may have cut these off
    q = q.astype(np.float64)
    for a in range(0, len(todo), batch):
        at = todo[a : a + batch]
        x = q[at]
        d2 = table.row_norm2[None, :] - 2.0 * (x @ table.rows.T) + (x * x).sum(1, keepdims=True)
        for i, row in zip(at, d2, strict=True):
            found[i] = np.flatnonzero(row <= radius[i] ** 2)
    return found


def _open_cells(table: CacheTable, status: np.ndarray, cand_rows: list) -> dict[int, OpenCell]:
    """Return the candidates of each non-confident cell, keyed by cell index."""
    return {
        int(i): OpenCell(
            [int(t) for r in cand_rows[i] if table.counts[r] == 1 for t in table.tokens[r]],
            [table.group_of_row[int(r)] for r in cand_rows[i] if table.counts[r] > 1],
        )
        for i in np.flatnonzero(status != Status.CONFIDENT)
    }
