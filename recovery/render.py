"""Show verdicts: a marked transcript for the PoC renderer, and a JSON report."""

import copy
from dataclasses import asdict

import numpy as np
from tt_common import TT_USER_DEFINED, Model, token_bytes

from recovery.verdicts import Status, Verdicts, candidates, status_counts


def transcript_ids(m: Model, r: Verdicts) -> tuple[Model, list[int]]:
    """Return a model copy and ids whose extra vocab entries show open cells (poc/ is frozen)."""
    marked = copy.copy(m)
    marked.vocab, marked.token_type = list(m.vocab), list(m.token_type)
    ids = [int(t) for t in r.ids]
    for i in np.flatnonzero(r.ids < 0):
        ids[i] = len(marked.vocab)
        marked.vocab.append(marker(m, r, int(i)))
        marked.token_type.append(TT_USER_DEFINED)
    marked.n_vocab = len(marked.vocab)
    return marked, ids


def marker(m: Model, r: Verdicts, i: int) -> str:
    """Return the transcript text for open cell i."""
    cell = r.cells[i]
    n = len(candidates(r.table, cell))
    if r.status[i] == Status.DUPLICATE:
        groups = ",".join(map(str, cell.groups))
        return f"⟦DUPLICATE pos {r.pos[i]}: 1 of {n} tokens, group {groups}⟧"
    shown = [token_bytes(m, t).decode("utf-8", "replace") for t in cell.candidates[:4]]
    more = f" +{n - len(shown)} more" if n > len(shown) else ""
    return f"⟦AMBIGUOUS pos {r.pos[i]}: {'|'.join(shown)}{more}⟧"


def report(r: Verdicts) -> dict:
    """Return a JSON report of open cells and duplicate groups."""
    used = sorted({g for cell in r.cells.values() for g in cell.groups})
    cells = [
        dict(asdict(c), pos=int(r.pos[i]), status=str(r.status[i]), token=int(r.ids[i]))
        for i, c in r.cells.items()
    ]
    return {
        "cells": len(r.pos),
        "status": status_counts(r),
        "cache_type": r.v_type,
        "open_cells": cells,
        "duplicate_groups": {str(g): [int(t) for t in r.table.groups[g]] for g in used},
    }
