"""Key check: recompute each cell's layer-0 K and V from its token and compare with the cache.

Method, cutoffs and limits: recovery/README.md, "Key check".
"""

import numpy as np

from recovery.fingerprint import kv_gaps

# Largest gap of a correct token (4.5e-4 F16, 1.1e-3 q8_0), rounded up. experiments/key_check/
CUTOFF = {"F16": 1e-3, "Q8_0": 2e-3}


def key_check(m, st: dict, ids: np.ndarray) -> tuple[int, list[int]]:
    """Return how many cells were checked and the positions that fail.

    ids[p] is the token claimed at position p, or -1 for none. A pass means the cache is
    consistent with the token, not that no other token is.
    """
    s = next(x for x in st["streams"] if x["cell_count"])
    pos = s["pos"]
    cells = np.flatnonzero(pos < len(ids))
    cells = cells[ids[pos[cells]] >= 0]
    v, k = kv_gaps(m, s, ids[pos[cells]], cells)
    bad = (v > CUTOFF[s["v_type"]]) | (k > CUTOFF[s["k_type"]])
    return len(cells), sorted(pos[cells][bad].tolist())
