"""Read a slot file's layer-0 V and return its verdicts."""

import numpy as np
from parse_state import parse

from recovery.engine_table import EngineTables
from recovery.verdicts import MARGIN_MIN, NOISE_REL, Verdicts, verdicts


def invert_file(tables: EngineTables, path: str, margin_min: float = MARGIN_MIN) -> Verdicts:
    """Return the verdicts for one slot file."""
    return invert_state(tables, parse(path, want_layers=(0,)), margin_min)


def invert_state(tables: EngineTables, st: dict, margin_min: float = MARGIN_MIN) -> Verdicts:
    """Return the verdicts for a parsed slot state, using the noise floor of its cache type."""
    s = next(x for x in st["streams"] if x["cell_count"])
    order = np.argsort(s["pos"], kind="stable")
    v_type = s["v_type"]
    table = tables.for_cache(v_type, s["n_rot_v"])
    r = verdicts(table, s["V"][0][order], s["pos"][order], NOISE_REL[v_type], margin_min)
    r.v_type, r.state = v_type, st
    return r
