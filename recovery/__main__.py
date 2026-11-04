"""Command line: python -m recovery <model.gguf> <slot.bin> [--use-stored] [--json out.json]."""

import argparse
import json
import os
import sys

from e1_transcript import render, transcript
from tt_common import Model

from recovery import REPO
from recovery.engine_table import load
from recovery.render import report, transcript_ids
from recovery.slots import invert_file
from recovery.verdicts import resolve_with_e1, status_counts


def main(argv: list[str] | None = None) -> int:
    """Print one slot file's E2 transcript with open cells marked, optionally resolved with E1."""
    ap = argparse.ArgumentParser(prog="python -m recovery", description=main.__doc__)
    ap.add_argument("model")
    ap.add_argument("slot")
    ap.add_argument("--cache", default=os.path.join(REPO, "work", "engine_tables.npz"))
    ap.add_argument("--use-stored", action="store_true", help="resolve open cells from tokens[]")
    ap.add_argument("--json", help="write the per-cell report here")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    m = Model(a.model)
    r = invert_file(load(m, a.cache), a.slot)
    if a.use_stored:
        r = resolve_with_e1(r, r.state["tokens"])
    print(f"cells={len(r.ids)} cache={r.v_type} {status_counts(r)} min margin={r.margin.min():.3f}")
    print(render(transcript(*transcript_ids(m, r))))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report(r), f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
