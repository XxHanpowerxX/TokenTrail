"""Command line: python -m recovery {invert,acquire,score} ..."""

import argparse
import json
import os
import sys

from e1_transcript import render, transcript
from tt_common import Model

from recovery import REPO, score
from recovery.acquire import acquire_all
from recovery.engine_table import load
from recovery.render import report, transcript_ids
from recovery.slots import invert_file
from recovery.verdicts import resolve_with_e1, status_counts

DEFAULT_CACHE = os.path.join(REPO, "work", "engine_tables.npz")


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run one command; return the exit code."""
    ap = argparse.ArgumentParser(prog="python -m recovery", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("invert", help="print one slot file's transcript with open cells marked")
    p.add_argument("model")
    p.add_argument("slot")
    p.add_argument("--cache", default=DEFAULT_CACHE, help="engine table cache (.npz)")
    p.add_argument("--use-stored", action="store_true", help="resolve open cells from tokens[]")
    p.add_argument("--json", help="write the per-cell report here")

    p = sub.add_parser("acquire", help="make the cluster and mixed slot files with llama-server")
    p.add_argument("--poc", required=True, help="poc dir with models/ and third_party/")
    p.add_argument("--slots", required=True, help="output dir")
    p.add_argument("--port", type=int, default=8292)
    p.add_argument("--threads", type=int, default=16, help="16 was used for the recorded files")

    p = sub.add_parser("score", help="score PoC, cluster and mixed files; write scores.json")
    p.add_argument("--poc", required=True, help="poc dir with models/ and runs/")
    p.add_argument("--slots", required=True, help="dir with the acquired slot files")
    p.add_argument("--cache", default=DEFAULT_CACHE, help="engine table cache (.npz)")

    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    return {"invert": run_invert, "acquire": run_acquire, "score": run_score}[a.command](a)


def run_invert(a: argparse.Namespace) -> int:
    """Print one slot file's E2 transcript, optionally resolved with E1."""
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


def run_acquire(a: argparse.Namespace) -> int:
    """Acquire the four slot files."""
    acquire_all(a.poc, a.slots, a.port, a.threads)
    return 0


def run_score(a: argparse.Namespace) -> int:
    """Score everything, write scores.json and return 1 if a requirement fails."""
    m = Model(os.path.join(a.poc, "models", "qwen3-4b.gguf"))
    res, rows = score.score_all(
        m, load(m, a.cache), a.poc, a.slots, on_row=lambda row: print(row, flush=True)
    )
    score.write(res)
    fails = score.check(res, rows, *score.expected_poc_totals())
    print(f"wrote {score.OUT}; requirements {'FAILED: ' + '; '.join(fails) if fails else 'met'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
