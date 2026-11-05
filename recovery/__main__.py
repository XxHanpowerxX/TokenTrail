"""Command line: python -m recovery <model.gguf | models dir> <slot.bin> [options]."""

import argparse
import json
import sys
from dataclasses import asdict

from e1_transcript import render, transcript
from tt_common import Model, sha256_file

from recovery.engine_table import load
from recovery.fingerprint import (
    Match,
    NoModelMatch,
    describe,
    fingerprint,
    model_files,
    select,
    tables_path,
)
from recovery.render import report, transcript_ids
from recovery.slots import invert_file
from recovery.verdicts import resolve_with_e1, status_counts


def main(argv: list[str] | None = None) -> int:
    """Check which model file made a slot, then print its E2 transcript with open cells marked."""
    ap = argparse.ArgumentParser(prog="python -m recovery", description=main.__doc__)
    ap.add_argument("model", help="model GGUF, or a folder of GGUFs to choose from")
    ap.add_argument("slot")
    ap.add_argument("--cache", help="V table file (default work/engine_tables/<sha256[:16]>.npz)")
    ap.add_argument("--use-stored", action="store_true", help="resolve open cells from tokens[]")
    ap.add_argument("--json", help="write the fingerprint and per-cell report here")
    ap.add_argument(
        "--allow-same-model",
        action="store_true",
        help="if no exact file matches, recover with another file of the same model (warns)",
    )
    ap.add_argument(
        "--fingerprint-only", action="store_true", help="identify the model file and stop"
    )
    ap.add_argument(
        "--kv-only", action="store_true", help="fingerprint from the KV cache alone, not tokens[]"
    )
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    fp = fingerprint(a.slot, model_files(a.model), use_tokens=not a.kv_only)
    print("\n".join(describe(fp)))
    out = {"fingerprint": fp.to_dict()}
    try:
        sel = select(fp, a.allow_same_model)
    except NoModelMatch as e:
        print(f"refused: {e}", file=sys.stderr)
        _write(a.json, {**out, "model": None, "refused": str(e)})
        return 2
    sha = sha256_file(sel.path)
    out["model"] = dict(asdict(sel), sha256=sha)
    print(f"model: {sel.path} ({sel.match}, sha256 {sha})")
    if sel.warning:
        print(sel.warning)
    if a.fingerprint_only:
        _write(a.json, out)
        return 0
    m = Model(sel.path)
    r = invert_file(load(m, a.cache or tables_path(sha), sha), a.slot)
    if a.use_stored:
        r = resolve_with_e1(r, r.state["tokens"])
    print(f"cells={len(r.ids)} cache={r.v_type} {status_counts(r)} min margin={r.margin.min():.3f}")
    print(render(transcript(*transcript_ids(m, r))))
    if sel.match != Match.EXACT or sel.tied:
        print(sel.warning)  # repeated after the transcript, where it is read
    _write(a.json, {**out, **report(r)})
    return 0


def _write(path: str | None, data: dict) -> None:
    if path:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
