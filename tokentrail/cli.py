"""Command line: tokentrail {ingest,recover,report} [--case NAME|DIR] ...  (no arguments: menu)

ingest   hash and record a session file, a folder or a disk/memory image (read-only), carve slots
recover  E1 (header + tokens[]) where ids are stored, cross-checked by E2; E2 (layer-0 V only) where not
report   examiner report: <case>/<case id>.html
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

from tokentrail import HOME, VERSION, tokens
from tokentrail.case import Case, inside, resolve, utc_now, write_json

SLOT_KINDS = ("llama_slot", "llama_session")


def sha256_file(path: str | Path, limit: int | None = None) -> str:
    """Return the SHA-256 of a file, or of its first `limit` bytes."""
    h, left = hashlib.sha256(), limit
    with open(path, "rb") as f:
        while left is None or left > 0:
            block = f.read(1 << 24 if left is None else min(1 << 24, left))
            if not block:
                break
            h.update(block)
            if left is not None:
                left -= len(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- ingest
def ingest(src: str | Path, case: Case, *, image: bool = False, verify: bool = True,
           evidence_type: str | None = None, first_name: str = "", last_name: str = "") -> dict:
    """Acquire one input into the case (read-only): hash, classify, carve, extract token history.
    Returns the manifest."""
    from tokentrail import acquire

    src = Path(src).resolve()
    if not src.exists():
        raise SystemExit(f"input not found: {src}")
    if inside(case.root, src) or (src.is_file() and inside(src, case.root)):
        raise SystemExit("the case folder must not be inside the evidence (or the evidence in the case)")
    case.create_if_missing(first_name, last_name)
    label, d = case.new_ingest_dir()
    man = acquire.acquire(src, out_dir=d / "carved", force_image=image, carve_full=True)
    for it in man["items"]:
        it["id"] = f"{label}-{it['id']}"
        if it["carved_path"]:
            it["carved_path"] = os.path.relpath(it["carved_path"], case.root).replace(os.sep, "/")
        if it["kind"] in SLOT_KINDS and it["extraction"]:
            try:
                tk = tokens.unpack(it["extraction"]["tokens"])
                it["extraction"]["token_format"] = tk["format"]
                it["extraction"]["n_token_ids"] = len(tk["ids"])
            except ValueError as e:
                it["notes"].append(f"token words not decodable: {e}")
    meta = case.meta()
    examiner = " ".join(x for x in (first_name.strip(), last_name.strip()) if x) or meta["examiner"]
    man.update(ingest=label, case_id=meta["case_id"], examiner=examiner, tool_version=VERSION,
               evidence_type=evidence_type or ("folder" if src.is_dir() else man["mode"]))
    if "input_sha256" in man and verify:
        after = sha256_file(src)
        man["input_sha256_after"] = after
        man["input_unchanged"] = after == man["input_sha256"]
        if not man["input_unchanged"]:
            print("WARNING: input hash changed during acquisition", file=sys.stderr)
    write_json(d / "manifest.json", man)
    case.log("ingest", {
        "ingest": label, "examiner": examiner, "input": str(src), "mode": man["mode"],
        "evidence_type": man["evidence_type"],
        "input_sha256": man.get("input_sha256"), "input_unchanged": man.get("input_unchanged"),
        "manifest_sha256": sha256_file(d / "manifest.json"),
        "items": [{"id": it["id"], "kind": it["kind"], "sha256": it["sha256"], "source": it["source"]}
                  for it in man["items"]],
    })
    return man


def cmd_ingest(a) -> int:
    """CLI wrapper of ingest()."""
    from tokentrail import acquire

    case = Case(resolve(a.case))
    first, last = a.first_name or "", a.last_name or ""
    if a.examiner and not (first or last):
        first, _, last = a.examiner.partition(" ")
    man = ingest(a.input, case, image=a.image, verify=a.verify, first_name=first, last_name=last)
    acquire._print_summary(man)
    print(f"\ncase: {case.root.name}  ({case.root})")
    print(f"manifest: {case.root / 'ingest' / man['ingest'] / 'manifest.json'}")
    return 0


# --------------------------------------------------------------------------- recover
def _slot_path(case: Case, it: dict) -> Path:
    return case.root / it["carved_path"] if it["carved_path"] else Path(it["source"])


def _verify(case: Case, it: dict) -> tuple[bool, str]:
    """Re-hash the item exactly as ingest hashed it (whole file, or the carved token slice)."""
    p = _slot_path(case, it)
    if not p.exists():
        return False, f"missing: {p}"
    if it["discovered_via"] == "carved":
        got = sha256_file(p, it["extraction"]["kv_blob_offset"] - it["offset"])
    else:
        got = sha256_file(p)
    return got == it["sha256"], got


def models_in_case(case: Case) -> list[str]:
    """Return the GGUF files ingest found on a file system."""
    return [it["source"] for it in case.items()
            if it["kind"] == "gguf_model" and it["discovered_via"] == "filesystem"]


def recover(case: Case, model_path: str, *, items: list[str] | None = None, method: str = "auto",
            cross_check: bool = True, cache: str | None = None, echo=print) -> list[dict]:
    """Recover a transcript for each slot item. Returns one summary per item.

    E1 reads only the header and tokens[] and looks each id up in the vocabulary. E2 ignores
    tokens[] and matches layer 0's V rows (all other layers are skipped) against the model's table.
    auto: E1 when tokens[] holds ids, else E2. With cross_check, a slot recovered by E1 is also run
    through E2 and every position where tokens[] disagrees with the KV cache is flagged.
    """
    case.require()
    todo = [it for it in case.items() if it["kind"] in SLOT_KINDS and (not items or it["id"] in items)]
    if not todo:
        raise SystemExit("no slot or session items in this case" + (" with those ids" if items else ""))

    import recovery  # noqa: F401  (puts poc/src on sys.path)
    from e1_transcript import render, transcript
    from tt_common import Model

    from tokentrail.layer0 import read_tokens

    model_path = os.path.abspath(model_path)
    m = Model(model_path)
    model = {"path": model_path, "sha256": sha256_file(model_path), "fingerprint": m.fingerprint()}
    cache = cache or str(HOME / "work" / f"{Path(model_path).stem}_engine_tables.npz")
    tables = []  # loaded once, on first E2

    def e2(path):
        from recovery.engine_table import load
        from recovery.slots import invert_state

        from tokentrail.layer0 import read_layer0_v

        if not tables:
            tables.append(load(m, cache))
        st = read_layer0_v(path)
        return invert_state(tables[0], st), st

    done = []
    for it in todo:
        res = {"item": it["id"], "kind": it["kind"], "source": it["source"],
               "discovered_via": it["discovered_via"], "offset": it["offset"], "mtime": it.get("mtime"),
               "item_sha256": it["sha256"], "model": model, "recovered_utc": utc_now(),
               "tool_version": VERSION}
        ok, got = _verify(case, it)
        res["hash_verified"] = ok
        path = _slot_path(case, it)
        try:
            if not ok:
                raise RuntimeError(f"hash check failed ({got}); evidence changed since ingest")
            tk = read_tokens(path)
            res["token_format"], ids = tk["format"], tk["ids"]
            res["e1_read_bytes"] = tk["read_bytes"]
            how = method if method != "auto" else ("e1" if ids else "e2")
            if how == "e1":
                if not ids:
                    raise RuntimeError("tokens[] holds no ids; use method e2")
                bad = [t for t in ids if not 0 <= t < m.n_vocab]
                if bad:
                    raise RuntimeError(f"{len(bad)} token ids outside the model vocabulary: wrong model?")
                turns = transcript(m, ids)
            else:
                r, st = e2(path)
                turns = _e2_turns(m, r, transcript)
                res["e2"] = _e2_summary(r, st)
            res.update(status="ok", method=how, n_tokens=len(ids), turns=turns, text=render(turns))
            if how == "e1" and cross_check:
                try:
                    r, st = e2(path)
                    res["cross_check"] = compare(r, ids)
                    for d in res["cross_check"]["differences"]:
                        d["stored_text"] = _piece(m, d["stored"])
                        d["kv_text"] = [_piece(m, t) for t in d["kv"]]
                    res["e2"] = _e2_summary(r, st)
                    if res["cross_check"]["disagree"]:
                        res["e2_turns"] = _e2_turns(m, r, transcript)
                        res["e2_text"] = render(res["e2_turns"])
                except Exception as e:
                    res["cross_check"] = {"status": "not possible", "reason": f"{type(e).__name__}: {e}"}
        except Exception as e:  # one bad item must not stop the rest
            res.update(status="failed", error=f"{type(e).__name__}: {e}")
        out = case.root / "recovered" / f"{it['id']}.json"
        write_json(out, res)
        if res["status"] == "ok":
            out.with_suffix(".txt").write_text(res["text"], encoding="utf-8")
        cc = res.get("cross_check")
        note = ""
        if cc:
            note = (f"  cross-check: {cc['disagree']} of {cc['compared']} positions disagree"
                    if cc.get("status") == "done" else f"  cross-check not possible ({cc['reason']})")
        echo(f"{it['id']:20s} {res['status']:7s} "
             + (res["method"].upper() + note if res["status"] == "ok" else res["error"]))
        done.append({"item": it["id"], "status": res["status"], "method": res.get("method"),
                     "error": res.get("error"), "hash_verified": ok,
                     "cross_check_disagree": (cc or {}).get("disagree"), "output_sha256": sha256_file(out)})
    case.log("recover", {"model": {k: model[k] for k in ("path", "sha256")}, "items": done})
    return done


def _piece(m, t: int) -> str:
    from tt_common import token_bytes

    return token_bytes(m, t).decode("utf-8", "replace")


def _e2_turns(m, r, transcript):
    from recovery.render import transcript_ids

    return transcript(*transcript_ids(m, r))


def _e2_summary(r, st) -> dict:
    from recovery.render import report

    return dict(report(r), read_bytes=st["read_bytes"], file_size=st["file_size"])


def compare(r, ids: list[int]) -> dict:
    """Position by position: does tokens[] agree with what layer 0 of the KV cache says?

    A confident cell must hold the stored token; an open cell must list it among its candidates.
    Stored positions without a cell (e.g. the last generated token) are not compared.
    """
    from recovery.verdicts import candidates

    diffs, compared = [], 0
    for i, p in enumerate(int(x) for x in r.pos):
        if p >= len(ids):
            continue
        compared += 1
        stored = int(ids[p])
        if r.ids[i] >= 0:
            if int(r.ids[i]) != stored:
                diffs.append({"pos": p, "stored": stored, "kv": [int(r.ids[i])], "kv_status": str(r.status[i])})
        else:
            cand = candidates(r.table, r.cells[i])
            if stored not in cand:
                diffs.append({"pos": p, "stored": stored, "kv": sorted(cand)[:8], "kv_status": str(r.status[i])})
    return {"status": "done", "cells": int(len(r.pos)), "stored_ids": len(ids), "compared": compared,
            "agree": compared - len(diffs), "disagree": len(diffs), "differences": diffs[:200],
            "stored_without_cell": max(0, len(ids) - compared)}


def cmd_recover(a) -> int:
    """CLI wrapper of recover()."""
    case = Case(resolve(a.case))
    case.require()
    model = a.model
    if not model:
        found = models_in_case(case)
        if len(found) != 1:
            raise SystemExit("pass --model <file.gguf>"
                             + (f"; ingest found several: {', '.join(found)}" if found else ""))
        model = found[0]
    done = recover(case, model, items=a.item, method=a.method, cross_check=a.cross_check, cache=a.cache)
    return 0 if all(d["status"] == "ok" for d in done) else 1


# --------------------------------------------------------------------------- report
def report(case: Case) -> Path:
    """Write <case>/<case id>.html and return its path."""
    from tokentrail.report_html import build, render

    case.require()
    out = case.root / f"{case.meta()['case_id']}.html"
    out.write_text(render(build(case)), encoding="utf-8")
    case.log("report", {out.name: sha256_file(out)})
    return out


def cmd_report(a) -> int:
    """CLI wrapper of report()."""
    print(f"wrote {report(Case(resolve(a.case)))}")
    return 0


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one subcommand."""
    ap = argparse.ArgumentParser(prog="tokentrail", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"tokentrail {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="hash and record a file, folder or image; carve slots")
    p.add_argument("input", help="session/slot file, folder, or raw disk/memory image")
    p.add_argument("--case", help="case name (case01, under case/) or folder path; default: a new caseNN")
    p.add_argument("--image", action="store_true", help="carve a single file even if it is itself a slot")
    p.add_argument("--first-name", help="examiner first name (first ingest of a case)")
    p.add_argument("--last-name", help="examiner last name (first ingest of a case)")
    p.add_argument("--examiner", help="examiner full name, instead of --first-name/--last-name")
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip re-hashing a file input after acquisition")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("recover", help="E1 from token ids, E2 where they are missing")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.add_argument("--model", help="matching GGUF (default: the one GGUF found by ingest)")
    p.add_argument("--item", action="append", help="item id to recover (repeatable; default all slots)")
    p.add_argument("--method", choices=["auto", "e1", "e2"], default="auto",
                   help="auto: E1 when token ids are stored, else E2")
    p.add_argument("--no-cross-check", dest="cross_check", action="store_false",
                   help="skip checking E1's tokens[] against the KV cache with E2")
    p.add_argument("--cache", help="E2 table cache (default work/<model stem>_engine_tables.npz)")
    p.set_defaults(func=cmd_recover)

    p = sub.add_parser("report", help="write <case>/<case id>.html")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return a.func(a)
