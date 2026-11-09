"""Command line: tokentrail {ingest,recover,report} [--case NAME|DIR] ...  (no arguments: menu)

ingest   hash and record a session file, a folder or a disk/memory image (read-only), carve slots
recover  model check, then E1 (tokens[] only) and E2 (layer-0 KV cache only), compared
report   examiner report: <case>/<case id>.html, with keyword hits in the transcripts (and evidence)
"""

import argparse
import hashlib
import os
import sys
from pathlib import Path

from tokentrail import HOME, VERSION
from tokentrail.case import Case, inside, resolve, utc_now, write_json

SLOT_KINDS = ("llama_slot", "llama_session")
# Small app records copied into the case; slot files and models stay where they are
COLLECT_KINDS = ("app_log", "cli_history", "sqlite_db", "sqlite_wal", "lmstudio_json")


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
           evidence_type: str | None = None, first_name: str = "", last_name: str = "",
           mem_scan: bool = False, no_db: bool = False, scan_options: dict | None = None) -> dict:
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
    man = acquire.acquire(src, out_dir=d / "carved", force_image=image, carve_full=True,
                          mem_scan=mem_scan, skip_db=no_db, collect_kinds=COLLECT_KINDS,
                          **(scan_options or {}))
    for it in man["items"]:
        it["id"] = f"{label}-{it['id']}"
        for key in ("carved_path", "collected_path"):
            if it[key]:
                it[key] = os.path.relpath(it[key], case.root).replace(os.sep, "/")
    if man["mode"].startswith("image-carve"):
        _exact_lengths(case, man, src)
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


def _carver():
    """scripts/carve_and_verify.py (exact slot lengths), importable from the repo and the .exe."""
    scripts = str(HOME / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import carve_and_verify

    return carve_and_verify


def _exact_lengths(case: Case, man: dict, src: Path) -> None:
    """Cut each carved ggsq slot at its exact end, found by walking its layout (header, tokens[],
    cells, every layer's K and V). A slot whose KV cache is cut or overwritten keeps the region up to
    the next signature, so E2 can still use its complete layer-0 rows. Signature hits inside an
    already carved slot are dropped."""
    import mmap

    carver = _carver()
    slots = sorted((it for it in man["items"] if it["kind"] == "llama_slot" and it["carved_path"]),
                   key=lambda it: it["offset"])
    covered_until, drop = -1, set()
    with open(src, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for it in slots:
            if it["offset"] < covered_until:
                drop.add(it["id"])
                continue
            info = carver.measure_ggsq_slot(mm, it["offset"])
            if info is None:
                it["notes"].append("slot structure not valid (version, sizes); kept to the next signature")
                continue
            path = case.root / it["carved_path"]
            it["kv_intact"] = info["kv_intact"]
            if info["kv_intact"]:
                os.truncate(path, info["size"])
                it["size"], it["exact_length"] = info["size"], True
                covered_until = info["end_offset"]
            else:
                it["exact_length"] = False
                it["notes"].append(f"KV cache cut or overwritten ({info['truncation_reason']}); "
                                   "kept to the next signature for E2")
            it["carved_sha256"] = sha256_file(path)
    if drop:
        for it in slots:
            if it["id"] in drop:  # our own carved copy, not evidence
                (case.root / it["carved_path"]).unlink(missing_ok=True)
        man["items"] = [it for it in man["items"] if it["id"] not in drop]
        man["dropped_inside_slots"] = sorted(drop)
        man["item_count"] = len(man["items"])
        counts = {}
        for it in man["items"]:
            counts[it["kind"]] = counts.get(it["kind"], 0) + 1
        man["counts_by_kind"] = counts


def cmd_ingest(a) -> int:
    """CLI wrapper of ingest()."""
    from tokentrail import acquire

    case = Case(resolve(a.case))
    first, last = a.first_name or "", a.last_name or ""
    if a.examiner and not (first or last):
        first, _, last = a.examiner.partition(" ")
    options = {"min_run": a.min_run, "vocab_size": a.vocab_size}
    if a.anchor_token:
        options["anchors"] = {t: "user-supplied" for t in a.anchor_token}
    man = ingest(a.input, case, image=a.image, verify=a.verify, first_name=first, last_name=last,
                 mem_scan=a.mem_scan, no_db=a.no_db, scan_options=options)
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
        got = sha256_file(p, it.get("hashed_bytes")
                          or it["extraction"]["kv_blob_offset"] - it["offset"])
    else:
        got = sha256_file(p)
    return got == it["sha256"], got


def models_in_case(case: Case) -> list[str]:
    """Return the GGUF files ingest found on a file system."""
    return [it["source"] for it in case.items()
            if it["kind"] == "gguf_model" and it["discovered_via"] == "filesystem"]


def model_candidates(case: Case, models: list[str] | str | None) -> list[str]:
    """Return the GGUF files to check a slot against: those given (files or folders) and the ones
    ingest found in the evidence, without duplicates."""
    from recovery.fingerprint import model_files

    given = [models] if isinstance(models, str) else list(models or [])
    out = []
    for p in [f for g in given for f in model_files(g)] + models_in_case(case):
        p = os.path.abspath(p)
        if p not in out and os.path.isfile(p):
            out.append(p)
    return out


def check_model(slot: Path, candidates: list[str], allow_same_model: bool) -> dict:
    """Name the model file that made the slot (recovery/fingerprint.py).

    Returns {path, label, verified, warning, v_gap, k_gap, tokens_from, slot_shape, candidates}, every
    candidate with its label, gaps and reason. Raises NoModelMatch (with .record) to refuse.
    """
    from recovery.fingerprint import EXACT, NoModelMatch, fingerprint, select

    def record(fp, best=None, warning="", kv_only=False):
        cands = [{k: c.get(k) for k in ("path", "label", "v_gap", "k_gap", "max_gap", "cells",
                                        "tokens_from", "reason")} for c in fp["candidates"]]
        best = best or {}
        return {"path": best.get("path"), "label": best.get("label", "no_match"),
                "verified": best.get("label") == EXACT, "warning": warning,
                "v_gap": best.get("v_gap"), "k_gap": best.get("k_gap"),
                "tokens_from": best.get("tokens_from"), "kv_only": kv_only,
                "slot_shape": fp.get("shape", {}), "candidates": cands}

    try:
        fp, kv_only = fingerprint(str(slot), candidates), False
        try:
            best, warning = select(fp, allow_same_model)
        except NoModelMatch:  # tokens[] may be edited: name the model from the KV cache alone
            fp, kv_only = fingerprint(str(slot), candidates, use_tokens=False), True
            best, warning = select(fp, allow_same_model)
    except NoModelMatch as e:
        e.record = record(fp, kv_only=kv_only)
        raise
    except Exception as e:  # a session file (ggsn) or a damaged slot cannot be fingerprinted
        why = f"{type(e).__name__}: {e}"
        if len(candidates) != 1:
            err = NoModelMatch(f"the model check cannot read this slot ({why}); give the one model file")
            err.record = {"label": "not checked", "reason": why, "candidates": []}
            raise err from None
        return {"path": candidates[0], "label": "not checked", "verified": False,
                "warning": f"model not checked: {why}", "reason": why, "candidates": []}
    return record(fp, best, warning, kv_only)


def model_shape(m) -> dict:
    """The model file's shape and quantisation, from its GGUF header."""
    import gguf

    out = m.fingerprint()
    ft = m._i("general.file_type")
    try:
        out["file_type"] = gguf.LlamaFileType(ft).name.removeprefix("MOSTLY_") if ft is not None else None
    except ValueError:
        out["file_type"] = str(ft)
    return out


def recover(case: Case, models: list[str] | str | None = None, *, items: list[str] | None = None,
            method: str = "both", allow_same_model: bool = False, cache: str | None = None,
            echo=print) -> list[dict]:
    """Recover each slot item with E1 and E2, two separate methods. Returns one summary per item.

    The model file is named first by the fingerprint (recovery/fingerprint.py); a file that did not
    make the slot is refused. E1 reads only tokens[] and the GGUF vocabulary. E2 ignores tokens[]
    and matches layer 0's V rows (K rows: a consistency check) against a table from the GGUF
    weights. method "both" runs each that has data; where both succeed they are compared.
    """
    case.require()
    todo = [it for it in case.items() if it["kind"] in SLOT_KINDS and (not items or it["id"] in items)]
    if not todo:
        raise SystemExit("no slot or session items in this case" + (" with those ids" if items else ""))

    import recovery  # noqa: F401  (puts poc/src on sys.path)
    import recovery.fingerprint

    # V tables in work/engine_tables/ next to the repo or the .exe (not the .exe's temporary folder)
    recovery.fingerprint.TABLES_DIR = str(HOME / "work" / "engine_tables")
    candidates = model_candidates(case, models)
    if not candidates:
        raise SystemExit("no model file: give a .gguf file or a folder of them")
    loaded = {}  # path -> (Model, sha256)

    def model(path):
        from tt_common import Model

        if path not in loaded:
            loaded[path] = (Model(path), sha256_file(path))
        return loaded[path]

    done = []
    for it in todo:
        res = {"item": it["id"], "kind": it["kind"], "source": it["source"],
               "discovered_via": it["discovered_via"], "offset": it["offset"], "mtime": it.get("mtime"),
               "item_sha256": it["sha256"], "recovered_utc": utc_now(), "tool_version": VERSION}
        ok, got = _verify(case, it)
        res["hash_verified"] = ok
        path = _slot_path(case, it)
        try:
            if not ok:
                raise RuntimeError(f"hash check failed ({got}); evidence changed since ingest")
            fp = check_model(path, candidates, allow_same_model)
            m, sha = model(fp["path"])
            res["model"] = {"path": fp["path"], "sha256": sha, "shape": model_shape(m), "check": fp}
            if method in ("both", "e1"):
                res["e1"] = run_e1(m, path)
            if method in ("both", "e2"):
                res["e2"] = run_e2(m, sha, path, cache)
            e1, e2 = res.get("e1", {}), res.get("e2", {})
            if e1.get("status") == "ok" and e2.get("status") == "ok":
                res["comparison"] = compare(m, e2.pop("_verdicts"), e1["ids"])
            e2.pop("_verdicts", None)
            shown = "e1" if e1.get("status") == "ok" else "e2" if e2.get("status") == "ok" else None
            if shown is None:
                raise RuntimeError("; ".join(f"{k.upper()}: {res[k]['error']}" for k in ("e1", "e2")
                                             if k in res and res[k].get("error")) or "nothing to recover")
            res.update(status="ok", shown=shown, turns=res[shown]["turns"], text=res[shown]["text"])
        except Exception as e:  # one bad item (or a refused model) must not stop the rest
            res.update(status="failed", error=f"{type(e).__name__}: {e}")
            if getattr(e, "record", None):
                res["model_check"] = e.record
        res.get("e1", {}).pop("ids", None)  # the ids are in the manifest
        out = case.root / "recovered" / f"{it['id']}.json"
        write_json(out, res)
        if res["status"] == "ok":
            out.with_suffix(".txt").write_text(res["text"], encoding="utf-8")
        echo(_line(res))
        cmp_ = res.get("comparison") or {}
        done.append({"item": it["id"], "status": res["status"], "error": res.get("error"),
                     "e1": res.get("e1", {}).get("status"), "e2": res.get("e2", {}).get("status"),
                     "model": (res.get("model") or {}).get("path"), "hash_verified": ok,
                     "disagree": cmp_.get("disagree"), "output_sha256": sha256_file(out)})
    case.log("recover", {"candidates": candidates, "method": method,
                         "allow_same_model": allow_same_model, "items": done})
    return done


def _line(res: dict) -> str:
    """One console line per item."""
    if res["status"] != "ok":
        return f"{res['item']:20s} failed  {res['error']}"
    parts = []
    for k in ("e1", "e2"):
        r = res.get(k)
        if r:
            cut = " (cut short)" if r.get("truncated") else ""
            parts.append(f"{k.upper()} {r['status']}{cut}")
    c = res.get("comparison")
    if c:
        parts.append(f"E1 vs E2: {c['disagree']} of {c['compared']} positions differ")
    w = res["model"]["check"].get("warning")
    return f"{res['item']:20s} ok      " + " | ".join(parts) + (f"  [{w}]" if w else "")


def run_e1(m, path: Path) -> dict:
    """E1: tokens[] only, each id looked up in the GGUF vocabulary."""
    from e1_transcript import render, transcript

    from tokentrail.layer0 import read_tokens

    try:
        tk = read_tokens(path)
        ids = tk["ids"]
        out = {"token_format": tk["format"], "n_tokens": len(ids), "read_bytes": tk["read_bytes"],
               "truncated": tk["truncated"]}
        if not ids:
            return dict(out, status="no data", error="tokens[] holds no ids")
        bad = [t for t in ids if not 0 <= t < m.n_vocab]
        if bad:
            return dict(out, status="failed", error=f"{len(bad)} token ids outside the vocabulary")
        turns = transcript(m, ids)
        return dict(out, status="ok", ids=ids, turns=turns, text=render(turns))
    except Exception as e:
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"}


def run_e2(m, sha: str, path: Path, cache: str | None) -> dict:
    """E2: layer-0 KV only; V rows matched to the model's table, K rows recomputed as a check."""
    from e1_transcript import render, transcript
    from recovery.engine_table import load
    from recovery.fingerprint import tables_path
    from recovery.render import report, transcript_ids
    from recovery.slots import invert_state

    from tokentrail.layer0 import read_layer0

    try:
        st = read_layer0(path)
        r = invert_state(load(m, cache or tables_path(sha), sha), st)
        turns = transcript(*transcript_ids(m, r))
        rep = report(r)
        verdicts = rep.pop("status")
        return dict(rep, status="ok", verdicts=verdicts, turns=turns, text=render(turns), _verdicts=r,
                    read_bytes=st["read_bytes"], file_size=st["file_size"],
                    cells_total=st["cells_total"], cells_read=st["cells_read"],
                    truncated=st["truncated"], k_check=k_check(m, r, st["streams"][0]))
    except Exception as e:
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"}


def k_check(m, r, stream: dict) -> dict:
    """Recompute layer-0 K for each confident cell's token and compare it with the stored K row."""
    import numpy as np
    from recovery.engine_table import to_cache
    from recovery.fingerprint import rel_gap, simulate_kv
    from recovery.verdicts import NOISE_REL

    if 0 not in stream["K"]:
        return {"status": "not possible", "reason": "layer-0 K rows are not in the file"}
    try:
        order = np.argsort(stream["pos"], kind="stable")  # r is in position order
        k_rows = stream["K"][0][order]
        sel = np.flatnonzero(r.ids >= 0)
        if not len(sel):
            return {"status": "not possible", "reason": "no confident cell"}
        _, k = simulate_kv(m, r.ids[sel], r.pos[sel])
        gap = rel_gap(k_rows[sel], to_cache(k, stream["k_type"], stream["n_rot_k"]))
        agree = int((gap <= NOISE_REL[stream["k_type"]]).sum())
        return {"status": "done", "checked": int(len(sel)), "agree": agree,
                "median_gap": float(np.median(gap))}
    except Exception as e:
        return {"status": "not possible", "reason": f"{type(e).__name__}: {e}"}


def compare(m, r, ids: list[int]) -> dict:
    """Position by position: does E1 (tokens[]) agree with E2 (layer 0 of the KV cache)?

    A confident cell must hold the stored token; an open cell must list it among its candidates.
    Stored positions without a cell (e.g. the last generated token) are not compared.
    """
    from recovery.verdicts import candidates
    from tt_common import token_bytes

    def piece(t):
        return token_bytes(m, t).decode("utf-8", "replace")

    diffs, compared = [], 0
    for i, p in enumerate(int(x) for x in r.pos):
        if p >= len(ids):
            continue
        compared += 1
        stored = int(ids[p])
        if r.ids[i] >= 0:
            kv = [int(r.ids[i])] if int(r.ids[i]) != stored else None
        else:
            cand = candidates(r.table, r.cells[i])
            kv = None if stored in cand else sorted(cand)[:8]
        if kv is not None:
            diffs.append({"pos": p, "stored": stored, "kv": kv, "kv_status": str(r.status[i]),
                          "stored_text": piece(stored), "kv_text": [piece(t) for t in kv]})
    return {"status": "done", "cells": int(len(r.pos)), "stored_ids": len(ids), "compared": compared,
            "agree": compared - len(diffs), "disagree": len(diffs), "differences": diffs[:200],
            "stored_without_cell": max(0, len(ids) - compared)}


def cmd_recover(a) -> int:
    """CLI wrapper of recover()."""
    case = Case(resolve(a.case))
    case.require()
    done = recover(case, a.model, items=a.item, method=a.method, allow_same_model=a.allow_same_model,
                   cache=a.cache)
    return 0 if all(d["status"] == "ok" for d in done) else 1


# --------------------------------------------------------------------------- report
def report(case: Case, keywords: list[str] | None = None, raw: bool = False) -> Path:
    """Write <case>/<case id>.html and return its path. With keywords, search the recovered
    transcripts (and with raw, the evidence bytes) first and show the hits in the report."""
    from tokentrail.report_html import build, render
    from tokentrail.search import search

    case.require()
    found = search(case, keywords, raw=raw) if keywords else None
    out = case.root / f"{case.meta()['case_id']}.html"
    out.write_text(render(build(case, found)), encoding="utf-8")
    case.log("report", {out.name: sha256_file(out)})
    return out


def cmd_report(a) -> int:
    """CLI wrapper of report()."""
    words = list(a.keyword or [])
    if a.keywords_file:
        words += Path(a.keywords_file).read_text(encoding="utf-8").splitlines()
    words = [w.strip() for w in words if w.strip()]
    print(f"wrote {report(Case(resolve(a.case)), words, raw=a.raw)}")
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
    p.add_argument("--mem-scan", action="store_true",
                   help="memory image or process dump: also find token arrays and chat text")
    p.add_argument("--vocab-size", type=int, default=262_144,
                   help="the model's vocabulary size, for --mem-scan (Qwen 151936)")
    p.add_argument("--min-run", type=int, default=16, help="shortest token array to report")
    p.add_argument("--anchor-token", type=int, action="append", metavar="ID",
                   help="chat-template token that starts a token array (repeatable)")
    p.add_argument("--no-db", action="store_true",
                   help="do not read or hash SQLite databases (for real machines)")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("recover", help="E1 (tokens[]) and E2 (layer-0 KV cache), model checked first")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.add_argument("--model", action="append",
                   help="GGUF file or folder of them (repeatable); the GGUFs ingest found are added")
    p.add_argument("--item", action="append", help="item id to recover (repeatable; default all slots)")
    p.add_argument("--method", choices=["both", "e1", "e2"], default="both",
                   help="both (default): each method that has data, compared where both succeed")
    p.add_argument("--allow-same-model", action="store_true",
                   help="accept another file of the same model when the exact file is not available")
    p.add_argument("--cache", help="E2 table file (default work/engine_tables/<model sha256[:16]>.npz)")
    p.set_defaults(func=cmd_recover)

    p = sub.add_parser("report", help="write <case>/<case id>.html, with keyword hits if given")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.add_argument("--keyword", "-k", action="append", help="keyword to search for (repeatable)")
    p.add_argument("--keywords-file", help="text file with one keyword per line")
    p.add_argument("--raw", action="store_true",
                   help="also search the raw evidence bytes (UTF-8 and UTF-16LE; slow on large images)")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return a.func(a)
