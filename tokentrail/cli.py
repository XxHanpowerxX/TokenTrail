"""Command line: python -m tokentrail {ingest,recover,report} [--case NAME|DIR] ...

ingest   hash and record a session file, a folder or a disk/memory image (read-only), carve slots
recover  E1 transcript from the stored token ids; E2 (layer-0 V) where the ids are missing
report   examiner report (Markdown + JSON) with evidence, timeline, transcripts and the action log
"""

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from pathlib import Path

from tokentrail import VERSION, tokens
from tokentrail.case import Case, inside, resolve, utc_now, write_json

SLOT_KINDS = ("llama_slot", "llama_session")
REPO = Path(__file__).resolve().parent.parent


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
def cmd_ingest(a) -> int:
    """Acquire one input into the case: hash, classify, carve, extract token history."""
    from tokentrail import acquire

    src, case = Path(a.input).resolve(), Case(resolve(a.case))
    if not src.exists():
        raise SystemExit(f"input not found: {src}")
    if inside(case.root, src) or (src.is_file() and inside(src, case.root)):
        raise SystemExit("the case folder must not be inside the evidence (or the evidence in the case)")
    case.create_if_missing(a.examiner)
    label, d = case.new_ingest_dir()
    man = acquire.acquire(src, out_dir=d / "carved", force_image=a.image, carve_full=True)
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
    man.update(ingest=label, case_id=case.meta()["case_id"], examiner=case.meta()["examiner"],
               tool_version=VERSION)
    if "input_sha256" in man and a.verify:
        after = sha256_file(src)
        man["input_sha256_after"] = after
        man["input_unchanged"] = after == man["input_sha256"]
        if not man["input_unchanged"]:
            print("WARNING: input hash changed during acquisition", file=sys.stderr)
    write_json(d / "manifest.json", man)
    case.log("ingest", {
        "ingest": label, "input": str(src), "mode": man["mode"],
        "input_sha256": man.get("input_sha256"), "input_unchanged": man.get("input_unchanged"),
        "manifest_sha256": sha256_file(d / "manifest.json"),
        "items": [{"id": it["id"], "kind": it["kind"], "sha256": it["sha256"], "source": it["source"]}
                  for it in man["items"]],
    })
    acquire._print_summary(man)
    print(f"\ncase: {case.root.name}  ({case.root})")
    print(f"manifest: {d / 'manifest.json'}")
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


def _pick_model(case: Case, model: str | None) -> str:
    if model:
        return model
    found = [it["source"] for it in case.items()
             if it["kind"] == "gguf_model" and it["discovered_via"] == "filesystem"]
    if len(found) == 1:
        return found[0]
    raise SystemExit("pass --model <file.gguf>"
                     + (f"; ingest found several: {', '.join(found)}" if found else ""))


def cmd_recover(a) -> int:
    """Recover a transcript for each slot item: E1 from token ids, else E2 from layer-0 V."""
    case = Case(resolve(a.case))
    case.require()
    items = [it for it in case.items() if it["kind"] in SLOT_KINDS and (not a.item or it["id"] in a.item)]
    if not items:
        raise SystemExit("no slot or session items in this case" + (" with those ids" if a.item else ""))

    import recovery  # noqa: F401  (puts poc/src on sys.path)
    from e1_transcript import render, transcript
    from tt_common import Model

    model_path = os.path.abspath(_pick_model(case, a.model))
    m = Model(model_path)
    model = {"path": model_path, "sha256": sha256_file(model_path), "fingerprint": m.fingerprint()}
    cache = a.cache or str(REPO / "work" / f"{Path(model_path).stem}_engine_tables.npz")
    tables, done = None, []
    for it in items:
        res = {"item": it["id"], "kind": it["kind"], "source": it["source"],
               "discovered_via": it["discovered_via"], "offset": it["offset"],
               "item_sha256": it["sha256"], "model": model, "recovered_utc": utc_now(),
               "tool_version": VERSION}
        ok, got = _verify(case, it)
        res["hash_verified"] = ok
        try:
            if not ok:
                raise RuntimeError(f"hash check failed ({got}); evidence changed since ingest")
            tk = tokens.unpack(it["extraction"]["tokens"])
            res["token_format"], ids = tk["format"], tk["ids"]
            method = a.method if a.method != "auto" else ("e1" if ids else "e2")
            if method == "e1":
                if not ids:
                    raise RuntimeError("no stored token ids; use --method e2")
                bad = [t for t in ids if not 0 <= t < m.n_vocab]
                if bad:
                    raise RuntimeError(f"{len(bad)} token ids outside the model vocabulary: wrong model?")
                turns = transcript(m, ids)
            else:
                import numpy as np
                from recovery.engine_table import load
                from recovery.render import report, transcript_ids
                from recovery.slots import invert_file
                from recovery.verdicts import resolve_with_e1

                tables = tables or load(m, cache)
                r = invert_file(tables, str(_slot_path(case, it)))
                if a.use_stored and ids:
                    r = resolve_with_e1(r, np.array(ids))
                turns = transcript(*transcript_ids(m, r))
                res["e2"] = report(r)
            res.update(status="ok", method=method, n_tokens=len(ids),
                       turns=turns, text=render(turns))
        except Exception as e:  # one bad item must not stop the rest
            res.update(status="failed", error=f"{type(e).__name__}: {e}")
        out = case.root / "recovered" / f"{it['id']}.json"
        write_json(out, res)
        if res["status"] == "ok":
            out.with_suffix(".txt").write_text(res["text"], encoding="utf-8")
        line = res.get("method", "-") if res["status"] == "ok" else res["error"]
        print(f"{it['id']:20s} {res['status']:7s} {line}")
        done.append({"item": it["id"], "status": res["status"], "method": res.get("method"),
                     "error": res.get("error"), "hash_verified": ok, "output_sha256": sha256_file(out)})
    case.log("recover", {"model": {k: model[k] for k in ("path", "sha256")}, "items": done})
    return 0 if all(d["status"] == "ok" for d in done) else 1


# --------------------------------------------------------------------------- report
LIMITS = [
    "E2 is validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793 (recovery/README.md).",
    "Session files (ggsn) are recovered from their token ids only; E2 reads slot files (ggsq v4).",
    "Memory recovery is best-effort: with GPU offload the KV cache sits in GPU memory, which RAM "
    "acquisition does not capture. Carved KV extents end at the next signature hit, not a recorded length.",
    "Not implemented yet: keyword search, cross-check against application logs, Ollama / LM Studio "
    "specific parsers, carving of deleted files from filesystem metadata.",
]


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return _dt.datetime.fromtimestamp(epoch, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_report(case: Case) -> dict:
    """Collect the case into one report dict."""
    intact, broken = case.verify_log()
    actions = case.actions()
    timeline = []
    for it in case.items():
        for k, what in (("mtime", "modified"), ("ctime", "changed (ctime)"), ("atime", "accessed")):
            if it.get(k) is not None:
                timeline.append({"utc": _iso(it[k]), "source": "filesystem", "event": f"{it['id']} {what}",
                                 "detail": it["source"]})
    for x in actions:
        timeline.append({"utc": x["utc"], "source": "action log", "event": x["action"],
                         "detail": x["user"] + "@" + x["host"]})
    timeline.sort(key=lambda e: e["utc"] or "")
    return {
        "case": case.meta(), "generated_utc": utc_now(), "tool_version": VERSION,
        "action_log": {"entries": len(actions), "chain_intact": intact, "first_broken_line": broken},
        "ingests": [{k: m.get(k) for k in ("ingest", "input", "mode", "input_size", "input_sha256",
                                           "input_unchanged", "acquired_utc", "counts_by_kind")}
                    for m in case.manifests()],
        "evidence": [{k: it.get(k) for k in ("id", "kind", "discovered_via", "source", "offset",
                                             "size", "sha256", "carved_path")} for it in case.items()],
        "recovered": [{k: r.get(k) for k in ("item", "status", "method", "error", "hash_verified",
                                             "token_format", "n_tokens", "model", "recovered_utc",
                                             "turns", "text")}
                      | ({"e2_status": r["e2"]["status"], "e2_cache_type": r["e2"]["cache_type"]}
                         if "e2" in r else {})
                      for r in case.recovered()],
        "timeline": timeline, "limitations": LIMITS,
    }


def render_md(rep: dict) -> str:
    """Render the report dict as Markdown."""
    c, log = rep["case"], rep["action_log"]
    L = [f"# TokenTrail examiner report: {c['case_id']}", "",
         f"Examiner: {c['examiner']} | case created {c['created_utc']} | report generated "
         f"{rep['generated_utc']} | tokentrail {rep['tool_version']}", "",
         f"Action log: {log['entries']} entries, hash chain "
         + ("intact" if log["chain_intact"] else f"**BROKEN at line {log['first_broken_line']}**"), "",
         "## Acquisitions", "", "| ingest | input | mode | size | SHA-256 | unchanged after | acquired |",
         "|---|---|---|---|---|---|---|"]
    for g in rep["ingests"]:
        L.append(f"| {g['ingest']} | `{g['input']}` | {g['mode']} | {g['input_size']} | "
                 f"`{g['input_sha256'] or '-'}` | {g['input_unchanged']} | {g['acquired_utc']} |")
    L += ["", "## Evidence items", "", "| id | kind | found | source | size | SHA-256 |", "|---|---|---|---|---|---|"]
    for e in rep["evidence"]:
        L.append(f"| {e['id']} | {e['kind']} | {e['discovered_via']} | `{e['source']}` | {e['size']} | `{e['sha256']}` |")
    L += ["", "## Recovered transcripts", ""]
    if not rep["recovered"]:
        L.append("None yet (run `tokentrail recover`).")
    for r in rep["recovered"]:
        L.append(f"### {r['item']}")
        L.append("")
        if r["status"] != "ok":
            L += [f"Recovery failed: {r['error']}", ""]
            continue
        m = r["model"]
        L.append(f"Method {r['method'].upper()} | {r['n_tokens']} stored token ids ({r['token_format']}) | "
                 f"hash verified {r['hash_verified']} | model `{os.path.basename(m['path'])}` "
                 f"`{m['sha256']}` | {r['recovered_utc']}")
        if "e2_status" in r:
            L.append(f"E2 cells by verdict ({r['e2_cache_type']}): {r['e2_status']}")
        L += ["", "~~~~text", r["text"], "~~~~", ""]
    L += ["## Timeline (UTC)", "", "| time | source | event | detail |", "|---|---|---|---|"]
    L += [f"| {t['utc']} | {t['source']} | {t['event']} | `{t['detail']}` |" for t in rep["timeline"]]
    L += ["", "## Limitations", ""] + [f"- {x}" for x in rep["limitations"]]
    return "\n".join(L) + "\n"


def cmd_report(a) -> int:
    """Write report.md and report.json into the case."""
    case = Case(resolve(a.case))
    case.require()
    rep = build_report(case)
    write_json(case.root / "report.json", rep)
    (case.root / "report.md").write_text(render_md(rep), encoding="utf-8")
    case.log("report", {f: sha256_file(case.root / f) for f in ("report.md", "report.json")})
    print(f"wrote {case.root / 'report.md'} and report.json")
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
    p.add_argument("--case", help="case name (case01, under TokenTrail/case/) or folder path; "
                   "default: a new caseNN")
    p.add_argument("--image", action="store_true", help="carve a single file even if it is itself a slot")
    p.add_argument("--examiner", help="examiner name for case.json (default: login name)")
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip re-hashing a file input after acquisition")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("recover", help="E1 from token ids, E2 where they are missing")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.add_argument("--model", help="matching GGUF (default: the one GGUF found by ingest)")
    p.add_argument("--item", action="append", help="item id to recover (repeatable; default all slots)")
    p.add_argument("--method", choices=["auto", "e1", "e2"], default="auto",
                   help="auto: E1 when token ids are stored, else E2")
    p.add_argument("--use-stored", action="store_true", help="E2: resolve open cells from stored ids")
    p.add_argument("--cache", help="E2 table cache (default work/<model stem>_engine_tables.npz)")
    p.set_defaults(func=cmd_recover)

    p = sub.add_parser("report", help="write report.md and report.json")
    p.add_argument("--case", required=True, help="case name (case01) or folder path")
    p.set_defaults(func=cmd_report)

    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return a.func(a)
