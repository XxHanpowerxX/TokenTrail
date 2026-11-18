"""Command line: tokentrail {ingest,recover,report} [--case NAME|DIR] ...  (no arguments: menu)

ingest   hash and record a session (slot) file or a disk/memory image (read-only), carve slots
recover  model check, then E1 (tokens[] only) and E2 (layer-0 KV cache only), compared; memory images
         are also scanned for header-less KV rows and token arrays (tokentrail/memkv.py)
report   examiner report: <case>/<case id>.html, with keyword hits in the transcripts (and evidence)
"""

import argparse
import os
import sys
from pathlib import Path

from tokentrail import HOME
from tokentrail.case import Case, inside, resolve, utc_now, write_json
from tokentrail.extract import sha256_file

SLOT_KINDS = ("llama_slot", "llama_session")
MEMORY_IMAGE = "memory image"
APP_HISTORY = "app chat history"  # Ollama db.sqlite, LM Studio chat JSON, app logs (file or folder)


def is_memory(man: dict) -> bool:
    """Whether an ingest was a memory image (RAM capture or process dump)."""
    return man.get("evidence_type") == MEMORY_IMAGE or "memory-scan" in man.get("mode", "")


def memory_ingests(case: Case) -> list[dict]:
    """The manifests of the memory images ingested into the case."""
    return [m for m in case.manifests() if is_memory(m)]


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
    if src.is_dir() and evidence_type != APP_HISTORY:
        raise SystemExit("folders are not ingested: give a session (slot) file, or a disk or memory image")
    if inside(case.root, src) or (src.is_file() and inside(src, case.root)):
        raise SystemExit("the case folder must not be inside the evidence (or the evidence in the case)")
    if evidence_type == MEMORY_IMAGE:
        mem_scan = True  # also find header-less token arrays and chat text
    case.create_if_missing(first_name, last_name)
    label, d = case.new_ingest_dir()
    if evidence_type == APP_HISTORY:
        man = _app_history_manifest(src)
        verify = False  # each file is hashed on its own; recover and report re-hash them
    else:
        man = acquire.acquire(src, out_dir=d / "carved", force_image=image, carve_full=True,
                              mem_scan=mem_scan, skip_db=no_db,
                              collect_kinds=(),  # evidence is hashed in place, never copied into the case
                              **(scan_options or {}))
    for it in man["items"]:
        it["id"] = f"{label}-{it['id']}"
        if it["carved_path"]:
            it["carved_path"] = os.path.relpath(it["carved_path"], case.root).replace(os.sep, "/")
    for it in man["items"]:
        if it["kind"] == "llama_slot" and it["carved_path"]:
            it["exact_length"] = it["extraction"]["slot_end"] is not None
            it["carved_sha256"] = sha256_file(case.root / it["carved_path"])
    meta = case.meta()
    examiner = " ".join(x for x in (first_name.strip(), last_name.strip()) if x) or meta["examiner"]
    man.update(ingest=label, case_id=meta["case_id"], examiner=examiner,
               evidence_type=evidence_type or man["mode"])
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


def _app_history_manifest(src: Path) -> dict:
    """Manifest of an app-history ingest: every chat database, chat file and app log in src, hashed in
    place (read-only), with its file times. The files are only read at report time."""
    from tokentrail import acquire, apphistory

    items = []
    for n, p in enumerate(apphistory.scan(src)):
        st = p.stat()
        items.append({"id": f"fs-{n:05d}", "kind": apphistory.classify(p), "discovered_via": "filesystem",
                      "source": str(p), "size": st.st_size, "sha256": sha256_file(p), "hashed_bytes": None,
                      "container": None, "offset": None, "mtime": st.st_mtime, "atime": st.st_atime,
                      "ctime": st.st_ctime, "carved_path": None, "collected_path": None, "extraction": None,
                      "notes": []})
    man = {"tool": acquire.TOOL, "acquired_utc": utc_now(), "input": str(src), "mode": "app-history",
           "input_size": st_size(src), "item_count": len(items), "items": items,
           "counts_by_kind": {k: sum(1 for i in items if i["kind"] == k)
                              for k in dict.fromkeys(i["kind"] for i in items)}}
    if src.is_file():
        man["input_sha256"] = items[0]["sha256"] if items else sha256_file(src)
    return man


def st_size(src: Path) -> int:
    """Size of a file, or of all files in a folder."""
    return src.stat().st_size if src.is_file() else sum(p.stat().st_size for p in src.rglob("*") if p.is_file())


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
    man = ingest(a.input, case, image=a.image or a.memory, verify=a.verify, first_name=first,
                 last_name=last, mem_scan=a.mem_scan, no_db=a.no_db, scan_options=options,
                 evidence_type=MEMORY_IMAGE if a.memory else APP_HISTORY if a.app_history else None)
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
        except NoModelMatch:
            other = other_architecture(fp["shape"], candidates)
            if other:  # tokens[] fits a file whose layer 0 E2 cannot compute: run E1 only
                path, why = other
                rec = record(fp)
                for c in rec["candidates"]:  # not the PoC's "maths is for qwen3" refusal
                    if c["path"] == path:
                        c.update(label="not checked", reason=why)
                return dict(rec, path=path, label="not checked", e1_only=True, reason=why,
                            warning=f"model not checked: {why}. Only E1 (tokens[]) was run.")
            # tokens[] may be edited: name the model from the KV cache alone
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
        import gguf

        arch = gguf.GGUFReader(candidates[0]).fields["general.architecture"].contents()
        e1_only = arch != "qwen3"  # tt_common.Model cannot load it: the vocabulary alone, E1 only
        return {"path": candidates[0], "label": "not checked", "verified": False, "e1_only": e1_only,
                "warning": f"model not checked: {why}" + (". Only E1 (tokens[]) was run." if e1_only else ""),
                "reason": why, "candidates": []}
    return record(fp, best, warning, kv_only)


def other_architecture(shape: dict, candidates: list[str]) -> tuple[str, str] | None:
    """Return the first file that fits the slot's shape but is not Qwen3, and why E2 skips it.

    None if a Qwen3 file fits too: then the slot may be Qwen3's with tokens[] edited, and the
    model check must go on to its KV-only retry rather than decode with another vocabulary.
    """
    import gguf
    from recovery.fingerprint import model_shape, shape_mismatch

    fits = []
    for path in candidates:
        try:
            r = gguf.GGUFReader(path)
            if not shape_mismatch(shape, model_shape(r)):
                fits.append((path, r.fields["general.architecture"].contents()))
        # unreadable, half-downloaded, or no single attention head count (Mamba, RWKV, some
        # hybrids): not this file
        except (ValueError, KeyError, TypeError, OSError):
            continue
    if not fits or any(arch == "qwen3" for _, arch in fits):
        return None
    path, arch = fits[0]
    return path, (f"E2 and the model check support the Qwen3 architecture only; "
                  f"{os.path.basename(path)} is {arch}")


def vocab_model(path: str):
    """The GGUF's vocabulary alone (what E1 needs), for an architecture tt_common.Model refuses.

    tt_common decodes GPT-2 byte-level pieces. A SentencePiece vocabulary ("▁" for a space,
    "<0x0A>" for a byte) is rewritten into that form, so the same decoding works unchanged.
    """
    import re
    from types import SimpleNamespace

    import gguf
    from tt_common import _U2B, TT_BYTE, TT_NORMAL

    f = gguf.GGUFReader(path).fields
    toks, tt = f["tokenizer.ggml.tokens"], f.get("tokenizer.ggml.token_type")
    vocab = [bytes(toks.parts[i]).decode("utf-8") for i in toks.data]  # as tt_common.Model reads it
    types = [int(tt.parts[i][0]) for i in tt.data] if tt else None
    kind = f["tokenizer.ggml.model"].contents() if "tokenizer.ggml.model" in f else "gpt2"
    if kind == "llama":  # SentencePiece
        b2u = {b: u for u, b in _U2B.items()}

        def gpt2(piece):
            byte = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", piece)
            raw = bytes([int(byte[1], 16)]) if byte else piece.replace("▁", " ").encode()
            return "".join(b2u[b] for b in raw)

        vocab = [gpt2(s) if types is None or types[i] in (TT_NORMAL, TT_BYTE) else s
                 for i, s in enumerate(vocab)]
    elif kind != "gpt2":
        raise ValueError(f"E1 decodes GPT-2 and SentencePiece vocabularies; this file's is {kind}")
    return SimpleNamespace(path=path, arch=f["general.architecture"].contents(), vocab=vocab,
                           n_vocab=len(vocab), tok_id={s: i for i, s in enumerate(vocab)},
                           token_type=types)


def split_llama3(m, ids: list[int]) -> list[dict]:
    """Llama 3 turns: <|start_header_id|>ROLE<|end_header_id|>, the text, <|eot_id|>.

    Same output as tt_common.split_chatml; text outside any turn becomes a role-None turn.
    """
    from tt_common import detok

    start, head, eot = (m.tok_id[t] for t in ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"))
    turns, i, n = [], 0, len(ids)
    while i < n:
        if ids[i] != start:  # outside a turn (<|begin_of_text|>, stray text): up to the next turn
            j = next((k for k in range(i, n) if ids[k] == start), n)
            if detok(m, ids[i:j], show_special=False).strip():
                turns.append({"role": None, "text": detok(m, ids[i:j]), "start": i, "end": j, "closed": False})
            i = j
            continue
        h = next((k for k in range(i + 1, n) if ids[k] == head), n)
        e = next((k for k in range(h + 1, n) if ids[k] in (eot, start)), n)  # a new turn ends a cut one
        closed = e < n and ids[e] == eot
        turns.append({"role": detok(m, ids[i + 1:h]).strip(),
                      "text": detok(m, ids[h + 1:e]).removeprefix("\n\n"),
                      "start": i, "end": e + 1 if closed else e, "closed": closed})
        i = e + 1 if closed else e
    return turns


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
    mems = [m for m in memory_ingests(case) if not items or f"{m['ingest']}-memory" in items]
    if not todo and not mems:
        raise SystemExit("no slot or session items and no memory image in this case"
                         + (" with those ids" if items else ""))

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
               "item_sha256": it["sha256"], "recovered_utc": utc_now()}
        ok, got = _verify(case, it)
        res["hash_verified"] = ok
        path = _slot_path(case, it)
        try:
            if not ok:
                raise RuntimeError(f"hash check failed ({got}); evidence changed since ingest")
            fp = check_model(path, candidates, allow_same_model)
            if fp.get("e1_only"):  # an architecture the layer-0 maths does not cover: vocabulary only
                m, sha = vocab_model(fp["path"]), sha256_file(fp["path"])
                shape = {"file": os.path.basename(m.path), "architecture": m.arch, "n_vocab": m.n_vocab}
            else:
                m, sha = model(fp["path"])
                shape = model_shape(m)
            res["model"] = {"path": fp["path"], "sha256": sha, "shape": shape, "check": fp}
            if method in ("both", "e1"):
                res["e1"] = run_e1(m, path)
            if method in ("both", "e2") and not fp.get("e1_only"):
                res["e2"] = run_e2(m, sha, path, cache, fp["label"] == "exact_file")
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
    for man in mems:
        echo(f"{man['ingest']}-memory  scanning the memory image for header-less KV rows and token "
             "arrays (memkv; large images take a while) ...")
        res = recover_memory(case, man, candidates, cache)
        echo(_memory_line(res))
        out = case.root / "memory" / f"{man['ingest']}.json"
        done.append({"item": f"{man['ingest']}-memory", "status": res["status"],
                     "error": res.get("error"), "model": (res.get("model") or {}).get("path"),
                     "hash_verified": res["hash_verified"], "found": res.get("found"),
                     "output_sha256": sha256_file(out)})
    case.log("recover", {"candidates": candidates, "method": method,
                         "allow_same_model": allow_same_model, "items": done})
    return done


def recover_memory(case: Case, man: dict, candidates: list[str], cache: str | None) -> dict:
    """Run memkv on one ingested memory image: header-less layer-0 V rows (E2) and token-ID arrays (E1).

    The image's hash is re-checked first. memkv is run with each candidate model; the one that
    matches the most KV cells and token arrays is kept (the others are listed with their counts).
    Saves <case>/memory/<ingest>.json and one .txt transcript per recovered conversation.
    """
    from tokentrail import memkv

    src = man["input"]
    res = {"ingest": man["ingest"], "input": src, "input_sha256": man.get("input_sha256"),
           "recovered_utc": utc_now(), "hash_verified": False}
    try:
        got = sha256_file(src)
        res["hash_verified"] = got == man.get("input_sha256")
        if not res["hash_verified"]:
            raise RuntimeError(f"hash check failed ({got}); evidence changed since ingest")
        tried = []
        for path in candidates:
            try:
                r = memkv.analyze_memory(src, path, cache=cache, dump_sha256=got,
                                         progress=memkv.console_progress(print))
            except Exception as e:
                tried.append({"path": path, "error": f"{type(e).__name__}: {e}"})
                continue
            f = r["found"]
            tried.append({"path": path, "found": f, "score": f["kv_v_cells"] + f["token_runs"], "result": r})
        usable = [t for t in tried if "result" in t]
        if not usable:
            raise RuntimeError("; ".join(f"{os.path.basename(t['path'])}: {t['error']}" for t in tried))
        best = max(usable, key=lambda t: t["score"])
        r = best["result"]
        res.update(status="ok", model=r["model"], found=r["found"], not_found=r["not_found"],
                   layouts_checked=r["layouts_checked"], e2_sessions=r["e2_sessions"],
                   e1_token_runs=r["e1_token_runs"], chat_texts=r["chat_texts"],
                   headered_slots=r["headered_slots"], cross_check=r["cross_check"],
                   candidates=[{k: t.get(k) for k in ("path", "found", "error")} for t in tried])
    except Exception as e:
        res.update(status="failed", error=f"{type(e).__name__}: {e}")
    d = case.root / "memory"
    write_json(d / f"{man['ingest']}.json", res)
    for s in res.get("e2_sessions", []) + [t for t in res.get("e1_token_runs", []) if t.get("status") == "ok"]:
        (d / f"{man['ingest']}-{s['id']}.txt").write_text(s["text"], encoding="utf-8")
    return res


def _memory_line(res: dict) -> str:
    """One console line for a memory image."""
    label = f"{res['ingest']}-memory"
    if res["status"] != "ok":
        return f"{label:20s} failed  {res['error']}"
    f = res["found"]
    return (f"{label:20s} ok      E2 (KV rows) {f['kv_v_sessions']} conversation(s), {f['kv_v_cells']} cells | "
            f"E1 (token arrays) {f['token_runs']} | chat text {f['chat_text_fragments']} | "
            f"model {os.path.basename(res['model']['path'])}")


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
        if "<|im_start|>" in m.tok_id:  # ChatML (Qwen)
            turns = transcript(m, ids)
        elif "<|start_header_id|>" in m.tok_id:  # Llama 3
            turns = split_llama3(m, ids)
        else:  # another chat format: keep every word, as one turn with no role
            from tt_common import detok

            turns = [{"role": None, "text": detok(m, ids), "start": 0, "end": len(ids), "closed": False}]
            out["note"] = "chat format not recognised (only ChatML and Llama 3): roles are not split"
        return dict(out, status="ok", ids=ids, turns=turns, text=render(turns))
    except Exception as e:
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"}


def run_e2(m, sha: str, path: Path, cache: str | None, exact: bool = True) -> dict:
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
                    truncated=st["truncated"], k_check=k_check(m, r, st, exact))
    except Exception as e:
        return {"status": "failed", "error": f"{type(e).__name__}: {e}"}


def k_check(m, r, st: dict, exact: bool) -> dict:
    """Recompute layer-0 K and V for each confident cell's token and compare them with the cache.

    Uses recovery/keycheck.py; its cutoffs hold only for the exact file that made the slot.
    """
    import numpy as np
    from recovery.keycheck import key_check

    if not exact:
        return {"status": "not possible", "reason": "the model file is not the exact file that made the slot"}
    if 0 not in st["streams"][0]["K"]:
        return {"status": "not possible", "reason": "layer-0 K rows are not in the file"}
    try:
        ids = np.full(int(r.pos.max()) + 1, -1)
        ids[r.pos] = r.ids
        n, bad = key_check(m, st, ids)
    except Exception as e:
        return {"status": "not possible", "reason": f"{type(e).__name__}: {e}"}
    if not n:
        return {"status": "not possible", "reason": "no confident cell"}
    return {"status": "done", "checked": n, "agree": n - len(bad), "failed_pos": bad}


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


# --------------------------------------------------------------------------- search
def cmd_search(a) -> int:
    """CLI wrapper of term_search."""
    from tokentrail import term_search

    args = ["--case", a.case]
    if a.terms:
        args += ["--terms"] + a.terms
    if a.model:
        args += ["--model", a.model]
    if a.carved_only:
        args.append("--carved-only")
    if a.transcripts_only:
        args.append("--transcripts-only")
    if a.case_sensitive:
        args.append("--case-sensitive")
    if a.max_hits:
        args += ["--max-hits", str(a.max_hits)]
    if a.json:
        args.append("--json")
    if a.out:
        args += ["--out", a.out]
    return term_search.main(args)


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one subcommand."""
    ap = argparse.ArgumentParser(prog="tokentrail", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="hash and record a session file or an image; carve slots")
    p.add_argument("input", help="session file (.bin: llama.cpp ggsq/ggsn), disk image (.img/.dd/.raw/.001) "
                   "or memory image (.raw/.mem/.dmp/.vmem); raw, uncompressed")
    p.add_argument("--case", help="case name (case01, under case/) or folder path; default: a new caseNN")
    p.add_argument("--image", action="store_true", help="carve a single file even if it is itself a slot")
    p.add_argument("--first-name", help="examiner first name (first ingest of a case)")
    p.add_argument("--last-name", help="examiner last name (first ingest of a case)")
    p.add_argument("--examiner", help="examiner full name, instead of --first-name/--last-name")
    p.add_argument("--no-verify", dest="verify", action="store_false",
                   help="skip re-hashing a file input after acquisition")
    p.add_argument("--memory", action="store_true",
                   help="the input is a memory image: carve, scan for token arrays and chat text, and "
                   "let recover run memkv on it")
    p.add_argument("--app-history", action="store_true",
                   help="the input is the chat app's history: Ollama db.sqlite, LM Studio chat JSON, app "
                   "logs, or the app's collected data folder; compared with the recovered chats in the report")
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

    p = sub.add_parser("search", help="search decoded transcripts and carved data for terms")
    p.add_argument("--case", "-c", required=True, help="case name (case01) or folder path")
    p.add_argument("--terms", "-t", nargs="+", required=True, help="search terms (keywords)")
    p.add_argument("--model", "-m", help="GGUF model file for exact token alignment")
    p.add_argument("--carved-only", action="store_true", help="search only carved data")
    p.add_argument(
        "--transcripts-only", action="store_true", help="search only decoded transcripts"
    )
    p.add_argument("--case-sensitive", action="store_true", help="perform case-sensitive search")
    p.add_argument("--max-hits", type=int, default=100, help="max hits per term (default 100)")
    p.add_argument("--json", action="store_true", help="output results in JSON format")
    p.add_argument("--out", "-o", help="write JSON results to file path")
    p.set_defaults(func=cmd_search)

    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return a.func(a)
