"""Keyword search of a case: the recovered transcripts and, with raw, the evidence bytes.

A transcript hit names its message. It also names the token and the byte where the word is stored,
when the slot's token IDs and model file are at hand. Raw hits are the keyword as UTF-8 and
UTF-16LE in each evidence file. The result is saved to <case>/search.json and logged.
"""

import bisect
import itertools
import os
from pathlib import Path

from tokentrail.case import Case, utc_now, write_json
from tokentrail.extract import sha256_file

CONTEXT = 40  # characters (or bytes) of context on each side
MAX_HITS = 100  # per keyword and place searched
CHUNK = 16 << 20


def evidence_files(case: Case) -> list[str]:
    """The acquired evidence files, without model files (weights, not chats)."""
    out = []
    for m in case.manifests():
        model = m["mode"] == "single-file" and [it["kind"] for it in m["items"]] == ["gguf_model"]
        if not model and m["input"] not in out:
            out.append(m["input"])
    return out


def search_raw(path: str, keywords: list[str], case_sensitive: bool = False) -> list[dict]:
    """Find each keyword in a file's bytes as UTF-8 and UTF-16LE, reading it in chunks."""
    fold = (lambda b: b) if case_sensitive else bytes.lower  # ASCII letters only
    pats = [(kw, enc, fold(kw.encode(enc))) for kw in keywords for enc in ("utf-8", "utf-16-le")]
    overlap = max(len(p) for _, _, p in pats) + 2 * CONTEXT
    hits, counts = [], {}
    with open(path, "rb") as f:
        base, prev = 0, b""
        while chunk := f.read(CHUNK):
            buf = prev + chunk
            low = fold(buf)
            start0 = base - len(prev)
            for kw, enc, p in pats:
                at = low.find(p)
                while at != -1 and counts.get((kw, enc), 0) < MAX_HITS:
                    off = start0 + at
                    if at + len(p) > len(prev) or not prev:  # not already found in the overlap
                        a, b = max(0, at - CONTEXT * (2 if enc != "utf-8" else 1)), at + len(p) + CONTEXT
                        ctx = buf[a:b].decode(enc, "replace").replace("\n", " ").replace("\x00", "")
                        hits.append({"keyword": kw, "where": "evidence", "file": path, "offset": off,
                                     "encoding": enc, "context": ctx})
                        counts[(kw, enc)] = counts.get((kw, enc), 0) + 1
                    at = low.find(p, at + 1)
            base += len(chunk)
            prev = buf[-overlap:]
    return hits


def search(case: Case, keywords: list[str], raw: bool = False, case_sensitive: bool = False) -> dict:
    """Search the case, save <case>/search.json and log the action. Returns the saved result."""
    case.require()
    keywords = [k for k in dict.fromkeys(k.strip() for k in keywords) if k]
    if not keywords:
        raise SystemExit("no keywords given")
    fold = (lambda x: x) if case_sensitive else str.lower
    needles = [(kw, fold(kw)) for kw in keywords]

    # every transcript: (item, method, turns, token IDs, model path, file, tokens_offset)
    items = {it["id"]: it for it in case.items()}
    sources = []
    for r in case.recovered():
        it = items.get(r["item"], {})
        ext = it.get("extraction") or {}
        for method in ("e1", "e2"):
            if (r.get(method) or {}).get("status") == "ok":
                # tokens_offset is a position in the file (for a carved slot: in the image)
                sources.append((r["item"], method, r[method]["turns"], ext.get("tokens") or [],
                                (r.get("model") or {}).get("path"), it.get("container") or it.get("source"),
                                ext.get("tokens_offset")))
    for mres in case.memory_results():  # RAM keeps no token IDs with the turns: messages only
        for key, method in (("e2_sessions", "e2"), ("e1_token_runs", "e1")):
            for sess in mres.get(key, []):
                if sess.get("status", "ok") == "ok":
                    sources.append((f"{mres['ingest']}-{sess['id']}", method, sess["turns"], [], None, None, None))

    hits, models = [], {}  # each model loaded once per search, then let go (it maps its file)
    for item, method, turns, ids, model_path, file, tokens_offset in sources:
        exact = bool(ids) and tokens_offset is not None and model_path is not None
        if exact and model_path not in models:
            models[model_path] = None
            if os.path.isfile(model_path):
                import recovery  # noqa: F401  (puts poc/src on sys.path)
                from tt_common import Model

                try:
                    models[model_path] = Model(model_path)
                except Exception:  # an architecture tt_common refuses: its vocabulary alone
                    from tokentrail.cli import vocab_model

                    try:
                        models[model_path] = vocab_model(model_path)
                    except Exception:
                        pass
        model = models.get(model_path) if exact else None
        for n, t in enumerate(turns):
            a, decoded = t.get("start", 0), None
            for field in ("text", "reasoning"):
                text = t.get(field) or ""
                hay, base = fold(text), None
                for kw, needle in needles:
                    at, found = hay.find(needle), 0
                    while at != -1 and found < MAX_HITS:
                        pos = None
                        if model is not None:
                            if decoded is None:  # the turn's tokens decoded together, once
                                from tt_common import token_bytes

                                try:
                                    pieces = [token_bytes(model, int(x), show_special=False)
                                              for x in ids[a:t.get("end", a)]]
                                except Exception:
                                    pieces = []
                                full = b"".join(pieces).decode("utf-8", "replace")
                                # byte end of each token; first broken character; plain ASCII or not
                                decoded = (full, list(itertools.accumulate(map(len, pieces))),
                                           full.find("�"), full.isascii())
                            full, ends, broken, ascii_only = decoded
                            if base is None:  # the text must be in the decoded tokens whole, or no token
                                # is named (nothing is guessed); a message is the last copy, as its
                                # reasoning comes first
                                base = full.rfind(text) if field == "text" else full.find(text)
                            c = base + at
                            if ends and base != -1 and not 0 <= broken < c:  # a broken character shifts bytes
                                byte = c if ascii_only else len(full[:c].encode("utf-8"))
                                i = bisect.bisect_right(ends, byte)
                                pos = a + i if i < len(ends) else None
                        lo, hi = max(0, at - CONTEXT), min(len(text), at + len(kw) + CONTEXT)
                        hits.append({"keyword": kw, "where": "transcript", "item": item, "method": method,
                                     "message": n, "role": t["role"], "in_reasoning": field == "reasoning",
                                     "position": at, "token": pos, "file": file if pos is not None else None,
                                     "offset": tokens_offset + 4 * pos if pos is not None else None,
                                     "context": ("…" if lo else "") + text[lo:hi].replace("\n", " ")
                                     + ("…" if hi < len(text) else "")})
                        at, found = hay.find(needle, at + 1), found + 1

    searched = ["recovered transcripts (E1 and E2, slot files and memory images)"]
    if raw:
        for p in evidence_files(case):
            if os.path.isfile(p):
                hits += search_raw(p, keywords, case_sensitive)
                searched.append(p)
    out = {"searched_utc": utc_now(), "keywords": keywords, "raw": raw,
           "case_sensitive": case_sensitive, "searched": searched, "hits": hits,
           "counts": {k: sum(h["keyword"] == k for h in hits) for k in keywords}}
    path = Path(case.root) / "search.json"
    write_json(path, out)
    case.log("search", {"keywords": keywords, "raw": raw, "case_sensitive": case_sensitive,
                        "searched": searched, "counts": out["counts"], "search_sha256": sha256_file(path)})
    return out
