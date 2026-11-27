"""Keyword search of a case: the recovered transcripts and, with raw, the evidence bytes.

A transcript hit names its message. It also names the token and the byte where the word is stored,
when the slot's token IDs and model file are at hand. Raw hits are the keyword as UTF-8 and
UTF-16LE in each evidence file. The result is saved to <case>/search.json and logged.
"""

import os
from pathlib import Path

from tokentrail.case import Case, utc_now, write_json
from tokentrail.extract import sha256_file

CONTEXT = 40  # characters (or bytes) of context on each side
MAX_HITS = 100  # per keyword and place searched
CHUNK = 16 << 20


def _snippet(text: str, at: int, n: int) -> str:
    a, b = max(0, at - CONTEXT), min(len(text), at + n + CONTEXT)
    return ("…" if a else "") + text[a:b].replace("\n", " ") + ("…" if b < len(text) else "")


def _model(path: str | None):
    """The GGUF's tt_common.Model, else its vocabulary alone, else None."""
    if not path or not os.path.isfile(path):
        return None
    try:
        import recovery  # noqa: F401  (puts poc/src on sys.path)
        from tt_common import Model

        return Model(path)
    except Exception:
        try:
            from tokentrail.cli import vocab_model

            return vocab_model(path)
        except Exception:
            return None


def _sources(case: Case):
    """Yield (item, method, turns, ids, model path, file, tokens_offset) for every transcript."""
    items = {it["id"]: it for it in case.items()}
    for r in case.recovered():
        it = items.get(r["item"], {})
        ext = it.get("extraction") or {}
        for method in ("e1", "e2"):
            res = r.get(method) or {}
            if res.get("status") == "ok":
                # tokens_offset is a position in the file (for a carved slot: in the image)
                yield (r["item"], method, res["turns"], ext.get("tokens") or [],
                       (r.get("model") or {}).get("path"), it.get("container") or it.get("source"),
                       ext.get("tokens_offset"))
    for mres in case.memory_results():  # RAM keeps no token IDs with the turns: messages only
        for key, method in (("e2_sessions", "e2"), ("e1_token_runs", "e1")):
            for sess in mres.get(key, []):
                if sess.get("status", "ok") == "ok":
                    yield f"{mres['ingest']}-{sess['id']}", method, sess["turns"], [], None, None, None


def _finds(text: str, kw: str, case_sensitive: bool):
    """Start of each match of kw in text, at most MAX_HITS."""
    hay, needle = (text, kw) if case_sensitive else (text.lower(), kw.lower())
    at, n = hay.find(needle), 0
    while at != -1 and n < MAX_HITS:
        yield at
        at, n = hay.find(needle, at + 1), n + 1


def _transcript_hits(case: Case, keywords: list[str], case_sensitive: bool) -> list[dict]:
    hits, models = [], {}  # each model loaded once, and let go after the search (it maps its file)
    for item, method, turns, ids, model_path, file, tokens_offset in _sources(case):
        model = None
        if ids and tokens_offset is not None:
            if model_path not in models:
                models[model_path] = _model(model_path)
            model = models[model_path]
        for n, t in enumerate(turns):
            a, pieces = t.get("start", 0), []
            if model is not None:  # the turn's tokens, decoded together
                from tt_common import token_bytes

                try:
                    pieces = [token_bytes(model, int(x), show_special=False) for x in ids[a:t.get("end", a)]]
                except Exception:
                    pieces = []
            full = b"".join(pieces).decode("utf-8", "replace")
            for field in ("text", "reasoning"):
                text = t.get(field) or ""
                # the text must be in the decoded tokens whole, or no token is named (nothing is guessed);
                # the message is the last copy (its reasoning comes first), the reasoning the first
                base = (full.rfind(text) if field == "text" else full.find(text)) if pieces and text else -1
                for kw in keywords:
                    for at in _finds(text, kw, case_sensitive):
                        pos = None
                        if base != -1 and "�" not in full[: base + at]:  # a broken character shifts bytes
                            byte, end = len(full[: base + at].encode("utf-8")), 0
                            for i, p in enumerate(pieces):
                                end += len(p)
                                if byte < end:
                                    pos = a + i
                                    break
                        hits.append({"keyword": kw, "where": "transcript", "item": item,
                                     "method": method, "message": n, "role": t["role"],
                                     "in_reasoning": field == "reasoning", "position": at,
                                     "token": pos, "file": file if pos is not None else None,
                                     "offset": tokens_offset + 4 * pos if pos is not None else None,
                                     "context": _snippet(text, at, len(kw))})
    return hits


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
    hits = _transcript_hits(case, keywords, case_sensitive)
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
