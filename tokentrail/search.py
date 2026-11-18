"""Keyword search over a case: the recovered transcripts and, optionally, the raw evidence bytes.

Transcripts: every message of every recovered session, E1's and E2's text separately, case-insensitive.
Raw evidence: each acquired file (session file or image) is read in chunks, read-only,
for the keyword as UTF-8 and UTF-16LE (ASCII letters case-insensitive), as strings(1) would find it.
Run when a report is generated with keywords; the result is saved to <case>/search.json and shown in
that report's Keyword hits section.
"""

import os
from pathlib import Path

from tokentrail.case import Case, utc_now, write_json

CONTEXT = 40  # characters (or bytes) of context on each side
MAX_HITS = 100  # per keyword and place searched
CHUNK = 16 << 20


def _snippet(text: str, at: int, n: int) -> str:
    a, b = max(0, at - CONTEXT), min(len(text), at + n + CONTEXT)
    return ("…" if a else "") + text[a:b].replace("\n", " ") + ("…" if b < len(text) else "")


def search_transcripts(case: Case, keywords: list[str]) -> list[dict]:
    """Find each keyword in every message of every recovered session (E1 and E2 separately), and of
    every conversation memkv rebuilt from a memory image."""
    sources = []  # (item, method, turns)
    for r in case.recovered():
        for method in ("e1", "e2"):
            res = r.get(method) or {}
            if res.get("status") == "ok":
                sources.append((r["item"], method, res["turns"]))
    for mres in case.memory_results():
        for key, method in (("e2_sessions", "e2"), ("e1_token_runs", "e1")):
            for sess in mres.get(key, []):
                if sess.get("status", "ok") == "ok":
                    sources.append((f"{mres['ingest']}-{sess['id']}", method, sess["turns"]))
    hits = []
    for item, method, turns in sources:
        for n, t in enumerate(turns):
            for field in ("text", "reasoning"):
                text = t.get(field) or ""
                low = text.lower()
                for kw in keywords:
                    start, found = 0, 0
                    while (at := low.find(kw.lower(), start)) != -1 and found < MAX_HITS:
                        hits.append({"keyword": kw, "where": "transcript", "item": item,
                                     "method": method, "message": n, "role": t["role"],
                                     "in_reasoning": field == "reasoning", "position": at,
                                     "context": _snippet(text, at, len(kw))})
                        start, found = at + 1, found + 1
    return hits

def evidence_files(case: Case) -> list[str]:
    """The acquired evidence files, without model files (weights, not chats)."""
    out = []
    for m in case.manifests():
        model = m["mode"] == "single-file" and [it["kind"] for it in m["items"]] == ["gguf_model"]
        files = [it["source"] for it in m["items"]] if m["mode"] == "app-history" else [m["input"]]
        for f in files if not model else []:
            if f not in out:
                out.append(f)
    return out


def search_raw(path: str, keywords: list[str]) -> list[dict]:
    """Find each keyword in a file's bytes as UTF-8 and UTF-16LE, reading it in chunks."""
    pats = [(kw, enc, kw.encode(enc).lower()) for kw in keywords for enc in ("utf-8", "utf-16-le")]
    overlap = max(len(p) for _, _, p in pats) + 2 * CONTEXT
    hits, counts = [], {}
    with open(path, "rb") as f:
        base, prev = 0, b""
        while chunk := f.read(CHUNK):
            buf = prev + chunk
            low = buf.lower()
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


def search(case: Case, keywords: list[str], raw: bool = False) -> dict:
    """Search the case, save <case>/search.json and log the action. Returns the saved result."""
    case.require()
    keywords = [k for k in dict.fromkeys(k.strip() for k in keywords) if k]
    if not keywords:
        raise SystemExit("no keywords given")
    hits = search_transcripts(case, keywords)
    searched = ["recovered transcripts (E1 and E2, slot files and memory images)"]
    if raw:
        for p in evidence_files(case):
            if os.path.isfile(p):
                hits += search_raw(p, keywords)
                searched.append(p)
    out = {"searched_utc": utc_now(), "keywords": keywords, "raw": raw,
           "searched": searched, "hits": hits,
           "counts": {k: sum(h["keyword"] == k for h in hits) for k in keywords}}
    path = Path(case.root) / "search.json"
    write_json(path, out)
    from tokentrail.cli import sha256_file

    case.log("search", {"keywords": keywords, "raw": raw, "searched": searched,
                        "counts": out["counts"], "search_sha256": sha256_file(path)})
    return out
