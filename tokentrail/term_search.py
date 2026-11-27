"""Search decoded transcripts and carved data for terms, with the source file, byte offset and
token position of each hit."""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from tokentrail.case import Case, resolve, utc_now, write_json

CONTEXT_CHARS = 40
DEFAULT_MAX_HITS = 100


@dataclass
class TermHit:
    term: str
    target: str                  # "decoded_transcript" | "carved_data"
    item: str
    source_file: str
    file_offset: Optional[int]
    token_pos: Optional[int]
    token_id: Optional[int] = None
    token_text: Optional[str] = None
    token_span: Optional[list[int]] = None  # [first, last] position of a multi-token match
    role: Optional[str] = None
    in_reasoning: bool = False
    char_offset: Optional[int] = None
    turn_index: Optional[int] = None
    method: Optional[str] = None
    context: str = ""
    notes: dict = field(default_factory=dict)


def _snippet(text: str, at: int, n: int) -> str:
    a, b = max(0, at - CONTEXT_CHARS), min(len(text), at + n + CONTEXT_CHARS)
    return ("…" if a else "") + text[a:b].replace("\r", "").replace("\n", " ") + ("…" if b < len(text) else "")


def _finds(text: str, term: str, case_sensitive: bool, max_hits: int):
    """Yield the start of each match of term in text, at most max_hits."""
    hay, needle = (text, term) if case_sensitive else (text.lower(), term.lower())
    at, n = hay.find(needle), 0
    while at != -1 and n < max_hits:
        yield at
        at, n = hay.find(needle, at + 1), n + 1


def _clean(terms: list[str] | str) -> list[str]:
    return [t.strip() for t in ([terms] if isinstance(terms, str) else terms) if t.strip()]


class TokenAlignment:
    """Maps character offsets of decoded text to token positions.

    With target_text, each token's piece is found in that text in order; else the text is the
    tokens' pieces joined.
    """

    def __init__(self, model: Any, ids: list[int], start_pos: int = 0,
                 target_text: Optional[str] = None):
        self.spans: list[tuple[int, int, str, int, int]] = []  # (pos, id, piece, char start, end)
        self.full_text = ""
        if not model or not ids:
            return
        from tt_common import token_bytes

        cur = 0
        for pos, tid in enumerate((int(x) for x in ids), start_pos):
            try:
                piece = token_bytes(model, tid, show_special=False).decode("utf-8", errors="replace")
            except Exception:
                piece = ""
            if target_text is None:
                self.spans.append((pos, tid, piece, cur, cur + len(piece)))
                cur += len(piece)
            elif piece and (at := target_text.find(piece, cur)) != -1:
                self.spans.append((pos, tid, piece, at, at + len(piece)))
                cur = at + len(piece)
        self.full_text = target_text if target_text is not None else "".join(s[2] for s in self.spans)

    def find_token_for_char(self, char_idx: int) -> tuple[Optional[int], Optional[int], Optional[str]]:
        """Return (token_pos, token_id, token_text) at a character offset; past the end, the last."""
        if not self.spans:
            return None, None, None
        for pos, tid, piece, s, e in self.spans:
            if s <= char_idx < e or char_idx == s == e:
                return pos, tid, piece
        return self.spans[-1][:3]

    def find_token_span_for_chars(self, char_start: int, char_end: int) -> list[int]:
        """Return the token positions covering characters [char_start, char_end)."""
        covered = [pos for pos, _, _, s, e in self.spans
                   if max(s, char_start) < min(e, char_end) or s == char_start == e]
        if not covered and self.spans:
            covered.append(self.find_token_for_char(char_start)[0])
        return covered

    def locate(self, at: int, n: int) -> tuple:
        """(pos, id, piece, [first, last] or None) of a match of n characters at `at`."""
        pos, tid, piece = self.find_token_for_char(at)
        span = self.find_token_span_for_chars(at, at + n)
        return pos, tid, piece, [span[0], span[-1]] if len(span) > 1 else None


@functools.lru_cache(maxsize=None)
def _load_model(path: str | None) -> Any:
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


def _case_model(case: Optional[Case]) -> Any:
    """The first loadable model among the case's GGUF items and the models its recoveries used."""
    if not case or not case.root.exists():
        return None
    paths = [str(it["source"]) for it in case.items() if it.get("kind") == "gguf_model" and it.get("source")]
    paths += [(r.get("model") or {}).get("path") for r in case.recovered()]
    return next((m for p in dict.fromkeys(paths) if (m := _load_model(p)) is not None), None)


def _turn_hits(terms, turns, tokens, model, case_sensitive, max_hits, *, item, method,
               source_file, offset, notes) -> list[TermHit]:
    """Hits in each turn's text and reasoning; offset(token pos) gives the byte offset."""
    hits = []
    for turn_idx, t in enumerate(turns):
        t_start = t.get("start", 0)
        t_end = t.get("end", t_start)
        for field_name in ("text", "reasoning"):
            body = t.get(field_name) or ""
            if not body:
                continue
            aligner = None
            if tokens and model and 0 <= t_start < len(tokens):
                aligner = TokenAlignment(model, tokens[t_start:t_end], t_start, target_text=body)
            for term in terms:
                for at in _finds(body, term, case_sensitive, max_hits):
                    tok_id = tok_text = tok_span = None
                    if aligner and aligner.spans:
                        tok_pos, tok_id, tok_text, tok_span = aligner.locate(at, len(term))
                    else:  # no alignment: tokens taken as spread evenly over the turn
                        tok_pos = t_start + int(at / max(1, len(body)) * max(1, t_end - t_start))
                        if tokens and 0 <= tok_pos < len(tokens):
                            tok_id = tokens[tok_pos]
                    hits.append(TermHit(
                        term=term, target="decoded_transcript", item=item, source_file=source_file,
                        file_offset=offset(tok_pos), token_pos=tok_pos, token_id=tok_id,
                        token_text=tok_text, token_span=tok_span, role=t.get("role"),
                        in_reasoning=field_name == "reasoning", char_offset=at, turn_index=turn_idx,
                        method=method, context=_snippet(body, at, len(term)),
                        notes=dict(notes, turn_start=t_start, turn_end=t_end, field=field_name)))
    return hits


def search_decoded_transcripts(
    case_or_records: Case | list[dict] | str | Path,
    terms: list[str] | str,
    *,
    model: Any = None,
    case: Optional[Case] = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> list[TermHit]:
    """Search the recovered transcripts (E1, E2 and memory images) for terms."""
    terms = _clean(terms)
    if not terms:
        return []
    records: list[dict] = []
    if isinstance(case_or_records, Case):
        case = case_or_records
        records = case.recovered()
    elif isinstance(case_or_records, (str, Path)):
        p = Path(case_or_records)
        if p.is_file() and p.suffix == ".json" and not (p / "case.json").exists():
            records = [json.loads(p.read_text(encoding="utf-8"))]
        else:
            case = Case(p if (p / "case.json").exists() else resolve(str(case_or_records)))
            if (case.root / "case.json").exists():
                records = case.recovered()
    elif isinstance(case_or_records, list):
        records = case_or_records

    manifest_items = {it["id"]: it for it in case.items()} if case else {}
    if model is None:
        model = _case_model(case)
    hits: list[TermHit] = []

    for r in records:
        item_id = r.get("item", "unknown")
        man = manifest_items.get(item_id, {})
        ext = man.get("extraction") or {}
        base = r.get("offset") or man.get("offset") or 0
        # the manifest's tokens_offset is already a position in source_file (carved: in the image)
        tokens_offset = ext.get("tokens_offset", base + 12)
        tokens = ext.get("tokens") or (r.get("e1") or {}).get("ids") or []
        if not tokens and case and man.get("carved_path") and (case.root / man["carved_path"]).exists():
            try:
                from tokentrail.layer0 import read_tokens

                tokens = read_tokens(case.root / man["carved_path"]).get("ids", [])
            except Exception:
                pass
        rec_model = model if model is not None else _load_model((r.get("model") or {}).get("path"))
        methods = [(k, r[k]["turns"]) for k in ("e1", "e2")
                   if (r.get(k) or {}).get("status") == "ok" and r[k].get("turns")]
        if not methods and r.get("turns"):
            methods = [(r.get("shown") or "transcript", r["turns"])]
        for method, turns in methods:
            hits += _turn_hits(
                terms, turns, tokens, rec_model, case_sensitive, max_hits, item=item_id,
                method=method, source_file=man.get("container") or r.get("source") or man.get("source") or "",
                offset=lambda p, t=tokens_offset: t + p * 4,
                notes={"item_offset": base, "tokens_offset": tokens_offset})

    for mres in case.memory_results() if case and (case.root / "memory").exists() else []:
        for key, method in (("e2_sessions", "e2"), ("e1_token_runs", "e1")):
            for sess in mres.get(key, []):
                off = sess.get("offset") or sess.get("blocks", [{}])[0].get("offset", 0)
                if method == "e1" and not sess.get("truncated"):  # token p of the array in RAM
                    step = sess.get("width", 4) * sess.get("stride", 1)
                    offset = lambda p, o=off, s=step: o + p * s  # noqa: E731
                else:  # an E2 token is a V row, and a trimmed array's start is not kept: no byte
                    offset = lambda p: None  # noqa: E731
                hits += _turn_hits(
                    terms, sess.get("turns", []), sess.get("tokens") or [], model, case_sensitive,
                    max_hits, item=f"{mres.get('ingest', 'memory')}-{sess.get('id', 'sess')}",
                    method=method, source_file=mres.get("input", ""),
                    offset=offset, notes={"session_offset": off})
    return hits


def _aligned_hits(terms, tokens, model, case_sensitive, max_hits, offset, **fields) -> list[TermHit]:
    """Hits in the text of a whole token list; offset(token pos) gives the byte offset."""
    aligner = TokenAlignment(model, tokens)
    body = aligner.full_text
    hits = []
    for term in terms:
        for at in _finds(body, term, case_sensitive, max_hits):
            p, tid, piece, span = aligner.locate(at, len(term))
            hits.append(TermHit(term=term, target="carved_data", file_offset=None if p is None else offset(p),
                                token_pos=p, token_id=tid, token_text=piece, token_span=span,
                                char_offset=at, context=_snippet(body, at, len(term)), **fields))
    return hits


def _text_hits(terms, text, case_sensitive, max_hits, base, **fields) -> list[TermHit]:
    return [TermHit(term=term, target="carved_data", file_offset=base + at, token_pos=None,
                    char_offset=at, context=_snippet(text, at, len(term)), **fields)
            for term in terms for at in _finds(text, term, case_sensitive, max_hits)]


def search_carved_data(
    case_or_manifests: Case | list[dict] | str | Path,
    terms: list[str] | str,
    *,
    model: Any = None,
    case: Optional[Case] = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> list[TermHit]:
    """Search carved slots, token arrays and text for terms."""
    terms = _clean(terms)
    if not terms:
        return []
    manifest_items: list[dict] = []
    carved_files: list[Path] = []
    if isinstance(case_or_manifests, (str, Path)) and (Path(case_or_manifests) / "case.json").exists():
        case_or_manifests = Case(Path(case_or_manifests))
    if isinstance(case_or_manifests, Case):
        case = case_or_manifests
        manifest_items = case.items()
        carved_files = list(case.root.glob("ingest/*/carved/*"))
    elif isinstance(case_or_manifests, (str, Path)):
        p = Path(case_or_manifests)
        carved_files = list(p.rglob("*")) if p.is_dir() else [p] if p.is_file() else []
    elif isinstance(case_or_manifests, list):
        manifest_items = case_or_manifests

    if model is None:
        model = _case_model(case)
    hits: list[TermHit] = []
    seen: set[Path] = set()
    search = dict(case_sensitive=case_sensitive, max_hits=max_hits)

    for it in manifest_items:
        if not (it.get("discovered_via") in ("carved", "memory-scan") or it.get("carved_path")
                or "carve" in it.get("id", "").lower()):
            continue
        item_id = it.get("id", "carved-item")
        kind = it.get("kind", "")
        source_file = it.get("container") or it.get("source") or ""
        base = it.get("offset") or 0
        carved_path = it.get("carved_path")
        ext = it.get("extraction") or {}
        path = None
        if case and carved_path and (case.root / carved_path).exists():
            path = case.root / carved_path
            seen.add(path.resolve())

        if kind in ("llama_slot", "llama_session") or (path and path.name.endswith(".slot.bin")):
            tokens = ext.get("tokens") or []
            tokens_offset = ext.get("tokens_offset", base + 12)  # a position in source_file
            if not tokens and path:
                try:
                    from tokentrail.layer0 import read_tokens

                    tokens = read_tokens(path).get("ids", [])
                except Exception:
                    pass
            if tokens and model:
                hits += _aligned_hits(
                    terms, tokens, model, case_sensitive, max_hits,
                    lambda p, t=tokens_offset: t + p * 4, item=item_id, source_file=source_file,
                    method="carved_slot_tokens",
                    notes={"carved_path": carved_path, "container_offset": base,
                           "tokens_offset": tokens_offset, "n_tokens": len(tokens)})
            if path:
                hits += _raw_hits(path, terms, item_id=item_id, source_file=source_file, base_offset=base,
                                  tokens_offset=tokens_offset - base, n_tokens=len(tokens), **search)
        elif kind in ("llama_token_array", "token_run"):
            tokens = ext.get("tokens") or []
            width, stride = ext.get("width", 4), ext.get("stride", 1)
            if tokens and model:
                hits += _aligned_hits(
                    terms, tokens, model, case_sensitive, max_hits, lambda p, b=base, w=width * stride: b + p * w,
                    item=item_id, source_file=source_file, method="carved_token_run",
                    notes={"container_offset": base, "width": width, "stride": stride,
                           "n_tokens": len(tokens)})
        elif kind in ("carved_text", "chat_text"):
            text = ext.get("preview") or ""
            if path and path.suffix == ".txt":  # the full text, not the preview
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
            hits += _text_hits(terms, text, case_sensitive, max_hits, base, item=item_id,
                               source_file=source_file, method="carved_text",
                               notes={"carved_path": carved_path, "container_offset": base})

    for cf in carved_files:  # carved files no manifest item points at
        if cf.resolve() in seen or not cf.is_file():
            continue
        seen.add(cf.resolve())
        if cf.name.endswith(".slot.bin"):
            try:
                from tokentrail.layer0 import read_tokens

                tk = read_tokens(cf)
                tokens = tk.get("ids", [])
                tokens_offset = 24 if tk.get("format") == "server_tokens_v1" else 12
                if tokens and model:
                    hits += _aligned_hits(
                        terms, tokens, model, case_sensitive, max_hits, lambda p, t=tokens_offset: t + p * 4,
                        item=cf.name, source_file=str(cf), method="carved_slot_file",
                        notes={"tokens_offset": tokens_offset, "n_tokens": len(tokens)})
            except Exception:
                pass
            hits += _raw_hits(cf, terms, item_id=cf.name, source_file=str(cf), base_offset=0,
                              tokens_offset=12, n_tokens=0, **search)
        elif cf.suffix == ".txt":
            try:
                text = cf.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            hits += _text_hits(terms, text, case_sensitive, max_hits, 0, item=cf.name,
                               source_file=str(cf), method="carved_text_file")
    return hits


def _raw_hits(path: Path, terms: list[str], *, item_id: str, source_file: str, base_offset: int,
              tokens_offset: int, n_tokens: int, case_sensitive: bool, max_hits: int) -> list[TermHit]:
    """Find terms in a carved file's bytes as UTF-8 and UTF-16LE; a hit in tokens[] gets its position."""
    try:
        data = path.read_bytes()
    except Exception:
        return []
    low = data if case_sensitive else data.lower()
    tokens_end = tokens_offset + n_tokens * 4
    hits = []
    for term in terms:
        for enc in ("utf-8", "utf-16-le"):
            pat = term.encode(enc) if case_sensitive else term.encode(enc).lower()
            pad = CONTEXT_CHARS * (2 if enc != "utf-8" else 1)
            pos, n = low.find(pat), 0
            while pos != -1 and n < max_hits:
                in_tokens = n_tokens > 0 and tokens_offset <= pos < tokens_end
                ctx = data[max(0, pos - pad):pos + len(pat) + pad].decode(enc, errors="replace")
                hits.append(TermHit(
                    term=term, target="carved_data", item=item_id, source_file=source_file,
                    file_offset=base_offset + pos,
                    token_pos=(pos - tokens_offset) // 4 if in_tokens else None, char_offset=pos,
                    method=f"carved_raw_{enc}", context=ctx.replace("\n", " ").replace("\x00", ""),
                    notes={"encoding": enc, "offset_in_carved_file": pos, "in_token_array": in_tokens}))
                pos, n = low.find(pat, pos + 1), n + 1
    return hits


def search_terms(
    case_or_path: Case | str | Path,
    terms: list[str] | str,
    *,
    model_path: str | Path | None = None,
    include_transcripts: bool = True,
    include_carved: bool = True,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> dict:
    """Search transcripts and carved data; return the hits, all and by term, as dicts."""
    terms = _clean(terms)
    if not terms:
        raise ValueError("no search terms given")
    case = case_or_path if isinstance(case_or_path, Case) else None
    if case is None and (resolve(str(case_or_path)) / "case.json").exists():
        case = Case(resolve(str(case_or_path)))
    model = _load_model(str(model_path)) if model_path else None
    if model is None:
        model = _case_model(case)
    target = case or case_or_path
    opts = dict(model=model, case=case, case_sensitive=case_sensitive, max_hits=max_hits)
    tx = [asdict(h) for h in search_decoded_transcripts(target, terms, **opts)] if include_transcripts else []
    cv = [asdict(h) for h in search_carved_data(target, terms, **opts)] if include_carved else []
    all_hits = tx + cv
    return {
        "utc": utc_now(),
        "terms": terms,
        "case": str(case.root) if case else str(case_or_path),
        "total_hits": len(all_hits),
        "transcript_hits_count": len(tx),
        "carved_hits_count": len(cv),
        "transcript_hits": tx,
        "carved_hits": cv,
        "hits_by_term": {t: [h for h in all_hits if h["term"] == t] for t in terms},
        "all_hits": all_hits,
    }


def main(argv: list[str] | None = None) -> int:
    """Command line: tokentrail search."""
    ap = argparse.ArgumentParser(prog="tokentrail search",
                                 description="search decoded transcripts and carved data for terms")
    ap.add_argument("--case", "-c", required=True, help="case name (case01) or folder path")
    ap.add_argument("--terms", "-t", nargs="+", required=True, help="search terms (keywords)")
    ap.add_argument("--model", "-m", help="GGUF model file for exact token alignment")
    ap.add_argument("--carved-only", action="store_true", help="search only carved data")
    ap.add_argument("--transcripts-only", action="store_true", help="search only decoded transcripts")
    ap.add_argument("--case-sensitive", action="store_true", help="case-sensitive search")
    ap.add_argument("--max-hits", type=int, default=DEFAULT_MAX_HITS,
                    help=f"max hits per term (default {DEFAULT_MAX_HITS})")
    ap.add_argument("--json", action="store_true", help="print the results as JSON")
    ap.add_argument("--out", "-o", help="write the JSON results to this file")
    a = ap.parse_args(argv)
    if not _clean(a.terms):
        ap.error("no search terms given")
    if not (resolve(a.case) / "case.json").exists():
        raise SystemExit(f"no case at {resolve(a.case)}: run `tokentrail ingest` first")

    res = search_terms(a.case, a.terms, model_path=a.model, include_transcripts=not a.carved_only,
                       include_carved=not a.transcripts_only, case_sensitive=a.case_sensitive,
                       max_hits=a.max_hits)
    if a.out:
        write_json(Path(a.out), res)
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if a.out:
        print(f"wrote {a.out}")
    print(f"\n{res['total_hits']} hit(s) for {', '.join(res['terms'])}: "
          f"{res['transcript_hits_count']} in transcripts, {res['carved_hits_count']} in carved data\n")
    if not res["total_hits"]:
        return 0
    header = (f"{'TERM':<12} | {'TARGET':<18} | {'ITEM':<16} | {'TOKEN POS':<9} | "
              f"{'BYTE OFFSET':<12} | {'SOURCE FILE':<24} | CONTEXT")
    print(header + "\n" + "-" * len(header))
    for h in res["all_hits"]:
        pos = "-" if h["token_pos"] is None else str(h["token_pos"])
        off = "-" if h["file_offset"] is None else f"0x{h['file_offset']:X}"
        src = Path(h["source_file"]).name if h["source_file"] else "-"
        ctx = h["context"][:35] + ("…" if len(h["context"]) > 35 else "")
        print(f"{h['term']:<12} | {h['target']:<18} | {h['item']:<16} | {pos:<9} | {off:<12} | "
              f"{src:<24} | {ctx}")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
