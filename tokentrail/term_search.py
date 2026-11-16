"""Search decoded transcripts and carved data for terms, with the source file,
byte offset, and token position of each hit.

Supports:
1. Decoded transcripts:
   - Recovered sessions (E1 and E2) from slot files, session files, and memory images.
   - Maps character matches inside message text (and reasoning/<think> blocks) to the
     exact token position (pos), token ID, and source file byte offset.
2. Carved data:
   - Carved slot/session files (.slot.bin) from disk images and memory dumps.
   - Carved token-ID arrays (int32/int64 token runs without headers).
   - Carved text runs and raw carved chunks.
   - Reports the source container file, exact byte offset in that container, and
     the token position (pos) within the token sequence.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from tokentrail.case import Case, resolve, utc_now, write_json
from tokentrail.extract import SlotExtraction, parse_slot_file
from tokentrail import tokens as _tokens

CONTEXT_CHARS = 40
DEFAULT_MAX_HITS = 100
CHUNK_SIZE = 16 << 20  # 16 MB


# --------------------------------------------------------------------------- #
# Hit Data Structures                                                         #
# --------------------------------------------------------------------------- #
@dataclass
class TermHit:
    term: str
    target: str                  # "decoded_transcript" | "carved_data"
    item: str                    # e.g. "I01-slot-00000" or "c1.slot"
    source_file: str             # path to evidence/container file or slot file
    file_offset: Optional[int]   # exact byte offset in source_file
    token_pos: Optional[int]     # 0-indexed token position in sequence
    token_id: Optional[int] = None      # token ID integer if known
    token_text: Optional[str] = None    # decoded string piece of token if known
    token_span: Optional[list[int]] = None  # [start_pos, end_pos] if multi-token match
    role: Optional[str] = None          # "user", "assistant", "system", etc.
    in_reasoning: bool = False          # True if hit is inside <think> / reasoning
    char_offset: Optional[int] = None   # character offset in turn text
    turn_index: Optional[int] = None    # index of turn in conversation
    method: Optional[str] = None        # "e1", "e2", "carved_slot", "carved_tokens", etc.
    context: str = ""                   # snippet around hit
    notes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _snippet(text: str, at: int, n: int, context: int = CONTEXT_CHARS) -> str:
    """Return a snippet with ellipses around the match span [at : at + n]."""
    a = max(0, at - context)
    b = min(len(text), at + n + context)
    lead = "…" if a > 0 else ""
    trail = "…" if b < len(text) else ""
    snip = text[a:b].replace("\r", "").replace("\n", " ")
    return lead + snip + trail


# --------------------------------------------------------------------------- #
# Token-to-Character Alignment                                                #
# --------------------------------------------------------------------------- #
class TokenAlignment:
    """Aligns token sequence to decoded string text, mapping character indices
    to token positions (pos) and vice versa.
    """

    def __init__(
        self,
        model: Any,
        ids: list[int],
        start_pos: int = 0,
        target_text: Optional[str] = None,
    ):
        self.model = model
        self.ids = [int(x) for x in ids]
        self.start_pos = start_pos
        self.target_text = target_text
        # list of (seq_pos, token_id, piece_str, char_start, char_end)
        self.spans: list[tuple[int, int, str, int, int]] = []
        self.full_text = ""
        self._build_alignment()

    def _build_alignment(self) -> None:
        if not self.model or not self.ids:
            return
        from tt_common import detok, token_bytes  # lazy import

        if self.target_text is not None:
            # Align token pieces directly within target_text (e.g. turn message body)
            cur = 0
            for i, tid in enumerate(self.ids):
                pos = self.start_pos + i
                try:
                    b = token_bytes(self.model, tid, show_special=False)
                    piece = b.decode("utf-8", errors="replace")
                except Exception:
                    piece = ""
                if not piece:
                    continue
                at = self.target_text.find(piece, cur)
                if at != -1:
                    self.spans.append((pos, tid, piece, at, at + len(piece)))
                    cur = at + len(piece)
            self.full_text = self.target_text
            return

        pieces: list[str] = []
        # detokenize token by token
        for i, tid in enumerate(self.ids):
            try:
                b = token_bytes(self.model, tid, show_special=False)
                s = b.decode("utf-8", errors="replace")
            except Exception:
                s = ""
            pieces.append(s)

        # Build character spans
        cur = 0
        buf = []
        for i, (tid, piece) in enumerate(zip(self.ids, pieces)):
            pos = self.start_pos + i
            start_char = cur
            end_char = cur + len(piece)
            self.spans.append((pos, tid, piece, start_char, end_char))
            buf.append(piece)
            cur = end_char
        self.full_text = "".join(buf)

    def find_token_for_char(
        self, char_idx: int
    ) -> tuple[Optional[int], Optional[int], Optional[str]]:
        """Given a character offset in full_text, return (token_pos, token_id, token_text)."""
        if not self.spans:
            return None, None, None
        for pos, tid, piece, s, e in self.spans:
            if s <= char_idx < e or (char_idx == s == e):
                return pos, tid, piece
        # if character is at or past end, return last token
        last_pos, last_tid, last_piece, _, _ = self.spans[-1]
        return last_pos, last_tid, last_piece

    def find_token_span_for_chars(self, char_start: int, char_end: int) -> list[int]:
        """Given a character span [char_start, char_end], return list of token positions covered."""
        covered = []
        for pos, _, _, s, e in self.spans:
            if max(s, char_start) < min(e, char_end) or (s == char_start and s == e):
                covered.append(pos)
        if not covered and self.spans:
            p, _, _ = self.find_token_for_char(char_start)
            if p is not None:
                covered.append(p)
        return covered


def _load_model_safe(model_path: str | Path | None) -> Any:
    """Attempt to load a GGUF model via tt_common or vocab_model for decoding/alignment."""
    if not model_path:
        return None
    p = str(model_path)
    if not os.path.isfile(p):
        return None
    try:
        import sys
        repo_poc = Path(__file__).resolve().parent.parent / "poc" / "src"
        if repo_poc.exists() and str(repo_poc) not in sys.path:
            sys.path.insert(0, str(repo_poc))
        from tt_common import Model
        return Model(p)
    except Exception:
        try:
            from tokentrail.cli import vocab_model
            return vocab_model(p)
        except Exception:
            return None


def _find_candidate_models(case: Optional[Case], user_model: str | Path | None) -> list[str]:
    """Gather candidate model paths from user arg, case items, and common folders."""
    candidates: list[str] = []
    if user_model:
        p = str(Path(user_model).resolve())
        if os.path.isfile(p) and p not in candidates:
            candidates.append(p)
    if case and case.root.exists():
        # Check case items
        for it in case.items():
            if it.get("kind") == "gguf_model" and it.get("source"):
                src = str(it["source"])
                if os.path.isfile(src) and src not in candidates:
                    candidates.append(src)
        # Check recovered item jsons for recorded model paths
        for r in case.recovered():
            mpath = (r.get("model") or {}).get("path")
            if mpath and os.path.isfile(mpath) and mpath not in candidates:
                candidates.append(mpath)
    return candidates


# --------------------------------------------------------------------------- #
# Decoded Transcripts Search                                                  #
# --------------------------------------------------------------------------- #
def search_decoded_transcripts(
    case_or_records: Case | list[dict] | str | Path,
    terms: list[str] | str,
    *,
    model: Any = None,
    case: Optional[Case] = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> list[TermHit]:
    """Search decoded transcripts (E1, E2, and memory sessions) for terms.

    Reports source file, container byte offset, and token position (pos) for each hit.
    """
    if isinstance(terms, str):
        terms = [terms]
    terms = [t.strip() for t in terms if t.strip()]
    if not terms:
        return []

    # Resolve case and recovered items
    records: list[dict] = []
    if isinstance(case_or_records, Case):
        case = case_or_records
        records = case.recovered()
    elif isinstance(case_or_records, (str, Path)):
        p = Path(case_or_records)
        if (p / "case.json").exists():
            case = Case(p)
            records = case.recovered()
        elif p.is_file() and p.suffix == ".json":
            records = [json.loads(p.read_text(encoding="utf-8"))]
        else:
            case = Case(resolve(str(case_or_records)))
            if (case.root / "case.json").exists():
                records = case.recovered()
    elif isinstance(case_or_records, list):
        records = case_or_records

    # Also include memory_results from case if available
    mem_results: list[dict] = []
    if case and (case.root / "memory").exists():
        mem_results = case.memory_results()

    # Build manifest lookup: item_id -> manifest item dict
    manifest_items: dict[str, dict] = {}
    if case:
        for it in case.items():
            manifest_items[it["id"]] = it

    # Try loading a model if not provided
    if model is None:
        cands = _find_candidate_models(case, None)
        for c in cands:
            m = _load_model_safe(c)
            if m:
                model = m
                break

    hits: list[TermHit] = []

    # 1. Search recovered session records (slot files, sessions)
    for r in records:
        item_id = r.get("item", "unknown")
        man_item = manifest_items.get(item_id, {})
        source_file = man_item.get("container") or r.get("source") or man_item.get("source") or ""
        item_container_offset = r.get("offset") or man_item.get("offset") or 0
        tokens_offset = (man_item.get("extraction") or {}).get("tokens_offset", 12)

        # Get token IDs for item if available
        item_tokens: list[int] = (
            (man_item.get("extraction") or {}).get("tokens")
            or (r.get("e1") or {}).get("ids")
            or []
        )

        # If not in manifest/json, try reading from slot file directly
        if not item_tokens and case and man_item.get("carved_path"):
            slot_p = case.root / man_item["carved_path"]
            if slot_p.exists():
                try:
                    from tokentrail.layer0 import read_tokens
                    tk = read_tokens(slot_p)
                    item_tokens = tk.get("ids", [])
                except Exception:
                    pass

        # Try to use this specific record's model if we don't have one
        rec_model = model
        if rec_model is None and (r.get("model") or {}).get("path"):
            rec_model = _load_model_safe(r["model"]["path"])

        # Examine methods: E1, E2, or top-level turns
        methods_to_check: list[tuple[str, list[dict]]] = []
        for m_name in ("e1", "e2"):
            m_res = r.get(m_name) or {}
            if m_res.get("status") == "ok" and m_res.get("turns"):
                methods_to_check.append((m_name, m_res["turns"]))
        if not methods_to_check and r.get("turns"):
            methods_to_check.append((r.get("shown") or "transcript", r["turns"]))

        for method_name, turns in methods_to_check:
            for turn_idx, t in enumerate(turns):
                t_start = t.get("start", 0)
                t_end = t.get("end", t_start)
                role = t.get("role")

                # Search both text and reasoning
                for field_name in ("text", "reasoning"):
                    body = t.get(field_name) or ""
                    if not body:
                        continue
                    in_reasoning = (field_name == "reasoning")

                    # If we have token IDs and a model, build token alignment for this turn body
                    aligner = None
                    if item_tokens and rec_model and 0 <= t_start < len(item_tokens):
                        turn_ids = item_tokens[t_start:t_end]
                        aligner = TokenAlignment(
                            rec_model, turn_ids, start_pos=t_start, target_text=body
                        )

                    for term in terms:
                        term_needle = term if case_sensitive else term.lower()
                        haystack = body if case_sensitive else body.lower()
                        start_search = 0
                        found_count = 0

                        while (at := haystack.find(term_needle, start_search)) != -1:
                            if found_count >= max_hits:
                                break

                            # Calculate token position and file offset
                            tok_pos: Optional[int] = None
                            tok_id: Optional[int] = None
                            tok_text: Optional[str] = None
                            tok_span: Optional[list[int]] = None
                            byte_offset: Optional[int] = None

                            if aligner and aligner.spans:
                                # Exact token alignment from vocabulary pieces
                                p, tid, piece = aligner.find_token_for_char(at)
                                tok_pos = p
                                tok_id = tid
                                tok_text = piece
                                span = aligner.find_token_span_for_chars(at, at + len(term))
                                if span and len(span) > 1:
                                    tok_span = [span[0], span[-1]]
                            else:
                                # Proportional mapping between turn start and end
                                n_tokens_in_turn = max(1, t_end - t_start)
                                frac = at / max(1, len(body))
                                tok_pos = t_start + int(frac * n_tokens_in_turn)
                                if item_tokens and 0 <= tok_pos < len(item_tokens):
                                    tok_id = item_tokens[tok_pos]

                            # Physical byte offset calculation:
                            # container_offset + tokens_offset + token_pos * 4
                            if tok_pos is not None:
                                byte_offset = item_container_offset + tokens_offset + tok_pos * 4
                            elif item_container_offset is not None:
                                byte_offset = item_container_offset

                            ctx = _snippet(body, at, len(term))
                            hit = TermHit(
                                term=term,
                                target="decoded_transcript",
                                item=item_id,
                                source_file=source_file,
                                file_offset=byte_offset,
                                token_pos=tok_pos,
                                token_id=tok_id,
                                token_text=tok_text,
                                token_span=tok_span,
                                role=role,
                                in_reasoning=in_reasoning,
                                char_offset=at,
                                turn_index=turn_idx,
                                method=method_name,
                                context=ctx,
                                notes={
                                    "item_offset": item_container_offset,
                                    "tokens_offset": tokens_offset,
                                    "turn_start": t_start,
                                    "turn_end": t_end,
                                    "field": field_name,
                                },
                            )
                            hits.append(hit)
                            start_search = at + 1
                            found_count += 1

    # 2. Search memkv memory dump recovery results
    for mres in mem_results:
        ingest_label = mres.get("ingest", "memory")
        source_file = mres.get("source", "")
        mem_model = model or _load_model_safe(mres.get("model_file"))

        for key, method_name in (("e2_sessions", "e2"), ("e1_token_runs", "e1")):
            for sess in mres.get(key, []):
                sess_id = f"{ingest_label}-{sess.get('id', 'sess')}"
                sess_offset = sess.get("offset") or (sess.get("blocks", [{}])[0].get("offset", 0))
                sess_tokens = sess.get("tokens") or []

                for turn_idx, t in enumerate(sess.get("turns", [])):
                    t_start = t.get("start", 0)
                    t_end = t.get("end", t_start)
                    role = t.get("role")

                    for field_name in ("text", "reasoning"):
                        body = t.get(field_name) or ""
                        if not body:
                            continue
                        in_reasoning = (field_name == "reasoning")

                        aligner = None
                        if sess_tokens and mem_model and 0 <= t_start < len(sess_tokens):
                            turn_ids = sess_tokens[t_start:t_end]
                            aligner = TokenAlignment(
                                mem_model, turn_ids, start_pos=t_start, target_text=body
                            )

                        for term in terms:
                            term_needle = term if case_sensitive else term.lower()
                            haystack = body if case_sensitive else body.lower()
                            start_search = 0
                            found_count = 0

                            while (at := haystack.find(term_needle, start_search)) != -1:
                                if found_count >= max_hits:
                                    break

                                tok_pos = None
                                tok_id = None
                                tok_text = None
                                tok_span = None

                                if aligner and aligner.spans:
                                    p, tid, piece = aligner.find_token_for_char(at)
                                    tok_pos = p
                                    tok_id = tid
                                    tok_text = piece
                                    span = aligner.find_token_span_for_chars(at, at + len(term))
                                    if span and len(span) > 1:
                                        tok_span = [span[0], span[-1]]
                                else:
                                    n_tokens_in_turn = max(1, t_end - t_start)
                                    frac = at / max(1, len(body))
                                    tok_pos = t_start + int(frac * n_tokens_in_turn)
                                    if sess_tokens and 0 <= tok_pos < len(sess_tokens):
                                        tok_id = sess_tokens[tok_pos]

                                byte_offset = None
                                if tok_pos is not None and sess_offset is not None:
                                    # in memory token runs, token width is 4 bytes
                                    byte_offset = sess_offset + tok_pos * 4

                                ctx = _snippet(body, at, len(term))
                                hit = TermHit(
                                    term=term,
                                    target="decoded_transcript",
                                    item=sess_id,
                                    source_file=source_file,
                                    file_offset=byte_offset,
                                    token_pos=tok_pos,
                                    token_id=tok_id,
                                    token_text=tok_text,
                                    token_span=tok_span,
                                    role=role,
                                    in_reasoning=in_reasoning,
                                    char_offset=at,
                                    turn_index=turn_idx,
                                    method=method_name,
                                    context=ctx,
                                    notes={"session_offset": sess_offset, "field": field_name},
                                )
                                hits.append(hit)
                                start_search = at + 1
                                found_count += 1

    return hits


# --------------------------------------------------------------------------- #
# Carved Data Search                                                          #
# --------------------------------------------------------------------------- #
def search_carved_data(
    case_or_manifests: Case | list[dict] | str | Path,
    terms: list[str] | str,
    *,
    model: Any = None,
    case: Optional[Case] = None,
    case_sensitive: bool = False,
    max_hits: int = DEFAULT_MAX_HITS,
) -> list[TermHit]:
    """Search carved artifacts (carved slot files, carved token arrays, carved text runs)

    for terms, reporting source file, container byte offset, and token position (pos).
    """
    if isinstance(terms, str):
        terms = [terms]
    terms = [t.strip() for t in terms if t.strip()]
    if not terms:
        return []

    # Resolve items
    manifest_items: list[dict] = []
    carved_dir_files: list[Path] = []

    if isinstance(case_or_manifests, Case):
        case = case_or_manifests
        manifest_items = case.items()
        carved_dir_files = list(case.root.glob("ingest/*/carved/*"))
    elif isinstance(case_or_manifests, (str, Path)):
        p = Path(case_or_manifests)
        if (p / "case.json").exists():
            case = Case(p)
            manifest_items = case.items()
            carved_dir_files = list(case.root.glob("ingest/*/carved/*"))
        elif p.is_dir():
            carved_dir_files = list(p.rglob("*"))
        elif p.is_file():
            carved_dir_files = [p]
    elif isinstance(case_or_manifests, list):
        manifest_items = case_or_manifests

    # Load model if available
    if model is None:
        cands = _find_candidate_models(case, None)
        for c in cands:
            m = _load_model_safe(c)
            if m:
                model = m
                break

    hits: list[TermHit] = []

    # Filter for carved or memory-scanned items from manifests
    carved_items = [
        it for it in manifest_items
        if it.get("discovered_via") in ("carved", "memory-scan")
        or it.get("carved_path")
        or "carve" in it.get("id", "").lower()
    ]

    seen_carved_paths = set()

    # 1. Search carved manifest items
    for it in carved_items:
        item_id = it.get("id", "carved-item")
        kind = it.get("kind", "")
        source_file = it.get("container") or it.get("source") or ""
        item_container_offset = it.get("offset") or 0
        carved_path = it.get("carved_path")

        slot_file_path: Optional[Path] = None
        if case and carved_path:
            p = case.root / carved_path
            if p.exists():
                slot_file_path = p
                seen_carved_paths.add(p.resolve())

        # A. Carved slot files (llama_slot / llama_session)
        is_slot = kind in ("llama_slot", "llama_session") or (
            slot_file_path and slot_file_path.name.endswith(".slot.bin")
        )
        if is_slot:
            ext = it.get("extraction") or {}
            tokens = ext.get("tokens") or []
            tokens_offset = ext.get("tokens_offset", 12)

            if not tokens and slot_file_path:
                try:
                    from tokentrail.layer0 import read_tokens
                    tk = read_tokens(slot_file_path)
                    tokens = tk.get("ids", [])
                except Exception:
                    pass

            # Search in decoded tokens if model is available
            if tokens and model:
                from tt_common import detok
                aligner = TokenAlignment(model, tokens, start_pos=0)
                body = aligner.full_text

                for term in terms:
                    term_needle = term if case_sensitive else term.lower()
                    haystack = body if case_sensitive else body.lower()
                    start_search = 0
                    found_count = 0

                    while (at := haystack.find(term_needle, start_search)) != -1:
                        if found_count >= max_hits:
                            break
                        p, tid, piece = aligner.find_token_for_char(at)
                        span = aligner.find_token_span_for_chars(at, at + len(term))
                        tok_span = [span[0], span[-1]] if span and len(span) > 1 else None

                        file_offset = None
                        if p is not None:
                            file_offset = item_container_offset + tokens_offset + p * 4

                        ctx = _snippet(body, at, len(term))
                        hit = TermHit(
                            term=term,
                            target="carved_data",
                            item=item_id,
                            source_file=source_file,
                            file_offset=file_offset,
                            token_pos=p,
                            token_id=tid,
                            token_text=piece,
                            token_span=tok_span,
                            char_offset=at,
                            method="carved_slot_tokens",
                            context=ctx,
                            notes={
                                "carved_path": carved_path,
                                "container_offset": item_container_offset,
                                "tokens_offset": tokens_offset,
                                "n_tokens": len(tokens),
                            },
                        )
                        hits.append(hit)
                        start_search = at + 1
                        found_count += 1

            # Also search raw carved slot file for UTF-8 / UTF-16 strings
            if slot_file_path:
                _search_raw_carved_file(
                    slot_file_path,
                    terms,
                    hits,
                    item_id=item_id,
                    source_file=source_file,
                    base_offset=item_container_offset,
                    tokens_offset=tokens_offset,
                    n_tokens=len(tokens),
                    case_sensitive=case_sensitive,
                    max_hits=max_hits,
                )

        # B. Carved token arrays (llama_token_array / token_run)
        elif kind in ("llama_token_array", "token_run"):
            ext = it.get("extraction") or {}
            tokens = ext.get("tokens") or []
            width = ext.get("width", 4)
            stride = ext.get("stride", 1)

            if tokens and model:
                aligner = TokenAlignment(model, tokens, start_pos=0)
                body = aligner.full_text

                for term in terms:
                    term_needle = term if case_sensitive else term.lower()
                    haystack = body if case_sensitive else body.lower()
                    start_search = 0
                    found_count = 0

                    while (at := haystack.find(term_needle, start_search)) != -1:
                        if found_count >= max_hits:
                            break
                        p, tid, piece = aligner.find_token_for_char(at)
                        span = aligner.find_token_span_for_chars(at, at + len(term))
                        tok_span = [span[0], span[-1]] if span and len(span) > 1 else None

                        file_offset = None
                        if p is not None:
                            file_offset = item_container_offset + p * width * stride

                        ctx = _snippet(body, at, len(term))
                        hit = TermHit(
                            term=term,
                            target="carved_data",
                            item=item_id,
                            source_file=source_file,
                            file_offset=file_offset,
                            token_pos=p,
                            token_id=tid,
                            token_text=piece,
                            token_span=tok_span,
                            char_offset=at,
                            method="carved_token_run",
                            context=ctx,
                            notes={
                                "container_offset": item_container_offset,
                                "width": width,
                                "stride": stride,
                                "n_tokens": len(tokens),
                            },
                        )
                        hits.append(hit)
                        start_search = at + 1
                        found_count += 1

        # C. Carved text artifacts (carved_text / chat_text)
        elif kind in ("carved_text", "chat_text"):
            ext = it.get("extraction") or {}
            text_preview = ext.get("preview") or ""
            # If written to disk (.txt), read the full text
            full_text = text_preview
            if slot_file_path and slot_file_path.suffix == ".txt":
                try:
                    full_text = slot_file_path.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass

            for term in terms:
                term_needle = term if case_sensitive else term.lower()
                haystack = full_text if case_sensitive else full_text.lower()
                start_search = 0
                found_count = 0

                while (at := haystack.find(term_needle, start_search)) != -1:
                    if found_count >= max_hits:
                        break
                    file_offset = item_container_offset + at
                    ctx = _snippet(full_text, at, len(term))
                    hit = TermHit(
                        term=term,
                        target="carved_data",
                        item=item_id,
                        source_file=source_file,
                        file_offset=file_offset,
                        token_pos=None,  # raw text, not token array
                        char_offset=at,
                        method="carved_text",
                        context=ctx,
                        notes={
                            "carved_path": carved_path,
                            "container_offset": item_container_offset,
                        },
                    )
                    hits.append(hit)
                    start_search = at + 1
                    found_count += 1

    # 2. Search standalone carved files on disk not already visited
    for cf in carved_dir_files:
        if cf.resolve() in seen_carved_paths or not cf.is_file():
            continue
        seen_carved_paths.add(cf.resolve())

        # If it's a .slot.bin file:
        if cf.name.endswith(".slot.bin"):
            try:
                from tokentrail.layer0 import read_tokens
                tk = read_tokens(cf)
                tokens = tk.get("ids", [])
                tokens_offset = 24 if tk.get("format") == "server_tokens_v1" else 12
                if tokens and model:
                    aligner = TokenAlignment(model, tokens, start_pos=0)
                    body = aligner.full_text
                    for term in terms:
                        term_needle = term if case_sensitive else term.lower()
                        haystack = body if case_sensitive else body.lower()
                        start_search = 0
                        found_count = 0
                        while (at := haystack.find(term_needle, start_search)) != -1:
                            if found_count >= max_hits:
                                break
                            p, tid, piece = aligner.find_token_for_char(at)
                            span = aligner.find_token_span_for_chars(at, at + len(term))
                            tok_span = [span[0], span[-1]] if span and len(span) > 1 else None
                            foff = tokens_offset + p * 4 if p is not None else None
                            hits.append(TermHit(
                                term=term,
                                target="carved_data",
                                item=cf.name,
                                source_file=str(cf),
                                file_offset=foff,
                                token_pos=p,
                                token_id=tid,
                                token_text=piece,
                                token_span=tok_span,
                                char_offset=at,
                                method="carved_slot_file",
                                context=_snippet(body, at, len(term)),
                                notes={"tokens_offset": tokens_offset, "n_tokens": len(tokens)},
                            ))
                            start_search = at + 1
                            found_count += 1
            except Exception:
                pass

            _search_raw_carved_file(
                cf,
                terms,
                hits,
                item_id=cf.name,
                source_file=str(cf),
                base_offset=0,
                tokens_offset=12,
                n_tokens=0,
                case_sensitive=case_sensitive,
                max_hits=max_hits,
            )

        # If it's a carved text file (.txt):
        elif cf.suffix == ".txt":
            try:
                txt = cf.read_text(encoding="utf-8", errors="replace")
                for term in terms:
                    term_needle = term if case_sensitive else term.lower()
                    haystack = txt if case_sensitive else txt.lower()
                    start_search = 0
                    found_count = 0
                    while (at := haystack.find(term_needle, start_search)) != -1:
                        if found_count >= max_hits:
                            break
                        hits.append(TermHit(
                            term=term,
                            target="carved_data",
                            item=cf.name,
                            source_file=str(cf),
                            file_offset=at,
                            token_pos=None,
                            char_offset=at,
                            method="carved_text_file",
                            context=_snippet(txt, at, len(term)),
                        ))
                        start_search = at + 1
                        found_count += 1
            except Exception:
                pass

    return hits


def _search_raw_carved_file(
    path: Path,
    terms: list[str],
    hits: list[TermHit],
    *,
    item_id: str,
    source_file: str,
    base_offset: int,
    tokens_offset: int,
    n_tokens: int,
    case_sensitive: bool,
    max_hits: int,
) -> None:
    """Scan raw bytes of a carved file for UTF-8 / UTF-16LE representations of terms.

    Maps byte offsets that fall inside the token array to token positions.
    """
    pats = []
    for t in terms:
        for enc in ("utf-8", "utf-16-le"):
            raw = t.encode(enc)
            pats.append((t, enc, raw if case_sensitive else raw.lower()))

    counts: dict[tuple[str, str], int] = {}
    tokens_end = tokens_offset + n_tokens * 4

    try:
        data = path.read_bytes()
    except Exception:
        return

    low_data = data if case_sensitive else data.lower()

    for term, enc, pat in pats:
        at = 0
        while (pos := low_data.find(pat, at)) != -1:
            if counts.get((term, enc), 0) >= max_hits:
                break

            abs_offset = base_offset + pos
            tok_pos: Optional[int] = None
            in_tokens = False

            if n_tokens > 0 and tokens_offset <= pos < tokens_end:
                tok_pos = (pos - tokens_offset) // 4
                in_tokens = True

            # Extract context
            ctx_a = max(0, pos - CONTEXT_CHARS * (2 if enc != "utf-8" else 1))
            ctx_b = min(len(data), pos + len(pat) + CONTEXT_CHARS * (2 if enc != "utf-8" else 1))
            try:
                dec = data[ctx_a:ctx_b].decode(enc, errors="replace")
                ctx_str = dec.replace("\n", " ").replace("\x00", "")
            except Exception:
                ctx_str = f"<raw bytes at offset {pos}>"

            hits.append(TermHit(
                term=term,
                target="carved_data",
                item=item_id,
                source_file=source_file,
                file_offset=abs_offset,
                token_pos=tok_pos,
                char_offset=pos,
                method=f"carved_raw_{enc}",
                context=ctx_str,
                notes={
                    "encoding": enc,
                    "offset_in_carved_file": pos,
                    "in_token_array": in_tokens,
                },
            ))
            counts[(term, enc)] = counts.get((term, enc), 0) + 1
            at = pos + 1


# --------------------------------------------------------------------------- #
# Unified High-Level Search                                                   #
# --------------------------------------------------------------------------- #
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
    """Unified search over decoded transcripts and carved data.

    Returns:
      {
        "utc": ISO-8601 timestamp,
        "terms": list of queried terms,
        "total_hits": int,
        "transcript_hits": list of TermHit dicts,
        "carved_hits": list of TermHit dicts,
        "hits_by_term": {term: list of TermHit dicts},
        "all_hits": list of TermHit dicts
      }
    """
    if isinstance(terms, str):
        terms = [terms]
    clean_terms = [t.strip() for t in terms if t.strip()]
    if not clean_terms:
        raise ValueError("no search terms given")

    # Resolve case if possible
    case: Optional[Case] = None
    if isinstance(case_or_path, Case):
        case = case_or_path
    else:
        p = resolve(str(case_or_path))
        if (p / "case.json").exists():
            case = Case(p)

    model = _load_model_safe(model_path) if model_path else None
    if model is None and case:
        cands = _find_candidate_models(case, None)
        for c in cands:
            m = _load_model_safe(c)
            if m:
                model = m
                break

    transcript_hits: list[TermHit] = []
    carved_hits: list[TermHit] = []

    if include_transcripts:
        target_src = case if case else case_or_path
        transcript_hits = search_decoded_transcripts(
            target_src,
            clean_terms,
            model=model,
            case=case,
            case_sensitive=case_sensitive,
            max_hits=max_hits,
        )

    if include_carved:
        target_src = case if case else case_or_path
        carved_hits = search_carved_data(
            target_src,
            clean_terms,
            model=model,
            case=case,
            case_sensitive=case_sensitive,
            max_hits=max_hits,
        )

    all_hits = transcript_hits + carved_hits

    # Group by term
    hits_by_term: dict[str, list[dict]] = {t: [] for t in clean_terms}
    for h in all_hits:
        d = h.to_dict()
        if h.term in hits_by_term:
            hits_by_term[h.term].append(d)

    return {
        "utc": utc_now(),
        "terms": clean_terms,
        "case": str(case.root) if case else str(case_or_path),
        "total_hits": len(all_hits),
        "transcript_hits_count": len(transcript_hits),
        "carved_hits_count": len(carved_hits),
        "transcript_hits": [h.to_dict() for h in transcript_hits],
        "carved_hits": [h.to_dict() for h in carved_hits],
        "hits_by_term": hits_by_term,
        "all_hits": [h.to_dict() for h in all_hits],
    }


# --------------------------------------------------------------------------- #
# CLI Interface                                                               #
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI runner for term search."""
    parser = argparse.ArgumentParser(
        prog="tokentrail.term_search",
        description=(
            "Search decoded transcripts and carved data with source file/offset "
            "and token position."
        ),
    )
    parser.add_argument(
        "--case", "-c", required=True, help="Path to case folder or case name (e.g. case01)"
    )
    parser.add_argument(
        "--terms", "-t", nargs="+", required=True, help="Search terms (keywords)"
    )
    parser.add_argument(
        "--model", "-m", help="Path to GGUF model file for exact token-to-char alignment"
    )
    parser.add_argument("--carved-only", action="store_true", help="Search only carved data")
    parser.add_argument(
        "--transcripts-only", action="store_true", help="Search only decoded transcripts"
    )
    parser.add_argument(
        "--case-sensitive", action="store_true", help="Perform case-sensitive search"
    )
    parser.add_argument(
        "--max-hits", type=int, default=DEFAULT_MAX_HITS, help="Max hits per term (default 100)"
    )
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    parser.add_argument("--out", "-o", help="Write JSON results to file path")

    args = parser.parse_args(argv)

    include_tx = not args.carved_only
    include_cv = not args.transcripts_only

    res = search_terms(
        args.case,
        args.terms,
        model_path=args.model,
        include_transcripts=include_tx,
        include_carved=include_cv,
        case_sensitive=args.case_sensitive,
        max_hits=args.max_hits,
    )

    if args.out:
        write_json(Path(args.out), res)
        print(f"Saved results to {args.out}")

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    # Human-readable table output
    print(f"\nSearch Results for: {', '.join(res['terms'])}")
    tx_cnt = res["transcript_hits_count"]
    cv_cnt = res["carved_hits_count"]
    print(f"Total hits: {res['total_hits']} (Transcripts: {tx_cnt}, Carved: {cv_cnt})\n")

    if not res["total_hits"]:
        print("No hits found.")
        return 0

    header = (
        f"{'TERM':<12} | {'TARGET':<18} | {'ITEM':<16} | {'TOKEN POS':<9} | "
        f"{'BYTE OFFSET':<12} | {'SOURCE FILE':<24} | {'CONTEXT'}"
    )
    print(header)
    print("-" * len(header))

    for h in res["all_hits"]:
        t_pos_str = str(h["token_pos"]) if h["token_pos"] is not None else "-"
        off_str = f"0x{h['file_offset']:X}" if h["file_offset"] is not None else "-"
        src_name = Path(h["source_file"]).name if h["source_file"] else "-"
        ctx = h["context"][:35] + ("…" if len(h["context"]) > 35 else "")
        print(
            f"{h['term']:<12} | "
            f"{h['target']:<18} | "
            f"{h['item']:<16} | "
            f"{t_pos_str:<9} | "
            f"{off_str:<12} | "
            f"{src_name:<24} | "
            f"{ctx}"
        )

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
