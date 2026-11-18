"""Compare recovered conversations with the chat app's own history to flag possibly deleted chats.

A chat that the engine processed (found in a session file, carved from an image, or in RAM) but that the
app's saved history (Ollama's db.sqlite, LM Studio's conversation JSON files) does not contain is flagged
"possibly deleted". It is a lead, not proof: a chat sent straight to the engine, or with history turned
off, is never in the app's history.

The history is read as text, not through each app's exact table layout or JSON schema, so the check keeps
working when an app changes its format: every text value of every table (SQLite) or every string (JSON)
is collected, and a conversation matches when one of its user messages appears in that text. Two traces
of a deletion are also looked for, as the team's deletion test found them (evidence/app_state/):
the chat's text left in the unused space of the SQLite file or its WAL, and DELETE requests in app logs.

Every file is opened read-only and re-hashed first; a SQLite file is read from a temporary copy, so the
evidence is never opened by SQLite itself.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import struct
import tempfile
import unicodedata
from pathlib import Path

from tokentrail.case import Case
from tokentrail.extract import sha256_file

HISTORY_KINDS = ("sqlite_db", "sqlite_wal", "lmstudio_json", "app_log")
APP_HISTORY = "app chat history"  # the evidence type of an app-history ingest
SQLITE_MAGIC = b"SQLite format 3\x00"
MIN_CHARS = 12      # shorter user messages ("hi", "thanks") match too much to mean anything
MAX_LOG_LINES = 50  # DELETE lines kept per log file
UNCERTAIN = re.compile(r"⟦(AMBIGUOUS|DUPLICATE)")  # E2 markers: the message is not exact
DELETE_LINE = re.compile(r"\bDELETE\b|\bdelet(?:e|ed|ing)\b.{0,40}\b(?:chat|conversation)", re.I)


# --------------------------------------------------------------------------- ingest
def classify(path: Path) -> str | None:
    """Return the history kind of one file, or None if it is not app history."""
    name = path.name.lower()
    try:
        head = path.open("rb").read(4096)
    except OSError:
        return None
    if head.startswith(SQLITE_MAGIC):
        return "sqlite_db"
    if name.endswith(("-wal", ".sqlite-wal", ".db-wal")):
        return "sqlite_wal"
    if name.endswith(".json"):
        text = head.decode("utf-8", "ignore")
        if name.endswith(".conversation.json") or (
                text.lstrip()[:1] in ("{", "[") and ('"role"' in text or '"messages"' in text)):
            return "lmstudio_json"
    if name.endswith(".log"):
        return "app_log"
    return None


def scan(src: Path) -> list[Path]:
    """Return the app-history files in a file or a folder, in a stable order."""
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    return [p for p in files if classify(p)]


# --------------------------------------------------------------------------- read
def _norm(s: str) -> str:
    """Lower case, accents folded, every run of non-word characters one space."""
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", s).split())


def _strings(value) -> list[str]:
    """Every string inside a JSON value."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _sqlite_bytes(case: Case, it: dict) -> bytes | None:
    """The bytes of a SQLite database: the whole file, or the database's extent inside an image."""
    if it.get("discovered_via") != "carved":
        return Path(it["source"]).read_bytes()
    container, off = Path(it["container"]), it["offset"]
    with container.open("rb") as f:
        f.seek(off)
        head = f.read(100)
        if not head.startswith(SQLITE_MAGIC):
            return None
        page = struct.unpack(">H", head[16:18])[0]
        page = 65536 if page == 1 else page
        pages = struct.unpack(">I", head[28:32])[0]
        if not pages:  # an old writer leaves the page count at 0
            return None
        f.seek(off)
        return f.read(page * pages)


def _sqlite_texts(data: bytes) -> tuple[list[str], int]:
    """Every text value of every table, and the number of rows read, from a copy of the database."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "copy.sqlite"
        p.write_bytes(data)
        con = sqlite3.connect(f"file:{p.as_posix()}?mode=ro&immutable=1", uri=True)
        try:
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            texts, rows = [], 0
            for t in tables:
                for row in con.execute(f'SELECT * FROM "{t}"'):
                    rows += 1
                    for v in row:
                        if isinstance(v, bytes):
                            v = v.decode("utf-8", "ignore")
                        if isinstance(v, str) and v.strip():
                            texts.append(v)
            return texts, rows
        finally:
            con.close()


def load(case: Case) -> dict:
    """Read every app-history item of the case.

    Returns {"sources": [...], "live": [normalised text], "raw": [(source, bytes)], "deletes": [...]}.
    "live" is what the app still shows; "raw" is the whole file, unused space included.
    """
    out = {"sources": [], "live": [], "raw": [], "deletes": []}
    for it in case.items():
        if it["kind"] not in HISTORY_KINDS:
            continue
        src = {"item": it["id"], "kind": it["kind"], "file": it["source"], "texts": 0, "error": ""}
        out["sources"].append(src)
        try:
            if it.get("discovered_via") != "carved":
                path = Path(it["source"])
                if sha256_file(path) != it["sha256"]:
                    raise ValueError("changed since ingest; not used")
            elif it["kind"] != "sqlite_db":
                raise ValueError("found inside an image; only a database can be read from there")
            if it["kind"] == "sqlite_db":
                data = _sqlite_bytes(case, it)
                if data is None:
                    raise ValueError("database extent unknown inside the image; not read")
                texts, rows = _sqlite_texts(data)
                src.update(texts=len(texts), rows=rows)
                out["live"] += [_norm(t) for t in texts]
                out["raw"].append((it["id"], data))
            elif it["kind"] == "sqlite_wal":
                out["raw"].append((it["id"], path.read_bytes()))
            elif it["kind"] == "lmstudio_json":
                texts = _strings(json.loads(path.read_text(encoding="utf-8", errors="replace")))
                src["texts"] = len(texts)
                out["live"] += [_norm(t) for t in texts if t.strip()]
            elif it["kind"] == "app_log":
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                hits = [ln.strip() for ln in lines if DELETE_LINE.search(ln)]
                src["texts"] = len(hits)
                out["deletes"] += [{"item": it["id"], "file": it["source"], "line": ln[:300]}
                                   for ln in hits[:MAX_LOG_LINES]]
        except (OSError, ValueError, sqlite3.Error, json.JSONDecodeError) as e:
            src["error"] = str(e)
    out["comparable"] = any(s["kind"] in ("sqlite_db", "lmstudio_json") and not s["error"]
                            for s in out["sources"])
    return out


# --------------------------------------------------------------------------- check
def _keys(turns: list[dict]) -> list[tuple[str, str]]:
    """(original, normalised variants...) of each user message that is exact and long enough.

    A copy found in RAM can start or end mid-word, so variants drop the first or last word.
    """
    out = []
    for t in turns:
        if t.get("role") != "user" or UNCERTAIN.search(t.get("text", "")):
            continue
        n = _norm(t["text"])
        words = n.split()
        for v in (n, " ".join(words[1:]), " ".join(words[:-1]), " ".join(words[1:-1])):
            if len(v) >= MIN_CHARS:
                out.append((t["text"].strip(), v))
    return out


def _remnant(raw: list[tuple[str, bytes]], original: str) -> list[dict]:
    """Where a message's opening words still sit in a database file's bytes (UTF-8 or UTF-16).

    Only the first 32 characters are looked for: a record left in unused space is often cut short."""
    probe = original[:32].strip()
    found = []
    for item, data in raw:
        for enc in ("utf-8", "utf-16-le"):
            at = data.find(probe.encode(enc))
            if at >= 0:
                found.append({"item": item, "offset": at, "encoding": enc})
                break
    return found


def check(conversations: list[dict], hist: dict) -> list[dict | None]:
    """Status of each conversation, in order (None when the case holds no app history to compare).

    {"status": "in_history" | "possibly_deleted" | "not_checked", "message": first user message used,
     "remnants": [...]} ; remnants are only looked for when the chat is not in the live history.
    """
    if not hist.get("comparable"):
        return [None] * len(conversations)
    live = [f" {s} " for s in hist["live"]]
    out = []
    for c in conversations:
        keys = _keys(c["turns"])
        if not keys:
            out.append({"status": "not_checked", "message": "", "remnants": [],
                        "why": "no exact user message long enough to compare"})
            continue
        hit = next((orig for orig, v in keys if any(f" {v} " in s for s in live)), None)
        if hit is not None:
            out.append({"status": "in_history", "message": hit, "remnants": []})
            continue
        first = keys[0][0]
        rem = []
        for orig in dict.fromkeys(o for o, _ in keys):
            rem = _remnant(hist["raw"], orig)
            if rem:
                first = orig
                break
        out.append({"status": "possibly_deleted", "message": first, "remnants": rem})
    return out


def short(path: str) -> str:
    """The file name of a history source, for the report."""
    return os.path.basename(path.rsplit("@", 1)[0]) or path
