"""Case folder and its hash-chained action log.

Cases live in case/<name>/, next to tokentrail.exe or in the repository (git-ignored). A case is
a name (case01) or a folder path. An ingest with no case name opens the next caseNN.

<case>/
  case.json                 case id, examiner name, created time
  actions.jsonl             one JSON line per action, each with the SHA-256 of the line before
  ingest/<NN>/manifest.json chain-of-custody manifest of one ingest
  ingest/<NN>/carved/       slots carved out of an image
  recovered/<item>.json     transcript and provenance of one recovered slot (.txt: plain text)
  <case id>.html            examiner report
"""

import datetime as _dt
import getpass
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path

from tokentrail import HOME

GENESIS = "0" * 64
CASES = HOME / "case"
UNREADABLE = {"utc": None, "action": "unreadable line", "user": "", "host": "", "details": {},
              "prev_sha256": ""}


def _entry(line: bytes) -> dict | None:
    """One action log line as a dict, or None if it is cut, edited into invalid JSON or not UTF-8."""
    try:
        entry = json.loads(line)
    except ValueError:  # JSONDecodeError and UnicodeDecodeError
        return None
    return entry if isinstance(entry, dict) else None


def utc_now() -> str:
    """Return the current UTC time, ISO 8601 with seconds."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Case:
    """An examiner's case folder. Evidence never lives in it; only manifests and outputs do."""

    def __init__(self, root: str | Path):
        """Open (or prepare to create) the case folder at root."""
        self.root = Path(root).resolve()
        self.log_path = self.root / "actions.jsonl"

    def create_if_missing(self, first_name: str = "", last_name: str = "") -> None:
        """Create the folder and case.json on first use."""
        if (self.root / "case.json").exists():
            return
        self.root.mkdir(parents=True, exist_ok=True)
        name = " ".join(x for x in (first_name.strip(), last_name.strip()) if x)
        meta = {
            "case_id": self.root.name,
            "created_utc": utc_now(),
            "examiner": name or getpass.getuser(),
            "examiner_first_name": first_name.strip(),
            "examiner_last_name": last_name.strip(),
            "tool": "tokentrail",
        }
        (self.root / "case.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.log("case_created", meta)

    def meta(self) -> dict:
        """Return case.json."""
        return json.loads((self.root / "case.json").read_text(encoding="utf-8"))

    def require(self) -> None:
        """Fail unless the case exists."""
        if not (self.root / "case.json").exists():
            raise SystemExit(f"no case at {self.root}: run `tokentrail ingest` first")

    def log(self, action: str, details: dict) -> dict:
        """Append one action, chained to the previous line by its SHA-256."""
        entry = {
            "utc": utc_now(),
            "action": action,
            "user": getpass.getuser(),
            "host": platform.node(),
            "argv": sys.argv,
            "details": details,
            "prev_sha256": self._last_line_sha(),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry

    def _last_line_sha(self) -> str:
        if not self.log_path.exists():
            return GENESIS
        lines = self.log_path.read_bytes().splitlines()
        return hashlib.sha256(lines[-1]).hexdigest() if lines else GENESIS

    def actions(self) -> list[dict]:
        """Return the action log entries; a line that does not read is shown as "unreadable line"."""
        if not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_bytes().splitlines():
            if line:
                entry = _entry(line)
                out.append({**UNREADABLE, **entry} if entry is not None else dict(UNREADABLE))
        return out

    def verify_log(self) -> tuple[bool, int | None]:
        """Return (intact, first broken line number) for the hash chain; (False, None) if missing."""
        if not self.log_path.exists():
            return False, None
        prev = GENESIS
        for n, line in enumerate(self.log_path.read_bytes().splitlines(), 1):
            entry = _entry(line)
            if entry is None or entry.get("prev_sha256") != prev:
                return False, n
            prev = hashlib.sha256(line).hexdigest()
        return True, None

    def new_ingest_dir(self) -> tuple[str, Path]:
        """Return the next ingest label (I01, I02, ...) and its folder."""
        base = self.root / "ingest"
        taken = [int(p.name[1:]) for p in base.glob("I*") if p.name[1:].isdigit()]
        label = f"I{max(taken, default=0) + 1:02d}"  # highest + 1: a removed folder is not reused
        d = base / label
        d.mkdir(parents=True)
        return label, d

    def manifests(self) -> list[dict]:
        """Return every ingest manifest, oldest first."""
        return [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.root / "ingest").glob("*/manifest.json"))
        ]

    def items(self) -> list[dict]:
        """Return every evidence item across ingests."""
        return [it for m in self.manifests() for it in m["items"]]

    def recovered(self) -> list[dict]:
        """Return every recovery result."""
        return [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.root / "recovered").glob("*.json"))
        ]

    def memory_results(self) -> list[dict]:
        """Return the memkv result of every recovered memory image (memory/<ingest>.json)."""
        return [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((self.root / "memory").glob("*.json"))
        ]


def summary(case: Case) -> dict:
    """What a case holds, for listing: examiner, created, evidence, sessions, recoveries, report."""
    meta, mans = case.meta(), case.manifests()
    report = case.root / f"{meta['case_id']}.html"
    size = sum(p.stat().st_size for p in case.root.rglob("*") if p.is_file())
    return {
        "case_id": meta["case_id"], "examiner": meta.get("examiner", ""),
        "created_utc": meta.get("created_utc", ""), "path": str(case.root),
        "evidence": [{"ingest": m.get("ingest"), "input": m.get("input"),
                      "sha256": m.get("input_sha256")} for m in mans],
        "sessions": sum(it["kind"] in ("llama_slot", "llama_session") for m in mans for it in m["items"]),
        "recovered": len(case.recovered()) + len(case.memory_results()),
        "report": str(report) if report.exists() else None,
        "size": size,
    }


def delete(case: Case) -> dict:
    """Delete a case folder. It holds only the tool's outputs, never evidence.

    First a record goes to deleted_cases.jsonl, next to the case folders. It names the case,
    examiner, evidence hashes, the last log line's hash, who and when.
    """
    case.require()
    info = summary(case)
    record = {"deleted_utc": utc_now(), "user": getpass.getuser(), "host": platform.node(),
              "case_id": info["case_id"], "path": info["path"],
              "examiner": info["examiner"], "created_utc": info["created_utc"],
              "evidence": info["evidence"], "log_last_line_sha256": case._last_line_sha()}
    with open(case.root.parent / "deleted_cases.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    shutil.rmtree(case.root)
    return record


def resolve(arg: str | None) -> Path:
    """Return the case folder: a bare name (case01) is under CASES, anything else is a path;
    None gives the next unused caseNN under CASES."""
    if arg is None:
        taken = [int(m.group(1)) for p in CASES.glob("case*") if (m := re.fullmatch(r"case(\d+)", p.name))]
        return CASES / f"case{max(taken, default=0) + 1:02d}"
    if os.sep not in arg and "/" not in arg and not Path(arg).is_absolute():
        return CASES / arg
    return Path(arg)


def exists(arg: str) -> bool:
    """Return whether the named case (or case folder) already exists."""
    return (resolve(arg) / "case.json").exists()


def list_cases() -> list[str]:
    """Return the case names under CASES."""
    return sorted(p.parent.name for p in CASES.glob("*/case.json"))


def safe_name(name: str) -> str:
    """Return name usable as a folder name (letters, digits, - _ . and spaces)."""
    return re.sub(r"[^A-Za-z0-9 _.-]", "_", name.strip()).strip(" .")


def inside(path: Path, root: Path) -> bool:
    """Return whether path is root or below it."""
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def write_json(path: Path, obj) -> None:
    """Write obj as indented UTF-8 JSON."""
    os.makedirs(path.parent, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
