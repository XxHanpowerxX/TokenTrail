"""Compare TokenTrail with strings, Volatility and LangurTrace on the team's captured evidence.

Every tool is scored on the same targets from the ground truth: the 20 planted canaries, and each
user and assistant message, whole. A tool's output counts a target when it contains it verbatim
(whitespace collapsed; the last reply may lack its last word, which llama.cpp never caches).
Tools that name roles are also scored on whether the message sits in a turn with the right role.

strings is given each target's exact text and searches the evidence bytes for it as one string,
in UTF-8, JSON-escaped UTF-8 or UTF-16LE: what strings + a search finds when the analyst already
knows the text. Run from the repo root with the poc/.venv Python, at most 8 processes:

    python -m experiments.comparison.run <evidence dir> <work dir> <tool> [<evidence>...]
"""

import csv
import glob
import html
import json
import mmap
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import model_view

import recovery  # noqa: F401  (puts poc/src on sys.path)

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "results.csv")
FIELDS = ["evidence", "capture", "tool", "method", "canaries", "user", "assistant", "with_role"]


def norm(s: str) -> str:
    """Whitespace collapsed, so line breaks and indentation do not decide a match."""
    return " ".join(s.split())


def chats(capture: str) -> list[dict]:
    """Return the scripted chats of one capture.

    Each has its canaries, and its user and assistant messages as the model saw them (an earlier
    reply without its <think> block).
    """
    out = []
    for p in sorted(glob.glob(os.path.join(capture, "ground_truth", "*.json"))):
        g = json.loads(Path(p).read_text(encoding="utf-8"))
        msgs = [m for m in model_view(g["messages"]) if m["role"] in ("user", "assistant")]
        out.append({"chat": g["id"], "canaries": g["canaries"], "messages": msgs})
    return out


def targets(chat_list: list[dict]) -> list[tuple[str, str, str]]:
    """Return (kind, role, text) for each canary and message.

    A chat's last reply is searched without its last word, which llama.cpp never caches.
    """
    out = []
    for c in chat_list:
        out += [("canary", "", x) for x in c["canaries"]]
        last = max((i for i, m in enumerate(c["messages"]) if m["role"] == "assistant"), default=-1)
        for i, m in enumerate(c["messages"]):
            text = m["content"].strip()
            if i == last and " " in text:  # its final sampled token is never cached
                text = text.rsplit(None, 1)[0]
            out.append((m["role"], m["role"], text))
    return out


def tally(found: list[bool], tg: list[tuple[str, str, str]], roles: list[bool] | None) -> dict:
    """Return the counts per kind, as 'found/total'."""
    row = {}
    for kind in ("canary", "user", "assistant"):
        idx = [i for i, t in enumerate(tg) if t[0] == kind]
        row["canaries" if kind == "canary" else kind] = f"{sum(found[i] for i in idx)}/{len(idx)}"
    msgs = [i for i, t in enumerate(tg) if t[0] != "canary"]
    row["with_role"] = f"{sum(roles[i] for i in msgs)}/{len(msgs)}" if roles else "-"
    return row


# --------------------------------------------------------------------------- strings
def _needles(text: str) -> set[bytes]:
    """Return the forms a known text takes in bytes: UTF-8, JSON-escaped (two ways), UTF-16LE."""
    js, js_utf8 = json.dumps(text)[1:-1], json.dumps(text, ensure_ascii=False)[1:-1]
    return {text.encode(), js.encode(), js_utf8.encode(), text.encode("utf-16-le")}


def _search(args: tuple[str, list[str]]) -> list[bool]:
    path, texts = args
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        return [any(mm.find(n) != -1 for n in _needles(t)) for t in texts]


def strings_found(paths: list[str], tg: list[tuple[str, str, str]]) -> list[bool]:
    """Whether each target is in any of the files' bytes; 8 worker processes."""
    texts = [t[2] for t in tg]
    parts = [texts[i::8] for i in range(8)]
    found = [False] * len(texts)
    with ProcessPoolExecutor(8) as pool:
        for path in paths:
            for k, res in enumerate(pool.map(_search, [(path, p) for p in parts])):
                for j, ok in enumerate(res):
                    found[k + 8 * j] |= ok
    return found


# --------------------------------------------------------------------------- transcripts
def transcript_found(
    turns: list[dict], tg: list[tuple[str, str, str]]
) -> tuple[list[bool], list[bool]]:
    """Whether each target is in the recovered text, and in a turn of its role."""
    allt = norm(" ".join((t.get("text") or "") + " " + (t.get("reasoning") or "") for t in turns))
    by_role = {}
    for t in turns:
        by_role.setdefault(t.get("role"), []).append(norm(t.get("text") or ""))
    found = [norm(x) in allt for _, _, x in tg]
    roles = [bool(r) and any(norm(x) in s for s in by_role.get(r, [])) for _, r, x in tg]
    return found, roles


def write(rows: list[dict]) -> None:
    """Add rows to results.csv, replacing earlier rows of the same evidence, tool and method."""
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    old = []
    if os.path.exists(RESULTS):
        with open(RESULTS, encoding="utf-8") as f:
            old = list(csv.DictReader(f))
    key = lambda r: (r["evidence"], r["capture"], r["tool"], r["method"])  # noqa: E731
    new = {key(r) for r in rows}
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(sorted([r for r in old if key(r) not in new] + rows, key=key))


def evidence(ev: str) -> list[tuple[str, str, list[str], list[str]]]:
    """(evidence name, capture, files strings reads, capture records) for every scored item.

    The disk image holds the slots of both llama.cpp captures, and the app files hold LM Studio's
    log of both LM Studio captures. Their user prompts are the same in both, so each is scored
    once, against both captures' targets with duplicates removed.
    """
    runs, cap = os.path.join(REPO, "poc", "runs"), os.path.join(ev, "capture_records")
    slots = ["q8b_think_off_fa_on", "q8b_think_on_fa_on"]
    lms = ["lmstudio_q8b_think_off", "lmstudio_q8b_think_on"]
    out = [(f"slots/{s}", s, glob.glob(f"{ev}/slots/{s}/*.bin"), [f"{runs}/{s}"]) for s in slots]
    disk = ("disk_images/q8b_deleted", "both q8b llama.cpp captures")
    out.append((*disk, [f"{ev}/{disk[0]}/disk.img"], [f"{runs}/{s}" for s in slots]))
    for c in ["ollama_q8b_think_off", "ollama_q8b_think_on", *lms]:
        dump = f"{c.split('_')[0]}_dumps/{c}"
        out.append((dump, c, [f"{ev}/{dump}/runner.dmp"], [f"{cap}/{c}"]))
    vm = "ollama_vm_q8b_think_off"
    out.append(("ram_image_ollama_vm", vm, [f"{ev}/ram_image_ollama_vm/ram.raw"], [f"{cap}/{vm}"]))
    for state in ("with_chats", "after_deletion"):
        paths = glob.glob(f"{ev}/app_state/{state}/*")
        files = [p for p in paths if os.path.isfile(p) and os.path.getsize(p)]
        out.append(
            (f"app_state/{state}", "both LM Studio captures", files, [f"{cap}/{c}" for c in lms])
        )
    return out


def tokentrail_turns(case: str) -> dict[str, list[dict]]:
    """Recovered turns of a TokenTrail case folder, per method."""
    out = {}
    for p in glob.glob(os.path.join(case, "recovered", "*.json")):
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        for k in ("e1", "e2"):
            if (r.get(k) or {}).get("status") == "ok":
                out.setdefault(k.upper(), []).extend(r[k]["turns"])
    for p in glob.glob(os.path.join(case, "memory", "*.json")):
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        for key, method in (("e2_sessions", "E2"), ("e1_token_runs", "E1")):
            for s in r.get(key, []):
                if s.get("status") == "ok":
                    out.setdefault(method, []).extend(s["turns"])
    return out


def rebuild_app_folders(ev: str, work: str) -> None:
    """Copy each collected app file back to its original path, for LangurTrace.

    The app files were collected flat (auto-NNNNN__name); app_state/<state>.json gives each one's
    source path. The copy goes to <work>/langur/<state>/collect/C/..., never into the evidence.
    """
    for state in ("with_chats", "after_deletion"):
        man = json.loads(Path(ev, "app_state", f"{state}.json").read_text(encoding="utf-8"))
        for it in man["items"]:
            found = glob.glob(
                os.path.join(ev, "app_state", state, "**", f"{it['id']}__*"), recursive=True
            )
            if found:
                rel = it["source"].split(":", 1)[1].lstrip("\\/")  # C:\Users\... -> Users\...
                dst = Path(work, "langur", state, "collect", "C", rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(found[0], dst)


def main(ev: str, work: str, tool: str, only: list[str]) -> None:
    """Score one tool on the evidence named (all by default) and add the rows to results.csv."""
    rows = []
    for name, capture, files, gt in evidence(ev):
        if only and name not in only:
            continue
        n = len(rows)
        tg = list(dict.fromkeys(t for g in gt for t in targets(chats(g))))
        results = []  # (method, found per target, found in a turn of its role, or None)
        if tool == "strings":
            results.append(("known text in the bytes", strings_found(files, tg), None))
        elif tool == "volatility":  # the runner's memory from windows.memmap, searched like strings
            dumps = glob.glob(os.path.join(work, "vol_out", name.replace("/", "__"), "*.dmp"))
            if dumps:
                results.append(
                    ("memmap of llama-server + known text", strings_found(dumps, tg), None)
                )
        elif tool == "langurtrace":  # its reports (HTML, CSV) for the rebuilt app folders
            pattern = os.path.join(work, "langur", name.split("/")[-1], "out_*", "**", "*")
            paths = [p for p in glob.glob(pattern, recursive=True) if os.path.isfile(p)]
            if paths:  # tags stripped per file, so a stray "<" cannot swallow the next file
                untag = (
                    re.sub(r"<[^>]+>", " ", Path(p).read_text(encoding="utf-8")) for p in paths
                )
                text = norm(html.unescape(" ".join(untag)))
                results.append(("app records", [norm(x) in text for _, _, x in tg], None))
        # TokenTrail: its case, and its case for Volatility's dump (<case>__volatility)
        elif tool == "tokentrail":
            case = os.path.join(work, "cases", name.replace("/", "__"))
            for folder, how in ((case, ""), (case + "__volatility", "Volatility memmap, then ")):
                for method, turns in sorted(tokentrail_turns(folder).items()):
                    results.append((how + method, *transcript_found(turns, tg)))
        base = {"evidence": name, "capture": capture, "tool": tool}
        rows += [dict(base, method=m, **tally(f, tg, r)) for m, f, r in results]
        print(rows[n:] or f"{name}: nothing to score", flush=True)
    write(rows)


if __name__ == "__main__":
    if sys.argv[3] == "rebuild":
        rebuild_app_folders(sys.argv[1], sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
