"""Interactive main menu (tokentrail.exe without arguments): ingest, recover, report."""

import os
import sys
import traceback
import webbrowser
from pathlib import Path

from tokentrail import VERSION
from tokentrail.case import CASES, Case, exists, list_cases, resolve, safe_name

LINE = "-" * 64
EVIDENCE = [("Session file", "file", False), ("Disk image", "file", True),
            ("Memory image", "file", True), ("Folder (live triage)", "folder", False)]


def ask(prompt: str, default: str = "") -> str:
    """Read one line; Ctrl+Z / Ctrl+D counts as empty."""
    try:
        return input(prompt).strip()
    except EOFError:
        return default


def choose(title: str, options: list[str], back: str = "Back") -> int | None:
    """Show a numbered list; return the 0-based choice, or None for back."""
    print(f"\n{title}")
    for i, o in enumerate(options, 1):
        print(f"  {i}. {o}")
    print(f"  0. {back}")
    while True:
        a = ask("Select: ", "0")
        if a == "0":
            return None
        if a.isdigit() and 1 <= int(a) <= len(options):
            return int(a) - 1
        print(f"  Enter a number from 0 to {len(options)}.")


def yes(prompt: str, default: bool = True) -> bool:
    """Ask a yes/no question."""
    a = ask(f"{prompt} [{'Y/n' if default else 'y/N'}]: ").lower()
    return default if not a else a.startswith("y")


def browse(kind: str, title: str, types=None) -> str:
    """Open a file or folder picker; returns '' if none is available or nothing was chosen."""
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if kind == "folder":
            p = filedialog.askdirectory(title=title)
        else:
            p = filedialog.askopenfilename(title=title, filetypes=types or [("All files", "*.*")])
        root.destroy()
        return p or ""
    except Exception:
        return ""


def ask_path(kind: str, what: str, types=None) -> Path | None:
    """Ask for a path (typed, pasted or dragged in); empty opens a picker."""
    while True:
        p = ask(f"Path to the {what} (drag it here, or press Enter to browse; 0 to go back): ")
        if p == "0":
            return None
        if not p:
            p = browse(kind, f"Select the {what}", types)
            if not p:
                print("  Nothing selected.")
                continue
        p = Path(p.strip().strip('"').strip("'"))
        if (kind == "folder" and p.is_dir()) or (kind == "file" and p.is_file()):
            return p
        print(f"  Not found or not a {kind}: {p}")


def pick_case(action: str) -> Case | None:
    """Let the examiner pick an existing case by number, name or folder path."""
    names = list_cases()
    opts = names + ["Another case folder (enter a path)"]
    i = choose(f"Which case do you want to {action}?", opts)
    if i is None:
        return None
    if i < len(names):
        return Case(resolve(names[i]))
    p = ask_path("folder", "case folder")
    if p is None:
        return None
    if not (p / "case.json").exists():
        print("  That folder is not a TokenTrail case.")
        return None
    return Case(p)


# --------------------------------------------------------------------------- actions
def do_ingest() -> None:
    """1. Ingest: evidence type, path, examiner, case name; prints case and SHA-256."""
    from tokentrail.cli import ingest

    t = choose("What kind of evidence?", [e[0] for e in EVIDENCE])
    if t is None:
        return
    label, kind, image = EVIDENCE[t]
    src = ask_path(kind, label.lower())
    if src is None:
        return
    print("\nThe evidence is opened read-only: TokenTrail never writes to it.")

    print("\nExaminer information")
    first = ""
    while not first:
        first = ask("  First name: ")
    last = ask("  Last name: ")

    while True:
        name = safe_name(ask("\nCase name (press Enter to assign a case number): "))
        if not name:
            root = resolve(None)
            print(f"  Assigned case number: {root.name}")
            break
        root = resolve(name)
        if not exists(name) or yes(f"  Case '{name}' already exists. Add this evidence to it?"):
            break

    verify = True
    if kind == "file" and src.stat().st_size > (2 << 30):
        verify = yes("Hash the evidence a second time afterwards to prove it was not changed? "
                     "(recommended; doubles the time on large images)")
    print(f"\nAcquiring {src} ... (hashing and searching; large images take a while)")
    case = Case(root)
    man = ingest(src, case, image=image, verify=verify, evidence_type=label.lower(),
                 first_name=first, last_name=last)
    print(f"\n{LINE}\n Case:      {case.root.name}\n Folder:    {case.root}\n Examiner:  {case.meta()['examiner']}"
          f"\n Evidence:  {src} ({label.lower()})")
    if man.get("input_sha256"):
        print(f" SHA-256:   {man['input_sha256']}")
        if "input_unchanged" in man:
            print(f" Re-hashed: {'unchanged' if man['input_unchanged'] else 'CHANGED during acquisition!'}")
    print(f" Found:     {man['item_count']} item(s) {man['counts_by_kind'] or ''}")
    for it in man["items"]:
        print(f"   - {it['id']}  {it['kind']}  sha256 {it['sha256']}")
    print(LINE)


def do_recover() -> None:
    """2. Recover: case, model file(s), then the model check, E1 and E2."""
    from tokentrail.cli import models_in_case, recover

    case = pick_case("recover")
    if case is None:
        return
    found = models_in_case(case)
    print("\nThe tool checks which model file made each session and refuses one that did not.")
    if found:
        print("Model files found in the evidence (always checked):")
        for f in found:
            print(f"  - {f}")
    i = choose("Which model file(s) should be checked as well?",
               ["A model file (.gguf)", "A folder of model files",
                *(["Only the ones found in the evidence"] if found else [])])
    if i is None:
        return
    models = []
    if i == 0:
        p = ask_path("file", "model file (.gguf)", [("GGUF model", "*.gguf")])
        if p is None:
            return
        models = [str(p)]
    elif i == 1:
        p = ask_path("folder", "folder of model files")
        if p is None:
            return
        models = [str(p)]
    print("\nRecovering. E1 reads the saved word list (tokens[]); E2 reads only layer 0 of the KV cache."
          "\nThey are separate methods: each runs where its data is there, and they are compared where"
          "\nboth work. The first E2 for a model builds a table from it (about 30 s).\n")
    done = recover(case, models)
    same = [d["item"] for d in done if d["status"] != "ok" and "--allow-same-model" in (d["error"] or "")]
    if same and yes(f"\n{len(same)} session(s) have no exact model file, only another file of the same "
                    "model. Recover them with it anyway? (less reliable; marked in the report)", False):
        done = [d for d in done if d["item"] not in same] + recover(
            case, models, items=same, allow_same_model=True)
    ok = sum(d["status"] == "ok" for d in done)
    flagged = [d["item"] for d in done if d.get("disagree")]
    print(f"\n{ok} of {len(done)} session(s) recovered. Next: 3. Generate report.")
    if flagged:
        print(f"WARNING: E1 and E2 disagree in {', '.join(flagged)}: tokens[] may have been edited.")


def do_search() -> None:
    """4. Keyword search: transcripts, optionally the raw evidence."""
    from tokentrail.search import search

    case = pick_case("search")
    if case is None:
        return
    words = []
    print("\nKeywords, one per line (empty line to finish):")
    while w := ask("  > "):
        words.append(w)
    if not words:
        return
    raw = yes("Also search the raw evidence bytes? (finds text outside recovered sessions; slow on large "
              "images)", False)
    out = search(case, words, raw=raw)
    print()
    for k, n in out["counts"].items():
        print(f"  {n:6d} hit(s)  {k}")
    print("Saved; the hits appear in the next report (3. Generate report).")


def do_report() -> None:
    """3. Report: <case>/<case id>.html."""
    from tokentrail.cli import report

    case = pick_case("report on")
    if case is None:
        return
    out = report(case)
    print(f"\nReport written: {out}")
    if yes("Open it in the browser now?"):
        webbrowser.open(out.as_uri())


def run() -> int:
    """Main menu loop."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    actions = [("Ingest evidence", do_ingest), ("Recover conversations", do_recover),
               ("Generate report", do_report), ("Keyword search", do_search)]
    print(f"{LINE}\n TokenTrail {VERSION}: recovery of local LLM conversations\n Cases folder: {CASES}\n{LINE}")
    while True:
        i = choose("Main menu", [a[0] for a in actions], back="Exit")
        if i is None:
            return 0
        try:
            actions[i][1]()
        except KeyboardInterrupt:
            print("\n  Cancelled.")
        except SystemExit as e:
            print(f"\n  {e}")
        except Exception as e:
            print(f"\n  Error: {type(e).__name__}: {e}")
            if os.environ.get("TOKENTRAIL_DEBUG"):
                traceback.print_exc()
