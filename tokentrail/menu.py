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
    """2. Recover: case, model, then E1 where token ids are stored and E2 where they are missing."""
    from tokentrail.cli import models_in_case, recover

    case = pick_case("recover")
    if case is None:
        return
    found = models_in_case(case)
    i = choose("Which model produced this evidence?", found + ["Another model file (enter a path)"])
    if i is None:
        return
    model = found[i] if i < len(found) else ask_path("file", "model file (.gguf)", [("GGUF model", "*.gguf")])
    if model is None:
        return
    print("\nRecovering. E1 reads the saved word list (tokens[]) where it exists; E2 rebuilds the words from"
          "\nlayer 0 of the KV cache where it does not, and also checks every E1 result against the cache."
          "\nThe first E2 builds a table from the model (about 30 s).\n")
    done = recover(case, str(model))
    ok = sum(d["status"] == "ok" for d in done)
    flagged = [d["item"] for d in done if d.get("cross_check_disagree")]
    print(f"\n{ok} of {len(done)} session(s) recovered. Next: 3. Generate report.")
    if flagged:
        print(f"WARNING: tokens[] disagrees with the KV cache in {', '.join(flagged)}: possible tampering.")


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
               ("Generate report", do_report)]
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
