"""Interactive main menu (tokentrail.exe without arguments): ingest, recover, report, cases."""

import os
import sys
import traceback
import webbrowser
from pathlib import Path

from tokentrail import case as _case
from tokentrail.case import CASES, Case, exists, list_cases, resolve, safe_name

LINE = "-" * 64
# (label, accepted file formats, carve it as an image, file-picker filter). Formats are recognised by
# content, not by extension: a llama.cpp slot/session file starts with "ggsq"/"ggsn", an image is raw bytes.
EVIDENCE = [
    ("Session file", ".bin (llama.cpp slot or session file, any name: ggsq/ggsn header)", False,
     [("llama.cpp slot/session file", "*.bin *.slot *.session"), ("All files", "*.*")]),
    ("Disk image", ".img, .dd, .raw, .001 (raw/dd image, uncompressed; convert E01 first)", True,
     [("Raw disk image", "*.img *.dd *.raw *.001 *.bin"), ("All files", "*.*")]),
    ("Memory image", ".raw, .mem, .dmp, .vmem, .bin (raw RAM capture or full process dump)", True,
     [("Raw memory image", "*.raw *.mem *.dmp *.vmem *.bin *.lime"), ("All files", "*.*")]),
    ("App chat history", "Ollama db.sqlite, LM Studio .conversation.json, app .log files, or the app's collected "
     "data folder (type or paste a folder path)", False,
     [("App history", "*.sqlite *.db *.json *.log"), ("All files", "*.*")]),
]
GGUF = [("GGUF model", "*.gguf"), ("All files", "*.*")]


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
            p = browse("folder" if kind == "folder" else "file", f"Select the {what}", types)
            if not p:
                print("  Nothing selected.")
                continue
        p = Path(p.strip().strip('"').strip("'"))
        if (kind == "folder" and p.is_dir()) or (kind == "file" and p.is_file()) or (
                kind == "file or folder" and p.exists()):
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

    t = choose("What kind of evidence?", [f"{e[0]}: {e[1]}" for e in EVIDENCE])
    if t is None:
        return
    label, formats, image, types = EVIDENCE[t]
    kind = "file or folder" if label == "App chat history" else "file"
    print(f"\n{label}: {formats}")
    src = ask_path(kind, label.lower(), types)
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
    if src.is_file() and src.stat().st_size > (2 << 30):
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
    from tokentrail.cli import memory_ingests, models_in_case, recover

    case = pick_case("recover")
    if case is None:
        return
    found = models_in_case(case)
    print("\nThe tool checks which model file made each session and refuses one that did not.")
    if found:
        print("Model files found in the evidence are checked as well:")
        for f in found:
            print(f"  - {f}")
    p = ask_path("file", "model file (.gguf)", GGUF)
    if p is None:
        return
    models = [str(p)]
    print("\nRecovering. E1 reads the saved word list (tokens[]); E2 reads only layer 0 of the KV cache."
          "\nThey are separate methods: each runs where its data is there, and they are compared where"
          "\nboth work. The first E2 for a model builds a table from it (about 30 s; minutes for 8B).")
    if memory_ingests(case):
        print("Memory images are also scanned for the model's working memory and word lists held in RAM"
              "\nwithout a session-file header (memkv). That reads the whole image: large images take a while.")
    print()
    done = recover(case, models)
    same = [d["item"] for d in done if d["status"] != "ok" and "--allow-same-model" in (d["error"] or "")]
    if same and yes(f"\n{len(same)} session(s) have no exact model file, only another file of the same "
                    "model. Recover them with it anyway? (less reliable; marked in the report)", False):
        done = [d for d in done if d["item"] not in same] + recover(
            case, models, items=same, allow_same_model=True)
    ok = sum(d["status"] == "ok" for d in done)
    flagged = [d["item"] for d in done if d.get("disagree")]
    print(f"\n{ok} of {len(done)} session(s) / memory image(s) recovered. Next: 3. Generate report.")
    if flagged:
        print(f"WARNING: E1 and E2 disagree in {', '.join(flagged)}: tokens[] may have been edited.")


def do_report() -> None:
    """3. Report: <case>/<case id>.html."""
    from tokentrail.cli import report

    case = pick_case("report on")
    if case is None:
        return
    words = []
    print("\nKeywords to search for in the report, one per line (press Enter to skip / finish):")
    while w := ask("  > "):
        words.append(w)
    raw = bool(words) and yes("Also search the raw evidence bytes? (finds text outside recovered sessions; "
                              "slow on large images)", False)
    out = report(case, words, raw=raw)
    print(f"\nReport written: {out}")
    if yes("Open it in the browser now?"):
        webbrowser.open(out.as_uri())


def do_cases() -> None:
    """4. View existing cases, and delete one."""
    while True:
        names = list_cases()
        if not names:
            print(f"\nNo cases in {CASES}.")
            return
        print(f"\nCases in {CASES}:")
        info = [_case.summary(Case(resolve(n))) for n in names]
        for i, c in enumerate(info, 1):
            report = "report written" if c["report"] else "no report yet"
            print(f"  {i}. {c['case_id']}  |  {c['examiner']}  |  opened {c['created_utc']}  |  "
                  f"{len(c['evidence'])} evidence, {c['sessions']} session(s), {c['recovered']} recovered, "
                  f"{report}  |  {c['size'] / 2**20:,.1f} MB")
        i = choose("Choose a case to see its details or delete it:", names)
        if i is None:
            return
        c = info[i]
        print(f"\n{LINE}\n Case:      {c['case_id']}\n Folder:    {c['path']}\n Examiner:  {c['examiner']}"
              f"\n Opened:    {c['created_utc']}\n Sessions:  {c['sessions']} found, {c['recovered']} recovered"
              f"\n Report:    {c['report'] or 'not generated yet'}")
        for e in c["evidence"]:
            print(f"   {e['ingest']}  {e['input']}\n        SHA-256 {e['sha256'] or '-'}")
        print(LINE)
        a = choose(f"What do you want to do with '{c['case_id']}'?",
                   ["Open its report in the browser", "Delete this case"],
                   back="Back to the list")
        if a == 0:
            if c["report"]:
                webbrowser.open(Path(c["report"]).as_uri())
            else:
                print("  No report yet: use 3. Generate report.")
        elif a == 1:
            print(f"\nThis deletes the case folder {c['path']}: its manifests, carved copies, recovered"
                  "\ntranscripts, report and activity log. The evidence itself is not touched.")
            if ask(f"Type the case name ({c['case_id']}) to confirm, or press Enter to cancel: ") != c["case_id"]:
                print("  Not deleted.")
                continue
            _case.delete(Case(resolve(names[i])))
            print(f"  Deleted {c['case_id']}. A record of it was added to "
                  f"{Path(c['path']).parent / 'deleted_cases.jsonl'}.")


def run() -> int:
    """Main menu loop."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    actions = [("Ingest evidence", do_ingest), ("Recover conversations", do_recover),
               ("Generate report", do_report), ("View or delete existing cases", do_cases)]
    print(f"{LINE}\n TokenTrail: recovery of local LLM conversations\n Cases folder: {CASES}\n{LINE}")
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
