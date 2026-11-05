# TokenTrail tool: how to run it

`tokentrail.exe` runs in Command Prompt or PowerShell. Started without arguments it shows a main menu:

```
----------------------------------------------------------------
 TokenTrail 0.2: recovery of local LLM conversations
 Cases folder: C:\Tools\TokenTrail\case
----------------------------------------------------------------

Main menu
  1. Ingest evidence
  2. Recover conversations
  3. Generate report
  0. Exit
```

| Option | What it does |
|---|---|
| 1. Ingest | Takes a session file, a disk image or a memory image (or a folder) **read-only**, hashes it (SHA-256), finds every artifact (llama.cpp slot `ggsq`, session `ggsn`, SQLite chat DB, GGUF model, LM Studio JSON), carves sessions out of images, extracts the stored token history and writes a chain-of-custody manifest. Asks for the examiner's name and a case name; with no case name it assigns the next case number |
| 2. Recover | Per session: re-checks its hash, then **E1** (transcript from the stored token IDs) if the session has them, or **E2** (tokens rebuilt from the layer-0 KV cache with the model's weights) only if they are missing |
| 3. Report | Writes one file, `<case>\<case>.html`: examiner and case, plain-language summary, fully reconstructed conversations, evidence and hashes, timeline, limits, glossary, activity log |

Every action is appended to the case's activity log (`actions.jsonl`). Each line carries the SHA-256 of
the previous line, so an edited or deleted entry shows up in the report.

## 1. Get tokentrail.exe

**Download:** GitHub, Actions, workflow *Build tokentrail.exe*, latest run on `Role-D`, artifact
`tokentrail-exe`. Unzip it to a folder of its own, e.g. `C:\Tools\TokenTrail\`.

**Or build it** on Windows with Python 3.11 or later, from the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File build_exe.ps1
```

or, with any Python 3.11+ already set up (e.g. an activated `.venv`):

```powershell
python build_exe.py              # add --no-tests to skip the unit tests
```

`build_exe.ps1` creates `.venv` first; `build_exe.py` uses the Python you run it with. Both install `requirements-tool.txt` (numpy, gguf 0.19.0, PyInstaller), run the unit tests and write
`dist\tokentrail.exe` (one file, no Python needed on the examiner's machine). They print the
.exe's SHA-256; note it with the case so the tool version can be shown.

The .exe is not committed to git (it is over the repository's 20 MB limit).

Cases are created in a `case\` folder **next to `tokentrail.exe`**, and E2's model table is cached in
`work\` next to it, so put the .exe somewhere writable and **not** on the evidence drive.

## 2. Walk-through

Open Command Prompt in the folder with the .exe and run `tokentrail.exe` (or double-click it).

### 2.1 Ingest

```
Select: 1

What kind of evidence?
  1. Session file
  2. Disk image
  3. Memory image
  4. Folder (live triage)
  0. Back
Select: 3
Path to the memory image (drag it here, or press Enter to browse; 0 to go back):
    "E:\Evidence\Operation Clearwater\20261025.mem"

The evidence is opened read-only: TokenTrail never writes to it.

Examiner information
  First name: Daniel
  Last name: Lai

Case name (press Enter to assign a case number): Clearwater

Acquiring E:\Evidence\Operation Clearwater\20261025.mem ... (hashing and searching; large images take a while)

----------------------------------------------------------------
 Case:      Clearwater
 Folder:    C:\Tools\TokenTrail\case\Clearwater
 Examiner:  Daniel Lai
 Evidence:  E:\Evidence\Operation Clearwater\20261025.mem (memory image)
 SHA-256:   4f1c...e9a2
 Re-hashed: unchanged
 Found:     3 item(s) {'llama_slot': 2, 'gguf_model': 1}
   - I01-carve-00000  llama_slot  sha256 ...
----------------------------------------------------------------
```

- **Path:** type or paste it, drag the file into the window, or press Enter for a file picker. Quotes
  around paths with spaces are fine.
- **Case name:** leave it empty to get the next case number (`case01`, `case02`, ...). An existing name
  asks whether to add the evidence to that case; each ingest into a case is numbered I01, I02, ...
- **Session file:** read as is. **Disk / memory image:** searched for session headers; every session found
  (including deleted ones still in unallocated space) is carved into `ingest\INN\carved\`.
- For files over 2 GB it asks whether to hash a second time afterwards; that proves the evidence did not
  change during acquisition, but doubles the time.
- Note the SHA-256 in your case notes. It is also in `ingest\INN\manifest.json` and in the report.

### 2.2 Recover

```
Select: 2

Which case do you want to recover?
  1. Clearwater
  2. case01
  3. Another case folder (enter a path)
  0. Back
Select: 1

Which model produced this evidence?
  1. E:\Evidence\...\models\qwen3-4b.gguf        <- GGUF files ingest found in the evidence
  2. Another model file (enter a path)
  0. Back
Select: 2
Path to the model file (.gguf) ...: D:\models\qwen3-4b.gguf

I01-carve-00000      ok      E1
I01-carve-00001      ok      E2
I02-carve-00003      failed  RuntimeError: hash check failed (...); evidence changed since ingest

2 of 3 session(s) recovered. Next: 3. Generate report.
```

- **Pick the model** the evidence was produced with. A wrong model shows up as "token ids outside the
  model vocabulary: wrong model?".
- **E1 or E2 is chosen per session:** E1 when the session stores token IDs (exact), E2 only when they are
  missing (the first E2 run builds a table from the model, about 30 s and 0.6 GB for Qwen3-4B).
- A failed hash check stops recovery of that session: the evidence changed since it was ingested.
- Recovering again overwrites that session's result; the activity log keeps every run.

### 2.3 Report

```
Select: 3
Which case do you want to report on?  ...  Select: 1

Report written: C:\Tools\TokenTrail\case\Clearwater\Clearwater.html
Open it in the browser now? [Y/n]:
```

The report is a single HTML file (open it in any browser, print it to PDF if needed):

| Section | Content |
|---|---|
| Header | Case name / number, **examiner name**, case opened, report generated, tool version |
| Summary | Plain sentences: what evidence, how many sessions and conversations, uncertain words; ✔/✘ for "evidence not changed" and "activity log not edited" |
| How was this recovered? | E1 and E2 explained without jargon |
| **Fully reconstructed conversations** | Each conversation once, as a chat (System instructions / User / Assistant, the model's private reasoning folded away). Saves of the same chat are merged; each message shows the session(s) it came from. Uncertain words are highlighted as `[there / their?]`, unreadable ones as `[unreadable word]`; hover for details. `unfinished` marks a message that was cut off |
| Recovered sessions | Per session: where it was found, file time, method, message and uncertain-word counts, hash check |
| Evidence and integrity | Evidence acquired with SHA-256, items found with SHA-256, model used with SHA-256 |
| Timeline | File-system times of the items and the examiner's actions |
| What this report cannot show | Limits in plain words |
| Glossary | Token, session file, KV cache, context window, model file, SHA-256, carved |
| Appendix | Activity log with each entry's chain hash |

## 3. Command line (scripts, same functions)

With arguments, the .exe runs one step without the menu (`python -m tokentrail ...` does the same from
the repository):

```powershell
tokentrail.exe ingest "E:\Evidence\20261025.mem" --first-name Daniel --last-name Lai --case Clearwater
tokentrail.exe ingest "E:\Evidence\disk.dd" --case Clearwater --image --no-verify
tokentrail.exe recover --case Clearwater --model D:\models\qwen3-4b.gguf
tokentrail.exe report --case Clearwater
```

| Command | Options |
|---|---|
| `ingest INPUT` | `--case NAME\|DIR` (default: next case number), `--first-name`, `--last-name` (or `--examiner "Full Name"`), `--image` (carve a single file even if it starts with a session header), `--no-verify` (skip the second hash) |
| `recover --case NAME\|DIR` | `--model FILE.gguf` (optional when ingest found exactly one), `--item ID` (repeatable), `--method auto\|e1\|e2` (`e2` forces KV recovery, e.g. to compare with E1), `--use-stored` (E2: settle ambiguous cells with the stored IDs), `--cache FILE` |
| `report --case NAME\|DIR` | none; writes `<case>\<case>.html` |

`--case` takes a case name (looked up in `case\` next to the .exe, or in the repository's `case\` when
run with Python) or any folder path. `recover` exits with code 1 if any session failed.

## 4. What the case folder contains

```
case\Clearwater\
  case.json                     case name, examiner first/last name, created time, tool version
  actions.jsonl                 activity log, hash-chained
  ingest\I01\manifest.json      chain-of-custody manifest of one ingest
  ingest\I01\carved\            sessions carved out of an image (carve-NNNNN.slot.bin)
  recovered\I01-carve-00000.json  transcript, method, model + SHA-256, hash check, E2 verdicts
  recovered\I01-carve-00000.txt   the transcript as plain text
  Clearwater.html               the report
```

Item ids are `<ingest>-fs-NNNNN` (a file found in a folder or the session file itself) or
`<ingest>-carve-NNNNN` (carved from an image at the byte offset recorded in the manifest). For a whole
file the item's SHA-256 covers the file; for a carved session it covers the header and token block (the
KV extent is not recorded in the header, so the carved region runs to the next signature hit).

## 5. Good practice

- Work on a forensic copy or behind a write blocker. The tool only opens evidence for reading, but the
  operating system may still update access times on a live file system.
- Keep `tokentrail.exe` and the case folders off the evidence drive; the tool refuses a case folder inside
  the evidence.
- Keep the model file with the case notes: its SHA-256 is recorded in every recovery result.
- Generate the report again after every recovery; it records the activity-log status at that time.

## 6. Current limits

- E2 is validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793. Other Qwen3 models work for
  E1; E2 refuses weights it was not built for.
- E2 reads llama-server slot files (`ggsq` version 4). Session files (`ggsn`) are recovered from their
  token IDs only.
- Memory images: recovery is best-effort. With GPU offload the KV cache is in GPU memory, which RAM
  acquisition does not capture.
- Merging conversations needs identical messages; a save whose words differ (for example an uncertain
  word from E2) is shown as its own conversation.
- Not implemented yet: model auto-fingerprinting beyond offering the GGUF files found in the evidence,
  keyword search, cross-check against Ollama / LM Studio history to flag deletion, engine-specific parsers
  for Ollama and LM Studio, and recovery of deleted files from file-system metadata (carving finds deleted
  sessions in a raw image by signature only).
