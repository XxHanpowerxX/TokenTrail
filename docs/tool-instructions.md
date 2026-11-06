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
| 2. Recover | Per session: re-checks its hash, then **E1** if `tokens[]` holds IDs (transcript), cross-checked by **E2**; or **E2** alone if `tokens[]` is missing (see [E1 and E2](#e1-and-e2) below) |
| 3. Report | Writes one file, `<case>\<case>.html`: examiner and case, plain-language summary, fully reconstructed conversations, evidence and hashes, timeline, limits, glossary, activity log |

Every action is appended to the case's activity log (`actions.jsonl`). Each line carries the SHA-256 of
the previous line, so an edited or deleted entry shows up in the report.

## E1 and E2

A slot file (the file llama-server saves; the PoC names them `.bin`) starts with a header, then
`tokens[]`, then the KV cache for every layer.

- **E1** reads only the header and `tokens[]` (a few KB at the start) and looks each ID up in the model's
  vocabulary. It is simple and exact, but it depends on `tokens[]` being present and untouched.
- **E2** ignores `tokens[]`. It reads only the cell positions and layer 0's V rows of the KV cache, seeking
  past every other layer (about 1.4% of a Qwen3-4B slot file; K and V of layer 0 together would be about
  3%), and matches each V row against a table computed from the model's weights. It works when `tokens[]`
  is missing or edited.

How `recover` uses them, per session:

| `tokens[]` | What runs | Result |
|---|---|---|
| holds IDs | E1 for the transcript, then E2 as a **cross-check** | Every position where `tokens[]` disagrees with layer 0 of the KV cache is flagged as possible tampering; the E2 text is kept for comparison |
| empty / missing | E2 | Transcript from the KV cache, uncertain words marked |

A position counts as a disagreement when E2 is confident of a different token, or when the stored token
is not among the candidates of an uncertain cell. Stored IDs without a KV cell (normally the last
generated token, which is never written back into the cache) are not compared. If E2 cannot run on a
session (e.g. a `ggsn` session file, or a model E2 has no table for), E1 still gives the transcript and the
report says the cross-check was not possible.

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

I01-carve-00000      ok      E1  cross-check: 0 of 1138 positions disagree
I01-carve-00001      ok      E2
I01-carve-00002      ok      E1  cross-check: 3 of 902 positions disagree
I02-carve-00003      failed  RuntimeError: hash check failed (...); evidence changed since ingest

3 of 4 session(s) recovered. Next: 3. Generate report.
WARNING: tokens[] disagrees with the KV cache in I01-carve-00002: possible tampering.
```

- **Pick the model** the evidence was produced with. A wrong model shows up as "token ids outside the
  model vocabulary: wrong model?".
- **Per session:** E1 when `tokens[]` holds IDs, checked against the KV cache by E2; E2 alone when
  `tokens[]` is missing. The first E2 run builds a table from the model (about 30 s and 0.6 GB for
  Qwen3-4B, cached in `work\`).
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
| Summary | Plain sentences: what evidence, how many sessions and conversations, uncertain words; ✔/✘ for "evidence not changed", "activity log not edited" and "saved word lists match the model's memory" |
| How was this recovered? | E1, E2 and the cross-check explained without jargon |
| Possible tampering | Only if a cross-check found differences: per session, each position with what `tokens[]` says and what the KV cache says, and the whole E2 conversation for comparison |
| **Fully reconstructed conversations** | Each conversation once, as a chat (System instructions / User / Assistant, the model's private reasoning folded away). Saves of the same chat are merged; each message shows the session(s) it came from. Uncertain words are highlighted as `[there / their?]`, unreadable ones as `[unreadable word]`; hover for details. `unfinished` marks a message that was cut off |
| Recovered sessions | Per session: where it was found, file time, method, message and uncertain-word counts, cross-check result, hash check |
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
| `recover --case NAME\|DIR` | `--model FILE.gguf` (optional when ingest found exactly one), `--item ID` (repeatable), `--method auto\|e1\|e2` (`e2` forces KV recovery, e.g. to compare with E1), `--no-cross-check` (E1 without the E2 check, faster), `--cache FILE` |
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
  recovered\I01-carve-00000.json  transcript, method, model + SHA-256, hash check, E2 verdicts,
                                cross-check (positions where tokens[] and the KV cache differ)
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
- Memory images: only slot structures (header + tokens[] + KV cache) are found, by their header. KV data a
  running engine holds loose in RAM is not recovered yet (see below). With GPU offload the KV cache is in GPU
  memory, which RAM acquisition does not capture.
- The cross-check covers layer 0 only and needs a model E2 has a table for; it cannot tell who changed
  `tokens[]` or when.
- Merging conversations needs identical messages; a save whose words differ (for example an uncertain
  word from E2) is shown as its own conversation.
- Not implemented yet: model auto-fingerprinting beyond offering the GGUF files found in the evidence,
  keyword search, cross-check against Ollama / LM Studio history to flag deletion, engine-specific parsers
  for Ollama and LM Studio, and recovery of deleted files from file-system metadata (carving finds deleted
  sessions in a raw image by signature only).

## 7. Next: E2 on KV data in raw memory dumps

E2 only needs layer 0's V rows, so the same matching should work on the KV cache of a running llama-server
found in a memory dump, where there is no slot file around it. Not built yet; what it needs:

- **Finding layer 0's V tensor.** In RAM the cache is one buffer per layer (`cache_v_l0` ...), sized for the
  whole context (`kv_size` cells, used or not), with no header. A scanner has to find runs of rows that
  match the model's V table (F16: 2 bytes x n_embd_v_gqa per row, 2 KB for Qwen3-4B).
- **Layout.** With flash attention off, llama.cpp stores V transposed (one row per dimension, not per
  cell), so rows have to be reassembled before matching. A quantised cache (q8_0) is also Hadamard-rotated.
- **Positions.** The slot file records each cell's position; in RAM that is in llama.cpp's cell metadata
  (`llama_kv_cells`), elsewhere in the dump. Without it the order of cells in memory is only a guess, and
  unused or reused cells have to be told apart.
- **Engines.** Ollama and LM Studio embed their own llama.cpp builds; layouts must be checked per build.
- **Test data.** Memory dumps of a llama-server (and Ollama, LM Studio) during the scripted conversations,
  with flash attention on and off, F16 and q8_0, plus the client transcripts as ground truth, to measure it
  like the PoC did. GPU-offloaded runs keep the cache in GPU memory and are out of reach of a RAM dump.
