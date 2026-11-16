# TokenTrail tool: how to run it

`tokentrail.exe` runs in Command Prompt or PowerShell. Started without arguments it shows a main menu:

```
----------------------------------------------------------------
 TokenTrail: recovery of local LLM conversations
 Cases folder: C:\Tools\TokenTrail\case
----------------------------------------------------------------

Main menu
  1. Ingest evidence
  2. Recover conversations
  3. Generate report
  4. View or delete existing cases
  0. Exit
```

| Option | What it does |
|---|---|
| 1. Ingest | Takes a session file, a disk image or a memory image **read-only** (folders are not ingested), hashes it (SHA-256), finds every artifact (llama.cpp slot `ggsq`, session `ggsn`, SQLite chat DB, GGUF model, LM Studio JSON), carves slots out of images at their exact length and writes a chain-of-custody manifest. Asks for the examiner's name and a case name; with no case name it assigns the next case number |
| 2. Recover | Per session: re-checks its hash, names the model file that made it (**fingerprint**; a file that did not is refused), then runs **E1** and **E2**, two separate methods, and compares them where both work (see [E1 and E2](#e1-and-e2) below). Memory images are also scanned for conversations held in RAM without a session-file header (**memkv**, see [2.2.1](#221-memory-images-memkv)) |
| 3. Report | Writes one file, `<case>\<case>.html`: examiner and case, plain-language summary, activity log, glossary terms, fully reconstructed conversations (including those found in memory images), transcript per session with method and confidence, model check, keyword hits (if you give keywords), evidence and hashes, limits |
| 4. View or delete existing cases | Lists every case (examiner, opened, evidence, sessions, recoveries, report, size). Pick one to see its evidence and hashes, open its report, or delete it after typing its name to confirm |

Every action is appended to the case's activity log (`actions.jsonl`). Each line carries the SHA-256 of
the previous line, so an edited or deleted entry shows up in the report.

## E1 and E2

The terms follow the repository's [Terms](../README.md#terms). A slot file (the `.bin` llama-server
saves) holds **two copies of the chat**: `tokens[]` (the token IDs) and the KV cache (the model's working
memory for each token). **E1 and E2 are two separate methods, not two steps.** Each reads a different
copy, so either can run without the other.

| | E1 | E2 |
|---|---|---|
| Reads from the slot | the header and `tokens[]` only (a few KB at the start) | the cell positions and layer 0's K and V rows only, seeking past `tokens[]` and every other layer (about 3% of a Qwen3-4B slot file) |
| Reads from the GGUF | the vocabulary | the weights, to build a table of the layer-0 V of every token (cached in `work\engine_tables\<sha256[:16]>.npz`) |
| How | looks each ID up | matches each cell's V row to its nearest table row (a lookup; nothing is generated). Each cell is `confident`, `ambiguous` (candidates listed) or `duplicate`. K rows are recomputed for the confident cells as a consistency check |
| Works when | `tokens[]` exists and was not edited (if it was edited, E1 reads the edit) | `tokens[]` is missing, edited or the file is damaged; on a cut-off file it recovers every cell whose layer-0 V row is complete |
| Code | `poc/src/e1_transcript.py` | `recovery/` (E2 v2) |

What `recover` does for each session:

1. **Hash check:** the evidence must be unchanged since ingest.
2. **Model check (fingerprint, `recovery/fingerprint.py`):** compares the slot with every candidate GGUF
   (the ones you give and the ones found in the evidence) by recomputing layer-0 K and V. `exact_file` is
   used; `same_model` (another file of the same model) only with `--allow-same-model` or after you agree in
   the menu, and is marked in the report; `no_match` is refused. A session file (`ggsn`) or a damaged slot
   cannot be checked: then the tool needs exactly one model file and marks the result "model not checked".
3. **E1 and E2**, each where its data is there (`--method e1` or `e2` runs one only).
4. **E1 vs E2:** where both succeed, every position is compared. A disagreement (E2 confident of another
   token, or the stored token not among an uncertain cell's candidates) is listed as possible tampering.
   Stored IDs without a KV cell (normally the last generated token, never written back into the cache)
   are not compared.

The transcript shown first is E1's where E1 worked, else E2's; the other method's transcript is kept next
to it in the report and in `recovered\<id>.json`.

## 1. Get tokentrail.exe

**Download:** GitHub, Actions, workflow *Build tokentrail.exe*, latest run on `Role-D`, artifact
`tokentrail-exe`. Unzip it to a folder of its own, e.g. `C:\Tools\TokenTrail\`.

**Or build it** on Windows with Python 3.11 or later, from the repository root (best in a virtual
environment: `python -m venv .venv`, then `.\.venv\Scripts\activate`):

```powershell
python build_exe.py              # add --no-tests to skip the unit tests
```

It installs `requirements-tool.txt` (numpy, gguf 0.19.0, PyInstaller) into the Python you run it with,
runs the unit tests and writes `dist\tokentrail.exe` (one file, no Python needed on the examiner's
machine). It prints the
.exe's SHA-256; note it with the case so the build used can be shown.

The .exe is not committed to git (it is over the repository's 20 MB limit).

The .exe's icon and the report's logo come from `tokentrail/assets/` (`tokentrail.ico`, `logo.png`); the logo is embedded in each report, so the HTML stays one file.

Cases are created in a `case\` folder **next to `tokentrail.exe`**, and E2's model table is cached in
`work\` next to it, so put the .exe somewhere writable and **not** on the evidence drive.

## 2. Walk-through

Open Command Prompt in the folder with the .exe and run `tokentrail.exe` (or double-click it).

### 2.1 Ingest

```
Select: 1

What kind of evidence?
  1. Session file: .bin (llama.cpp slot or session file, any name: ggsq/ggsn header)
  2. Disk image: .img, .dd, .raw, .001 (raw/dd image, uncompressed; convert E01 first)
  3. Memory image: .raw, .mem, .dmp, .vmem, .bin (raw RAM capture or full process dump)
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

- **Accepted formats:** the tool recognises evidence by its content, not its extension, so other names
  work too:

  | Evidence type | Formats | Notes |
  |---|---|---|
  | Session file | `.bin` (also `.slot`, `.session` or no extension) | a llama.cpp slot (`ggsq`) or session (`ggsn`) file. A file without that header is searched as an image |
  | Disk image | `.img`, `.dd`, `.raw`, `.001` | raw (dd) image, uncompressed. Convert E01/AFF4 to raw first |
  | Memory image | `.raw`, `.mem`, `.dmp`, `.vmem`, `.bin` | raw RAM capture, or a full process dump of the engine. Convert hibernation files and compressed formats first |

  The file picker filters by these extensions; choose "All files" for other names.
- **Path:** type or paste it, drag the file into the window, or press Enter for a file picker. Quotes
  around paths with spaces are fine.
- **Case name:** leave it empty to get the next case number (`case01`, `case02`, ...). An existing name
  asks whether to add the evidence to that case; each ingest into a case is numbered I01, I02, ...
- **Folders are not ingested.** Ingest each session file on its own, or the disk image the folder came
  from (carving finds the slots, deleted ones included). This keeps the evidence to fixed, hashed copies
  rather than a live file system that applications might still be changing.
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

The tool checks which model file made each session and refuses one that did not.
Path to the model file (.gguf) (drag it here, or press Enter to browse; 0 to go back): D:\models\qwen3-4b.gguf

I01-carve-00000      ok      E1 ok | E2 ok | E1 vs E2: 0 of 1138 positions differ
I01-carve-00001      ok      E1 no data | E2 ok
I01-carve-00002      ok      E1 ok | E2 ok | E1 vs E2: 3 of 902 positions differ
I01-carve-00004      ok      E1 ok | E2 ok (cut short) | E1 vs E2: 0 of 410 positions differ
I02-carve-00003      failed  RuntimeError: hash check failed (...); evidence changed since ingest

4 of 5 session(s) recovered. Next: 3. Generate report.
WARNING: E1 and E2 disagree in I01-carve-00002: tokens[] may have been edited.
```

- **Model file:** give the `.gguf` file; GGUFs found in the evidence are checked too. (To check a whole
  folder of models, use the command line: `recover --model FOLDER`.) Each
  session is recovered with the file the fingerprint names. If only another file of the same model fits,
  the menu asks whether to use it anyway.
- **E1 and E2** run on every session that has their data; `E1 no data` means `tokens[]` is empty, `cut
  short` means the file ends early and only its complete cells were used. The first E2 for a model builds
  its table (about 30 s and 0.6 GB for Qwen3-4B, cached in `work\engine_tables\`).
- A failed hash check stops recovery of that session: the evidence changed since it was ingested.
- Recovering again overwrites that session's result; the activity log keeps every run.

#### 2.2.1 Memory images (memkv)

A running llama-server or Ollama keeps the conversation in RAM **without a session-file header**, so
carving alone often finds nothing in a memory image. For every evidence item ingested as **Memory image**,
Recover therefore also runs `tokentrail/memkv.py` with the model file you give, in the same step:

```
Ingest (1) → Memory image: carve slots + scan for token arrays and chat text
Recover (2) → path to the .gguf → carved slots (as above) + memkv on the memory image
Report (3) → "Recovered from memory images"
```

**A full RAM image: run Volatility first.** A RAM image keeps memory in physical-page order, so the
engine's KV cache is scattered across 4 KB pages, and memkv's E2 finds only fragments of it. Volatility
can write the engine's memory back in the process's own order, and E2 then recovers the whole cache
([#65](https://github.com/XxHanpowerxX/TokenTrail/issues/65)). This does not apply to a process dump
(`.dmp` of the engine), which is already in that order.

1. Find the engine's process (Ollama: `llama-server`; LM Studio: its `llama-server.exe` runner):
   `vol -f <image> windows.pslist`
2. Dump its memory: `vol -f <image> -o <folder> windows.memmap --pid <PID> --dump`. That writes `pid.<PID>.dmp`.
3. Ingest that file as **Memory image** (hash the original image too, for the chain of custody), then Recover
   as usual.

On the team's Ollama VM image, E2 recovered 5 of 20 canaries from the raw image and 20 of 20 from
Volatility's dump of `llama-server`; E1 was nearly complete either way
([`experiments/comparison/`](../experiments/comparison/README.md)).

```
I01-memory  scanning the memory image for header-less KV rows and token arrays (memkv; large images take a while) ...
  building or loading the model's table ...
  working memory (F16): 0.00 of 8.00 GB (0%, 0.0 min)
  working memory (F16): 0.40 of 8.00 GB (5%, 0.6 min)
  ...
  working memory (Q8_0): 8.00 of 8.00 GB (100%, 9.8 min)
  word lists (token arrays): ...
  chat text and session headers: ...
I01-memory           ok      E2 (KV rows) 1 conversation(s), 1138 cells | E1 (token arrays) 2 | chat text 5 | model Qwen3-8B-Q4_K_M.gguf
```

- **E2 in RAM:** the whole image is scanned for runs of layer-0 V rows that match the model's table (F16,
  and Q8_0 with its rotation); each run is turned back into words with E2's verdicts.
- **E1 in RAM:** header-less token-ID arrays are found by the chat template's marker tokens and decoded
  with the model's vocabulary. Where an E1 array and an E2 conversation match, the report says so.
- The memory image's hash is re-checked first. With several model files (the one you give and any found
  in the evidence) memkv runs with each and keeps the one that matches the most.
- Results: `memory\I01.json` and one `.txt` per conversation in the case folder, the activity log, and the
  report's **Recovered from memory images** section (what was and was not found, each conversation with
  its byte offset, cache type, gaps and verdicts, the E1/E2 match, and chat-text fragments).
- **Progress** is printed for each stage, every 5%, with the time so far. The image is hashed once (at the
  hash check) and not again inside memkv.
- **Speed:** real memory holds hundreds of MB of other 16-bit data (every layer's KV cache, weights,
  scratch buffers) that looks like layer-0 rows at almost every byte. memkv first looks up each
  position's leading values (F16) or 8-bit codes (Q8_0) in an index of the model's table, so only
  positions that could really be a layer-0 row reach the full comparison. On a test image with dense
  16-bit regions the F16 scan ran at about 1.5 minutes per GB; expect roughly 10–40 minutes for an
  8 GB image in total, more on a slow disk. The first run also builds the model's table (minutes for 8B,
  then cached in `work\engine_tables\`).
- Best-effort: nothing is found if the cache was on the GPU, if V was stored transposed (flash attention
  off), or if the conversation was already cleared from RAM. E2 is validated only on Qwen3-4B.

### 2.3 Report

```
Select: 3
Which case do you want to report on?  ...  Select: 1

Keywords to search for in the report, one per line (press Enter to skip / finish):
  > invoice
  > wire transfer
  >
Also search the raw evidence bytes? (finds text outside recovered sessions; slow on large images) [y/N]: y

Report written: C:\Tools\TokenTrail\case\Clearwater\Clearwater.html
Open it in the browser now? [Y/n]:
```

**Keywords (optional):** press Enter straight away to skip. Keywords are matched case-insensitively in
every message of every recovered session, E1's and E2's text separately (so a word only E2 shows is found
too). With the raw search, each acquired evidence file (session file or image; model files are skipped) is also read in
chunks, read-only, for the keyword as UTF-8 and UTF-16LE, as `strings` would find it. Up to 100 hits per
keyword and place are kept. The search is logged and saved in `search.json`; each report shows the search
made for it.

The report is a single HTML file (open it in any browser, print it to PDF if needed):

| Section | Content |
|---|---|
| Header | TokenTrail logo and title, case name / number, **examiner name**, case opened, report generated |
| Table of contents | Above the summary: a link to every section, and to every conversation (Conversation 1, Conversation 2, ...) under Fully reconstructed conversations |
| Summary | Plain sentences: what evidence, how many sessions and conversations, uncertain words, sessions with an unconfirmed model file; ✔/✘ for "evidence not changed", "activity log not edited" and "E1 and E2 agree" |
| Appendix: examiner activity log | Right after the summary: each action with time, user and the previous entry's chain hash |
| Glossary terms | A table of the terms the report uses (item, description): session file, tokens[], KV cache, layer 0, E1, E2, E1 vs E2, verdicts, model check, memory image / memkv, GGUF, carved, context window, SHA-256 |
| Possible tampering | Only if E1 and E2 disagree: per session, each position with what `tokens[]` says (E1) and what the KV cache says (E2), and the whole E2 conversation |
| **Fully reconstructed conversations** | Each conversation once, as a chat (System instructions / User / Assistant, the model's private reasoning folded away). Saves of the same chat are merged; each message shows the session(s) it came from. Uncertain words are highlighted as `[there / their?]`, unreadable ones as `[unreadable word]`; hover for details. `unfinished` marks a message that was cut off. Under each conversation, the same session as recovered by the other method. **Memory images:** every word list memkv decoded from RAM that has chat roles (system, user, assistant) becomes a conversation here, copies of one chat merged, each message with the copy and byte offset it came from; word lists without chat roles are listed below as found ("Other word lists found in RAM") |
| Recovered sessions | A table per session: where it was found, file time, model file and its check (exact file / same model / not checked), E1 result, E2 result, E1 vs E2, hash check |
| Transcript per session | Each session on its own: E1 and E2 transcripts, each method's result and **confidence**: E1 exact; E2's verdict counts (confident / ambiguous / duplicate), cache type and the K check (keys and values recomputed for the confident cells, with the exact model file only) |
| Keyword hits | Only for keywords given with the report: hits per keyword, and a table of each hit (session, method, message and role, or evidence file and byte offset) with its context, the keyword highlighted |
| Model check | Per session: the model file used with its measured median **V and K gaps**, the model's **shape** (layers, vocabulary, heads, widths, quantisation and tensor types), the slot's shape, and **every candidate file** with its result and why it was rejected |
| Evidence and integrity | Evidence acquired with SHA-256, items found with SHA-256, model used with SHA-256 |
| What this report cannot show | Limits in plain words |

### 2.4 View or delete cases (option 4)

```
Select: 4

Cases in C:\Tools\TokenTrail\case:
  1. case01  |  Daniel Lai  |  opened 2026-11-12T08:10:02Z  |  1 evidence, 4 session(s), 4 recovered, report written  |  612.4 MB
  2. Clearwater  |  Daniel Lai  |  opened 2026-11-13T02:41:55Z  |  2 evidence, 2 session(s), 0 recovered, no report yet  |  210.0 MB

Choose a case to see its details or delete it:  ...  Select: 1
(case folder, examiner, sessions, report, and each evidence file with its SHA-256)

What do you want to do with 'case01'?
  1. Open its report in the browser
  2. Delete this case
  0. Back to the list
Select: 2
Type the case name (case01) to confirm, or press Enter to cancel: case01
  Deleted case01. A record of it was added to C:\Tools\TokenTrail\case\deleted_cases.jsonl.
```

Deleting removes the case folder: manifests, carved copies, recovered transcripts, report and activity
log. **The evidence itself is never touched.** Before deleting, the tool appends a record to
`case\deleted_cases.jsonl` (case, examiner, evidence hashes, the last activity-log hash, who deleted it
and when), so a deletion can still be accounted for.

## 3. Command line (scripts, same functions)

With arguments, the .exe runs one step without the menu (`python -m tokentrail ...` does the same from
the repository):

```powershell
tokentrail.exe ingest "E:\Evidence\20261025.mem" --memory --first-name Daniel --last-name Lai --case Clearwater
tokentrail.exe ingest "E:\Evidence\disk.dd" --case Clearwater --image --no-verify
tokentrail.exe recover --case Clearwater --model D:\models
tokentrail.exe report --case Clearwater -k invoice -k "wire transfer" --raw
```

| Command | Options |
|---|---|
| `ingest INPUT` | `--case NAME\|DIR` (default: next case number), `--first-name`, `--last-name` (or `--examiner "Full Name"`), `--memory` (the input is a memory image: carve, scan for token arrays and chat text, and run memkv at recover), `--image` (carve a single file even if it starts with a session header), `--no-verify` (skip the second hash) |
| `recover --case NAME\|DIR` | `--model FILE.gguf\|FOLDER` (repeatable; the GGUFs ingest found are always added), `--item ID` (repeatable), `--method both\|e1\|e2` (default `both`), `--allow-same-model` (use another file of the same model when the exact file is missing), `--cache FILE` (E2 table) |
| `report --case NAME\|DIR` | `--keyword/-k WORD` (repeatable), `--keywords-file FILE` (one per line), `--raw` (also search the raw evidence bytes); writes `<case>\<case>.html` |

`--case` takes a case name (looked up in `case\` next to the .exe, or in the repository's `case\` when
run with Python) or any folder path. `recover` exits with code 1 if any session failed.

## 4. What the case folder contains

```
case\Clearwater\
  case.json                     case name, examiner first/last name, created time
  actions.jsonl                 activity log, hash-chained
  ingest\I01\manifest.json      chain-of-custody manifest of one ingest
  ingest\I01\carved\            slots carved out of an image (carve-NNNNN.slot.bin), exact length
  recovered\I01-carve-00000.json  model file + SHA-256 + shape + check (gaps, every candidate),
                                hash check, e1 {status, turns, text},
                                e2 {status, verdicts, turns, text, cells, k_check}, comparison
  recovered\I01-carve-00000.txt   the transcript shown first (E1's, else E2's) as plain text
  memory\I01.json               memkv result for a memory image: found / not found, conversations
  memory\I01-mem-kv-00000.txt   one transcript per conversation rebuilt from RAM (E2), mem-tok-* (E1)
  search.json                   the keyword search of the latest report that had keywords
  Clearwater.html               the report
```

Item ids are `<ingest>-fs-NNNNN` (the ingested session file itself) or
`<ingest>-carve-NNNNN` (carved from an image at the byte offset recorded in the manifest). For a whole
file the item's SHA-256 covers the file. For a carved slot, carving walks its layout
(`tokentrail/extract.py`: header, `tokens[]`, the KV cache and any extra sections llama-server adds) to
cut it at its exact end (`exact_length: true`), and the SHA-256 covers the whole slot. A slot whose KV
cache is cut or overwritten keeps the bytes up to the next signature so E2 can use its complete cells;
its SHA-256 covers the header and token block. `carved_sha256` covers the carved copy.

## 5. Good practice

- Work on a forensic copy or behind a write blocker. The tool only opens evidence for reading, but the
  operating system may still update access times on a live file system.
- Keep `tokentrail.exe` and the case folders off the evidence drive; the tool refuses a case folder inside
  the evidence.
- Keep the model file with the case notes: its SHA-256 is recorded in every recovery result.
- Generate the report again after every recovery; it records the activity-log status at that time.

## 6. Current limits

- E2 is validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793 (its table can be built
  for Q2_K-Q6_K and Q8_0 weights). Its thresholds are per model; see `recovery/README.md`.
- E2, the model check and the K check compute layer 0 for the Qwen3 architecture only. For a model of
  another architecture (for example Llama 3) whose shape fits the slot, the tool runs E1 alone, marks
  the model "not checked" and says so in the report.
- E1 reads GPT-2-style and SentencePiece vocabularies. It splits roles for ChatML (Qwen) and Llama 3
  chats; another chat format is kept as one block of text with no roles, and E1 notes that. Other
  architectures are tested on synthetic slots only (a Llama 3.2 3B slot, and tiny test models).
- E2 reads llama-server slot files (`ggsq` version 4). Session files (`ggsn`) are recovered from their
  token IDs only.
- Memory images: carving finds slot structures by their header; memkv finds header-less layer-0 V rows
  (non-transposed only, i.e. flash attention on) and token arrays. Cell positions in RAM are inferred from
  memory order, so gaps and reused cells can split or mix a conversation. With GPU offload the KV cache is in
  GPU memory, which RAM acquisition does not capture.
- The E1 vs E2 comparison covers layer 0 only; it shows that `tokens[]` differs from what the model
  processed, not who changed it or when. On a transposed V (flash attention off) a cut-off file gives no
  complete cell.
- Merging conversations needs identical messages; a save whose words differ (for example an uncertain
  word from E2) is shown as its own conversation.
- The model check needs the candidate GGUF files; it cannot find a model that is not given or in the
  evidence. A session file (`ggsn`) or a damaged slot cannot be checked.
- Not implemented yet: cross-check against Ollama / LM Studio history to flag deletion, engine-specific parsers
  for Ollama and LM Studio, and recovery of deleted files from file-system metadata (carving finds deleted
  sessions in a raw image by signature only).

## 7. Memory images: what memkv still cannot do

memkv (section 2.2.1) recovers conversations a running engine keeps in RAM. Open points:

- **Transposed V.** With flash attention off, llama.cpp stores V per dimension, not per cell; memkv does
  not reassemble that layout yet.
- **Positions.** In RAM a cell's position is in llama.cpp's cell metadata (`llama_kv_cells`), elsewhere in
  the dump. memkv uses memory order, so unused or reused cells can split or mix conversations.
- **Engines.** Ollama and LM Studio embed their own llama.cpp builds; layouts must be checked per build.
- **Measurement.** Memory dumps of llama-server, Ollama and LM Studio during the scripted conversations
  (flash attention on and off, F16 and q8_0), with the client transcripts as ground truth, to measure
  recovery as the PoC did for slot files.
