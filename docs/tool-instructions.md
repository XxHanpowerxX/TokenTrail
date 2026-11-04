# TokenTrail tool: how to run it

`tokentrail` is one command with three subcommands, run in this order:

| Subcommand | What it does |
|---|---|
| `ingest` | Takes a slot/session file, a folder or a raw disk/memory image **read-only**, hashes it (SHA-256), classifies every artifact (llama.cpp slot `ggsq`, session `ggsn`, SQLite chat DB, GGUF model, LM Studio JSON), carves slots out of images, extracts the stored token history, writes a chain-of-custody manifest |
| `recover` | Per slot: re-checks its hash, then **E1** (transcript from the stored token IDs) or, where the IDs are missing, **E2** (tokens recovered from the layer-0 V cache by matching the model's weights, with a verdict per cell) |
| `report` | Writes `report.md` and `report.json`: acquisitions, evidence items with hashes, recovered transcripts, timeline, action-log integrity, limitations |

Every subcommand appends to the case's action log (`actions.jsonl`). Each line carries the SHA-256 of
the previous line, so an edited or deleted entry shows up as a broken chain in the report.

## 1. Setup (once)

Python 3.11 or later, from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r poc/requirements.txt  # numpy, gguf, requests
python -m tokentrail --version
```

`ingest` and `report` need only the standard library. `recover` needs numpy and gguf, plus the GGUF
model the evidence came from (for example `poc/models/qwen3-4b.gguf`, fetched by `poc/reproduce.ps1`).

Check the install (no evidence or model needed):

```powershell
python -m unittest discover -s tests -t .
```

## 2. Run a case

A **case folder** holds everything the tool writes. The first `ingest` without `--case` creates the
next numbered case under the repository's `case\` folder (`TokenTrail\case\case01`, then `case02`, ...)
and prints its name. Later commands name the case with `--case case01`. `--case` also accepts any folder
path, e.g. a case drive. `TokenTrail\case\` is git-ignored, so cases are never committed. The case
folder must sit outside the evidence; the tool refuses a case folder inside the input folder. Evidence is opened read-only and never copied, apart from slot
regions carved out of an image.

```powershell
# 1. Ingest: the first call creates TokenTrail\case\case01 and prints "case: case01"
python -m tokentrail ingest E:\evidence\slots --examiner "Daniel Lai"
#    then any number of times into the same case (I02, I03, ...)
python -m tokentrail ingest E:\evidence\memdump.raw --case case01
python -m tokentrail ingest E:\evidence\c1_insider.bin --case case01

# 2. Recover every slot found
python -m tokentrail recover --case case01 --model poc\models\qwen3-4b.gguf

# 3. Report
python -m tokentrail report --case case01
```

Then open `TokenTrail\case\case01\report.md`.

### Options

`ingest INPUT [--case NAME|DIR]`

| Option | Meaning |
|---|---|
| `INPUT` | A file, folder (walked recursively; symlinks skipped) or raw image. A single file that is not itself a known artifact is carved as an image automatically |
| `--case` | Case to add to: a name (`case01`, under `TokenTrail\case\`) or a folder path (created if missing). Left out: a new case `caseNN`, numbered after the highest existing one |
| `--image` | Carve a single file even if it starts with a slot header |
| `--examiner NAME` | Examiner name in `case.json` (first ingest only; default: login name) |
| `--no-verify` | Skip hashing a file or image input a second time after acquisition (saves time on large images; the second hash proves the input was not changed) |

`recover --case NAME|DIR`

| Option | Meaning |
|---|---|
| `--model FILE.gguf` | The model the evidence was produced with. Optional when ingest found exactly one GGUF in the evidence |
| `--item ID` | Only this item, e.g. `I01-fs-00000` (repeatable). Default: every slot/session item |
| `--method auto\|e1\|e2` | `auto` (default): E1 when token IDs are stored, otherwise E2. `e2` forces KV recovery, e.g. to compare with E1 |
| `--use-stored` | With E2: settle ambiguous cells using the stored token IDs |
| `--cache FILE` | Where E2's vocabulary table is cached (default `work/<model stem>_engine_tables.npz`; built on first use, about 30 s and 0.6 GB for Qwen3-4B) |

Exit code 1 means at least one item failed; the reason is printed and stored in `recovered/<id>.json`.
A failed hash check ("evidence changed since ingest") stops recovery of that item.

`report --case NAME|DIR`: no other options.

## 3. Worked example

A suspect's Windows PC that ran llama-server. Evidence: the mounted forensic copy of the user's
profile, a RAM capture and a disk image. Suppose two cases already exist, so this one becomes `case03`
in `TokenTrail\case\` (on a different drive from the evidence).

### 3.1 Ingest, then pick the model

One `ingest` per evidence source. The first opens the case; the rest name it:

```powershell
# I01: opens a new case and walks the profile folder (slot/session files, chat DBs, LM Studio JSON, GGUF models)
python -m tokentrail ingest F:\mounted\Users\bob\AppData --examiner "Daniel Lai"
#      -> prints "case: case03  (...\TokenTrail\case\case03)"

# I02: carve slots out of the RAM capture into ingest\I02\carved\
python -m tokentrail ingest E:\evidence\mem.raw --case case03

# I03: carve the disk image, which also finds deleted slots left in unallocated space;
#      --no-verify skips the second full hash of a very large image
python -m tokentrail ingest E:\evidence\disk.dd --case case03 --no-verify
```

Each run prints what it found and writes `ingest\INN\manifest.json`; copy the SHA-256 values into
the case notes. Then check which model the evidence needs:

- Ingest found exactly one GGUF: `recover` uses it, `--model` can be left out.
- It found several, or none (Ollama keeps models as blobs elsewhere): pass `--model`. A wrong model
  shows up in E1 as "token ids outside the model vocabulary: wrong model?".

### 3.2 Recover

```powershell
python -m tokentrail recover --case case03 --model D:\models\qwen3-4b.gguf
```

One line per slot:

```
I01-fs-00000     ok      e1      token ids stored: verbatim transcript
I02-carve-00003  ok      e2      ids missing: rebuilt from the KV cache, open cells marked
I03-carve-00001  failed  RuntimeError: hash check failed (...); evidence changed since ingest
```

Follow-ups on single items:

```powershell
# settle E2's ambiguous cells with the stored ids
python -m tokentrail recover --case case03 --model D:\models\qwen3-4b.gguf --item I02-carve-00003 --method e2 --use-stored

# E2 on a slot that also has stored ids, to compare with its E1 transcript
python -m tokentrail recover --case case03 --model D:\models\qwen3-4b.gguf --item I01-fs-00000 --method e2
```

A re-run overwrites `recovered\<id>.json` for that item; the action log keeps every run. Review
`recovered\*.txt` for the transcripts and `recovered\*.json` for method, model hash, hash check and
E2 verdicts.

### 3.3 Report

```powershell
python -m tokentrail report --case case03
```

Open `TokenTrail\case\case03\report.md` (`report.json` holds the same content). Ingest, recover and report
can be repeated at any time: new evidence becomes I04, and the next report shows the action log as
intact, or "BROKEN at line N" if it was edited.

## 4. What the case folder contains

```
TokenTrail/case/case01/
  case.json                  case id, examiner, created time, tool version
  actions.jsonl              action log, hash-chained
  ingest/I01/manifest.json   chain-of-custody manifest of one ingest
  ingest/I01/carved/         slot regions carved out of an image (carve-NNNNN.slot.bin)
  recovered/I01-fs-00000.json  transcript (turns), method, model + SHA-256, hash check, E2 verdicts
  recovered/I01-fs-00000.txt   the transcript as text
  report.md, report.json
```

Item ids are `<ingest>-fs-NNNNN` (found on the filesystem) or `<ingest>-carve-NNNNN` (carved from an
image at the byte offset recorded in the manifest).

Manifest fields per item: `id`, `kind`, `discovered_via`, `source`, `size`, `sha256`, `container`,
`offset`, `mtime`/`atime`/`ctime`, `carved_path`, `extraction` (header, token words, `token_format`,
`n_token_ids`), `notes`. For a whole file `sha256` covers the file; for a carved slot it covers the
header and token block (the KV extent is not recorded in the header, so the carved region runs to the
next signature hit or end of image).

## 5. Reading a transcript

```
--- SYSTEM  (tokens 0..5)
...
--- USER  (tokens 6..12)
...
--- ASSISTANT  (tokens 13..18)
[reasoning] <the <think> block, if any>
...
```

`[unterminated]` after a role means the turn has no `<|im_end|>` (normally the last reply). In an E2
transcript, cells the weights cannot pin to one token appear as
`⟦AMBIGUOUS pos N: a|b|c +k more⟧` or `⟦DUPLICATE pos N: 1 of k tokens, group g⟧`; see
[`recovery/README.md`](../recovery/README.md) for the rules.

## 6. Good practice

- Work on a forensic copy or behind a write blocker. The tool only opens files for reading, but the
  operating system may still update access times on a live file system.
- Keep the model file with the case notes: its SHA-256 is recorded in every recovery result.
- Re-run `report` after every `recover`; the report records the action-log chain status at that time.

## 7. Current limits

- E2 is validated only for Qwen3 4B Thinking 2507 Q4_K_M on llama.cpp b11793. Other Qwen3 models work
  for E1; E2 refuses weights it was not built for.
- E2 reads llama-server slot files (`ggsq` version 4). Session files (`ggsn`) are recovered from their
  token IDs only.
- Memory images: recovery is best-effort. With GPU offload the KV cache is in GPU memory, which RAM
  acquisition does not capture.
- Not implemented yet: model auto-fingerprinting beyond picking the single GGUF in the evidence, keyword
  search, cross-check against Ollama / LM Studio logs to flag deletion, engine-specific parsers for
  Ollama and LM Studio, and recovery of deleted files from file-system metadata (carving finds deleted
  slots in a raw image by signature only).
