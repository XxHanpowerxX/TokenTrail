# Acquisition and extraction (Part A)

Recovers local-LLM conversation evidence from llama.cpp **slot / session files**
(the on-disk KV-cache state) and carves them out of disk/memory images. Proven
end-to-end on a real Qwen model (llama.cpp build b11889).

## Files

| File | What it does |
|---|---|
| `tokentrail_extract.py` | Core parser: reads a slot file, extracts the token history, locates the KV blob, decodes to text. Auto-detects both the classic and the new extended slot layout. |
| `tokentrail_acquire.py` | Pipeline: ingest a file / folder / raw image, discover + carve artifacts, hash them, collect them, write an evidence manifest. |
| `capture_evidence.sh` | Part A capture: run scripted chats through llama.cpp, save + hash slot files, record ground truth + manifest into a dated run folder. |
| `build_deleted_disk.py` | Builds a raw ext4 image with slot files, deletes some, keeps writing, and records what was deleted and when. Needs Linux/WSL, no root. |
| `validate_slotfile.sh` | Proves the extractor reads a given llama.cpp build's format (decodes a captured slot and matches the known prompt). |

Requirements: `pip install -r requirements.txt` from the repo root (token blocks are
unwrapped by `poc/src/parse_state.py`). Decoding tokens to
text needs `llama-cpp-python` **or** a running `llama-server` (`/detokenize`).
The shell scripts need `curl`, `jq`, `sha256sum`.

## Quick start

```bash
python3 tokentrail_extract.py --selftest      # should print SELFTEST OK
python3 tokentrail_acquire.py --selftest      # should print SELFTEST OK
```

## Capturing evidence (Part A)

```bash
SERVER="$HOME/llama.cpp/build/bin/llama-server"
HF_SHA=<sha256 from the Hugging Face file page>
./capture_evidence.sh "$SERVER" ./models/Qwen3-8B-Q4_K_M.gguf q8b_think_on_fa_on  --thinking on  --flash-attn on --model-sha "$HF_SHA"
./capture_evidence.sh "$SERVER" ./models/Qwen3-8B-Q4_K_M.gguf q8b_think_off_fa_on --thinking off --flash-attn on --model-sha "$HF_SHA"
```
Options: `--thinking on|off`, `--flash-attn on|off|auto`, `--model-sha HEX`
(aborts on mismatch), `--max-tokens N` (default 1024), `--port N`.
Each run writes `evidence/<label>/` with `slot_*.bin`, `ground_truth.jsonl`
(prompt, response, reasoning, finish_reason, sha256), and `manifest.json`
(model SHA-256 + verified flag, per-slot SHA-256, build version, flash-attn, timestamps).
Copy the slot files to the shared drive; commit the manifest + ground truth.

## Validating the format on a new build

```bash
./validate_slotfile.sh "$SERVER" ./models/<model>.gguf
```
`>>> FORMAT VALIDATED <<<` plus a decoded transcript = the parser reads that
build correctly. If a future build changes the format again, this catches it.

## Extracting from existing artifacts

```bash
# one slot file -> metadata + decoded transcript (needs the model)
python3 tokentrail_extract.py tt_slots/slotA.bin --model ./models/<model>.gguf --transcript

# a folder -> find artifacts, collect them, write a manifest
python3 tokentrail_acquire.py /path/to/folder --out collected/ --manifest report.json

# a raw disk/memory image -> carve artifacts out
python3 tokentrail_acquire.py disk.raw --image --out carved/ --manifest report.json

# a RAM image / process dump of a RUNNING engine (Ollama, LM Studio, llama-server)
# -> also recover header-less token arrays + chat text (no slot file needed)
python3 tokentrail_acquire.py ollama.dmp --mem-scan --vocab-size 151936 --out carved/ --manifest report.json

# sweep the known local-LLM locations automatically (no path)
python3 tokentrail_acquire.py --out collected/
```

## Usage notes (read these)

- **The sweep needs a target.** Giving no path runs **auto mode**, which scans
  only the known local-LLM app folders (Ollama / LM Studio / Open WebUI). To
  scan something else, give a path, or `--root <mounted-image-root>`.
- **Collecting the files:** artifacts are only *copied out* when you pass
  `--out <dir>` (works in folder, image, and auto modes).
- **The evidence log** (manifest JSON) is only written when you pass
  `--manifest <file>`.
- **Privacy / do not sweep personal machines.** A directory or whole-drive sweep
  reads and hashes **every SQLite database it finds** (browsers, chat apps, etc.).
  On a real machine, pass **`--no-db`** to skip SQLite entirely, or point the tool
  at a dedicated test folder / VM image. Auto mode already limits itself to the
  LLM app folders.
- **Carved slots are exact.** The KV section's structure (cells, per-layer row
  headers, server `SCKP`/`SDFT` appendices) is walked to find exactly where a slot
  ends, so the carve is byte-identical to the original file and its SHA-256
  matches. Stray `GGUF`/SQLite bytes inside a slot's KV data are ignored. If the
  structure doesn't parse (unknown build), it falls back to bounding by the next
  slot header. On a slot file, `notes` says `structure verified` when the parsed
  end equals the file size, and flags a KV cell count that differs from the token
  count (context shift / truncation).
- **Memory scan (`--mem-scan`).** Running engines never write a slot header for
  the live chat, so this looks for token-id arrays anchored on a chat-template
  token (default: Qwen `<|im_start|>`, Llama-3 `<|begin_of_text|>` /
  `<|start_header_id|>`; add more with `--anchor-token ID`), as int32, int64 or a
  token field inside a struct array, plus chat text (UTF-8 and UTF-16LE).
  Identical copies are de-duplicated and their offsets listed. Pass the model's
  `--vocab-size` (Qwen 151936, Llama 3 128256) so out-of-vocab ids end a run.
  Text items that look like the model's jinja chat *template* are flagged as such.
  Decode recovered runs (`carved/mem-tok-*.tokens.json`) with the model's tokenizer.

## Slot-file format (build b11889, format version 4)

A llama.cpp slot/session file is: `magic (ggsq/ggsn) · version · …header fields… ·
token array · KV-cell blob`. Recent builds wrap the token list as
`[-1, version, count, ids…, media_count]`, with offset +8 holding the wrapper length,
so the token **count moved to offset +20, the token array to +24**, and the KV blob
starts at `12 + 4 × (value at +8)` (classic layout: count +8, tokens +12).
`tokentrail_extract.py` auto-detects which layout a file uses (a `-1` at offset 12
⇒ extended layout), so it reads both. The token IDs decode to text deterministically through the model's
tokenizer — that is the court-grade transcript.
