# Memory Dump Recovery Notes & To-Do (`tokentrail/memkv.py`)

Standalone best-effort RAM / process-dump recovery implemented in:
- `tokentrail/memkv.py` — layer-0 V-row block scanner (E2), token-ID array scanner (E1), session grouping, and best-effort reporter
- `tests/tokentrail/test_memkv.py` — unit tests (`F16`, `Q8_0` + gaps/dedup, combined E1+E2 cross-check, noise-only best-effort dump)

All existing scripts were left unmodified.

---

## Current Behaviour & Input Configuration

- **Hardcoded dump location (`get_memory_dump_source()` in `tokentrail/memkv.py`)**:
  - The app's user upload/picker call (`tokentrail.menu.ask_path("file", "memory image")` from `tokentrail/menu.py:do_ingest`, alongside CLI `tokentrail/cli.py:cmd_ingest`) is linked there and commented out.
  - Below it, `return Path(r"work/memory_dumps")` sets the default dump file or directory path (and `DEFAULT_MODEL_PATH = Path(r"work/mock_poc/models/mock_qwen3.gguf")`).
- **What `memkv.py` scans for and reports**:
  1. **E2 (layer-0 V cache rows, no header)**: Scans mapped RAM across both byte parities for contiguous blocks matching the model's `EngineTables` (`F16` with `n_rot_v=0`, and Hadamard-rotated `Q8_0` via `q8_rot_for_model(m)`), groups nearby grid-aligned blocks across missing-cell gaps (`max_gap_cells=16`), deduplicates identical buffer copies, runs `recovery.verdicts`, and inserts `⟦MISSING ... cell(s) ...⟧` markers at gaps.
  2. **E1 (token-ID arrays, no header)**: Runs `scan_model_token_runs()` using both default chat-template anchors and the candidate GGUF's own control tokens / `[0, role]` pairs (`int32`, `int64`, strided structs), suppresses contained sub-runs, and decodes via the model's vocabulary (trimming out-of-vocab edge noise best-effort).
  3. **Completeness & best effort**: Also records UTF-8/UTF-16LE `chat_text` fragments, headered `ggsq`/`ggsn` hits, and E1/E2 turn cross-checks, and populates explicit `not_found` notes when any artifact type is absent.

### Quick Commands

```bash
# Run unit tests
python3 -m unittest discover -s tests -t .

# Run standalone against configured path (edit get_memory_dump_source() or pass --dump)
python3 -m tokentrail.memkv --dump "work/memory_dumps" --model "work/mock_poc/models/mock_qwen3.gguf" --out "work/memory_out"
```

---

## To-Do

### 1. Testing Against Real RAM Captures
- [ ] Point `get_memory_dump_source()` (or `--dump`) at actual CPU-inference RAM captures (e.g. Ollama / `llama-server` dumps) alongside the matching `.gguf` (`--model`).
- [ ] Verify whether real `llama-server` / Ollama builds in the dumps use non-transposed `F16` (`--fa on`), Hadamard-rotated `Q8_0`, or transposed `F16` (`--fa off`).

### 2. Wire Into the Main `tokentrail` App (requires edits to existing scripts)
When ready to integrate `memkv` into `python3 -m tokentrail` (`ingest` -> `recover` -> `report`), these four existing files will need updates:

- [ ] **`tokentrail/menu.py` (`do_ingest`, lines 105–137)**
  - **Why**: Currently `do_ingest()` does not pass `mem_scan=True` when `"Memory image"` is chosen, unconditionally calls `ask_path()`, and uses `kind == "file"` before `stat().st_size` (which breaks if the configured dump path is a folder).
  - **Change**: Wire the `"Memory image"` branch (commented `ask_path` / configured `Path`), handle directory vs file cleanly (`src.is_file()`), and pass `mem_scan=(label == "Memory image")`.
- [ ] **`tokentrail/acquire.py` (`acquire`, lines 737–763)**
  - **Why**: Currently `acquire()` ignores `mem_scan=True` on directories and does not record `"memory_dumps"` in the manifest. If a RAM dump contains only header-less KV V rows (0 signature hits and 0 token-ID hits), `recover` otherwise has no recorded dump paths/hashes to scan once `--model` is supplied.
  - **Change**: Record `"memory_dumps": [{"path", "size", "sha256"}]` when `mem_scan=True` (for both single files and dump files inside directories).
- [ ] **`tokentrail/cli.py` (`_verify` lines 161–171, `recover` lines 246–322, `main` line 494)**
  - **Why**: Currently `recover()` filters strictly on `SLOT_KINDS = ("llama_slot", "llama_session")` (raising `SystemExit` if none exist), never scans dumps with E2 V-row matching, never runs E1 on `token_run` items, and `_verify()` hashes `carved_path` (which for `token_run` is `.tokens.json` rather than the raw dump slice hashed at ingest).
  - **Change**: Verify `memory-scan` items against `[offset : offset + size]` of `container`; invoke `tokentrail.memkv` inside `recover()` to recover V-row sessions (E2) and token runs (E1), write `recovered/*.json` + `memory_scan.json`, and avoid crashing when neither is found.
- [ ] **`tokentrail/report_html.py` (`_where` lines 81–86, `build`/`render` lines 124–450)**
  - **Why**: Currently `_where()` only formats `discovered_via == "carved"`, `kinds` has no labels for `mem_kv_session` / `token_run` / `chat_text`, and the HTML report has no section showing best-effort `not_found` results from RAM scanning.
  - **Change**: Format `memory-scan` offsets in `_where()`, add friendly labels in `kinds` (plus `kv_table_match` / `vocab_fit` check labels), and render a "Memory dump scan (best effort)" section from `memory_scan.json`.

### 3. Known Limitations & Future Improvements
- [ ] **Transposed V (`v_trans=1`, `--fa off`)**: In RAM with flash attention off, V dimensions are separated by `n_ctx * el_size` bytes rather than stored as contiguous cell rows; add optional `--ctx-size` / stride probing if captures use `--fa off`.
- [ ] **Cell position metadata (`llama_kv_cells`)**: Without a `ggsq` header or `llama_kv_cells` struct parsing, cell positions are inferred sequentially within contiguous/grid-gapped blocks; context shifts or reused KV slots cannot yet be re-ordered.
- [ ] **VRAM / GPU offload**: Offloaded layers reside in GPU memory and are not present in standard CPU RAM dumps.
- [ ] **Bundled build (`tokentrail.spec`)**: Verify hidden imports / module inclusion if rebuilding `tokentrail.exe` after integrating `tokentrail.memkv`.
